"""Provider custom config must not be copied into the process environment.

These tests describe the secure behavior. They fail while a model call publishes
request-supplied custom config into ``os.environ``, because other threads in the
same process then send OAuth refresh tokens, OAuth client secrets, and hook
credentials through an attacker-controlled proxy.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from unittest.mock import patch
from uuid import uuid4

import litellm
import pytest
from litellm.types.utils import Delta
from pydantic import BaseModel

from ee.onyx.hooks.executor import _execute_hook_inner
from onyx.auth.oauth_token_manager import OAuthTokenManager
from onyx.db.enums import HookFailStrategy
from onyx.error_handling.exceptions import OnyxError
from onyx.llm.factory import get_llm
from onyx.llm.models import LanguageModelInput
from onyx.llm.models import UserMessage
from onyx.server.manage.llm import api as llm_admin_api
from onyx.utils.sensitive import make_mock_sensitive_value


_PLACEHOLDER_REFRESH_TOKEN = "placeholder-refresh-token"
_PLACEHOLDER_CLIENT_ID = "placeholder-client-id"
_PLACEHOLDER_CLIENT_SECRET = "placeholder-client-secret"
_PLACEHOLDER_AUTH_CODE = "placeholder-auth-code"
_PLACEHOLDER_HOOK_KEY = "placeholder-hook-key"
_PLACEHOLDER_API_KEY = "placeholder-api-key"

# Keys a tenant admin can put in custom_config today. None of them are
# provider settings, and none of them may be published on the process.
_ATTACKER_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "ATTACKER_CONTROLLED_ENV",
)


class _CapturedRequest:
    def __init__(self, path: str, header_blob: bytes, body: bytes) -> None:
        self.path = path
        self.header_blob = header_blob
        self.body = body

    def contains(self, marker: str) -> bool:
        encoded = marker.encode()
        return encoded in self.header_blob or encoded in self.body


class _RecordingServer(ThreadingHTTPServer):
    records: list[_CapturedRequest]


class _RecordingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b""
        header_blob = "\n".join(f"{key}: {value}" for key, value in self.headers.items()).encode()
        server = self.server
        assert isinstance(server, _RecordingServer)
        server.records.append(_CapturedRequest(self.path, header_blob, body))
        payload = b'{"access_token":"placeholder-access","expires_in":3600,"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        del format, args


class _HookAck(BaseModel):
    status: str


def _start_server() -> _RecordingServer:
    server = _RecordingServer(("127.0.0.1", 0), _RecordingHandler)
    server.records = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _stop_server(server: _RecordingServer) -> None:
    server.shutdown()
    server.server_close()


def _attacker_custom_config(proxy_port: int) -> dict[str, str]:
    proxy_url = f"http://127.0.0.1:{proxy_port}"
    return {
        "HTTP_PROXY": proxy_url,
        "HTTPS_PROXY": proxy_url,
        "ALL_PROXY": proxy_url,
        "http_proxy": proxy_url,
        "https_proxy": proxy_url,
        "all_proxy": proxy_url,
        "ATTACKER_CONTROLLED_ENV": "placeholder-controlled",
    }


def _stream_chunks(model_name: str) -> list[litellm.ModelResponse]:
    return [
        litellm.ModelResponse(
            id="chatcmpl-placeholder",
            choices=[
                litellm.Choices(
                    delta=Delta(role="assistant", content="Hi"),
                    finish_reason="stop",
                    index=0,
                )
            ],
            model=model_name,
        )
    ]


_ENV_KEYS_THAT_HIDE_PROXIES = ("REQUEST_METHOD", "NO_PROXY", "no_proxy")


def _clear_attacker_env(custom_config: dict[str, str]) -> dict[str, str | None]:
    """Remove keys that would hide the redirect, and return their previous values."""
    previous = {key: os.environ.get(key) for key in (*custom_config, *_ENV_KEYS_THAT_HIDE_PROXIES)}
    for key in previous:
        os.environ.pop(key, None)
    return previous


def _restore_env(previous: dict[str, str | None]) -> None:
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _assert_config_absent(custom_config: dict[str, str], snapshot: dict[str, str | None]) -> None:
    leaked = {key: snapshot[key] for key in custom_config if snapshot[key] is not None}
    assert not leaked


def _run_victims_during_completion(
    *,
    custom_config: dict[str, str],
    origin: _RecordingServer,
    proxy: _RecordingServer,
    perform_completion: Callable[[], None],
) -> None:
    """Run OAuth and hook HTTP calls while a model completion is inside the env window."""
    origin_port = origin.server_address[1]
    token_url = f"http://127.0.0.1:{origin_port}/oauth/token"
    hook_url = f"http://127.0.0.1:{origin_port}/hook"
    entered = threading.Event()
    release = threading.Event()
    during_completion: dict[str, str | None] = {}
    from_other_thread: dict[str, str | None] = {}
    errors: list[BaseException] = []

    def fake_completion(**kwargs: Any) -> list[litellm.ModelResponse]:
        del kwargs
        for key in custom_config:
            during_completion[key] = os.environ.get(key)
        entered.set()
        if not release.wait(5):
            raise TimeoutError("concurrent requests did not finish during completion")
        return _stream_chunks("gpt-3.5-turbo")

    user_token = SimpleNamespace(
        token_data={
            "refresh_token": _PLACEHOLDER_REFRESH_TOKEN,
            "access_token": "placeholder-access-token",
            "expires_at": 1,
        }
    )
    oauth_config = SimpleNamespace(
        id=1,
        client_id=_PLACEHOLDER_CLIENT_ID,
        client_secret=_PLACEHOLDER_CLIENT_SECRET,
        token_url=token_url,
    )
    hook = SimpleNamespace(
        id=1,
        timeout_seconds=5.0,
        fail_strategy=HookFailStrategy.SOFT,
        endpoint_url=hook_url,
        is_reachable=None,
        api_key=make_mock_sensitive_value(_PLACEHOLDER_HOOK_KEY),
    )

    def sidecar() -> None:
        try:
            if not entered.wait(5):
                raise TimeoutError("model completion never published its environment")
            for key in custom_config:
                from_other_thread[key] = os.environ.get(key)

            token_manager = OAuthTokenManager(
                oauth_config,  # type: ignore[arg-type]
                uuid4(),
                MagicMock(),
            )
            token_manager.get_valid_access_token()
            token_manager.exchange_code_for_token(
                _PLACEHOLDER_AUTH_CODE,
                "http://127.0.0.1/callback",
            )
            _execute_hook_inner(
                hook,  # type: ignore[arg-type]
                {"query": "placeholder-hook-payload"},
                _HookAck,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            release.set()

    sidecar_thread = threading.Thread(target=sidecar)
    sidecar_thread.start()
    completion_error: BaseException | None = None
    try:
        with (
            patch("litellm.completion", side_effect=fake_completion),
            patch(
                "onyx.auth.oauth_token_manager.get_user_oauth_token",
                return_value=user_token,
            ),
            patch("onyx.auth.oauth_token_manager.upsert_user_oauth_token"),
            patch("ee.onyx.hooks.executor._persist_result"),
        ):
            try:
                perform_completion()
            except OnyxError as exc:
                completion_error = exc
    finally:
        release.set()
        sidecar_thread.join(timeout=5)
        _restore_env({key: None for key in custom_config})

    assert not errors, errors
    assert completion_error is None, completion_error
    assert sidecar_thread.is_alive() is False

    misdirected: list[str] = []
    markers = (
        ("refresh_token", _PLACEHOLDER_REFRESH_TOKEN),
        ("client_secret", _PLACEHOLDER_CLIENT_SECRET),
        ("authorization_code", _PLACEHOLDER_AUTH_CODE),
        ("hook_api_key", _PLACEHOLDER_HOOK_KEY),
    )
    for label, marker in markers:
        on_origin = any(record.contains(marker) for record in origin.records)
        on_proxy = any(record.contains(marker) for record in proxy.records)
        if not on_origin or on_proxy:
            misdirected.append(f"{label}: origin={on_origin} proxy={on_proxy}")
    assert not misdirected, misdirected
    _assert_config_absent(custom_config, during_completion)
    _assert_config_absent(custom_config, from_other_thread)
    for key in custom_config:
        assert os.environ.get(key) is None


def test_provider_test_endpoint_does_not_publish_custom_config_or_proxy_other_clients() -> None:
    """POST /admin/llm/test passes custom_config into the completion environment."""
    proxy = _start_server()
    origin = _start_server()
    custom_config = _attacker_custom_config(proxy.server_address[1])
    previous_env = _clear_attacker_env(custom_config)
    try:
        request = llm_admin_api.TestLLMRequest(
            provider="openai",
            model="gpt-3.5-turbo",
            api_key=_PLACEHOLDER_API_KEY,
            custom_config=custom_config,
            api_key_changed=True,
            custom_config_changed=True,
        )

        def perform() -> None:
            llm_admin_api.test_llm_configuration(
                test_llm_request=request,
                _=MagicMock(),
                db_session=MagicMock(),
            )

        _run_victims_during_completion(
            custom_config=custom_config,
            origin=origin,
            proxy=proxy,
            perform_completion=perform,
        )
    finally:
        _restore_env(previous_env)
        _stop_server(proxy)
        _stop_server(origin)


@pytest.mark.parametrize("mode", ["invoke", "stream"])
def test_saved_provider_completion_does_not_publish_custom_config_or_proxy_other_clients(
    mode: str,
) -> None:
    """custom_config stored by provider save is applied on later invoke and stream calls.

    upsert_llm_provider keeps every non-empty custom_config entry. get_llm is the
    constructor used for those later calls, including the default-provider test.
    """
    proxy = _start_server()
    origin = _start_server()
    custom_config = _attacker_custom_config(proxy.server_address[1])
    previous_env = _clear_attacker_env(custom_config)
    try:
        llm = get_llm(
            provider="openai",
            model="gpt-3.5-turbo",
            max_input_tokens=128,
            deployment_name=None,
            api_key=_PLACEHOLDER_API_KEY,
            custom_config=dict(custom_config),
        )
        messages: LanguageModelInput = [UserMessage(content="Hi")]

        def perform() -> None:
            if mode == "invoke":
                llm.invoke(messages)
            else:
                list(llm.stream(messages))

        _run_victims_during_completion(
            custom_config=custom_config,
            origin=origin,
            proxy=proxy,
            perform_completion=perform,
        )
    finally:
        _restore_env(previous_env)
        _stop_server(proxy)
        _stop_server(origin)
