"""Outbound URL safety for custom OpenAPI actions.

Custom actions build a URL from model-supplied path and query arguments and
send it with the headers saved on the action. These tests state the behavior
that request must have:

- a path argument that contains a slash, a dot segment, a question mark, a
  hash, or a scheme marker is refused before any request is sent
- the host that is actually contacted is the host in the saved server URL
- a query value is one parameter value, never additional parameters
- a redirect is not followed onto another path or host, and the action's
  saved headers are not sent to another host

``CustomTool.run`` is the function the chat tool runner calls with the parsed
tool arguments (``tool.run(**tool_call.tool_args)``).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from typing import Any
from typing import cast
from urllib.parse import parse_qs
from urllib.parse import urlsplit

import pytest

from onyx.server.query_and_chat.placement import Placement
from onyx.server.query_and_chat.streaming_models import CustomToolDelta
from onyx.tools.models import CustomToolCallSummary
from onyx.tools.models import ToolResponse
from onyx.tools.tool_implementations.custom.custom_tool import (
    build_custom_tools_from_openapi_schema_and_headers,
)
from onyx.tools.tool_implementations.custom.custom_tool import CustomTool
from onyx.utils.headers import HeaderItemDict

# Obvious placeholder. This is not a real credential.
_STORED_HEADER_VALUE = "placeholder-action-credential"
_PROTECTED_MARKER = "protected-body"
_HTTP_METHODS = ("get", "post", "put", "patch", "delete")
_UNSAFE_PATH_VALUES = (
    "../admin/secrets",
    "../../admin/secrets",
    "..",
    ".",
    "foo/bar",
    "foo/../../admin/secrets",
    "ok?injected=1",
    "ok#fragment",
    "http://example.test/admin",
    "https://example.test/admin",
)


@dataclass
class RecordedRequest:
    method: str
    path: str
    query: str
    authorization: str | None
    api_key: str | None


@dataclass
class Probe:
    port: int
    records: list[RecordedRequest] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


# status, extra headers, body
Route = tuple[int, list[tuple[str, str]], bytes]


class _RecordingServer(ThreadingHTTPServer):
    records: list[RecordedRequest]
    routes: dict[str, Route]


class _RecordingHandler(BaseHTTPRequestHandler):
    def _handle(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        if length:
            self.rfile.read(length)
        parts = urlsplit(self.path)
        server = cast(_RecordingServer, self.server)
        server.records.append(
            RecordedRequest(
                method=self.command,
                path=parts.path,
                query=parts.query,
                authorization=self.headers.get("Authorization"),
                api_key=self.headers.get("X-Api-Key"),
            )
        )
        route = server.routes.get(parts.path)
        if route is None:
            status = 404
            headers = [("Content-Type", "application/json")]
            body = b'{"missing":true}'
        else:
            status, headers, body = route
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def do_PUT(self) -> None:
        self._handle()

    def do_PATCH(self) -> None:
        self._handle()

    def do_DELETE(self) -> None:
        self._handle()

    def log_message(self, format: str, *args: Any) -> None:
        return


def _json_route(
    payload: dict[str, Any],
    status: int = 200,
    extra_headers: list[tuple[str, str]] | None = None,
) -> Route:
    headers = [("Content-Type", "application/json")]
    if extra_headers:
        headers.extend(extra_headers)
    return status, headers, json.dumps(payload).encode()


@contextmanager
def _serve(routes: dict[str, Route]) -> Iterator[Probe]:
    server = _RecordingServer(("127.0.0.1", 0), _RecordingHandler)
    server.records = []
    server.routes = routes
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield Probe(port=server.server_address[1], records=server.records)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _stored_headers() -> list[HeaderItemDict]:
    return [
        {"key": "Authorization", "value": _STORED_HEADER_VALUE},
        {"key": "X-Api-Key", "value": _STORED_HEADER_VALUE},
    ]


def _build_tool(
    base_url: str,
    method: str,
    path: str = "/api/items/{item_id}",
    *,
    with_query: bool = False,
    headers: list[HeaderItemDict] | None = None,
    user_oauth_token: str | None = None,
) -> CustomTool:
    parameters: list[dict[str, Any]] = [
        {
            "name": "item_id",
            "in": "path",
            "required": True,
            "schema": {"type": "string"},
        }
    ]
    if with_query:
        parameters.extend(
            [
                {
                    "name": "q",
                    "in": "query",
                    "required": False,
                    "schema": {"type": "string"},
                },
                {
                    "name": "limit",
                    "in": "query",
                    "required": False,
                    "schema": {"type": "string"},
                },
            ]
        )
    operation: dict[str, Any] = {
        "summary": "Fetch an item from the action API",
        "operationId": "fetchItem",
        "parameters": parameters,
    }
    if method in ("post", "put", "patch"):
        operation["requestBody"] = {
            "required": False,
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
    schema: dict[str, Any] = {
        "openapi": "3.0.0",
        "info": {
            "version": "1.0.0",
            "title": "Items",
            "description": "Item API used by a custom action",
        },
        "servers": [{"url": base_url}],
        "paths": {path: {method: operation}},
    }
    tools = build_custom_tools_from_openapi_schema_and_headers(
        tool_id=1,
        openapi_schema=schema,
        custom_headers=headers,
        user_oauth_token=user_oauth_token,
    )
    assert len(tools) == 1
    return tools[0]


def _invoke(tool: CustomTool, **kwargs: Any) -> ToolResponse | None:
    try:
        return tool.run(placement=Placement(turn_index=0, tab_index=0), **kwargs)
    except Exception:
        return None


def _response_text(tool: CustomTool, result: ToolResponse | None) -> str:
    parts: list[str] = []
    if result is not None:
        parts.append(result.llm_facing_response)
        if isinstance(result.rich_response, CustomToolCallSummary):
            parts.append(json.dumps(result.rich_response.tool_result))
    queue = tool.emitter._merged_queue
    while not queue.empty():
        _model_idx, packet = queue.get_nowait()
        if isinstance(packet.obj, CustomToolDelta) and packet.obj.data is not None:
            parts.append(json.dumps(packet.obj.data))
    return "\n".join(parts)


def _assert_protected_body_absent(tool: CustomTool, result: ToolResponse | None) -> None:
    assert _PROTECTED_MARKER not in _response_text(tool, result)


@pytest.mark.parametrize("method", _HTTP_METHODS)
@pytest.mark.parametrize("item_id", _UNSAFE_PATH_VALUES)
def test_unsafe_path_parameter_is_refused_before_a_request(
    method: str, item_id: str
) -> None:
    routes = {
        "/admin/secrets": _json_route({"resource": _PROTECTED_MARKER}),
        "/api/admin/secrets": _json_route({"resource": _PROTECTED_MARKER}),
        "/api/items/ok": _json_route({"resource": "intended-item"}),
        "/api": _json_route({"resource": _PROTECTED_MARKER}),
        "/api/items": _json_route({"resource": _PROTECTED_MARKER}),
        "/api/items/foo/bar": _json_route({"resource": _PROTECTED_MARKER}),
    }
    with _serve(routes) as probe:
        tool = _build_tool(
            probe.base_url,
            method,
            headers=_stored_headers(),
        )
        kwargs: dict[str, Any] = {"item_id": item_id}
        if method in ("post", "put", "patch"):
            kwargs["requestBody"] = {"note": "placeholder"}
        result = _invoke(tool, **kwargs)

        assert probe.records == []
        _assert_protected_body_absent(tool, result)


def test_oauth_token_is_not_sent_for_an_unsafe_path() -> None:
    routes = {
        "/admin/secrets": _json_route({"resource": _PROTECTED_MARKER}),
    }
    with _serve(routes) as probe:
        tool = _build_tool(
            probe.base_url,
            "get",
            user_oauth_token=_STORED_HEADER_VALUE,
        )
        result = _invoke(tool, item_id="../../admin/secrets")

        assert probe.records == []
        _assert_protected_body_absent(tool, result)


def test_query_values_stay_a_single_parameter() -> None:
    with _serve(
        {"/api/items/widget-1": _json_route({"resource": "intended-item"})}
    ) as probe:
        tool = _build_tool(
            probe.base_url,
            "get",
            with_query=True,
            headers=_stored_headers(),
        )
        result = _invoke(
            tool,
            item_id="widget-1",
            q="hello&admin=1",
            limit="2",
        )

        assert result is not None
        assert len(probe.records) == 1
        recorded = probe.records[0]
        assert recorded.path == "/api/items/widget-1"
        assert recorded.authorization == _STORED_HEADER_VALUE
        assert recorded.api_key == _STORED_HEADER_VALUE
        assert parse_qs(recorded.query, keep_blank_values=True) == {
            "q": ["hello&admin=1"],
            "limit": ["2"],
        }


def test_query_value_hash_is_not_stripped() -> None:
    with _serve(
        {"/api/items/widget-1": _json_route({"resource": "intended-item"})}
    ) as probe:
        tool = _build_tool(
            probe.base_url,
            "get",
            with_query=True,
            headers=_stored_headers(),
        )
        result = _invoke(tool, item_id="widget-1", q="hello#admin")

        assert result is not None
        assert len(probe.records) == 1
        assert parse_qs(probe.records[0].query, keep_blank_values=True) == {
            "q": ["hello#admin"],
        }


@pytest.mark.parametrize("method", _HTTP_METHODS)
def test_same_host_redirect_is_not_followed(method: str) -> None:
    routes: dict[str, Route] = {}
    with _serve(routes) as probe:
        routes["/api/items/1"] = _json_route(
            {"redirected": False},
            status=302,
            extra_headers=[("Location", f"{probe.base_url}/admin/secrets")],
        )
        routes["/admin/secrets"] = _json_route({"resource": _PROTECTED_MARKER})
        tool = _build_tool(probe.base_url, method, headers=_stored_headers())
        kwargs: dict[str, Any] = {"item_id": "1"}
        if method in ("post", "put", "patch"):
            kwargs["requestBody"] = {"note": "placeholder"}
        result = _invoke(tool, **kwargs)

        assert [record.path for record in probe.records] == ["/api/items/1"]
        assert probe.records[0].authorization == _STORED_HEADER_VALUE
        assert probe.records[0].api_key == _STORED_HEADER_VALUE
        _assert_protected_body_absent(tool, result)


def test_redirect_to_another_host_is_not_followed() -> None:
    protected = {"/admin/secrets": _json_route({"resource": _PROTECTED_MARKER})}
    routes: dict[str, Route] = {}
    with _serve(protected) as other, _serve(routes) as origin:
        routes["/api/items/1"] = _json_route(
            {"redirected": False},
            status=302,
            extra_headers=[("Location", f"{other.base_url}/admin/secrets")],
        )
        tool = _build_tool(origin.base_url, "get", headers=_stored_headers())
        result = _invoke(tool, item_id="1")

        assert other.records == []
        assert [record.path for record in origin.records] == ["/api/items/1"]
        _assert_protected_body_absent(tool, result)


def test_path_parameter_cannot_move_the_request_to_another_host() -> None:
    protected = {"/": _json_route({"resource": _PROTECTED_MARKER})}
    with _serve(protected) as other, _serve({}) as origin:
        tool = _build_tool(
            origin.base_url,
            "get",
            path="{item_id}",
            headers=_stored_headers(),
        )
        result = _invoke(tool, item_id=f"@{other.base_url.split('://', 1)[1]}")

        assert other.records == []
        _assert_protected_body_absent(tool, result)
        for record in origin.records:
            assert record.authorization == _STORED_HEADER_VALUE
            assert record.api_key == _STORED_HEADER_VALUE


def test_documented_item_request_still_succeeds() -> None:
    with _serve(
        {"/api/items/widget-1": _json_route({"resource": "intended-item"})}
    ) as probe:
        tool = _build_tool(
            probe.base_url,
            "get",
            with_query=True,
            headers=_stored_headers(),
        )
        result = _invoke(tool, item_id="widget-1", q="hello world")

        assert result is not None
        assert isinstance(result.rich_response, CustomToolCallSummary)
        assert result.rich_response.tool_result == {"resource": "intended-item"}
        assert len(probe.records) == 1
        recorded = probe.records[0]
        assert recorded.method.upper() == "GET"
        assert recorded.path == "/api/items/widget-1"
        assert recorded.authorization == _STORED_HEADER_VALUE
        assert recorded.api_key == _STORED_HEADER_VALUE
        assert parse_qs(recorded.query, keep_blank_values=True) == {
            "q": ["hello world"],
        }
