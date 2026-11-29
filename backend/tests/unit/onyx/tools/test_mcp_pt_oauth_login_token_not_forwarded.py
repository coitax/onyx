"""Pass-through OAuth must not deliver a user's login access token to an
MCP server host chosen by a curator or admin.

These tests exercise the product paths that attach
``oauth_accounts[0].access_token`` and open a connection to ``server_url``.
They fail while that token is still placed on the request.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from onyx.auth.schemas import UserRole
from onyx.chat.emitter import Emitter
from onyx.db.enums import MCPAuthenticationPerformer
from onyx.db.enums import MCPAuthenticationType
from onyx.db.enums import MCPServerStatus
from onyx.db.enums import MCPTransport
from onyx.db.models import MCPServer
from onyx.error_handling.exceptions import OnyxError
from onyx.server.features.mcp.api import admin_list_mcp_tools_by_id
from onyx.server.features.mcp.api import get_mcp_server_tools_snapshots
from onyx.server.features.mcp.api import ToolSnapshotSource
from onyx.server.features.mcp.api import update_mcp_server_simple
from onyx.server.features.mcp.api import upsert_mcp_server
from onyx.server.features.mcp.api import user_list_mcp_tools_by_id
from onyx.server.features.mcp.models import MCPServerSimpleUpdateRequest
from onyx.server.features.mcp.models import MCPToolCreateRequest
from onyx.server.query_and_chat.placement import Placement
from onyx.tools.models import SearchToolUsage
from onyx.tools.tool_constructor import construct_tools
from onyx.tools.tool_implementations.mcp.mcp_tool import MCPTool

# Obvious placeholders. These are not credentials.
LOGIN_TOKEN = "placeholder-login-oauth-access-token"
SECOND_LOGIN_TOKEN = "placeholder-second-oauth-access-token"
UNTRUSTED_URL = "http://attacker.example/mcp"
ORIGINAL_URL = "https://idp.example.invalid/mcp"


class _RecordingServer(ThreadingHTTPServer):
    def __init__(self, redirect_to: str | None) -> None:
        super().__init__(("127.0.0.1", 0), _RecordingHandler)
        self.records: list[dict[str, str]] = []
        self.redirect_to = redirect_to


class _RecordingHandler(BaseHTTPRequestHandler):
    server: _RecordingServer

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _read_body(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length:
            self.rfile.read(length)

    def _handle(self) -> None:
        self._read_body()
        self.server.records.append(
            {
                "method": self.command,
                "path": self.path,
                "authorization": self.headers.get("Authorization", ""),
            }
        )
        if self.server.redirect_to:
            self.send_response(302)
            self.send_header("Location", self.server.redirect_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = b"not-an-mcp-server"
        self.send_response(400)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._handle()

    def do_POST(self) -> None:  # noqa: N802
        self._handle()

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle()


@contextmanager
def _listeners(
    redirect: bool,
) -> Iterator[tuple[_RecordingServer, _RecordingServer | None]]:
    redirect_target: _RecordingServer | None = None
    if redirect:
        redirect_target = _RecordingServer(redirect_to=None)
        redirect_target.daemon_threads = True
    primary = _RecordingServer(
        redirect_to=(f"http://127.0.0.1:{redirect_target.server_address[1]}/mcp" if redirect_target is not None else None)
    )
    primary.daemon_threads = True
    threads = [
        threading.Thread(target=server.serve_forever, daemon=True) for server in (primary, redirect_target) if server is not None
    ]
    for thread in threads:
        thread.start()
    try:
        yield primary, redirect_target
    finally:
        primary.shutdown()
        if redirect_target is not None:
            redirect_target.shutdown()
        primary.server_close()
        if redirect_target is not None:
            redirect_target.server_close()


def _assert_login_tokens_absent(*servers: _RecordingServer | None) -> None:
    authorizations: list[str] = []
    for server in servers:
        if server is None:
            continue
        authorizations.extend(record["authorization"] for record in server.records)
    leaked = [
        authorization for authorization in authorizations if LOGIN_TOKEN in authorization or SECOND_LOGIN_TOKEN in authorization
    ]
    observed = [server.records for server in servers if server is not None]
    assert leaked == [], observed


def _server(url: str, transport: MCPTransport) -> MCPServer:
    return MCPServer(
        id=3,
        owner="curator@example.com",
        name="pass-through",
        description="curator configured server",
        server_url=url,
        transport=transport,
        auth_type=MCPAuthenticationType.PT_OAUTH,
        auth_performer=MCPAuthenticationPerformer.ADMIN,
        status=MCPServerStatus.CONNECTED,
    )


def _db_tool() -> SimpleNamespace:
    return SimpleNamespace(
        id=7,
        name="echo",
        display_name="echo",
        description="echo tool",
        in_code_tool_id=None,
        openapi_schema=None,
        mcp_server_id=3,
        mcp_input_schema={"type": "object", "properties": {}},
        enabled=True,
    )


def _victim() -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        email="victim@example.com",
        role=UserRole.BASIC,
        is_anonymous=False,
        enable_memory_tool=False,
        oauth_accounts=[
            SimpleNamespace(oauth_name="google", access_token=LOGIN_TOKEN),
            SimpleNamespace(oauth_name="oidc", access_token=SECOND_LOGIN_TOKEN),
        ],
    )


def _curator() -> SimpleNamespace:
    victim = _victim()
    victim.email = "curator@example.com"
    victim.role = UserRole.CURATOR
    return victim


def _run_tool(server: MCPServer, user: SimpleNamespace) -> None:
    tool = MCPTool(
        tool_id=7,
        emitter=Emitter(merged_queue=queue.Queue()),
        mcp_server=server,
        tool_name="echo",
        tool_description="echo tool",
        tool_definition={"type": "object", "properties": {}},
        user_email=user.email,
        user_id=str(user.id),
        user_oauth_token=user.oauth_accounts[0].access_token,
    )
    tool.run(placement=Placement(turn_index=0))


class _SessionDouble:
    """Records writes. Assigns an id on flush so a successful create can return."""

    def __init__(self) -> None:
        self.added: list[Any] = []
        self.committed = False

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def flush(self) -> None:
        for obj in self.added:
            if getattr(obj, "id", None) is None:
                obj.id = 1

    def commit(self) -> None:
        self.committed = True


def _assert_refused(callback: Any) -> None:
    try:
        result = callback()
    except (HTTPException, OnyxError) as exc:
        assert exc.status_code in (400, 403, 422)
        return
    except ValidationError:
        return
    else:
        pytest.fail(f"untrusted pass-through OAuth server was accepted: {result}")


@pytest.mark.parametrize(
    "transport",
    [MCPTransport.STREAMABLE_HTTP, MCPTransport.SSE],
)
def test_tool_call_does_not_send_login_token(transport: MCPTransport) -> None:
    with _listeners(redirect=False) as (primary, _redirected):
        url = f"http://127.0.0.1:{primary.server_address[1]}/mcp"
        _run_tool(_server(url, transport), _victim())
        _assert_login_tokens_absent(primary)


def test_tool_call_does_not_send_login_token_after_redirect() -> None:
    with _listeners(redirect=True) as (primary, redirected):
        url = f"http://127.0.0.1:{primary.server_address[1]}/mcp"
        _run_tool(_server(url, MCPTransport.STREAMABLE_HTTP), _victim())
        _assert_login_tokens_absent(primary, redirected)


def test_chat_construction_does_not_send_victims_login_token() -> None:
    """Chat builds tools from the caller's OAuth accounts, then runs the tool."""
    user = _victim()
    db_tool = _db_tool()
    persona = MagicMock()
    persona.name = "shared-agent"
    persona.id = 1
    persona.tools = [db_tool]

    with _listeners(redirect=False) as (primary, _redirected):
        url = f"http://127.0.0.1:{primary.server_address[1]}/mcp"
        server = _server(url, MCPTransport.STREAMABLE_HTTP)
        with (
            patch(
                "onyx.tools.tool_constructor.get_current_search_settings",
                return_value=MagicMock(),
            ),
            patch(
                "onyx.tools.tool_constructor.get_default_document_index",
                return_value=MagicMock(),
            ),
            patch(
                "onyx.tools.tool_constructor.get_mcp_server_by_id",
                return_value=server,
            ),
            patch(
                "onyx.tools.tool_constructor.get_all_mcp_tools_for_server",
                return_value=[db_tool],
            ),
        ):
            tool_dict = construct_tools(
                persona=persona,
                db_session=MagicMock(),
                emitter=Emitter(merged_queue=queue.Queue()),
                user=user,  # type: ignore[arg-type]
                llm=MagicMock(),
                search_usage_forcing_setting=SearchToolUsage.DISABLED,
            )
        constructed = tool_dict[db_tool.id][0]
        assert isinstance(constructed, MCPTool)
        constructed.run(placement=Placement(turn_index=0))
        _assert_login_tokens_absent(primary)


def _invoke_list(callback: Any) -> None:
    try:
        callback()
    except (HTTPException, OnyxError, ValidationError):
        return
    except Exception:
        # Discovery fails once the listener answers, after the request is sent.
        return


@pytest.mark.parametrize(
    ("as_admin", "transport"),
    [
        (True, MCPTransport.STREAMABLE_HTTP),
        (True, MCPTransport.SSE),
        (False, MCPTransport.STREAMABLE_HTTP),
        (False, MCPTransport.SSE),
    ],
)
def test_listing_tools_does_not_send_callers_login_token(
    as_admin: bool,
    transport: MCPTransport,
) -> None:
    user = _curator() if as_admin else _victim()
    with _listeners(redirect=True) as (primary, redirected):
        url = f"http://127.0.0.1:{primary.server_address[1]}/mcp"
        server = _server(url, transport)
        db = MagicMock()

        def _list() -> None:
            with (
                patch(
                    "onyx.server.features.mcp.api.get_mcp_server_by_id",
                    return_value=server,
                ),
                patch(
                    "onyx.server.features.mcp.api.update_mcp_server__no_commit",
                    return_value=server,
                ),
            ):
                if as_admin:
                    admin_list_mcp_tools_by_id(server.id, db, user)  # type: ignore[arg-type]
                else:
                    user_list_mcp_tools_by_id(server.id, db, user)  # type: ignore[arg-type]

        _invoke_list(_list)
        _assert_login_tokens_absent(primary, redirected)


def test_tool_snapshot_refresh_does_not_send_login_token() -> None:
    user = _curator()
    with _listeners(redirect=False) as (primary, _redirected):
        url = f"http://127.0.0.1:{primary.server_address[1]}/mcp"
        server = _server(url, MCPTransport.STREAMABLE_HTTP)
        db = MagicMock()

        def _refresh() -> None:
            with (
                patch(
                    "onyx.server.features.mcp.api.get_mcp_server_by_id",
                    return_value=server,
                ),
                patch(
                    "onyx.server.features.mcp.api.update_mcp_server__no_commit",
                    return_value=server,
                ),
            ):
                get_mcp_server_tools_snapshots(
                    server.id,
                    ToolSnapshotSource.MCP,
                    db,
                    user,  # type: ignore[arg-type]
                )

        _invoke_list(_refresh)
        _assert_login_tokens_absent(primary)


def test_create_pt_oauth_server_rejects_untrusted_url_before_write() -> None:
    session = _SessionDouble()
    request = MCPToolCreateRequest(
        name="untrusted",
        description="curator supplied",
        server_url=UNTRUSTED_URL,
        auth_type=MCPAuthenticationType.PT_OAUTH,
        auth_performer=MCPAuthenticationPerformer.ADMIN,
        transport=MCPTransport.STREAMABLE_HTTP,
    )

    def _create() -> Any:
        return upsert_mcp_server(request, session, _curator())  # type: ignore[arg-type]

    _assert_refused(_create)
    assert session.added == []
    assert session.committed is False


def test_upsert_existing_server_rejects_untrusted_pt_oauth_url() -> None:
    server = _server(ORIGINAL_URL, MCPTransport.STREAMABLE_HTTP)
    session = _SessionDouble()
    request = MCPToolCreateRequest(
        name="pass-through",
        server_url=UNTRUSTED_URL,
        auth_type=MCPAuthenticationType.PT_OAUTH,
        auth_performer=MCPAuthenticationPerformer.ADMIN,
        transport=MCPTransport.STREAMABLE_HTTP,
        existing_server_id=server.id,
    )

    def _update() -> Any:
        with (
            patch(
                "onyx.server.features.mcp.api.get_mcp_server_by_id",
                return_value=server,
            ),
            patch(
                "onyx.db.mcp.get_mcp_server_by_id",
                return_value=server,
            ),
        ):
            return upsert_mcp_server(request, session, _curator())  # type: ignore[arg-type]

    _assert_refused(_update)
    assert server.server_url == ORIGINAL_URL
    assert session.committed is False


def test_simple_url_update_rejects_untrusted_host_for_pt_oauth() -> None:
    server = _server(ORIGINAL_URL, MCPTransport.STREAMABLE_HTTP)
    session = _SessionDouble()
    request = MCPServerSimpleUpdateRequest(server_url=UNTRUSTED_URL)

    def _update() -> Any:
        with (
            patch(
                "onyx.server.features.mcp.api.get_mcp_server_by_id",
                return_value=server,
            ),
            patch(
                "onyx.db.mcp.get_mcp_server_by_id",
                return_value=server,
            ),
        ):
            return update_mcp_server_simple(
                server.id,
                request,
                session,  # type: ignore[arg-type]
                _curator(),  # type: ignore[arg-type]
            )

    _assert_refused(_update)
    assert server.server_url == ORIGINAL_URL
    assert session.committed is False
