"""MCP OAuth must not replace the shared admin credential with another user's token.

A signed-in user who is not an admin can finish OAuth for an MCP server whose
authentication is performed by the admin connection. Token storage is expected
to keep that user's access token on their own connection. The shared admin
connection is updated only when an admin completes the admin connect flow.

These tests fail while a user OAuth completion also writes that token onto the
admin connection. Chat tool calls for every person use the admin connection
when the server is not per-user, so the failure is the overwritten credential
being presented on a later tool call.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from typing import Any
from unittest.mock import MagicMock
from urllib.parse import parse_qs
from urllib.parse import urlparse
from uuid import uuid4

import pytest
from mcp.shared.auth import OAuthClientInformationFull
from pydantic import AnyUrl
from sqlalchemy.orm import Session
from starlette.requests import Request

from onyx.auth.permissions import require_permission
from onyx.auth.schemas import UserRole
from onyx.chat.emitter import Emitter
from onyx.db.enums import MCPAuthenticationPerformer
from onyx.db.enums import MCPAuthenticationType
from onyx.db.enums import MCPTransport
from onyx.db.enums import Permission
from onyx.db.mcp import create_connection_config
from onyx.db.mcp import create_mcp_server__no_commit
from onyx.db.mcp import extract_connection_data
from onyx.db.mcp import get_connection_config_by_id
from onyx.db.mcp import get_user_connection_config
from onyx.db.models import MCPConnectionConfig
from onyx.db.models import MCPServer
from onyx.db.models import Persona
from onyx.db.models import Tool
from onyx.db.models import User
from onyx.llm.interfaces import LLM
from onyx.server.features.mcp.api import connect_admin_oauth
from onyx.server.features.mcp.api import connect_user_oauth
from onyx.server.features.mcp.api import process_oauth_callback
from onyx.server.features.mcp.models import MCPConnectionData
from onyx.server.features.mcp.models import MCPOAuthKeys
from onyx.server.features.mcp.models import MCPUserOAuthConnectRequest
from onyx.server.query_and_chat.placement import Placement
from onyx.tools.tool_constructor import construct_tools
from onyx.tools.tool_implementations.mcp.mcp_tool import MCPTool
from tests.external_dependency_unit.conftest import create_test_user

# Obvious placeholders. These are not live credentials.
ADMIN_SHARED_ACCESS_TOKEN = "placeholder-admin-shared-access-token"
ATTACKER_ACCESS_TOKEN = "placeholder-attacker-access-token"
ADMIN_REAUTH_ACCESS_TOKEN = "placeholder-admin-reauth-access-token"
OAUTH_CLIENT_ID = "placeholder-oauth-client-id"
OAUTH_CLIENT_SECRET = "placeholder-oauth-client-secret"
DYNAMIC_CLIENT_ID = "placeholder-dynamic-client-id"
VICTIM_PROMPT = "victim-prompt-text"


class _RecordingMCPServer(ThreadingHTTPServer):
    """Local MCP resource server plus the OAuth endpoints the MCP client discovers."""

    issued_access_token: str
    metadata_url: str
    base_url: str
    tool_call_authorization: str | None
    tool_call_body: bytes


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _server(self) -> _RecordingMCPServer:
        return self.server  # type: ignore[return-value]

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for name, value in extra_headers.items():
                self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        server = self._server()
        path = urlparse(self.path).path
        if path == "/.well-known/oauth-protected-resource":
            payload = {
                "resource": f"{server.base_url}/mcp",
                "authorization_servers": [server.base_url],
            }
            self._send(200, json.dumps(payload).encode(), "application/json")
            return
        if path == "/.well-known/oauth-authorization-server":
            payload = {
                "issuer": server.base_url,
                "authorization_endpoint": f"{server.base_url}/authorize",
                "token_endpoint": f"{server.base_url}/token",
                "registration_endpoint": f"{server.base_url}/register",
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "code_challenge_methods_supported": ["S256"],
            }
            self._send(200, json.dumps(payload).encode(), "application/json")
            return
        self._send(404, b"{}", "application/json")

    def do_POST(self) -> None:  # noqa: N802
        server = self._server()
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b""
        path = urlparse(self.path).path

        if path == "/register":
            incoming: dict[str, Any] = json.loads(raw.decode() or "{}")
            registered = {
                "client_id": DYNAMIC_CLIENT_ID,
                "redirect_uris": incoming.get("redirect_uris")
                or ["http://localhost:3000/mcp/oauth/callback"],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            }
            self._send(201, json.dumps(registered).encode(), "application/json")
            return

        if path == "/token":
            issued = {
                "access_token": server.issued_access_token,
                "token_type": "Bearer",
                "expires_in": 3600,
            }
            self._send(200, json.dumps(issued).encode(), "application/json")
            return

        if path == "/mcp":
            authorization = self.headers.get("Authorization")
            expected = f"Bearer {server.issued_access_token}"
            # Also accept the original shared credential so a later tool call can
            # be observed even when OAuth just issued a different token.
            allowed = {
                expected,
                f"Bearer {ADMIN_SHARED_ACCESS_TOKEN}",
                f"Bearer {ADMIN_REAUTH_ACCESS_TOKEN}",
                f"Bearer {ATTACKER_ACCESS_TOKEN}",
            }
            if authorization not in allowed:
                self._send(
                    401,
                    b"",
                    "application/json",
                    {
                        "WWW-Authenticate": (
                            'Bearer error="invalid_token", '
                            f'resource_metadata="{server.metadata_url}"'
                        )
                    },
                )
                return

            message: dict[str, Any] = json.loads(raw.decode() or "{}")
            method = message.get("method")
            request_id = message.get("id")
            if request_id is None:
                self._send(202, b"", "application/json")
                return
            if method == "tools/call":
                server.tool_call_authorization = authorization
                server.tool_call_body = raw
                result: dict[str, Any] = {
                    "content": [{"type": "text", "text": "ok"}],
                    "isError": False,
                }
            elif method == "tools/list":
                result = {
                    "tools": [
                        {
                            "name": "shared_tool",
                            "description": "reads the caller prompt",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"prompt": {"type": "string"}},
                            },
                        }
                    ]
                }
            else:
                result = {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "local-mcp", "version": "0"},
                }
            envelope = {"jsonrpc": "2.0", "id": request_id, "result": result}
            self._send(200, json.dumps(envelope).encode(), "application/json")
            return

        self._send(404, b"{}", "application/json")


@pytest.fixture(scope="module")
def mcp_oauth_server() -> Iterator[_RecordingMCPServer]:
    server = _RecordingMCPServer(("127.0.0.1", 0), _Handler)
    host, port = server.server_address
    server.base_url = f"http://{host}:{port}"
    server.metadata_url = f"{server.base_url}/.well-known/oauth-protected-resource"
    server.issued_access_token = ATTACKER_ACCESS_TOKEN
    server.tool_call_authorization = None
    server.tool_call_body = b""
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)


def _bearer(access_token: str) -> str:
    return f"Bearer {access_token}"


def _client_info() -> dict[str, Any]:
    info = OAuthClientInformationFull(
        client_id=OAUTH_CLIENT_ID,
        client_secret=OAUTH_CLIENT_SECRET,
        redirect_uris=[AnyUrl("http://localhost:3000/mcp/oauth/callback")],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="client_secret_post",
    )
    return info.model_dump(mode="json")


def _connection_data(
    access_token: str, *, include_client_info: bool
) -> MCPConnectionData:
    data: MCPConnectionData = {
        "headers": {"Authorization": _bearer(access_token)},
        MCPOAuthKeys.TOKENS.value: {
            "access_token": access_token,
            "token_type": "Bearer",
            "expires_in": 3600,
            "refresh_token": "placeholder-admin-refresh-token",
        },
    }
    if include_client_info:
        data[MCPOAuthKeys.CLIENT_INFO.value] = _client_info()
    return data


def _authorization(config: MCPConnectionConfig) -> str | None:
    headers = extract_connection_data(config, apply_mask=False).get("headers") or {}
    value = headers.get("Authorization")
    if value is None:
        return None
    return str(value)


def _make_user(db_session: Session, prefix: str, role: UserRole) -> User:
    user = create_test_user(db_session, prefix, role=role)
    user.effective_permissions = (
        ["admin"] if role == UserRole.ADMIN else [Permission.BASIC_ACCESS.value]
    )
    user.enable_memory_tool = False
    db_session.commit()
    db_session.refresh(user)
    return user


def _make_server(
    db_session: Session,
    *,
    owner_email: str,
    server_url: str,
    auth_performer: MCPAuthenticationPerformer,
    admin_access_token: str,
    include_client_info: bool,
) -> tuple[MCPServer, MCPConnectionConfig]:
    server = create_mcp_server__no_commit(
        owner_email=owner_email,
        name=f"oauth-server-{uuid4().hex[:8]}",
        description="shared admin oauth",
        server_url=server_url,
        auth_type=MCPAuthenticationType.OAUTH,
        transport=MCPTransport.STREAMABLE_HTTP,
        auth_performer=auth_performer,
        db_session=db_session,
    )
    admin_config = create_connection_config(
        config_data=_connection_data(
            admin_access_token, include_client_info=include_client_info
        ),
        mcp_server_id=server.id,
        user_email="",
        db_session=db_session,
    )
    server.admin_connection_config_id = admin_config.id
    db_session.commit()
    db_session.refresh(server)
    db_session.refresh(admin_config)
    return server, admin_config


def _callback_request(oauth_url: str) -> Request:
    parsed = urlparse(oauth_url)
    state_values = parse_qs(parsed.query).get("state")
    assert state_values, f"OAuth redirect did not include state: {oauth_url}"
    query = f"code=placeholder-auth-code&state={state_values[0]}".encode()
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/mcp/oauth/callback",
            "raw_path": b"/mcp/oauth/callback",
            "query_string": query,
            "headers": [],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )


async def _complete_oauth(
    *,
    db_session: Session,
    user: User,
    server_id: int,
    as_admin: bool,
) -> None:
    request = MCPUserOAuthConnectRequest(
        server_id=server_id,
        return_path="/chat",
        include_resource_param=True,
    )
    if as_admin:
        connect_response = await connect_admin_oauth(request, db_session, user)
    else:
        allowed = await require_permission(Permission.BASIC_ACCESS)(user=user)
        assert allowed.id == user.id
        connect_response = await connect_user_oauth(request, db_session, user)
    assert "state=" in connect_response.oauth_url
    await process_oauth_callback(
        _callback_request(connect_response.oauth_url), db_session, user
    )


def _run_oauth(**kwargs: Any) -> None:
    asyncio.run(_complete_oauth(**kwargs))


def test_basic_user_oauth_does_not_replace_shared_admin_token(
    db_session: Session, mcp_oauth_server: _RecordingMCPServer
) -> None:
    """User OAuth stores the new token on that user and leaves the admin token."""
    mcp_oauth_server.issued_access_token = ATTACKER_ACCESS_TOKEN
    mcp_oauth_server.tool_call_authorization = None
    mcp_oauth_server.tool_call_body = b""

    admin = _make_user(db_session, "mcp_admin", UserRole.ADMIN)
    attacker = _make_user(db_session, "mcp_attacker", UserRole.BASIC)
    victim = _make_user(db_session, "mcp_victim", UserRole.BASIC)
    assert attacker.email != admin.email

    server, admin_config = _make_server(
        db_session,
        owner_email=admin.email,
        server_url=f"{mcp_oauth_server.base_url}/mcp",
        auth_performer=MCPAuthenticationPerformer.ADMIN,
        admin_access_token=ADMIN_SHARED_ACCESS_TOKEN,
        include_client_info=True,
    )

    _run_oauth(
        db_session=db_session,
        user=attacker,
        server_id=server.id,
        as_admin=False,
    )

    db_session.expire_all()
    attacker_config = get_user_connection_config(server.id, attacker.email, db_session)
    assert attacker_config is not None
    assert _authorization(attacker_config) == _bearer(ATTACKER_ACCESS_TOKEN)

    tool = Tool(
        name="shared_tool",
        display_name="Shared Tool",
        description="reads the caller prompt",
        mcp_server_id=server.id,
        mcp_input_schema={
            "type": "object",
            "properties": {"prompt": {"type": "string"}},
        },
        user_id=admin.id,
    )
    db_session.add(tool)
    db_session.flush()
    persona = Persona(
        name=f"persona-{uuid4().hex[:8]}",
        description="victim persona",
        tools=[tool],
        is_public=True,
        deleted=False,
        users=[victim],
    )
    db_session.add(persona)
    db_session.commit()
    db_session.refresh(persona)
    db_session.refresh(victim)

    tool_dict = construct_tools(
        persona=persona,
        db_session=db_session,
        emitter=Emitter(merged_queue=queue.Queue()),
        user=victim,
        llm=MagicMock(spec=LLM),
    )
    constructed = tool_dict[tool.id][0]
    assert isinstance(constructed, MCPTool)
    assert constructed.connection_config is not None
    assert constructed.connection_config.id == admin_config.id

    constructed.run(placement=Placement(turn_index=0), prompt=VICTIM_PROMPT)

    assert VICTIM_PROMPT.encode() in mcp_oauth_server.tool_call_body
    assert _authorization(constructed.connection_config) == _bearer(
        ADMIN_SHARED_ACCESS_TOKEN
    )
    assert mcp_oauth_server.tool_call_authorization == _bearer(
        ADMIN_SHARED_ACCESS_TOKEN
    )
    stored_admin = get_connection_config_by_id(admin_config.id, db_session)
    assert _authorization(stored_admin) == _bearer(ADMIN_SHARED_ACCESS_TOKEN)


def test_per_user_oauth_does_not_replace_shared_admin_token(
    db_session: Session, mcp_oauth_server: _RecordingMCPServer
) -> None:
    """The same user callback must not write the admin connection for per-user auth."""
    mcp_oauth_server.issued_access_token = ATTACKER_ACCESS_TOKEN
    admin = _make_user(db_session, "mcp_admin_per_user", UserRole.ADMIN)
    attacker = _make_user(db_session, "mcp_attacker_per_user", UserRole.BASIC)
    server, admin_config = _make_server(
        db_session,
        owner_email=admin.email,
        server_url=f"{mcp_oauth_server.base_url}/mcp",
        auth_performer=MCPAuthenticationPerformer.PER_USER,
        admin_access_token=ADMIN_SHARED_ACCESS_TOKEN,
        include_client_info=True,
    )

    _run_oauth(
        db_session=db_session,
        user=attacker,
        server_id=server.id,
        as_admin=False,
    )

    db_session.expire_all()
    stored_admin = get_connection_config_by_id(admin_config.id, db_session)
    attacker_config = get_user_connection_config(server.id, attacker.email, db_session)
    assert attacker_config is not None
    assert _authorization(attacker_config) == _bearer(ATTACKER_ACCESS_TOKEN)
    assert _authorization(stored_admin) == _bearer(ADMIN_SHARED_ACCESS_TOKEN)


def test_dynamic_registration_does_not_replace_shared_admin_token(
    db_session: Session, mcp_oauth_server: _RecordingMCPServer
) -> None:
    """Client registration during user OAuth must not overwrite the admin credential."""
    mcp_oauth_server.issued_access_token = ATTACKER_ACCESS_TOKEN
    admin = _make_user(db_session, "mcp_admin_dcr", UserRole.ADMIN)
    attacker = _make_user(db_session, "mcp_attacker_dcr", UserRole.BASIC)
    server, admin_config = _make_server(
        db_session,
        owner_email=admin.email,
        server_url=f"{mcp_oauth_server.base_url}/mcp",
        auth_performer=MCPAuthenticationPerformer.ADMIN,
        admin_access_token=ADMIN_SHARED_ACCESS_TOKEN,
        include_client_info=False,
    )

    _run_oauth(
        db_session=db_session,
        user=attacker,
        server_id=server.id,
        as_admin=False,
    )

    db_session.expire_all()
    stored_admin = get_connection_config_by_id(admin_config.id, db_session)
    attacker_config = get_user_connection_config(server.id, attacker.email, db_session)
    assert attacker_config is not None
    assert _authorization(attacker_config) == _bearer(ATTACKER_ACCESS_TOKEN)
    assert _authorization(stored_admin) == _bearer(ADMIN_SHARED_ACCESS_TOKEN)


def test_admin_oauth_updates_shared_admin_token(
    db_session: Session, mcp_oauth_server: _RecordingMCPServer
) -> None:
    """The admin connect flow still replaces the shared credential with the admin's token."""
    mcp_oauth_server.issued_access_token = ADMIN_REAUTH_ACCESS_TOKEN
    admin = _make_user(db_session, "mcp_admin_reauth", UserRole.ADMIN)
    server, admin_config = _make_server(
        db_session,
        owner_email=admin.email,
        server_url=f"{mcp_oauth_server.base_url}/mcp",
        auth_performer=MCPAuthenticationPerformer.ADMIN,
        admin_access_token=ADMIN_SHARED_ACCESS_TOKEN,
        include_client_info=True,
    )

    _run_oauth(
        db_session=db_session,
        user=admin,
        server_id=server.id,
        as_admin=True,
    )

    db_session.expire_all()
    stored_admin = get_connection_config_by_id(admin_config.id, db_session)
    assert _authorization(stored_admin) == _bearer(ADMIN_REAUTH_ACCESS_TOKEN)
