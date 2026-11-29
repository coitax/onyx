"""Urlencoded form limits must be enforced on every request.form() path.

Starlette's Request.form() takes max_fields and max_part_size, and multipart
bodies honor them. application/x-www-form-urlencoded bodies in starlette 0.49.3
do not: FormParser is constructed without those limits, and python-multipart's
QuerystringParser is created with its default unbounded max_size.

These tests call the product code that reaches that parser and require the
same rejection starlette applies to multipart (HTTP 400, before the rest of an
oversized body is read, and before route authentication runs). They fail while
starlette 0.49.3 is installed.

Paths covered:
- POST /auth/saml/callback (AUTH_TYPE=SAML), via saml_login_callback and
  prepare_from_fastapi_request, which await request.form() with no overrides.
- POST /auth/login (default AUTH_TYPE=BASIC, and CLOUD), via FastAPI's
  OAuth2PasswordRequestForm dependency. fastapi-users mounts that class on
  the login route, and FastAPI reads it with request.form() before the
  endpoint runs.
- Form and File parameters, which FastAPI also reads with request.form()
  before dependencies. That is the entry for:
  POST /user/projects/file/upload
  POST /build/user-library/upload and POST /build/user-library/upload-zip
  POST /manage/admin/connector/{connector_id}/files/update
  POST /manage/credential/private-key
  PUT /manage/admin/credential/private-key/{credential_id}

No other request.form() call site exists in this repository.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import sys
import types
from collections.abc import Callable
from typing import Any
from typing import Generic
from typing import TypeVar
from typing import cast

import pytest
from fastapi import Depends
from fastapi import FastAPI
from fastapi import File
from fastapi import Form
from fastapi import HTTPException
from fastapi import UploadFile
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.types import Receive
from starlette.types import Scope

_A = TypeVar("_A")
_B = TypeVar("_B")


_MAX_FIELDS = int(inspect.signature(Request.form).parameters["max_fields"].default)
_MAX_PART_SIZE = int(inspect.signature(Request.form).parameters["max_part_size"].default)
_CHUNK_SIZE = 64 * 1024
_URLENCODED = "application/x-www-form-urlencoded; charset=UTF-8"


def _module(name: str, **attrs: object) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    module.__path__ = []  # type: ignore[attr-defined]
    sys.modules[name] = module
    return module


def _install_saml_import_stubs() -> None:
    """Allow onyx.server.saml to load when optional app dependencies are absent.

    The stubs replace only modules that run before request.form(). The function
    objects under test are still defined by backend/onyx/server/saml.py.
    """

    class _UserNotExists(Exception):
        pass

    class _Strategy(Generic[_A, _B]):
        pass

    class _User:
        pass

    class _UserManager:
        pass

    class _UserCreate:
        pass

    class _UserRole:
        BASIC = "basic"
        ADMIN = "admin"

    class _AuthBackend:
        @staticmethod
        def get_strategy() -> Callable[[], None]:
            return lambda: None

    class _Authenticator:
        @staticmethod
        def current_user_token(active: bool, verified: bool) -> Callable[[], None]:
            del active, verified
            return lambda: None

    class _FastAPIUsers:
        authenticator = _Authenticator()

    class _OneLogin:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("SAML toolkit invoked after urlencoded form was accepted")

    _module("fastapi_users", exceptions=types.SimpleNamespace(UserNotExists=_UserNotExists))
    _module("fastapi_users.exceptions", UserNotExists=_UserNotExists)
    _module("fastapi_users.authentication", Strategy=_Strategy)
    _module("onelogin")
    _module("onelogin.saml2")
    _module("onelogin.saml2.auth", OneLogin_Saml2_Auth=_OneLogin)
    _module("onyx.auth.schemas", UserCreate=_UserCreate, UserRole=_UserRole)
    _module(
        "onyx.auth.users",
        auth_backend=_AuthBackend(),
        fastapi_users=_FastAPIUsers(),
        get_user_manager=lambda: None,
        UserManager=_UserManager,
    )
    # Same default as backend/onyx/configs/app_configs.py WEB_DOMAIN.
    _module(
        "onyx.configs.app_configs",
        REQUIRE_EMAIL_VERIFICATION=False,
        SAML_CONF_DIR="/tmp/saml-config",
        WEB_DOMAIN="http://localhost:3000",
    )
    _module("onyx.db.auth", get_user_count=lambda: None, get_user_db=lambda: None)
    _module("onyx.db.engine.async_sql_engine", get_async_session_context_manager=lambda: None)
    _module("onyx.db.models", User=_User)
    _module("onyx.utils.logger", setup_logger=lambda: __import__("logging").getLogger("saml-test"))


def _load_saml() -> types.ModuleType:
    try:
        return importlib.import_module("onyx.server.saml")
    except ModuleNotFoundError:
        for name in list(sys.modules):
            if name == "onyx.server.saml" or name.startswith("onyx.server.saml."):
                del sys.modules[name]
        _install_saml_import_stubs()
        return importlib.import_module("onyx.server.saml")


_SAML = _load_saml()


def _body_request(body: bytes, content_type: str, *, chunk_size: int | None = None) -> tuple[Request, dict[str, int]]:
    stats = {"read": 0}
    if chunk_size is None or chunk_size >= len(body):
        chunks = [body]
    else:
        chunks = [body[index : index + chunk_size] for index in range(0, len(body), chunk_size)]
    index = 0

    async def receive() -> dict[str, Any]:
        nonlocal index
        if index >= len(chunks):
            return {"type": "http.disconnect"}
        chunk = chunks[index]
        index += 1
        stats["read"] += len(chunk)
        return {
            "type": "http.request",
            "body": chunk,
            "more_body": index < len(chunks),
        }

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/auth/saml/callback",
        "raw_path": b"/auth/saml/callback",
        "query_string": b"",
        "headers": [
            (b"content-type", content_type.encode("latin-1")),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
        "client": ("203.0.113.5", 443),
        "server": ("onyx", 80),
        "root_path": "",
        # Present on every request Starlette builds inside the application.
        # request.form() turns a parser limit error into HTTP 400 only then.
        "app": object(),
    }
    return Request(cast(Scope, scope), cast(Receive, receive)), stats


def _urlencoded_fields(count: int) -> bytes:
    return "&".join(f"field{index}=v" for index in range(count)).encode("ascii")


def _assert_limit_rejected(exc: StarletteHTTPException, phrase: str) -> None:
    assert exc.status_code == 400, exc.detail
    assert phrase in str(exc.detail).lower(), exc.detail


def test_saml_callback_rejects_urlencoded_over_max_fields() -> None:
    """An anonymous POST /auth/saml/callback must not parse past max_fields."""
    body = _urlencoded_fields(_MAX_FIELDS + 1)
    request, _stats = _body_request(body, _URLENCODED)

    async def _call() -> None:
        await _SAML.saml_login_callback(request, strategy=cast(Any, None), user_manager=cast(Any, None))

    with pytest.raises(StarletteHTTPException) as caught:
        asyncio.run(_call())
    _assert_limit_rejected(caught.value, "too many fields")


def test_saml_prepare_rejects_oversized_urlencoded_field_before_reading_the_rest() -> None:
    """max_part_size must abort a urlencoded field before the remainder is read."""
    value_size = _MAX_PART_SIZE * 3
    body = b"SAMLResponse=" + (b"A" * value_size)
    request, stats = _body_request(body, _URLENCODED, chunk_size=_CHUNK_SIZE)

    async def _call() -> dict[str, Any]:
        return await _SAML.prepare_from_fastapi_request(request)

    with pytest.raises(StarletteHTTPException) as caught:
        asyncio.run(_call())
    _assert_limit_rejected(caught.value, "exceeded maximum size")
    assert stats["read"] < len(body), (
        f"parser read {stats['read']} of {len(body)} bytes before rejecting; the part-size limit must stop the read"
    )


def test_saml_prepare_accepts_urlencoded_within_default_limits() -> None:
    body = b"SAMLResponse=ok&RelayState=%2Fchat"
    request, _stats = _body_request(body, _URLENCODED)

    async def _call() -> dict[str, Any]:
        return await _SAML.prepare_from_fastapi_request(request)

    parsed = asyncio.run(_call())
    assert parsed["post_data"]["SAMLResponse"] == "ok"
    assert parsed["post_data"]["RelayState"] == "/chat"


def test_multipart_over_max_fields_is_rejected() -> None:
    """Multipart already enforces max_fields. This pins that behavior."""
    boundary = "----onyxbound"
    chunks: list[bytes] = []
    for index in range(_MAX_FIELDS + 1):
        chunks.append((f'--{boundary}\r\nContent-Disposition: form-data; name="field{index}"\r\n\r\nv\r\n').encode("ascii"))
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    body = b"".join(chunks)
    request, _stats = _body_request(body, f"multipart/form-data; boundary={boundary}")

    async def _call() -> None:
        await request.form()

    with pytest.raises(StarletteHTTPException) as caught:
        asyncio.run(_call())
    _assert_limit_rejected(caught.value, "too many fields")


def _limit_detail(response_text: str) -> str:
    return response_text.lower()


def test_login_form_rejects_urlencoded_over_max_fields() -> None:
    """POST /auth/login uses OAuth2PasswordRequestForm, which calls request.form()."""
    app = FastAPI()

    @app.post("/auth/login")
    async def login(
        request: Request,
        credentials: OAuth2PasswordRequestForm = Depends(),
    ) -> dict[str, str]:
        del request
        return {"username": credentials.username}

    client = TestClient(app)
    fields = [f"extra{index}=1" for index in range(_MAX_FIELDS)]
    fields.extend(["username=person", "password=x"])
    response = client.post(
        "/auth/login",
        content="&".join(fields),
        headers={"content-type": _URLENCODED},
    )
    assert response.status_code == 400, response.text
    assert "too many fields" in _limit_detail(response.text)


def test_form_upload_rejects_urlencoded_before_authorization() -> None:
    """File/Form routes parse the body before their user dependency runs."""
    app = FastAPI()
    calls = {"auth": 0}

    async def require_user() -> str:
        calls["auth"] += 1
        raise HTTPException(status_code=401, detail="unauthorized")

    @app.post("/upload")
    async def upload(
        uploaded: UploadFile | None = File(None),
        path: str = Form("/"),
        user: str = Depends(require_user),
    ) -> dict[str, str]:
        del uploaded, user
        return {"path": path}

    client = TestClient(app)
    response = client.post(
        "/upload",
        content=_urlencoded_fields(_MAX_FIELDS + 1).decode("ascii"),
        headers={"content-type": _URLENCODED},
    )
    assert response.status_code == 400, response.text
    assert "too many fields" in _limit_detail(response.text)
    assert calls["auth"] == 0, "authorization ran after an unlimited urlencoded parse"
