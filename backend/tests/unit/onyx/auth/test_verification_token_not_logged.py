"""Verification tokens must not be written to application logs.

The public verify endpoint accepts the same token that
``UserManager.on_after_request_verify`` emails. These tests fail while that
token is also written to the log, and pass once the log line no longer
contains it.
"""

import logging
import uuid
from collections.abc import AsyncGenerator
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi_users.manager import VERIFY_USER_TOKEN_AUDIENCE
from fastapi_users.manager import generate_jwt

import onyx.auth.users as users
from onyx.auth.schemas import UserRead
from onyx.auth.schemas import UserRole
from onyx.auth.users import UserManager
from onyx.auth.users import double_check_user
from onyx.auth.users import get_user_manager
from onyx.configs.constants import AuthType
from onyx.server.auth_check import PUBLIC_ENDPOINT_SPECS
from onyx.server.middleware.rate_limiting import get_auth_rate_limiters
from onyx.server.utils import BasicAuthenticationError


class _VerificationAccount:
    """In-memory account with the attributes the verify flow reads and writes."""

    def __init__(self, email: str) -> None:
        self.id: uuid.UUID = uuid.uuid4()
        self.email: str = email
        self.is_active: bool = True
        self.is_superuser: bool = False
        self.is_verified: bool = False
        self.role: UserRole = UserRole.BASIC
        self.oidc_expiry: datetime | None = None
        self.hashed_password: str = "placeholder-hash"


class _MemoryUserDatabase:
    """Stand-in for ``SQLAlchemyUserDatabase`` on the single-tenant lookup path.

    ``UserManager.get_by_email`` opens a tenant session and, when
    ``MULTI_TENANT`` is false, loads the user with ``self.user_db.get_by_email``.
    ``BaseUserManager._update`` then persists ``is_verified`` through
    ``self.user_db.update``. Neither call changes the verification token.
    """

    def __init__(self, account: _VerificationAccount) -> None:
        self.account = account

    async def get_by_email(self, email: str) -> _VerificationAccount | None:
        if email == self.account.email:
            return self.account
        return None

    async def update(self, user: _VerificationAccount, update_dict: dict[str, Any]) -> _VerificationAccount:
        for field, value in update_dict.items():
            setattr(user, field, value)
        return user


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@asynccontextmanager
async def _unused_tenant_session(*_args: Any, **_kwargs: Any) -> AsyncIterator[None]:
    """Replace the tenant DB session. The token is not read from that session."""
    yield None


def _messages(records: list[logging.LogRecord]) -> list[str]:
    return [record.getMessage() for record in records]


@pytest.mark.asyncio
async def test_public_verify_token_is_not_written_to_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unauthenticated caller can submit the emailed token to /auth/verify.

    The token that marks the account verified must not appear in any log
    record. The user id may still be logged, at a level the default INFO
    configuration emits (NOTICE is above INFO).
    """
    account = _VerificationAccount("target@example.com")
    manager = UserManager(_MemoryUserDatabase(account))  # type: ignore[arg-type]

    issued: list[str] = []

    def spy_generate_jwt(
        data: dict[str, Any],
        secret: Any,
        lifetime_seconds: int | None = None,
        algorithm: str = "HS256",
    ) -> str:
        token = generate_jwt(data, secret, lifetime_seconds, algorithm)
        if data.get("aud") == VERIFY_USER_TOKEN_AUDIENCE:
            issued.append(token)
        return token

    emailed_bodies: list[str] = []

    def capture_send_email(
        _user_email: str,
        _subject: str,
        html_body: str,
        text_body: str,
        mail_from: str = "",
        inline_png: tuple[str, bytes] | None = None,
    ) -> None:
        del mail_from, inline_png
        emailed_bodies.append(html_body)
        emailed_bodies.append(text_body)

    async def override_get_user_manager() -> AsyncGenerator[UserManager, None]:
        yield manager

    # Deployments that issue verification email must set this. The placeholder
    # stands in for that configured value; the test never prints it.
    monkeypatch.setattr(
        UserManager,
        "verification_token_secret",
        "placeholder-user-auth-secret-for-tests",
    )
    monkeypatch.setattr(users, "get_async_session_context_manager", _unused_tenant_session)
    monkeypatch.setattr(users, "get_user_count", _user_count)
    monkeypatch.setattr(users, "MULTI_TENANT", False)
    monkeypatch.setattr(users, "AUTH_TYPE", AuthType.BASIC)
    monkeypatch.setattr(users, "REQUIRE_EMAIL_VERIFICATION", True)
    monkeypatch.setattr(
        "onyx.auth.disposable_email_validator.DISPOSABLE_EMAIL_DOMAINS_URL",
        "",
    )
    monkeypatch.setattr("fastapi_users.manager.generate_jwt", spy_generate_jwt)
    # send_user_verification_email looks up send_email in email_utils.
    monkeypatch.setattr("onyx.auth.email_utils.send_email", capture_send_email)

    application = FastAPI()
    application.include_router(
        users.fastapi_users.get_verify_router(UserRead),
        prefix="/auth",
        tags=["auth"],
        dependencies=get_auth_rate_limiters(),
    )
    application.dependency_overrides[get_user_manager] = override_get_user_manager

    assert ("/auth/request-verify-token", {"POST"}) in PUBLIC_ENDPOINT_SPECS
    assert ("/auth/verify", {"POST"}) in PUBLIC_ENDPOINT_SPECS
    verify_route = next(route for route in application.routes if getattr(route, "path", None) == "/auth/verify")
    dependency_calls = [
        dependency.call
        for dependency in verify_route.dependant.dependencies  # type: ignore[attr-defined]
    ]
    assert users.current_user not in dependency_calls
    assert users.current_limited_user not in dependency_calls

    with pytest.raises(BasicAuthenticationError):
        await double_check_user(account)  # type: ignore[arg-type]

    capture = _LogCapture()
    underlying = users.logger.logger
    previous_level = underlying.level
    underlying.setLevel(logging.DEBUG)
    underlying.addHandler(capture)
    verification_token = ""
    try:
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            request_response = await client.post(
                "/auth/request-verify-token",
                json={"email": account.email},
            )
            assert request_response.status_code == 202
            assert len(issued) == 1
            verification_token = issued[0]
            assert any(verification_token in body for body in emailed_bodies)

            verify_response = await client.post(
                "/auth/verify",
                json={"token": verification_token},
            )
    finally:
        underlying.removeHandler(capture)
        underlying.setLevel(previous_level)

    assert verify_response.status_code == 200
    assert verify_response.json()["is_verified"] is True
    assert account.is_verified is True
    verified_user = await double_check_user(account)  # type: ignore[arg-type]
    assert verified_user.is_verified is True

    messages = _messages(capture.records)
    assert any(str(account.id) in message for message in messages)
    assert any(str(account.id) in record.getMessage() and record.levelno >= logging.INFO for record in capture.records)
    leaked = any(verification_token in message for message in messages)
    assert not leaked, "verification token was written to application logs"


async def _user_count() -> int:
    """``on_after_request_verify`` only uses the count to choose the email copy."""
    return 2
