"""Connector OAuth state must be bound to the user who started the flow.

These tests exercise ``oauth_authorize`` and ``oauth_callback`` for Linear,
the OAuth connector this router actually registers, through the FastAPI
router. They fail while the callback accepts a ``state`` that was issued to a
different signed-in user, keeps that state after a successful exchange, or
stores the provider token as ``admin_public``.

Egnyte defines the same ``OAuthConnector`` methods, but its package has no
``__init__.py``, so startup discovery never loads it and
``/connector/oauth/callback/egnyte`` is not a live route. These tests do not
cover that class.

Contract for a fix:

* Persist the initiating user id in the OAuth state. The callback rejects the
  request, before exchanging the code and before inserting a credential, unless
  the signed-in user is that initiator. A second read of the state must not
  attach the credential to a different user.
* Delete the state when it is consumed. Replaying the callback does not create
  another credential.
* ``admin_public`` is true only when the initiator's role is ``UserRole.ADMIN``
  and the authorize request included the query parameter ``admin_public=true``.
  A basic user cannot set that flag.

The provider token endpoint is replaced with a response built from
``requests.Response``. No live provider is contacted.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from typing import Any
from unittest.mock import MagicMock
from unittest.mock import patch
from urllib.parse import parse_qs
from urllib.parse import urlparse
from uuid import UUID
from uuid import uuid4

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from onyx.auth.schemas import UserRole
from onyx.auth.users import current_user
from onyx.configs.constants import DocumentSource
from onyx.db.engine.sql_engine import get_session
from onyx.db.enums import Permission
from onyx.db.models import Credential
from onyx.db.models import User
from onyx.error_handling.exceptions import register_onyx_exception_handlers
from onyx.server.documents.standard_oauth import router as standard_oauth_router
from onyx.utils.sensitive import SensitiveValue


PROVIDER_TOKEN = "placeholder-provider-token"
AUTH_CODE = "placeholder-auth-code"
RETURN_URL = "http://localhost/admin/connectors/return"


class MemoryRedis:
    """In-memory stand-in for the Redis commands this flow uses.

    ``set`` stores the value as bytes, ``get`` returns those bytes or ``None``,
    and ``delete`` removes the key. That is the contract
    ``oauth_authorize`` / ``oauth_callback`` rely on. When ``swap_after_read``
    is set, the second and later reads replace one byte string with another so
    a check-then-read-again fix cannot act on a different user id.
    """

    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.reads: dict[str, int] = {}
        self.swap_after_read: tuple[bytes, bytes] | None = None

    def set(
        self,
        name: str,
        value: str | bytes,
        ex: int | None = None,
        **kwargs: Any,
    ) -> bool:
        del ex, kwargs
        raw = value.encode() if isinstance(value, str) else value
        self.values[name] = raw
        return True

    def get(self, name: str) -> bytes | None:
        raw = self.values.get(name)
        if raw is None:
            return None
        count = self.reads.get(name, 0) + 1
        self.reads[name] = count
        if count >= 2 and self.swap_after_read is not None:
            old, new = self.swap_after_read
            return raw.replace(old, new)
        return raw

    def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            if self.values.pop(name, None) is not None:
                removed += 1
        return removed


class RecordingSession:
    """Records credential inserts. ``create_credential`` commits through this."""

    def __init__(self) -> None:
        self.added: list[object] = []
        self.commits = 0
        self._next_id = 1

    def add(self, obj: object) -> None:
        self.added.append(obj)

    def add_all(self, objs: list[object]) -> None:
        self.added.extend(list(objs))

    def flush(self) -> None:
        for obj in self.added:
            if isinstance(obj, Credential) and obj.id is None:
                obj.id = self._next_id
                self._next_id += 1

    def commit(self) -> None:
        self.commits += 1

    def expire(self, obj: object) -> None:
        del obj

    def credentials(self) -> list[Credential]:
        return [obj for obj in self.added if isinstance(obj, Credential)]


def _user(role: UserRole, permissions: list[str]) -> MagicMock:
    user = MagicMock(spec=User)
    user.id = uuid4()
    user.role = role
    user.effective_permissions = permissions
    user.is_anonymous = False
    user.email = "placeholder@example.com"
    user.is_active = True
    user.is_verified = True
    return user


def _basic_user() -> MagicMock:
    return _user(UserRole.BASIC, [Permission.BASIC_ACCESS.value])


def _admin_user() -> MagicMock:
    return _user(UserRole.ADMIN, [Permission.FULL_ADMIN_PANEL_ACCESS.value])


def _credential_dict(credential: Credential) -> dict[str, Any]:
    raw = credential.credential_json
    if isinstance(raw, SensitiveValue):
        value = raw.get_value(apply_mask=False)
    else:
        value = raw
    assert isinstance(value, dict)
    return value


def _provider_response(url: str) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response.url = url
    response._content = json.dumps({"access_token": PROVIDER_TOKEN}).encode()
    response.headers["Content-Type"] = "application/json"
    return response


class OAuthFlow:
    def __init__(self) -> None:
        self.redis = MemoryRedis()
        self.session = RecordingSession()
        self.actor: MagicMock = _basic_user()
        self.token_calls: list[tuple[str, str]] = []

        app = FastAPI()
        register_onyx_exception_handlers(app)
        app.include_router(standard_oauth_router)

        def override_current_user() -> MagicMock:
            return self.actor

        def override_get_session() -> Generator[RecordingSession, None, None]:
            yield self.session

        app.dependency_overrides[current_user] = override_current_user
        app.dependency_overrides[get_session] = override_get_session
        self.client = TestClient(app)

    def authorize(
        self,
        source: DocumentSource,
        *,
        actor: MagicMock,
        admin_public: bool = False,
        extra: dict[str, str] | None = None,
    ) -> str:
        self.actor = actor
        params: dict[str, str] = {"desired_return_url": RETURN_URL}
        if admin_public:
            params["admin_public"] = "true"
        if extra:
            params.update(extra)
        with patch(
            "onyx.server.documents.standard_oauth.get_redis_client",
            return_value=self.redis,
        ):
            response = self.client.get(
                f"/connector/oauth/authorize/{source.value}",
                params=params,
            )
        assert response.status_code == 200, response.text
        redirect_url = response.json()["redirect_url"]
        state = parse_qs(urlparse(redirect_url).query)["state"][0]
        assert state
        return state

    def callback(
        self,
        source: DocumentSource,
        *,
        actor: MagicMock,
        state: str,
        code: str = AUTH_CODE,
    ) -> Any:
        self.actor = actor

        def fake_request(method: str, url: str, **kwargs: Any) -> requests.Response:
            del kwargs
            self.token_calls.append((method, url))
            return _provider_response(url)

        with (
            patch(
                "onyx.server.documents.standard_oauth.get_redis_client",
                return_value=self.redis,
            ),
            patch(
                "onyx.utils.retry_wrapper.requests.request",
                side_effect=fake_request,
            ),
        ):
            return self.client.get(
                f"/connector/oauth/callback/{source.value}",
                params={"code": code, "state": state},
            )


@pytest.fixture
def flow(monkeypatch: pytest.MonkeyPatch) -> OAuthFlow:
    monkeypatch.setattr(
        "onyx.connectors.linear.connector.LINEAR_CLIENT_ID",
        "placeholder-client-id",
    )
    monkeypatch.setattr(
        "onyx.connectors.linear.connector.LINEAR_CLIENT_SECRET",
        "placeholder",
    )
    return OAuthFlow()


def _authorize_kwargs(source: DocumentSource) -> dict[str, str]:
    del source
    return {}


@pytest.mark.parametrize("source", [DocumentSource.LINEAR])
def test_callback_rejects_state_started_by_another_user(
    flow: OAuthFlow,
    source: DocumentSource,
) -> None:
    """A signed-in admin opening someone else's callback must not store it."""
    attacker = _basic_user()
    admin = _admin_user()
    state = flow.authorize(
        source,
        actor=attacker,
        extra=_authorize_kwargs(source),
    )

    response = flow.callback(source, actor=admin, state=state)

    assert response.status_code in (400, 401, 403), response.text
    assert flow.session.credentials() == []
    assert flow.session.commits == 0
    assert flow.token_calls == []


@pytest.mark.parametrize("source", [DocumentSource.LINEAR])
def test_callback_by_initiator_stores_token_privately_and_consumes_state(
    flow: OAuthFlow,
    source: DocumentSource,
) -> None:
    initiator = _basic_user()
    state = flow.authorize(
        source,
        actor=initiator,
        extra=_authorize_kwargs(source),
    )

    response = flow.callback(source, actor=initiator, state=state)

    assert response.status_code == 200, response.text
    stored = flow.session.credentials()
    assert len(stored) == 1
    credential = stored[0]
    assert credential.user_id == initiator.id
    assert credential.source == source
    assert credential.admin_public is False
    assert _credential_dict(credential)["access_token"] == PROVIDER_TOKEN
    assert flow.redis.values == {}

    replay = flow.callback(source, actor=initiator, state=state)
    assert replay.status_code in (400, 401, 403), replay.text
    assert len(flow.session.credentials()) == 1
    assert len(flow.token_calls) == 1


@pytest.mark.parametrize("source", [DocumentSource.LINEAR])
def test_admin_public_only_when_admin_requests_it(
    flow: OAuthFlow,
    source: DocumentSource,
) -> None:
    basic = _basic_user()
    basic_state = flow.authorize(
        source,
        actor=basic,
        admin_public=True,
        extra=_authorize_kwargs(source),
    )
    basic_response = flow.callback(source, actor=basic, state=basic_state)
    assert basic_response.status_code == 200, basic_response.text
    assert flow.session.credentials()[-1].admin_public is False

    admin = _admin_user()
    quiet_state = flow.authorize(
        source,
        actor=admin,
        admin_public=False,
        extra=_authorize_kwargs(source),
    )
    quiet_response = flow.callback(source, actor=admin, state=quiet_state)
    assert quiet_response.status_code == 200, quiet_response.text
    assert flow.session.credentials()[-1].admin_public is False
    assert flow.session.credentials()[-1].user_id == admin.id

    asked_state = flow.authorize(
        source,
        actor=admin,
        admin_public=True,
        extra=_authorize_kwargs(source),
    )
    asked_response = flow.callback(source, actor=admin, state=asked_state)
    assert asked_response.status_code == 200, asked_response.text
    asked = flow.session.credentials()[-1]
    assert asked.admin_public is True
    assert asked.user_id == admin.id


@pytest.mark.parametrize("source", [DocumentSource.LINEAR])
def test_second_state_read_cannot_reassign_credential_owner(
    flow: OAuthFlow,
    source: DocumentSource,
) -> None:
    """A later read of the same state must not attach the token to another user."""
    initiator = _basic_user()
    substituted = uuid4()
    flow.redis.swap_after_read = (
        str(initiator.id).encode(),
        str(substituted).encode(),
    )
    state = flow.authorize(
        source,
        actor=initiator,
        extra=_authorize_kwargs(source),
    )

    response = flow.callback(source, actor=initiator, state=state)

    owners: list[UUID | None] = [credential.user_id for credential in flow.session.credentials()]
    assert substituted not in owners
    if response.status_code == 200:
        assert owners == [initiator.id]
    else:
        assert response.status_code in (400, 401, 403), response.text
        assert owners == []


def test_unknown_state_is_rejected_without_token_exchange(flow: OAuthFlow) -> None:
    response = flow.callback(
        DocumentSource.LINEAR,
        actor=_basic_user(),
        state=str(uuid4()),
    )
    assert response.status_code in (400, 401, 403), response.text
    assert flow.session.credentials() == []
    assert flow.token_calls == []
