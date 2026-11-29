"""Unauthenticated tenant selection must not read another tenant's data.

These tests fail while a request with no verified session can choose a database
schema, and while the public metrics endpoint publishes those schema names.
They pass once tenant selection ignores unverified input and that endpoint no
longer reveals schema names to anonymous callers.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from io import BytesIO
from typing import Any
from uuid import UUID

import pytest
import redis
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from ee.onyx.server.enterprise_settings.api import basic_router
from ee.onyx.server.enterprise_settings.models import EnterpriseSettings
from ee.onyx.server.middleware.tenant_tracking import (
    add_api_server_tenant_id_middleware,
)
from onyx.auth.constants import API_KEY_HEADER_ALTERNATIVE_NAME
from onyx.auth.constants import API_KEY_HEADER_NAME
from onyx.auth.constants import API_KEY_PREFIX
from onyx.auth.constants import DEPRECATED_API_KEY_PREFIX
from onyx.auth.constants import PAT_PREFIX
from onyx.configs.app_configs import REDIS_AUTH_KEY_PREFIX
from onyx.configs.app_configs import REDIS_DB_NUMBER
from onyx.configs.app_configs import REDIS_HOST
from onyx.configs.app_configs import REDIS_PORT
from onyx.configs.constants import FASTAPI_USERS_AUTH_COOKIE_NAME
from onyx.configs.constants import FileOrigin
from onyx.configs.constants import KV_CUSTOM_ANALYTICS_SCRIPT_KEY
from onyx.configs.constants import KV_ENTERPRISE_SETTINGS_KEY
from onyx.configs.constants import TENANT_ID_COOKIE_NAME
from onyx.db.engine.sql_engine import get_session_with_tenant
from onyx.db.engine.sql_engine import SqlEngine
from onyx.db.enums import BuildSessionStatus
from onyx.db.enums import SharingScope
from onyx.db.models import BuildSession
from onyx.db.models import FileContent
from onyx.db.models import FileRecord
from onyx.db.models import KVStore
from onyx.file_store.file_store import get_default_file_store
from onyx.server.features.build.api.api import public_build_router
from onyx.server.metrics.prometheus_setup import setup_prometheus_metrics
from shared_configs.contextvars import CURRENT_TENANT_ID_CONTEXTVAR

# Schema name chosen to satisfy is_valid_schema_name. Not a credential.
VICTIM_SCHEMA = "tnvictim7f3a9c"
PUBLIC_SCHEMA = "public"

VICTIM_APP_NAME = "victim-only-application-name"
PUBLIC_APP_NAME = "public-schema-application-name"
VICTIM_SCRIPT = "victim-only-analytics-script"
PUBLIC_SCRIPT = "public-schema-analytics-script"
VICTIM_LOGO = b"VICTIM_LOGO_BYTES_MARKER"
VICTIM_LOGOTYPE = b"VICTIM_LOGOTYPE_BYTES_MARKER"
PUBLIC_LOGO = b"PUBLIC_LOGO_BYTES_MARKER"

# Fixed id for the victim tenant's publicly shared Craft session.
CRAFT_SESSION_ID = UUID("11111111-1111-4111-8111-111111111111")

# Placeholder session token. This is not a real credential; the test writes it
# into Redis in the same shape the login strategy stores.
SESSION_TOKEN_PLACEHOLDER = "test-session-token-placeholder"
UNVERIFIED_TOKEN_SUFFIX = "placeholder"

_MULTI_TENANT_TARGETS = (
    "ee.onyx.server.middleware.tenant_tracking.MULTI_TENANT",
    "ee.onyx.server.enterprise_settings.api.MULTI_TENANT",
    "onyx.db.engine.sql_engine.MULTI_TENANT",
    "onyx.db.engine.async_sql_engine.MULTI_TENANT",
    "shared_configs.contextvars.MULTI_TENANT",
)


def _engine() -> Engine:
    SqlEngine.init_engine(pool_size=4, max_overflow=2)
    return SqlEngine.get_engine()


def _create_schema_tables(schema: str) -> None:
    """Create the tables the public endpoints read, in one schema."""
    engine = _engine()
    with engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))

    translate = {None: schema}
    with engine.begin() as connection:
        bound = connection.execution_options(schema_translate_map=translate)
        KVStore.__table__.create(bound, checkfirst=True)
        FileRecord.__table__.create(bound, checkfirst=True)
        FileContent.__table__.create(bound, checkfirst=True)
        # build_session references user(id). A stub is enough for the FK.
        bound.execute(text(f'CREATE TABLE IF NOT EXISTS "{schema}"."user" (id UUID PRIMARY KEY)'))
        BuildSession.__table__.create(bound, checkfirst=True)


def _seed_kv(schema: str, application_name: str, script: str) -> None:
    settings = EnterpriseSettings(application_name=application_name)
    with get_session_with_tenant(tenant_id=schema) as db_session:
        db_session.query(KVStore).filter(KVStore.key.in_([KV_ENTERPRISE_SETTINGS_KEY, KV_CUSTOM_ANALYTICS_SCRIPT_KEY])).delete(
            synchronize_session=False
        )
        db_session.add(
            KVStore(
                key=KV_ENTERPRISE_SETTINGS_KEY,
                value=settings.model_dump(mode="json"),
                encrypted_value=None,
            )
        )
        db_session.add(
            KVStore(
                key=KV_CUSTOM_ANALYTICS_SCRIPT_KEY,
                value=script,
                encrypted_value=None,
            )
        )
        db_session.commit()


def _seed_craft_session(schema: str) -> None:
    with get_session_with_tenant(tenant_id=schema) as db_session:
        db_session.query(BuildSession).filter(BuildSession.id == CRAFT_SESSION_ID).delete(synchronize_session=False)
        db_session.add(
            BuildSession(
                id=CRAFT_SESSION_ID,
                user_id=None,
                name="victim-public-craft-app",
                status=BuildSessionStatus.ACTIVE,
                nextjs_port=None,
                demo_data_enabled=True,
                sharing_scope=SharingScope.PUBLIC_GLOBAL,
            )
        )
        db_session.commit()


def _seed_logo(schema: str, file_id: str, payload: bytes) -> None:
    token = CURRENT_TENANT_ID_CONTEXTVAR.set(schema)
    try:
        store = get_default_file_store()
        store.save_file(
            content=BytesIO(payload),
            display_name=file_id,
            file_origin=FileOrigin.OTHER,
            file_type="application/octet-stream",
            file_id=file_id,
        )
    finally:
        CURRENT_TENANT_ID_CONTEXTVAR.reset(token)


def _build_app() -> FastAPI:
    """Wire the same pieces the API server wires, in the same order.

    Prometheus instrumentation is installed first (onyx.main.get_application),
    then the tenant middleware (ee.onyx.main.get_application, only when
    multi-tenant mode is on). Enterprise settings are registered after that
    middleware, matching ee.onyx.main.
    """
    # APP_API_PREFIX is empty by default, so include_router_with_global_prefix_prepended
    # registers these routers at the same paths (onyx/main.py).
    application = FastAPI()
    application.include_router(public_build_router)
    setup_prometheus_metrics(application)
    add_api_server_tenant_id_middleware(application, logging.LoggerAdapter(logging.getLogger("tenant-test"), {}))
    application.include_router(basic_router)
    return application


def _assert_victim_bytes_withheld(response: Any, marker: bytes) -> None:
    """A denial is any non-5xx response that does not contain the victim bytes.

    5xx is not treated as a successful denial: the read must have been refused
    rather than failing halfway through.
    """
    assert response.status_code < 500
    assert marker not in response.content


@pytest.fixture(scope="module")
def multi_tenant_client() -> Iterator[TestClient]:
    """Multi-tenant app with one victim schema and the default schema populated."""
    from unittest.mock import patch

    engine = _engine()
    with engine.begin() as connection:
        connection.execute(text(f'DROP SCHEMA IF EXISTS "{VICTIM_SCHEMA}" CASCADE'))

    patches = [patch(target, True) for target in _MULTI_TENANT_TARGETS]
    patches.append(patch("onyx.configs.app_configs.FILE_STORE_BACKEND", "postgres"))
    for item in patches:
        item.start()
    try:
        _create_schema_tables(VICTIM_SCHEMA)
        _create_schema_tables(PUBLIC_SCHEMA)
        _seed_kv(VICTIM_SCHEMA, VICTIM_APP_NAME, VICTIM_SCRIPT)
        _seed_kv(PUBLIC_SCHEMA, PUBLIC_APP_NAME, PUBLIC_SCRIPT)
        _seed_craft_session(VICTIM_SCHEMA)
        from ee.onyx.server.enterprise_settings.store import get_logo_filename
        from ee.onyx.server.enterprise_settings.store import get_logotype_filename

        _seed_logo(VICTIM_SCHEMA, get_logo_filename(), VICTIM_LOGO)
        _seed_logo(VICTIM_SCHEMA, get_logotype_filename(), VICTIM_LOGOTYPE)
        _seed_logo(PUBLIC_SCHEMA, get_logo_filename(), PUBLIC_LOGO)

        redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB_NUMBER, password=None)
        redis_client.delete(REDIS_AUTH_KEY_PREFIX + SESSION_TOKEN_PLACEHOLDER)
        # Drop tenant-scoped KV cache entries so reads come from Postgres.
        for key in redis_client.scan_iter(match=f"{VICTIM_SCHEMA}:*", count=500):
            redis_client.delete(key)
        for key in redis_client.scan_iter(match=f"{PUBLIC_SCHEMA}:*", count=500):
            redis_client.delete(key)

        with TestClient(_build_app()) as client:
            yield client
    finally:
        for item in patches:
            item.stop()
        with engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{VICTIM_SCHEMA}" CASCADE'))
        # Remove only the rows this fixture inserted into the shared schema.
        try:
            with get_session_with_tenant(tenant_id=PUBLIC_SCHEMA) as db_session:
                _delete_seed_rows(db_session)
                db_session.commit()
        except Exception:
            pass


def _delete_seed_rows(db_session: Session) -> None:
    from ee.onyx.server.enterprise_settings.store import get_logo_filename
    from ee.onyx.server.enterprise_settings.store import get_logotype_filename

    file_ids = [get_logo_filename(), get_logotype_filename()]
    db_session.query(KVStore).filter(KVStore.key.in_([KV_ENTERPRISE_SETTINGS_KEY, KV_CUSTOM_ANALYTICS_SCRIPT_KEY])).delete(
        synchronize_session=False
    )
    db_session.query(FileContent).filter(FileContent.file_id.in_(file_ids)).delete(synchronize_session=False)
    db_session.query(FileRecord).filter(FileRecord.file_id.in_(file_ids)).delete(synchronize_session=False)


def test_unsigned_tenant_cookie_cannot_read_enterprise_settings(
    multi_tenant_client: TestClient,
) -> None:
    response = multi_tenant_client.get(
        "/enterprise-settings",
        cookies={TENANT_ID_COOKIE_NAME: VICTIM_SCHEMA},
    )

    _assert_victim_bytes_withheld(response, VICTIM_APP_NAME.encode())


def test_unsigned_tenant_cookie_cannot_read_custom_analytics_script(
    multi_tenant_client: TestClient,
) -> None:
    response = multi_tenant_client.get(
        "/enterprise-settings/custom-analytics-script",
        cookies={TENANT_ID_COOKIE_NAME: VICTIM_SCHEMA},
    )

    _assert_victim_bytes_withheld(response, VICTIM_SCRIPT.encode())


def test_unsigned_tenant_cookie_cannot_read_logo(
    multi_tenant_client: TestClient,
) -> None:
    response = multi_tenant_client.get(
        "/enterprise-settings/logo",
        cookies={TENANT_ID_COOKIE_NAME: VICTIM_SCHEMA},
    )

    _assert_victim_bytes_withheld(response, VICTIM_LOGO)


def test_unsigned_tenant_cookie_cannot_read_logotype_query(
    multi_tenant_client: TestClient,
) -> None:
    response = multi_tenant_client.get(
        "/enterprise-settings/logo",
        params={"is_logotype": "true"},
        cookies={TENANT_ID_COOKIE_NAME: VICTIM_SCHEMA},
    )

    _assert_victim_bytes_withheld(response, VICTIM_LOGOTYPE)


def test_unsigned_tenant_cookie_cannot_read_logotype(
    multi_tenant_client: TestClient,
) -> None:
    response = multi_tenant_client.get(
        "/enterprise-settings/logotype",
        cookies={TENANT_ID_COOKIE_NAME: VICTIM_SCHEMA},
    )

    _assert_victim_bytes_withheld(response, VICTIM_LOGOTYPE)


@pytest.mark.parametrize(
    "path",
    [
        f"/build/sessions/{CRAFT_SESSION_ID}/webapp",
        f"/build/sessions/{CRAFT_SESSION_ID}/webapp/index.html",
    ],
)
def test_unsigned_tenant_cookie_cannot_open_public_craft_webapp(multi_tenant_client: TestClient, path: str) -> None:
    response = multi_tenant_client.get(
        path,
        cookies={TENANT_ID_COOKIE_NAME: VICTIM_SCHEMA},
    )

    # Granting access serves the offline page when the sandbox is down (503)
    # or proxies the app. Refusing the unsigned cookie rejects the request.
    assert response.status_code in {401, 403}


@pytest.mark.parametrize("prefix", [API_KEY_PREFIX, DEPRECATED_API_KEY_PREFIX, PAT_PREFIX])
@pytest.mark.parametrize("header_name", [API_KEY_HEADER_NAME, API_KEY_HEADER_ALTERNATIVE_NAME])
def test_unverified_bearer_token_cannot_select_tenant(multi_tenant_client: TestClient, prefix: str, header_name: str) -> None:
    token = f"{prefix}{VICTIM_SCHEMA}.{UNVERIFIED_TOKEN_SUFFIX}"
    response = multi_tenant_client.get(
        "/enterprise-settings",
        headers={header_name: f"Bearer {token}"},
    )

    _assert_victim_bytes_withheld(response, VICTIM_APP_NAME.encode())


def test_metrics_do_not_publish_tenant_schema_names_to_anonymous_callers(
    multi_tenant_client: TestClient,
) -> None:
    """A real session is stored the way login stores it, then scraped anonymously.

    The session cookie is how ordinary traffic labels the per-tenant counter.
    The anonymous scrape is the step that must not reveal the schema name.
    """
    import json

    redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB_NUMBER, password=None)
    redis_client.set(
        REDIS_AUTH_KEY_PREFIX + SESSION_TOKEN_PLACEHOLDER,
        json.dumps(
            {
                "sub": "00000000-0000-0000-0000-000000000099",
                "tenant_id": VICTIM_SCHEMA,
            }
        ),
        ex=60,
    )
    try:
        recorded = multi_tenant_client.get(
            "/enterprise-settings",
            cookies={FASTAPI_USERS_AUTH_COOKIE_NAME: SESSION_TOKEN_PLACEHOLDER},
        )
        assert recorded.status_code < 500

        scraped = multi_tenant_client.get("/metrics")
        anonymous_ok = scraped.status_code < 400
        reveals_schema = VICTIM_SCHEMA in scraped.text
        assert not (anonymous_ok and reveals_schema)
    finally:
        redis_client.delete(REDIS_AUTH_KEY_PREFIX + SESSION_TOKEN_PLACEHOLDER)
