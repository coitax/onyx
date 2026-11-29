"""Authorization for replacing or attaching a connector credential.

These tests call the credential swap and credential association endpoints.
They fail while a caller who may use a credential can apply it to a connector
they are not allowed to edit. A fix should reject that request before any
credential, document link, or pair status is changed, and should still allow
the same caller to edit a connector they already curate, created, or administer.
"""

from collections.abc import Callable
from collections.abc import Iterator
from dataclasses import dataclass
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import joinedload
from sqlalchemy.orm import Session

from onyx.auth.permissions import get_effective_permissions
from onyx.auth.schemas import UserRole
from onyx.configs.app_configs import INTEGRATION_TESTS_MODE
from onyx.configs.constants import DocumentSource
from onyx.connectors.exceptions import ConnectorValidationError
from onyx.connectors.factory import instantiate_connector
from onyx.connectors.models import InputType
from onyx.db.connector_credential_pair import get_connector_credential_pair_for_user
from onyx.db.credentials import fetch_credential_by_id_for_user
from onyx.db.enums import AccessType
from onyx.db.enums import ConnectorCredentialPairStatus
from onyx.db.enums import GrantSource
from onyx.db.enums import Permission
from onyx.db.enums import ProcessingMode
from onyx.db.models import Connector
from onyx.db.models import ConnectorCredentialPair
from onyx.db.models import Credential
from onyx.db.models import Credential__UserGroup
from onyx.db.models import Document
from onyx.db.models import DocumentByConnectorCredentialPair
from onyx.db.models import PermissionGrant
from onyx.db.models import User
from onyx.db.models import User__UserGroup
from onyx.db.models import UserGroup
from onyx.db.models import UserGroup__ConnectorCredentialPair
from onyx.db.permissions import recompute_user_permissions__no_commit
from onyx.kg.models import KGStage
from onyx.server.documents.cc_pair import associate_credential_to_connector
from onyx.server.documents.credential import swap_credentials_for_connector
from onyx.server.documents.models import ConnectorCredentialPairMetadata
from onyx.server.documents.models import CredentialSwapRequest
from shared_configs.configs import POSTGRES_DEFAULT_SCHEMA
from tests.external_dependency_unit.conftest import create_test_user

# Obvious placeholders. These are not usable credentials.
_VICTIM_TOKEN = "placeholder-victim-token"
_OWN_TOKEN = "placeholder-owned-token"
_REPLACEMENT_TOKEN = "placeholder-replacement-token"


@dataclass
class _ConnectorFixture:
    connector_id: int
    credential_id: int
    token: str
    group_id: int


@dataclass
class _CallerFixture:
    user: User
    own: _ConnectorFixture
    replacement_credential_id: int


@dataclass
class _SwapWorld:
    db_session: Session
    victim: _ConnectorFixture
    curator: _CallerFixture
    basic_member: _CallerFixture
    admin: _CallerFixture
    global_curator: _CallerFixture
    created_by_curator_outside_group: _ConnectorFixture


def _token_loaded_for_indexing(db_session: Session, connector_id: int) -> str:
    """Return the token docfetching would load for this connector's pair.

    Mirrors ``connector_document_extraction`` in
    ``onyx.background.indexing.run_docfetching``, which instantiates the
    connector with ``attempt.connector_credential_pair.credential``.
    """
    pair = (
        db_session.execute(
            select(ConnectorCredentialPair)
            .where(ConnectorCredentialPair.connector_id == connector_id)
            .options(
                joinedload(ConnectorCredentialPair.connector),
                joinedload(ConnectorCredentialPair.credential),
            )
        )
        .unique()
        .scalar_one()
    )
    runnable = instantiate_connector(
        db_session=db_session,
        source=pair.connector.source,
        input_type=InputType(pair.connector.input_type),
        connector_specific_config=pair.connector.connector_specific_config,
        credential=pair.credential,
    )
    token = getattr(runnable, "api_token", None)
    assert isinstance(token, str)
    return token


def _document_credential_ids(db_session: Session, connector_id: int) -> set[int]:
    rows = db_session.scalars(
        select(DocumentByConnectorCredentialPair).where(DocumentByConnectorCredentialPair.connector_id == connector_id)
    ).all()
    return {row.credential_id for row in rows}


def _pairs(db_session: Session, connector_id: int) -> list[ConnectorCredentialPair]:
    return list(
        db_session.scalars(select(ConnectorCredentialPair).where(ConnectorCredentialPair.connector_id == connector_id)).all()
    )


def _pair(db_session: Session, connector_id: int) -> ConnectorCredentialPair:
    pairs = _pairs(db_session, connector_id)
    assert len(pairs) == 1
    return pairs[0]


def _assert_unchanged(db_session: Session, fixture: _ConnectorFixture) -> None:
    db_session.expire_all()
    pairs = _pairs(db_session, fixture.connector_id)
    assert [pair.credential_id for pair in pairs] == [fixture.credential_id]
    assert [pair.status for pair in pairs] == [ConnectorCredentialPairStatus.INVALID]
    assert _document_credential_ids(db_session, fixture.connector_id) == {fixture.credential_id}
    assert _token_loaded_for_indexing(db_session, fixture.connector_id) == fixture.token


def _invoke(db_session: Session, call: Callable[[], object]) -> bool:
    """Return True when the call is rejected without a validation failure."""
    try:
        call()
    except ConnectorValidationError as exc:
        db_session.rollback()
        raise AssertionError(
            "connector validation failed; this test needs validation to succeed "
            "so the authorization decision is what stops the update"
        ) from exc
    except Exception:
        db_session.rollback()
        return True
    return False


def _swap(db_session: Session, user: User, connector_id: int, credential_id: int) -> None:
    swap_credentials_for_connector(
        CredentialSwapRequest(
            new_credential_id=credential_id,
            connector_id=connector_id,
            access_type=AccessType.PRIVATE,
        ),
        user,
        db_session,
    )


def _associate(
    db_session: Session,
    user: User,
    connector_id: int,
    credential_id: int,
    group_id: int,
) -> None:
    associate_credential_to_connector(
        connector_id,
        credential_id,
        ConnectorCredentialPairMetadata(
            name=f"attached-{uuid4().hex}",
            access_type=AccessType.PRIVATE,
            groups=[group_id],
            processing_mode=ProcessingMode.REGULAR,
        ),
        user,
        db_session,
        POSTGRES_DEFAULT_SCHEMA,
    )


def _assert_caller_may_use_credential(db_session: Session, user: User, credential_id: int) -> None:
    credential = fetch_credential_by_id_for_user(credential_id, user, db_session)
    assert credential is not None


def _assert_passes_endpoint_gate(user: User) -> None:
    effective = get_effective_permissions(user)
    assert Permission.BASIC_ACCESS in effective or (Permission.FULL_ADMIN_PANEL_ACCESS in effective)


def _add_group(
    db_session: Session,
    user: User,
    *,
    is_curator: bool,
    permission: Permission,
) -> UserGroup:
    group = UserGroup(
        name=f"group-{uuid4().hex}",
        is_up_to_date=True,
        is_up_for_deletion=False,
    )
    db_session.add(group)
    db_session.flush()
    db_session.add(
        PermissionGrant(
            group_id=group.id,
            permission=permission,
            grant_source=GrantSource.SYSTEM,
        )
    )
    db_session.add(
        User__UserGroup(
            user_group_id=group.id,
            user_id=user.id,
            is_curator=is_curator,
        )
    )
    recompute_user_permissions__no_commit(user.id, db_session)
    db_session.commit()
    db_session.refresh(user)
    return group


def _add_connector(
    db_session: Session,
    *,
    owner: User,
    group: UserGroup,
    token: str,
    creator: User,
) -> _ConnectorFixture:
    suffix = uuid4().hex
    connector = Connector(
        name=f"asana-{suffix}",
        source=DocumentSource.ASANA,
        input_type=InputType.POLL,
        connector_specific_config={"asana_workspace_id": "placeholder-workspace"},
        refresh_freq=3600,
    )
    credential = Credential(
        name=f"cred-{suffix}",
        source=DocumentSource.ASANA,
        credential_json={"asana_api_token_secret": token},
        user_id=owner.id,
        admin_public=False,
        curator_public=False,
    )
    db_session.add(connector)
    db_session.add(credential)
    db_session.flush()
    db_session.add(Credential__UserGroup(credential_id=credential.id, user_group_id=group.id))
    pair = ConnectorCredentialPair(
        name=f"pair-{suffix}",
        connector_id=connector.id,
        credential_id=credential.id,
        status=ConnectorCredentialPairStatus.INVALID,
        access_type=AccessType.PRIVATE,
        creator_id=creator.id,
        in_repeated_error_state=False,
    )
    db_session.add(pair)
    db_session.flush()
    db_session.add(
        UserGroup__ConnectorCredentialPair(
            user_group_id=group.id,
            cc_pair_id=pair.id,
            is_current=True,
        )
    )
    document = Document(
        id=f"doc-{suffix}",
        semantic_id=f"semantic-{suffix}",
        kg_stage=KGStage.NOT_STARTED,
    )
    db_session.add(document)
    db_session.flush()
    db_session.add(
        DocumentByConnectorCredentialPair(
            id=document.id,
            connector_id=connector.id,
            credential_id=credential.id,
            has_been_indexed=True,
        )
    )
    db_session.commit()
    return _ConnectorFixture(
        connector_id=connector.id,
        credential_id=credential.id,
        token=token,
        group_id=group.id,
    )


def _add_replacement_credential(db_session: Session, owner: User, group: UserGroup) -> int:
    credential = Credential(
        name=f"replacement-{uuid4().hex}",
        source=DocumentSource.ASANA,
        credential_json={"asana_api_token_secret": _REPLACEMENT_TOKEN},
        user_id=owner.id,
        admin_public=False,
        curator_public=False,
    )
    db_session.add(credential)
    db_session.flush()
    db_session.add(Credential__UserGroup(credential_id=credential.id, user_group_id=group.id))
    db_session.commit()
    return credential.id


def _make_caller(
    db_session: Session,
    *,
    role: UserRole,
    permission: Permission,
    is_curator: bool,
    email_prefix: str,
) -> _CallerFixture:
    user = create_test_user(db_session, email_prefix, role=role)
    group = _add_group(
        db_session,
        user,
        is_curator=is_curator,
        permission=permission,
    )
    own = _add_connector(
        db_session,
        owner=user,
        group=group,
        token=_OWN_TOKEN,
        creator=user,
    )
    replacement_id = _add_replacement_credential(db_session, user, group)
    _assert_passes_endpoint_gate(user)
    _assert_caller_may_use_credential(db_session, user, replacement_id)
    return _CallerFixture(
        user=user,
        own=own,
        replacement_credential_id=replacement_id,
    )


@pytest.fixture
def swap_world(db_session: Session, enable_ee: None) -> Iterator[_SwapWorld]:  # noqa: ARG001
    assert INTEGRATION_TESTS_MODE is False
    admin_user = create_test_user(db_session, "org_admin", role=UserRole.ADMIN)
    victim_group = _add_group(
        db_session,
        admin_user,
        is_curator=False,
        permission=Permission.FULL_ADMIN_PANEL_ACCESS,
    )
    victim = _add_connector(
        db_session,
        owner=admin_user,
        group=victim_group,
        token=_VICTIM_TOKEN,
        creator=admin_user,
    )
    curator = _make_caller(
        db_session,
        role=UserRole.CURATOR,
        permission=Permission.BASIC_ACCESS,
        is_curator=True,
        email_prefix="curator",
    )
    basic_member = _make_caller(
        db_session,
        role=UserRole.BASIC,
        permission=Permission.BASIC_ACCESS,
        is_curator=False,
        email_prefix="basic_member",
    )
    # Basic users are not curators. Membership in the victim group alone must
    # not authorize a credential swap; edit endpoints also require a curator role.
    db_session.add(
        User__UserGroup(
            user_group_id=victim_group.id,
            user_id=basic_member.user.id,
            is_curator=False,
        )
    )
    recompute_user_permissions__no_commit(basic_member.user.id, db_session)
    db_session.commit()
    db_session.refresh(basic_member.user)

    admin = _make_caller(
        db_session,
        role=UserRole.ADMIN,
        permission=Permission.FULL_ADMIN_PANEL_ACCESS,
        is_curator=False,
        email_prefix="admin",
    )
    global_curator = _make_caller(
        db_session,
        role=UserRole.GLOBAL_CURATOR,
        permission=Permission.BASIC_ACCESS,
        is_curator=False,
        email_prefix="global_curator",
    )
    # The credential stays in the victim group, so the curator cannot use it.
    # They can still edit the pair because they created it, and they swap in
    # a credential from a group they do curate.
    created_outside = _add_connector(
        db_session,
        owner=admin_user,
        group=victim_group,
        token=_VICTIM_TOKEN,
        creator=curator.user,
    )

    world = _SwapWorld(
        db_session=db_session,
        victim=victim,
        curator=curator,
        basic_member=basic_member,
        admin=admin,
        global_curator=global_curator,
        created_by_curator_outside_group=created_outside,
    )
    try:
        yield world
    finally:
        db_session.rollback()
        connector_ids = [
            victim.connector_id,
            curator.own.connector_id,
            basic_member.own.connector_id,
            admin.own.connector_id,
            global_curator.own.connector_id,
            created_outside.connector_id,
        ]
        # Swap rewrites credential_id, which is part of this table's primary
        # key, so delete by the document id rather than the original credential.
        db_session.query(DocumentByConnectorCredentialPair).filter(DocumentByConnectorCredentialPair.id.like("doc-%")).delete(
            synchronize_session=False
        )
        db_session.query(Document).filter(Document.id.like("doc-%")).delete(synchronize_session=False)
        pair_ids = [
            row.id
            for row in db_session.scalars(
                select(ConnectorCredentialPair).where(ConnectorCredentialPair.connector_id.in_(connector_ids))
            ).all()
        ]
        if pair_ids:
            db_session.query(UserGroup__ConnectorCredentialPair).filter(
                UserGroup__ConnectorCredentialPair.cc_pair_id.in_(pair_ids)
            ).delete(synchronize_session=False)
        db_session.query(ConnectorCredentialPair).filter(ConnectorCredentialPair.connector_id.in_(connector_ids)).delete(
            synchronize_session=False
        )
        db_session.query(Connector).filter(Connector.id.in_(connector_ids)).delete(synchronize_session=False)
        user_ids = [
            admin_user.id,
            curator.user.id,
            basic_member.user.id,
            admin.user.id,
            global_curator.user.id,
        ]
        credential_ids = list(db_session.scalars(select(Credential.id).where(Credential.user_id.in_(user_ids))).all())
        if credential_ids:
            db_session.query(Credential__UserGroup).filter(Credential__UserGroup.credential_id.in_(credential_ids)).delete(
                synchronize_session=False
            )
            db_session.query(Credential).filter(Credential.id.in_(credential_ids)).delete(synchronize_session=False)
        group_ids = [
            row.user_group_id
            for row in db_session.scalars(select(User__UserGroup).where(User__UserGroup.user_id.in_(user_ids))).all()
        ]
        db_session.query(User__UserGroup).filter(User__UserGroup.user_id.in_(user_ids)).delete(synchronize_session=False)
        if group_ids:
            db_session.query(PermissionGrant).filter(PermissionGrant.group_id.in_(group_ids)).delete(synchronize_session=False)
            db_session.query(UserGroup).filter(UserGroup.id.in_(group_ids)).delete(synchronize_session=False)
        db_session.query(User).filter(User.id.in_(user_ids)).delete(synchronize_session=False)
        db_session.commit()


def test_curator_cannot_swap_onto_connector_they_do_not_curate(
    swap_world: _SwapWorld,
) -> None:
    caller = swap_world.curator
    victim = swap_world.victim
    assert (
        get_connector_credential_pair_for_user(
            swap_world.db_session,
            victim.connector_id,
            victim.credential_id,
            caller.user,
            get_editable=True,
        )
        is None
    )
    rejected = _invoke(
        swap_world.db_session,
        lambda: _swap(
            swap_world.db_session,
            caller.user,
            victim.connector_id,
            caller.replacement_credential_id,
        ),
    )
    _assert_unchanged(swap_world.db_session, victim)
    _assert_unchanged(swap_world.db_session, caller.own)
    assert rejected


def test_curator_can_swap_connector_they_curate_without_touching_another(
    swap_world: _SwapWorld,
) -> None:
    caller = swap_world.curator
    own = caller.own
    assert (
        get_connector_credential_pair_for_user(
            swap_world.db_session,
            own.connector_id,
            own.credential_id,
            caller.user,
            get_editable=True,
        )
        is not None
    )
    _swap(
        swap_world.db_session,
        caller.user,
        own.connector_id,
        caller.replacement_credential_id,
    )
    swap_world.db_session.expire_all()
    updated = _pair(swap_world.db_session, own.connector_id)
    assert updated.credential_id == caller.replacement_credential_id
    assert updated.status == ConnectorCredentialPairStatus.ACTIVE
    assert _document_credential_ids(swap_world.db_session, own.connector_id) == {caller.replacement_credential_id}
    assert _token_loaded_for_indexing(swap_world.db_session, own.connector_id) == _REPLACEMENT_TOKEN
    _assert_unchanged(swap_world.db_session, swap_world.victim)


def test_creator_can_swap_connector_they_created_outside_their_groups(
    swap_world: _SwapWorld,
) -> None:
    caller = swap_world.curator
    created = swap_world.created_by_curator_outside_group
    assert created.group_id == swap_world.victim.group_id
    assert (
        get_connector_credential_pair_for_user(
            swap_world.db_session,
            created.connector_id,
            created.credential_id,
            caller.user,
            get_editable=True,
        )
        is not None
    )
    _swap(
        swap_world.db_session,
        caller.user,
        created.connector_id,
        caller.replacement_credential_id,
    )
    swap_world.db_session.expire_all()
    updated = _pair(swap_world.db_session, created.connector_id)
    assert updated.credential_id == caller.replacement_credential_id
    assert _token_loaded_for_indexing(swap_world.db_session, created.connector_id) == _REPLACEMENT_TOKEN
    _assert_unchanged(swap_world.db_session, swap_world.victim)


def test_basic_member_cannot_swap_with_a_credential_they_hold(
    swap_world: _SwapWorld,
) -> None:
    caller = swap_world.basic_member
    assert caller.user.role == UserRole.BASIC
    rejected = _invoke(
        swap_world.db_session,
        lambda: _swap(
            swap_world.db_session,
            caller.user,
            swap_world.victim.connector_id,
            caller.replacement_credential_id,
        ),
    )
    _assert_unchanged(swap_world.db_session, swap_world.victim)
    _assert_unchanged(swap_world.db_session, caller.own)
    assert rejected


def test_admin_can_swap_a_connector_they_do_not_belong_to(
    swap_world: _SwapWorld,
) -> None:
    caller = swap_world.admin
    assert caller.user.role == UserRole.ADMIN
    _swap(
        swap_world.db_session,
        caller.user,
        swap_world.victim.connector_id,
        caller.replacement_credential_id,
    )
    swap_world.db_session.expire_all()
    updated = _pair(swap_world.db_session, swap_world.victim.connector_id)
    assert updated.credential_id == caller.replacement_credential_id
    assert _token_loaded_for_indexing(swap_world.db_session, swap_world.victim.connector_id) == _REPLACEMENT_TOKEN
    _assert_unchanged(swap_world.db_session, caller.own)


def test_global_curator_cannot_swap_outside_their_groups(
    swap_world: _SwapWorld,
) -> None:
    caller = swap_world.global_curator
    assert caller.user.role == UserRole.GLOBAL_CURATOR
    assert (
        get_connector_credential_pair_for_user(
            swap_world.db_session,
            swap_world.victim.connector_id,
            swap_world.victim.credential_id,
            caller.user,
            get_editable=True,
        )
        is None
    )
    rejected = _invoke(
        swap_world.db_session,
        lambda: _swap(
            swap_world.db_session,
            caller.user,
            swap_world.victim.connector_id,
            caller.replacement_credential_id,
        ),
    )
    _assert_unchanged(swap_world.db_session, swap_world.victim)
    _assert_unchanged(swap_world.db_session, caller.own)
    assert rejected


def test_global_curator_can_swap_connector_in_their_group(
    swap_world: _SwapWorld,
) -> None:
    caller = swap_world.global_curator
    _swap(
        swap_world.db_session,
        caller.user,
        caller.own.connector_id,
        caller.replacement_credential_id,
    )
    swap_world.db_session.expire_all()
    updated = _pair(swap_world.db_session, caller.own.connector_id)
    assert updated.credential_id == caller.replacement_credential_id
    assert _token_loaded_for_indexing(swap_world.db_session, caller.own.connector_id) == _REPLACEMENT_TOKEN
    _assert_unchanged(swap_world.db_session, swap_world.victim)


def test_curator_cannot_associate_credential_with_unmanaged_connector(
    swap_world: _SwapWorld,
) -> None:
    caller = swap_world.curator
    rejected = _invoke(
        swap_world.db_session,
        lambda: _associate(
            swap_world.db_session,
            caller.user,
            swap_world.victim.connector_id,
            caller.replacement_credential_id,
            caller.own.group_id,
        ),
    )
    _assert_unchanged(swap_world.db_session, swap_world.victim)
    _assert_unchanged(swap_world.db_session, caller.own)
    assert rejected


def test_curator_can_associate_credential_with_connector_they_curate(
    swap_world: _SwapWorld,
) -> None:
    caller = swap_world.curator
    _associate(
        swap_world.db_session,
        caller.user,
        caller.own.connector_id,
        caller.replacement_credential_id,
        caller.own.group_id,
    )
    swap_world.db_session.expire_all()
    pairs = _pairs(swap_world.db_session, caller.own.connector_id)
    assert {pair.credential_id for pair in pairs} == {
        caller.own.credential_id,
        caller.replacement_credential_id,
    }
    original = next(pair for pair in pairs if pair.credential_id == caller.own.credential_id)
    assert original.status == ConnectorCredentialPairStatus.INVALID
    _assert_unchanged(swap_world.db_session, swap_world.victim)
