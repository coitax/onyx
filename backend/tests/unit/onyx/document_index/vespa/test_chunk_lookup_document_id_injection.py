"""Chunk lookup must not return another document's text when the document id
contains YQL punctuation.

The lookup under test is ``get_chunk_info`` (``GET /document/chunk-info``),
which calls ``VespaIndex.id_based_retrieval(..., batch_retrieval=True)``.
That path interpolates the document id into a YQL string. These tests run
that code and answer the query with the Vespa 8.609.39 rules cited below,
because this environment has no Vespa process.

The stand-in follows, in order:

* Starlette 0.49.3 decodes the query string with ``urllib.parse.parse_qsl``
  (``starlette/requests.py`` ``query_params`` and ``datastructures.py``
  ``QueryParams``).
* httpx 0.28.1 ``encode_json`` (``httpx/_content.py``) sends the YQL as a
  JSON string.
* Vespa ``SearchHandler.requestMapFromRequest`` reads a JSON POST body via
  ``Json2SingleLevelMap``, which stores string values with Jackson
  ``JsonParser.getText`` (``Json2SingleLevelMap.java``). Jackson 2.18.3
  (``jackson2.vespa.version`` in ``dependency-versions`` 8.609.39) decodes
  ``\\"`` back to ``"`` in ``UTF8StreamJsonParser._decodeEscaped``.
* YQL strings, parentheses, and ``and``/``or`` precedence come from
  ``yqlplus.g4`` (``logical_OR_expression`` is ``logical_AND`` joined by
  ``or``). ``StringUnescaper.unquote`` unescapes string tokens.
* ``YqlParser.buildAnd`` / ``buildOr`` / ``buildNot`` / ``buildTermSearch``
  / ``buildWeightedSet`` lower that tree. ``buildTermSearch`` records that
  ``contains`` on an attribute field matches the whole value.
  ``danswer_chunk.sd.jinja`` indexes ``document_id`` and
  ``access_control_list`` as attributes.
* ``AndSearch`` / ``OrSearch`` combine hits through ``TermwiseHelper``
  ``and_hits_into`` / ``or_hits_into``. ``AndNotSearch.doSeek`` keeps a
  document only when the positive child matches and no negative child does.
  ``WeightedSetTermSearchImpl.doSeek`` matches when any token's child
  iterator matches. ``JsonRenderer.renderHit`` writes each summary field
  into the hit's ``fields`` object, which ``query_vespa`` reads back.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock
from unittest.mock import patch
from urllib.parse import parse_qsl
from urllib.parse import urlencode

import httpx
import pytest
from fastapi import HTTPException

from onyx.auth.permissions import require_permission
from onyx.configs.constants import PUBLIC_DOC_PAT
from onyx.context.search.models import IndexFilters
from onyx.context.search.preprocessing.access_filters import (
    build_access_filters_for_user,
)
from onyx.db.enums import Permission
from onyx.db.models import User
from onyx.document_index.interfaces import VespaChunkRequest
from onyx.document_index.vespa.index import VespaIndex
from onyx.server.documents.document import get_chunk_info

SECRET_DOCUMENT_ID = "secret-doc"
SECRET_CONTENT = "private indexed body"
ALLOWED_DOCUMENT_ID = "allowed-doc"
ALLOWED_CONTENT = "allowed indexed body"
ATTACKER_EMAIL = "attacker@example.com"
OWNER_ACL = "user_email:owner@example.com"
INDEX_NAME = "danswer_chunk"


@dataclass(frozen=True)
class IndexedChunk:
    document_id: str
    chunk_id: int
    content: str
    acl: frozenset[str]
    hidden: bool = False


@dataclass(frozen=True)
class Lit:
    value: str | int | bool


@dataclass(frozen=True)
class Field:
    name: str


@dataclass(frozen=True)
class MapLit:
    items: dict[str, int]


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class Unary:
    op: str
    expr: Expr


@dataclass(frozen=True)
class Binary:
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class BoolOp:
    op: str
    parts: tuple[Expr, ...]


Expr = Lit | Field | MapLit | Call | Unary | Binary | BoolOp
Token = str | tuple[str, str] | tuple[str, int]


def _unescape_yql_string(body: str) -> str:
    """``StringUnescaper.unquote`` after the lexer has consumed the quotes."""
    if "\\" not in body:
        return body
    out: list[str] = []
    index = 0
    simple = {
        "b": "\b",
        "t": "\t",
        "n": "\n",
        "f": "\f",
        "r": "\r",
        '"': '"',
        "'": "'",
        "\\": "\\",
        "/": "/",
    }
    while index < len(body):
        if body[index] != "\\":
            out.append(body[index])
            index += 1
            continue
        escape = body[index + 1]
        if escape == "u":
            out.append(chr(int(body[index + 2 : index + 6], 16)))
            index += 6
            continue
        if escape not in simple:
            raise ValueError(f"Unknown YQL escape: \\{escape}")
        out.append(simple[escape])
        index += 2
    return "".join(out)


def _tokenize(text: str) -> list[Token]:
    """Lexer for the YQL subset emitted by chunk lookup.

    String tokens follow ``yqlplus.g4`` ``STRING``: a quote ends the token,
    and ``ESC_SEQ`` consumes a backslash plus one of the listed characters.
    """
    tokens: list[Token] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if char in {'"', "'"}:
            quote = char
            index += 1
            raw: list[str] = []
            while index < len(text) and text[index] != quote:
                if text[index] == "\\":
                    raw.append(text[index : index + 2])
                    index += 2
                    continue
                raw.append(text[index])
                index += 1
            if index >= len(text) or text[index] != quote:
                raise ValueError("Unterminated YQL string")
            index += 1
            tokens.append(("str", _unescape_yql_string("".join(raw))))
            continue
        if char.isdigit():
            start = index
            while index < len(text) and text[index].isdigit():
                index += 1
            tokens.append(("num", int(text[start:index])))
            continue
        for operator in (">=", "<=", "!="):
            if text.startswith(operator, index):
                tokens.append(operator)
                index += len(operator)
                break
        else:
            if char in "(){},:!><=":
                tokens.append(char)
                index += 1
                continue
            if char.isalpha() or char == "_":
                start = index
                while index < len(text) and (text[index].isalnum() or text[index] == "_"):
                    index += 1
                tokens.append(("id", text[start:index]))
                continue
            raise ValueError(f"Unexpected YQL character: {char!r}")
    return tokens


class _YqlParser:
    def __init__(self, tokens: list[Token]) -> None:
        self._tokens = tokens
        self._index = 0

    def parse(self) -> Expr:
        expr = self._parse_or()
        if self._index != len(self._tokens):
            raise ValueError(f"Trailing YQL tokens: {self._tokens[self._index :]}")
        return expr

    def _peek(self) -> Token | None:
        if self._index >= len(self._tokens):
            return None
        return self._tokens[self._index]

    def _pop(self) -> Token:
        token = self._peek()
        if token is None:
            raise ValueError("Unexpected end of YQL")
        self._index += 1
        return token

    def _accept_word(self, word: str) -> bool:
        token = self._peek()
        if token == ("id", word):
            self._pop()
            return True
        return False

    def _expect(self, token: Token) -> None:
        found = self._pop()
        if found != token:
            raise ValueError(f"Expected {token!r}, found {found!r}")

    def _parse_or(self) -> Expr:
        parts = [self._parse_and()]
        while self._accept_word("or"):
            parts.append(self._parse_and())
        if len(parts) == 1:
            return parts[0]
        return BoolOp("or", tuple(parts))

    def _parse_and(self) -> Expr:
        parts = [self._parse_equality()]
        while self._accept_word("and"):
            parts.append(self._parse_equality())
        if len(parts) == 1:
            return parts[0]
        return BoolOp("and", tuple(parts))

    def _parse_equality(self) -> Expr:
        left = self._parse_relational()
        token = self._peek()
        if token == ("id", "contains") or token in {"=", "==", "!="}:
            operator = "contains" if token == ("id", "contains") else cast(str, token)
            self._pop()
            return Binary(operator, left, self._parse_relational())
        return left

    def _parse_relational(self) -> Expr:
        left = self._parse_unary()
        token = self._peek()
        if token in {">=", "<=", ">", "<"}:
            self._pop()
            return Binary(cast(str, token), left, self._parse_unary())
        return left

    def _parse_unary(self) -> Expr:
        if self._peek() == "!":
            self._pop()
            return Unary("!", self._parse_unary())
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        token = self._peek()
        if token == "(":
            self._pop()
            expr = self._parse_or()
            self._expect(")")
            return expr
        if token == "{":
            return self._parse_map()
        if token == ("id", "true"):
            self._pop()
            return Lit(True)
        if token == ("id", "false"):
            self._pop()
            return Lit(False)
        if isinstance(token, tuple) and token[0] == "str":
            self._pop()
            return Lit(token[1])
        if isinstance(token, tuple) and token[0] == "num":
            self._pop()
            return Lit(token[1])
        if isinstance(token, tuple) and token[0] == "id":
            name = token[1]
            self._pop()
            if self._peek() == "(":
                return self._parse_call(name)
            return Field(name)
        raise ValueError(f"Unexpected YQL token: {token!r}")

    def _parse_call(self, name: str) -> Call:
        self._expect("(")
        args: list[Expr] = []
        if self._peek() != ")":
            args.append(self._parse_or())
            while self._peek() == ",":
                self._pop()
                args.append(self._parse_or())
        self._expect(")")
        return Call(name, tuple(args))

    def _parse_map(self) -> MapLit:
        self._expect("{")
        items: dict[str, int] = {}
        if self._peek() != "}":
            while True:
                key_token = self._pop()
                if not (isinstance(key_token, tuple) and key_token[0] == "str"):
                    raise ValueError(f"Expected map key, found {key_token!r}")
                self._expect(":")
                weight = self._pop()
                if not (isinstance(weight, tuple) and weight[0] == "num"):
                    raise ValueError(f"Expected map weight, found {weight!r}")
                items[key_token[1]] = weight[1]
                if self._peek() != ",":
                    break
                self._pop()
        self._expect("}")
        return MapLit(items)


def _parse_where(yql: str) -> Expr:
    marker = " where "
    start = yql.find(marker)
    if start < 0:
        raise ValueError("YQL has no where clause")
    return _YqlParser(_tokenize(yql[start + len(marker) :])).parse()


def _literal(expr: Expr) -> str | int | bool:
    if not isinstance(expr, Lit):
        raise ValueError(f"Expected literal, found {expr!r}")
    return expr.value


def _field_name(expr: Expr) -> str:
    if not isinstance(expr, Field):
        raise ValueError(f"Expected field, found {expr!r}")
    return expr.name


def _matches(expr: Expr, chunk: IndexedChunk) -> bool:
    if isinstance(expr, BoolOp) and expr.op == "or":
        return any(_matches(part, chunk) for part in expr.parts)
    if isinstance(expr, BoolOp) and expr.op == "and":
        return all(_matches(part, chunk) for part in expr.parts)
    if isinstance(expr, Unary) and expr.op == "!":
        # A pure NOT is a negative child under a true positive item.
        return not _matches(expr.expr, chunk)
    if isinstance(expr, Binary) and expr.op == "contains":
        # Attribute ``contains`` matches the whole field value.
        if _field_name(expr.left) != "document_id":
            return False
        return chunk.document_id == _literal(expr.right)
    if isinstance(expr, Binary) and expr.op in {">=", "<=", ">", "<", "=", "==", "!="}:
        field = _field_name(expr.left)
        value = _literal(expr.right)
        if field == "chunk_id":
            if not isinstance(value, int):
                return False
            if expr.op == ">=":
                return chunk.chunk_id >= value
            if expr.op == "<=":
                return chunk.chunk_id <= value
            if expr.op == ">":
                return chunk.chunk_id > value
            if expr.op == "<":
                return chunk.chunk_id < value
            if expr.op in {"=", "=="}:
                return chunk.chunk_id == value
            return chunk.chunk_id != value
        if field == "hidden" and expr.op in {"=", "=="}:
            return chunk.hidden is value
        return False
    if isinstance(expr, Call) and expr.name == "weightedSet":
        if _field_name(expr.args[0]) != "access_control_list":
            return False
        weights = expr.args[1]
        if not isinstance(weights, MapLit):
            return False
        # Any query token present on the document is a match.
        return any(token in chunk.acl for token in weights.items)
    raise ValueError(f"Unsupported YQL expression: {expr!r}")


def _matching_chunks(yql: str, chunks: list[IndexedChunk]) -> list[IndexedChunk]:
    expr = _parse_where(yql)
    return [chunk for chunk in chunks if _matches(expr, chunk)]


class _VespaSearchHandler(BaseHTTPRequestHandler):
    chunks: list[IndexedChunk] = []
    last_yql: str = ""

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        yql = body["yql"]
        type(self).last_yql = yql
        try:
            hits = _matching_chunks(yql, self.chunks)
        except ValueError as exc:
            payload = json.dumps({"root": {"errors": [str(exc)]}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        children = [
            {
                "relevance": 1.0,
                "fields": {
                    "document_id": hit.document_id,
                    "chunk_id": hit.chunk_id,
                    "content": hit.content,
                    "blurb": hit.content,
                    "source_type": "file",
                    "source_links": {},
                    "semantic_identifier": hit.document_id,
                    "title": "",
                    "section_continuation": False,
                    "hidden": hit.hidden,
                    "doc_summary": "",
                    "chunk_context": "",
                    "boost": 1,
                },
            }
            for hit in hits
        ]
        payload = json.dumps({"root": {"children": children}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def indexed_chunks() -> list[IndexedChunk]:
    attacker_acl = build_access_filters_for_user(_basic_user(), MagicMock())
    return [
        IndexedChunk(
            document_id=ALLOWED_DOCUMENT_ID,
            chunk_id=0,
            content=ALLOWED_CONTENT,
            acl=frozenset(attacker_acl),
        ),
        IndexedChunk(
            document_id=SECRET_DOCUMENT_ID,
            chunk_id=0,
            content=SECRET_CONTENT,
            acl=frozenset({OWNER_ACL}),
        ),
    ]


@pytest.fixture
def vespa_search(indexed_chunks: list[IndexedChunk]) -> Iterator[str]:
    """Serve the chunk corpus at the URL chunk retrieval POSTs to."""
    _VespaSearchHandler.chunks = indexed_chunks
    server = ThreadingHTTPServer(("127.0.0.1", 0), _VespaSearchHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/search/"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _basic_user() -> User:
    user = MagicMock(spec=User)
    user.email = ATTACKER_EMAIL
    user.is_anonymous = False
    user.effective_permissions = [Permission.BASIC_ACCESS.value]
    return cast(User, user)


def _search_settings() -> SimpleNamespace:
    return SimpleNamespace(
        index_name=INDEX_NAME,
        large_chunks_enabled=False,
        provider_type=None,
        model_name="unused",
    )


def _plain_vespa_client() -> httpx.Client:
    # The product client enables HTTP/2. The stand-in speaks HTTP/1.1.
    # The body is still the JSON ``query_vespa`` builds.
    return httpx.Client(timeout=5.0)


def _decode_document_id(document_id: str) -> str:
    """Decode the way Starlette 0.49.3 builds ``request.query_params``."""
    raw_query = urlencode({"document_id": document_id, "chunk_id": "0"}).encode()
    decoded = parse_qsl(raw_query.decode("latin-1"), keep_blank_values=True)
    values = dict(decoded)
    assert values["chunk_id"] == "0"
    return values["document_id"]


def _lookup(document_id: str, vespa_search: str) -> str:
    decoded_document_id = _decode_document_id(document_id)
    with (
        patch(
            "onyx.server.documents.document.get_current_search_settings",
            return_value=_search_settings(),
        ),
        patch(
            "onyx.document_index.factory.get_opensearch_retrieval_state",
            return_value=False,
        ),
        patch(
            "onyx.server.documents.document.get_tokenizer",
            return_value=SimpleNamespace(encode=lambda text: [0] * len(text)),
        ),
        patch(
            "onyx.document_index.vespa.chunk_retrieval.SEARCH_ENDPOINT",
            vespa_search,
        ),
        patch(
            "onyx.document_index.vespa.chunk_retrieval.get_vespa_http_client",
            _plain_vespa_client,
        ),
    ):
        try:
            info = get_chunk_info(
                document_id=decoded_document_id,
                chunk_id=0,
                user=_basic_user(),
                db_session=MagicMock(),
            )
        except HTTPException as exc:
            assert exc.status_code == 404, _VespaSearchHandler.last_yql
            return ""
    return info.content


def test_basic_user_passes_chunk_lookup_permission_gate() -> None:
    user = _basic_user()
    dependency = require_permission(Permission.BASIC_ACCESS)

    assert asyncio.run(dependency(user=user)) is user


def test_chunk_lookup_returns_text_for_a_document_the_caller_can_access(
    vespa_search: str,
) -> None:
    content = _lookup(ALLOWED_DOCUMENT_ID, vespa_search)

    assert content == ALLOWED_CONTENT


def test_chunk_lookup_hides_a_document_outside_the_caller_acl(
    vespa_search: str,
) -> None:
    content = _lookup(SECRET_DOCUMENT_ID, vespa_search)

    assert content == ""
    assert SECRET_CONTENT not in content


def test_closing_only_the_quote_does_not_escape_the_access_check(
    vespa_search: str,
) -> None:
    """The id clause is parenthesized, so an ``or`` that stays inside it
    is still AND-ed with the access-control clause."""
    document_id = f'no-such-doc" or document_id contains "{SECRET_DOCUMENT_ID}'

    content = _lookup(document_id, vespa_search)

    assert content == ""


def test_injected_document_id_does_not_return_private_chunk_text(
    vespa_search: str,
) -> None:
    """A document id that closes the quote and the surrounding parenthesis
    must not return a chunk the caller's ACL does not cover."""
    document_id = f'no-such-doc") or (document_id contains "{SECRET_DOCUMENT_ID}'

    content = _lookup(document_id, vespa_search)

    assert SECRET_CONTENT not in content
    assert content == ""


def test_id_based_retrieval_rejects_injected_document_id(
    vespa_search: str,
    indexed_chunks: list[IndexedChunk],
) -> None:
    """Same query builder used by chunk lookup, open-url retrieval, and
    adjacent-chunk expansion. The returned chunks must be documents the
    caller's ACL covers, not a document introduced by the id string."""
    attacker_acl = build_access_filters_for_user(_basic_user(), MagicMock())
    document_id = f'no-such-doc") or (document_id contains "{SECRET_DOCUMENT_ID}'
    filters = IndexFilters(access_control_list=attacker_acl)
    index = VespaIndex(
        index_name=INDEX_NAME,
        secondary_index_name=None,
        large_chunks_enabled=False,
        secondary_large_chunks_enabled=None,
    )
    with (
        patch(
            "onyx.document_index.vespa.chunk_retrieval.SEARCH_ENDPOINT",
            vespa_search,
        ),
        patch(
            "onyx.document_index.vespa.chunk_retrieval.get_vespa_http_client",
            _plain_vespa_client,
        ),
    ):
        chunks = index.id_based_retrieval(
            chunk_requests=[
                VespaChunkRequest(
                    document_id=document_id,
                    min_chunk_ind=0,
                    max_chunk_ind=0,
                )
            ],
            filters=filters,
            batch_retrieval=True,
        )

    returned_ids = {chunk.document_id for chunk in chunks}
    allowed_ids = {
        chunk.document_id
        for chunk in indexed_chunks
        if chunk.acl.intersection(attacker_acl)
    }
    assert returned_ids <= allowed_ids
    assert SECRET_DOCUMENT_ID not in returned_ids
    assert all(SECRET_CONTENT not in chunk.content for chunk in chunks)
    assert PUBLIC_DOC_PAT in attacker_acl
