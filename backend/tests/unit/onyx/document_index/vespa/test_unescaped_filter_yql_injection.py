"""Document-set names and tag values must not widen Vespa document access.

A signed-in user can send these strings on a chat message, an enterprise
search request, or an admin/curator search. They are copied into the YQL
where-clause next to that user's access-control list. These tests fail while
a quote in either string can close the literal and add ``or true``. They pass
once that value can no longer make another user's chunk match.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest

from ee.onyx.server.query_and_chat.models import SendSearchQueryRequest
from onyx.configs.constants import INDEX_SEPARATOR
from onyx.configs.constants import PUBLIC_DOC_PAT
from onyx.context.search.models import BaseFilters
from onyx.context.search.models import ChunkSearchRequest
from onyx.context.search.models import IndexFilters
from onyx.context.search.models import InferenceChunk
from onyx.context.search.models import InferenceChunkUncleaned
from onyx.context.search.models import Tag
from onyx.context.search.pipeline import search_pipeline
from onyx.db.models import User
from onyx.document_index.interfaces import VespaChunkRequest
from onyx.document_index.vespa.index import VespaIndex
from onyx.natural_language_processing.search_nlp_models import EmbeddingModel
from onyx.server.query_and_chat.models import AdminSearchRequest
from onyx.server.query_and_chat.models import SendMessageRequest
from shared_configs.contextvars import get_current_tenant_id


_CALLER_EMAIL = "caller@example.com"
_OWNER_EMAIL = "owner@example.com"
_CALLER_ACL = [f"user_email:{_CALLER_EMAIL}", PUBLIC_DOC_PAT]
_ALLOWED_DOCUMENT_ID = "allowed-doc"
_SECRET_DOCUMENT_ID = "secret-doc"
_ALLOWED_CONTENT = "allowed-visible-text"
_SECRET_CONTENT = "secret-only-text"
_BENIGN_DOCUMENT_SET = "team"
_BENIGN_TAG_KEY = "dept"
_BENIGN_TAG_VALUE = "eng"
# Closes the quoted YQL string, then adds a match-everything term. Vespa's
# grammar parses `and` above `or`, and the literal `true` matches every hit.
_DOCUMENT_SET_PAYLOAD = 'injected") or true or (document_sets contains "injected'
_TAG_VALUE_PAYLOAD = 'eng") or true or (metadata_list contains "eng'
_TAG_KEY_PAYLOAD = 'dept") or true or (metadata_list contains "dept'


class _YqlStandInError(Exception):
    """Raised when this file's Vespa stand-in cannot evaluate a query."""


@dataclass(frozen=True)
class _IndexedChunk:
    document_id: str
    content: str
    chunk_id: int
    hidden: bool
    access_control_list: frozenset[str]
    document_sets: frozenset[str]
    metadata_list: frozenset[str]
    source_type: str


def _corpus() -> list[_IndexedChunk]:
    return [
        _IndexedChunk(
            document_id=_ALLOWED_DOCUMENT_ID,
            content=_ALLOWED_CONTENT,
            chunk_id=0,
            hidden=False,
            access_control_list=frozenset(_CALLER_ACL),
            document_sets=frozenset({_BENIGN_DOCUMENT_SET}),
            metadata_list=frozenset({f"{_BENIGN_TAG_KEY}{INDEX_SEPARATOR}{_BENIGN_TAG_VALUE}"}),
            source_type="web",
        ),
        _IndexedChunk(
            document_id=_SECRET_DOCUMENT_ID,
            content=_SECRET_CONTENT,
            chunk_id=0,
            hidden=False,
            access_control_list=frozenset({f"user_email:{_OWNER_EMAIL}"}),
            document_sets=frozenset({"private"}),
            metadata_list=frozenset({f"{_BENIGN_TAG_KEY}{INDEX_SEPARATOR}secret"}),
            source_type="web",
        ),
    ]


class _Node:
    def matches(self, doc: _IndexedChunk, params: Mapping[str, object]) -> bool:
        raise NotImplementedError


@dataclass(frozen=True)
class _TrueNode(_Node):
    def matches(self, doc: _IndexedChunk, params: Mapping[str, object]) -> bool:
        del doc, params
        return True


@dataclass(frozen=True)
class _FalseNode(_Node):
    def matches(self, doc: _IndexedChunk, params: Mapping[str, object]) -> bool:
        del doc, params
        return False


@dataclass(frozen=True)
class _NotNode(_Node):
    item: _Node

    def matches(self, doc: _IndexedChunk, params: Mapping[str, object]) -> bool:
        return not self.item.matches(doc, params)


@dataclass(frozen=True)
class _AndNode(_Node):
    items: tuple[_Node, ...]

    def matches(self, doc: _IndexedChunk, params: Mapping[str, object]) -> bool:
        return all(item.matches(doc, params) for item in self.items)


@dataclass(frozen=True)
class _OrNode(_Node):
    items: tuple[_Node, ...]

    def matches(self, doc: _IndexedChunk, params: Mapping[str, object]) -> bool:
        return any(item.matches(doc, params) for item in self.items)


@dataclass(frozen=True)
class _FieldNode:
    name: str


@dataclass(frozen=True)
class _StringNode:
    value: str


@dataclass(frozen=True)
class _NumberNode:
    value: int | float


@dataclass(frozen=True)
class _ParamNode:
    name: str


@dataclass(frozen=True)
class _MapNode:
    items: tuple[tuple[str, object], ...]


_Operand = _FieldNode | _StringNode | _NumberNode | _TrueNode | _FalseNode | _ParamNode
_Argument = _Node | _MapNode | _Operand


@dataclass(frozen=True)
class _WeightedSetNode(_Node):
    field: str
    keys: tuple[str, ...]

    def matches(self, doc: _IndexedChunk, params: Mapping[str, object]) -> bool:
        del params
        values = _field_values(doc, self.field)
        return any(key in values for key in self.keys)


@dataclass(frozen=True)
class _MatchCandidatesNode(_Node):
    """nearestNeighbor / userInput choose candidates; they are not an ACL."""

    def matches(self, doc: _IndexedChunk, params: Mapping[str, object]) -> bool:
        del doc, params
        return True


@dataclass(frozen=True)
class _CompareNode(_Node):
    left: _Operand
    op: str
    right: _Operand

    def matches(self, doc: _IndexedChunk, params: Mapping[str, object]) -> bool:
        if not isinstance(self.left, _FieldNode):
            raise _YqlStandInError(f"comparison left side is not a field: {self.left}")
        if self.op == "contains":
            return _literal_string(self.right, params) in _field_values(doc, self.left.name)
        if self.op == "=" and self.left.name == "hidden":
            return doc.hidden is _literal_bool(self.right)
        if self.op in {">=", "<=", ">", "<", "="} and self.left.name == "chunk_id":
            return _compare_number(doc.chunk_id, self.op, _literal_number(self.right))
        raise _YqlStandInError(f"unsupported comparison {self.left.name} {self.op} {self.right}")


def _field_values(doc: _IndexedChunk, field: str) -> frozenset[str]:
    if field == "access_control_list":
        return doc.access_control_list
    if field == "document_sets":
        return doc.document_sets
    if field == "metadata_list":
        return doc.metadata_list
    if field == "source_type":
        return frozenset({doc.source_type})
    if field == "document_id":
        return frozenset({doc.document_id})
    if field in {"content", "content_summary", "title"}:
        return frozenset({doc.content})
    raise _YqlStandInError(f"unsupported field {field}")


def _literal_string(operand: _Operand, params: Mapping[str, object]) -> str:
    if isinstance(operand, _StringNode):
        return operand.value
    if isinstance(operand, _ParamNode):
        if operand.name not in params:
            raise _YqlStandInError(f"YQL parameter {operand.name} was not bound")
        return str(params[operand.name])
    raise _YqlStandInError(f"expected a string, got {operand}")


def _literal_bool(operand: _Operand) -> bool:
    if isinstance(operand, _TrueNode):
        return True
    if isinstance(operand, _FalseNode):
        return False
    raise _YqlStandInError(f"expected a boolean, got {operand}")


def _literal_number(operand: _Operand) -> int | float:
    if isinstance(operand, _NumberNode):
        return operand.value
    raise _YqlStandInError(f"expected a number, got {operand}")


def _compare_number(left: int, op: str, right: int | float) -> bool:
    if op == ">=":
        return left >= right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == "<":
        return left < right
    if op == "=":
        return left == right
    raise _YqlStandInError(f"unsupported numeric operator {op}")


class _YqlParser:
    """Where-clause parser for the YQL grammar shipped in Vespa 8.609.39.

    ``logical_OR_expression`` is an ``and``-expression joined by ``or``, so
    ``and`` binds more tightly. A boolean ``true`` literal is its own
    expression. String literals end at the first unescaped quote and accept
    the grammar's backslash escapes.
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._i = 0

    def parse(self) -> _Node:
        expr = self._parse_expr()
        self._skip()
        if self._i != len(self._text):
            raise _YqlStandInError(f"unparsed YQL at {self._i}: {self._text[self._i : self._i + 80]!r}")
        return expr

    def _parse_expr(self) -> _Node:
        self._skip()
        if self._peek() == "{":
            checkpoint = self._i
            annotation = self._parse_map()
            self._skip()
            if self._can_start_expr():
                # `{targetHits: N}` / `{grammar: ...}` do not themselves match.
                del annotation
                return self._parse_expr()
            self._i = checkpoint
        return self._parse_or()

    def _parse_or(self) -> _Node:
        items = [self._parse_and()]
        while self._peek_keyword("or"):
            self._consume_keyword("or")
            items.append(self._parse_and())
        if len(items) == 1:
            return items[0]
        return _OrNode(tuple(items))

    def _parse_and(self) -> _Node:
        items = [self._parse_compare()]
        while self._peek_keyword("and"):
            self._consume_keyword("and")
            items.append(self._parse_compare())
        if len(items) == 1:
            return items[0]
        return _AndNode(tuple(items))

    def _parse_compare(self) -> _Node:
        left = self._parse_unary()
        op = self._peek_compare_op()
        if op is None:
            if not isinstance(left, _Node):
                raise _YqlStandInError(f"bare value is not a condition: {left}")
            return left
        self._consume_op(op)
        right = self._parse_unary()
        if not isinstance(left, _FieldNode):
            raise _YqlStandInError(f"comparison left side is not a field: {left}")
        if not _is_operand(right):
            raise _YqlStandInError(f"comparison right side is not a value: {right}")
        return _CompareNode(left, op, right)

    def _parse_unary(self) -> _Node | _Operand:
        if self._peek() == "!":
            self._consume("!")
            item = self._parse_unary()
            if not isinstance(item, _Node):
                raise _YqlStandInError(f"cannot negate {item}")
            return _NotNode(item)
        return self._parse_primary()

    def _parse_primary(self) -> _Node | _Operand:
        self._skip()
        ch = self._peek()
        if ch == "(":
            self._consume("(")
            expr = self._parse_expr()
            self._consume(")")
            return expr
        if ch in {'"', "'"}:
            return _StringNode(self._read_string())
        if ch == "@":
            return self._parse_param()
        if ch.isdigit() or (ch == "-" and self._peek_ahead(1).isdigit()):
            return _NumberNode(self._read_number())
        if self._starts_ident():
            word = self._read_ident()
            if word == "true":
                return _TrueNode()
            if word == "false":
                return _FalseNode()
            self._skip()
            if self._peek() == "(":
                return self._parse_call(word)
            return _FieldNode(word)
        raise _YqlStandInError(f"unexpected YQL at {self._i}: {self._text[self._i : self._i + 40]!r}")

    def _parse_call(self, name: str) -> _Node:
        self._consume("(")
        args: list[_Argument] = []
        self._skip()
        if self._peek() != ")":
            args.append(self._parse_argument())
            while self._peek() == ",":
                self._consume(",")
                args.append(self._parse_argument())
        self._consume(")")
        if name == "weightedSet":
            if len(args) != 2 or not isinstance(args[0], _FieldNode):
                raise _YqlStandInError(f"bad weightedSet arguments {args}")
            if not isinstance(args[1], _MapNode):
                raise _YqlStandInError(f"weightedSet expects a map, got {args[1]}")
            return _WeightedSetNode(args[0].name, tuple(key for key, _ in args[1].items))
        if name in {"nearestNeighbor", "userInput"}:
            return _MatchCandidatesNode()
        raise _YqlStandInError(f"unsupported YQL call {name}")

    def _parse_argument(self) -> _Argument:
        self._skip()
        if self._peek() == "{":
            mapping = self._parse_map()
            self._skip()
            if self._can_start_expr():
                return self._parse_expr()
            return mapping
        if self._peek() == "@":
            return self._parse_param()
        if self._starts_ident():
            word = self._read_ident()
            self._skip()
            if word == "true":
                return _TrueNode()
            if word == "false":
                return _FalseNode()
            if self._peek() == "(":
                return self._parse_call(word)
            left = _FieldNode(word)
            op = self._peek_compare_op()
            if op is None:
                return left
            self._consume_op(op)
            right = self._parse_unary()
            if not _is_operand(right):
                raise _YqlStandInError(f"comparison right side is not a value: {right}")
            return _CompareNode(left, op, right)
        return self._parse_expr()

    def _parse_map(self) -> _MapNode:
        self._consume("{")
        items: list[tuple[str, object]] = []
        self._skip()
        if self._peek() != "}":
            while True:
                key = self._parse_property_name()
                self._consume(":")
                value = self._parse_scalar()
                items.append((key, value))
                self._skip()
                if self._peek() != ",":
                    break
                self._consume(",")
        self._consume("}")
        return _MapNode(tuple(items))

    def _parse_property_name(self) -> str:
        self._skip()
        if self._peek() in {'"', "'"}:
            return self._read_string()
        if self._starts_ident():
            return self._read_ident()
        raise _YqlStandInError(f"expected a map key at {self._i}: {self._text[self._i : self._i + 20]!r}")

    def _parse_scalar(self) -> object:
        self._skip()
        ch = self._peek()
        if ch in {'"', "'"}:
            return self._read_string()
        if ch.isdigit() or (ch == "-" and self._peek_ahead(1).isdigit()):
            return self._read_number()
        if self._starts_ident():
            word = self._read_ident()
            if word == "true":
                return True
            if word == "false":
                return False
            return word
        raise _YqlStandInError(f"expected a literal at {self._i}: {self._text[self._i : self._i + 20]!r}")

    def _parse_param(self) -> _ParamNode:
        self._consume("@")
        return _ParamNode(self._read_ident())

    def _peek_compare_op(self) -> str | None:
        if self._peek_keyword("contains"):
            return "contains"
        self._skip()
        for op in (">=", "<=", "!=", "=", ">", "<"):
            if self._text.startswith(op, self._i):
                return op
        return None

    def _consume_op(self, op: str) -> None:
        if op == "contains":
            self._consume_keyword("contains")
            return
        self._skip()
        if not self._text.startswith(op, self._i):
            raise _YqlStandInError(f"expected {op} at {self._i}")
        self._i += len(op)

    def _peek_keyword(self, word: str) -> bool:
        self._skip()
        if not self._starts_ident():
            return False
        saved = self._i
        ident = self._read_ident()
        self._i = saved
        return ident == word

    def _consume_keyword(self, word: str) -> None:
        if not self._peek_keyword(word):
            raise _YqlStandInError(f"expected {word} at {self._i}")
        self._read_ident()

    def _can_start_expr(self) -> bool:
        ch = self._peek()
        return ch in {"(", "!", "@", '"', "'", "{"} or ch.isdigit() or self._starts_ident()

    def _starts_ident(self) -> bool:
        ch = self._peek()
        return ch.isalpha() or ch == "_"

    def _read_ident(self) -> str:
        self._skip()
        start = self._i
        if start >= len(self._text) or not (self._text[start].isalpha() or self._text[start] == "_"):
            raise _YqlStandInError(f"expected an identifier at {self._i}: {self._text[self._i : self._i + 20]!r}")
        self._i += 1
        while self._i < len(self._text) and (self._text[self._i].isalnum() or self._text[self._i] in {"_", "-"}):
            self._i += 1
        return self._text[start : self._i]

    def _read_number(self) -> int | float:
        self._skip()
        start = self._i
        if self._peek() == "-":
            self._i += 1
        if self._i >= len(self._text) or not self._text[self._i].isdigit():
            raise _YqlStandInError(f"expected a number at {start}")
        while self._i < len(self._text) and self._text[self._i].isdigit():
            self._i += 1
        if self._i < len(self._text) and self._text[self._i] == ".":
            self._i += 1
            while self._i < len(self._text) and self._text[self._i].isdigit():
                self._i += 1
            return float(self._text[start : self._i])
        return int(self._text[start : self._i])

    def _read_string(self) -> str:
        self._skip()
        quote = self._peek()
        if quote not in {'"', "'"}:
            raise _YqlStandInError(f"expected a string at {self._i}")
        self._i += 1
        chars: list[str] = []
        while self._i < len(self._text):
            ch = self._text[self._i]
            if ch == "\\":
                self._i += 1
                if self._i >= len(self._text):
                    raise _YqlStandInError("truncated string escape")
                escaped = self._text[self._i]
                self._i += 1
                mapped = {
                    "b": "\b",
                    "t": "\t",
                    "n": "\n",
                    "f": "\f",
                    "r": "\r",
                    '"': '"',
                    "'": "'",
                    "\\": "\\",
                    "/": "/",
                }.get(escaped)
                if mapped is None:
                    if escaped != "u":
                        raise _YqlStandInError(f"invalid string escape \\{escaped}")
                    hex_digits = self._text[self._i : self._i + 4]
                    if len(hex_digits) != 4 or any(digit not in "0123456789abcdefABCDEF" for digit in hex_digits):
                        raise _YqlStandInError("invalid unicode escape")
                    chars.append(chr(int(hex_digits, 16)))
                    self._i += 4
                    continue
                chars.append(mapped)
                continue
            if ch == quote:
                self._i += 1
                return "".join(chars)
            chars.append(ch)
            self._i += 1
        raise _YqlStandInError("unterminated string")

    def _peek(self) -> str:
        self._skip()
        if self._i >= len(self._text):
            return ""
        return self._text[self._i]

    def _peek_ahead(self, offset: int) -> str:
        self._skip()
        index = self._i + offset
        if index >= len(self._text):
            return ""
        return self._text[index]

    def _consume(self, token: str) -> None:
        self._skip()
        if not self._text.startswith(token, self._i):
            raise _YqlStandInError(f"expected {token!r} at {self._i}: {self._text[self._i : self._i + 40]!r}")
        self._i += len(token)

    def _skip(self) -> None:
        while self._i < len(self._text) and self._text[self._i] in {" ", "\t", "\r", "\n"}:
            self._i += 1


def _is_operand(value: _Node | _Operand) -> bool:
    return isinstance(value, (_FieldNode, _StringNode, _NumberNode, _TrueNode, _FalseNode, _ParamNode))


def _where_clause(yql: str) -> str:
    marker = " where "
    index = yql.find(marker)
    if index < 0:
        raise _YqlStandInError(f"YQL has no where clause: {yql}")
    return yql[index + len(marker) :]


def _matching_chunks(params: Mapping[str, object], corpus: list[_IndexedChunk]) -> list[InferenceChunkUncleaned]:
    yql = params.get("yql")
    if not isinstance(yql, str):
        raise _YqlStandInError(f"query has no yql string: {params!r}")
    expr = _YqlParser(_where_clause(yql)).parse()
    from onyx.configs.constants import DocumentSource

    chunks: list[InferenceChunkUncleaned] = []
    for doc in corpus:
        if not expr.matches(doc, params):
            continue
        chunks.append(
            InferenceChunkUncleaned(
                chunk_id=doc.chunk_id,
                blurb=doc.content,
                content=doc.content,
                source_links={0: ""},
                image_file_id=None,
                section_continuation=False,
                document_id=doc.document_id,
                source_type=DocumentSource(doc.source_type),
                semantic_identifier=doc.document_id,
                title=None,
                boost=0,
                score=1.0,
                hidden=doc.hidden,
                metadata={},
                match_highlights=[],
                doc_summary="",
                chunk_context="",
                updated_at=None,
                metadata_suffix=None,
            )
        )
    return chunks


class _FakeEmbeddingModel:
    def encode(self, queries: list[str], text_type: object = None) -> list[list[float]]:
        del text_type
        return [[0.1, 0.2] for _ in queries]


def _caller() -> User:
    return cast(
        User,
        SimpleNamespace(
            id=uuid4(),
            is_anonymous=False,
            email=_CALLER_EMAIL,
        ),
    )


def _index() -> VespaIndex:
    return VespaIndex(
        index_name="danswer_chunk",
        secondary_index_name=None,
        large_chunks_enabled=False,
        secondary_large_chunks_enabled=None,
        multitenant=False,
    )


def _user_filters(
    *,
    document_set: list[str] | None,
    tags: list[Tag] | None,
) -> BaseFilters:
    return BaseFilters(document_set=document_set, tags=tags)


def _admin_filters(filters: BaseFilters) -> IndexFilters:
    # admin_search copies these fields straight into IndexFilters.
    return IndexFilters(
        source_type=filters.source_type,
        document_set=filters.document_set,
        time_cutoff=filters.time_cutoff,
        tags=filters.tags,
        access_control_list=list(_CALLER_ACL),
        tenant_id=get_current_tenant_id(),
    )


def _payload(field: str) -> tuple[list[str] | None, list[Tag] | None]:
    if field == "document_set":
        return [_DOCUMENT_SET_PAYLOAD], None
    if field == "tag_value":
        return None, [Tag(tag_key=_BENIGN_TAG_KEY, tag_value=_TAG_VALUE_PAYLOAD)]
    if field == "tag_key":
        return None, [Tag(tag_key=_TAG_KEY_PAYLOAD, tag_value=_BENIGN_TAG_VALUE)]
    raise AssertionError(f"unknown field {field}")


def _run_entry(
    entry: str,
    *,
    document_set: list[str] | None,
    tags: list[Tag] | None,
    monkeypatch: pytest.MonkeyPatch,
    reject_as_empty: bool = False,
) -> list[InferenceChunk]:
    corpus = _corpus()

    def _query(params: Mapping[str, object]) -> list[InferenceChunkUncleaned]:
        return _matching_chunks(params, corpus)

    monkeypatch.setattr("onyx.document_index.vespa.vespa_document_index.query_vespa", _query)
    monkeypatch.setattr("onyx.document_index.vespa.index.query_vespa", _query)
    monkeypatch.setattr("onyx.document_index.vespa.chunk_retrieval.query_vespa", _query)
    filters = _user_filters(document_set=document_set, tags=tags)
    index = _index()
    try:
        return _dispatch(entry, index, filters)
    except _YqlStandInError:
        raise
    except Exception:
        if reject_as_empty:
            return []
        raise


def _dispatch(entry: str, index: VespaIndex, filters: BaseFilters) -> list[InferenceChunk]:
    if entry == "chat":
        # SendMessageRequest.internal_search_filters is what the chat worker
        # puts on the internal search tool, which then calls search_pipeline.
        request = SendMessageRequest(
            message="quarterly revenue",
            forced_tool_id=1,
            internal_search_filters=filters,
        )
        return search_pipeline(
            chunk_search_request=ChunkSearchRequest(
                query=request.message,
                user_selected_filters=request.internal_search_filters,
                limit=10,
            ),
            document_index=index,
            user=_caller(),
            persona_search_info=None,
            acl_filters=list(_CALLER_ACL),
            embedding_model=cast(EmbeddingModel, _FakeEmbeddingModel()),
            prefetched_federated_retrieval_infos=[],
        )
    if entry == "ee_search":
        request = SendSearchQueryRequest(
            search_query="quarterly revenue",
            filters=filters,
            include_content=True,
            run_query_expansion=False,
        )
        return search_pipeline(
            chunk_search_request=ChunkSearchRequest(
                query=request.search_query,
                user_selected_filters=request.filters,
                limit=request.num_hits,
            ),
            document_index=index,
            user=_caller(),
            persona_search_info=None,
            acl_filters=list(_CALLER_ACL),
            embedding_model=cast(EmbeddingModel, _FakeEmbeddingModel()),
            prefetched_federated_retrieval_infos=[],
        )
    built = _admin_filters(filters)
    if entry == "admin_query":
        request = AdminSearchRequest(query="quarterly revenue", filters=filters)
        return index.admin_retrieval(
            query=request.query,
            query_embedding=[0.1, 0.2],
            filters=_admin_filters(request.filters),
            num_to_retrieve=10,
        )
    if entry == "admin_random":
        request = AdminSearchRequest(query="", filters=filters)
        return index.random_retrieval(filters=_admin_filters(request.filters), num_to_retrieve=10)
    if entry == "id_batch":
        # Chunk fetch uses the same filter string. Ask only for the allowed
        # document; a broken where-clause still returns the other document.
        return index.id_based_retrieval(
            chunk_requests=[
                VespaChunkRequest(
                    document_id=_ALLOWED_DOCUMENT_ID,
                    min_chunk_ind=0,
                    max_chunk_ind=0,
                )
            ],
            filters=built,
            batch_retrieval=True,
        )
    raise AssertionError(f"unknown entry {entry}")


_ENTRIES = ["chat", "ee_search", "admin_query", "admin_random", "id_batch"]
_FIELDS = ["document_set", "tag_value", "tag_key"]


def _contents(chunks: list[InferenceChunk]) -> list[str]:
    return [chunk.content for chunk in chunks]


@pytest.mark.parametrize("entry", _ENTRIES)
def test_benign_document_set_returns_only_the_callers_document(entry: str, monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = _run_entry(
        entry,
        document_set=[_BENIGN_DOCUMENT_SET],
        tags=None,
        monkeypatch=monkeypatch,
    )
    contents = _contents(chunks)
    assert _ALLOWED_CONTENT in contents
    assert _SECRET_CONTENT not in contents


@pytest.mark.parametrize("entry", _ENTRIES)
@pytest.mark.parametrize("field", _FIELDS)
def test_filter_value_cannot_return_another_users_document(entry: str, field: str, monkeypatch: pytest.MonkeyPatch) -> None:
    document_set, tags = _payload(field)
    chunks = _run_entry(
        entry,
        document_set=document_set,
        tags=tags,
        monkeypatch=monkeypatch,
        reject_as_empty=True,
    )
    assert _SECRET_CONTENT not in _contents(chunks)
    assert _SECRET_DOCUMENT_ID not in {chunk.document_id for chunk in chunks}


def test_vespa_true_literal_matches_every_document_at_or_precedence() -> None:
    """Locks the stand-in to Vespa 8.609.39 AND/OR precedence and TrueItem."""
    caller = _corpus()[0]
    secret = _corpus()[1]
    expr = _YqlParser(
        'weightedSet(access_control_list, {"user_email:caller@example.com":1}) and (document_sets contains "x") or true'
    ).parse()
    assert expr.matches(caller, {})
    assert expr.matches(secret, {})
    escaped = _YqlParser(
        r'(document_sets contains "x\") or true or (document_sets contains \"x") '
        'and weightedSet(access_control_list, {"user_email:caller@example.com":1})'
    ).parse()
    assert not escaped.matches(secret, {})
