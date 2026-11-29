"""CPU bound for opening GIFs that carry many comment blocks.

Pillow 12.1.1 copies comment bytes quadratically while reading GIF frame zero
inside Image.open. Project image uploads, oversized-image resize, and PDF image
extraction all reach that parser. These tests fail on that version and pass
once opening the same files stays within the time bound (Pillow 13.0.0 does).
"""

import time
from collections.abc import Callable
from io import BytesIO
from typing import TypeVar
from unittest.mock import MagicMock

import pytest
from fastapi import UploadFile
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject
from pypdf.generic import DictionaryObject
from pypdf.generic import NameObject
from pypdf.generic import NumberObject

from onyx.configs.app_configs import DEFAULT_USER_FILE_MAX_UPLOAD_SIZE_MB
from onyx.file_processing.extract_file_text import get_file_ext
from onyx.file_processing.extract_file_text import read_pdf_file
from onyx.file_processing.file_types import OnyxFileExtensions
from onyx.file_processing.image_summarization import _resize_image_if_needed
from onyx.natural_language_processing.utils import BaseTokenizer
from onyx.server.features.projects import projects_file_utils as utils
from onyx.server.settings.models import Settings

_T = TypeVar("_T")

# 1x1 logical screen, no global color table.
_GIF_SCREEN = (
    b"GIF89a" + (1).to_bytes(2, "little") + (1).to_bytes(2, "little") + b"\x00\x00\x00"
)
# Graphic-control extension, 1x1 image descriptor, one LZW sub-block, trailer.
_GIF_IMAGE = bytes.fromhex(
    "21f9040100000000" "2c000000000100010000" "0202440100" "3b"
)
_COMMENT_UNIT = bytes([255]) + (b"A" * 255)
_COMMENT_EXTENSION = b"\x21\xfe" + _COMMENT_UNIT + b"\x00"

# Large enough that Pillow 12.1.1 spends multiple seconds in GifImageFile._seek,
# and small enough that Pillow 13.0.0 finishes well under MAX_OPEN_SECONDS even
# on a much slower machine. The payload stays under the default 100 MB upload cap.
_COMMENT_BLOCK_COUNT = 32_000
_MAX_OPEN_SECONDS = 1.0
# ceil(1/16) * ceil(1/16) + 32 overhead. Confirms the open returned real dimensions.
_ONE_PIXEL_TOKEN_COUNT = 33
_RESIZE_LIMIT_BYTES = 20 * 1024 * 1024


class _Tokenizer(BaseTokenizer):
    def encode(self, text: str) -> list[int]:
        return [1] * len(text)

    def tokenize(self, text: str) -> list[str]:
        return list(text)

    def decode(self, tokens: list[int]) -> str:
        return ""


def _gif_with_comment_extensions(count: int) -> bytes:
    """GIF89a whose frame-zero comments are separate comment extensions."""
    return _GIF_SCREEN + (_COMMENT_EXTENSION * count) + _GIF_IMAGE


def _gif_with_comment_subblocks(count: int) -> bytes:
    """GIF89a whose frame-zero comment is one extension of many sub-blocks."""
    comment = b"\x21\xfe" + (_COMMENT_UNIT * count) + b"\x00"
    return _GIF_SCREEN + comment + _GIF_IMAGE


def _gif_exceeding_resize_limit() -> bytes:
    """Comment GIF larger than _resize_image_if_needed's 20 MB gate."""
    overhead = len(_GIF_SCREEN) + len(_GIF_IMAGE)
    count = (_RESIZE_LIMIT_BYTES - overhead) // len(_COMMENT_EXTENSION) + 1
    payload = _gif_with_comment_extensions(count)
    assert len(payload) > _RESIZE_LIMIT_BYTES
    return payload


def _pdf_with_gif_image(gif: bytes) -> bytes:
    """PDF whose only image is a GIF stored under a DCTDecode filter.

    pypdf 6.9.2 returns DCTDecode bytes unchanged, then opens them with
    Pillow while iterating page images.
    """
    writer = PdfWriter()
    page = writer.add_blank_page(width=10, height=10)
    stream = DecodedStreamObject()
    stream.set_data(gif)
    stream.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(1),
            NameObject("/Height"): NumberObject(1),
            NameObject("/ColorSpace"): NameObject("/DeviceGray"),
            NameObject("/BitsPerComponent"): NumberObject(8),
            NameObject("/Filter"): NameObject("/DCTDecode"),
        }
    )
    image_ref = writer._add_object(stream)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/Im1"): image_ref})}
    )
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def _upload(filename: str, payload: bytes) -> UploadFile:
    return UploadFile(filename=filename, file=BytesIO(payload), size=len(payload))


def _assert_finishes_within(operation: Callable[[], _T], limit_seconds: float) -> _T:
    started = time.perf_counter()
    value = operation()
    elapsed = time.perf_counter() - started
    assert elapsed < limit_seconds, (
        f"opening the GIF took {elapsed:.2f}s, "
        f"which is not under the {limit_seconds:.0f}s bound"
    )
    return value


def _patch_categorize_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(utils, "fetch_default_llm_model", lambda _db: None)
    monkeypatch.setattr(utils, "get_tokenizer", lambda **_kwargs: _Tokenizer())
    monkeypatch.setattr(
        utils,
        "load_settings",
        lambda: Settings(
            user_file_max_upload_size_mb=DEFAULT_USER_FILE_MAX_UPLOAD_SIZE_MB,
            file_token_count_threshold_k=200,
        ),
    )


@pytest.mark.parametrize(
    "filename",
    ["diagram.png", "diagram.jpg", "diagram.jpeg", "diagram.webp"],
)
def test_project_image_upload_opens_gif_comments_quickly(
    filename: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allowed image extensions are opened even when the bytes are a GIF.

    The filename extension selects the image path. Pillow then identifies the
    GIF and parses frame zero, including every comment extension, before the
    upload is accepted.
    """
    extension = get_file_ext(filename)
    assert extension in OnyxFileExtensions.IMAGE_EXTENSIONS

    payload = _gif_with_comment_extensions(_COMMENT_BLOCK_COUNT)
    assert len(payload) < DEFAULT_USER_FILE_MAX_UPLOAD_SIZE_MB * 1024 * 1024

    _patch_categorize_dependencies(monkeypatch)
    upload = _upload(filename, payload)

    result = _assert_finishes_within(
        lambda: utils.categorize_uploaded_files([upload], MagicMock()),
        _MAX_OPEN_SECONDS,
    )

    assert result.rejected == []
    assert result.acceptable == [upload]
    assert result.acceptable_file_to_token_count[filename] == _ONE_PIXEL_TOKEN_COUNT


def test_estimate_image_tokens_opens_gif_comment_subblocks_quickly() -> None:
    """One comment extension made of many sub-blocks is parsed during open."""
    payload = _gif_with_comment_subblocks(_COMMENT_BLOCK_COUNT)
    upload = _upload("scan.png", payload)

    token_count = _assert_finishes_within(
        lambda: utils.estimate_image_tokens_for_upload(upload),
        _MAX_OPEN_SECONDS,
    )

    assert token_count == _ONE_PIXEL_TOKEN_COUNT
    assert upload.file.tell() == 0


def test_pdf_image_extraction_opens_gif_comments_quickly() -> None:
    """Embedded images are opened when PDF image extraction is requested.

    The product passes extract_images=True only when image analysis is enabled.
    """
    pdf = _pdf_with_gif_image(_gif_with_comment_extensions(_COMMENT_BLOCK_COUNT))

    _assert_finishes_within(
        lambda: read_pdf_file(BytesIO(pdf), extract_images=True),
        _MAX_OPEN_SECONDS,
    )


def test_resize_oversized_gif_comments_finishes_quickly() -> None:
    """Files over 20 MB are opened again before they are scaled down.

    Image.open runs before the JPEG write. A comment larger than a JPEG marker
    can make that write raise; the bound still applies to the open that
    happened first.
    """
    payload = _gif_exceeding_resize_limit()
    started = time.perf_counter()
    resized: bytes | None
    try:
        resized = _resize_image_if_needed(payload)
    except (OSError, ValueError):
        # Pillow 12.1.1 raises OSError ("broken data stream") while writing the
        # comment into a JPEG marker. Pillow 13.0.0 raises ValueError ("Comment
        # is too long") for the same write. Either happens after Image.open.
        resized = None
    elapsed = time.perf_counter() - started

    assert elapsed < _MAX_OPEN_SECONDS, (
        f"opening the GIF took {elapsed:.2f}s, "
        f"which is not under the {_MAX_OPEN_SECONDS:.0f}s bound"
    )
    if resized is not None:
        assert resized.startswith(b"\xff\xd8")
        assert len(resized) < len(payload)
