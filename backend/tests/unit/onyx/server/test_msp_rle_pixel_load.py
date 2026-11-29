"""MSP uploads must not expand past the declared image size when pixels are loaded.

Pillow 12.1.1 decodes Windows Paint v2 (LinS) RLE into a BytesIO buffer with no
cap at the declared dimensions. Image.MAX_IMAGE_PIXELS only sees that declared
size, so a file of a few kilobytes still allocates about one megabyte here.
These tests fail until Pillow is 13.0.0 or later, which stops each row once it
reaches the declared width.
"""

import struct
import tracemalloc
from collections.abc import Callable
from io import BytesIO
from unittest.mock import MagicMock

import pytest
from fastapi import UploadFile
from PIL import Image

from onyx.file_processing.extract_file_text import read_pdf_file
from onyx.file_processing.image_summarization import _resize_image_if_needed
from onyx.natural_language_processing.utils import BaseTokenizer
from onyx.server.features.projects import projects_file_utils as utils
from onyx.server.settings.models import Settings

# Each run is 3 encoded bytes (runtype 0, count 255, value 0) and 255 decoded
# bytes. 4000 runs are about 1 MiB of decoder output for an 8x1 image.
_RUNS_PER_ROW = 4000
_DECLARED_WIDTH = 8
_DECLARED_HEIGHT = 1
# Pillow 13.0.0 stays under ~100 KiB for these calls, including PDF parsing.
# Pillow 12.1.1 peaks near 1 MiB from the unbounded RLE buffer.
_MAX_PEAK_BYTES = 256 * 1024


class _Tokenizer(BaseTokenizer):
    def encode(self, text: str) -> list[int]:
        return [1] * len(text)

    def tokenize(self, text: str) -> list[str]:
        return list(text)

    def decode(self, _tokens: list[int]) -> str:
        return ""


def _lin_s_rle(width: int, height: int, runs_per_row: int) -> bytes:
    """Windows Paint v2 MSP whose RLE rows expand past the declared stride."""
    words = [0] * 16
    words[0] = struct.unpack("<H", b"Li")[0]
    words[1] = struct.unpack("<H", b"nS")[0]
    words[2] = width
    words[3] = height
    checksum = 0
    for word in words:
        checksum ^= word
    words[12] = checksum
    header = b"".join(struct.pack("<H", word) for word in words)
    encoded_row = b"\x00\xff\x00" * runs_per_row
    row_map = struct.pack("<" + ("H" * height), *([len(encoded_row)] * height))
    return header + row_map + (encoded_row * height)


def _peak_bytes(action: Callable[[], None]) -> int:
    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        action()
    finally:
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return peak


def _assert_declared_size_passes_bomb_check(payload: bytes) -> None:
    with Image.open(BytesIO(payload)) as image:
        assert image.format == "MSP"
        pixels = image.size[0] * image.size[1]
        assert pixels == _DECLARED_WIDTH * _DECLARED_HEIGHT
        limit = Image.MAX_IMAGE_PIXELS
        assert limit is None or pixels <= limit


@pytest.fixture(autouse=True)
def _warm_pillow_plugins() -> None:
    """Load format plugins outside the measured window."""
    buffer = BytesIO()
    Image.new("1", (_DECLARED_WIDTH, _DECLARED_HEIGHT)).save(buffer, format="PNG")
    buffer.seek(0)
    with Image.open(buffer) as image:
        image.load()


def test_estimate_image_tokens_for_upload_bounds_msp_rle() -> None:
    payload = _lin_s_rle(_DECLARED_WIDTH, _DECLARED_HEIGHT, _RUNS_PER_ROW)
    _assert_declared_size_passes_bomb_check(payload)
    upload = UploadFile(filename="scan.png", file=BytesIO(payload), size=len(payload))

    def _load() -> None:
        tokens = utils.estimate_image_tokens_for_upload(upload)
        assert isinstance(tokens, int)

    peak = _peak_bytes(_load)
    assert peak < _MAX_PEAK_BYTES
    assert upload.file.tell() == 0


@pytest.mark.parametrize("filename", ["scan.png", "scan.jpg", "scan.jpeg", "scan.webp", "scan.PNG"])
def test_categorize_uploaded_files_bounds_msp_rle(
    monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    payload = _lin_s_rle(_DECLARED_WIDTH, _DECLARED_HEIGHT, _RUNS_PER_ROW)
    _assert_declared_size_passes_bomb_check(payload)
    monkeypatch.setattr(utils, "fetch_default_llm_model", lambda _db: None)
    monkeypatch.setattr(utils, "get_tokenizer", lambda **_kwargs: _Tokenizer())
    monkeypatch.setattr(
        utils,
        "load_settings",
        lambda: Settings(user_file_max_upload_size_mb=5, file_token_count_threshold_k=100),
    )
    upload = UploadFile(filename=filename, file=BytesIO(payload), size=len(payload))

    def _categorize() -> None:
        result = utils.categorize_uploaded_files([upload], MagicMock())
        assert result.acceptable
        assert not result.rejected

    peak = _peak_bytes(_categorize)
    assert peak < _MAX_PEAK_BYTES


def test_resize_image_if_needed_bounds_msp_rle_above_threshold() -> None:
    payload = _lin_s_rle(_DECLARED_WIDTH, _DECLARED_HEIGHT, _RUNS_PER_ROW)
    _assert_declared_size_passes_bomb_check(payload)

    def _resize() -> None:
        # max_size_mb=0 takes the same Image.open + thumbnail branch the
        # production default uses once a file is larger than 20 MiB.
        resized = _resize_image_if_needed(payload, max_size_mb=0)
        assert resized

    peak = _peak_bytes(_resize)
    assert peak < _MAX_PEAK_BYTES


def _pdf_with_dct_msp(msp: bytes) -> bytes:
    """PDF image XObject whose DCTDecode filter returns the MSP bytes unchanged."""
    content = b"q 8 0 0 1 0 0 cm /Im0 Do Q"
    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []

    def _obj(number: int, body: bytes) -> None:
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode())
        pdf.extend(body)
        if not body.endswith(b"\n"):
            pdf.extend(b"\n")
        pdf.extend(b"endobj\n")

    _obj(1, b"<< /Type /Catalog /Pages 2 0 R >>")
    _obj(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    _obj(
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] "
        b"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>",
    )
    image = (
        b"<< /Type /XObject /Subtype /Image /Width 8 /Height 1 "
        b"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode /Length "
        + str(len(msp)).encode()
        + b" >>\nstream\n"
        + msp
        + b"\nendstream"
    )
    _obj(4, image)
    stream = b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream"
    _obj(5, stream)
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        f"trailer << /Size {len(offsets) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(pdf)


def test_read_pdf_file_bounds_msp_rle_when_extracting_images() -> None:
    payload = _lin_s_rle(_DECLARED_WIDTH, _DECLARED_HEIGHT, _RUNS_PER_ROW)
    _assert_declared_size_passes_bomb_check(payload)
    pdf = _pdf_with_dct_msp(payload)
    # First call imports pypdf's image helpers. The measured call still decodes.
    read_pdf_file(BytesIO(pdf), extract_images=True)

    def _extract() -> None:
        _text, _metadata, images = read_pdf_file(BytesIO(pdf), extract_images=True)
        assert images

    peak = _peak_bytes(_extract)
    assert peak < _MAX_PEAK_BYTES
