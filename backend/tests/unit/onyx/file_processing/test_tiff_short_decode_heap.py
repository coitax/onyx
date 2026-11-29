"""Short libtiff decodes must not be re-encoded with leftover heap bytes.

Pillow before 13.0.0 leaves the tail of a Group 4 or JPEG strip/tile
uninitialized when libtiff reports success after writing fewer rows than the
TIFF declares. PDF extraction and image summarization both load those pixels
and save them again. These tests expect the unwritten rows to be a solid fill.
They fail on Pillow 12.1.1 and pass on Pillow 13.0.0.
"""

import base64
import ctypes
import gc
import zipfile
from collections.abc import Sequence
from io import BytesIO
from unittest.mock import patch

import pytest
from docx import Document
from PIL import Image
from PIL import TiffImagePlugin

from onyx.file_processing.extract_file_text import extract_text_and_images
from onyx.file_processing.image_summarization import _resize_image_if_needed

_WIDTH = 256
_DECLARED_ROWS = 256
_ENCODED_ROWS = 8
# Rows after the encoded lines and Fax4Decode's premature-EOF row. Pillow 13
# leaves this region as a solid fill; Pillow 12.1.1 copies leftover heap bytes.
_G4_UNWRITTEN_START = 16
_G4_CLEARED_BYTE = 0xFF
_G4_DECLARED_ROWS = 64
_SUMMARIZE_LIMIT_BYTES = 20 * 1024 * 1024


def _poison_heap() -> None:
    """Free malloc chunks filled with a non-zero pattern.

    Pillow's strip/tile buffer is allocated with realloc and is not cleared
    before a short decode. The pattern makes that leftover visible; a cleared
    buffer does not depend on it.
    """
    libc = ctypes.CDLL(None)
    malloc = libc.malloc
    malloc.restype = ctypes.c_void_p
    free = libc.free
    pointers: list[int] = []
    for size in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072):
        for _ in range(48):
            pointer = malloc(size)
            if not pointer:
                continue
            ctypes.memset(pointer, 0xA5, size)
            pointers.append(pointer)
    for pointer in pointers:
        free(pointer)
    gc.collect()


def _pdf(image_stream: bytes, filter_name: str, width: int, height: int, bits: int) -> bytes:
    content = f"q {width} 0 0 {height} 0 0 cm /Im1 Do Q".encode()
    image = (
        f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
        f"/ColorSpace /DeviceGray /BitsPerComponent {bits} /Filter /{filter_name} "
        f"/Length {len(image_stream)} >>\nstream\n"
    ).encode() + image_stream + b"\nendstream"
    parts: list[bytes] = [b"%PDF-1.4\n"]
    offsets = [0]

    def add(body: bytes) -> None:
        offsets.append(sum(len(part) for part in parts))
        parts.append(f"{len(offsets) - 1} 0 obj\n".encode() + body + b"\nendobj\n")

    add(b"<< /Type /Catalog /Pages 2 0 R >>")
    add(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    add(
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Resources << /XObject << /Im1 4 0 R >> >> /Contents 5 0 R >>"
        ).encode()
    )
    add(image)
    add(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream")
    xref_at = sum(len(part) for part in parts)
    xref = [f"xref\n0 {len(offsets)}\n".encode(), b"0000000000 65535 f \n"]
    for offset in offsets[1:]:
        xref.append(f"{offset:010d} 00000 n \n".encode())
    parts.extend(xref)
    parts.append(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    )
    return b"".join(parts)


def _ccitt_pdf(fax: bytes, width: int, height: int) -> bytes:
    content = f"q {width} 0 0 {height} 0 0 cm /Im1 Do Q".encode()
    image = (
        f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
        f"/ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode "
        f"/DecodeParms << /K -1 /Columns {width} /Rows {height} >> "
        f"/Length {len(fax)} >>\nstream\n"
    ).encode() + fax + b"\nendstream"
    parts: list[bytes] = [b"%PDF-1.4\n"]
    offsets = [0]

    def add(body: bytes) -> None:
        offsets.append(sum(len(part) for part in parts))
        parts.append(f"{len(offsets) - 1} 0 obj\n".encode() + body + b"\nendobj\n")

    add(b"<< /Type /Catalog /Pages 2 0 R >>")
    add(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    add(
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
            f"/Resources << /XObject << /Im1 4 0 R >> >> /Contents 5 0 R >>"
        ).encode()
    )
    add(image)
    add(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream")
    xref_at = sum(len(part) for part in parts)
    xref = [f"xref\n0 {len(offsets)}\n".encode(), b"0000000000 65535 f \n"]
    for offset in offsets[1:]:
        xref.append(f"{offset:010d} 00000 n \n".encode())
    parts.extend(xref)
    parts.append(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    )
    return b"".join(parts)


def _group4_strip(width: int, rows: int) -> bytes:
    image = Image.new("1", (width, rows), 0)
    for y in range(rows):
        for x in range(0, width, 16):
            for dx in range(8):
                image.putpixel((x + dx, y), 1)
    raw = BytesIO()
    image.save(raw, format="TIFF", compression="group4")
    data = raw.getvalue()
    with Image.open(BytesIO(data)) as decoded:
        offset = int(decoded.tag_v2[273][0])
        count = int(decoded.tag_v2[279][0])
    return data[offset : offset + count]


def _short_tiff(compression: int, bits: int, tiled: bool, payload: bytes) -> bytes:
    directory = TiffImagePlugin.ImageFileDirectory_v2()
    directory[TiffImagePlugin.IMAGEWIDTH] = _WIDTH
    directory[TiffImagePlugin.IMAGELENGTH] = _DECLARED_ROWS
    directory[TiffImagePlugin.BITSPERSAMPLE] = bits
    directory[TiffImagePlugin.COMPRESSION] = compression
    directory[TiffImagePlugin.PHOTOMETRIC_INTERPRETATION] = 1 if bits == 8 else 0
    if tiled:
        directory[TiffImagePlugin.TILEWIDTH] = _WIDTH
        directory[TiffImagePlugin.TILELENGTH] = _DECLARED_ROWS
        directory[TiffImagePlugin.TILEOFFSETS] = 0
        directory[TiffImagePlugin.TILEBYTECOUNTS] = len(payload)
        directory[TiffImagePlugin.TILEOFFSETS] = 8 + len(directory.tobytes(8))
    else:
        directory[TiffImagePlugin.ROWSPERSTRIP] = _DECLARED_ROWS
        directory[TiffImagePlugin.STRIPOFFSETS] = 0
        directory[TiffImagePlugin.STRIPBYTECOUNTS] = len(payload)
    buffer = BytesIO()
    directory.save(buffer)
    buffer.write(payload)
    return buffer.getvalue()


def _jpeg_payload() -> bytes:
    buffer = BytesIO()
    Image.new("L", (_WIDTH, _ENCODED_ROWS), 200).save(buffer, format="JPEG")
    return buffer.getvalue()


def _ascii85_pdf(tiff: bytes, bits: int) -> bytes:
    encoded = base64.a85encode(tiff, adobe=True)
    return _pdf(encoded, "ASCII85Decode", _WIDTH, _DECLARED_ROWS, bits)


def _docx_with_tiff(tiff: bytes) -> bytes:
    document = Document()
    document.add_paragraph("scan")
    buffer = BytesIO()
    document.save(buffer)
    with zipfile.ZipFile(buffer, "a") as archive:
        archive.writestr("word/media/scan.tiff", tiff)
    return buffer.getvalue()


def _extract(file_bytes: bytes, file_name: str) -> Sequence[tuple[bytes, str]]:
    _poison_heap()
    with (
        patch(
            "onyx.file_processing.extract_file_text.get_unstructured_api_key",
            return_value=None,
        ),
        patch(
            "onyx.file_processing.extract_file_text.get_image_extraction_and_analysis_enabled",
            return_value=True,
        ),
    ):
        result = extract_text_and_images(BytesIO(file_bytes), file_name)
    return result.embedded_images


def _open_image(image_bytes: bytes) -> Image.Image:
    image = Image.open(BytesIO(image_bytes))
    image.load()
    return image


def test_ccitt_group4_pdf_reencode_clears_unwritten_rows() -> None:
    fax = _group4_strip(_WIDTH, _ENCODED_ROWS)
    pdf = _ccitt_pdf(fax, _WIDTH, _G4_DECLARED_ROWS)
    images = _extract(pdf, "upload.pdf")

    assert len(images) == 1
    with _open_image(images[0][0]) as image:
        assert image.size == (_WIDTH, _G4_DECLARED_ROWS)
        top = image.crop((0, 0, _WIDTH, _ENCODED_ROWS)).tobytes()
        assert any(byte != 0 for byte in top)
        tail = image.crop((0, _G4_UNWRITTEN_START, _WIDTH, _G4_DECLARED_ROWS)).tobytes()
        assert tail == bytes([_G4_CLEARED_BYTE]) * len(tail)


@pytest.mark.parametrize(
    ("label", "bits", "tiled", "compression"),
    [
        ("jpeg-strip", 8, False, 7),
        ("jpeg-tile", 8, True, 7),
        ("g4-tile", 1, True, 4),
    ],
)
def test_tiff_pdf_reencode_clears_unwritten_rows(
    label: str, bits: int, tiled: bool, compression: int
) -> None:
    payload = _jpeg_payload() if bits == 8 else _group4_strip(_WIDTH, _ENCODED_ROWS)
    tiff = _short_tiff(compression, bits, tiled, payload)
    images = _extract(_ascii85_pdf(tiff, bits), f"{label}.pdf")

    assert len(images) == 1
    with _open_image(images[0][0]) as image:
        assert image.size == (_WIDTH, _DECLARED_ROWS)
        if bits == 8:
            assert image.crop((0, 0, _WIDTH, _ENCODED_ROWS)).getextrema() == (200, 200)
            assert image.crop((0, _ENCODED_ROWS, _WIDTH, _DECLARED_ROWS)).getextrema() == (0, 0)
        else:
            top = image.crop((0, 0, _WIDTH, _ENCODED_ROWS)).tobytes()
            assert any(byte != 0 for byte in top)
            tail = image.crop((0, _G4_UNWRITTEN_START, _WIDTH, _DECLARED_ROWS)).tobytes()
            assert tail == bytes([_G4_CLEARED_BYTE]) * len(tail)


def test_docx_tiff_summarization_resize_clears_unwritten_rows() -> None:
    tiff = _short_tiff(7, 8, True, _jpeg_payload())
    tiff = tiff + bytes(_SUMMARIZE_LIMIT_BYTES - len(tiff) + 1)

    class _Converted:
        markdown = "scan"

    class _Converter:
        def convert(self, *_args: object, **_kwargs: object) -> _Converted:
            return _Converted()

    # Text conversion does not touch word/media bytes. Stub only that success
    # so the test follows read_docx_file into extract_docx_images.
    _poison_heap()
    with (
        patch(
            "onyx.file_processing.extract_file_text.get_unstructured_api_key",
            return_value=None,
        ),
        patch(
            "onyx.file_processing.extract_file_text.get_markitdown_converter",
            return_value=_Converter(),
        ),
    ):
        result = extract_text_and_images(BytesIO(_docx_with_tiff(tiff)), "notes.docx")

    assert len(result.embedded_images) == 1
    assert result.embedded_images[0][0][:4] == b"II*\x00"
    _poison_heap()
    resized = _resize_image_if_needed(result.embedded_images[0][0])
    with _open_image(resized) as image:
        assert image.format == "JPEG"
        assert image.crop((0, 0, _WIDTH, _ENCODED_ROWS)).getextrema() == (200, 200)
        assert image.crop((0, _ENCODED_ROWS, _WIDTH, _DECLARED_ROWS)).getextrema() == (0, 0)
