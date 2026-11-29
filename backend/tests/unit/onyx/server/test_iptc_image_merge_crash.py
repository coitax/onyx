"""Product image loaders must keep running when given a crafted IPTC file.

Pillow 12.1.1 loads an IPTC file by merging the embedded image as band 0.
A 32-bit integer or float band is skipped by merge's mode check and then
dereferenced as an 8-bit plane, which aborts the process. These tests call
the product functions that perform that load. They fail while that behavior
is present and pass once the load no longer aborts the process.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import UploadFile
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject
from pypdf.generic import DictionaryObject
from pypdf.generic import NameObject
from pypdf.generic import NumberObject

from onyx.file_processing.file_types import OnyxFileExtensions
from onyx.server.features.projects import projects_file_utils as utils
from onyx.server.settings.models import Settings

_REPO_ROOT = Path(__file__).resolve().parents[5]
_BACKEND_ROOT = _REPO_ROOT / "backend"


def _iptc_field(record: int, dataset: int, payload: bytes) -> bytes:
    size = len(payload)
    if size > 32767:
        raise ValueError("IPTC field does not fit in a short header")
    return bytes((0x1C, record, dataset, (size >> 8) & 0xFF, size & 0xFF)) + payload


def _crafted_iptc(band_mode: str, layers: int) -> bytes:
    """IPTC container whose first merged band is a 32-bit TIFF image."""
    inner = BytesIO()
    Image.new(band_mode, (1, 1)).save(inner, format="TIFF")
    return b"".join(
        (
            _iptc_field(3, 60, bytes((layers, 1))),
            _iptc_field(3, 20, (1).to_bytes(2, "big")),
            _iptc_field(3, 30, (1).to_bytes(2, "big")),
            _iptc_field(3, 120, (5).to_bytes(1, "big")),
            _iptc_field(8, 10, inner.getvalue()),
        )
    )


def _pdf_with_iptc_image(iptc: bytes) -> bytes:
    """PDF whose only image stream is the IPTC payload, labeled as DCTDecode."""
    writer = PdfWriter()
    writer.add_blank_page(width=10, height=10)
    page = writer.pages[0]
    stream = DecodedStreamObject()
    stream.set_data(iptc)
    stream.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(1),
            NameObject("/Height"): NumberObject(1),
            NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
            NameObject("/BitsPerComponent"): NumberObject(8),
            NameObject("/Filter"): NameObject("/DCTDecode"),
        }
    )
    image_ref = writer._add_object(stream)
    resources = page["/Resources"]
    if "/XObject" not in resources:
        resources[NameObject("/XObject")] = DictionaryObject()
    resources["/XObject"][NameObject("/Im0")] = image_ref
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def _run_isolated(kind: str, payload: bytes, filename: str) -> subprocess.CompletedProcess[bytes]:
    """Run a product loader in a child process so a native abort is a test failure."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_BACKEND_ROOT)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), kind, filename],
        input=payload,
        capture_output=True,
        cwd=str(_REPO_ROOT),
        env=env,
        check=False,
    )
    return proc


def _assert_completed(proc: subprocess.CompletedProcess[bytes]) -> dict[str, Any]:
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    assert proc.returncode == 0, f"loader process aborted with status {proc.returncode}\nstdout={stdout}\nstderr={stderr}"
    line = stdout.strip().splitlines()[-1]
    result: dict[str, Any] = json.loads(line)
    assert result["completed"] is True
    return result


def _worker_categorize(filename: str, payload: bytes) -> None:
    upload = UploadFile(filename=filename, file=BytesIO(payload), size=len(payload))
    utils.fetch_default_llm_model = lambda _db: None  # type: ignore[assignment]
    utils.get_tokenizer = lambda **_kwargs: None  # type: ignore[assignment]
    utils.is_file_password_protected = lambda **_kwargs: False  # type: ignore[assignment]
    utils.load_settings = lambda: Settings(  # type: ignore[assignment]
        user_file_max_upload_size_mb=100,
        file_token_count_threshold_k=100,
    )
    result = utils.categorize_uploaded_files([upload], MagicMock())
    print(
        json.dumps(
            {
                "completed": True,
                "acceptable": [item.filename for item in result.acceptable],
                "rejected": [item.filename for item in result.rejected],
            }
        )
    )


def _worker_extract_pdf(payload: bytes) -> None:
    import onyx.file_processing.extract_file_text as extract_file_text

    extract_file_text.get_unstructured_api_key = lambda: None  # type: ignore[assignment]
    extract_file_text.get_image_extraction_and_analysis_enabled = (  # type: ignore[assignment]
        lambda: True
    )
    extracted = extract_file_text.extract_text_and_images(BytesIO(payload), "notes.pdf")
    print(
        json.dumps(
            {
                "completed": True,
                "text_length": len(extracted.text_content),
                "images": len(extracted.embedded_images),
            }
        )
    )


def _worker_prepare_image(payload: bytes) -> None:
    from onyx.file_processing.image_summarization import prepare_image_bytes

    try:
        encoded = prepare_image_bytes(payload)
    except Exception as exc:
        print(json.dumps({"completed": True, "error_type": type(exc).__name__}))
        return
    print(json.dumps({"completed": True, "encoded_length": len(encoded)}))


def _dispatch_worker(argv: list[str]) -> None:
    kind = argv[0]
    payload = sys.stdin.buffer.read()
    if kind == "categorize":
        _worker_categorize(argv[1], payload)
        return
    if kind == "extract-pdf":
        _worker_extract_pdf(payload)
        return
    if kind == "prepare-image":
        _worker_prepare_image(payload)
        return
    raise SystemExit(f"unknown worker {kind}")


@pytest.mark.parametrize("extension", sorted(OnyxFileExtensions.IMAGE_EXTENSIONS))
@pytest.mark.parametrize("band_mode", ["F", "I"])
@pytest.mark.parametrize("layers", [3, 4])
def test_image_upload_of_crafted_iptc_does_not_abort_worker(extension: str, band_mode: str, layers: int) -> None:
    proc = _run_isolated(
        "categorize",
        _crafted_iptc(band_mode, layers),
        f"upload{extension}",
    )
    result = _assert_completed(proc)
    name = f"upload{extension}"
    assert name in result["acceptable"] or name in result["rejected"]


def test_enabled_pdf_image_extraction_of_crafted_iptc_does_not_abort() -> None:
    proc = _run_isolated(
        "extract-pdf",
        _pdf_with_iptc_image(_crafted_iptc("F", 3)),
        "notes.pdf",
    )
    _assert_completed(proc)


def test_prepare_image_bytes_over_size_limit_does_not_abort_on_crafted_iptc() -> None:
    from onyx.file_processing.image_summarization import _resize_image_if_needed

    max_size_mb = inspect.signature(_resize_image_if_needed).parameters["max_size_mb"].default
    assert isinstance(max_size_mb, int)
    iptc = _crafted_iptc("I", 3)
    minimum = max_size_mb * 1024 * 1024 + 1
    payload = iptc + bytes(minimum - len(iptc))
    proc = _run_isolated("prepare-image", payload, "large.jpg")
    _assert_completed(proc)


def test_ordinary_png_upload_is_accepted() -> None:
    png = BytesIO()
    Image.new("RGB", (2, 2), (1, 2, 3)).save(png, format="PNG")
    proc = _run_isolated("categorize", png.getvalue(), "ok.png")
    result = _assert_completed(proc)
    assert result["acceptable"] == ["ok.png"]
    assert result["rejected"] == []


if __name__ == "__main__":
    _dispatch_worker(sys.argv[1:])
