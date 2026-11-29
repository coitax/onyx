"""Project image uploads must not stall a worker on a crafted XBM header.

Pillow's XBM plugin decides the format from the bytes inside Image.open.
categorize_uploaded_files only checks the filename extension, then
estimate_image_tokens_for_upload calls Image.open on the upload stream.
A file named like a PNG, JPEG, or WEBP whose bytes are a crafted XBM header
therefore reaches the XBM parser.

These tests fail while that parser stalls the caller. They pass once the
upload path finishes promptly and refuses the file. The real-PNG case is a
control: a fix must still accept an actual PNG.
"""

from __future__ import annotations

import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import UploadFile
from PIL import Image

from onyx.server.features.projects import projects_file_utils as utils
from onyx.server.settings.models import Settings

# Importing the app and opening a real PNG takes about a second. The crafted
# header keeps the XBM parser busy for minutes, so a few seconds is enough to
# tell a stall from a prompt refusal.
STALL_BUDGET_SECONDS = 8

_BACKEND_ROOT = Path(__file__).resolve().parents[4]
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")

# 1x1 PNG. Accepted uploads must still get past Image.open.
_REAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`db\x06\x00"
    b"\x00\x0e\x00\x07\xd7o\xe4x\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _crafted_xbm_header(prefix: bytes = b"") -> bytes:
    """Bytes that exercise the XBM header parser without forming a valid image.

    The header lines are the shape Pillow matches before it looks for a bits
    array. There is no bits array, so a fixed parser rejects the file. Leading
    whitespace is included because the XBM accept check strips it.
    """
    header = prefix
    for prop in (b"width", b"height", b"x_hot", b"y_hot"):
        header += b"#define" + b" " * 60 + b"_" + prop + b" 1\r"
    header += b"\r" * 60 + b"_bits" + b"A" * 512
    return header


def _install_upload_stubs() -> None:
    """Keep categorization off the database. Image decoding stays real."""
    utils.fetch_default_llm_model = lambda _db: None  # type: ignore[assignment]
    utils.get_tokenizer = lambda **_kwargs: None  # type: ignore[assignment]
    utils.load_settings = lambda: Settings(  # type: ignore[assignment]
        user_file_max_upload_size_mb=20,
        file_token_count_threshold_k=100,
    )


def _upload(filename: str, content: bytes) -> UploadFile:
    return UploadFile(filename=filename, file=BytesIO(content), size=len(content))


def _assert_rejected_for_contents(filename: str, content: bytes) -> None:
    result = utils.categorize_uploaded_files([_upload(filename, content)], MagicMock())
    assert result.acceptable == []
    assert result.acceptable_file_to_token_count == {}
    assert len(result.rejected) == 1
    rejected = result.rejected[0]
    assert rejected.filename == filename
    assert "file size limit" not in rejected.reason
    assert rejected.reason


def _run_child(mode: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_BACKEND_ROOT)
    try:
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), mode],
            check=False,
            capture_output=True,
            text=True,
            timeout=STALL_BUDGET_SECONDS,
            env=env,
            cwd=str(_BACKEND_ROOT),
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"{mode} was still running after {STALL_BUDGET_SECONDS}s. "
            "Image.open on this upload stalls the caller. "
            f"stdout={exc.stdout!r} stderr={exc.stderr!r}"
        )


def test_project_image_upload_rejects_crafted_xbm_without_stalling() -> None:
    completed = _run_child("categorize")
    assert completed.returncode == 0, completed.stderr
    assert "rejected-all" in completed.stdout


def test_estimate_image_tokens_for_upload_does_not_stall_on_crafted_xbm() -> None:
    completed = _run_child("estimate")
    assert completed.returncode == 0, completed.stderr
    assert "estimate-returned" in completed.stdout


def test_project_image_upload_still_accepts_real_png(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(utils, "fetch_default_llm_model", lambda _db: None)
    monkeypatch.setattr(utils, "get_tokenizer", lambda **_kwargs: None)
    monkeypatch.setattr(
        utils,
        "load_settings",
        lambda: Settings(
            user_file_max_upload_size_mb=20,
            file_token_count_threshold_k=100,
        ),
    )
    upload = _upload("pixel.png", _REAL_PNG)
    result = utils.categorize_uploaded_files([upload], MagicMock())
    assert result.rejected == []
    assert result.acceptable == [upload]
    assert result.acceptable_file_to_token_count["pixel.png"] > 0
    assert upload.file.tell() == 0
    with Image.open(upload.file) as image:
        assert image.format == "PNG"
        assert image.size == (1, 1)


def _main(mode: str) -> None:
    _install_upload_stubs()
    payloads = (
        _crafted_xbm_header(),
        _crafted_xbm_header(b"\n"),
    )
    if mode == "categorize":
        for content in payloads:
            for extension in _IMAGE_EXTENSIONS:
                _assert_rejected_for_contents(f"crafted{extension}", content)
        print("rejected-all")
        return

    if mode == "estimate":
        for content in payloads:
            try:
                utils.estimate_image_tokens_for_upload(_upload("crafted.png", content))
            except Exception:
                continue
            raise SystemExit("estimate returned a token count for a crafted XBM header")
        print("estimate-returned")
        return

    raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_project_upload_xbm_redos.py <categorize|estimate>")
    _main(sys.argv[1])
