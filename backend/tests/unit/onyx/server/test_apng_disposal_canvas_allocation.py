"""APNG canvas allocation during image upload and summarization.

Pillow 12.1.1, while positioning frame zero inside ``Image.open``, allocates an
APNG disposal background at the declared canvas size before the decompression-bomb
check. A tiny file is enough: a small first frame, a canvas larger than
``2 * Image.MAX_IMAGE_PIXELS``, and background disposal or first-frame
``OP_PREVIOUS``.

These tests drive the product functions that pass user-supplied image bytes to
``Image.open``. They fail while that allocation still happens, and they pass
once the open either refuses the canvas before allocating it or no longer
allocates the full canvas. The upload is also refused, which Pillow's existing
bomb check already does after the allocation today.

Not covered here:

* ``read_pdf_file`` opens images only when image extraction is enabled, and
  pypdf reconstructs most PDF images with ``Image.frombytes`` rather than
  passing an APNG file through.
* ``OnyxRuntime.get_emailable_logo`` opens the deployment logo, which an
  operator configures.
* The sandbox thumbnail and image-generation scripts open rendered or
  model-produced files inside the sandbox, not the uploaded APNG in the API
  process.
"""

import json
import os
import resource
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

# Grayscale canvas. Mode L stores one byte per pixel, so a successful
# full-canvas fill is about this many bytes. 19000^2 is above both Pillow's
# default bomb limit and the 12000*12000 limit set by projects_file_utils.
_CANVAS_SIDE = 19000
_CANVAS_BYTES = _CANVAS_SIDE * _CANVAS_SIDE
# Half the canvas is still far above parsing overhead and far below a real fill.
_MAX_ALLOCATION_BYTES = _CANVAS_BYTES // 2

_DISPOSE_NONE = 0
_DISPOSE_BACKGROUND = 1
_DISPOSE_PREVIOUS = 2

_BACKEND_ROOT = Path(__file__).resolve().parents[4]
_TWENTY_MIB = 20 * 1024 * 1024


def _chunk(tag: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", checksum)


def _png_bytes(width: int, height: int) -> bytes:
    """One grayscale pixel per sample, no animation chunks."""
    raw_rows = bytearray()
    for _ in range(height):
        raw_rows.append(0)  # filter: None
        raw_rows.extend(b"\x00" * width)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", ihdr),
            _chunk(b"IDAT", zlib.compress(bytes(raw_rows))),
            _chunk(b"IEND", b""),
        ]
    )


def _apng_bytes(width: int, height: int, dispose_op: int) -> bytes:
    """APNG whose IHDR canvas is ``width`` x ``height`` and whose only frame is 1x1.

    ``dispose_op`` is the fcTL disposal value: 0 none, 1 background, 2 previous.
    """
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    actl = struct.pack(">II", 1, 0)
    fctl = struct.pack(">IIIIIHHBB", 0, 1, 1, 0, 0, 0, 0, dispose_op, 0)
    # One filtered grayscale sample. The decoder is not asked to expand the canvas.
    idat = zlib.compress(b"\x00\x00")
    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", ihdr),
            _chunk(b"acTL", actl),
            _chunk(b"fcTL", fctl),
            _chunk(b"IDAT", idat),
            _chunk(b"IEND", b""),
        ]
    )


def _max_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss
    return rss * 1024


def _run_worker(mode: str, payload: bytes) -> dict[str, Any]:
    result_path = Path(f"/tmp/apng-disposal-{mode}-{os.getpid()}.json")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_BACKEND_ROOT), env.get("PYTHONPATH", "")]
    )
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), mode, str(result_path)],
        input=payload,
        capture_output=True,
        env=env,
        check=False,
    )
    if completed.returncode != 0 or not result_path.exists():
        raise AssertionError(
            "worker failed\n"
            f"code={completed.returncode}\n"
            f"stdout={completed.stdout.decode()[-2000:]}\n"
            f"stderr={completed.stderr.decode()[-4000:]}"
        )
    report = json.loads(result_path.read_text())
    result_path.unlink(missing_ok=True)
    return report


def _assert_canvas_not_allocated(report: dict[str, Any]) -> None:
    delta = int(report["delta_bytes"])
    assert delta < _MAX_ALLOCATION_BYTES, (
        "Image.open allocated the APNG disposal canvas before refusing it: "
        f"peak RSS rose by {delta} bytes for a {_CANVAS_BYTES}-byte canvas "
        f"({report})"
    )


def _worker_categorize(payload: bytes) -> dict[str, Any]:
    from io import BytesIO
    from unittest.mock import MagicMock

    from fastapi import UploadFile

    from onyx.server.features.projects import projects_file_utils as utils
    from onyx.server.settings.models import Settings

    class _Tokenizer:
        def encode(self, text: str) -> list[int]:
            return [1] * len(text)

        def tokenize(self, text: str) -> list[str]:
            return list(text)

        def decode(self, _tokens: list[int]) -> str:
            return ""

    utils.load_settings = lambda: Settings(
        user_file_max_upload_size_mb=100,
        file_token_count_threshold_k=100,
    )
    utils.fetch_default_llm_model = lambda _db: None
    utils.get_tokenizer = lambda **_kwargs: _Tokenizer()

    upload = UploadFile(
        filename="note.png", file=BytesIO(payload), size=len(payload)
    )
    before = _max_rss_bytes()
    result = utils.categorize_uploaded_files([upload], MagicMock())
    after = _max_rss_bytes()
    return {
        "delta_bytes": after - before,
        "accepted": [item.filename for item in result.acceptable],
        "rejected": [item.reason for item in result.rejected],
        "error": None,
    }


def _worker_summarize(payload: bytes) -> dict[str, Any]:
    from unittest.mock import MagicMock

    from onyx.file_processing.image_summarization import (
        summarize_image_with_error_handling,
    )

    # Production skips Image.open below 20MB. Pad so the default gate is crossed
    # without changing the APNG headers the parser already consumed.
    if len(payload) <= _TWENTY_MIB:
        payload = payload + b"\x00" * (_TWENTY_MIB + 1 - len(payload))

    before = _max_rss_bytes()
    error: str | None = None
    try:
        summarize_image_with_error_handling(
            llm=MagicMock(),
            image_data=payload,
            context_name="note.png",
        )
    except Exception as exc:
        error = type(exc).__name__
    after = _max_rss_bytes()
    return {
        "delta_bytes": after - before,
        "accepted": [],
        "rejected": [],
        "error": error,
    }


def _worker_main(mode: str, result_path: str) -> None:
    payload = sys.stdin.buffer.read()
    if mode.startswith("categorize-"):
        report = _worker_categorize(payload)
    elif mode.startswith("summarize-"):
        report = _worker_summarize(payload)
    else:
        raise SystemExit(f"unknown mode {mode}")
    Path(result_path).write_text(json.dumps(report))


def test_project_upload_small_png_is_accepted() -> None:
    report = _run_worker("categorize-benign", _png_bytes(1, 1))

    assert report["accepted"] == ["note.png"]
    assert report["rejected"] == []
    assert int(report["delta_bytes"]) < _MAX_ALLOCATION_BYTES


def test_project_upload_apng_without_disposal_is_rejected_without_canvas_allocation() -> (
    None
):
    """A huge canvas with disposal OP_NONE is refused by the bomb check alone."""
    report = _run_worker(
        "categorize-none",
        _apng_bytes(_CANVAS_SIDE, _CANVAS_SIDE, _DISPOSE_NONE),
    )

    assert report["accepted"] == []
    assert report["rejected"]
    _assert_canvas_not_allocated(report)


def test_project_upload_apng_background_disposal_does_not_allocate_canvas() -> None:
    report = _run_worker(
        "categorize-background",
        _apng_bytes(_CANVAS_SIDE, _CANVAS_SIDE, _DISPOSE_BACKGROUND),
    )

    assert report["accepted"] == []
    assert report["rejected"]
    _assert_canvas_not_allocated(report)


def test_project_upload_apng_previous_disposal_does_not_allocate_canvas() -> None:
    report = _run_worker(
        "categorize-previous",
        _apng_bytes(_CANVAS_SIDE, _CANVAS_SIDE, _DISPOSE_PREVIOUS),
    )

    assert report["accepted"] == []
    assert report["rejected"]
    _assert_canvas_not_allocated(report)


def test_image_summarization_apng_background_disposal_does_not_allocate_canvas() -> (
    None
):
    report = _run_worker(
        "summarize-background",
        _apng_bytes(_CANVAS_SIDE, _CANVAS_SIDE, _DISPOSE_BACKGROUND),
    )

    assert report["error"] == "DecompressionBombError"
    _assert_canvas_not_allocated(report)


def test_image_summarization_apng_previous_disposal_does_not_allocate_canvas() -> None:
    report = _run_worker(
        "summarize-previous",
        _apng_bytes(_CANVAS_SIDE, _CANVAS_SIDE, _DISPOSE_PREVIOUS),
    )

    assert report["error"] == "DecompressionBombError"
    _assert_canvas_not_allocated(report)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: test_apng_disposal_canvas_allocation.py MODE RESULT")
    _worker_main(sys.argv[1], sys.argv[2])
