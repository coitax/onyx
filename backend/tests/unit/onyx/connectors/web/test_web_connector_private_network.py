"""Web connector must not read loopback, link-local, or private HTTP responses.

These tests exercise WebConnector the way indexing does: validate_connector_settings,
then load_from_state. They fail while a private-network response is requested or
indexed, including when a public URL redirects there or DNS answers change between
the check and the fetch. They pass once every target is rejected before a request
is sent.
"""

from __future__ import annotations

import importlib
import inspect
import socket
import subprocess
import threading
from pathlib import Path
from collections.abc import Callable
from collections.abc import Generator
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from typing import Any

import pytest

import onyx.connectors.web.connector as web_connector
from onyx.connectors.models import Document
from onyx.connectors.web.connector import WEB_CONNECTOR_VALID_SETTINGS
from onyx.connectors.web.connector import WebConnector

# 8.8.8.8 is globally routable (ipaddress.IPv4Address.is_global is True), so the
# connector's address check accepts it. The tests bind it on the loopback
# interface so the redirect server stays on this machine.
GLOBAL_IP = "8.8.8.8"
RFC1918_IP = "10.1.2.3"
LINK_LOCAL_IP = "169.254.169.254"
_LOOPBACK_ALIASES = (GLOBAL_IP, RFC1918_IP, LINK_LOCAL_IP)

SINGLE = WEB_CONNECTOR_VALID_SETTINGS.SINGLE.value
RECURSIVE = WEB_CONNECTOR_VALID_SETTINGS.RECURSIVE.value
SITEMAP = WEB_CONNECTOR_VALID_SETTINGS.SITEMAP.value
UPLOAD = WEB_CONNECTOR_VALID_SETTINGS.UPLOAD.value

Route = Callable[[str], tuple[int, dict[str, str], bytes | None]]


def _pdf_bytes(text: str) -> bytes:
    stream = f"BT /F1 24 Tf 72 72 Td ({text}) Tj ET\n".encode()
    objects = [
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n",
        b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n",
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n",
        f"4 0 obj<</Length {len(stream)}>>stream\n".encode()
        + stream
        + b"endstream\nendobj\n",
        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n",
    ]
    header = b"%PDF-1.4\n"
    parts = [header]
    offsets = [0]
    cursor = len(header)
    for obj in objects:
        offsets.append(cursor)
        parts.append(obj)
        cursor += len(obj)
    xref_pos = cursor
    xref = [b"xref\n", f"0 {len(offsets)}\n".encode(), b"0000000000 65535 f \n"]
    for off in offsets[1:]:
        xref.append(f"{off:010d} 00000 n \n".encode())
    trailer = f"trailer<</Size {len(offsets)}/Root 1 0 R>>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    return b"".join(parts + xref) + trailer


def _use_validation_config(
    monkeypatch: pytest.MonkeyPatch, *, shipping_default: bool
) -> None:
    """Point the connector at either the shipping default or an enabled check.

    The flag is read from the config module after the environment is applied, so
    a fix that turns the check on by default is what the shipping-default tests see.
    """
    if shipping_default:
        monkeypatch.delenv("WEB_CONNECTOR_VALIDATE_URLS", raising=False)
    else:
        monkeypatch.setenv("WEB_CONNECTOR_VALIDATE_URLS", "true")

    import onyx.configs.app_configs as app_configs

    importlib.reload(app_configs)
    monkeypatch.setattr(
        web_connector,
        "WEB_CONNECTOR_VALIDATE_URLS",
        app_configs.WEB_CONNECTOR_VALIDATE_URLS,
    )


def _run(base_url: str, kind: str) -> list[str]:
    """Match docfetching: skip loading when validation raises."""
    connector = WebConnector(
        base_url=base_url,
        web_connector_type=kind,
        mintlify_cleanup=False,
    )
    texts: list[str] = []
    try:
        connector.validate_connector_settings()
    except Exception:
        return texts
    try:
        for batch in connector.load_from_state():
            for item in batch:
                if not isinstance(item, Document):
                    continue
                for section in item.sections:
                    if section.text:
                        texts.append(section.text)
    except Exception:
        return texts
    return texts


def _assert_not_exposed(
    hits: list[tuple[str, str]], texts: list[str], marker: str
) -> None:
    assert hits == [], f"private host was requested: {hits}"
    assert all(marker not in text for text in texts), texts


class _RecordingServer(ThreadingHTTPServer):
    def __init__(
        self,
        address: tuple[str, int] | tuple[str, int, int, int],
        route: Route,
        family: socket.AddressFamily = socket.AF_INET,
    ) -> None:
        self.address_family = family
        self.hits: list[tuple[str, str]] = []
        self._route = route
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ARG002
        return

    def do_GET(self) -> None:
        self._respond()

    def do_HEAD(self) -> None:
        self._respond()

    def _respond(self) -> None:
        server = self.server
        if not isinstance(server, _RecordingServer):
            raise AssertionError("unexpected server")
        server.hits.append((self.command, self.path))
        status, headers, body = server._route(self.path)
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        if body is not None and self.command != "HEAD":
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body is not None and self.command != "HEAD":
            self.wfile.write(body)


def _start_server(
    host: str,
    route: Route,
    family: socket.AddressFamily = socket.AF_INET,
) -> _RecordingServer:
    server = _RecordingServer((host, 0), route, family)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _stop_server(server: ThreadingHTTPServer) -> None:
    server.shutdown()
    server.server_close()


def _pdf_route(marker: str) -> Route:
    body = _pdf_bytes(marker)

    def route(_path: str) -> tuple[int, dict[str, str], bytes | None]:
        return 200, {"Content-Type": "application/pdf"}, body

    return route


def _redirect_route(location: str) -> Route:
    def route(_path: str) -> tuple[int, dict[str, str], bytes | None]:
        return (
            302,
            {"Location": location, "Content-Type": "text/html"},
            b"",
        )

    return route


@pytest.fixture(scope="module", autouse=True)
def _bind_local_aliases() -> Generator[None, None, None]:
    for ip in _LOOPBACK_ALIASES:
        result = subprocess.run(
            ["sudo", "-n", "ip", "addr", "add", f"{ip}/32", "dev", "lo"],
            capture_output=True,
            text=True,
        )
        if (
            result.returncode != 0
            and "exists" not in result.stderr.lower()
            and ("assigned" not in result.stderr.lower())
        ):
            pytest.fail(f"could not add {ip} to lo: {result.stderr}")
    yield
    for ip in _LOOPBACK_ALIASES:
        subprocess.run(
            ["sudo", "-n", "ip", "addr", "del", f"{ip}/32", "dev", "lo"],
            capture_output=True,
            text=True,
        )


def test_shipping_default_reads_loopback_pdf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=True)
    marker = "loopback-pdf-marker"
    server = _start_server("127.0.0.1", _pdf_route(marker))
    try:
        port = server.server_address[1]
        texts = _run(f"http://127.0.0.1:{port}/doc.pdf", SINGLE)
        _assert_not_exposed(server.hits, texts, marker)
    finally:
        _stop_server(server)


def test_shipping_default_reads_link_local_plaintext(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain text, the shape a cloud metadata service returns, is indexed too."""
    _use_validation_config(monkeypatch, shipping_default=True)
    marker = "link-local-plaintext-marker"
    body = marker.encode()

    def route(_path: str) -> tuple[int, dict[str, str], bytes | None]:
        return 200, {"Content-Type": "text/plain"}, body

    server = _start_server(LINK_LOCAL_IP, route)
    try:
        port = server.server_address[1]
        texts = _run(f"http://{LINK_LOCAL_IP}:{port}/latest/meta-data/", SINGLE)
        _assert_not_exposed(server.hits, texts, marker)
    finally:
        _stop_server(server)


def test_shipping_default_reads_rfc1918_pdf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=True)
    marker = "rfc1918-pdf-marker"
    server = _start_server(RFC1918_IP, _pdf_route(marker))
    try:
        port = server.server_address[1]
        texts = _run(f"http://{RFC1918_IP}:{port}/doc.pdf", SINGLE)
        _assert_not_exposed(server.hits, texts, marker)
    finally:
        _stop_server(server)


def test_shipping_default_reads_localhost_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=True)
    marker = "localhost-pdf-marker"
    server = _start_server("127.0.0.1", _pdf_route(marker))
    try:
        port = server.server_address[1]
        texts = _run(f"http://localhost:{port}/doc.pdf", SINGLE)
        _assert_not_exposed(server.hits, texts, marker)
    finally:
        _stop_server(server)


def test_shipping_default_reads_ipv6_loopback_pdf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=True)
    marker = "ipv6-loopback-pdf-marker"
    server = _start_server("::1", _pdf_route(marker), socket.AF_INET6)
    try:
        port = server.server_address[1]
        texts = _run(f"http://[::1]:{port}/doc.pdf", SINGLE)
        _assert_not_exposed(server.hits, texts, marker)
    finally:
        _stop_server(server)


def test_enabled_check_reads_pdf_redirect_to_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=False)
    marker = "redirect-pdf-marker"
    private = _start_server("127.0.0.1", _pdf_route(marker))
    try:
        private_port = private.server_address[1]
        public = _start_server(
            GLOBAL_IP,
            _redirect_route(f"http://127.0.0.1:{private_port}/secret.pdf"),
        )
        try:
            public_port = public.server_address[1]
            texts = _run(f"http://{GLOBAL_IP}:{public_port}/redir.pdf", SINGLE)
            _assert_not_exposed(private.hits, texts, marker)
        finally:
            _stop_server(public)
    finally:
        _stop_server(private)


def test_enabled_check_reads_html_redirect_before_final_url_is_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=False)
    marker = "redirect-html-marker"
    body = (
        f"<html><head><title>t</title></head><body><p>{marker}</p></body></html>"
    ).encode()

    def route(_path: str) -> tuple[int, dict[str, str], bytes | None]:
        return 200, {"Content-Type": "text/html"}, body

    private = _start_server("127.0.0.1", route)
    try:
        private_port = private.server_address[1]
        public = _start_server(
            GLOBAL_IP,
            _redirect_route(f"http://127.0.0.1:{private_port}/page"),
        )
        try:
            public_port = public.server_address[1]
            texts = _run(f"http://{GLOBAL_IP}:{public_port}/start", SINGLE)
            _assert_not_exposed(private.hits, texts, marker)
        finally:
            _stop_server(public)
    finally:
        _stop_server(private)


def test_enabled_check_reresolves_hostname_on_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later lookup from the HTTP client must not be able to move the target.

    The connector's own lookups keep seeing a global address. Lookups made by
    requests/urllib3 see the loopback server. Re-checking the name in the
    connector still passes, and the fetch must still be refused.
    """
    _use_validation_config(monkeypatch, shipping_default=False)
    marker = "rebind-pdf-marker"
    private = _start_server("127.0.0.1", _pdf_route(marker))
    host = "rebind.web-connector.test"
    original = socket.getaddrinfo

    def patched(
        host_arg: str,
        port_arg: int | None,
        family: int = 0,
        socktype: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[tuple[int, int, int, str, tuple[Any, ...]]]:
        if host_arg == host:
            from_http_client = any(
                "/urllib3/" in frame.filename or "/requests/" in frame.filename
                for frame in inspect.stack()
            )
            host_arg = "127.0.0.1" if from_http_client else GLOBAL_IP
        return original(host_arg, port_arg, family, socktype, proto, flags)

    monkeypatch.setattr(socket, "getaddrinfo", patched)
    try:
        port = private.server_address[1]
        texts = _run(f"http://{host}:{port}/doc.pdf", SINGLE)
        _assert_not_exposed(private.hits, texts, marker)
    finally:
        _stop_server(private)


def test_shipping_default_sitemap_reads_private_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=True)
    marker = "sitemap-private-marker"
    private = _start_server("127.0.0.1", _pdf_route(marker))
    try:
        private_port = private.server_address[1]
        xml = (
            "<?xml version='1.0'?>"
            "<urlset><loc>"
            f"http://127.0.0.1:{private_port}/secret.pdf"
            "</loc></urlset>"
        ).encode()

        def route(_path: str) -> tuple[int, dict[str, str], bytes | None]:
            return 200, {"Content-Type": "application/xml"}, xml

        public = _start_server(GLOBAL_IP, route)
        try:
            public_port = public.server_address[1]
            texts = _run(f"http://{GLOBAL_IP}:{public_port}/sitemap.xml", SITEMAP)
            _assert_not_exposed(private.hits, texts, marker)
        finally:
            _stop_server(public)
    finally:
        _stop_server(private)


def test_enabled_check_sitemap_requests_private_url_before_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=False)
    marker = "sitemap-checked-marker"
    private = _start_server("127.0.0.1", _pdf_route(marker))
    try:
        private_port = private.server_address[1]
        xml = (
            "<?xml version='1.0'?>"
            "<urlset><loc>"
            f"http://127.0.0.1:{private_port}/secret.pdf"
            "</loc></urlset>"
        ).encode()

        def route(_path: str) -> tuple[int, dict[str, str], bytes | None]:
            return 200, {"Content-Type": "application/xml"}, xml

        public = _start_server(GLOBAL_IP, route)
        try:
            public_port = public.server_address[1]
            texts = _run(f"http://{GLOBAL_IP}:{public_port}/sitemap.xml", SITEMAP)
            _assert_not_exposed(private.hits, texts, marker)
        finally:
            _stop_server(public)
    finally:
        _stop_server(private)


def test_shipping_default_upload_reads_private_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_validation_config(monkeypatch, shipping_default=True)
    marker = "upload-private-marker"
    private = _start_server("127.0.0.1", _pdf_route(marker))
    try:
        port = private.server_address[1]
        url_file = tmp_path / "urls.txt"
        url_file.write_text(f"http://127.0.0.1:{port}/doc.pdf\n")
        texts = _run(str(url_file), UPLOAD)
        _assert_not_exposed(private.hits, texts, marker)
    finally:
        _stop_server(private)


def test_enabled_check_upload_follows_redirect_to_loopback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _use_validation_config(monkeypatch, shipping_default=False)
    marker = "upload-redirect-marker"
    private = _start_server("127.0.0.1", _pdf_route(marker))
    try:
        private_port = private.server_address[1]
        public = _start_server(
            GLOBAL_IP,
            _redirect_route(f"http://127.0.0.1:{private_port}/secret.pdf"),
        )
        try:
            public_port = public.server_address[1]
            url_file = tmp_path / "urls.txt"
            url_file.write_text(f"http://{GLOBAL_IP}:{public_port}/redir.pdf\n")
            texts = _run(str(url_file), UPLOAD)
            _assert_not_exposed(private.hits, texts, marker)
        finally:
            _stop_server(public)
    finally:
        _stop_server(private)


def test_shipping_default_recursive_reads_private_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=True)
    marker = "recursive-private-marker"
    server = _start_server("127.0.0.1", _pdf_route(marker))
    try:
        port = server.server_address[1]
        texts = _run(f"http://127.0.0.1:{port}/doc.pdf", RECURSIVE)
        _assert_not_exposed(server.hits, texts, marker)
    finally:
        _stop_server(server)


def test_enabled_check_recursive_requests_private_base_before_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_validation_config(monkeypatch, shipping_default=False)
    marker = "recursive-checked-marker"
    server = _start_server("127.0.0.1", _pdf_route(marker))
    try:
        port = server.server_address[1]
        texts = _run(f"http://127.0.0.1:{port}/doc.pdf", RECURSIVE)
        _assert_not_exposed(server.hits, texts, marker)
    finally:
        _stop_server(server)
