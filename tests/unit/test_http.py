"""The stdlib HTTP transport against a loopback server (T1.3b, D2). No external network."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from triagelm.inference.http import HttpResponse, _retry_after_s, urllib_transport

HTTP_OK, HTTP_SERVER_ERROR = 200, 500
SLOW_S = 0.3
POLL_S = 0.02


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/slow":
            time.sleep(SLOW_S)
        if self.path == "/garbage":
            self.wfile.write(b"NOT-HTTP\r\n\r\n")
            return
        if self.path.startswith("/redirect"):
            self.send_response(int(self.path.rsplit("/", 1)[1]))
            self.send_header("Location", "http://198.51.100.1/steal")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/limited":
            self.send_response(429)
            self.send_header("Retry-After", "7")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        status = HTTP_SERVER_ERROR if self.path == "/fail" else HTTP_OK
        reply = b"auth=" + self.headers.get("Authorization", "").encode() + b";body=" + body
        self.send_response(status)
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, format: str, *args: object) -> None:  # keep test output quiet
        return


class _QuietServer(ThreadingHTTPServer):
    def handle_error(self, request: object, client_address: object) -> None:
        return  # the timeout test closes its socket while the handler still writes


@pytest.fixture
def server_url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = _QuietServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, args=(POLL_S,), daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_success_returns_status_and_body(server_url: str) -> None:
    response = urllib_transport(f"{server_url}/ok", {"Authorization": "Bearer k"}, b"{}", 5.0)
    assert response == HttpResponse(status=HTTP_OK, body=b"auth=Bearer k;body={}")


def test_error_status_is_returned_not_raised(server_url: str) -> None:
    response = urllib_transport(f"{server_url}/fail", {}, b"x", 5.0)
    assert response == HttpResponse(status=HTTP_SERVER_ERROR, body=b"auth=;body=x")


def test_timeout_raises_os_error(server_url: str) -> None:
    with pytest.raises(OSError):
        urllib_transport(f"{server_url}/slow", {}, b"x", 0.05)


def test_only_http_urls_are_accepted() -> None:
    with pytest.raises(ValueError, match="http"):
        urllib_transport("file:///etc/passwd", {}, b"", 1.0)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirects_are_returned_not_followed(server_url: str, status: int) -> None:
    response = urllib_transport(
        f"{server_url}/redirect/{status}", {"Authorization": "Bearer k"}, b"{}", 5.0
    )
    assert response.status == status


def test_retry_after_seconds_are_returned(server_url: str) -> None:
    assert urllib_transport(f"{server_url}/limited", {}, b"", 5.0) == HttpResponse(429, b"", 7.0)


def test_a_malformed_response_is_a_retryable_os_error(server_url: str) -> None:
    with pytest.raises(ConnectionError, match="bad HTTP response"):
        urllib_transport(f"{server_url}/garbage", {}, b"", 5.0)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("12", 12.0),
        (" 3 ", 3.0),
        ("\u00b2", None),
        ("1.5", None),
        ("Wed, 21 Oct 2026 07:28:00 GMT", None),
        (None, None),
    ],
)
def test_retry_after_accepts_ascii_delta_seconds_only(
    value: str | None, expected: float | None
) -> None:
    headers = Message()
    if value is not None:
        headers["Retry-After"] = value
    assert _retry_after_s(headers) == expected


def test_a_malformed_response_does_not_chain_the_raw_status_line(server_url: str) -> None:
    with pytest.raises(ConnectionError) as info:
        urllib_transport(f"{server_url}/garbage", {}, b"", 5.0)
    assert info.value.__cause__ is None
    assert "NOT-HTTP" not in str(info.value)
