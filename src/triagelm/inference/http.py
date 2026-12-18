"""Minimal HTTP POST behind an injectable transport (T1.3b, D2). Stdlib only."""

from __future__ import annotations

import http.client
import urllib.error
import urllib.request
from collections.abc import Mapping
from email.message import Message
from typing import NamedTuple, Protocol


class HttpResponse(NamedTuple):
    status: int
    body: bytes
    retry_after_s: float | None = None  # a server's `Retry-After`, in seconds, when it sends one


class Transport(Protocol):
    """POST `body` to `url`. Returns any HTTP status; raises `OSError` on network failure."""

    def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> HttpResponse: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """An API POST never follows a redirect: it would resend the bearer key to the new host."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def urllib_transport(
    url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
) -> HttpResponse:
    """The default transport. A non-2xx status (3xx included) is returned, not raised."""
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"only http(s) URLs are allowed, got {url.split(':', 1)[0]!r}")
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with _OPENER.open(request, timeout=timeout_s) as response:
            return HttpResponse(status=response.status, body=response.read())
    except urllib.error.HTTPError as err:
        with err:
            return HttpResponse(err.code, err.read(), _retry_after_s(err.headers))
    except http.client.HTTPException as err:  # a malformed or cut-off response: retryable
        # Not chained: the exception text quotes the raw status line, which could echo headers.
        raise ConnectionError(f"bad HTTP response: {type(err).__name__}") from None


def _retry_after_s(headers: Message) -> float | None:
    """`Retry-After` in delta-seconds form; the HTTP-date form is ignored (plain backoff)."""
    value = (headers.get("Retry-After") or "").strip()
    return float(value) if value.isascii() and value.isdecimal() else None
