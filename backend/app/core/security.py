"""Anonymous identity, rate limiting and response hardening."""

import hashlib
import re
import time
from collections import deque
from threading import Lock

from fastapi import Header
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.core.config import Settings
from app.core.errors import AppError, error_response

CLIENT_ID = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


def client_key(x_client_id: str | None = Header(default=None)) -> str | None:
    """Hash the browser-generated id so the raw value is never stored."""
    if x_client_id is None:
        return None
    if not CLIENT_ID.match(x_client_id):
        raise AppError(400, "invalid_client_id", "X-Client-Id must be 16-64 URL-safe characters.")
    return hashlib.sha256(x_client_id.encode()).hexdigest()


def required_client_key(x_client_id: str | None = Header(default=None)) -> str:
    key = client_key(x_client_id)
    if key is None:
        raise AppError(400, "missing_client_id", "This endpoint needs an X-Client-Id header.")
    return key


class SlidingWindowLimiter:
    """Per-process limiter. Enough for the single-worker deployment this app targets."""

    def __init__(self, window: float = 60.0, max_keys: int = 10_000) -> None:
        self.window, self.max_keys = window, max_keys
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def allow(self, key: str, limit: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            if len(self._hits) > self.max_keys:
                self._hits = {
                    k: q for k, q in self._hits.items() if q and now - q[-1] < self.window
                }
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            return True


class ProtectionMiddleware(BaseHTTPMiddleware):
    """Rate limits POSTs, rejects oversized bodies early and sets safe headers."""

    def __init__(self, app, settings: Settings) -> None:
        super().__init__(app)
        self.settings, self.limiter = settings, SlidingWindowLimiter()

    def _address(self, request: Request) -> str:
        if self.settings.trust_proxy_headers:
            # The last hop is written by our own proxy; earlier ones are client-controlled.
            forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
            if forwarded:
                return forwarded
        return request.client.host if request.client else "unknown"

    async def dispatch(self, request: Request, call_next):
        if request.method == "POST":
            streaming = request.url.path.endswith("/stream")
            limit = (
                self.settings.stream_rate_limit_per_minute
                if streaming
                else self.settings.rate_limit_per_minute
            )
            bucket = f"{'stream' if streaming else 'post'}:{self._address(request)}"
            if not self.limiter.allow(bucket, limit):
                return error_response(
                    429, "rate_limited", "Too many requests. Wait a moment.", {"Retry-After": "10"}
                )
            length = request.headers.get("content-length", "0")
            # Multimodal requests carry up to three files.
            if length.isdigit() and int(length) > self.settings.max_upload_bytes * 3 + 1_000_000:
                return error_response(413, "too_large", "The upload is too large.")
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response
