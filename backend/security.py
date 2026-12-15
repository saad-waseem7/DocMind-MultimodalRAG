"""Pure ASGI guard: host, authentication, origin, body size and response headers."""

from __future__ import annotations

import hmac
import logging
import traceback
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from config import Settings

log = logging.getLogger("docmind.http")

# Multipart framing and the book_type field, on top of the file itself.
_MULTIPART_OVERHEAD = 64 * 1024
_LOOPBACK_CLIENTS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})

CSP = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "font-src 'self'",
        "img-src 'self' data:",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)


def _hostname(host_header: str) -> str:
    try:
        parsed = urlsplit(f"//{host_header}")
        if parsed.netloc != host_header or parsed.username is not None or parsed.port == 0:
            return ""
        return (parsed.hostname or "").lower()
    except ValueError:
        return ""


class SecurityMiddleware:
    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.settings = settings

    def _reject(self, scope: Scope, headers: Headers) -> tuple[int, str] | None:
        host = headers.get("host", "")
        if (
            len(headers.getlist("host")) != 1
            or _hostname(host) not in self.settings.allowed_hosts
        ):
            return 400, "Unrecognised Host header."
        path: str = scope["path"]
        if path.startswith("/api/") and path != "/api/health":
            token = self.settings.auth_token
            if token is None:
                client = scope.get("client")
                if not client or client[0] not in _LOOPBACK_CLIENTS:
                    return 403, "Remote access requires APP_AUTH_TOKEN."
            else:
                supplied = headers.get("authorization", "").encode("latin-1")
                if not hmac.compare_digest(supplied, f"Bearer {token}".encode()):
                    return 401, "Authentication required."
        origin = headers.get("origin")
        if len(headers.getlist("origin")) > 1:
            return 400, "Invalid Origin header."
        if origin and scope["method"] not in ("GET", "HEAD", "OPTIONS"):
            same = origin.lower() == f"{scope['scheme']}://{host.lower()}"
            if not same and origin.lower() not in self.settings.allowed_origins:
                return 403, "Cross-origin requests are not allowed."
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            return  # No websocket endpoints exist.

        headers = Headers(scope=scope)
        path: str = scope["path"]
        started = False

        async def send_secured(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                out = MutableHeaders(scope=message)
                out["Content-Security-Policy"] = CSP
                out["X-Content-Type-Options"] = "nosniff"
                out["X-Frame-Options"] = "DENY"
                out["Referrer-Policy"] = "no-referrer"
                if path.startswith("/api/") or path == "/" or path.endswith(".html"):
                    out["Cache-Control"] = "no-store"
            await send(message)

        limit = (
            self.settings.max_upload_bytes + _MULTIPART_OVERHEAD
            if path == "/api/upload"
            else self.settings.max_json_bytes
        )
        rejection = self._reject(scope, headers)
        declared = headers.get("content-length", "")
        if declared and (
            len(declared) > 20 or not declared.isascii() or not declared.isdecimal()
        ):
            rejection = 400, "Invalid Content-Length header."
        if rejection is None and declared and int(declared) > limit:
            rejection = 413, "The request is too large."
        if rejection:
            response = JSONResponse({"error": rejection[1]}, status_code=rejection[0])
            await response(scope, receive, send_secured)
            return

        received = 0

        async def receive_limited() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise HTTPException(413, "The request is too large.")
            return message

        try:
            await self.app(scope, receive_limited, send_secured)
        except Exception as exc:
            # Log where it failed, but not the message, which may quote user data.
            frames = "".join(traceback.format_tb(exc.__traceback__))
            log.error("unhandled %s\n%s", type(exc).__name__, frames)
            if not started:
                response = JSONResponse(
                    {"error": "Internal server error."}, status_code=500
                )
                await response(scope, receive, send_secured)
