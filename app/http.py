"""API authentication and request size limits, including chunked uploads."""

from __future__ import annotations

import hmac

from starlette.datastructures import Headers
from starlette.responses import JSONResponse


class RequestGuard:
    """Bound request bodies before FastAPI buffers them and protect operational APIs."""

    def __init__(self, app, *, api_key: str, max_bytes: int) -> None:
        self.app, self.api_key, self.max_bytes = app, api_key, max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        protected = scope["path"].startswith(("/parking", "/tracking", "/cameras", "/recognize", "/ready", "/runtime"))
        if (
            protected
            and self.api_key
            and not hmac.compare_digest(
                headers.get("x-api-key", "").encode(),
                self.api_key.encode(),
            )
        ):
            await JSONResponse({"detail": "API key required"}, status_code=401)(scope, receive, send)
            return
        try:
            length = int(headers.get("content-length", "0"))
        except ValueError:
            length = -1
        if length < 0 or length > self.max_bytes:
            await JSONResponse({"detail": "Request body is too large or has invalid Content-Length"}, status_code=413)(
                scope, receive, send
            )
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > self.max_bytes:
                await JSONResponse({"detail": "Request body is too large"}, status_code=413)(scope, receive, send)
                return
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        async def secured_send(message):
            if message["type"] == "http.response.start":
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                ]
                if protected:
                    message["headers"].append((b"cache-control", b"no-store"))
            await send(message)

        await self.app(scope, replay, secured_send)
