"""Bound request bodies before form parsing and expose safe API errors."""

from __future__ import annotations

from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from vf.serve.settings import Settings
from vf.utils.logging import get_logger

log = get_logger("vf.api")
TOO_LARGE = "Request body exceeds the allowed size."
ERROR_CODES = {
    400: "invalid_request", 401: "session_required", 403: "origin_forbidden",
    404: "not_found", 409: "state_conflict", 410: "audio_unavailable", 413: "upload_limit",
    415: "unsupported_media", 422: "invalid_input", 429: "quota_exceeded",
    500: "internal_error", 503: "unavailable",
}


def error_payload(request_id: str, status: int, message: str, fields: list[dict[str, str]] | None = None) -> dict:
    return {"detail": message, "message": message, "code": ERROR_CODES.get(status, "request_failed"),
            "request_id": request_id, "retryable": status in {429, 503}, "fields": fields}


class RequestBoundary:
    def __init__(self, app: ASGIApp, settings: Settings):
        self.app, self.settings = app, settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        req = Request(scope)
        is_upload = req.url.path.rstrip("/") in {"/audio/upload", "/v1/audio/upload"}
        max_bytes = int(self.settings.max_upload_mb * 1024 * 1024) + 1024 * 1024 if is_upload else 65_536
        size_header = req.headers.get("content-length")
        method = scope["method"]
        origin = req.headers.get("origin")
        status = 500
        started = False

        async def add_headers(message: Message) -> None:
            nonlocal started, status
            if message["type"] == "http.response.start":
                started = True
                status = message["status"]
                message.setdefault("headers", []).extend([
                    (b"x-request-id", request_id.encode()), (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer"),
                ])
            await send(message)

        async def reject(code: int, message: str) -> None:
            await JSONResponse(error_payload(request_id, code, message), status_code=code)(scope, receive, add_headers)

        total = 0

        async def bounded_receive() -> Message:
            nonlocal total
            msg = await receive()
            total += len(msg.get("body", b""))
            if total > max_bytes:
                if is_upload:
                    raise MultiPartException(TOO_LARGE)
                raise HTTPException(413, TOO_LARGE)
            return msg

        try:
            if method not in {"GET", "HEAD", "OPTIONS"}:
                if (origin is not None and origin not in self.settings.allowed_origins) or (
                    origin is None and req.headers.get("sec-fetch-site") in {"cross-site", "same-site"}
                ):
                    await reject(403, "This request must originate from the VoiceForensics site.")
                    return
                if size_header is not None and not size_header.isdecimal():
                    await reject(400, "Invalid request size.")
                    return
                if size_header is not None and int(size_header) > max_bytes:
                    await reject(413, TOO_LARGE)
                    return
            await self.app(scope, bounded_receive, add_headers)
        except Exception as exc:
            log.error("request_id=%s failure=%s", request_id, type(exc).__name__)
            if started:
                raise
            await reject(500, "An internal service error occurred.")
        finally:
            log.info("request_id=%s method=%s status=%d", request_id, method, status)


def setup_http(app: FastAPI, settings: Settings) -> None:
    app.add_middleware(RequestBoundary, settings=settings)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        status = 413 if exc.detail == TOO_LARGE else exc.status_code
        message = str(exc.detail) if isinstance(exc.detail, str) else "The request could not be completed."
        return JSONResponse(error_payload(request.state.request_id, status, message),
                            status_code=status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"field": ".".join(map(str, err["loc"])), "type": str(err["type"])} for err in exc.errors()]
        return JSONResponse(error_payload(request.state.request_id, 422, "Check the submitted fields.", errors),
                            status_code=422)

    @app.exception_handler(SQLAlchemyError)
    async def database_unavailable(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        log.error("request_id=%s database_failure=%s", request.state.request_id, type(exc).__name__)
        return JSONResponse(error_payload(request.state.request_id, 503, "The database is temporarily unavailable."),
                            status_code=503)
