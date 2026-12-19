"""Opaque anonymous sessions. Resource IDs are never session credentials."""

from __future__ import annotations

import hashlib
import secrets
from datetime import timedelta

from fastapi import HTTPException, Request, Response
from sqlalchemy.orm import Session

from vf.serve.db import AnonymousSession, User, now
from vf.serve.jobs import utc
from vf.serve.settings import Settings

COOKIE_NAME = "vf_session"


def current_session(request: Request, db: Session) -> AnonymousSession | None:
    token = request.cookies.get(COOKIE_NAME, "")
    if len(token) != 43 or not token.isascii():
        return None
    record = db.get(AnonymousSession, hashlib.sha256(token.encode()).hexdigest())
    if record is None or utc(record.expires_at) <= now():
        return None
    return record


def require_session(request: Request, db: Session) -> AnonymousSession:
    session = current_session(request, db)
    if session is None:
        raise HTTPException(401, "Start a browser session before opening private resources.")
    return session


def start_session(response: Response, db: Session, settings: Settings) -> AnonymousSession:
    token = secrets.token_urlsafe(32)
    user = User()
    db.add(user)
    db.flush()
    session = AnonymousSession(token_hash=hashlib.sha256(token.encode()).hexdigest(), user_id=user.id,
                               expires_at=now() + timedelta(hours=settings.session_hours))
    db.add(session)
    response.set_cookie(COOKIE_NAME, token, max_age=settings.session_hours * 3600, httponly=True,
                        secure=settings.secure_cookies, samesite="strict")
    return session
