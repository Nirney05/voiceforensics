"""Encrypted-at-rest temporary audio storage (Fernet = AES-128-CBC + HMAC-SHA256)."""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime
from pathlib import Path

from cryptography.fernet import Fernet, MultiFernet
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from vf.serve.db import AudioBlob, AudioFile
from vf.serve.settings import Settings
from vf.utils.logging import get_logger

log = get_logger(__name__)


class EncryptedStorage:
    def __init__(self, root: str | Path, key: str | None, previous_keys: tuple[str, ...] = ()):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if key is None:
            log.warning("VF_ENCRYPTION_KEY not set: using an ephemeral key (stored audio unreadable after restart)")
            key = Fernet.generate_key().decode()
        self.f = MultiFernet([Fernet(k.encode()) for k in (key, *previous_keys)])

    def _path(self, key: str) -> Path:
        if not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("Invalid audio storage reference")
        return self.root / key

    def put(self, data: bytes) -> str:
        key = uuid.uuid4().hex
        path = self._path(key)
        temporary = path.with_suffix(".part")
        try:
            with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
                handle.write(self.f.encrypt(data))
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return key

    def get(self, key: str) -> bytes:
        fd = os.open(self._path(key), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as handle:
            return self.f.decrypt(handle.read())

    def delete(self, key: str) -> bool:
        try:
            self._path(key).unlink()
        except FileNotFoundError:
            return False
        return True


class DatabaseStorage(EncryptedStorage):
    """The same encryption, with the bytes in PostgreSQL. Database errors surface as OSError, like disk errors."""

    def __init__(self, sf: sessionmaker, root: str | Path, key: str | None, previous_keys: tuple[str, ...] = ()):
        super().__init__(root, key, previous_keys)
        self.sf = sf

    def put(self, data: bytes) -> str:
        key = uuid.uuid4().hex
        try:
            with self.sf.begin() as db:
                db.add(AudioBlob(key=key, data=self.f.encrypt(data)))
        except SQLAlchemyError as exc:
            raise OSError("Audio storage is unavailable") from exc
        return key

    def get(self, key: str) -> bytes:
        self._path(key)  # validates the reference
        try:
            with self.sf() as db:
                data = db.scalar(select(AudioBlob.data).where(AudioBlob.key == key))
        except SQLAlchemyError as exc:
            raise OSError("Audio storage is unavailable") from exc
        if data is None:
            raise FileNotFoundError(key)
        return self.f.decrypt(data)

    def delete(self, key: str) -> bool:
        self._path(key)
        try:
            with self.sf.begin() as db:
                return db.scalar(delete(AudioBlob).where(AudioBlob.key == key).returning(AudioBlob.key)) is not None
        except SQLAlchemyError as exc:
            raise OSError("Audio storage is unavailable") from exc

    def delete_orphans(self, cutoff: datetime) -> None:
        """Remove audio whose upload never finished saving."""
        with self.sf.begin() as db:
            used = select(AudioFile.id).where(AudioFile.storage_key == AudioBlob.key).exists()
            db.execute(delete(AudioBlob).where(AudioBlob.created_at < cutoff, ~used)
                       .execution_options(synchronize_session=False))


def make_storage(settings: Settings, sf: sessionmaker) -> EncryptedStorage:
    if settings.audio_storage == "database":
        return DatabaseStorage(sf, settings.storage_dir, settings.encryption_key, settings.previous_keys)
    return EncryptedStorage(settings.storage_dir, settings.encryption_key, settings.previous_keys)
