"""Encrypted-at-rest temporary audio storage (Fernet = AES-128-CBC + HMAC-SHA256)."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

from cryptography.fernet import Fernet, MultiFernet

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
