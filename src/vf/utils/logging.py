"""Logging that never writes raw audio: a filter strips bytes / long blobs from every record."""

from __future__ import annotations

import logging
import re

_B64ISH = re.compile(r"[A-Za-z0-9+/=]{200,}")


class RedactingFilter(logging.Filter):
    """Drop bytes-like args and long base64-looking strings from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, (bytes, bytearray, memoryview)):
            record.msg = f"<redacted {len(record.msg)} bytes>"
        if record.args:
            args = record.args if isinstance(record.args, tuple) else (record.args,)
            record.args = tuple(
                f"<redacted {len(a)} bytes>" if isinstance(a, (bytes, bytearray, memoryview)) else a for a in args
            )
        if isinstance(record.msg, str) and _B64ISH.search(record.msg):
            record.msg = _B64ISH.sub("<redacted blob>", record.msg)
        return True


def _configure_root_vf() -> logging.Logger:
    root = logging.getLogger("vf")
    if not getattr(root, "_vf_configured", False):
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        h.addFilter(RedactingFilter())
        root.addHandler(h)
        root.addFilter(RedactingFilter())
        root.setLevel(logging.INFO)
        root.propagate = False
        root._vf_configured = True  # type: ignore[attr-defined]
    return root


def get_logger(name: str = "vf") -> logging.Logger:
    _configure_root_vf()
    logger = logging.getLogger(name if name.startswith("vf") else f"vf.{name}")
    if not any(isinstance(f, RedactingFilter) for f in logger.filters):
        logger.addFilter(RedactingFilter())
    return logger
