"""The VoiceForensics API on Vercel: one web server that runs each analysis inside the request that starts it.

Vercel keeps nothing on disk and may run several copies, so jobs and encrypted audio live in PostgreSQL.
Project settings needed: DATABASE_URL (the database integration adds it) and VF_ENCRYPTION_KEY.
"""

from __future__ import annotations

import os

os.environ.setdefault("VF_DATABASE_URL", os.environ.get("DATABASE_URL", ""))
hosts = [os.environ.get(name) for name in ("VERCEL_PROJECT_PRODUCTION_URL", "VERCEL_BRANCH_URL", "VERCEL_URL")]
os.environ.setdefault("VF_ALLOWED_ORIGINS", ",".join(f"https://{host}" for host in hosts if host))
for name, value in {
    "VF_PROFILE": "research", "VF_EMBEDDED_WORKER": "0", "VF_INLINE_WORKER": "1", "VF_SECURE_COOKIES": "1",
    "VF_AUDIO_STORAGE": "database", "VF_STORAGE_DIR": "/tmp/vf-audio",
    "VF_MODEL_REGISTRY": "models/registry-app.yaml",
    # Vercel accepts requests up to 4.5 MB, and 30 seconds of audio fits in the free plan's 2 GB of memory.
    "VF_MAX_UPLOAD_MB": "4", "VF_MAX_DURATION_S": "30", "VF_MAX_DECODED_SAMPLES": "6000000",
    "VF_DEFAULT_RETENTION_H": "0", "VF_MAX_RETENTION_H": "1",
    "VF_SESSION_STORAGE_MB": "20", "VF_SESSION_PENDING_JOBS": "2", "VF_QUEUE_CAPACITY": "12",
    "VF_JOB_DEADLINE_S": "280",
}.items():
    os.environ.setdefault(name, value)

import uvicorn  # noqa: E402

from vf.serve.app import create_app  # noqa: E402
from vf.serve.db import make_session_factory  # noqa: E402
from vf.serve.settings import Settings  # noqa: E402


def build():
    settings = Settings()
    make_session_factory(settings.database_url).kw["bind"].dispose()  # create or upgrade the tables
    api = create_app(settings)

    async def without_api_prefix(scope, receive, send):
        # Vercel passes the public path through unchanged: /api/v1/models here is /v1/models in the API.
        path = scope.get("path", "")
        if scope["type"] == "http" and path.startswith("/api/"):
            scope = {**scope, "path": path[4:], "raw_path": path[4:].encode()}
        await api(scope, receive, send)

    return without_api_prefix


if __name__ == "__main__":
    uvicorn.run(build(), host="0.0.0.0", port=int(os.environ.get("PORT", "80")), access_log=False)
