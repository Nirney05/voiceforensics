#!/usr/bin/env bash
# Starts the API, the worker and the web page together. The web page listens on PORT (7860 on Hugging Face).
# Uploaded audio is encrypted, deleted after analysis, and the key lives only in memory unless
# VF_ENCRYPTION_KEY is set as a Space secret.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p var
if [ -z "${VF_ENCRYPTION_KEY:-}" ]; then
  VF_ENCRYPTION_KEY=$(python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())")
fi
PUBLIC_URL=${VF_PUBLIC_URL:-https://${SPACE_HOST:-localhost:7860}}
export VF_ENCRYPTION_KEY
export VF_PROFILE=research VF_EMBEDDED_WORKER=0 VF_SECURE_COOKIES=1
export VF_MODEL_REGISTRY=${VF_MODEL_REGISTRY:-models/registry-app.yaml}
export VF_DATABASE_URL=${VF_DATABASE_URL:-sqlite:///./var/vf.db} VF_STORAGE_DIR=${VF_STORAGE_DIR:-./var/audio}
export VF_DEFAULT_RETENTION_H=0 VF_MAX_RETENTION_H=0
export VF_ALLOWED_ORIGINS=${VF_ALLOWED_ORIGINS:-$PUBLIC_URL}
vf migrate

pids=()
stop() { trap - EXIT INT TERM; kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
vf serve --host 127.0.0.1 --port 8000 & pids+=($!)
vf worker --poll 0.5 & pids+=($!)
(cd web && PORT=${PORT:-7860} HOSTNAME=0.0.0.0 exec node server.js) & pids+=($!)
echo "VoiceForensics is starting on port ${PORT:-7860} for $PUBLIC_URL"
wait -n || true
echo "One part of the app stopped, so the rest is closing too." >&2
exit 1
