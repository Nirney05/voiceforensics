#!/usr/bin/env bash
# Start the app with the trained speech models (Linux): API, worker and web page. Ctrl+C stops all three.
# Usage: scripts/run_app.sh            then open http://localhost:3000
# Only this computer can reach it. The audio key lives outside the project, readable by you alone.
set -euo pipefail
cd "$(dirname "$0")/.."
API_PORT=${API_PORT:-8000}
WEB_PORT=${WEB_PORT:-3000}
KEY_FILE=${VF_KEY_FILE:-$HOME/.config/voiceforensics/audio.key}
for port in "$API_PORT" "$WEB_PORT"; do
  if ss -ltnH "sport = :$port" | grep -q .; then
    echo "Port $port is already in use. Close the program using it, or set API_PORT / WEB_PORT." >&2
    exit 1
  fi
done
if [ ! -s "$KEY_FILE" ]; then
  mkdir -p "$(dirname "$KEY_FILE")"
  (umask 077 && .venv/bin/python -c \
    "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())" > "$KEY_FILE")
fi
mkdir -p var
VF_ENCRYPTION_KEY=$(cat "$KEY_FILE")
export VF_ENCRYPTION_KEY
export VF_PROFILE=research VF_EMBEDDED_WORKER=0 VF_SECURE_COOKIES=1
export VF_MODEL_REGISTRY=${VF_MODEL_REGISTRY:-models/registry-app.yaml}
export VF_DATABASE_URL=sqlite:///./var/research.db VF_STORAGE_DIR=./var/research-audio
export VF_ALLOWED_ORIGINS=http://localhost:$WEB_PORT,http://127.0.0.1:$WEB_PORT
export HF_HUB_OFFLINE=1  # use the WavLM copy already on disk
.venv/bin/vf migrate

pids=()
stop() { trap - EXIT INT TERM; kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
.venv/bin/vf serve --host 127.0.0.1 --port "$API_PORT" & pids+=($!)
.venv/bin/vf worker --poll 0.5 & pids+=($!)
(cd web && VF_API_BASE=http://127.0.0.1:$API_PORT exec node node_modules/next/dist/bin/next dev \
  --hostname 127.0.0.1 --port "$WEB_PORT") & pids+=($!)
echo "Starting. Open http://localhost:$WEB_PORT in a minute. Press Ctrl+C here to stop."
wait -n || true
echo "One part of the app stopped, so the rest is closing too." >&2
exit 1
