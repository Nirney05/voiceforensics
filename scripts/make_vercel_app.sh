#!/usr/bin/env bash
# Assemble the folder to deploy on Vercel: web/ (the website) and api/ (the API with the two app models).
# Usage: scripts/make_vercel_app.sh [OUT]          (default OUT: ../voiceforensics-vercel)
# Deploy: cd OUT && npx vercel deploy --prod
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-../voiceforensics-vercel}
REGISTRY=models/registry-app.yaml
mkdir -p "$OUT/api"
OUT=$(cd "$OUT" && pwd)
# Start clean, but keep the link to the Vercel project.
find "$OUT" -mindepth 1 -maxdepth 1 ! -name .vercel -exec rm -rf {} +
mkdir -p "$OUT/api"

# Tracked and untracked-but-not-ignored files only, so node_modules, caches and private files stay out.
git ls-files -co --exclude-standard -- web | grep -v -E '^web/(tests|playwright|Dockerfile)' \
  | rsync -a --ignore-missing-args --files-from=- ./ "$OUT/"
git ls-files -co --exclude-standard -- src configs data/license_log.yaml "$REGISTRY" LICENSE README.md \
  pyproject.toml requirements.lock | rsync -a --files-from=- ./ "$OUT/api/"
# Model run folders named in the registry (gitignored, so copied directly).
.venv/bin/python - "$REGISTRY" <<'PY' | rsync -a --files-from=- ./ "$OUT/api/"
import sys, yaml, pathlib
for e in yaml.safe_load(open(sys.argv[1]))["models"]:
    for f in sorted(pathlib.Path(e["run_dir"]).iterdir()):
        print(f)
PY
cp deploy/vercel/server.py deploy/vercel/Dockerfile "$OUT/api/"
cp deploy/vercel/vercel.json "$OUT/"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
echo "Vercel folder ready: $OUT ($(du -sh --exclude=.vercel "$OUT" | cut -f1))"
