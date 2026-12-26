#!/usr/bin/env bash
# Assemble a Hugging Face Space folder with the code, the two app models and the files in deploy/<kind>.
# Usage: scripts/make_hf_space.sh [OUT]            (default OUT: ../voiceforensics-space)
#   VF_SPACE_KIND=gradio  (default) simple upload page; runs on a free ZeroGPU Space (deploy/gradio)
#   VF_SPACE_KIND=docker  the full web app in one container; Docker Spaces need a paid plan (deploy/huggingface)
# Upload: hf upload Nirney05/voiceforensics OUT . --repo-type space
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-../voiceforensics-space}
KIND=${VF_SPACE_KIND:-gradio}
REGISTRY=${VF_MODEL_REGISTRY:-models/registry-app.yaml}
case "$KIND" in
  gradio) PARTS=(src configs) ; EXTRA=(deploy/gradio/app.py deploy/gradio/requirements.txt deploy/gradio/packages.txt
                                       deploy/gradio/README.md) ;;
  docker) PARTS=(src configs web pyproject.toml requirements.lock)
          EXTRA=(deploy/huggingface/Dockerfile deploy/huggingface/start.sh deploy/huggingface/README.md) ;;
  *) echo "VF_SPACE_KIND must be gradio or docker" >&2; exit 2 ;;
esac
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
# Start clean, but keep a Git clone of the Space if OUT is one.
find "$OUT" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +

# Tracked and untracked-but-not-ignored files only, so node_modules, caches and private files stay out.
git ls-files -co --exclude-standard -- "${PARTS[@]}" LICENSE data/license_log.yaml "$REGISTRY" \
  | grep -v -E '^web/(tests|playwright)' | rsync -a --files-from=- ./ "$OUT/"
# The Space serves the registry under the name the app expects.
[ "$REGISTRY" = models/registry-app.yaml ] || cp "$REGISTRY" "$OUT/models/registry-app.yaml"

# Model run folders named in the registry (gitignored, so copied directly).
.venv/bin/python - "$REGISTRY" <<'PY' | rsync -a --files-from=- ./ "$OUT/"
import sys, yaml, pathlib
for e in yaml.safe_load(open(sys.argv[1]))["models"]:
    for f in sorted(pathlib.Path(e["run_dir"]).iterdir()):
        print(f)
PY

cp "${EXTRA[@]}" "$OUT/"
[ "$KIND" = docker ] && printf '.git\n**/__pycache__\nweb/node_modules\nweb/.next\n' > "$OUT/.dockerignore"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +

echo "$KIND Space folder ready: $OUT ($(du -sh --exclude=.git "$OUT" | cut -f1))"
