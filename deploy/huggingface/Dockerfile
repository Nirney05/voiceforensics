# Hugging Face Space image: API + worker + web page in one container (CPU).
# Do not build this file from the project folder: scripts/make_hf_space.sh assembles the Space folder first.

FROM node:22-slim AS web
WORKDIR /web
COPY web/ ./
ENV NEXT_TELEMETRY_DISABLED=1 VF_API_BASE=http://127.0.0.1:8000
RUN npm ci --no-audit --no-fund && npm run build

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 NEXT_TELEMETRY_DISABLED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=web /usr/local/bin/node /usr/local/bin/node
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.lock pyproject.toml README.md LICENSE ./
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
COPY src ./src
COPY configs ./configs
COPY data/license_log.yaml ./data/license_log.yaml
RUN pip install --no-deps -e .
# Bake the pinned WavLM weights into the image so the running app never downloads anything.
ENV HF_HOME=/app/hf-cache
RUN python -c "from vf.models.wavlm import DEFAULT_CHECKPOINT as c, DEFAULT_REVISION as r; \
from transformers import WavLMModel; WavLMModel.from_pretrained(c, revision=r)"
COPY models ./models
COPY runs ./runs
COPY --from=web /web/.next/standalone ./web
COPY --from=web /web/.next/static ./web/.next/static
COPY --from=web /web/public ./web/public
COPY start.sh ./
RUN mkdir -p /app/var && chown -R user /app/var
USER user
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 7860
CMD ["bash", "start.sh"]
