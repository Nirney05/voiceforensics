# The API for Vercel (CPU). scripts/make_vercel_app.sh assembles the folder this is built from.
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.lock pyproject.toml README.md LICENSE ./
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
# Bake the pinned WavLM weights into the image so the running app never downloads anything.
COPY src ./src
COPY configs ./configs
COPY data/license_log.yaml ./data/license_log.yaml
RUN pip install --no-deps -e .
ENV HF_HOME=/app/hf-cache
RUN python -c "from vf.models.wavlm import DEFAULT_CHECKPOINT as c, DEFAULT_REVISION as r; \
from transformers import WavLMModel; WavLMModel.from_pretrained(c, revision=r)"
COPY models ./models
COPY runs ./runs
COPY server.py ./
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 80
CMD ["python", "server.py"]
