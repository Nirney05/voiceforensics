# API + worker image (CPU). Build: docker build -t voiceforensics-api .
FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.lock pyproject.toml README.md ./
# CPU wheels for torch/torchaudio keep the image small; pins come from requirements.lock
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
COPY src ./src
COPY configs ./configs
COPY data/license_log.yaml ./data/license_log.yaml
RUN pip install --no-deps -e .
RUN useradd --create-home vf && mkdir -p /app/var /app/models /app/runs && chown -R vf /app
USER vf
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready')" || exit 1
CMD ["vf", "serve", "--host", "0.0.0.0", "--port", "8000"]
