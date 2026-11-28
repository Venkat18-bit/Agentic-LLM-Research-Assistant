FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HOME=/home/app \
    HF_HOME=/app/hf_cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1

WORKDIR /app

# FAISS needs OpenMP; native wheels also need the C++ runtime.
# CUDA user-space libraries come from the PyTorch wheels;
# the host supplies the NVIDIA driver through Docker Desktop's GPU support.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app \
    && mkdir /app/hf_cache \
    && chown app:app /app/hf_cache

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/

# Use the Linux CUDA 12.8 wheel, not the host's Windows virtual environment.
# Pin the ML versions used during development; install all declared app imports.
# No model snapshots are downloaded in the build.
RUN python -m pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 \
    && python -m pip install --no-cache-dir . "torch==2.11.0+cu128" "transformers==5.23.0" "numpy==2.4.6" "safetensors==0.8.0" \
    && python -m pip check

USER app
CMD ["python", "scripts/docker_backend.py"]
