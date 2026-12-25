# syntax=docker/dockerfile:1

FROM python:3.11-slim-bookworm

LABEL org.opencontainers.image.title="Kronos CPU" \
      org.opencontainers.image.description="CPU-only inference and regression-test image for Kronos" \
      org.opencontainers.image.source="https://github.com/shiyu-coder/Kronos" \
      org.opencontainers.image.revision="67b630e67f6a18c9e9be918d9b4337c960db1e9a"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/kronos/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Install the CPU-only build first. Installing the default torch wheel on Linux
# would also download several gigabytes of CUDA libraries that CPU tests do not use.
RUN python -m pip install --no-cache-dir --only-binary=:all: \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch==2.6.0+cpu"

# constraints.txt keeps NumPy on the 1.x ABI used by the repository's pinned
# pandas==2.2.2 and matplotlib==3.9.3. pytest is only needed for the test suite.
COPY requirements.txt ./
COPY docker/constraints.txt docker/constraints.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: \
        -c docker/constraints.txt -r requirements.txt "pytest==8.3.5"

# /app already exists (created by WORKDIR) as root, so hand it to the runtime
# user as well. Pre-create HF_HOME so a mounted named cache volume is writable
# by the non-root user on the first test run.
RUN useradd --create-home --uid 10001 --shell /bin/bash kronos \
    && chown kronos:kronos /app \
    && install -d -o kronos -g kronos -m 0755 /home/kronos/.cache/huggingface
COPY --chown=kronos:kronos . .
USER kronos

# The upstream regression suite exercises the real pretrained tokenizer/model
# through KronosPredictor on CPU. Models are downloaded to HF_HOME on first run.
CMD ["python", "-m", "pytest", "-q", "tests/test_kronos_regression.py"]
