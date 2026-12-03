# syntax=docker/dockerfile:1
# One image for the API, the web interface and batch jobs (monitor, replay, evaluation).
# Models, data and the vector index are NOT baked in: they are mounted from the project
# folder (see docker-compose.yml), so the image never contains data and stays reusable.

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EIP_PROJECT_ROOT=/app \
    EIP_CONTAINER=1 \
    HF_HOME=/home/app/.cache/huggingface \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet

# LightGBM's Linux build needs the OpenMP runtime, which the slim image does not include.
# Debian packages are fetched over HTTPS (the image already has ca-certificates).
RUN --mount=type=secret,id=ca,required=false \
    sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && CA="" && if [ -f /run/secrets/ca ]; then \
         install -m 644 /run/secrets/ca /tmp/build-ca.crt; \
         CA="-o Acquire::https::CAInfo=/tmp/build-ca.crt"; fi \
    && apt-get $CA update \
    && apt-get $CA install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* /tmp/build-ca.crt

# Unprivileged user; uid 1000 matches the default user on most Linux hosts.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

# Dependencies first, so code changes do not reinstall them. The lock file pins every
# version and points at the CPU-only PyTorch index (no CUDA, ~2 GB smaller).
# Behind a proxy that re-signs TLS (corporate networks), pass its CA certificate (used by
# apt above and pip here):
#   docker build --secret id=ca,src=path\to\ca.crt ...   Without it, nothing changes.
COPY requirements.txt .
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    pip install -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-deps . && rm -rf build

COPY configs ./configs
COPY scripts ./scripts
COPY app ./app
COPY eval ./eval

# Folders that docker-compose mounts from the host; created so the image also runs alone.
RUN mkdir -p data artifacts reports logs /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app
USER app

EXPOSE 8000 8501
CMD ["python", "scripts/run_api.py", "--host", "0.0.0.0"]
