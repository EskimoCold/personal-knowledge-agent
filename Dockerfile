FROM ghcr.io/astral-sh/uv:0.11.8 AS uv
FROM python:3.12-slim AS base

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./

FROM base AS embeddings
ARG EMBEDDING_EXTRA=local-embeddings
ENV HF_HOME=/model-cache
RUN mkdir -p /model-cache && chown 10001:10001 /model-cache
RUN uv sync --locked --no-dev --extra "$EMBEDDING_EXTRA"
COPY app ./app
USER 10001:10001

FROM base AS speech
ADD --checksum=sha256:7ab15dc88022d2425ad94dcffd8abbf1b6d7018089b4e48d6b40780738e0b445 https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/refs/tags/v1.9.6 /tmp/whisper.tar.gz
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake \
    && mkdir /src && tar -xzf /tmp/whisper.tar.gz -C /src --strip-components=1 \
    && cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
        -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF \
    && cmake --build /build --target whisper-cli -j 2

FROM base AS app
COPY --from=speech /build/bin/whisper-cli /usr/local/bin/
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF" CMAKE_BUILD_PARALLEL_LEVEL=2

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ffmpeg poppler-utils util-linux \
    && rm -rf /var/lib/apt/lists/*

RUN uv sync --locked --no-dev --extra local-model
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus \
    && rm -rf /var/lib/apt/lists/*
COPY app ./app
COPY alembic.ini ./
COPY migrations ./migrations

USER 10001:10001
