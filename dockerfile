# syntax=docker/dockerfile:1.7

# ============== BUILD STAGE ==============
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app

ENV UV_NO_DEV=1
ENV UV_LINK_MODE=copy
ENV UV_COMPILE_BYTECODE=1
ENV UV_PYTHON=python3.12

COPY pyproject.toml uv.lock ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv --no-python-downloads sync --frozen --no-install-project

COPY . .

RUN --mount=type=cache,target=/root/.cache/uv \
    uv --no-python-downloads sync --frozen

# ============== RUNTIME STAGE ==============
FROM python:3.12-slim-bookworm

WORKDIR /app

# Copy only the venv and required app files
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/serve.py /app/predict.py ./
COPY --from=builder /app/models ./models
COPY --from=builder /app/static ./static

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

CMD ["python", "serve.py"]
