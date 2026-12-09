# Reference environment for ar-cash-forecast.
#   docker build -t ar-cash-forecast .
#   docker run --rm -v "$PWD/reports:/app/reports" ar-cash-forecast backtest examples/sample_ar.csv --as-of 2026-06-30
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends libreoffice-calc fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev
COPY src ./src
COPY examples ./examples
COPY expected ./expected
RUN uv sync --frozen --no-dev && uv run arcast doctor --offline

ENTRYPOINT ["uv", "run", "--no-sync", "arcast"]
CMD ["--help"]
