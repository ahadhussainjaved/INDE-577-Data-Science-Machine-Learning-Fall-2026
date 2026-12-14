FROM python:3.12.14-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.12.6 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE .python-version ./
COPY src ./src
COPY configs ./configs
COPY docs/final_evaluation_receipt.json docs/final_metrics.json docs/final_metrics.csv docs/final_diagnostics.json ./docs/
COPY scripts/download_concrete.py ./scripts/download_concrete.py
RUN uv sync --locked --no-dev --python /usr/local/bin/python3.12
RUN .venv/bin/python scripts/download_concrete.py
RUN .venv/bin/dsm-project train-product --output artifacts/concrete-strength --final-report docs/final_evaluation_receipt.json

EXPOSE 8000
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
CMD ["/app/.venv/bin/python", "-m", "dsm_project.cli", "serve-product", "--artifact", "artifacts/concrete-strength", "--host", "0.0.0.0", "--port", "8000"]
