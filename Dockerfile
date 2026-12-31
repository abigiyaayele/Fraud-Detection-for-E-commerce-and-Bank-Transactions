FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "uv==0.9.*"

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src src
COPY configs configs
RUN uv sync --frozen --no-dev --no-editable \
    && useradd --create-home app && mkdir data models reports && chown app data models reports
USER app
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000
CMD ["fraud-detection", "serve", "--host", "0.0.0.0"]
