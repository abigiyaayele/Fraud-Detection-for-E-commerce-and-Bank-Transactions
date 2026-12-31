.PHONY: setup data train serve lint test pipeline

setup:
	uv sync --frozen

data:
	uv run --frozen fraud-detection download

train:
	uv run --frozen fraud-detection train

pipeline: data train

serve:
	uv run --frozen fraud-detection serve

lint:
	uv run --frozen ruff check .
	uv run --frozen ruff format --check .
	uv run --frozen mypy src

test:
	uv run --frozen pytest --cov=fraud_detection
