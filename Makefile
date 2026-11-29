.PHONY: setup lint typecheck imports test check eval-smoke clean

setup:
	uv sync --all-groups
	uv run pre-commit install

lint:
	uv run ruff format --check src tests
	uv run ruff check src tests

typecheck:
	uv run mypy

imports:
	uv run lint-imports

test:
	uv run pytest -m "not gpu and not network" --cov=triagelm --cov-report=term-missing:skip-covered

check: lint typecheck imports test

eval-smoke:
	uv run pytest tests -m "not gpu and not network" -k "eval_smoke or leakage" -q

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage
