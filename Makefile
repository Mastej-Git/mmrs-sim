run:
	uv run python3.13 ./main.py

build:
ruff_check:
	uv run ruff check .

ruff_fix:
	uv run ruff check --fix .

benchmark:
	uv run python3.13 ./benchmark.py --compare benchmark_results/baseline.json

.PHONY: run ruff_check ruff_fix benchmark