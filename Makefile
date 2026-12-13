run:
	uv run python3.13 ./main.py

build:
ruff_check:
	uv run ruff check .

ruff_fix:
	uv run ruff check --fix .

benchmark:
	uv run python3.13 ./benchmark.py --compare benchmark_results/baseline.json

test:
	uv run python3.13 -m unittest discover -s tests -t .

scenarios:
	uv run python3.13 -m scenarios.build

.PHONY: run ruff_check ruff_fix benchmark test scenarios