PY ?= .venv/bin/python
TIMESTEPS ?= 1500000
EVAL_EPISODES ?= 2000

.PHONY: help install gate test phase1 phase2 assets clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:  ## Create venv and install dependencies
	python3.12 -m venv .venv && $(PY) -m pip install -r requirements.txt

gate:  ## AC <-> simulator consistency check (correctness gate)
	$(PY) -m eval.consistency_check

test:  ## Run the full test suite
	$(PY) -m pytest -q

phase1:  ## Train + evaluate the frontier in the clean regime (RL recovers AC)
	$(PY) -m run_experiment --phase 1 --timesteps $(TIMESTEPS) --eval-episodes $(EVAL_EPISODES)

phase2:  ## Train + evaluate the frontier with the imbalance signal (RL beats AC)
	$(PY) -m run_experiment --phase 2 --timesteps $(TIMESTEPS) --eval-episodes $(EVAL_EPISODES)

assets:  ## Regenerate the README figures from saved results
	$(PY) -m scripts.build_assets

clean:  ## Remove caches and generated logs
	find . -type d -name __pycache__ -prune -exec rm -rf {} + ; \
	find . -type d -name .pytest_cache -prune -exec rm -rf {} + ; \
	rm -f results/*.log
