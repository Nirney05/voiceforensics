# One-command entry points. Profiles: toy (offline, procedural audio) | asvspoof2019 (needs the download).
PY ?= python
VF ?= vf
PIP_INDEX_ARGS ?= --extra-index-url https://download.pytorch.org/whl/cpu
API_PORT ?= 8000
API_URL ?= http://127.0.0.1:$(API_PORT)
TOY = -c configs/toy_smoke.yaml

.PHONY: install lock lint typecheck test test-fast leakage toy-data toy-manifest reproduce-toy reproduce \
        demo-models serve worker web web-build demo-e2e loadtest docker-up api-contract clean

install:            ## editable install with all extras
	$(PY) -m pip install $(PIP_INDEX_ARGS) -r requirements.lock -e ".[ssl,serve,dev]"

lock:               ## freeze exact versions used for the reported runs
	pip freeze --exclude-editable | grep -v "^-e" > requirements.lock

lint:
	ruff check src tests scripts

typecheck:
	mypy

test-fast:          ## unit tests (no training)
	pytest -m "not slow"

test:               ## everything, including tiny training runs and API contract tests
	pytest

toy-data:
	$(VF) $(TOY) toy-data --out data/raw/toy

toy-manifest: toy-data
	$(VF) $(TOY) build-manifest toy --root data/raw/toy --out data/manifests/toy.parquet
	$(VF) $(TOY) dedup data/manifests/toy.parquet --out data/manifests/toy.clusters.parquet
	$(VF) $(TOY) make-splits data/manifests/toy.parquet --clusters data/manifests/toy.clusters.parquet

leakage:            ## split + leakage checks (CI runs this on the toy corpus)
	$(VF) $(TOY) check-leakage --clusters data/manifests/toy.clusters.parquet

reproduce-toy:      ## full pipeline -> reports/results/toy/headline.md (about 30 min on 2 CPUs)
	$(VF) reproduce --profile toy

reproduce:          ## headline table on ASVspoof 2019 LA (download first; see data/README.md)
	$(VF) reproduce --profile asvspoof2019

demo-models:        ## train the small demo models used by the API (writes models/registry.yaml)
	$(VF) reproduce --profile toy --seeds 1

serve:
	VF_EMBEDDED_WORKER=1 $(VF) serve --port $(API_PORT)

worker:
	$(VF) worker

web:
	cd web && npm ci && VF_API_BASE=$(API_URL) npm run dev

web-build:
	cd web && npm ci && npm run typecheck && npm run lint && VF_API_BASE=$(API_URL) npm run build

api-contract:
	@schema=$$(mktemp); trap 'rm -f "$$schema"' EXIT; \
	$(PY) scripts/generate_openapi.py "$$schema" && web/node_modules/.bin/openapi-typescript "$$schema" -o web/lib/contract.ts

demo-e2e:           ## three sample clips through the running API
	test -f data/raw/toy/meta.csv || $(MAKE) toy-data
	$(PY) scripts/demo_e2e.py --api $(API_URL)

loadtest:
	$(PY) scripts/loadtest.py --api $(API_URL) --concurrency 8 --requests 32

docker-up:
	docker compose up --build

clean:
	rm -rf cache runs reports/results reports/locked vf_dev.db var
