.PHONY: install lint test eval ingest serve-api serve-ui up down migrate bootstrap

PYTHON ?= python
PIP ?= $(PYTHON) -m pip

install:
	$(PIP) install -e ".[evals,dev]"

lint:
	$(PYTHON) -m ruff check src tests evals
	$(PYTHON) -m ruff format --check src tests evals

format:
	$(PYTHON) -m ruff format src tests evals

test:
	$(PYTHON) -m pytest -q

migrate:
	$(PYTHON) -m tubesage_rag.cli migrate

ingest:
	$(PYTHON) -m tubesage_rag.cli ingest --videos data/videos.txt

eval:
	$(PYTHON) -m evals.run_eval

serve-api:
	$(PYTHON) -m uvicorn tubesage_rag.api.main:app --host 0.0.0.0 --port 8000 --reload

serve-ui:
	$(PYTHON) -m streamlit run src/tubesage_rag/ui/streamlit_app.py --server.port 8501

up:
	docker compose up --build -d

down:
	docker compose down

bootstrap: install migrate ingest
	@echo "Bootstrap complete. Run: make serve-api && make serve-ui"
