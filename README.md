# TubeSage RAG

Grounded Q&A over a YouTube transcript library — with **timestamp citations**, **hybrid retrieval + reranking**, **guardrails**, and a **real eval harness** (RAGAS + promptfoo).

Public MIT project by [Ajay Singhadiya](https://github.com/Ajaysinghadiya).

## One-line pitch

Ask questions across curated AI/startup YouTube videos and get answers that cite exact moments — then prove retrieval quality with measurable evals and CI gates.

## Architecture

```mermaid
flowchart LR
  subgraph Ingest
    YT[YouTube URLs] --> TR[Transcripts]
    TR --> CH[Chunkers: fixed + semantic]
    CH --> EMB[OpenAI embeddings]
  end
  subgraph Store
    EMB --> PG[(Postgres + pgvector + FTS)]
  end
  subgraph Ask
    Q[Question] --> GR[Guardrails]
    GR --> RET[Dense + BM25 + RRF]
    RET --> RR[Optional cross-encoder rerank]
    RR --> LLM[gpt-4o-mini structured JSON]
    LLM --> ANS[Answer + citations + confidence]
  end
  PG --> RET
  subgraph Evals
    GOLD[golden.jsonl] --> EV[make eval]
    EV --> MET[Recall@k / MRR / nDCG + RAGAS]
    MET --> OUT[evals/results/date.md]
  end
```

## Quickstart

### Prerequisites

- Python 3.11+ (Docker image uses 3.12)
- Docker Desktop (for Postgres/pgvector)
- `OPENAI_API_KEY`

### Setup

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY

python -m pip install -e ".[evals,dev]"
docker compose up -d db
python -m tubesage_rag.cli migrate
python -m tubesage_rag.cli ingest --videos data/videos.txt --strategy both
```

### Run API + UI

```bash
# terminal 1
python -m uvicorn tubesage_rag.api.main:app --reload --port 8000

# terminal 2
python -m streamlit run src/tubesage_rag/ui/streamlit_app.py
```

Or all services:

```bash
docker compose up --build
```

- API: `http://localhost:8000/docs` — `POST /ask`
- UI: `http://localhost:8501`

### Makefile targets

| Target | What it does |
|--------|----------------|
| `make install` | Editable install with evals + dev extras |
| `make migrate` | Create pgvector schema |
| `make ingest` | Fetch transcripts, chunk, embed, upsert |
| `make eval` | Run retrieval (+ generation) evals → `evals/results/` |
| `make test` | Unit tests |
| `make lint` | Ruff |
| `make up` / `make down` | docker compose |

Windows tip: if `make` is unavailable, run the equivalent `python -m ...` commands above.

## Corpus

Starter list: `data/videos.txt` (~40 public videos from **Andrej Karpathy**, **Y Combinator**, and **AI Explained**, plus a few 3Blue1Brown fundamentals).

Format:

```text
https://www.youtube.com/watch?v=VIDEO_ID | Title | Channel
```

Swap the corpus anytime → re-run migrate/ingest. Videos without captions are skipped.

## Retrieval & generation

- **Chunking:** fixed ~500-token windows (overlap) and semantic sentence windows (`CHUNK_STRATEGY`, ingest `--strategy both`).
- **Retrieval:** dense (pgvector) · BM25 (Postgres FTS) · hybrid RRF · optional local cross-encoder rerank (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Filters:** channel, chunk strategy.
- **Generation:** OpenAI `gpt-4o-mini` with Pydantic-validated JSON `{answer, citations, confidence, refused}`.
- **Guardrails:** injection detection on user + retrieved text, PII redaction, max cost/query, soft refuse on weak confidence.

## Evals

- Golden set: `evals/golden.jsonl` (answerable + ~10 unanswerable + ~5 injection cases).
- Metrics: Recall@k, MRR, nDCG@k per mode; refusal correctness; RAGAS faithfulness / answer relevancy when keyed; latency & cost.
- `python -m evals.run_eval` writes `evals/results/<date>.md` (+ `.json`).
- Promptfoo: `evals/promptfoo/promptfooconfig.yaml`.
- CI: lint + unit tests always; PR subset eval gate when `OPENAI_API_KEY` secret is present.

### CI thresholds (`evals/run_eval.py`)

| Gate | Value |
|------|-------|
| Faithfulness absolute floor | 0.60 |
| Recall@5 absolute floor | 0.40 |
| Max drop vs previous committed baseline | 0.05 |

Gates **fail only when a prior `evals/results/*.json` baseline exists** and metrics drop (or fall under floors). First run establishes the baseline — it does not invent README numbers.

## Results table (fill after a real run)

> Do **not** invent metrics. Paste from `evals/results/<date>.md` after `make eval`.

| Mode | Recall@5 | MRR | nDCG@5 | Faithfulness | p50 latency | $/query |
|------|----------|-----|--------|--------------|-------------|---------|
| dense | TODO | TODO | TODO | — | TODO | TODO |
| BM25 | TODO | TODO | TODO | — | TODO | TODO |
| hybrid | TODO | TODO | TODO | — | TODO | TODO |
| hybrid+rerank | TODO | TODO | TODO | TODO | TODO | TODO |

## What I learned / trade-offs

- **Chunking:** fixed windows are simple and eval-friendly; semantic windows can keep sentences intact but create variable sizes — keep both and compare on the golden set.
- **Reranker:** local cross-encoder avoids Cohere cost/latency variance; first call downloads weights and adds latency — toggle with `ENABLE_RERANK`.
- **Judge reliability:** RAGAS/LLM-as-judge needs a human agreement sample before trusting CI floors; starter harness records refusal correctness even when RAGAS is skipped.
- **Corpus reality:** not every listed URL has captions; ingest is resilient and continues on failure.

## Demo

TODO: add a short GIF or Loom walkthrough after first successful local ask.

## License

MIT © Ajay Singhadiya
