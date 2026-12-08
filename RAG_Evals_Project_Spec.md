# Project spec: `tubesage-rag` — RAG over YouTube transcripts, with a real eval harness

**Owner:** Ajay Singhadiya (github.com/Ajaysinghadiya) · **Public repo, MIT license** · **Target: 7–10 days**

## Why this project (job-market gaps it closes)
In the 8 Dec 2026 job research, most rejections for AI engineering roles came from missing these must-haves:
RAG, vector databases, embeddings, hybrid search/reranking, LLM evaluation (evals), structured outputs, guardrails / prompt-injection defence, CI for AI systems.
This project should give real, demonstrable evidence for each. It builds on Gistly (YouTube summaries), so it's a natural story: "I added grounded Q&A + evals to my own product's domain."

## What it does
Ask questions across a library of YouTube videos and get answers **with citations to exact video timestamps**, plus a measurable eval suite showing how good retrieval and answers are.

## Instructions for Claude Code (paste this section)
Build a public Python repo `tubesage-rag` with:

### 1. Ingestion
- Input: a list of YouTube URLs (start with 30–50 videos from 2–3 AI/productivity channels).
- Fetch transcripts (`youtube-transcript-api`), keep start timestamps.
- Chunking: try 2 strategies (fixed ~500 tokens with overlap vs. semantic/sentence-window); keep both configurable.
- Metadata per chunk: video_id, title, channel, start_sec, end_sec, url with `&t=`.

### 2. Vector store + retrieval
- **Postgres + pgvector** (primary; run via docker-compose). Optional adapter for Qdrant.
- Embeddings: OpenAI `text-embedding-3-small` (configurable; allow a local sentence-transformers model).
- Retrieval modes: dense, BM25 (Postgres full-text), and **hybrid** (reciprocal rank fusion).
- **Reranker** step (Cohere rerank or a cross-encoder like `bge-reranker`), toggleable.
- Metadata filters (channel, date).

### 3. Generation
- LLM via a provider-agnostic wrapper (Claude, OpenAI, Gemini, OpenRouter).
- **Structured outputs:** answer returned as a Pydantic model `{answer, citations:[{video_id,start_sec,quote}], confidence, refused}`, validated; retry on schema failure.
- Answers must cite chunks; refuse ("not in the library") when retrieval is weak.
- **Guardrails:** prompt-injection check on retrieved text and user input (e.g. transcript says "ignore previous instructions"), PII redaction, max-cost per query.

### 4. Eval harness (the most important part)
- **Golden dataset:** 60–100 hand-checked Q&A pairs in `evals/golden.jsonl` (question, expected answer, gold video_id + timestamp range). Include ~10 unanswerable questions and ~5 injection test cases.
- Retrieval metrics: **Recall@k, MRR, nDCG@k** per retrieval mode (dense / BM25 / hybrid / hybrid+rerank) and per chunking strategy.
- Answer metrics: **faithfulness / groundedness, answer relevancy, citation accuracy, refusal correctness** using RAGAS or DeepEval, plus an LLM-as-judge with a written rubric. Report judge-vs-human agreement on a 20-item sample.
- Ops metrics: p50/p95 latency and cost per query.
- `make eval` prints a comparison table and writes `evals/results/<date>.md`.
- Use **promptfoo** (or DeepEval) for regression tests on the prompt.

### 5. CI
- GitHub Actions: lint + unit tests on every push; a small eval subset (10 items) on PRs that **fails if faithfulness or Recall@5 drops** below a set threshold.

### 6. Interface
- FastAPI endpoint `POST /ask` and a minimal Streamlit or Next.js page showing answers with clickable timestamp citations.
- Dockerfile + docker-compose (api + postgres/pgvector). One-command run.

### 7. README (recruiters read this)
- One-line pitch, architecture diagram (Mermaid), quickstart.
- **Results table with real numbers from actual eval runs** (never invented): e.g. Recall@5 dense vs hybrid vs hybrid+rerank, faithfulness, latency, cost.
- "What I learned / trade-offs" section (chunking choice, reranker cost vs gain, judge reliability).
- Short demo GIF or Loom link.

## Rules
- All metrics in the README must come from real runs committed in `evals/results/`.
- Small, meaningful commits over the build (not one giant commit).
- No API keys in the repo; use `.env.example`.

## When it's done, send Ronin (job bot)
Repo URL, the final eval results table, stack actually used, and the date. These get added to `master_resume.md` and `candidate_profile.md` as a new project, and unlock keywords like RAG, pgvector, hybrid search, reranking, RAGAS/DeepEval, promptfoo, structured outputs, guardrails, LLM evals, CI for AI.

## Resume bullet template (fill only with real numbers)
- Built TubeSage, a RAG system over YouTube transcripts (pgvector, hybrid BM25+dense retrieval, reranking) with timestamped citations; hybrid+rerank improved Recall@5 from __% to __% on a 80-question golden set.
- Built an LLM eval harness (RAGAS/DeepEval, LLM-as-judge with __% human agreement) and a CI gate that blocks merges when faithfulness drops below __.
