"""FastAPI entrypoint."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from tubesage_rag import __version__
from tubesage_rag.config import get_settings
from tubesage_rag.generation.pipeline import answer_question
from tubesage_rag.models import AskRequest, AskResponse
from tubesage_rag.store.db import VectorStore

app = FastAPI(
    title="TubeSage RAG",
    description="Grounded Q&A over YouTube transcripts with citations and evals.",
    version=__version__,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    chunk_count = None
    db_ok = False
    try:
        store = VectorStore(settings)
        chunk_count = store.count_chunks()
        db_ok = True
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "degraded",
            "version": __version__,
            "db_ok": False,
            "error": str(exc),
            "openai_key_set": bool(settings.openai_api_key),
        }
    return {
        "status": "ok",
        "version": __version__,
        "db_ok": db_ok,
        "chunks": chunk_count,
        "openai_key_set": bool(settings.openai_api_key),
    }


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not configured. See .env.example.",
        )
    try:
        return answer_question(
            body.question,
            channel=body.channel,
            top_k=body.top_k,
            retrieval_mode=body.retrieval_mode,
            enable_rerank=body.enable_rerank,
            chunk_strategy=body.chunk_strategy,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
