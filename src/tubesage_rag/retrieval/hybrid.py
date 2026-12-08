"""Dense + BM25 hybrid retrieval with reciprocal rank fusion."""

from __future__ import annotations

from tubesage_rag.config import Settings, get_settings
from tubesage_rag.models import RetrievedChunk
from tubesage_rag.retrieval.rerank import rerank_chunks
from tubesage_rag.store.db import VectorStore
from tubesage_rag.store.embeddings import EmbeddingClient


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = 60,
) -> list[RetrievedChunk]:
    """RRF: score(d) = sum 1 / (k + rank_i(d))."""
    scores: dict[str, float] = {}
    best: dict[str, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            cid = item.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            prev = best.get(cid)
            if prev is None or item.score > prev.score:
                best[cid] = item
    fused = [
        RetrievedChunk(chunk=best[cid].chunk, score=score, source="hybrid")
        for cid, score in scores.items()
    ]
    fused.sort(key=lambda x: x.score, reverse=True)
    return fused


def retrieve(
    query: str,
    *,
    mode: str | None = None,
    top_k: int | None = None,
    enable_rerank: bool | None = None,
    channel: str | None = None,
    chunk_strategy: str | None = None,
    settings: Settings | None = None,
    store: VectorStore | None = None,
    embedder: EmbeddingClient | None = None,
) -> list[RetrievedChunk]:
    settings = settings or get_settings()
    store = store or VectorStore(settings)
    embedder = embedder or EmbeddingClient(settings)
    mode = (mode or settings.retrieval_mode).lower()
    top_k = top_k or settings.top_k
    enable_rerank = settings.enable_rerank if enable_rerank is None else enable_rerank
    fetch_k = max(top_k * 3, top_k)

    dense: list[RetrievedChunk] = []
    sparse: list[RetrievedChunk] = []

    if mode in {"dense", "hybrid"}:
        qvec = embedder.embed_query(query)
        dense = store.dense_search(
            qvec, top_k=fetch_k, channel=channel, chunk_strategy=chunk_strategy
        )
    if mode in {"bm25", "hybrid"}:
        sparse = store.bm25_search(
            query, top_k=fetch_k, channel=channel, chunk_strategy=chunk_strategy
        )

    if mode == "dense":
        results = dense
    elif mode == "bm25":
        results = sparse
    else:
        results = reciprocal_rank_fusion([dense, sparse])

    results = results[:fetch_k]
    if enable_rerank and results:
        results = rerank_chunks(query, results, top_k=settings.rerank_top_k or top_k)
        for r in results:
            r.source = f"{mode}+rerank" if mode != "hybrid" else "hybrid+rerank"
    return results[:top_k]
