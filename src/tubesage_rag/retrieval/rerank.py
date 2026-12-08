"""Local cross-encoder reranker (sentence-transformers)."""

from __future__ import annotations

from functools import lru_cache

from tubesage_rag.config import Settings, get_settings
from tubesage_rag.models import RetrievedChunk


@lru_cache(maxsize=1)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank_chunks(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 5,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    if not chunks:
        return []
    settings = settings or get_settings()
    try:
        model = _load_cross_encoder(settings.reranker_model)
        pairs = [(query, item.chunk.text) for item in chunks]
        scores = model.predict(pairs)
        rescored = [
            RetrievedChunk(chunk=item.chunk, score=float(score), source="rerank")
            for item, score in zip(chunks, scores, strict=True)
        ]
        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored[:top_k]
    except Exception:
        # If model download / torch fails, keep original ranking.
        return chunks[:top_k]
