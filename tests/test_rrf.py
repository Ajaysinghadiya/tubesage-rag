from tubesage_rag.models import Chunk, RetrievedChunk
from tubesage_rag.retrieval.hybrid import reciprocal_rank_fusion


def _rc(cid: str, score: float, source: str) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=cid,
        video_id="vid",
        title="t",
        channel="c",
        start_sec=0,
        end_sec=1,
        text="hello",
        url="https://www.youtube.com/watch?v=vid",
        chunk_strategy="fixed",
    )
    return RetrievedChunk(chunk=chunk, score=score, source=source)


def test_rrf_prefers_consensus():
    dense = [_rc("a", 0.9, "dense"), _rc("b", 0.8, "dense"), _rc("c", 0.1, "dense")]
    bm25 = [_rc("b", 0.7, "bm25"), _rc("a", 0.6, "bm25"), _rc("d", 0.5, "bm25")]
    fused = reciprocal_rank_fusion([dense, bm25])
    assert fused[0].chunk.chunk_id in {"a", "b"}
    ids = [x.chunk.chunk_id for x in fused]
    assert ids.index("a") < ids.index("c")
