from tubesage_rag.ingestion.chunking import chunk_segments, count_tokens
from tubesage_rag.models import TranscriptSegment, VideoMeta


def _video() -> VideoMeta:
    return VideoMeta(
        video_id="kCc8FmEb1nY",
        title="Let's build GPT",
        channel="Andrej Karpathy",
        url="https://www.youtube.com/watch?v=kCc8FmEb1nY",
    )


def _segments() -> list[TranscriptSegment]:
    texts = [
        "Hello everyone. Today we build a GPT.",
        "We start with tokenization and next token prediction.",
        "Then we implement attention and the transformer block.",
        "Finally we train on a small dataset and sample text.",
    ] * 20
    segs = []
    t = 0.0
    for text in texts:
        segs.append(TranscriptSegment(text=text, start=t, duration=2.5))
        t += 2.5
    return segs


def test_fixed_chunks_have_metadata_and_tokens():
    chunks = chunk_segments(_video(), _segments(), strategy="fixed")
    assert chunks
    assert all(c.chunk_strategy == "fixed" for c in chunks)
    assert all(c.video_id == "kCc8FmEb1nY" for c in chunks)
    assert all("&t=" in c.timestamp_url() or "?t=" in c.timestamp_url() for c in chunks)
    assert all(c.token_count > 0 for c in chunks)


def test_semantic_chunks_exist():
    chunks = chunk_segments(_video(), _segments(), strategy="semantic")
    assert chunks
    assert all(c.chunk_strategy == "semantic" for c in chunks)


def test_count_tokens():
    assert count_tokens("hello world") > 0
