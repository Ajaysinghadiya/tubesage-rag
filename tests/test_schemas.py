import pytest
from pydantic import ValidationError

from tubesage_rag.generation.schemas import GroundedAnswer
from tubesage_rag.ingestion.transcript import extract_video_id


def test_grounded_answer_valid():
    ans = GroundedAnswer(
        answer="RAG retrieves docs then generates.",
        citations=[{"video_id": "abc", "start_sec": 12.0, "quote": "retrieval augmented"}],
        confidence=0.8,
        refused=False,
    )
    assert not ans.refused


def test_grounded_answer_confidence_bounds():
    with pytest.raises(ValidationError):
        GroundedAnswer(answer="x", confidence=1.5, refused=False)


def test_extract_video_id():
    assert extract_video_id("https://www.youtube.com/watch?v=kCc8FmEb1nY") == "kCc8FmEb1nY"
    assert extract_video_id("kCc8FmEb1nY") == "kCc8FmEb1nY"
