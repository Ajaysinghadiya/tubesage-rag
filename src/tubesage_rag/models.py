"""Shared domain models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TranscriptSegment(BaseModel):
    text: str
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + self.duration


class VideoMeta(BaseModel):
    video_id: str
    title: str = ""
    channel: str = ""
    url: str
    published_at: str | None = None


class Chunk(BaseModel):
    chunk_id: str
    video_id: str
    title: str
    channel: str
    start_sec: float
    end_sec: float
    text: str
    url: str
    chunk_strategy: str
    token_count: int = 0

    def timestamp_url(self) -> str:
        t = max(0, int(self.start_sec))
        base = self.url.split("&t=")[0].split("?t=")[0]
        sep = "&" if "?" in base else "?"
        return f"{base}{sep}t={t}s"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    source: str = "hybrid"


class Citation(BaseModel):
    video_id: str
    start_sec: float
    quote: str
    url: str | None = None
    title: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    channel: str | None = None
    top_k: int | None = None
    retrieval_mode: str | None = None
    enable_rerank: bool | None = None
    chunk_strategy: str | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    refused: bool = False
    retrieval_mode: str = "hybrid"
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    guardrail_flags: list[str] = Field(default_factory=list)
