"""Structured generation schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CitationOut(BaseModel):
    video_id: str
    start_sec: float
    quote: str = Field(description="Short verbatim quote from the retrieved chunk")


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[CitationOut] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    refused: bool = False
