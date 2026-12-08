"""Two chunking strategies: fixed-token window and semantic sentence window."""

from __future__ import annotations

import hashlib
import re

import tiktoken

from tubesage_rag.config import Settings, get_settings
from tubesage_rag.models import Chunk, TranscriptSegment, VideoMeta


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def _chunk_id(video_id: str, strategy: str, start: float, end: float, text: str) -> str:
    digest = hashlib.sha1(f"{video_id}|{strategy}|{start}|{end}|{text[:64]}".encode()).hexdigest()
    return digest[:16]


def _segments_to_timed_sentences(
    segments: list[TranscriptSegment],
) -> list[tuple[str, float, float]]:
    """Merge short transcript cues into sentence-ish units with time bounds."""
    pieces: list[tuple[str, float, float]] = []
    for seg in segments:
        pieces.append((seg.text, seg.start, seg.end))

    # Greedy: accumulate cues until sentence end punctuation or length cap.
    sentences: list[tuple[str, float, float]] = []
    buf_text: list[str] = []
    buf_start: float | None = None
    buf_end: float = 0.0
    for text, start, end in pieces:
        if buf_start is None:
            buf_start = start
        buf_text.append(text)
        buf_end = end
        candidate = " ".join(buf_text)
        if re.search(r"[.!?]$", text.strip()) or count_tokens(candidate) >= 80:
            sentences.append((candidate, buf_start, buf_end))
            buf_text = []
            buf_start = None
    if buf_text and buf_start is not None:
        sentences.append((" ".join(buf_text), buf_start, buf_end))
    if not sentences:
        # Fallback: each segment is a unit
        return [(s.text, s.start, s.end) for s in segments]
    return sentences


def fixed_token_chunks(
    video: VideoMeta,
    segments: list[TranscriptSegment],
    settings: Settings | None = None,
) -> list[Chunk]:
    settings = settings or get_settings()
    enc = tiktoken.get_encoding("cl100k_base")
    size = settings.fixed_chunk_tokens
    overlap = settings.fixed_chunk_overlap_tokens

    # Flatten cues into a token stream with time anchors per cue.
    cue_tokens: list[tuple[int, float, float, str]] = []
    for seg in segments:
        ids = enc.encode(seg.text)
        if not ids:
            continue
        # Attach whole cue timing to each token for simplicity.
        for tid in ids:
            cue_tokens.append((tid, seg.start, seg.end, seg.text))

    if not cue_tokens:
        return []

    chunks: list[Chunk] = []
    step = max(1, size - overlap)
    i = 0
    while i < len(cue_tokens):
        window = cue_tokens[i : i + size]
        token_ids = [t[0] for t in window]
        text = enc.decode(token_ids).strip()
        start_sec = window[0][1]
        end_sec = window[-1][2]
        if text:
            chunk = Chunk(
                chunk_id=_chunk_id(video.video_id, "fixed", start_sec, end_sec, text),
                video_id=video.video_id,
                title=video.title,
                channel=video.channel,
                start_sec=start_sec,
                end_sec=end_sec,
                text=text,
                url=video.url,
                chunk_strategy="fixed",
                token_count=len(token_ids),
            )
            chunks.append(chunk)
        if i + size >= len(cue_tokens):
            break
        i += step
    return chunks


def semantic_sentence_chunks(
    video: VideoMeta,
    segments: list[TranscriptSegment],
    settings: Settings | None = None,
) -> list[Chunk]:
    settings = settings or get_settings()
    sentences = _segments_to_timed_sentences(segments)
    win = settings.semantic_window_sentences
    overlap = settings.semantic_overlap_sentences
    step = max(1, win - overlap)

    chunks: list[Chunk] = []
    i = 0
    while i < len(sentences):
        window = sentences[i : i + win]
        text = " ".join(s[0] for s in window).strip()
        start_sec = window[0][1]
        end_sec = window[-1][2]
        if text:
            chunk = Chunk(
                chunk_id=_chunk_id(video.video_id, "semantic", start_sec, end_sec, text),
                video_id=video.video_id,
                title=video.title,
                channel=video.channel,
                start_sec=start_sec,
                end_sec=end_sec,
                text=text,
                url=video.url,
                chunk_strategy="semantic",
                token_count=count_tokens(text),
            )
            chunks.append(chunk)
        if i + win >= len(sentences):
            break
        i += step
    return chunks


def chunk_segments(
    video: VideoMeta,
    segments: list[TranscriptSegment],
    strategy: str = "fixed",
    settings: Settings | None = None,
) -> list[Chunk]:
    strategy = strategy.lower().strip()
    if strategy == "fixed":
        return fixed_token_chunks(video, segments, settings)
    if strategy == "semantic":
        return semantic_sentence_chunks(video, segments, settings)
    if strategy == "both":
        return fixed_token_chunks(video, segments, settings) + semantic_sentence_chunks(
            video, segments, settings
        )
    raise ValueError(f"Unknown chunk strategy: {strategy}")
