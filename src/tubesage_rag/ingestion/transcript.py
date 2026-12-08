"""YouTube transcript fetching."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

from tubesage_rag.models import TranscriptSegment, VideoMeta

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(url_or_id: str) -> str:
    value = url_or_id.strip()
    if _YT_ID_RE.match(value):
        return value

    parsed = urlparse(value)
    if parsed.netloc in {"youtu.be"}:
        vid = parsed.path.lstrip("/").split("/")[0]
        if _YT_ID_RE.match(vid):
            return vid
    if "youtube.com" in parsed.netloc or "youtube-nocookie.com" in parsed.netloc:
        qs = parse_qs(parsed.query)
        if "v" in qs and _YT_ID_RE.match(qs["v"][0]):
            return qs["v"][0]
        parts = [p for p in parsed.path.split("/") if p]
        if parts and parts[0] in {"embed", "shorts", "live"} and len(parts) > 1:
            if _YT_ID_RE.match(parts[1]):
                return parts[1]
    raise ValueError(f"Could not parse YouTube video id from: {url_or_id}")


def canonical_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def parse_videos_file(path: str) -> list[VideoMeta]:
    """Parse data/videos.txt lines: url | title | channel (title/channel optional)."""
    videos: list[VideoMeta] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            url_or_id = parts[0]
            video_id = extract_video_id(url_or_id)
            title = parts[1] if len(parts) > 1 else ""
            channel = parts[2] if len(parts) > 2 else ""
            videos.append(
                VideoMeta(
                    video_id=video_id,
                    title=title or video_id,
                    channel=channel or "unknown",
                    url=canonical_url(video_id),
                )
            )
    return videos


def fetch_transcript(video_id: str, languages: list[str] | None = None) -> list[TranscriptSegment]:
    languages = languages or ["en", "en-US", "en-GB"]
    try:
        # youtube-transcript-api >=1.0 uses instance API; fall back for older.
        try:
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id, languages=languages)
            rows = fetched.to_raw_data() if hasattr(fetched, "to_raw_data") else list(fetched)
        except TypeError:
            rows = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
        except AttributeError:
            rows = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as exc:
        raise RuntimeError(f"Transcript unavailable for {video_id}: {exc}") from exc

    segments: list[TranscriptSegment] = []
    for row in rows:
        if isinstance(row, dict):
            text = row.get("text", "")
            start = float(row.get("start", 0.0))
            duration = float(row.get("duration", 0.0))
        else:
            text = getattr(row, "text", "")
            start = float(getattr(row, "start", 0.0))
            duration = float(getattr(row, "duration", 0.0))
        text = (text or "").replace("\n", " ").strip()
        if text:
            segments.append(TranscriptSegment(text=text, start=start, duration=duration))
    if not segments:
        raise RuntimeError(f"Empty transcript for {video_id}")
    return segments
