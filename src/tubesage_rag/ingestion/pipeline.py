"""End-to-end ingest: fetch transcripts → chunk → embed → upsert."""

from __future__ import annotations

from rich.console import Console

from tubesage_rag.config import Settings, get_settings
from tubesage_rag.ingestion.chunking import chunk_segments
from tubesage_rag.ingestion.transcript import fetch_transcript, parse_videos_file
from tubesage_rag.store.db import VectorStore
from tubesage_rag.store.embeddings import EmbeddingClient

console = Console()


def ingest_videos(
    videos_path: str,
    strategy: str = "both",
    settings: Settings | None = None,
    store: VectorStore | None = None,
    embedder: EmbeddingClient | None = None,
) -> dict[str, int]:
    settings = settings or get_settings()
    store = store or VectorStore(settings)
    embedder = embedder or EmbeddingClient(settings)
    store.ensure_schema()

    videos = parse_videos_file(videos_path)
    stats = {"videos": 0, "chunks": 0, "failed": 0}

    for video in videos:
        try:
            console.print(
                f"[cyan]Fetching[/cyan] {video.video_id} ({video.channel}) — {video.title}"
            )
            segments = fetch_transcript(video.video_id)
            chunks = chunk_segments(video, segments, strategy=strategy, settings=settings)
            if not chunks:
                console.print(f"[yellow]No chunks for {video.video_id}[/yellow]")
                stats["failed"] += 1
                continue
            texts = [c.text for c in chunks]
            vectors = embedder.embed_texts(texts)
            store.upsert_video(video)
            store.upsert_chunks(chunks, vectors)
            stats["videos"] += 1
            stats["chunks"] += len(chunks)
            console.print(f"[green]OK[/green] {len(chunks)} chunks")
        except Exception as exc:  # noqa: BLE001 — keep ingest going
            stats["failed"] += 1
            console.print(f"[red]FAIL[/red] {video.video_id}: {exc}")

    return stats
