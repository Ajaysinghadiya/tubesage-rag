"""CLI: migrate, ingest, ask."""

from __future__ import annotations

import json

import typer
from rich.console import Console

from tubesage_rag.config import get_settings
from tubesage_rag.generation.pipeline import answer_question
from tubesage_rag.ingestion.pipeline import ingest_videos
from tubesage_rag.store.db import VectorStore

app = typer.Typer(help="TubeSage RAG CLI", no_args_is_help=True)
console = Console()


@app.command()
def migrate() -> None:
    """Create Postgres / pgvector schema."""
    store = VectorStore(get_settings())
    store.ensure_schema()
    console.print("[green]Schema ready.[/green]")


@app.command()
def ingest(
    videos: str = typer.Option("data/videos.txt", help="Path to videos list"),
    strategy: str = typer.Option("both", help="fixed | semantic | both"),
) -> None:
    """Fetch transcripts, chunk, embed, and upsert."""
    stats = ingest_videos(videos, strategy=strategy)
    console.print(stats)


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask"),
    mode: str | None = typer.Option(None, help="dense | bm25 | hybrid"),
    channel: str | None = typer.Option(None),
) -> None:
    """Ask a question from the CLI."""
    result = answer_question(question, retrieval_mode=mode, channel=channel)
    console.print_json(json.dumps(result.model_dump()))


if __name__ == "__main__":
    app()
