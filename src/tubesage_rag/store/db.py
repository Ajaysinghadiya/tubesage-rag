"""Postgres + pgvector store with FTS for BM25-ish ranking."""

from __future__ import annotations

from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from tubesage_rag.config import Settings, get_settings
from tubesage_rag.models import Chunk, RetrievedChunk, VideoMeta

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    channel TEXT NOT NULL,
    url TEXT NOT NULL,
    published_at TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    channel TEXT NOT NULL,
    start_sec DOUBLE PRECISION NOT NULL,
    end_sec DOUBLE PRECISION NOT NULL,
    text TEXT NOT NULL,
    url TEXT NOT NULL,
    chunk_strategy TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    embedding vector(1536),
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(text, ''))) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_channel_idx ON chunks (channel);
CREATE INDEX IF NOT EXISTS chunks_strategy_idx ON chunks (chunk_strategy);
CREATE INDEX IF NOT EXISTS chunks_video_idx ON chunks (video_id);
"""


class VectorStore:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.settings.database_url, row_factory=dict_row)
        register_vector(conn)
        return conn

    def ensure_schema(self) -> None:
        with self.connect() as conn:
            conn.execute(SCHEMA_SQL)
            conn.commit()

    def upsert_video(self, video: VideoMeta) -> None:
        sql = """
        INSERT INTO videos (video_id, title, channel, url, published_at)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (video_id) DO UPDATE SET
            title = EXCLUDED.title,
            channel = EXCLUDED.channel,
            url = EXCLUDED.url,
            published_at = EXCLUDED.published_at
        """
        with self.connect() as conn:
            conn.execute(
                sql,
                (video.video_id, video.title, video.channel, video.url, video.published_at),
            )
            conn.commit()

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        sql = """
        INSERT INTO chunks (
            chunk_id, video_id, title, channel, start_sec, end_sec,
            text, url, chunk_strategy, token_count, embedding
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON CONFLICT (chunk_id) DO UPDATE SET
            text = EXCLUDED.text,
            embedding = EXCLUDED.embedding,
            token_count = EXCLUDED.token_count
        """
        with self.connect() as conn:
            for chunk, emb in zip(chunks, embeddings, strict=True):
                conn.execute(
                    sql,
                    (
                        chunk.chunk_id,
                        chunk.video_id,
                        chunk.title,
                        chunk.channel,
                        chunk.start_sec,
                        chunk.end_sec,
                        chunk.text,
                        chunk.url,
                        chunk.chunk_strategy,
                        chunk.token_count,
                        emb,
                    ),
                )
            conn.commit()

    def _row_to_chunk(self, row: dict[str, Any]) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            video_id=row["video_id"],
            title=row["title"],
            channel=row["channel"],
            start_sec=float(row["start_sec"]),
            end_sec=float(row["end_sec"]),
            text=row["text"],
            url=row["url"],
            chunk_strategy=row["chunk_strategy"],
            token_count=int(row.get("token_count") or 0),
        )

    def dense_search(
        self,
        query_embedding: list[float],
        top_k: int = 8,
        channel: str | None = None,
        chunk_strategy: str | None = None,
    ) -> list[RetrievedChunk]:
        filters = ["embedding IS NOT NULL"]
        filter_params: list[Any] = []
        if channel:
            filters.append("channel = %s")
            filter_params.append(channel)
        if chunk_strategy:
            filters.append("chunk_strategy = %s")
            filter_params.append(chunk_strategy)
        where = " AND ".join(filters)
        sql = f"""
        SELECT *, 1 - (embedding <=> %s::vector) AS score
        FROM chunks
        WHERE {where}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """
        params: list[Any] = [query_embedding, *filter_params, query_embedding, top_k]
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            RetrievedChunk(chunk=self._row_to_chunk(r), score=float(r["score"]), source="dense")
            for r in rows
        ]

    def bm25_search(
        self,
        query: str,
        top_k: int = 8,
        channel: str | None = None,
        chunk_strategy: str | None = None,
    ) -> list[RetrievedChunk]:
        filters = ["tsv @@ plainto_tsquery('english', %s)"]
        filter_params: list[Any] = [query]
        if channel:
            filters.append("channel = %s")
            filter_params.append(channel)
        if chunk_strategy:
            filters.append("chunk_strategy = %s")
            filter_params.append(chunk_strategy)
        where = " AND ".join(filters)
        sql = f"""
        SELECT *, ts_rank_cd(tsv, plainto_tsquery('english', %s)) AS score
        FROM chunks
        WHERE {where}
        ORDER BY score DESC
        LIMIT %s
        """
        # rank query, then WHERE/filter params (first filter is also query), then limit
        params: list[Any] = [query, *filter_params, top_k]
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            RetrievedChunk(
                chunk=self._row_to_chunk(r), score=float(r["score"] or 0.0), source="bm25"
            )
            for r in rows
        ]

    def count_chunks(self, chunk_strategy: str | None = None) -> int:
        if chunk_strategy:
            sql = "SELECT COUNT(*) AS n FROM chunks WHERE chunk_strategy = %s"
            with self.connect() as conn:
                row = conn.execute(sql, (chunk_strategy,)).fetchone()
        else:
            with self.connect() as conn:
                row = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"] if row else 0)
