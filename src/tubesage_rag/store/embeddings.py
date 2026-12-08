"""OpenAI embedding client with batching and cost estimate."""

from __future__ import annotations

from openai import OpenAI

from tubesage_rag.config import Settings, get_settings


class EmbeddingClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.openai_api_key:
            self._client = None
        else:
            kwargs: dict = {"api_key": self.settings.openai_api_key}
            if self.settings.openai_base_url:
                kwargs["base_url"] = self.settings.openai_base_url
            self._client = OpenAI(**kwargs)
        self.last_tokens = 0
        self.last_cost_usd = 0.0

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        if not texts:
            return []
        if self._client is None:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )

        vectors: list[list[float]] = []
        total_tokens = 0
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._client.embeddings.create(
                model=self.settings.openai_embedding_model,
                input=batch,
            )
            # Preserve input order
            ordered = sorted(resp.data, key=lambda d: d.index)
            vectors.extend([list(d.embedding) for d in ordered])
            total_tokens += getattr(resp.usage, "total_tokens", 0) or 0

        self.last_tokens = total_tokens
        self.last_cost_usd = (total_tokens / 1000.0) * self.settings.cost_per_1k_embed_tokens
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
