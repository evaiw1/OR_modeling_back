"""RAG embedding：阿里云百炼 OpenAI 兼容接口。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "text-embedding-v4"
DEFAULT_DIMENSION = 1024
BATCH_SIZE = 10
_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


class EmbeddingError(RuntimeError):
    """embedding 调用失败。"""


class Embedder(Protocol):
    """可注入的 embedding 接口。"""

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


class AlibabaEmbedder:
    """调用阿里云 text-embedding-v4。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        load_dotenv(_ENV_PATH, override=False)
        key = api_key or os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not key:
            raise EmbeddingError("缺少 DASHSCOPE_API_KEY，请在 backend/.env 中配置")
        self.model: str = model or os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_MODEL
        self.dimensions: int = dimensions or _int_env("EMBEDDING_DIM", DEFAULT_DIMENSION)
        self.base_url: str = (
            base_url or os.getenv("DASHSCOPE_BASE_URL", "").strip() or DEFAULT_BASE_URL
        )
        self._client = OpenAI(api_key=key, base_url=self.base_url)
        self.total_tokens: int = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            try:
                response = self._client.embeddings.create(
                    model=self.model,
                    input=batch,
                    dimensions=self.dimensions,
                    encoding_format="float",
                )
            except Exception as exc:
                raise EmbeddingError(
                    f"embedding 调用失败：{type(exc).__name__}"
                ) from exc
            items = sorted(response.data, key=lambda item: item.index)
            usage = getattr(response, "usage", None)
            self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
            if len(items) != len(batch):
                raise EmbeddingError(
                    f"embedding 返回条数不符：期望 {len(batch)}，实际 {len(items)}"
                )
            batch_vectors = [list(item.embedding) for item in items]
            if any(len(vector) != self.dimensions for vector in batch_vectors):
                raise EmbeddingError(
                    f"embedding 维度不符：期望 {self.dimensions}"
                )
            vectors.extend(batch_vectors)
        return vectors
