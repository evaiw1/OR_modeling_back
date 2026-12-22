"""extract 可选 RAG：检索 pilot 案例并生成 pattern card，默认关闭。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.cases import load_cases
from rag.embed import AlibabaEmbedder
from rag.pattern import build_pattern_card
from rag.retrieve import HybridRetriever
from rag.store import MilvusCaseStore

_BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def rag_enabled_default() -> bool:
    return _env_flag("RAG_ENABLED", False)


def _env_path(name: str, default: str) -> Path:
    raw = os.getenv(name, "").strip() or default
    path = Path(raw)
    return path if path.is_absolute() else _BACKEND_ROOT / path


def _top_k() -> int:
    raw = os.getenv("RAG_TOP_K", "1").strip()
    try:
        value = int(raw or "1")
    except ValueError:
        return 1
    return max(1, value)


def _min_vector_score() -> float:
    raw = os.getenv("RAG_MIN_VECTOR_SCORE", "0.6").strip()
    try:
        value = float(raw or "0.6")
    except ValueError:
        return 0.6
    return value


@dataclass(frozen=True)
class RagContext:
    enabled: bool
    card: str = ""
    case_ids: tuple[str, ...] = ()
    scores: tuple[float, ...] = ()
    fallback: bool = False
    error: str = ""
    top_vector_score: float | None = None
    min_vector_score: float = 0.0

    def as_trace(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "rag_cases": list(self.case_ids),
            "rag_scores": [round(score, 6) for score in self.scores],
            "rag_top_vector_score": (
                round(self.top_vector_score, 6)
                if self.top_vector_score is not None
                else None
            ),
            "rag_min_vector_score": round(self.min_vector_score, 6),
            "rag_fallback": self.fallback,
            "rag_error": self.error,
            "rag_injected": bool(self.card),
        }


def retrieve_context(question: str, *, enabled: bool | None = None) -> RagContext:
    """检索相似案例；失败时返回空 card，不阻断 extract。"""
    if enabled is None:
        enabled = rag_enabled_default()
    if not enabled:
        return RagContext(enabled=False)

    store: MilvusCaseStore | None = None
    try:
        cases_path = _env_path("RAG_CASES_PATH", "runs/rag/pilot_cases.jsonl")
        db_path = _env_path("RAG_DB_PATH", "runs/rag/pilot_cases.db")
        collection = os.getenv("RAG_COLLECTION", "pilot_or_cases").strip() or "pilot_or_cases"
        cases = load_cases(cases_path)
        embedder = AlibabaEmbedder()
        store = MilvusCaseStore(
            db_path,
            collection_name=collection,
            dimension=embedder.dimensions,
        )
        retriever = HybridRetriever(cases, store, embedder)
        results = retriever.search(question, k=_top_k())
        min_score = _min_vector_score()
        if not results:
            return RagContext(
                enabled=True,
                fallback=True,
                error="no similar case",
                min_vector_score=min_score,
            )
        top_vector_score = results[0].vector_score
        if top_vector_score is None or top_vector_score < min_score:
            return RagContext(
                enabled=True,
                case_ids=tuple(item.case.case_id for item in results),
                scores=tuple(item.rrf_score for item in results),
                fallback=True,
                error=f"top1 vector score {top_vector_score} below {min_score}",
                top_vector_score=top_vector_score,
                min_vector_score=min_score,
            )
        cards = [build_pattern_card(item.case) for item in results]
        payload: Any = cards[0] if len(cards) == 1 else cards
        card = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return RagContext(
            enabled=True,
            card=card,
            case_ids=tuple(item.case.case_id for item in results),
            scores=tuple(item.rrf_score for item in results),
            top_vector_score=top_vector_score,
            min_vector_score=min_score,
        )
    except Exception as exc:  # noqa: BLE001 - 外部检索失败时回退到固定 few-shot
        return RagContext(
            enabled=True,
            fallback=True,
            error=f"{type(exc).__name__}: 检索失败，已回退固定 few-shot",
        )
    finally:
        if store is not None:
            store.close()
