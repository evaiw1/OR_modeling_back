"""混合检索：元数据过滤 + BM25 关键词 + Milvus 向量，RRF 融合。"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from rag.cases import Case
from rag.embed import Embedder
from rag.store import VectorHit

RRF_K = 60
_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class VectorSearcher(Protocol):
    def search(
        self,
        vector: Sequence[float],
        limit: int = 5,
        filters: dict[str, str | bool] | None = None,
    ) -> list[VectorHit]:
        ...


@dataclass(frozen=True)
class RetrievedCase:
    case: Case
    rrf_score: float
    vector_score: float | None
    lexical_score: float
    vector_rank: int | None
    lexical_rank: int | None


def tokenize(text: str) -> list[str]:
    """中文用字符二元组，英文用单词；结果用于轻量 BM25。"""
    lowered = text.lower()
    words = _WORD_RE.findall(lowered)
    chars = _CJK_RE.findall(lowered)
    bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return words + bigrams


class BM25:
    """纯 Python BM25；不引入额外检索依赖。"""

    def __init__(
        self,
        tokenized_docs: Sequence[Sequence[str]],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.doc_counts = [Counter(doc) for doc in tokenized_docs]
        self.doc_lengths = [len(doc) for doc in tokenized_docs]
        self.avgdl = sum(self.doc_lengths) / len(tokenized_docs) if tokenized_docs else 0.0
        self.df: Counter[str] = Counter()
        for doc in tokenized_docs:
            self.df.update(set(doc))
        total = len(tokenized_docs)
        self.idf = {
            term: math.log(1 + (total - count + 0.5) / (count + 0.5))
            for term, count in self.df.items()
        }

    def scores(self, query_tokens: Sequence[str]) -> list[float]:
        if not self.doc_counts:
            return []
        result: list[float] = []
        for counts, length in zip(self.doc_counts, self.doc_lengths):
            score = 0.0
            for token in query_tokens:
                tf = counts.get(token, 0)
                if tf == 0:
                    continue
                norm = length / self.avgdl if self.avgdl else 0.0
                denom = tf + self.k1 * (1 - self.b + self.b * norm)
                score += self.idf.get(token, 0.0) * tf * (self.k1 + 1) / denom
            result.append(score)
        return result


class HybridRetriever:
    """向量召回 + BM25 召回 + 元数据过滤，按 RRF 融合排名。"""

    def __init__(
        self,
        cases: Sequence[Case],
        store: VectorSearcher,
        embedder: Embedder,
        vector_candidates: int = 20,
    ) -> None:
        self.cases = list(cases)
        self.store = store
        self.embedder = embedder
        self.vector_candidates = max(1, vector_candidates)
        self._by_id = {case.case_id: case for case in self.cases}
        self._tokens = {
            case.case_id: tokenize(" ".join([case.question, *case.topics]))
            for case in self.cases
        }

    def search(
        self,
        question: str,
        k: int = 3,
        filters: dict[str, str | bool] | None = None,
    ) -> list[RetrievedCase]:
        if k < 1:
            raise ValueError("k 必须大于 0")
        filtered = [case for case in self.cases if case.matches(filters)]
        if not filtered:
            return []
        query_vector = self.embedder.embed([question])
        if len(query_vector) != 1:
            raise ValueError("embedder 必须为 1 条查询返回 1 个向量")
        candidate_limit = min(
            len(filtered), max(self.vector_candidates, k * 5)
        )
        vector_hits = self.store.search(
            query_vector[0], limit=candidate_limit, filters=filters
        )
        vector_by_id: dict[str, VectorHit] = {}
        vector_ranks: dict[str, int] = {}
        filtered_ids = {case.case_id for case in filtered}
        for hit in vector_hits:
            if hit.case_id not in filtered_ids:
                continue
            if hit.case_id in vector_ranks:
                continue
            vector_by_id[hit.case_id] = hit
            vector_ranks[hit.case_id] = len(vector_ranks) + 1

        bm25 = BM25([self._tokens[case.case_id] for case in filtered])
        lexical_scores = bm25.scores(tokenize(question))
        lexical_order = sorted(
            range(len(filtered)),
            key=lambda index: (-lexical_scores[index], filtered[index].case_id),
        )
        lexical_ranks: dict[str, int] = {}
        lexical_by_id: dict[str, float] = {}
        for index in lexical_order:
            score = lexical_scores[index]
            if score <= 0:
                continue
            case_id = filtered[index].case_id
            lexical_by_id[case_id] = score
            lexical_ranks[case_id] = len(lexical_ranks) + 1
            if len(lexical_ranks) >= candidate_limit:
                break

        fused: list[RetrievedCase] = []
        for case_id in set(vector_ranks) | set(lexical_ranks):
            case = self._by_id[case_id]
            vector_rank = vector_ranks.get(case_id)
            lexical_rank = lexical_ranks.get(case_id)
            score = 0.0
            if vector_rank is not None:
                score += 1 / (RRF_K + vector_rank)
            if lexical_rank is not None:
                score += 1 / (RRF_K + lexical_rank)
            vector_score = vector_by_id[case_id].score if case_id in vector_by_id else None
            fused.append(
                RetrievedCase(
                    case=case,
                    rrf_score=score,
                    vector_score=vector_score,
                    lexical_score=lexical_by_id.get(case_id, 0.0),
                    vector_rank=vector_rank,
                    lexical_rank=lexical_rank,
                )
            )
        fused.sort(
            key=lambda item: (
                -item.rrf_score,
                -(item.vector_score if item.vector_score is not None else -1.0),
                item.case.case_id,
            )
        )
        return fused[:k]
