"""Milvus Lite 案例向量存储：写入、标量过滤与向量检索。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pymilvus import DataType, MilvusClient

from rag.cases import Case

_ALLOWED_FILTER_FIELDS = frozenset(
    {
        "problem_kind",
        "model_class",
        "schema_version",
        "source",
        "stochastic",
        "nonlinear",
        "time_indexed",
        "binary_vars",
    }
)


class VectorStoreError(RuntimeError):
    """Milvus 写入或查询失败。"""


@dataclass(frozen=True)
class VectorHit:
    case_id: str
    score: float
    problem_kind: str
    model_class: str


def _filter_expression(filters: dict[str, str | bool] | None) -> str:
    if not filters:
        return ""
    parts: list[str] = []
    for key, value in filters.items():
        if key not in _ALLOWED_FILTER_FIELDS:
            raise VectorStoreError(f"不支持的 Milvus 过滤字段：{key}")
        if isinstance(value, bool):
            parts.append(f"{key} == {'true' if value else 'false'}")
        else:
            parts.append(f"{key} == {json.dumps(str(value), ensure_ascii=False)}")
    return " and ".join(parts)


class MilvusCaseStore:
    """本地 Milvus Lite 存储；构造时确保 collection 存在。"""

    def __init__(
        self,
        path: Path,
        collection_name: str = "or_cases",
        dimension: int = 1024,
    ) -> None:
        self.path = path
        self.collection_name = collection_name
        self.dimension = dimension
        path.parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(str(path))
        self._ensure_collection()
        self._load_collection()

    def _ensure_collection(self) -> None:
        if self.client.has_collection(self.collection_name):
            return
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(
            field_name="case_id",
            datatype=DataType.VARCHAR,
            is_primary=True,
            max_length=64,
        )
        schema.add_field(
            field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=self.dimension
        )
        schema.add_field(
            field_name="question", datatype=DataType.VARCHAR, max_length=4096
        )
        schema.add_field(
            field_name="problem_kind", datatype=DataType.VARCHAR, max_length=32
        )
        schema.add_field(
            field_name="model_class", datatype=DataType.VARCHAR, max_length=32
        )
        schema.add_field(field_name="stochastic", datatype=DataType.BOOL)
        schema.add_field(field_name="nonlinear", datatype=DataType.BOOL)
        schema.add_field(field_name="time_indexed", datatype=DataType.BOOL)
        schema.add_field(field_name="binary_vars", datatype=DataType.BOOL)
        schema.add_field(
            field_name="schema_version", datatype=DataType.VARCHAR, max_length=32
        )
        schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=64)
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="vector", index_type="AUTOINDEX", metric_type="COSINE"
        )
        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"创建 Milvus collection 失败：{type(exc).__name__}"
            ) from exc

    def _load_collection(self) -> None:
        """重新打开 Lite 数据库时 collection 可能是 released，查询前必须加载。"""
        try:
            self.client.load_collection(collection_name=self.collection_name)
        except Exception as exc:
            raise VectorStoreError(
                f"加载 Milvus collection 失败：{type(exc).__name__}"
            ) from exc

    def upsert(self, cases: Sequence[Case], vectors: Sequence[Sequence[float]]) -> None:
        if len(cases) != len(vectors):
            raise VectorStoreError("案例数量与向量数量不一致")
        if not cases:
            return
        rows: list[dict[str, Any]] = []
        for case, vector in zip(cases, vectors):
            if len(vector) != self.dimension:
                raise VectorStoreError(
                    f"案例 {case.case_id} 向量维度 {len(vector)} 与集合维度 {self.dimension} 不一致"
                )
            structure = case.structure
            rows.append(
                {
                    "case_id": case.case_id,
                    "vector": list(vector),
                    "question": case.question[:4096],
                    "problem_kind": case.problem_kind,
                    "model_class": case.model_class,
                    "stochastic": bool(structure.get("stochastic", False)),
                    "nonlinear": bool(structure.get("nonlinear", False)),
                    "time_indexed": bool(structure.get("time_indexed", False)),
                    "binary_vars": bool(structure.get("binary_vars", False)),
                    "schema_version": case.schema_version,
                    "source": case.source,
                }
            )
        try:
            self.client.upsert(collection_name=self.collection_name, data=rows)
            self.client.flush(collection_name=self.collection_name)
        except Exception as exc:
            raise VectorStoreError(
                f"写入 Milvus 失败：{type(exc).__name__}"
            ) from exc

    def search(
        self,
        vector: Sequence[float],
        limit: int = 5,
        filters: dict[str, str | bool] | None = None,
    ) -> list[VectorHit]:
        if len(vector) != self.dimension:
            raise VectorStoreError(
                f"查询向量维度 {len(vector)} 与集合维度 {self.dimension} 不一致"
            )
        if limit < 1:
            raise VectorStoreError("limit 必须大于 0")
        expression = _filter_expression(filters)
        kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "data": [list(vector)],
            "limit": limit,
            "output_fields": ["case_id", "problem_kind", "model_class"],
        }
        if expression:
            kwargs["filter"] = expression
        try:
            results = self.client.search(**kwargs)
        except Exception as exc:
            raise VectorStoreError(
                f"检索 Milvus 失败：{type(exc).__name__}"
            ) from exc
        if not results:
            return []
        hits: list[VectorHit] = []
        for hit in results[0]:
            entity = hit.get("entity") or {}
            hits.append(
                VectorHit(
                    case_id=str(entity.get("case_id", "")),
                    score=float(hit.get("distance", 0.0)),
                    problem_kind=str(entity.get("problem_kind", "")),
                    model_class=str(entity.get("model_class", "")),
                )
            )
        return hits

    def close(self) -> None:
        self.client.close()
