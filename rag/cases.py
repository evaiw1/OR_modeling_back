"""RAG 案例读取与结构字段过滤。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class CaseError(RuntimeError):
    """案例文件格式或过滤条件不合法。"""


_STRUCTURE_FIELDS = frozenset({"stochastic", "nonlinear", "time_indexed", "binary_vars"})
_STRING_FIELDS = frozenset({"problem_kind", "model_class", "schema_version", "source"})


@dataclass(frozen=True)
class Case:
    """RAG 使用的案例。"""

    case_id: str
    question: str
    problem_kind: str = ""
    model_class: str = ""
    structure: dict[str, bool] = field(default_factory=dict)
    topics: tuple[str, ...] = ()
    spec_summary: dict[str, Any] = field(default_factory=dict)
    model_summary: str = ""
    schema_version: str = ""
    source: str = ""
    source_id: str = ""
    spec: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    admissible: bool = False
    validation: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Case:
        case_id = str(data.get("case_id", "")).strip()
        question = str(data.get("question", "")).strip()
        if not case_id or not question:
            raise CaseError("案例缺少 case_id 或 question")
        structure_raw = data.get("structure") or {}
        if not isinstance(structure_raw, dict):
            raise CaseError(f"案例 {case_id} 的 structure 不是对象")
        topics_raw = data.get("topics") or []
        if not isinstance(topics_raw, list):
            raise CaseError(f"案例 {case_id} 的 topics 不是数组")
        summary_raw = data.get("spec_summary") or {}
        if not isinstance(summary_raw, dict):
            raise CaseError(f"案例 {case_id} 的 spec_summary 不是对象")
        spec_raw = data.get("spec") or {}
        if not isinstance(spec_raw, dict):
            raise CaseError(f"案例 {case_id} 的 spec 不是对象")
        model_raw = data.get("model") or {}
        if not isinstance(model_raw, dict):
            raise CaseError(f"案例 {case_id} 的 model 不是对象")
        validation_raw = data.get("validation") or {}
        if not isinstance(validation_raw, dict):
            raise CaseError(f"案例 {case_id} 的 validation 不是对象")
        return cls(
            case_id=case_id,
            question=question,
            problem_kind=str(data.get("problem_kind", "")),
            model_class=str(data.get("model_class", "")),
            structure={str(k): bool(v) for k, v in structure_raw.items()},
            topics=tuple(str(item) for item in topics_raw),
            spec_summary=summary_raw,
            model_summary=str(data.get("model_summary", "")),
            schema_version=str(data.get("schema_version", "")),
            source=str(data.get("source", "")),
            source_id=str(data.get("source_id", "")),
            spec=spec_raw,
            model=model_raw,
            admissible=bool(data.get("admissible", False)),
            validation=validation_raw,
        )

    def matches(self, filters: dict[str, str | bool] | None = None) -> bool:
        """按元数据过滤；未知字段不会静默忽略。"""
        for key, value in (filters or {}).items():
            if key in _STRING_FIELDS:
                if str(getattr(self, key)) != str(value):
                    return False
            elif key in _STRUCTURE_FIELDS:
                if bool(self.structure.get(key, False)) != bool(value):
                    return False
            else:
                raise CaseError(f"不支持的过滤字段：{key}")
        return True


def load_cases(path: Path) -> list[Case]:
    """读取 JSONL 案例文件，重复 case_id 直接报错。"""
    cases: list[Case] = []
    seen: set[str] = set()
    if not path.exists():
        raise CaseError(f"案例文件不存在：{path}")
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CaseError(f"{path}:{line_no} JSON 不合法：{exc}") from exc
        if not isinstance(data, dict):
            raise CaseError(f"{path}:{line_no} 必须是 JSON 对象")
        case = Case.from_dict(data)
        if case.case_id in seen:
            raise CaseError(f"{path}:{line_no} case_id 重复：{case.case_id}")
        seen.add(case.case_id)
        cases.append(case)
    return cases
