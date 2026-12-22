"""把完整案例抽象成不含实体名与数值的结构 pattern card。"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from rag.cases import Case

_STRUCTURE_KEYS = ("stochastic", "nonlinear", "time_indexed", "binary_vars")


def _domain(variable: dict[str, Any]) -> str:
    raw = str(variable.get("type") or variable.get("domain") or "unknown").strip()
    return raw.split()[0] if raw else "unknown"


def build_pattern_card(case: Case) -> dict[str, Any]:
    """只保留建模结构摘要，不包含题目原文、变量含义、参数值或约束文本。"""
    spec = case.spec or {}
    model = case.model or {}
    spec_variables = spec.get("variables") or []
    model_variables = model.get("variables") or []
    variables = model_variables or spec_variables
    objectives = model.get("objectives") or spec.get("objectives") or []
    index_sets = spec.get("index_sets") or model.get("index_sets") or {}
    constraints = model.get("constraints") or spec.get("constraints") or []
    parameters = spec.get("parameters") or []
    domains = Counter(_domain(variable) for variable in variables if isinstance(variable, dict))
    parameter_kinds = Counter(
        str(parameter.get("kind", "unknown"))
        for parameter in parameters
        if isinstance(parameter, dict)
    )
    index_arities = Counter(
        len(variable.get("index") or [])
        for variable in spec_variables
        if isinstance(variable, dict)
    )
    objective_kinds: list[str] = []
    for objective in objectives:
        if isinstance(objective, dict):
            kind = str(objective.get("kind", "")).strip()
            if kind and kind not in objective_kinds:
                objective_kinds.append(kind)
    indexed_count = sum(
        1
        for variable in spec_variables
        if isinstance(variable, dict) and variable.get("index")
    )
    return {
        "model_class": case.model_class,
        "structure": {key: bool(case.structure.get(key, False)) for key in _STRUCTURE_KEYS},
        "index_set_count": len(index_sets),
        "indexed_variable_count": indexed_count,
        "variable_count": len(variables),
        "variable_domains": dict(sorted(domains.items())),
        "variable_index_arities": {
            str(arity): count for arity, count in sorted(index_arities.items())
        },
        "parameter_count": len(parameters),
        "parameter_kinds": dict(sorted(parameter_kinds.items())),
        "objective_count": len(objectives),
        "objective_kinds": objective_kinds,
        "constraint_count": len(constraints),
    }


def pattern_card_text(case: Case) -> str:
    """给 prompt 注入的稳定 JSON 文本。"""
    return json.dumps(build_pattern_card(case), ensure_ascii=False, sort_keys=True)
