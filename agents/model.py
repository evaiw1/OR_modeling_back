"""model：把 Spec 翻译成数学模型（变量定义 + 目标式 + 约束式），只做形式化，不写代码。

活跃入口是 `agents.model_agent.amodel_agent`；这里提供数据结构、提示词与组装 helper。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agents.extract import Spec
from checks import issue_texts
from checks.expr import ModelError
from checks.model import check_model
from core.labels import example_keys as _spec_keys
from prompts import fewshot, system
from runtime.flags import flag
from runtime.json_parse import parse_json_object


def build_messages(
    spec: Spec, feedback: str | None = None
) -> tuple[list[dict], tuple[str, ...]]:
    """组装 system + 示例 + Spec 文本；返回消息与选中的示例标签。"""
    keys, labels = _spec_keys(spec)
    text = system("model")
    messages: list[dict] = [{"role": "system", "content": text}]
    messages.extend(fewshot("model", keys))
    user = _spec_to_prompt(spec)
    if feedback:
        user += "\n\n---\n上一版模型求解/审核未通过，请针对下面这点重写：\n" + feedback
    messages.append({"role": "user", "content": user})
    return messages, labels


# 参数写进提示词的最大字符数，超长则截断并标注
PARAM_TEXT_LIMIT = 1500


def _unit_mismatch_hint(spec: Spec) -> str:
    """参数单位与变量单位不一致时返回换算提醒，否则返回空串。"""
    var_units = {
        str(v.get("unit") or "").strip()
        for v in spec.variables
        if str(v.get("unit") or "").strip()
    }
    param_units = {
        str(p.get("unit") or "").strip()
        for p in spec.parameters
        if str(p.get("unit") or "").strip()
    }
    if not var_units or not param_units:
        return ""
    if param_units == var_units:
        return ""
    return (
        "单位提醒：参数单位 " + "、".join(sorted(param_units))
        + " 与变量单位 " + "、".join(sorted(var_units))
        + " 不一致，写表达式前必须换算（如元/千克 → 元/克要除以 1000），换算系数写进 reasoning。"
    )


def _spec_to_prompt(spec: Spec) -> str:
    """把 Spec 压成一段紧凑文本喂给提示词。"""
    lines = [f"problem_kind={spec.problem_kind}", f"structure={json.dumps(spec.structure, ensure_ascii=False)}"]
    for i, obj in enumerate(spec.objectives):
        lines.append(f"目标{i}: kind={obj['kind']}，{obj['text']}")
    if not spec.objectives:
        lines.append("目标：无（可行性题）")
    for name, spec_set in (getattr(spec, "index_sets", None) or {}).items():
        members = spec_set.get("members") or []
        lines.append(f"索引集合：{name}={spec_set.get('name', name)} {members}")
    for v in spec.variables:
        idx = v.get("index") or []
        idx_text = f"，索引 {idx}" if idx else ""
        lines.append(
            f"变量：{v['symbol']}（{v.get('meaning', '')}，{v.get('domain', '')}，"
            f"{v.get('unit', '')}{idx_text}）"
        )
    for p in spec.parameters:
        kind = p.get("kind", "scalar")
        idx = p.get("index") or []
        value = p["value"]
        if kind != "scalar" and isinstance(value, (list, tuple)):
            # 必须给完整值：只给预览时模型会自己补 0，求解结果直接失真
            full = json.dumps(value, ensure_ascii=False)
            if len(full) <= PARAM_TEXT_LIMIT:
                value_text = f"{kind}{idx} = {full}"
            else:
                # 截断必须告知，否则模型会把部分值当全量
                value_text = (
                    f"{kind}{idx} = {full[:PARAM_TEXT_LIMIT]}…（已截断，共 {len(full)} 字符；"
                    "缺的部分不要编，用 0 并在 gaps 里说明）"
                )
        else:
            value_text = str(value)
        lines.append(
            f"参数：{p['name']}={value_text} {p.get('unit', '')}（来源 {p['source']}）"
        )
    unit_hint = _unit_mismatch_hint(spec)
    if unit_hint:
        lines.append(unit_hint)
    for i, c in enumerate(spec.constraints):
        lines.append(f"约束{i}：{c['name']} —— {c['text']}")
    for a in spec.assumptions:
        lines.append(f"假设：{a}")
    for m in spec.missing:
        lines.append(f"缺失：{m}")
    return "\n".join(lines)


@dataclass
class Model:
    """建模结果。字段就是给下游 code 阶段的输入契约。"""

    reasoning: str = ""
    model_class: str = "LP"        # 模型自己声明、checks 纠正后的类型
    derived_class: str = ""       # 建模完成后按实际形态推出的类型（QP/MILP/LP）
    flags: dict = field(default_factory=dict)   # pure_integer / convex / nonlinear_in_constraint
    variables: list[dict] = field(default_factory=list)
    index_sets: dict = field(default_factory=dict)
    resolved_params: dict = field(default_factory=dict)
    objectives: list[dict] = field(default_factory=list)
    multi_objective: dict = field(default_factory=dict)
    constraints: list[dict] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)
    size: dict = field(default_factory=dict)
    solver_hint: str = ""
    warnings: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)   # 命中的校验码（MDxxx）
    # `verify_model` 判出的问题（空 = 这层可交下游），由 `build_model` 填
    issues: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def symbols(self) -> list[str]:
        """变量符号原样列表（含下标写法，如 `x[i][j]`）。"""
        return [v["symbol"] for v in self.variables]

    @property
    def blocking_gaps(self) -> list[dict]:
        """不能靠假设补齐的缺口（`can_assume=false`），管道看到就该问用户。"""
        return [g for g in self.gaps if g.get("can_assume") is False]




def build_model(data: dict, spec: Spec) -> Model:
    """按 model 的规则把模型 JSON 组装成 `Model`；唯一检查入口是 `checks.model.check_model`。

    归一化 error（MD01）抛 `ModelError`；结构性检查（MV01：目标条数/约束为空/参数/MTZ/for_all）
    不在这里抛——写进 `Model.issues` 交给 pipeline 打回与 agent accept 回灌（旧行为）。
    """
    report = check_model(data, spec)
    blocking = [issue for issue in report.errors if issue.code != "MV01"]
    if blocking:
        raise ModelError("；".join(issue.message for issue in blocking))
    result: Model = report.result
    result.codes = [issue.code for issue in report.issues]
    result.warnings = list(report.warnings)
    # `issues` 存文本是为了进 SCHEMA 与批跑 JSON；位置明细在回灌时由 `format_issues` 展开
    result.issues = issue_texts([issue for issue in report.errors if issue.code == "MV01"])
    return result


def _parse(raw: str, spec: Spec) -> Model:
    """解析 JSON 并组装成 `Model`；规则在 checks/，这里只做组装。"""
    return build_model(parse_json_object(raw, error=ModelError), spec)



# ---------------------------------------------------------------- 结果缓存
# 同一份 Spec 的建模结果落盘复用，评测重跑同题不重复烧钱（`LLM_CACHE=0` 可关）
_CACHE_DIR = Path(__file__).resolve().parent.parent / "runs" / "cache" / "model"


def _cache_enabled() -> bool:
    """结果缓存是否开启（`LLM_CACHE`，默认开）。"""
    return flag("LLM_CACHE", default=True)


def _cache_path(messages: list[dict]) -> Path:
    """按整段提示词算缓存文件路径，提示词改了就换 key。"""
    import hashlib

    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    payload += "|" + os.getenv("LLM_MODEL_STRONG", "")
    payload += "|" + os.getenv("MODEL_MAX_TOKENS", "8000")
    payload += "|" + os.getenv("MODEL_THINKING", "")
    # 影响答案的调用参数都要进 key，否则换了模型/预算还会命中旧结果
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return _CACHE_DIR / f"{digest}.json"


def _cache_get(messages: list[dict]) -> str | None:
    if not _cache_enabled():
        return None
    path = _cache_path(messages)
    return path.read_text(encoding="utf-8") if path.exists() else None


def _cache_put(messages: list[dict], raw: str) -> None:
    if not _cache_enabled():
        return
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(messages).write_text(raw, encoding="utf-8")
