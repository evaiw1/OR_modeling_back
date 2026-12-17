"""preflight：开工前的安检，只拦三种——不是决策问题、目标完全没说清、
数据自相矛盾。它自己出错一律放行（辅助检查不该成为新的失败点）。

活跃入口是 `agents.preflight_agent.apreflight_agent`；这里提供数据结构、提示词与规则组装。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import prompts

CLARITY = {"clear", "vague", "missing"}
# 三类问题：优化 / 可行性 / 不是决策问题
PROBLEM_KINDS = {"optimization", "feasibility", "not_decision"}
# 目标类型从词表取：抄一份会与 checks 侧漂移（tests/test_constants.py 守着）
from core.constants import OBJECTIVE_KINDS


def build_messages(question: str, answers: dict | None = None) -> list[dict]:
    """system + few-shot（来自 prompts/preflight.json）+ 真实问题（+ 用户补充的数据）。"""
    messages: list[dict] = [{"role": "system", "content": prompts.system("preflight")}]
    messages.extend(prompts.fewshot("preflight", ["default"]))
    user = question
    if answers:
        lines = [f"- {name} = {value}" for name, value in answers.items()]
        user += "\n\n【用户补充的数据】\n" + "\n".join(lines)
    messages.append({"role": "user", "content": user})
    return messages


@dataclass
class Preflight:
    """校验结果。字段刻意少，保证模型输出短、可校验。"""

    can_start: bool
    reasoning: str = ""                     # CoT：模型的逐步推理，便于排查误判
    problem_kind: str = "optimization"      # optimization | feasibility | not_decision
    objective_kind: str = "minimize"        # minimize | maximize | satisfy
    objective_clarity: str = "clear"
    objective_text: str = ""
    missing: list[dict] = field(default_factory=list)
    contradictions: list[dict] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    # 下面两个不是模型输出，是我们自己的状态
    skipped: bool = False          # 校验本身失败、按放行处理
    reason: str = ""               # 失败原因或拦截原因
    usage: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)




def _to_text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def from_dict(data: dict) -> Preflight:
    """把模型给的 dict 组装成 Preflight，并强制几条业务规则。

    PreflightAgent 直接把提交的参数喂进来，所有入口共用同一套规则。
    """
    objective = data.get("objective") or {}
    clarity = str(objective.get("clarity", "clear")).strip().lower()
    if clarity not in CLARITY:
        clarity = "vague"

    kind = str(objective.get("kind", "minimize")).strip().lower()
    if kind not in OBJECTIVE_KINDS:
        kind = "minimize"

    problem_kind = str(data.get("problem_kind", "optimization")).strip().lower()
    if problem_kind not in PROBLEM_KINDS:
        problem_kind = "optimization"

    # 前后一致：可行性问题的目标就是"满足约束"，不是某个最值
    if problem_kind != "optimization":
        kind = "satisfy"

    missing = [m for m in (data.get("missing") or []) if isinstance(m, dict)]
    contradictions = [c for c in (data.get("contradictions") or []) if isinstance(c, dict)]
    questions = [q.strip() for q in (data.get("questions") or []) if _to_text(q)]

    can_start = bool(data.get("can_start", True))
    reason = ""

    # 业务规则优先于模型判断：只有这几种必须拦
    if problem_kind == "not_decision":
        can_start, reason = False, "不是决策问题"
    elif contradictions:
        can_start, reason = False, "数据自相矛盾"
    elif problem_kind == "optimization" and clarity == "missing":
        # 只有"要最值却没说优化什么"才拦; 只要可行解的题不拦
        can_start, reason = False, "目标没有说清"

    # 拦了却没问题可问 → 补一个兜底问题，否则用户没法行动
    if not can_start and not questions:
        if reason == "不是决策问题":
            questions = [
                (
                    "这看起来不是决策类问题。如果你要的是『在约束下安排生产/排班/运输』，"
                    "请说明要安排什么、有哪些限制; 如果只要一个可行的安排，也请说明。"
                )
            ]
        elif reason == "目标没有说清":
            questions = ["要优化哪个指标？例如最小化成本、最小化换型次数、最大化产量。"]
        else:
            questions = ["原文中的数据看起来互相矛盾，能确认一下具体数值吗？"]

    return Preflight(
        can_start=can_start,
        reasoning=_to_text(data.get("reasoning"))[:500],
        problem_kind=problem_kind,
        objective_kind=kind,
        objective_clarity=clarity,
        objective_text=_to_text(objective.get("text")),
        missing=missing,
        contradictions=contradictions,
        questions=questions,
        reason=reason,
    )


def _fallback(exc: Exception) -> Preflight:
    """校验自己出错时按放行处理，并记录原因。"""
    return Preflight(
        can_start=True,
        skipped=True,
        reason=f"校验跳过：{type(exc).__name__}: {exc}"[:200],
    )
