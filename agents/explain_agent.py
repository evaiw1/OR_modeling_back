"""ExplainAgent：带工具的解释（跑在 `agents/base_agent.py` 骨架上）。

共享 `agents/explain.py` 的提示词、三道护栏与降级模板：
- 提交前可查 `allowed_numbers`（哪些数值允许出现，按来源分组）；
- 任何失败 / 轮次用尽 / 护栏不过 → `_template`，`degraded=True`，trace 照样留。

这是三个失败语义里唯一「失败还能交付」的阶段，降级原因靠 trace 查。

    report = await aexplain_agent(built, run, checked, spec=spec)
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import AgentError, AgentTool, StageTrace, run_tool_agent, trace_of
from agents.explain import (
    ExplainError,
    Report,
    _template,
    allowed_numbers_by_source,
    build_messages,
    report_from_dict,
)
from agents.model import Model
from judge.review import ReviewResult
from runtime.json_parse import parse_json_object
from runtime.llm import Gateway, GatewayError, GatewayLike
from runtime.sandbox import RunResult

MAX_TURNS = 2

AGENT_HINT = (
    "本次以工具调用方式工作：\n"
    "1. 不确定某个数字能不能写进报告时调 allowed_numbers（按来源列出允许值：目标/解/参数/候选/规模）；\n"
    "2. 最终报告**必须**通过 submit_result 提交，不要直接写在回复正文里；\n"
    "3. submit_result 返回问题清单时，按清单改完再提交一次。"
)

_REPORT_PARAMS = {
    "type": "object",
    "properties": {
        "report": {
            "type": "object",
            "description": "完整的 Report JSON：summary / answer / assumptions / how_to_use / caveats / source_refs",
        }
    },
    "required": ["report"],
}


def build_tools(built: Model, run: RunResult, checked: ReviewResult) -> list[AgentTool]:
    """只给 allowed_numbers；三道护栏由 submit_result 的 accept 直接回灌问题清单。"""

    def allowed_numbers(_arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "allowed": allowed_numbers_by_source(built, run),
            "note": "0~99 的整数（计数/下标）自动放行；其他数字必须能由这里的值按报告精度四舍五入得到",
        }

    return [
        AgentTool(
            name="allowed_numbers",
            description="按来源列出报告里允许出现的数值（目标值、解 x、参数、多目标候选、规模）；写了不在里面的数字会被判为编造。",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=allowed_numbers,
        )
    ]


def _accept(
    arguments: dict[str, Any], built: Model, run: RunResult, checked: ReviewResult
) -> tuple[Any, list[str]]:
    try:
        return report_from_dict(arguments.get("report"), built, run, checked), []
    except ExplainError as exc:
        return None, [str(exc)]


def _degrade(
    built: Model,
    run: RunResult,
    checked: ReviewResult,
    why: str,
    trace: StageTrace,
    spec: Any = None,
) -> Report:
    report = _template(built, run, checked, why=why, spec=spec)
    report.usage = {"trace": trace.as_dict()}
    return report


async def aexplain_agent(
    built: Model,
    run: RunResult,
    checked: ReviewResult,
    gateway: GatewayLike | None = None,
    spec: Any = None,
    max_turns: int = MAX_TURNS,
) -> Report:
    """带工具的解释；任何失败都退模板（解释型语义），trace 仍写进 usage。"""
    gw: GatewayLike = gateway if gateway is not None else Gateway()
    messages, kind = build_messages(built, run, checked, spec)
    messages.append({"role": "system", "content": AGENT_HINT})

    try:
        result = await run_tool_agent(
            stage="explain",
            messages=messages,
            gateway=gw,
            tools=build_tools(built, run, checked),
            submit_parameters=_REPORT_PARAMS,
            accept=lambda arguments: _accept(arguments, built, run, checked),
            role="cheap",
            max_tokens=2000,
            max_turns=max_turns,
        )
    except (AgentError, GatewayError) as exc:
        trace = trace_of(exc) or StageTrace(stage="explain", role="cheap", outcome="error")
        trace.outcome = "error"
        trace.notes.append(f"按解释型语义降级：{type(exc).__name__}: {exc}"[:200])
        return _degrade(built, run, checked, f"解释服务不可用（{type(exc).__name__}）", trace, spec)

    if isinstance(result.value, str):
        # 模型没调工具、直接给了 JSON：交给同一套护栏
        try:
            report = report_from_dict(
                parse_json_object(result.value, error=ExplainError), built, run, checked
            )
        except ExplainError as exc:
            report = _degrade(built, run, checked, f"解释已降级（{exc}）", result.trace, spec)
            return report
    else:
        report = result.value

    report.usage = result.trace.usage()
    report.usage["kind"] = kind
    return report
