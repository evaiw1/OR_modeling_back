"""PreflightAgent：带工具的开工前安检（跑在 `agents/base_agent.py` 骨架上）。

工具只有骨架内建的 `ask_human`（向用户提问）与 `submit_result`（提交结论）：
发现原文有歧义/缺关键信息时，调 `ask_human` 把问题交给用户——本轮结束、任务拦在 blocked。

业务规则仍在 `from_dict` 里（不是决策问题 / 数据矛盾 / 目标没说清才拦）。
**失败语义不放给 agent**：`AgentError` / `GatewayError` 一律转成「放行 + skipped」，
辅助检查不该成为新的失败点。

    result = await apreflight_agent(question)
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import AgentError, StageTrace, run_tool_agent, trace_of
from agents.preflight import Preflight, _fallback, build_messages, from_dict
from runtime.json_parse import parse_json_object
from runtime.llm import Gateway, GatewayError, GatewayLike

MAX_TURNS = 2

AGENT_HINT = (
    "本次以工具调用方式工作：\n"
    "1. 原文有**歧义**（同一句能读出两种互不相容的意思，如「每天可用 8 小时」是全线总量还是每台）、\n"
    "   缺关键数值、或数字自相矛盾时，调 ask_human 把具体问题交给用户——这会结束本阶段，\n"
    "   等用户回答后再继续；\n"
    "2. 最终结论**必须**通过 submit_result 提交，不要直接写在回复正文里；\n"
    "3. submit_result 只做结构校验，拦不拦由代码里的业务规则决定。"
)

_PARAMS = {
    "type": "object",
    "properties": {
        "preflight": {"type": "object", "description": "完整的 preflight JSON（字段同 system 里的契约）"}
    },
    "required": ["preflight"],
}


def _accept(arguments: dict[str, Any]) -> tuple[Preflight | None, list[str]]:
    """提交入口：`from_dict` 已经强制了业务规则，这里只拒绝结构不对的输入。"""
    data = arguments.get("preflight")
    if not isinstance(data, dict):
        return None, ["preflight 必须是 JSON 对象"]
    try:
        return from_dict(data), []
    except (TypeError, ValueError) as exc:
        return None, [f"preflight 结构不合法：{exc}"]


async def apreflight_agent(
    question: str,
    gateway: GatewayLike | None = None,
    answers: dict | None = None,
    max_turns: int = MAX_TURNS,
) -> Preflight:
    """带工具的安检；任何异常都按放行处理（校验型语义）。

    模型调 `ask_human` 时返回 `can_start=False` + 它的问题（交图上 ask_user 节点去问人）。
    `answers` 是用户已回答的数据，续跑时拼进 user 消息。
    """
    gw: GatewayLike = gateway if gateway is not None else Gateway()
    messages = build_messages(question, answers)
    messages.append({"role": "system", "content": AGENT_HINT})

    try:
        result = await run_tool_agent(
            stage="preflight",
            messages=messages,
            gateway=gw,
            tools=[],
            submit_parameters=_PARAMS,
            accept=_accept,
            role="cheap",
            max_tokens=1200,
            max_turns=max_turns,
            allow_ask_human=True,
        )
    except (AgentError, GatewayError) as exc:
        fallback = _fallback(exc)
        trace = trace_of(exc)
        if trace is None:
            # 网关层直接失败、还没进过循环：也补一条最小 trace，失败同样可查
            trace = StageTrace(stage="preflight", role="cheap", outcome="error")
        trace.outcome = "error"
        trace.notes.append(f"按校验型语义放行：{type(exc).__name__}: {exc}"[:200])
        fallback.usage = {"trace": trace.as_dict()}
        return fallback

    if result.pending_questions:
        asked = Preflight(can_start=False, reason="需要用户补充信息")
        asked.questions = list(result.pending_questions)
        asked.usage = result.trace.usage()
        return asked

    if isinstance(result.value, str):
        # 模型没调工具、直接给了 JSON：走与一次性版相同的解析路径
        try:
            preflight = from_dict(parse_json_object(result.value, error=ValueError))
        except ValueError as exc:
            return _fallback(exc)
    else:
        preflight = result.value
    preflight.usage = result.trace.usage()
    return preflight
