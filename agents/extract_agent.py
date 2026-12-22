"""ExtractAgent：带工具的抽取（跑在 `agents/base_agent.py` 的公共骨架上）。

共享 `agents/extract.py` 的提示词与组装 helper；校验走 `spec_from_dict` + `check_extract`。
模型可在提交前调 `check_spec` 自查，最多 `MAX_TURNS` 轮；`usage["trace"]` 记录每轮、每次工具调用与结论。

工具只做确定性的事：自查（跑同一套校验）、提交。
**校验不外包给模型**：`accept` 内部仍跑 `spec_from_dict` + `check_extract`。

    spec = await aextract_agent(question)
"""

from __future__ import annotations

from typing import Any, cast

import prompts
from agents.base_agent import AgentError, AgentTool, run_tool_agent
from agents.extract import ExtractError, Spec, build_messages, spec_from_dict
from checks.extract import check_extract
from core.tables import normalize_tables
from runtime.json_parse import parse_json_object
from runtime.llm import Gateway, GatewayLike

MAX_TURNS = 3

AGENT_HINT = (
    "本次以工具调用方式工作：\n"
    "1. 提交前可调 check_spec(spec) 自查：它跑与 submit_result 同一套检查，"
    "一次返回全部问题（不提交）；\n"
    "2. 最终结果**必须**通过 submit_result 提交，不要直接把 JSON 写在回复正文里；\n"
    "3. submit_result 返回问题清单时，按清单改完再提交一次。"
)

_SPEC_PARAMS = {
    "type": "object",
    "properties": {
        "spec": {"type": "object", "description": "完整的 Spec JSON（字段同 system 里的契约）"}
    },
    "required": ["spec"],
}


def check_spec_payload(spec_data: Any, question: str) -> tuple[Spec | None, list[str]]:
    """跑统一检查（`check_extract`）；返回 (spec, 问题清单)。"""
    report = check_extract(spec_data, question)
    errors = report.errors
    if errors:
        return None, [issue.as_text() for issue in errors]
    return report.result, []


def build_tools(text: str) -> list[AgentTool]:
    """一个自查工具 `check_spec`（与 submit_result 的 accept 是同一个 check_extract）。"""

    def check_spec(arguments: dict[str, Any]) -> dict[str, Any]:
        return check_extract(arguments.get("spec"), text).as_dict()

    return [
        AgentTool(
            name="check_spec",
            description=(
                "按项目规则检查一份 Spec 草稿：返回全部问题（字段、说明、怎么改）与是否缺数据；不提交。"
            ),
            parameters=_SPEC_PARAMS,
            handler=check_spec,
        ),
    ]


def _accept(arguments: dict[str, Any], text: str) -> tuple[Any, list[str]]:
    """提交入口：校验通过就返回 Spec，否则返回问题清单让它继续改。"""
    return check_spec_payload(arguments.get("spec"), text)


async def aextract_agent(
    question: str,
    gateway: GatewayLike | None = None,
    expected_kind: str | None = None,
    feedback: str | None = None,
    answers: dict | None = None,
    rag_card: str | None = None,
    max_turns: int = MAX_TURNS,
) -> Spec:
    """带工具的抽取：模型可以先自查再提交（工具与 submit 的 accept 是同一个 check_extract）。"""
    gw: GatewayLike = gateway if gateway is not None else Gateway()
    text = normalize_tables(question)
    messages = build_messages(text, feedback, answers, rag_card)
    # 阶段提示词结尾写着「只输出 JSON」，模型会照做而不调工具；agent 模式必须显式改要求。
    # 这句只加在 agent 路径上，prompts/extract.json（一次性版）保持原样。
    messages.append({"role": "system", "content": AGENT_HINT})

    try:
        result = await run_tool_agent(
            stage="extract",
            messages=messages,
            gateway=gw,
            tools=build_tools(text),
            submit_parameters=_SPEC_PARAMS,
            accept=lambda arguments: _accept(arguments, text),
            role="cheap",
            max_tokens=3000,
            max_turns=max_turns,
        )
    except AgentError as exc:
        raise ExtractError(str(exc)) from exc

    if isinstance(result.value, str):
        # 模型没有调工具、直接给了 JSON：走与一次性版相同的解析路径
        spec = spec_from_dict(parse_json_object(result.value, error=ExtractError), text)
    else:
        spec = cast(Spec, result.value)

    if expected_kind and spec.problem_kind != expected_kind:
        spec.warnings.append(f"preflight 判为 {expected_kind}，extract 判为 {spec.problem_kind}")
    spec.usage = {
        **result.trace.usage(),
        "examples": len(prompts.load("extract")["examples"]["base"]),
    }
    return spec
