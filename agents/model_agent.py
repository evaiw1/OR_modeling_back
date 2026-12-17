"""ModelAgent：带工具的建模（跑在 `agents/base_agent.py` 骨架上）。

共享 `agents/model.py` 的提示词与组装 helper；提交前可调 `check_model` 自查，
轮次用尽抛 `ModelError`（`trace` 挂在异常链上）。

工具集：`check_model`（= `checks.model.check_model`，一次返回全部问题）+ 提交 `submit_result`。
不再提供 `spec_params`（Spec 已在提示词里）；已搁置的双向问询 `ask_extract` 已删除。

    built = await amodel_agent(spec)
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import AgentError, AgentTool, run_tool_agent
from agents.extract import Spec
from agents.model import Model, ModelError, build_messages, build_model
from checks.model import check_model
from runtime.json_parse import parse_json_object
from runtime.llm import Gateway, GatewayError, GatewayLike

MAX_TURNS = 3
MODEL_MAX_TOKENS = 8000

AGENT_HINT = (
    "本次以工具调用方式工作：\n"
    "1. 提交前可调 check_model(model) 自查：它跑与 submit_result 同一套检查，"
    "一次返回全部问题（不提交）；\n"
    "2. 最终结果**必须**通过 submit_result 提交，不要直接把 JSON 写在回复正文里；\n"
    "3. submit_result 返回问题清单时，按清单改完再提交一次。"
)

_MODEL_PARAMS = {
    "type": "object",
    "properties": {
        "model": {"type": "object", "description": "完整的 Model JSON（字段同 system 里的契约）"}
    },
    "required": ["model"],
}


def check_model_payload(model_data: Any, spec: Spec) -> tuple[Model | None, list[str]]:
    """跑统一检查（`check_model`）；返回 (model, 问题清单)。"""
    report = check_model(model_data, spec)
    errors = report.errors
    if errors:
        return None, [issue.as_text() for issue in errors]
    return report.result, []


def build_tools(spec: Spec) -> list[AgentTool]:
    """自查工具 `check_model`（与 submit 的 accept 同一个 check_model）。"""

    def check_model_tool(arguments: dict[str, Any]) -> dict[str, Any]:
        return check_model(arguments.get("model"), spec).as_dict()

    return [
        AgentTool(
            name="check_model",
            description=(
                "按项目规则检查一份 Model 草稿：返回全部问题（字段、说明、怎么改）；不提交。"
            ),
            parameters=_MODEL_PARAMS,
            handler=check_model_tool,
        )
    ]


def _accept(arguments: dict[str, Any], spec: Spec) -> tuple[Any, list[str]]:
    return check_model_payload(arguments.get("model"), spec)


async def amodel_agent(
    spec: Spec,
    gateway: GatewayLike | None = None,
    feedback: str | None = None,
    max_turns: int = MAX_TURNS,
) -> Model:
    """带工具的建模；失败抛 `ModelError`（异常链上带 trace）。"""
    gw: GatewayLike = gateway if gateway is not None else Gateway()
    messages, _labels = build_messages(spec, feedback)
    messages.append({"role": "system", "content": AGENT_HINT})

    try:
        result = await run_tool_agent(
            stage="model",
            messages=messages,
            gateway=gw,
            tools=build_tools(spec),
            submit_parameters=_MODEL_PARAMS,
            accept=lambda arguments: _accept(arguments, spec),
            role="strong",
            max_tokens=MODEL_MAX_TOKENS,
            max_turns=max_turns,
        )
    except (AgentError, GatewayError) as exc:
        raise ModelError(f"建模失败：{exc}") from exc

    if isinstance(result.value, str):
        # 模型没调工具、直接给了 JSON：走与一次性版相同的解析路径
        try:
            built = build_model(parse_json_object(result.value, error=ModelError), spec)
        except ModelError as exc:
            raise ModelError(f"建模失败：{exc}") from exc
    else:
        built = result.value

    built.usage = result.trace.usage()
    return built
