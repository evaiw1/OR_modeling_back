"""CodeAgent：带工具的编码（跑在 `agents/base_agent.py` 骨架上）。

共享 `agents/code.py` 的提示词、求解器选型、契约检查与反馈 helper；
交互由骨架的 submit_result 循环驱动，轮次用尽抛 `CodeError`（`trace` 挂在异常链上）。

工具只有一个 `run_code`：直接跑一段代码看结果（**异步**，骨架会 await 协程 handler）。
提交也走同一套：`submit_result({"code": ...})` 内部跑 `arun_code` 与契约检查，不合格就把
问题清单（统一 `Issue` 格式）回灌，让模型自己改。

    result = await acode_agent(built)
"""

from __future__ import annotations

from typing import Any

from agents.base_agent import AgentError, AgentTool, run_tool_agent
from agents.code import (
    CodeError,
    CodeResult,
    _feedback,
    _strip_fence,
    build_messages,
)
from agents.model import Model
from checks.code import check_contract
from runtime.llm import Gateway, GatewayError, GatewayLike
from runtime.sandbox import RunResult, arun_code
from runtime.solvers import pick, reason_unavailable

MAX_TURNS = 5

AGENT_HINT = (
    "本次以工具调用方式工作：\n"
    "1. 需要试跑时调 run_code（沙箱里真跑一遍），看 status / error_type / 报错；\n"
    "2. 最终代码**必须**通过 submit_result 提交，参数 {\"code\": \"完整 Python 代码\"}；\n"
    "3. submit_result 会真的在沙箱里跑一遍并检查输出契约，不合格会返回问题清单，"
    "按清单改完再提交；\n"
    "4. run_code 返回 infeasible / unbounded 说明模型本身无解或目标无界，"
    "不要反复重写代码，直接 submit_result 交给 review 判层。"
)

_CODE_PARAMS = {
    "type": "object",
    "properties": {"code": {"type": "string", "description": "完整的可执行 Python 代码"}},
    "required": ["code"],
}


def _brief(run: RunResult, built: Model) -> dict[str, Any]:
    """沙箱结果摘要 + 输出契约问题（`Issue` 结构，与 check_spec / check_model 一致）。

    `ok` 只表示代码有没有跑通；契约问题在 `issues` 里（CD01，field=solution）。
    跑不通时 `issues` 为空，看 `error_type` / `stderr_tail`。
    与 submit_result 的 accept 口径一致——试跑就能看到，不必等提交。
    """
    brief: dict[str, Any] = {
        "ok": run.ok,
        "status": run.status,
        "error_type": run.error_type,
        "objective": run.objective,
        "elapsed_s": round(run.elapsed_s, 2),
        "stderr_tail": (run.stderr or "")[-400:],
        "issues": [],
    }
    if run.ok:
        report = check_contract(built, run)
        brief["issues"] = [issue.as_dict() for issue in report.issues]
    return brief


def build_tools(built: Model, timeout: float) -> list[AgentTool]:
    async def run_code(arguments: dict[str, Any]) -> dict[str, Any]:
        code_text = _strip_fence(str(arguments.get("code", "")))
        if not code_text.strip():
            return {"error": "code 为空"}
        run = await arun_code(code_text, timeout=timeout)
        return _brief(run, built)

    return [
        AgentTool(
            name="run_code",
            description="在沙箱里执行一段 Python 代码，返回 status / error_type / objective / issues（输出契约问题，CD01）/ stderr 摘要。",
            parameters=_CODE_PARAMS,
            handler=run_code,
        )
    ]


async def _accept(
    arguments: dict[str, Any], built: Model, solver_key: str, timeout: float
) -> tuple[Any, list[str]]:
    """提交入口：跑沙箱 + 契约检查；不合格返回问题清单让模型继续改。"""
    code_text = _strip_fence(str(arguments.get("code", "")))
    if not code_text.strip():
        return None, ["code 为空"]

    run = await arun_code(code_text, timeout=timeout)
    if run.error_type is not None:
        return None, [f"错误类型：{run.error_type}。{_feedback(run)}"]
    # infeasible / unbounded 的 error_type 为 None：不是代码错误，
    # 交给 review 判 layer=model，避免 code agent 反复重写无解模型。
    if run.ok:
        report = check_contract(built, run)
        if report.errors:
            return None, [issue.as_text() for issue in report.errors]

    result = CodeResult(solver=solver_key, code=code_text, run=run)
    return result, []


async def acode_agent(
    built: Model,
    gateway: GatewayLike | None = None,
    max_attempts: int = MAX_TURNS,
    timeout: float = 60.0,
    initial_feedback: str | None = None,
) -> CodeResult:
    """带工具的编码；失败抛 `CodeError`（异常链上带 trace）。"""
    has_integer = any(v.get("type") in {"integer", "binary"} for v in built.variables)
    plan = pick(built.model_class, has_integer=has_integer)
    if not plan:
        raise CodeError(
            f"{built.model_class} 没有可用求解器。"
            + reason_unavailable(
                built.model_class, {**built.flags, "has_integer": has_integer}
            )
        )

    gw: GatewayLike = gateway if gateway is not None else Gateway()
    solver = plan[0]
    messages = build_messages(built, solver, initial_feedback)
    messages.append({"role": "system", "content": AGENT_HINT})

    try:
        result = await run_tool_agent(
            stage="code",
            messages=messages,
            gateway=gw,
            tools=build_tools(built, timeout),
            submit_parameters=_CODE_PARAMS,
            accept=lambda arguments: _accept(arguments, built, solver.key, timeout),
            role="strong",
            max_tokens=6000,
            max_turns=max_attempts,
        )
    except (AgentError, GatewayError) as exc:
        raise CodeError(f"编码失败：{exc}") from exc

    coded: CodeResult = result.value
    coded.attempts = result.trace.turns
    coded.usage = result.trace.usage()
    return coded
