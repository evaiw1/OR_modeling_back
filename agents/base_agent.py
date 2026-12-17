"""阶段 agent 的公共骨架：一套循环 + 一份统一的 trace。

为什么要骨架：五个阶段如果各写一套「调模型→执行工具→回灌→提交」的循环，
半年后就会出现五份不一致的轮次上限、五份不同的失败文案、五份格式各异的日志。
这里只做三件事，其余全交给调用方：

1. **循环**：模型可以多次调工具，最后一轮强制提交（否则会把轮次耗在自查上）；
2. **校验不外包**：`accept()` 由调用方传入，内部跑的仍是项目自己的确定性校验；
3. **留痕**：每轮、每次工具调用、每个耗时都记进 `StageTrace`，可直接落盘或进 Web。

工具是同步纯函数（`handler(arguments) -> dict`）；需要异步或带状态的逻辑不要塞进来，
那说明它不该是工具，而应该是调用方的事。
"""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from runtime.llm import GatewayLike

SUBMIT_TOOL = "submit_result"
ASK_HUMAN_TOOL = "ask_human"
DEFAULT_MAX_TURNS = 3


class AgentError(RuntimeError):
    """agent 没能在轮次内交出合格结果。`trace` 带着完整过程，便于定位。"""

    def __init__(self, message: str, trace: StageTrace) -> None:
        super().__init__(message)
        self.trace = trace


def trace_of(exc: BaseException) -> StageTrace | None:
    """从异常链里找出携带 trace 的那个异常。

    阶段 agent 通常把 `AgentError` 转成自己的异常（如 `ExtractError`）并用 `from` 串起来，
    所以这里沿 `__cause__` 走一遍——失败也必须能落盘 trace，否则「遇到错误」就查不到过程。
    """
    current: BaseException | None = exc
    while current is not None:
        trace = getattr(current, "trace", None)
        if isinstance(trace, StageTrace):
            return trace
        current = current.__cause__
    return None


@dataclass(frozen=True)
class AgentTool:
    """一个可被模型调用的确定性工具。

    `handler` 默认是同步纯函数；需要 I/O 的阶段（如 code 调沙箱）可以返回协程。
    """

    name: str
    description: str
    parameters: dict
    handler: Callable[[dict[str, Any]], Any]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolCallRecord:
    """一次工具调用的留痕。"""

    turn: int
    name: str
    arguments: dict
    ok: bool
    summary: str
    elapsed_s: float


@dataclass
class StageTrace:
    """一个阶段跑完的完整过程：轮次、工具、成本、结论。

    这是「可观测性」的唯一载体：日志、`runs/trace/*.json`、Web 接口都读它。
    """

    stage: str
    model: str = ""
    role: str = ""
    turns: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    elapsed_s: float = 0.0
    outcome: str = "error"          # accepted | rejected | error
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "stage": self.stage,
            "model": self.model,
            "role": self.role,
            "turns": self.turns,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
            "elapsed_s": round(self.elapsed_s, 2),
            "outcome": self.outcome,
            "notes": list(self.notes),
            "tool_calls": [
                {
                    "turn": call.turn,
                    "name": call.name,
                    "args": call.arguments,
                    "ok": call.ok,
                    "summary": call.summary,
                    "elapsed_s": round(call.elapsed_s, 4),
                }
                for call in self.tool_calls
            ],
        }

    def usage(self) -> dict:
        """给 `Spec.usage` / `Model.usage` 这类字段用的扁平版。"""
        return {
            "model": self.model,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
            "attempts": self.turns,
            "tool_calls": len(self.tool_calls),
            "trace": self.as_dict(),
        }


@dataclass
class AgentResult:
    """agent 的产出：业务对象 + 过程留痕。

    `pending_questions` 非空表示模型调了 `ask_human`（要问用户），循环已终止；
    调用方把问题抛给用户，等回答后**带着回答重跑本阶段**。
    """

    value: Any
    trace: StageTrace
    pending_questions: list[str] = field(default_factory=list)


ASK_HUMAN_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "要问出题人的具体问题（每个都是能一句话回答的）",
        }
    },
    "required": ["questions"],
}


def _clean_questions(raw: object) -> list[str]:
    """把模型给的 questions 归一成非空字符串列表（最多 5 条，每条 200 字）。"""
    items = [raw] if isinstance(raw, str) else raw
    if not isinstance(items, list):
        return []
    out = [str(item).strip()[:200] for item in items if str(item).strip()]
    return out[:5]


def _assistant_message(reply: Any) -> dict:
    """把网关返回的 tool_calls 还原成 OpenAI 的 assistant 消息格式。"""
    return {
        "role": "assistant",
        "content": reply.text or "",
        "tool_calls": [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                },
            }
            for call in reply.tool_calls
        ],
    }


def _summarize(payload: dict) -> str:
    """工具结果的一行摘要：够定位问题，又不把整段 JSON 塞进 trace。"""
    text = json.dumps(payload, ensure_ascii=False)
    return text[:200]


def _looks_like_submit(arguments: dict[str, Any], submit_parameters: dict) -> bool:
    """最后一轮 provider 忽略 forced tool_choice 时，业务工具参数是否就是提交形状。

    校验仍由阶段传入的 accept 执行；这里只判断是否具备提交契约要求的必填字段。
    """
    required = submit_parameters.get("required")
    if not isinstance(required, list) or not required:
        return False
    return all(isinstance(key, str) and key in arguments for key in required)


def _scalar(value: Any) -> Any:
    """字符串太长就截断并标长度——模型的爱写长 reasoning，不该原样进 trace。"""
    if isinstance(value, str) and len(value) > 60:
        return f"{value[:57]}…({len(value)} 字符)"
    return value


def _shape(value: list | dict) -> str:
    """只留形状：`list(8)` / `dict(variables:8, parameters:7)`。

    这样一眼能看出「提交了几条变量、几条约束」，又不会把整份 Spec 抄进 trace——
    单题 trace 从 ~8KB 降到不到 1KB。
    """
    if isinstance(value, list):
        return f"list({len(value)})"
    fields = [f"{key}:{len(item)}" for key, item in value.items() if isinstance(item, list)]
    return f"dict({', '.join(fields)})" if fields else f"dict({len(value)} 键)"


def compact_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """trace 用的参数摘要：标量留值（截断），列表/字典只留形状。"""
    out: dict[str, Any] = {}
    for key, value in arguments.items():
        if isinstance(value, (list, dict)):
            out[str(key)] = _shape(value)
        else:
            out[str(key)] = _scalar(value)
    return out


def save_trace(trace: StageTrace | dict, directory: str | Path) -> Path:
    """把一份 trace 落盘成 `<directory>/<stage>.json`，返回写出的路径。

    同名文件已存在且内容不同时，依次改用 `<stage>_2.json`、`<stage>_3.json`，
    保留同一阶段重跑/打回的历史；内容完全相同时复用原文件（幂等）。
    调用方负责决定 directory（通常是 `runs/trace/<task_id>`）。
    """
    payload = trace.as_dict() if isinstance(trace, StageTrace) else dict(trace)
    stage = str(payload.get("stage") or "stage")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    candidate = folder / f"{stage}.json"
    index = 2
    while candidate.exists():
        try:
            if candidate.read_text(encoding="utf-8") == text:
                return candidate
        except OSError:
            pass
        candidate = folder / f"{stage}_{index}.json"
        index += 1
    candidate.write_text(text, encoding="utf-8")
    return candidate


async def _run_tool(tool: AgentTool, arguments: dict[str, Any]) -> dict[str, Any]:
    """执行工具并把异常转成模型可读的错误（工具抛错不该中断整轮）。

    工具默认是同步纯函数；code 阶段需要调沙箱（异步），所以 handler 返回协程时也 await。
    """
    try:
        result = tool.handler(arguments)
        if inspect.isawaitable(result):
            return await result
        return result
    except Exception as exc:  # noqa: BLE001 - 工具是外部输入的执行点，必须转成反馈
        return {"error": f"{type(exc).__name__}: {exc}"}


async def run_tool_agent(
    *,
    stage: str,
    messages: list[dict],
    gateway: GatewayLike,
    tools: list[AgentTool],
    submit_parameters: dict,
    accept: Callable[[dict[str, Any]], Any],
    role: str = "cheap",
    max_tokens: int = 3000,
    max_turns: int = DEFAULT_MAX_TURNS,
    allow_ask_human: bool = False,
) -> AgentResult:
    """跑一个阶段 agent，直到 `accept` 通过、模型要求问人，或轮次用尽。

    `accept(arguments) -> (值, 问题清单)`：清单为空表示通过。它必须跑确定性校验，
    不允许「模型说通过就通过」。

    `allow_ask_human=True` 时多给一个内建工具 `ask_human`：模型调它 → 本轮立即结束，
    问题放进 `AgentResult.pending_questions`，**不在这里 interrupt**（否则续跑会重放模型循环）。
    """
    trace = StageTrace(stage=stage, role=role)
    started = time.perf_counter()
    submit_schema = {
        "type": "function",
        "function": {
            "name": SUBMIT_TOOL,
            "description": "提交最终结果。校验通过即收工；返回问题清单时按清单修改后重交。",
            "parameters": submit_parameters,
        },
    }
    schemas = [tool.schema() for tool in tools]
    schemas.append(submit_schema)
    if allow_ask_human:
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": ASK_HUMAN_TOOL,
                    "description": "发现原文有歧义/缺关键信息时，向出题人提问；调它会结束本阶段并把问题交给用户。",
                    "parameters": ASK_HUMAN_SCHEMA,
                },
            }
        )
    last_issues: list[str] = []
    reasoning_texts: list[str] = []

    for turn in range(max_turns):
        trace.turns = turn + 1
        last_turn = turn == max_turns - 1
        choice: str | dict = (
            {"type": "function", "function": {"name": SUBMIT_TOOL}} if last_turn else "auto"
        )
        # 不能只靠 provider 遵守 forced tool_choice（实测 ignored）；
        # 最后一轮从 schema 层只留 submit_result，模型就没有别的工具可调。
        request_tools = [submit_schema] if last_turn else schemas
        reply = await gateway.achat(
            messages,
            role=role,
            temperature=0.0,
            max_tokens=max_tokens,
            tools=request_tools,
            tool_choice=choice,
        )
        trace.model = reply.route.model
        trace.tokens_in += reply.tokens_in
        trace.tokens_out += reply.tokens_out
        trace.cost_usd += reply.cost_usd

        if not reply.tool_calls:
            # 模型直接给了内容（没调工具）：交回调用方按一次性版解析
            trace.outcome = "accepted"
            trace.elapsed_s = time.perf_counter() - started
            trace.notes.append("模型未调用工具，按一次性输出处理")
            return AgentResult(value=reply.text, trace=trace)

        messages.append(_assistant_message(reply))
        for call in reply.tool_calls:
            name = call["name"]
            arguments = call["arguments"] if isinstance(call["arguments"], dict) else {}
            call_started = time.perf_counter()

            if last_turn and name != SUBMIT_TOOL:
                # provider 忽略 forced tool_choice 时仍可能返回业务工具。
                # 参数符合提交契约时直接按提交校验（extract/model/code 的
                # check_* / run_code 参数形状与 submit_result 一致），否则不执行。
                if _looks_like_submit(arguments, submit_parameters):
                    accepted = accept(arguments)
                    if inspect.isawaitable(accepted):
                        accepted = await accepted
                    value, issues = accepted
                    ok = not issues
                    trace.tool_calls.append(
                        ToolCallRecord(
                            turn=turn + 1,
                            name=name,
                            arguments=compact_arguments(arguments),
                            ok=ok,
                            summary=_summarize({"issues": issues} if issues else {"accepted": True}),
                            elapsed_s=time.perf_counter() - call_started,
                        )
                    )
                    if ok:
                        trace.outcome = "accepted"
                        trace.elapsed_s = time.perf_counter() - started
                        trace.notes.append(
                            f"最后一轮模型返回 {name}，参数符合提交契约，已按提交校验"
                        )
                        return AgentResult(value=value, trace=trace)
                    last_issues = issues
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": json.dumps(
                                {"ok": False, "issues": issues}, ensure_ascii=False
                            )[:6000],
                        }
                    )
                    continue
                trace.tool_calls.append(
                    ToolCallRecord(
                        turn=turn + 1,
                        name=name,
                        arguments=compact_arguments(arguments),
                        ok=False,
                        summary=_summarize({"error": "最后一轮只允许调用 submit_result"}),
                        elapsed_s=time.perf_counter() - call_started,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(
                            {"error": "最后一轮只允许调用 submit_result"},
                            ensure_ascii=False,
                        ),
                    }
                )
                continue

            if name == ASK_HUMAN_TOOL and allow_ask_human:
                questions = _clean_questions(arguments.get("questions"))
                if not questions:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": json.dumps(
                                {"error": "questions 不能为空：给至少一条具体问题"},
                                ensure_ascii=False,
                            ),
                        }
                    )
                    continue
                trace.tool_calls.append(
                    ToolCallRecord(
                        turn=turn + 1,
                        name=name,
                        arguments=compact_arguments({"questions": questions}),
                        ok=True,
                        summary=_summarize({"questions": questions}),
                        elapsed_s=time.perf_counter() - call_started,
                    )
                )
                trace.outcome = "ask_user"
                trace.elapsed_s = time.perf_counter() - started
                return AgentResult(value=None, trace=trace, pending_questions=questions)

            if name == SUBMIT_TOOL:
                accepted = accept(arguments)
                if inspect.isawaitable(accepted):
                    accepted = await accepted
                value, issues = accepted
                ok = not issues
                record = ToolCallRecord(
                    turn=turn + 1,
                    name=name,
                    arguments=compact_arguments(arguments),
                    ok=ok,
                    summary=_summarize({"issues": issues} if issues else {"accepted": True}),
                    elapsed_s=time.perf_counter() - call_started,
                )
                trace.tool_calls.append(record)
                if ok:
                    trace.outcome = "accepted"
                    trace.elapsed_s = time.perf_counter() - started
                    return AgentResult(value=value, trace=trace)
                last_issues = issues
                payload: dict = {"ok": False, "issues": issues}
            else:
                tool = next((item for item in tools if item.name == name), None)
                if tool is None:
                    payload = {"error": f"没有这个工具：{name}"}
                    ok = False
                else:
                    payload = await _run_tool(tool, arguments)
                    ok = "error" not in payload
                    # 工具自己花了钱（工具内部又调了别的模型）也要计入本阶段
                    extra = payload.get("cost_usd") if isinstance(payload, dict) else None
                    if isinstance(extra, (int, float)):
                        trace.cost_usd += float(extra)
                trace.tool_calls.append(
                    ToolCallRecord(
                        turn=turn + 1,
                        name=name,
                        arguments=compact_arguments(arguments),
                        ok=ok,
                        summary=_summarize(payload),
                        elapsed_s=time.perf_counter() - call_started,
                    )
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(payload, ensure_ascii=False)[:6000],
                }
            )
        if reply.text:
            reasoning_texts.append(reply.text[:200])

    trace.outcome = "rejected"
    trace.elapsed_s = time.perf_counter() - started
    detail = "；".join(last_issues[:3]) or "模型没有调用提交工具"
    raise AgentError(f"{stage} 在 {trace.turns} 轮内未提交合格结果：{detail}", trace)
