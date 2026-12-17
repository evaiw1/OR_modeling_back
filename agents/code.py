"""agent 4 · code：代码阶段的数据结构、提示词与解析 helper。

活跃入口是 `agents.code_agent.acode_agent`；求解器由 `solvers.pick(model_class)` 决定，
提示词只注入当前后端的 API 卡。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import prompts
from agents.model import Model
from runtime.sandbox import RunResult
from runtime.solvers import Solver


class CodeError(RuntimeError):
    """编码阶段失败：拿不到可运行的代码。"""


@dataclass
class CodeResult:
    """编码阶段的结果。"""

    code: str = ""
    solver: str = ""
    run: RunResult = field(default_factory=RunResult)
    attempts: int = 0
    reasoning: str = ""
    logs: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def ok(self) -> bool:
        """代码跑通了（沙箱返回 `ok`）。**不代表解对**——对不对由 `judge.review` 判。"""
        return self.run.ok


def _model_to_prompt(built: Model) -> str:
    """把 Model 渲染成 code agent 能直接照抄的清单。"""
    lines = [f"model_class={built.model_class}", ""]

    lines.append("## 变量")
    for v in built.variables:
        lines.append(
            f"- {v['symbol']}  type={v['type']}  bounds={v['bounds'] or '默认'}  "
            f"role={v['role']}  {v.get('meaning', '')}"
        )
    if built.index_sets:
        # 集合要连成员一起给：code 建 dict、for_all 展开都靠它；子集（如"非起点"）也要能看到
        shown = []
        for name, item in built.index_sets.items():
            if isinstance(item, dict):
                members = [str(m) for m in (item.get("members") or [])]
                label = item.get("name") or name
                count = item.get("count")
                if members:
                    shown.append(f"{name}({label})={members}")
                elif count:
                    # 只有个数：下标按 1..N 生成，别自己编名字
                    shown.append(f"{name}({label}) 共 {int(count)} 个，下标用 1..{int(count)}")
                else:
                    shown.append(f"{name}({label})")
            else:
                shown.append(f"{name}({item})")
        lines.append("index_sets: " + "; ".join(shown))

    if built.resolved_params:
        lines.append("")
        lines.append("## 参数（数值直接用）")
        for k, val in built.resolved_params.items():
            lines.append(f"- {k} = {val!r}")

    if built.objectives:
        lines.append("")
        lines.append("## 目标")
        for i, obj in enumerate(built.objectives):
            lines.append(f"- [{obj['kind']}] 目标{i}：{obj['expr']}")

    lines.append("")
    lines.append("## 约束")
    for c in built.constraints:
        extra = f"  for_all={c['for_all']}" if c.get("for_all") else ""
        lines.append(f"- {c['name']}：{c['expr']}{extra}")

    if built.gaps:
        lines.append("")
        lines.append("## 缺失参数（不要瞎猜，常量写 0 并加 TODO 注释）")
        for g in built.gaps:
            lines.append(f"- {g['name']}（用于 {g['needed_by']}）：{g.get('why', '')}")

    if built.multi_objective:
        lines.append("")
        lines.append(f"## 多目标：{built.multi_objective}")
    return "\n".join(lines)


def build_messages(built: Model, solver: Solver, feedback: str | None = None) -> list[dict]:
    """system（含当前后端 API 卡）+ 该后端示例 + 模型清单。"""
    messages: list[dict] = [{"role": "system", "content": prompts.system("code", API_CARD=solver.card)}]
    # 新后端可能还没有专属示例，退回 generic 那组，避免静默变成零 few-shot
    keys = prompts.example_keys("code", [solver.key]) or prompts.example_keys(
        "code", ["pulp_cbc"]
    )
    messages.extend(prompts.fewshot("code", keys))
    user = f"用 {solver.label} 把下面这个模型写成可运行代码：\n\n" + _model_to_prompt(built)
    if feedback:
        user += "\n\n---\n上一轮运行失败，请修正：\n" + feedback
    messages.append({"role": "user", "content": user})
    return messages


def _strip_fence(text: str) -> str:
    """模型可能把代码包在 ```python 里，取出来。"""
    fence = "```"
    if fence not in text:
        return text.strip()
    start = text.find(fence)
    body_start = text.find("\n", start)
    end = text.rfind(fence)
    if body_start == -1 or end <= body_start:
        return text.strip()
    return text[body_start + 1 : end].strip()


def _feedback(run: RunResult) -> str:
    """把沙箱结果整理成"能指导修改"的一段话。"""
    kind = run.error_type or "unknown"
    hint = {
        "syntax": "语法错，检查括号/缩进/中文标点。",
        "dependency": "模块找不到，只能 import 当前求解器的库。",
        "runtime": "运行时异常，看下面的 traceback 定位到具体行。",
        "semantic": "代码跑完了但没打印约定的结果 JSON，检查最后一行 print。",
        "contract": "代码跑通了，但变量取值没放进约定的字段。",
        "timeout": "超时，检查死循环或规模过大。",
    }.get(kind, "")
    tail = (run.stderr or run.stdout or "").strip()[-1500:]
    return f"错误类型：{kind}。{hint}\n\n{tail}"

