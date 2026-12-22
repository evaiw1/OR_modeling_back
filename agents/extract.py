"""extract：把原文拆成「变量 / 参数 / 目标 / 约束」，只回答"有什么"。

参数值存字符串、隐含变量标 derived、每条约束带 vars。失败要拦：Spec 错了下游全错。

活跃入口是 `agents.extract_agent.aextract_agent`；这里提供数据结构、提示词与组装 helper。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import prompts
from checks.extract import check_extract
from runtime.json_parse import parse_json_object


class ExtractError(RuntimeError):
    """抽取失败：拿不到可用的 Spec。"""


def build_messages(
    question: str,
    feedback: str | None = None,
    answers: dict | None = None,
    rag_card: str | None = None,
) -> list[dict]:
    """system + 固定的几条 few-shot + 原文（+ 可选模式卡 + 用户补充 + 打回诊断）。

    不按"模型类型"挑示例：类型是建模的产出，不是输入。
    这几条覆盖的是**要识别的东西**——连续量、索引对象、矩阵参数、多期、情景。
    rag_card 只可能是去除了实体名和数值的结构摘要，不能替换固定示例。
    """
    messages: list[dict] = [{"role": "system", "content": prompts.system("extract")}]
    messages.extend(prompts.fewshot("extract", ["base"]))
    user = question
    if rag_card:
        user = (
            "【参考模式卡（只参考结构，禁止复用其中的实体名称、数值、参数或约束文本）】\n"
            f"{rag_card}\n\n"
            "【当前题目】\n"
            f"{question}"
        )
    if answers:
        # 用户补的数据和原文同等地位，可以直接进 parameters（来源标 assumption）
        lines = [f"- {name} = {value}" for name, value in answers.items()]
        user += "\n\n【用户补充的数据】\n" + "\n".join(lines)
    if feedback:
        user += "\n\n---\n" + feedback
    messages.append({"role": "user", "content": user})
    return messages


@dataclass
class Spec:
    """抽取结果。字段就是给下游 model 阶段的输入契约。"""

    reasoning: str = ""
    problem_kind: str = "optimization"
    objectives: list[dict] = field(default_factory=list)   # 多目标就有多条
    index_sets: dict = field(default_factory=dict)         # {"I": {"name":..., "members":[...]}}
    variables: list[dict] = field(default_factory=list)
    parameters: list[dict] = field(default_factory=list)
    constraints: list[dict] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    structure: dict = field(default_factory=dict)       # 结构标记，决定下游分支
    warnings: list[str] = field(default_factory=list)   # 校验时修复过的地方
    codes: list[str] = field(default_factory=list)      # 命中的校验码（EXxxx），便于统计
    usage: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def symbols(self) -> list[str]:
        """变量符号原样列表（含下标写法，如 `x[i][j]`）——下游按符号名对账。"""
        return [v["symbol"] for v in self.variables]




def spec_from_dict(data: dict, question: str = "") -> Spec:
    """按 extract 的规则把模型给的 dict 组装成 Spec。

    唯一检查入口是 `checks.extract.check_extract`（收集式）；这里只负责
    「有 error 就抛 ExtractError、把 codes/warnings 记到 Spec 上」。
    `_parse` 走「文本 → dict → 这里」；ExtractAgent 复用同一个 check_extract。
    """
    report = check_extract(data, question)
    errors = report.errors
    if errors:
        raise ExtractError("；".join(issue.message for issue in errors))
    spec: Spec = report.result
    spec.codes = [issue.code for issue in report.issues]
    spec.warnings = list(report.warnings)
    return spec


def _parse(raw: str, question: str = "") -> Spec:
    """解析 + 校验。规则都在 checks/extract.py，这里只负责组装。"""
    return spec_from_dict(parse_json_object(raw, error=ExtractError), question)
