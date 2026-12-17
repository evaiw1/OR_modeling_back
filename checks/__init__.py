"""校验框架：统一 Issue、CheckReport 与 Context 的 error / fix / warn 动作。

默认 `Context.error()` 记一条错误后立即抛出（模型侧归一化仍用这个行为）；
`Context(strict=False)` 时只记录不抛——`check_extract` / `check_model` 用它一次收完所有问题。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

ERROR = "error"
FIXED = "fixed"
WARN = "warn"

_BASE_RE = re.compile(r"[A-Za-z_]\w*")


def base_name(symbol: str) -> str:
    """x[i][j] / x[3] / x → x。

    表达式和约束里引用变量时，索引写法经常和声明不一致（声明 x[i]，约束写 x[3]、
    或写 u[j] 而声明 u[i]），按基名比对才不会把同一变量当成"未声明"。
    """
    match = _BASE_RE.match(symbol.strip())
    return match.group(0) if match else symbol


@dataclass
class Issue:
    """一条校验结果。"""

    code: str          # EX01 / MD01 …
    level: str         # error | fixed | warn
    field: str         # variables / parameters / objectives / constraints / index_sets
    message: str
    hint: str = ""     # 怎么改（回灌时逐条带上）

    def as_text(self) -> str:
        """回灌用的一行文本：`[字段] 说明（怎么改：…）`。"""
        if self.hint:
            return f"[{self.field}] {self.message}（怎么改：{self.hint}）"
        return f"[{self.field}] {self.message}"

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "level": self.level,
            "field": self.field,
            "message": self.message,
            "hint": self.hint,
        }


@dataclass
class CheckReport:
    """一个阶段产出的统一检查报告：能不能用 / 哪里错 / 要不要问用户。

    - `errors` 非空 → 回灌重试（或抛错）
    - `issues` 里 `level=fixed/warn` → 只记录，不影响流程
    - `blocked` → 停下来问用户（`questions` 是问什么），不重试
    """

    result: Any = None
    issues: list[Issue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    blocked: bool = False
    questions: list[str] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == ERROR]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        """给工具/接口用的可序列化版本（不含 result）。"""
        return {
            "ok": self.ok,
            "blocked": self.blocked,
            "issues": [issue.as_dict() for issue in self.issues],
            "warnings": list(self.warnings),
            "questions": list(self.questions),
        }


def format_issues(issues: list[Any]) -> str:
    """把问题拼成一段可以回灌给模型的说明（每条带位置与怎么改）。"""
    lines = "\n".join(f"- {issue.as_text()}" for issue in issues)
    return "上一版结果有这些问题，请修正后重新输出完整 JSON：\n" + lines


def issue_texts(issues: list[Any]) -> list[str]:
    """只要文本（给 `SolveResult.issues` / 批跑 JSON 这类要序列化的地方）。"""
    return [issue.as_text() for issue in issues]


@dataclass
class Context:
    """规则之间传递状态的唯一载体。"""

    data: dict                                  # 模型原始输出
    result: Any = None                          # 正在组装的 Spec / Model
    error_cls: type[Exception] = RuntimeError   # 抛错时用的异常类
    meta: dict = field(default_factory=dict)    # 额外输入（如原始问题）
    issues: list[Issue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)   # 直接写进 Spec.warnings 的文案
    strict: bool = True                         # False = 只记录不抛（一次收完所有问题）

    # ---------------------------------------------------------------- 三类动作
    def error(self, code: str, field_name: str, message: str, hint: str = "") -> None:
        """记一条错误；`strict=True` 时立即抛出（保持"第一个错误就中断"的旧行为）。"""
        self.issues.append(Issue(code, ERROR, field_name, message, hint))
        if self.strict:
            raise self.error_cls(message)

    def fix(self, code: str, field_name: str, message: str, hint: str = "") -> None:
        """记一条修正，同时写进 warnings。"""
        self.issues.append(Issue(code, FIXED, field_name, message, hint))
        self.warnings.append(message)

    def warn(self, code: str, field_name: str, message: str, hint: str = "") -> None:
        """记一条告警，写进 warnings。"""
        self.issues.append(Issue(code, WARN, field_name, message, hint))
        self.warnings.append(message)

    # ---------------------------------------------------------------- 查询
    def codes(self, level: str | None = None) -> list[str]:
        """本次校验命中的错误码（按出现顺序，可重复）。

        `level` 可选 `error` / `fixed` / `warn`：按动作过滤，例如只看
        「自动修过哪些」就传 `fixed`。码表只有 5 个（EX01/02、MD01~03）。
        """
        return [i.code for i in self.issues if level is None or i.level == level]
