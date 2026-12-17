"""表达式校验：把模型的 `expr` 当成受限 Python 子集来验。

只判三件事：语法能不能过 `ast.parse`、用到的节点在不在白名单、自由索引有没有来源。
**不碰** Spec 语义（哪些名字合法由调用方传入），也不做任何字符串修补——
修补在 `normalize`，这样两类改动不会互相影响。
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field


class ModelError(RuntimeError):
    """建模结果不可用（会带报错回灌重试一次）。"""


_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Subscript,
    ast.Compare, ast.Call, ast.GeneratorExp, ast.ListComp, ast.List, ast.Tuple,
    ast.comprehension, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd,
    ast.LtE, ast.GtE, ast.Eq, ast.Lt, ast.Gt,
)

_AGGREGATORS = {"sum", "min", "max"}


@dataclass
class ExprInfo:
    """一次表达式校验的产物。"""

    used: set[str] = field(default_factory=set)
    unknown: list[str] = field(default_factory=list)
    var_products: list[str] = field(default_factory=list)
    offset_indexes: list[str] = field(default_factory=list)
    literals: list[str] = field(default_factory=list)


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def validate_expr(
    expr: str,
    allowed: set[str],
    for_all: list[str] | None = None,
    symbols: set[str] | None = None,
    error_cls: type[Exception] = ModelError,
) -> ExprInfo:
    """校验表达式：语法白名单 + 名字白名单。未知名字不抛错（多半是叫法不同）。"""
    if not isinstance(expr, str) or not expr.strip():
        raise error_cls("expr 为空")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise error_cls(f"expr 不是合法的 Python 表达式：{expr!r}（{exc.msg}）") from exc

    local_names: set[str] = set(for_all or [])
    # 下标里的名字天然是自由索引（模型常漏写 for_all），不该被当成未知参数
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            for sub in ast.walk(node.slice):
                if isinstance(sub, ast.Name):
                    local_names.add(sub.id)
    targets: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.comprehension):
            for sub in ast.walk(node.target):
                targets.add(id(sub))
                if isinstance(sub, ast.Name):
                    local_names.add(sub.id)

    for node in ast.walk(tree):
        if id(node) in targets:
            continue
        if not isinstance(node, _ALLOWED_NODES):
            raise error_cls(f"expr 用了不允许的语法 {type(node).__name__}：{expr!r}")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id not in _AGGREGATORS
        ):
            raise error_cls(
                f"expr 里不能调用函数 {node.func.id}()：{expr!r}。"
                "相邻期间用下标 x[t-1]，其余用 sum/min/max 或拆成多条约束"
            )

    info = ExprInfo()
    used: set[str] = set()
    unknown: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in _AGGREGATORS or node.id in local_names:
                continue
            if node.id in allowed:
                used.add(node.id)
            else:
                unknown.append(node.id)
    info.used = used
    info.unknown = sorted(set(unknown))

    var_bases = symbols or set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mult)
            and _names_in(node.left) & var_bases
            and _names_in(node.right) & var_bases
        ):
            info.var_products.append(ast.unparse(node))
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.BinOp):
            info.offset_indexes.append(ast.unparse(node))
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and node.value not in (0, 1, -1)
        ):
            info.literals.append(ast.unparse(node))
    return info
