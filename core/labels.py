"""从 Spec 里读出"标签"，决定 model 阶段追加哪几条示例。

标签是 Spec 里能确认的事实（0-1 变量、顺序、二次、时间、情景），不是对 LP/MILP 的猜测。"""

from __future__ import annotations

import re

# 顺序/析取：约束文本里出现这些词，说明需要"先后/不重叠"的写法
_ROUTING_HINT = re.compile(r"回路|路线|路径|访问|旅行|巡回|Hamilton|traveling|tour", re.IGNORECASE)
_SEQUENCE_HINT = re.compile(
    r"顺序|排序|先后|不重叠|互斥|排程|加工次序|调度|前置"
    r"|sequence|no overlap|ordering|schedul|permutation|makespan|precedence",
    re.IGNORECASE,
)

# 优先级：越靠前越"决定写法"，只取前两个
PRIORITY: tuple[str, ...] = ("quadratic", "sequence", "binary", "time", "stochastic")


def labels_from_spec(spec) -> tuple[str, ...]:
    """按优先级返回命中的标签（全部返回，调用方决定取几条）。"""
    structure = getattr(spec, "structure", None) or {}
    constraint_text = " ".join(str(c.get("text", "")) for c in spec.constraints)

    hit: set[str] = set()
    if structure.get("nonlinear"):
        hit.add("quadratic")
    if _SEQUENCE_HINT.search(constraint_text):
        hit.add("sequence")
    if structure.get("binary_vars") or any(
        str(v.get("domain", "")).strip().lower() in {"integer >= 0", "binary"}
        for v in spec.variables
    ):
        hit.add("binary")
    if structure.get("time_indexed"):
        hit.add("time")
    if structure.get("stochastic"):
        hit.add("stochastic")
    return tuple(tag for tag in PRIORITY if tag in hit)


# ---------------------------------------------------------------- 建模后判类型
# 类型是建模的产出：等 Model 出来之后再从**实际形态**判定，而不是建模前猜。
#
# 枚举只有 4 个（LP/MILP/QP/CP），因为它的唯一职责是**选求解器**。
# ILP 与 MILP 对 CBC 是同一件事，MIQP 与 QP 对 Gurobi 也是同一件事；
# 真正影响"能不能解"的是下面三个属性。


def _expr_analysis(expr: str, var_bases: set[str]) -> dict:
    """扫一遍表达式，取三样东西：变量相乘、max/min 带变量、以及乘积的系数名。"""
    import ast

    info: dict = {"products": [], "maxmin": [], "coefs": set()}
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return info

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            left = {n.id for n in ast.walk(node.left) if isinstance(n, ast.Name)}
            right = {n.id for n in ast.walk(node.right) if isinstance(n, ast.Name)}
            if (left & var_bases) and (right & var_bases):
                info["products"].append(ast.unparse(node))
                # 乘积旁边的非变量名字，可能就是系数矩阵
                info["coefs"] |= {n for n in left | right if n not in var_bases}
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"min", "max"}
        ):
            names = {
                n.id for arg in node.args for n in ast.walk(arg) if isinstance(n, ast.Name)
            }
            if names & var_bases:
                info["maxmin"].append(ast.unparse(node))
    return info


def _convex(objective: str, coefs: set[str], params: dict) -> bool | None:
    """二次目标是否凸：只有在"系数是数值矩阵"时能判定，否则 None。

    判据就是笔记里那条：x^T Q x 凸 ⟺ Q 半正定（只取对称部分）。
    """
    try:
        import numpy as np
    except ImportError:  # pragma: no cover — 环境问题
        return None

    for name in coefs:
        value = params.get(name)
        if not isinstance(value, (list, tuple)) or not value:
            continue
        if not all(isinstance(row, (list, tuple)) for row in value):
            continue
        try:
            matrix = np.array([[float(x) for x in row] for row in value], dtype=float)
        except (TypeError, ValueError):
            continue
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            continue
        sym = (matrix + matrix.T) / 2.0          # 二次型只看对称部分
        try:
            return bool(np.min(np.linalg.eigvalsh(sym)) >= -1e-9)
        except np.linalg.LinAlgError:            # pragma: no cover
            return None
    return None


def derive_class(built) -> tuple[str, dict]:
    """从 Model 的实际形态推出 (类型, 属性)。

    类型：QP（目标二次或约束非线性）> MILP（有整数）> LP。
    CP 不在这里判——它是建模风格的选择，由模型自己声明。
    """
    from checks import base_name

    var_bases = {base_name(str(v["symbol"])) for v in built.variables}
    obj_exprs = [str(o.get("expr", "")) for o in built.objectives or []]
    con_exprs = [str(c.get("expr", "")) for c in built.constraints or []]

    obj_info = [_expr_analysis(e, var_bases) for e in obj_exprs]
    con_info = [_expr_analysis(e, var_bases) for e in con_exprs]

    has_int = any(str(v["type"]) in {"integer", "binary"} for v in built.variables)
    pure_integer = bool(built.variables) and all(
        str(v["type"]) in {"integer", "binary"} for v in built.variables
    )

    quadratic = any(i["products"] for i in obj_info)
    nonlinear_in_constraint = any(
        i["products"] or i["maxmin"] for i in con_info
    ) or any(i["maxmin"] for i in obj_info)

    convex: bool | None
    if quadratic:
        coefs = set().union(*(i["coefs"] for i in obj_info))
        convex = _convex(" ".join(obj_exprs), coefs, built.resolved_params or {})
    else:
        convex = None

    flags = {
        "pure_integer": pure_integer,
        "convex": convex,
        "nonlinear_in_constraint": nonlinear_in_constraint,
    }

    if quadratic or nonlinear_in_constraint:
        return "QP", flags
    if has_int:
        return "MILP", flags
    return "LP", flags


def example_keys(spec, limit: int = 2) -> tuple[list[str], tuple[str, ...]]:
    """组示例键：base 打底 + 命中的标签取前 `limit` 个。"""
    labels = labels_from_spec(spec)
    return ["base", *labels[:limit]], labels
