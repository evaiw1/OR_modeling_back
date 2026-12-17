"""model 的归一化：把模型写出来的样子掰成下游能用的样子，**不是校验**。

能修就修并留痕（`ctx.fix` 记 MD02），修不了留给校验报错。"""

from __future__ import annotations

import ast
import re

from checks import Context, base_name
from checks.expr import validate_expr
from core.constants import OBJECTIVE_KINDS, ROLES, VAR_TYPES

_TIME_LABEL = re.compile(r"\[\s*(\d{1,2}:\d{2})\s*\]")


def quote_time_labels(expr: str) -> tuple[str, list[str]]:
    """把 x[2:00] 补成 x['2:00']。返回 (新表达式, 补过的标签)。"""
    labels: list[str] = []

    def _sub(match: re.Match) -> str:
        labels.append(match.group(1))
        return f"['{match.group(1)}']"

    return _TIME_LABEL.sub(_sub, expr), labels


def quote_member_labels(
    expr: str, members: set[str], keep: set[str]
) -> tuple[str, list[str]]:
    """把下标的成员名包成字符串：nutrient[i][protein] → nutrient[i]['protein']。"""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return expr, []

    quoted: list[str] = []

    class _Quote(ast.NodeTransformer):
        def visit_Subscript(self, node: ast.Subscript) -> ast.Subscript:
            self.generic_visit(node)
            slice_node = node.slice
            if (
                isinstance(slice_node, ast.Name)
                and slice_node.id in members
                and slice_node.id not in keep
            ):
                quoted.append(slice_node.id)
                node.slice = ast.Constant(value=slice_node.id)
            return node

    new_tree = ast.fix_missing_locations(_Quote().visit(tree))
    if not quoted:
        return expr, []
    return ast.unparse(new_tree), sorted(set(quoted))


def infer_for_all(
    expr: str, index_sets: dict, declared: set[str], existing: list[str]
) -> list[str]:
    """模型漏写 for_all 时，按「下标名 ↔ 集合名/别名」把自由索引补上。

    `sum(x[w][c] for c in C) <= capacity[w]` 里的 w 没有 for_all，
    下游绑不上它就没法代回验算；能对上集合就补，对不上就不动。
    """
    import ast as _ast

    known = {str(item).partition(" in ")[0].strip() for item in existing} | declared
    try:
        tree = _ast.parse(expr, mode="eval")
    except SyntaxError:
        return []

    names: list[str] = []
    for node in _ast.walk(tree):
        if (
            isinstance(node, _ast.Subscript)
            and isinstance(node.slice, _ast.Name)
            and node.slice.id not in known
            and node.slice.id not in names
        ):
            names.append(node.slice.id)

    inferred: list[str] = []
    for name in names:
        for set_name, item in (index_sets or {}).items():
            label = str((item or {}).get("name") or set_name)
            aliases = {str(a) for a in ((item or {}).get("aliases") or [])}
            if name.lower() in {set_name.lower(), label.lower(), *(a.lower() for a in aliases)}:
                inferred.append(f"{name} in {set_name}")
                break
    return inferred


def _variables(ctx: Context) -> None:
    out: list[dict] = []
    seen: set[str] = set()
    for v in ctx.data.get("variables") or []:
        if not isinstance(v, dict) or not v.get("symbol"):
            continue
        symbol = str(v["symbol"]).strip()
        vtype = str(v.get("type", "")).strip().lower()
        if vtype not in VAR_TYPES:
            ctx.error(
                "MD01",
                "variables",
                f"变量 {symbol} 的 type 非法：{vtype!r}",
                hint="type 只能是 continuous / integer / binary",
            )
        role = str(v.get("role", "decision")).strip().lower()
        if role not in ROLES:
            role = "decision"
        if symbol in seen:
            continue
        seen.add(symbol)
        out.append(
            {
                "symbol": symbol,
                "type": vtype,
                "bounds": str(v.get("bounds", "")).strip(),
                "role": role,
                "why": str(v.get("why", "")).strip(),
                "meaning": str(v.get("meaning", "")).strip(),
            }
        )
    if not out:
        ctx.error(
            "MD01",
            "variables",
            "变量为空：模型至少要有一个变量",
            hint="按 Spec.variables 逐个写进 variables",
        )
    ctx.result.variables = out


def _as_set(value: object) -> dict:
    """归一化集合写法：`"城市"` 与 `{"name": ..., "members": [...]}`，并保留 `count`。"""
    if isinstance(value, dict):
        members = [str(m) for m in (value.get("members") or []) if str(m).strip()]
        count = 0
        raw_count = value.get("count")
        if not members and isinstance(raw_count, (int, float)) and raw_count > 0:
            count = int(raw_count)
        out: dict = {"name": str(value.get("name") or ""), "members": members}
        if count:
            out["count"] = count
        return out
    return {"name": str(value or ""), "members": []}


def _index_sets(ctx: Context) -> None:
    """集合表：Spec 的为准，但**保留模型自创的子集**（TSP 的"非起点城市"就靠它）。"""
    spec_raw = getattr(ctx.meta["spec"], "index_sets", None) or {}
    merged: dict[str, dict] = {str(name): _as_set(item) for name, item in spec_raw.items()}

    for name, item in (ctx.data.get("index_sets") or {}).items():
        key = str(name).strip()
        if not key:
            continue
        incoming = _as_set(item)
        if key in merged:
            # Spec 已有：只补说明，成员仍以 Spec 为准（避免模型改成员）
            if not merged[key]["name"]:
                merged[key]["name"] = incoming["name"]
        else:
            # 模型自创的子集：原样收下
            merged[key] = incoming
            if incoming["members"]:
                ctx.warn("MD02", "index_sets", f"模型新增子集 {key}={incoming['members'][:4]}")
    ctx.result.index_sets = merged


def _norm_label(text: str) -> str:
    """只留字母数字并转小写：`x_1` → `x1`，`A-1` → `a1`。"""
    return re.sub(r"[^0-9a-z]", "", str(text).lower())


def match_member(key: str, members: list) -> str | None:
    """把键对齐到集合成员；对不上返回 None。

    规则刻意保守：
    - 归一化后完全相同 → 命中（`x_1` ↔ `1` 不算，见下）
    - 键以成员结尾、且前缀是纯字母、且本身不是成员 → 命中（`x1`/`rent1` ↔ `1`）
    - 前缀里含数字一律不认（`x10` ↔ `0` 会被前缀 `x1` 挡掉）
    - 前缀本身是成员时也不认（`ab` 不会因为以 `b` 结尾就被当成 `b`）
    """
    k = _norm_label(key)
    for member in members:
        if k == _norm_label(member):
            return str(member)
    for member in members:
        m = _norm_label(member)
        if m and k.endswith(m):
            prefix = k[: len(k) - len(m)]
            if prefix and prefix.isalpha() and prefix not in {_norm_label(x) for x in members}:
                return str(member)
    return None


def align_keys(value: object, members: list) -> tuple[object, list[str]]:
    """把 dict 的键对齐到成员；返回 (新值, 改动说明)。"""
    if not members or not isinstance(value, dict):
        return value, []
    out: dict = {}
    changed: list[str] = []
    for key, item in value.items():
        target = match_member(str(key), members)
        if target is not None and target != str(key):
            changed.append(f"{key}→{target}")
            out[target] = item
        else:
            out[str(key)] = item
    return out, changed


def _align_at_depth(value: object, members: list, depth: int) -> tuple[object, list[str]]:
    """在第 depth 层对齐键：depth=0 就地对齐，depth>0 先往里走这么多层。"""
    if depth == 0:
        return align_keys(value, members)
    if not isinstance(value, dict):
        return value, []
    changed: list[str] = []
    for key, inner in list(value.items()):
        value[key], step = _align_at_depth(inner, members, depth - 1)
        changed += step
    return value, changed


def align_param(value: object, index: list, index_sets: dict) -> tuple[object, list[str]]:
    """按参数声明的 index 逐维对齐：第 d 维就在第 d 层换个键。

    原来写死"第一维 + 第二维"，三维参数静默不处理；改成「第 d 维下沉 d 层」后维数不再受限，
    1~2 维的结果与之前逐字一致。
    """
    changed: list[str] = []
    for depth, set_name in enumerate(index):
        members = (index_sets.get(set_name) or {}).get("members") or []
        if not members:
            break
        value, step = _align_at_depth(value, members, depth)
        changed += step
    return value, changed


def _resolved_params(ctx: Context) -> None:
    """参数表：expr 认得出的名字都来自这里，漏了就会全被当成未知量。"""
    raw = ctx.data.get("resolved_params") or {}
    ctx.result.resolved_params = (
        {str(k).strip(): v for k, v in raw.items() if str(k).strip()}
        if isinstance(raw, dict)
        else {}
    )

    # 键的写法要和集合成员一致（x1 ↔ 1），否则 code 生成的 dict 与约束对不上
    spec = ctx.meta.get("spec")
    if spec is None:
        return
    index_sets = getattr(spec, "index_sets", {}) or {}
    declared = {p["name"]: p for p in (getattr(spec, "parameters", []) or [])}
    for name, value in list(ctx.result.resolved_params.items()):
        param = declared.get(name)
        if not param or not param.get("index"):
            continue
        aligned, changed = align_param(value, list(param["index"]), index_sets)
        if changed:
            ctx.result.resolved_params[name] = aligned
            ctx.fix("MD02", "resolved_params", f"参数 {name} 的键已对齐集合成员：{changed[:3]}")


def _gaps(ctx: Context) -> None:
    out: list[dict] = []
    for g in ctx.data.get("gaps") or []:
        if not isinstance(g, dict) or not g.get("name"):
            continue
        out.append(
            {
                "name": str(g["name"]).strip(),
                "needed_by": str(g.get("needed_by", "")).strip(),
                "can_assume": bool(g.get("can_assume", True)),
                "suggested": str(g.get("suggested", "")).strip(),
                "why": str(g.get("why", "")).strip(),
            }
        )
    ctx.result.gaps = out


def _objectives(ctx: Context) -> None:
    if getattr(ctx.meta["spec"], "problem_kind", "") == "feasibility":
        ctx.result.objectives = []
        return
    allowed, var_bases = _allowed(ctx)
    raw = ctx.data.get("objectives")
    if raw is None:
        single = ctx.data.get("objective")
        raw = [single] if isinstance(single, dict) else []

    out: list[dict] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind", "minimize")).strip().lower()
        if kind not in OBJECTIVE_KINDS:
            kind = "minimize"
        expr = _fix_expr(ctx, str(item.get("expr", "")).strip(), "objective", allowed, [], var_bases)
        if expr:
            out.append({"kind": kind, "expr": expr, "source": str(item.get("source", "")).strip()})
    if not out and getattr(ctx.meta["spec"], "problem_kind", "") == "optimization":
        # 没有目标式的"优化题"下游只能写出空壳代码，属于数据不可用
        ctx.error(
            "MD01",
            "objectives",
            "optimization 题但没给出目标：cards 为空",
            hint="给 objectives 写 expr（一个目标一条）",
        )
    ctx.result.objectives = out


def _constraints(ctx: Context) -> None:
    allowed, var_bases = _allowed(ctx)
    out: list[dict] = []
    for c in ctx.data.get("constraints") or []:
        if not isinstance(c, dict) or not c.get("expr"):
            continue
        name = str(c.get("name", "")).strip()
        expr_raw = str(c["expr"]).strip()
        for_all = [str(x).strip() for x in (c.get("for_all") or []) if str(x).strip()]
        if not for_all:
            # 漏写 for_all 时按集合名/别名补，否则下游绑不上自由索引
            declared = set(allowed) | {base_name(v["symbol"]) for v in ctx.result.variables}
            for_all = infer_for_all(expr_raw, getattr(ctx.meta.get("spec"), "index_sets", None) or {},
                                    declared, [])
            if for_all:
                ctx.fix("MD02", "constraints", f"约束 {name} 缺 for_all，已按集合补上：{for_all}")
        # 只把自由索引名交给表达式校验；"i in N" 里的集合限定由 code/review 处理
        free_names = [entry.partition(" in ")[0].strip() for entry in for_all]
        expr = _fix_expr(ctx, str(c["expr"]).strip(), name, allowed, free_names, var_bases)
        out.append(
            {
                "name": name,
                "expr": expr,
                "vars": _match_symbols(c.get("vars") or [], ctx.result.variables),
                "for_all": for_all,
                "split_from": str(c.get("split_from", "")).strip(),
                "source": str(c.get("source", "")).strip(),
            }
        )
    ctx.result.constraints = out


def _fix_expr(
    ctx: Context, expr: str, where: str, allowed: set[str], for_all: list[str], var_bases: set[str]
) -> str:
    """修下标 → 校验语法 → 记未知名字。返回可用的表达式。"""
    if not expr:
        return ""
    expr, quoted = quote_time_labels(expr)
    if quoted:
        ctx.fix("MD02", "expr", f"{where} 的下标是时间标签，已补引号：{quoted}")

    # 成员名裸写（nutrient[i][protein]）会被当成变量 → 补引号
    spec_sets = getattr(ctx.meta.get("spec"), "index_sets", None) or {}
    members = {
        str(m) for item in spec_sets.values() for m in (item.get("members") or [])
    }
    keep = set(allowed) | {base_name(v["symbol"]) for v in ctx.result.variables} | set(for_all)
    expr, labelled = quote_member_labels(expr, members, keep)
    if labelled:
        ctx.fix("MD02", "expr", f"{where} 的下标是集合成员，已补引号：{labelled}")
    try:
        info = validate_expr(expr, allowed, for_all, var_bases, error_cls=ctx.error_cls)
    except Exception as exc:  # noqa: BLE001 — 统一转成 MD01 的语义
        ctx.error(
            "MD01",
            "expr",
            str(exc),
            hint="修正表达式语法/白名单（只用 model 提示词里约定的 Python 子集）",
        )
        info = None
    if info is not None:
        for name in info.unknown:
            ctx.meta.setdefault("unknown", {}).setdefault(name, where)
    return expr


def _spec_of(ctx: Context):
    return ctx.meta["spec"]


def _allowed(ctx: Context) -> tuple[set[str], set[str]]:
    bases = {base_name(v["symbol"]) for v in ctx.result.variables}
    allowed = bases | set(ctx.result.resolved_params) | set(ctx.result.index_sets)
    return allowed, bases


def _match_symbols(declared: object, variables: list[dict]) -> list[str]:
    by_base = {base_name(v["symbol"]): v["symbol"] for v in variables}
    out: list[str] = []
    for raw in declared if isinstance(declared, (list, tuple)) else []:
        text = str(raw).strip()
        if text:
            out.append(by_base.get(base_name(text), text))
    return out


def _size(ctx: Context) -> None:
    members = {
        str(name): list((spec_set or {}).get("members") or [])
        for name, spec_set in (getattr(_spec_of(ctx), "index_sets", None) or {}).items()
    }
    symbols = {"nvars": len(ctx.result.variables), "ncons": len(ctx.result.constraints)}
    expanded = {"nvars": 0, "ncons": 0}
    for var in ctx.result.variables:
        expanded["nvars"] += _expand(str(var["symbol"]), members)
    for con in ctx.result.constraints:
        count = 1
        for name in con.get("for_all") or []:
            count *= max(len(members.get(str(name), [])), 1)
        expanded["ncons"] += count
    ctx.result.size = {"symbols": symbols, "expanded": expanded}


def _expand(symbol: str, members: dict[str, list]) -> int:
    lower = {str(k).lower(): v for k, v in members.items()}
    count = 1
    for name in re.findall(r"\[([^\]]+)\]", symbol):
        size = len(members.get(name) or lower.get(name.lower()) or [])
        if not size:
            return 1
        count *= size
    return count
