"""model 的校验：统一入口 `check_model(data, spec) -> CheckReport`。

① 归一化 + MD01~03（`checks/normalize.py` / `checks/expr.py`，收集式一次收完所有问题）
② 参数搬运：Spec 的纯数字参数覆盖 `resolved_params`
③ 派生 model_class / size（计算，不报码）
④ 结构性检查（原 verify_model）：目标条数、约束为空、resolved_params 空却在用、MTZ、for_all 未声明集合

`build_model`、`check_model` 工具、`submit_result` accept、`pipeline`、图节点都调这一个入口。

MD01 表达式非法 → 回灌重试；MD02 下标/标签需修复 → 归一化；MD03 用到 Spec 没给的量 → 记 gaps。"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING, Any

from checks import ERROR, CheckReport, Context, Issue
from checks.normalize import (
    _constraints,
    _gaps,
    _index_sets,
    _objectives,
    _resolved_params,
    _size,
    _variables,
)

if TYPE_CHECKING:
    from agents.extract import Spec
    from agents.model import Model


def rule_exprs(ctx: Context) -> None:
    """MD01 MD02 MD03：变量与表达式（形状、语法、下标修复、未知名字）"""
    _variables(ctx)
    _index_sets(ctx)
    _resolved_params(ctx)      # 没有它，expr 里的参数全成了"未知名字"→ 全进 gaps
    _gaps(ctx)
    _objectives(ctx)
    _constraints(ctx)
    _unknown_to_gaps(ctx)


def rule_derive(ctx: Context) -> None:
    """派生 model_class 与 size（计算，不报码）"""
    from core.labels import derive_class

    derived, flags = derive_class(ctx.result)
    structure = getattr(ctx.meta["spec"], "structure", None) or {}
    if structure.get("nonlinear") and derived in {"LP", "MILP"}:
        derived = "QP"
    ctx.result.derived_class = derived
    ctx.result.flags = flags
    ctx.result.model_class = derived        # 求解器按实际形态选，不按模型自报
    _size(ctx)


def _unknown_to_gaps(ctx: Context) -> None:
    """MD03 表达式里用到、但 Spec 没提供的名字 → 记进 gaps。"""
    seen = {g["name"] for g in ctx.result.gaps}
    for name, where in (ctx.meta.get("unknown") or {}).items():
        if name in seen:
            continue
        seen.add(name)
        ctx.result.gaps.append(
            {
                "name": name,
                "needed_by": where,
                "can_assume": True,
                "suggested": "",
                "why": "expr 里用到了，但 Spec 没有同名参数（可能是矩阵/向量形式或叫法不同）",
            }
        )
        ctx.warn("MD03", "expr", f"expr 用到了 Spec 未提供的量 {name}（{where}），已记入 gaps")


# ====================================================================== 参数搬运

def _numeric_value(value: object) -> float | list | None:
    """能原样当数字用时返回数值化结果，否则返回 `None`。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("%"):        # 百分比要换算，交给模型
            return None
        try:
            return float(text)
        except ValueError:
            return None
    if isinstance(value, (list, tuple)):
        out = [_numeric_value(item) for item in value]
        if any(item is None for item in out):
            return None
        return out
    return None


def _same_shape(left: object, right: object) -> bool:
    """两个值结构是否可比：都是标量、或同为等长列表。"""
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(_same_shape(a, b) for a, b in zip(left, right))
    return isinstance(left, list) == isinstance(right, list)


def _carry_numeric_params(spec: Spec, built: Model) -> None:
    """把 Spec 里已是纯数字的参数覆盖进 `resolved_params`。

    `resolved_params` 两种形态都合法：按成员名索引的 dict、或等长的嵌套 list。
    模型写哪种就保留哪种，但**值一律以 Spec 为准**：
    - dict 形态 → 按 Spec 的 index_sets 成员顺序把数值重建成同样的 dict 再比对；
    - list 形态 → 形状一致才比对/覆盖（形状对不上说明没法安全覆盖，保持原样）。
    """
    index_sets = spec.index_sets or {}
    for param in spec.parameters:
        name = str(param.get("name") or "").strip()
        if not name:
            continue
        numeric = _numeric_value(param.get("value"))
        if numeric is None:
            continue
        if name not in built.resolved_params:
            built.resolved_params[name] = numeric
            continue
        current = built.resolved_params[name]
        expected: object = numeric
        if isinstance(current, dict):
            index = list(param.get("index") or [])
            members = (
                [str(m) for m in ((index_sets.get(index[0]) or {}).get("members") or [])]
                if len(index) == 1
                else []
            )
            if not members or not isinstance(numeric, list) or len(members) != len(numeric):
                continue  # 转不成按成员名索引的形态（多维/无成员名/长度对不上），不冒险覆盖
            expected = {str(m): v for m, v in zip(members, numeric)}
        elif not _same_shape(current, numeric):
            continue
        if current == expected:
            continue
        built.warnings.append(f"参数 {name} 以 Spec 的原始数值为准，模型抄写的不一致")
        built.resolved_params[name] = expected


# ====================================================================== 结构性检查（原 verify_model）

_PARAM_NAME = re.compile(r"[A-Za-z_]\w*")
_MTZ = re.compile(r"^\s*\w+\[\w+\]\s*-\s*\w+\[\w+\]\s*\+")


def _proper_subsets(built: Model) -> set[str]:
    """哪些集合是"别的集合的真子集"（如"非起点城市" ⊂ "城市"）。"""
    members = {
        name: {str(m) for m in (item.get("members") or [])}
        for name, item in (built.index_sets or {}).items()
        if isinstance(item, dict) and (item.get("members") or [])
    }
    subsets: set[str] = set()
    for name, mine in members.items():
        for other, theirs in members.items():
            if name != other and mine < theirs:
                subsets.add(name)
                break
    return subsets


def _declared_sets(built: Model) -> set[str]:
    """index_sets 的键与 name（统一小写）。"""
    sets = built.index_sets if isinstance(built.index_sets, dict) else {}
    declared = {str(name).lower() for name in sets}
    declared |= {
        str(item.get("name")).lower()
        for item in sets.values()
        if isinstance(item, dict) and item.get("name")
    }
    return declared


def _for_all_issues(built: Model) -> list[Issue]:
    """`for_all: ["t in T2"]` 里的 T2 必须真的声明在 index_sets 里。"""
    declared = _declared_sets(built)
    issues: list[Issue] = []
    reported: set[str] = set()
    for con in built.constraints:
        for raw in con.get("for_all") or []:
            _, _, set_name = str(raw).partition(" in ")
            set_name = set_name.strip()
            if not set_name or set_name.lower() in declared or set_name in reported:
                continue
            reported.add(set_name)
            issues.append(
                Issue(
                    "MV01",
                    ERROR,
                    "for_all",
                    f"约束 {con.get('name')} 的 for_all 引用了集合 {set_name}，"
                    "但 index_sets 里没有它",
                    hint=(
                        f'先在 index_sets 里声明 "{set_name}"（成员取自 Spec 已有的集合），'
                        "再用它写 for_all；不要引用没声明的名字"
                    ),
                )
            )
    return issues


def _iter_set_issues(built: Model) -> list[Issue]:
    """`sum(x[i] for i in S)` 里的迭代集合 S 必须声明在 index_sets 里。"""
    declared = _declared_sets(built)
    issues: list[Issue] = []
    reported: set[tuple[str, str]] = set()
    for con in built.constraints:
        expr = str(con.get("expr", ""))
        if not expr:
            continue
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            continue                         # 语法错由 MD01 报
        for node in ast.walk(tree):
            if not isinstance(node, (ast.GeneratorExp, ast.ListComp)):
                continue
            for gen in node.generators:
                if not isinstance(gen.iter, ast.Name) or gen.iter.id.lower() in declared:
                    continue
                key = (str(con.get("name")), gen.iter.id)
                if key in reported:
                    continue
                reported.add(key)
                issues.append(
                    Issue(
                        "MV01",
                        ERROR,
                        "expr",
                        f"约束 {con.get('name')} 的表达式迭代集合 {gen.iter.id} "
                        "未在 index_sets 声明",
                        hint=(
                            f'先在 index_sets 里声明 "{gen.iter.id}"（成员取自 Spec 已有的集合），'
                            "再用于 sum(... for ... in 集合)"
                        ),
                    )
                )
    return issues


_LABEL_SPLIT = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]+")


def _spec_member_units(spec: Spec) -> set[str]:
    units: set[str] = set()
    for item in (getattr(spec, "index_sets", None) or {}).values():
        if not isinstance(item, dict):
            continue
        for member in item.get("members") or []:
            text = str(member).strip()
            if text:
                units.add(text)
    return units


def _spec_composite_depths(spec: Spec) -> set[int]:
    """Spec 里已经用分隔符枚举的复合标签有几段（如边的 0-1 是 2 段）。"""
    depths: set[int] = set()
    for item in (getattr(spec, "index_sets", None) or {}).values():
        if not isinstance(item, dict):
            continue
        for member in item.get("members") or []:
            parts = [part for part in _LABEL_SPLIT.split(str(member)) if part]
            if len(parts) > 1:
                depths.add(len(parts))
    return depths


def _member_from_spec(member: str, units: set[str], composite_depths: set[int] | None = None) -> bool:
    """成员是 Spec 成员，或由 Spec 成员用分隔符组合出的下标（如 0-1）。

    Spec 已有同段数的复合标签集合时，模型必须直接使用其中的成员，
    不能自己拼出 Spec 里不存在的边（如 A_in6 里的 3-6）。
    """
    text = member.strip()
    if not text:
        return False
    if text in units:
        return True
    parts = [part for part in _LABEL_SPLIT.split(text) if part]
    if len(parts) <= 1:
        return False
    if composite_depths and len(parts) in composite_depths:
        return False
    return all(part in units for part in parts)


def _subset_member_issues(built: Model, spec: Spec) -> list[Issue]:
    """模型自创子集的成员必须来自 Spec 已有集合。"""
    units = _spec_member_units(spec)
    if not units:
        return []
    composite_depths = _spec_composite_depths(spec)
    spec_keys = {str(key) for key in (getattr(spec, "index_sets", None) or {})}
    issues: list[Issue] = []
    for key, item in (built.index_sets or {}).items():
        if str(key) in spec_keys or not isinstance(item, dict):
            continue
        members = [str(member) for member in (item.get("members") or []) if str(member).strip()]
        if not members:
            continue
        bad = [member for member in members if not _member_from_spec(member, units, composite_depths)]
        if not bad:
            continue
        issues.append(
            Issue(
                "MV01",
                ERROR,
                "index_sets",
                f"模型新增子集 {key} 的成员 {bad[:4]} 不在 Spec 集合成员中，"
                "也不是 Spec 成员组合出的下标（如 0-1）",
                hint=(
                    "子集成员必须来自 Spec 已有集合；组合下标可保留，"
                    "但每一段都必须是 Spec 成员，且 Spec 已有同类复合标签时必须直接使用"
                ),
            )
        )
    return issues


def _sequence_shape(value: object) -> list[int] | None:
    """嵌套 list 的等长维度；不规整返回 None。"""
    if not isinstance(value, (list, tuple)):
        return []
    if not value:
        return [0]
    children = [_sequence_shape(item) for item in value]
    if any(shape is None for shape in children):
        return None
    first = children[0]
    if first is None or any(shape != first for shape in children):
        return None
    return [len(value), *first]


def _param_dimensions(spec: Spec, param: dict) -> list[list[str]] | None:
    """返回参数的逐维成员；Spec 没给全成员或参数值形状不完整时返回 None。"""
    index = list(param.get("index") or [])
    if not index:
        return None
    index_sets = getattr(spec, "index_sets", None) or {}
    dimensions: list[list[str]] = []
    for set_name in index:
        item = index_sets.get(set_name)
        if not isinstance(item, dict):
            return None
        members = [str(member) for member in (item.get("members") or [])]
        if not members:
            return None
        dimensions.append(members)
    expected = [len(members) for members in dimensions]
    if _sequence_shape(param.get("value")) != expected:
        return None
    return dimensions


def _shape_matches(value: object, dimensions: list[list[str]]) -> bool:
    if not dimensions:
        return not isinstance(value, (dict, list, tuple))
    expected = set(dimensions[0])
    if isinstance(value, dict):
        if {str(key) for key in value} != expected:
            return False
        return all(_shape_matches(inner, dimensions[1:]) for inner in value.values())
    if isinstance(value, (list, tuple)):
        if len(value) != len(dimensions[0]):
            return False
        return all(_shape_matches(inner, dimensions[1:]) for inner in value)
    return False


def _shape_desc(value: object) -> str:
    if isinstance(value, dict):
        return f"dict[{len(value)}]"
    if isinstance(value, (list, tuple)):
        shape = _sequence_shape(value)
        return f"list{shape}" if shape is not None else "嵌套 list"
    return type(value).__name__


def _param_shape_issues(built: Model, spec: Spec) -> list[Issue]:
    """resolved_params 必须保持 Spec 的索引形状，禁止模型静默改成另一套维度。"""
    issues: list[Issue] = []
    for param in getattr(spec, "parameters", []) or []:
        name = str(param.get("name") or "").strip()
        if not name or name not in built.resolved_params:
            continue
        dimensions = _param_dimensions(spec, param)
        if dimensions is None:
            continue  # Spec 自己没给完整值时不评判，避免误伤旧题
        value = built.resolved_params[name]
        if _shape_matches(value, dimensions):
            continue
        expected = [len(members) for members in dimensions]
        issues.append(
            Issue(
                "MV01",
                ERROR,
                "resolved_params",
                f"参数 {name} 的 Spec 索引是 {list(param.get('index') or [])}（形状 {expected}），"
                f"模型给的是 {_shape_desc(value)}；不要擅自改变参数形状",
                hint=(
                    f"按 Spec 的 index_sets 原样保留 {name} 的维度与键；"
                    "复合标签成员的顺序也不能自行交换"
                ),
            )
        )
    return issues


def _for_all_bindings(
    for_all: list[str], index_sets: dict
) -> list[dict[str, str]]:
    """展开约束的 for_all；无法唯一确定集合或组合过大时返回空。"""
    entries: list[tuple[str, list[str]]] = []
    for raw in for_all:
        var, _, set_name = str(raw).strip().partition(" in ")
        var = var.strip()
        set_name = set_name.strip()
        if not var:
            return []
        if not set_name:
            if var not in index_sets:
                return []
            set_name = var
        item = index_sets.get(set_name)
        if not isinstance(item, dict):
            return []
        members = [str(member) for member in (item.get("members") or [])]
        if not members:
            return []
        entries.append((var, members))
    if not entries:
        return []
    bindings: list[dict[str, str]] = [{}]
    for var, members in entries:
        if len(bindings) * len(members) > 5000:
            return []
        bindings = [{**binding, var: member} for binding in bindings for member in members]
    return bindings


def _eval_key_expr(node: ast.AST, binding: dict[str, str]) -> str | None:
    """只求值常量与 + 拼接的索引表达式；复杂表达式直接跳过。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)):
        return str(node.value)
    if isinstance(node, ast.Name):
        return binding.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_key_expr(node.left, binding)
        right = _eval_key_expr(node.right, binding)
        if left is not None and right is not None:
            return left + right
    return None


def _composite_key_issues(built: Model) -> list[Issue]:
    """复合键拼接出来的键必须真的存在于参数键集合里。"""
    issues: list[Issue] = []
    index_sets = getattr(built, "index_sets", None) or {}
    for kind, items in (("约束", built.constraints), ("目标", built.objectives)):
        for item in items:
            expr = str(item.get("expr", "")).strip()
            if not expr:
                continue
            bindings = _for_all_bindings(item.get("for_all") or [], index_sets)
            if not bindings:
                continue
            try:
                tree = ast.parse(expr, mode="eval")
            except SyntaxError:
                continue  # MD01 已经拦过语法错误
            for node in ast.walk(tree):
                if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
                    continue
                name = node.value.id
                value = built.resolved_params.get(name)
                if not isinstance(value, dict) or not value:
                    continue
                generated = {
                    key
                    for binding in bindings
                    if (key := _eval_key_expr(node.slice, binding)) is not None
                }
                if not generated:
                    continue
                allowed = {str(key) for key in value}
                missing = sorted(generated - allowed)
                if not missing:
                    continue
                label = str(item.get("name") or "").strip() or kind
                issues.append(
                    Issue(
                        "MV01",
                        ERROR,
                        "constraints" if kind == "约束" else "objectives",
                        f"{kind} {label} 中参数 {name} 的下标拼接得到 {missing[:3]}，"
                        f"但参数键是 {sorted(allowed)[:3]}；复合索引必须按 Spec 成员顺序拼接",
                        hint=(
                            f"先查 index_sets 的成员示例（如 1-A），"
                            f"再决定 {name} 的拼接顺序；不要按业务含义重排"
                        ),
                    )
                )
    return issues


def _mtz_issues(built: Model) -> list[Issue]:
    """MTZ 消子回路若覆盖**整个集合**，回起点的弧也会被约束，模型必 infeasible。"""
    issues: list[Issue] = []
    subsets = _proper_subsets(built)
    for con in built.constraints:
        expr = str(con.get("expr", ""))
        if not _MTZ.match(expr):
            continue
        sets = []
        for raw in con.get("for_all") or []:
            _, _, set_name = str(raw).partition(" in ")
            sets.append(set_name.strip())
        named = [s for s in sets if s]
        if len(named) < 2 or len(set(named)) != 1:
            continue
        target = named[0]
        if target in subsets:
            continue                      # 已经是子集，属于正确写法
        issues.append(
            Issue(
                "MV01",
                ERROR,
                "for_all",
                f"约束 {con.get('name')} 是 MTZ 消子回路，但 for_all 覆盖了整个集合 "
                f"{target}（含回到起点的弧）——回起点的弧会要求 u ≤ 0，与 u ≥ 0 冲突，"
                "求解必然 infeasible",
                hint=(
                    'index_sets 里声明「非起点」子集（如 {"NS": {"members": ["B", "C"]}}），'
                    'for_all 改成 ["i in NS", "j in NS"]'
                ),
            )
        )
    return issues


def _structural_issues(built: Model, spec: Spec) -> list[Issue]:
    """归一化之后的模型能不能交给 code：目标条数、约束为空、参数空、MTZ、for_all。"""
    issues: list[Issue] = []
    if (
        spec.problem_kind == "optimization"
        and built.objectives
        and len(built.objectives) != len(spec.objectives)
    ):
        issues.append(
            Issue(
                "MV01",
                ERROR,
                "objectives",
                f"目标条数不一致：Spec 有 {len(spec.objectives)} 个，"
                f"模型给了 {len(built.objectives)} 个",
                hint="不许多也不许少：每个 Spec 目标对应一条 expr，不要合并多目标",
            )
        )
    # variables / objectives 为空已由归一化的 MD01 报过（不重复）
    if not built.constraints:
        issues.append(
            Issue(
                "MV01",
                ERROR,
                "constraints",
                "模型没有写任何约束",
                hint="Spec 每条约束都要翻成一条 expr（可拆，但标 split_from）",
            )
        )
    # expr 里引用了参数名，但 resolved_params 是空的 → 下游只能给 0
    known = {str(v.get("symbol", "")).split("[")[0] for v in built.variables}
    known |= set(built.index_sets)
    if not built.resolved_params:
        used: set[str] = set()
        for item in [*built.objectives, *built.constraints]:
            for name in _PARAM_NAME.findall(str(item.get("expr", ""))):
                if name not in known and name not in {"sum", "min", "max"}:
                    used.add(name)
        if used:
            issues.append(
                Issue(
                    "MV01",
                    ERROR,
                    "resolved_params",
                    f"resolved_params 为空，但 expr 里用了 {sorted(used)[:4]}",
                    hint="把原文给出的数值换算后写进 resolved_params（转不了的才进 gaps）",
                )
            )
    issues.extend(_mtz_issues(built))
    issues.extend(_for_all_issues(built))
    issues.extend(_iter_set_issues(built))
    issues.extend(_subset_member_issues(built, spec))
    issues.extend(_param_shape_issues(built, spec))
    issues.extend(_composite_key_issues(built))
    return issues


def check_model(data: Any, spec: Spec) -> CheckReport:
    """model 产出的唯一检查入口：归一化 + MD01~03 + 参数搬运 + 派生 + 结构性检查。"""
    from agents.model import Model  # 延迟导入：agents.model 顶层导入本模块，避免环

    report = CheckReport()
    if not isinstance(data, dict):
        report.issues.append(
            Issue(
                "MV01",
                ERROR,
                "model",
                "model 必须是 JSON 对象",
                hint="输出一个 JSON 对象（不是字符串）",
            )
        )
        return report

    model = Model()
    model.reasoning = str(data.get("reasoning", ""))[:800]
    model.solver_hint = str(data.get("solver_hint", "")).strip()
    model.multi_objective = dict(data.get("multi_objective") or {})

    ctx = Context(data=data, result=model, meta={"spec": spec}, strict=False)
    rule_exprs(ctx)
    rule_derive(ctx)
    model.warnings = list(ctx.warnings)       # 归一化警告先落到模型上
    _carry_numeric_params(spec, model)        # carry 会把不一致的警告追加进来

    report.result = model
    report.issues = list(ctx.issues)
    report.warnings = list(model.warnings)
    report.issues.extend(_structural_issues(model, spec))
    return report
