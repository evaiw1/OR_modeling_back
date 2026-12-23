"""review：用真值判定求解结果可不可信，不调模型。

用法：`review(built, run, spec=None)`，返回 `pass | pass_with_notes | reject` 与 `layer: model|code`。
`check_code(built, run, spec=None)` 是 code 阶段的统一检查入口：把输出契约
（`checks.code.solution_contract_problem`）与这里六道真值检查合成一份 `CheckReport`，
`result` 仍是 `ReviewResult`（verdict/layer/violations/unverified 等原字段不变）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import product
from typing import TYPE_CHECKING

from checks import ERROR, CheckReport, Issue, base_name
from checks.code import check_contract
from judge.expr_eval import (
    _build_env,
    _compare_holds,
    _compare_sides,
    _for_all_values,
    _index_positions,
    _Label,
    _merged_sets,
    _parse_solution,
    _tol_for,
)
from runtime.sandbox import RunResult

if TYPE_CHECKING:
    # 只为类型注解：judge 运行期不依赖 agents（依赖方向是 agents → judge）
    from agents.model import Model

TOL = 1e-6
_SOLVABLE = {"optimal", "feasible"}

# 同一条约束在 for_all 下可能几十个组合都违反：明细只留前几条，其余汇总成一条。
MAX_VIOLATIONS_PER_CONSTRAINT = 3


@dataclass
class Check:
    """一道检查的结果。"""

    name: str
    ok: bool
    detail: str = ""


@dataclass
class ReviewResult:
    """审核结论。"""

    verdict: str = "pass"                 # pass | pass_with_notes | reject
    layer: str | None = None              # model | code
    checks: list[Check] = field(default_factory=list)
    violations: list[dict] = field(default_factory=list)   # 违反的约束
    # 没验上的约束名（区别于验过且通过）；案例准入要看它。
    unverified: list[str] = field(default_factory=list)
    # 代回次数口径（多目标按点数累加）：验上率 = 1 - unchecked / attempts。
    constraint_attempts: int = 0
    constraint_unchecked: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def verified_ratio(self) -> float:
        """约束验上率；没有约束时记 1.0。"""
        if not self.constraint_attempts:
            return 1.0
        return max(0.0, 1 - self.constraint_unchecked / self.constraint_attempts)

    @property
    def ok(self) -> bool:
        """能否对外交付（`pass` 或 `pass_with_notes`）；比案例准入宽松，见 `agent_flow.admissible`。"""
        return self.verdict != "reject"


# ---------------------------------------------------------------- 求解环境


_OPS = {"Lt": "<", "LtE": "<=", "Gt": ">", "GtE": ">=", "Eq": "=="}


_DOMINATE_DIR = {"minimize": -1.0, "maximize": 1.0, "satisfy": 0.0}


def _objective_directions(built: Model, count: int) -> list[float]:
    """按模型声明给每个目标定方向：最小化 -1、最大化 +1。"""
    dirs = [_DOMINATE_DIR.get(str(o.get("kind", "minimize")), -1.0) for o in built.objectives]
    return (dirs + [-1.0] * count)[:count]


def _score(point: dict, dirs: list[float]) -> list[float]:
    """把目标值换算成"越大越好"的分数：maximize 原样、minimize 取负。"""
    raw = list((point.get("objectives") or {}).values())
    return [d * float(v) for d, v in zip(dirs, raw, strict=False)]


def _best_point(points: list[dict], dirs: list[float]) -> dict:
    """按第一个目标挑最好的点（分数越大越好）。返回该点的 objectives。"""
    best: dict = {}
    best_score: float | None = None
    for point in points:
        scores = _score(point, dirs[:1])
        if not scores:
            continue
        if best_score is None or scores[0] > best_score:
            best, best_score = dict(point.get("objectives") or {}), scores[0]
    return best


def _dominated_flags(points: list[dict], dirs: list[float]) -> list[bool]:
    """标记每个候选点是否被别的点支配。"""
    values = [_score(point, dirs) for point in points]
    flags: list[bool] = []
    for i, mine in enumerate(values):
        beaten = False
        for j, other in enumerate(values):
            if i == j or not mine or len(other) != len(mine):
                continue
            if all(o >= m for o, m in zip(other, mine, strict=True)) and any(
                o > m for o, m in zip(other, mine, strict=True)
            ):
                beaten = True
                break
        flags.append(beaten)
    return flags


def _label_order(value: str, index_sets: dict) -> tuple[str, ...]:
    """取包含该值的最长索引集合作为标签顺序，供 `t-1` 位移用。"""
    # 位移按序列下标取模循环，用 for_all 的子集会绕圈（2 月 -1 变成 6 月），故取最长集合。
    best: tuple[str, ...] = ()
    for spec in (index_sets or {}).values():
        if not isinstance(spec, dict):
            continue
        members = tuple(str(m) for m in (spec.get("members") or []))
        if value in members and len(members) > len(best):
            best = members
    return best


def _check_constraints(
    built: Model, solution_x: dict, index_sets: dict | None = None
) -> tuple[list[dict], list[str], list[str]]:
    """把一个解代回每条约束，返回 (违反列表, 无法验算的说明, 没验上的约束名)。"""
    env = _build_env(built, solution_x, index_sets)
    solution = _parse_solution(solution_x)
    _all_sets = index_sets if index_sets is not None else built.index_sets
    violations: list[dict] = []
    notes: list[str] = []
    unchecked: list[str] = []

    for con in built.constraints:
        expr = str(con.get("expr", "")).strip()
        if not expr:
            continue
        # for_all 支持 "i"（自动找集合）与 "i in N"（限定集合 N）两种写法
        free: list[tuple[str, str]] = []
        for raw in con.get("for_all") or []:
            text = str(raw).strip()
            var, _, set_name = text.partition(" in ")
            free.append((var.strip(), set_name.strip()))

        bases = tuple(base_name(str(v)) for v in (con.get("vars") or []))
        bindings: list[dict] = [{}]
        order: tuple[str, ...] = ()
        positions = _index_positions(expr, [v for v, _s in free])
        for var, set_name in free:
            values = _for_all_values(
                var,
                set_name,
                index_sets if index_sets is not None else built.index_sets,
                solution,
                bases,
                positions.get(var),
            )
            if not values:
                bindings = []
                notes.append(f"约束 {con['name']}：for_all 的 {var} 找不到对应索引集合，跳过验算")
                unchecked.append(str(con.get("name", "")))
                break
            order = tuple(str(v) for v in values)
            bindings = [{**b, var: v} for b in bindings for v in values]

        # 数完所有违反组合才停：明细只记前几条，其余汇总成「另有 N 个组合同样违反」。
        violated = 0
        for binding in bindings:
            local = {
                **env,
                **{
                    key: _Label(val, _label_order(str(val), _all_sets) or order)
                    if isinstance(val, str)
                    else val
                    for key, val in binding.items()
                },
            }
            scope = {**local, "__builtins__": {}}
            detail = ""
            try:
                sides = _compare_sides(expr, scope)
                if sides is not None:
                    op, left, right = sides
                    satisfied = _compare_holds(op, left, right, _tol_for(right, TOL))
                    detail = f"实算 {left:.6g} {op} {right:.6g}"
                else:
                    satisfied = bool(eval(compile(expr, "<expr>", "eval"), scope))
            except (KeyError, TypeError, ValueError, ZeroDivisionError, NameError) as exc:
                # 带上缺的具体键：时间下标位移越界（如 `s-1` 首期未定义）通常表现为 KeyError。
                notes.append(f"约束 {con['name']} 无法验算（{type(exc).__name__}: {exc}），跳过")
                unchecked.append(str(con.get("name", "")))
                violated = -1      # -1 标记本条作废，不再累计违反数
                break
            if satisfied:
                continue
            violated += 1
            if violated <= MAX_VIOLATIONS_PER_CONSTRAINT:
                violations.append(
                    {
                        "constraint": con["name"],
                        "expr": expr,
                        "binding": binding,
                        "tolerance": TOL,
                        "detail": detail,
                    }
                )
        if violated > MAX_VIOLATIONS_PER_CONSTRAINT:
            violations.append(
                {
                    "constraint": con["name"],
                    "expr": expr,
                    "binding": {},
                    "tolerance": TOL,
                    "detail": f"另有 {violated - MAX_VIOLATIONS_PER_CONSTRAINT} 个下标组合同样违反",
                }
            )
    return violations, notes, unchecked


# ---------------------------------------------------------------- 入口


def _all_zero_solution(run: RunResult) -> bool:
    """解里的数值变量是否全为 0；只在有数值取值时成立。"""
    if run.pareto:
        xs = [point.get("x") or {} for point in run.pareto]
    else:
        xs = [run.x or {}]
    values = [
        float(value)
        for x in xs
        for value in x.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    return bool(values) and all(abs(value) <= TOL for value in values)


def review(built: Model, run: RunResult, spec=None) -> ReviewResult:
    """对一次执行结果做真值审核；给了 `spec` 就顺带核对变量覆盖。"""
    result = ReviewResult()

    # 1) 跑起来了吗
    if not run.ok and run.error_type:
        result.checks.append(Check("execution", False, f"{run.error_type}: {run.stderr[:200]}"))
        result.verdict, result.layer = "reject", "code"
        result.notes.append(f"代码没跑通（{run.error_type}），先让 code 修")
        return result
    result.checks.append(Check("execution", True, f"status={run.status}"))

    # 2) 求解状态
    if run.status not in _SOLVABLE:
        result.checks.append(Check("status", False, run.status))
        result.verdict, result.layer = "reject", "model"
        # 责任未必在模型：也可能是题目本身不可行，备注里两种可能都写。
        result.notes.append(
            f"求解状态是 {run.status}，不是最优/可行。两种可能："
            "① 模型写错了（典型是 MTZ 没排除起点、约束方向反了）；"
            "② 题目本身不可行——先核对原文的约束是否互相矛盾，再改模型"
        )
        return result
    result.checks.append(Check("status", True, run.status))

    # 3) 参数完备性
    gaps = [g for g in (built.gaps or [])]
    blocking = [g for g in gaps if g.get("can_assume") is False]
    if blocking:
        result.checks.append(
            Check("gaps", False, f"{len(blocking)} 个参数只能问用户：" + ", ".join(g["name"] for g in blocking[:3]))
        )
        result.verdict, result.layer = "reject", "model"
        result.notes.append("有无法假设的缺口，先把参数问清楚再建模")
        return result
    if gaps:
        result.checks.append(Check("gaps", True, f"{len(gaps)} 个非阻断缺口"))
        result.notes.append(
            f"缺 {len(gaps)} 个参数（{', '.join(g['name'] for g in gaps[:3])}），结果仅供参考"
        )
    else:
        result.checks.append(Check("gaps", True, "无缺口"))

    # 3.2) 抽取阶段的告警：从解上完全看不出来，只能靠抽取侧留痕在此降级
    spec_warnings = list(getattr(spec, "warnings", None) or [])
    if spec_warnings:
        result.checks.append(Check("spec_warnings", False, "；".join(spec_warnings[:3])))
        result.notes.append("抽取阶段有告警：" + "；".join(spec_warnings[:3]))

    # 3.5) 解里一个变量都没有：归 code 层
    # 必须挡在约束代回之前，否则约束全因 NameError 验不上，会被判成 model 层。
    if built.variables and not run.x and not run.pareto:
        declared = [str(v.get("symbol")) for v in built.variables]
        result.checks.append(Check("solution", False, "解里没有任何变量取值"))
        result.verdict, result.layer = "reject", "code"
        result.notes.append(
            "代码跑通了，但结果 JSON 里没有变量取值——"
            '要求形如 {"status": "optimal", "objective": 123.0, "x": {"x[a]": 1.0}}'
            "，所有变量放进 `x` 字段的 dict 里。这是 code 层的问题，不是模型写错。"
        )
        result.notes.append(f"模型声明的变量：{declared[:6]}")
        return result

    # 4) 目标值：多目标逐个查，单目标查缺失
    if run.pareto and not run.objectives:
        # 只给 pareto 也算合法；兼容字段取主目标最好的点，而不是扫描顺序的第一个。
        dirs = _objective_directions(built, 1)
        run.objectives = dict(_best_point(run.pareto, dirs) or {})
    if run.objectives:
        expected = len(built.objectives)
        if len(run.objectives) != expected:
            result.checks.append(
                Check("objective", False, f"多目标数 {len(run.objectives)} ≠ 模型 {expected}")
            )
            result.verdict, result.layer = "reject", "code"
            result.notes.append(
                f"代码只输出了 {len(run.objectives)} 个目标值，模型有 {expected} 个"
            )
            return result
        bad = [k for k, v in run.objectives.items() if not isinstance(v, (int, float))]
        if bad:
            result.checks.append(Check("objective", False, f"这些目标没值：{bad[:3]}"))
            result.verdict, result.layer = "reject", "code"
            result.notes.append("多目标里有目标值缺失，回 code 修")
            return result
        if gaps and any(v == 0 for v in run.objectives.values()):
            result.checks.append(Check("objective", False, "目标为 0 且参数不全"))
            result.verdict, result.layer = "reject", "model"
            result.notes.append("有目标恒为 0 且缺参数，几乎肯定是空模型")
            return result
        if (
            not gaps
            and all(abs(float(v)) <= TOL for v in run.objectives.values())
            and _all_zero_solution(run)
        ):
            result.notes.append("所有目标值均为 0 且解中所有变量为 0，请确认模型没有被过度约束")
        result.checks.append(
            Check("objective", True, "多目标：" + ", ".join(f"{k}={v}" for k, v in run.objectives.items()))
        )
        result.notes.append("多目标题：给的是互不支配的候选，不是单一最优")
    elif not built.objectives:
        # 可行性题本来就没有目标值，不算 code 层失败
        result.checks.append(Check("objective", True, "可行性题：无目标值"))
    elif run.objective is None:
        result.checks.append(Check("objective", False, "没有目标值"))
        result.verdict, result.layer = "reject", "code"
        result.notes.append("代码没写出目标值，回 code 修")
        return result
    else:
        zero = (run.objective or 0) == 0
        if zero and gaps:
            result.checks.append(Check("objective", False, "目标为 0 且参数不全"))
            result.verdict, result.layer = "reject", "model"
            result.notes.append("目标值恒为 0 且缺参数，几乎肯定是空模型，不是真最优")
            return result
        if zero and not gaps and _all_zero_solution(run):
            result.notes.append("目标值为 0 且解中所有变量为 0，请确认模型没有被过度约束")
        result.checks.append(Check("objective", True, str(run.objective)))

    # 5) 约束代回：多目标逐点验
    sets = _merged_sets(built, spec)
    points = run.pareto or ([{"objectives": run.objectives, "x": run.x}] if run.objectives else [])
    total = len(built.constraints)

    if points:
        dirs = _objective_directions(built, len(points[0].get("objectives") or {}))
        dominated = _dominated_flags(points, dirs)
        kept = sum(1 for flag in dominated if not flag)
        result.notes.append(
            f"多目标题：给了 {len(points)} 个候选点，其中 {kept} 个互不支配"
        )

    unchecked_total = 0
    checked_any = False
    attempts_total = total * (len(points) or 1)

    def _record_counts() -> None:
        """把尝试次数与没验上的次数写进结果。"""
        result.constraint_attempts = attempts_total
        result.constraint_unchecked = unchecked_total

    for index, point in enumerate(points or [{"objectives": {}, "x": run.x}]):
        violations, point_notes, unchecked = _check_constraints(
            built, point.get("x") or {}, sets
        )
        result.notes.extend(point_notes)
        unchecked_total += len(unchecked)
        for name in unchecked:
            if name and name not in result.unverified:
                result.unverified.append(str(name))
        if violations:
            result.checks.append(
                Check("constraints", False, f"第 {index} 个候选点违反 {len(violations)} 条约束")
            )
            result.violations = violations
            result.verdict, result.layer = "reject", "code"
            result.notes.append(
                "候选解不满足模型里的约束：要么代码解的不是这个模型（layer=code），"
                "要么模型写错了（回 model）"
            )
            _record_counts()
            return result
        if len(unchecked) < total:
            checked_any = True

    _record_counts()

    if total and not checked_any:
        # 一条都没验上等于没审核，不能给 pass
        result.checks.append(Check("constraints", False, f"{total} 条全部无法验算"))
        result.verdict, result.layer = "reject", "model"
        result.notes.append("所有约束都无法代回验算（索引集合对不上或表达式求值失败），结果不可信")
        return result
    if unchecked_total:
        result.checks.append(
            Check("constraints", True, f"{unchecked_total}/{attempts_total} 条无法验算，其余通过")
        )
        result.notes.append(f"{unchecked_total}/{attempts_total} 条约束无法验算，结论可信度降低")
    else:
        result.checks.append(
            Check("constraints", True, f"全部通过（{total} 条 × {len(points) or 1} 点）")
        )

    # 6) 变量覆盖（给了 Spec 才查）
    if spec is not None:
        _check_coverage(result, spec, run)

    # 只在还没判死时按备注降级，否则后置 coverage 判出的 reject 会被抹成 pass_with_notes。
    if result.verdict != "reject":
        result.verdict = "pass_with_notes" if result.notes else "pass"
    return result


def check_code(built: Model, run: RunResult, spec=None) -> CheckReport:
    """code 阶段的统一检查入口：输出契约 + 真值 review，合成一份 CheckReport。

    - `result`：`ReviewResult`（verdict / layer / notes / violations / unverified / 验上率）
    - `issues`：`CD01` 的 error（契约失败或缺变量/约束/目标等任何 reject）；warnings 是 notes
    - 契约失败但 review 没判 reject 时（理论上少见），这里补一个 code 层 reject：
      解不完整时约束代回的“通过”不可信
    """
    report = CheckReport()
    reviewed = review(built, run, spec)
    contract = check_contract(built, run)
    if contract.errors:
        contract_msg = contract.errors[0].message
        if contract_msg not in reviewed.notes:
            reviewed.notes.insert(0, contract_msg)
        if reviewed.ok:
            reviewed.verdict, reviewed.layer = "reject", "code"

    report.result = reviewed
    report.warnings = list(reviewed.notes)
    report.issues.extend(contract.issues)
    if reviewed.verdict == "reject":
        message = reviewed.notes[0] if reviewed.notes else "review 判定 reject"
        hint = "按 notes / violations 修改后重写：layer=model 回 model，layer=code 回 code"
        report.issues.append(Issue("CD01", ERROR, reviewed.layer or "review", message, hint=hint))
    return report


def _members_of(set_name: object, index_sets: dict) -> list[str]:
    """按集合名（键 / `name` / `aliases`，大小写不敏感）取成员；取不到返回 []。"""
    want = str(set_name).strip().lower()
    if not want:
        return []
    for name, spec in (index_sets or {}).items():
        if not isinstance(spec, dict):
            continue
        names = {str(name).lower(), str(spec.get("name", "")).lower()}
        names |= {str(a).lower() for a in (spec.get("aliases") or [])}
        if want in names:
            return [str(m) for m in (spec.get("members") or [])]
    return []


def _expected_keys(index: list, index_sets: dict) -> set[tuple[str, ...]]:
    """变量的 `index` 集合名 + 集合成员 → 期望出现的下标组合。"""
    # 用 index 里的集合名定位成员：符号里的 i/j 是索引名，查不到集合。
    if not index:
        return set()
    dims: list[list[str]] = []
    for set_name in index:
        members = _members_of(set_name, index_sets)
        if not members:
            return set()
        dims.append(members)
    return set(product(*dims))


def _check_coverage(result: ReviewResult, spec, run: RunResult) -> None:
    """检查解里的变量是否覆盖 Spec 声明的全部变量及其下标组合。"""
    sample_x = (run.pareto[0].get("x") if run.pareto else None) or run.x
    got = _parse_solution(sample_x)
    index_sets = getattr(spec, "index_sets", None) or {}
    absent: list[str] = []
    partial: list[str] = []
    declared = 0
    for var in getattr(spec, "variables", []):
        symbol = str(var.get("symbol", "")).strip()
        if not symbol:
            continue
        declared += 1
        base = symbol.split("[")[0]
        if base not in got:
            absent.append(symbol)
            continue
        expected = _expected_keys(var.get("index") or [], index_sets)
        if expected:
            # 维度对不上说明 Spec 的 index 少写/多写了一维，判不了就不查。
            dims = {len(key) for key in got[base]}
            if dims and len(next(iter(expected))) not in dims:
                continue
            lack = expected - set(got[base])
            if lack:
                partial.append(f"{symbol} 缺 {len(lack)}/{len(expected)} 个下标组合")

    if absent:
        # 整个变量没输出是代码没喂全，判 code 层让 pipeline 重写一次。
        result.checks.append(Check("coverage", False, f"解里缺变量：{sorted(absent)[:3]}"))
        result.verdict, result.layer = "reject", "code"
        result.notes.append("Spec 声明的变量没出现在解里，代码只输出了一部分变量")
    elif partial:
        result.checks.append(Check("coverage", False, "；".join(partial[:3])))
        result.notes.append(
            "解里有一部分下标组合没出现（结构上可能恒为 0，但无法确认）："
            "结论可信度降低，且不适合当案例"
        )
    else:
        result.checks.append(Check("coverage", True, f"{declared} 个变量都在"))


if __name__ == "__main__":
    print("用法：review(built_model, run_result)")