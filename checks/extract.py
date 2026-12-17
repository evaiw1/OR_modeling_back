"""extract 的校验：归一化 + 硬检查（EX01 数据不可用 / EX02 占位符 → missing）。

统一入口 `check_extract(data, question) -> CheckReport`（收集式，一次给全所有问题）。
一次性的 `spec_from_dict`、agent 的 `check_spec` 工具与 `submit_result` 都调它。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from checks import ERROR, CheckReport, Context, Issue, base_name
from core.constants import OBJECTIVE_KINDS, PARAM_KINDS, PARAM_SOURCES, PLACEHOLDER_VALUES

if TYPE_CHECKING:
    from agents.extract import Spec

_TIME_SYMBOL = re.compile(r"\[(d|t|s|day|week|period|shift)\]", re.IGNORECASE)
_TIME_WORD = re.compile(
    r"\b(daily|weekly|monthly|per day|per week|per shift|day|week|period|shift)\b", re.IGNORECASE
)
_NONLINEAR_HINT = re.compile(
    r"方差|协方差|标准差|风险最小|二次|平方|乘积|相乘|开方|比值|概率约束|非线性", re.IGNORECASE
)


def rule_shapes(ctx: Context) -> None:
    """EX01 EX02：把 Spec 修成能用的形状，只有数据不可用才抛错"""
    kind = str(ctx.data.get("problem_kind", "optimization")).strip().lower()
    ctx.result.problem_kind = kind if kind in {"optimization", "feasibility"} else "optimization"

    _index_sets(ctx)
    _variables(ctx)
    _parameters(ctx)
    _objectives(ctx)
    _constraints(ctx)


def rule_flags(ctx: Context) -> None:
    """派生出 structure（不报码）：下游按它挑 few-shot 分支"""
    claimed = ctx.data.get("structure") or {}
    variables = ctx.result.variables
    parameters = ctx.result.parameters
    question = str(ctx.meta.get("question", ""))

    binary = any(str(v.get("domain", "")).strip().lower() == "binary" for v in variables)
    time_indexed = any(_TIME_SYMBOL.search(str(v.get("symbol", ""))) for v in variables) or any(
        _TIME_WORD.search(str(p.get("name", ""))) for p in parameters
    )
    nonlinear = bool(claimed.get("nonlinear")) or bool(question and _NONLINEAR_HINT.search(question))

    # 模型写的 structure_evidence 是判据原话，留着给人工复核；
    # 它没有就退回一句派生结论，别让 evidence 永远是空串
    model_said = str(claimed.get("structure_evidence") or "").strip()
    ctx.result.structure = {
        "binary_vars": binary,
        "time_indexed": time_indexed,
        "num_objectives": len(ctx.result.objectives),
        "stochastic": bool(claimed.get("stochastic")),
        "nonlinear": nonlinear,
        "evidence": model_said or ("无特殊结构" if not nonlinear else ""),
    }


# ====================================================================== 各部分


def _index_sets(ctx: Context) -> None:
    raw = ctx.data.get("index_sets") or {}
    out: dict = {}
    for key, spec in (raw.items() if isinstance(raw, dict) else []):
        name = str(key).strip()
        if not name:
            continue
        aliases: list[str] = []
        count = 0
        if isinstance(spec, dict):
            members = [str(m).strip() for m in (spec.get("members") or []) if str(m).strip()]
            label = str(spec.get("name", "")).strip()
            # 模型写 for_all 时可能用别的写法（m / market / markets），这里显式声明
            aliases = [str(a).strip() for a in (spec.get("aliases") or []) if str(a).strip()]
            # 成员多到不值得列出时只给个数（如"50 个城市"），下游按 range 生成；
            # 有成员就按成员走，count 只是兜底
            raw_count = spec.get("count")
            if (
                not members
                and isinstance(raw_count, (int, float))
                and raw_count > 0
            ):
                count = int(raw_count)
        elif isinstance(spec, (list, tuple)):
            members, label = [str(m).strip() for m in spec if str(m).strip()], ""
        else:
            members, label = [], str(spec).strip()
        if not members and not count:
            count = 0
        out[name] = {
            "name": label or name,
            "members": members,
            "aliases": aliases,
            **({"count": count} if count else {}),
        }
    ctx.result.index_sets = out


def _resolve_set(name: object, index_sets: dict) -> str | None:
    """集合名 → `index_sets` 的键：精确 → 忽略大小写 → 集合的 `name` → `aliases`。

    模型写 `index: ["城市"]`（集合的显示名）而不是键 `I` 是常见情况，
    能对上就归一化；**对不上要报错**，以前是静默丢掉那一维。
    """
    text = str(name).strip()
    if not text:
        return None
    if text in index_sets:
        return text
    low = text.lower()
    for key, spec in (index_sets or {}).items():
        if not isinstance(spec, dict):
            continue
        if str(key).lower() == low or str(spec.get("name", "")).lower() == low:
            return key
        if any(str(a).lower() == low for a in (spec.get("aliases") or [])):
            return key
    return None


def _variables(ctx: Context) -> None:
    raw = [v for v in (ctx.data.get("variables") or []) if isinstance(v, dict) and v.get("symbol")]
    if not raw:
        ctx.error(
            "EX01",
            "variables",
            "变量为空：没有决策变量就不是建模题",
            hint="补上 variables，每个变量要有 symbol / index / domain",
        )

    index_sets = ctx.result.index_sets
    seen: set[str] = set()
    out: list[dict] = []
    for v in raw:
        symbol = str(v["symbol"]).strip()
        if symbol in seen:
            continue
        seen.add(symbol)
        index = [str(x).strip() for x in (v.get("index") or []) if str(x).strip()]
        resolved: list[str] = []
        for raw_name in index:
            key = _resolve_set(raw_name, index_sets)
            if key is None:
                # 以前这里静默丢掉这一维，于是 `verify_spec` 的「用了未声明的集合」
                # 永远不触发，变量带着残缺的 index 交给下游。现在当场报错。
                ctx.error(
                    "EX01",
                    "index_sets",
                    f"变量 {symbol} 的 index 里 {raw_name!r} 不是已声明的集合；"
                    f"已声明的是 {sorted(index_sets)}（也可以写集合的 name 或 aliases）",
                    hint="在 index_sets 里补上这个集合，或把 index 改成已声明的集合名",
                )
                resolved.append(str(raw_name))
                continue
            # 同一集合可以出现在多个维度上（`f[i][j]` 常写 ["C","C"]），
            # 所以这里**不能去重**：去重会把二维压成一维。
            resolved.append(key)
        # 方括号数应与 index 长度一致。**只拦"给了但不一致"**：
        # `f[i][j]` 只给 index=["C"] 会一路带到下游——覆盖检查按 6 个一维组合比，
        # 解里 36 个二维组合被判成「缺 6/6」，整题降级（2026-12-07 mamo_complex-111）。
        # 完全不写 index（0 个）属信息缺失而非写错，下游按解的键推断，不在此报错。
        brackets = symbol.count("[")
        if resolved and brackets != len(resolved):
            ctx.error(
                "EX01",
                "variables",
                f"变量 {symbol} 有 {brackets} 个下标，但 index 只给了 {len(resolved)} 个集合 "
                f"{resolved}；方括号数必须与 index 长度一致"
                f'（如 x[i][j] 应写 index: ["集合名", "集合名"]）',
                hint="把 index 的集合数改成和方括号数一致（如 x[i][j] 写 2 个集合）",
            )
        out.append({**v, "symbol": symbol, "index": resolved})
    ctx.result.variables = out


def _parameters(ctx: Context) -> None:
    index_sets = ctx.result.index_sets
    out: list[dict] = []
    for p in ctx.data.get("parameters") or []:
        if not isinstance(p, dict) or not p.get("name"):
            continue
        name = str(p["name"]).strip()
        source = str(p.get("source", "")).strip()
        if source not in PARAM_SOURCES:
            matched = next((s for s in PARAM_SOURCES if source.startswith(s)), None)
            if matched:
                source = matched
        if source not in PARAM_SOURCES:
            ctx.error(
                "EX01",
                "parameters",
                f"参数 {name!r} 的 source 非法：{source!r}",
                hint="source 只能是 原文 / assumption / derived",
            )

        kind = str(p.get("kind", "scalar")).strip().lower()
        if kind not in PARAM_KINDS:
            ctx.error(
                "EX01",
                "parameters",
                f"参数 {name} 的 kind 非法：{kind!r}",
                hint="kind 只能是 scalar / vector / matrix",
            )
            continue  # 形状没法按非法 kind 查，跳过这一个参数
        raw_index = [str(x).strip() for x in (p.get("index") or []) if str(x).strip()]
        index: list[str] = []
        for raw_name in raw_index:
            key = _resolve_set(raw_name, index_sets)
            if key is None:
                ctx.error(
                    "EX01",
                    "index_sets",
                    f"参数 {name} 的 index 里 {raw_name!r} 不是已声明的集合；"
                    f"已声明的是 {sorted(index_sets)}",
                    hint="在 index_sets 里补上这个集合，或把参数的 index 改成已声明的集合名",
                )
                index.append(str(raw_name))
                continue
            index.append(key)
        value = _param_value(ctx, name, kind, index, p.get("value"), index_sets)
        if isinstance(value, str) and value.lower() in PLACEHOLDER_VALUES:
            ctx.fix("EX02", "parameters", f"参数 {name} 是占位符『{value or '空'}』，已移入 missing")
            ctx.result.missing.append(f"{name} 的具体数值（原文给的是『{value or '空'}』）")
            continue
        out.append(
            {
                "name": name,
                "kind": kind,
                "index": index,
                "value": value,
                "unit": str(p.get("unit", "")).strip(),
                "source": source,
            }
        )
    ctx.result.parameters = out


def _objectives(ctx: Context) -> None:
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
        if ctx.result.problem_kind == "feasibility":
            kind = "satisfy"
        out.append(
            {
                "kind": kind,
                "text": str(item.get("text", "")).strip(),
                "source": str(item.get("source", "")).strip(),
            }
        )

    if not out:
        if ctx.result.problem_kind == "feasibility":
            out = [{"kind": "satisfy", "text": "满足约束即可", "source": "derived"}]
        else:
            ctx.error(
                "EX01",
                "objectives",
                "objectives 为空：优化题至少要有一个目标",
                hint="至少写一条 objectives（kind + text）",
            )
    ctx.result.objectives = out


def _constraints(ctx: Context) -> None:
    symbols = {v["symbol"] for v in ctx.result.variables}
    bases = {base_name(s) for s in symbols}
    lowered = {b.lower(): b for b in bases}
    out: list[dict] = []
    for c in ctx.data.get("constraints") or []:
        if not isinstance(c, dict) or not c.get("text"):
            continue
        name = str(c.get("name", "")).strip()
        declared = [str(x).strip() for x in (c.get("vars") or []) if str(x).strip()]
        # 按基名保留：声明 x[i]，约束写 x[3] / X[i] 也算同一个变量
        kept = [
            v for v in declared
            if v in symbols or base_name(v) in bases or base_name(v).lower() in lowered
        ]
        if declared and not kept:
            # 以前这里静默清空 vars，于是 `verify_spec` 的「vars 一个都对不上」
            # 永远不触发。写错了变量名是真实错误，必须让模型改。
            ctx.error(
                "EX01",
                "constraints",
                f"约束 {name or '(未命名)'} 的 vars 一个都对不上已声明变量：{declared[:3]}；"
                f"已声明变量是 {sorted(symbols)[:6]}",
                hint=f"vars 只能写 variables 里有的符号（可写基名，如 {sorted(bases)[:3]}）",
            )
        out.append(
            {
                "name": name,
                "text": str(c["text"]).strip(),
                "vars": kept,
                "source": str(c.get("source", "")).strip(),
            }
        )
    if not out:
        ctx.error(
            "EX01",
            "constraints",
            "约束为空：没有任何约束的优化问题不成立",
            hint="把原文里的限制条件逐条写进 constraints",
        )
    ctx.result.constraints = out


def _param_value(
    ctx: Context, name: str, kind: str, index: list[str], value: object, index_sets: dict
) -> str | list[str] | list[list[str]]:
    """按 kind 归一参数值；形状不符就报错（静默取第一个会丢数据）。"""
    if kind == "scalar":
        if isinstance(value, (list, tuple)):
            if len(value) > 1:
                ctx.error(
                    "EX01",
                    "parameters",
                    f"参数 {name} 声明为 scalar 却给了 {len(value)} 个元素；"
                    "如果是表，请改 kind=vector 并给 index",
                    hint="标量请写单个值；是数组请改 kind=vector 并给 index",
                )
            return str(value[0] if value else "").strip()
        return str(value).strip()

    if kind == "vector":
        if len(index) != 1:
            ctx.error(
                "EX01",
                "parameters",
                f"参数 {name} 声明为 vector，但 index 给了 {len(index)} 个集合；vector 需要恰好 1 个",
                hint='改成 index: ["集合名"]（一个集合）',
            )
            return []
        if not isinstance(value, (list, tuple)):
            ctx.error(
                "EX01",
                "parameters",
                f"参数 {name} 声明为 vector，但 value 不是数组",
                hint="kind=vector 时 value 必须是一维数组",
            )
            return []
        if any(isinstance(v, (list, tuple, dict)) for v in value):
            ctx.error(
                "EX01",
                "parameters",
                f"参数 {name} 声明为 vector，但 value 里有嵌套值（元素必须是标量）",
                hint="二维数组请改 kind=matrix；vector 的元素只能是标量",
            )
            return []
        vals = [str(v).strip() for v in value]
        expected = _size(index, index_sets)
        if expected and len(vals) != expected:
            ctx.error(
                "EX01",
                "parameters",
                f"参数 {name} 长度 {len(vals)} 与集合 {index[0]} 大小 {expected} 不一致",
                hint="value 的长度必须等于集合成员数；没有给的值放 missing，不要少写",
            )
        return vals

    if len(index) != 2:
        ctx.error(
            "EX01",
            "parameters",
            f"参数 {name} 声明为 matrix，但 index 给了 {len(index)} 个集合；matrix 需要恰好 2 个",
            hint='改成 index: ["集合名", "集合名"]（两个集合）',
        )
        return []
    if not isinstance(value, (list, tuple)) or not all(isinstance(r, (list, tuple)) for r in value):
        ctx.error(
            "EX01",
            "parameters",
            f"参数 {name} 声明为 matrix，但 value 不是二维数组",
            hint="kind=matrix 时 value 必须是二维数组（行 × 列）",
        )
        return []
    rows = [[str(cell).strip() for cell in row] for row in value]
    if any(isinstance(cell, (list, tuple, dict)) for row in value for cell in row):
        ctx.error(
            "EX01",
            "parameters",
            f"参数 {name} 声明为 matrix，但单元格里还有嵌套值",
            hint="matrix 的单元格只能是标量",
        )
        return rows
    row_len, col_len = _size([index[0]], index_sets), _size([index[1]], index_sets)
    if row_len and len(rows) != row_len:
        ctx.error(
            "EX01",
            "parameters",
            f"参数 {name} 行数与集合 {index[0]} 不一致",
            hint="行数必须等于第一个集合的成员数",
        )
    if col_len and any(len(r) != col_len for r in rows):
        ctx.error(
            "EX01",
            "parameters",
            f"参数 {name} 列数与集合 {index[1]} 不一致",
            hint="每行列数必须等于第二个集合的成员数",
        )
    return rows


def _size(index: list[str], index_sets: dict) -> int:
    if len(index) != 1:
        return 0
    return len((index_sets.get(index[0]) or {}).get("members") or [])


def _numeric(value: object) -> bool:
    """这个值是不是能当数字用（"45%"、"1,000" 算数字；"MaxDoseSkin" 不算）。"""
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        text = value.strip().rstrip("%").replace(",", "")
        try:
            float(text)
        except ValueError:
            return False
        return True
    if isinstance(value, (list, tuple)):
        return any(_numeric(item) for item in value)
    return False


def missing_data(spec: Spec) -> list[str]:
    """原文压根没给可用的数值时的清单。

    判据是"没有任何一个参数能当数字用"，而不是"参数列表为空"——
    extract 常把占位符当参数值留着（`MaxDoseSkin` 这种），列表不空但一个数都没有。
    这不是"抽取错误"（重抽也还是这样），应当让 pipeline 停下问用户。"""
    numeric = [p for p in spec.parameters if _numeric(p.get("value"))]
    if numeric:
        return []
    names = [str(p.get("name")) for p in spec.parameters]
    names += [str(m) for m in (spec.missing or [])]
    return names[:8]


def check_extract(data: Any, question: str = "", answers: dict | None = None) -> CheckReport:
    """extract 产出的唯一检查入口：归一化 + ①~④ + 占位符 fix + ⑦ block。

    `strict=False` 的收集式上下文：一次收完所有 error，不遇到第一个就抛。
    `answers` 非空时不做「没有数字参数 → 问用户」的判定（用户已经补过）。
    """
    from agents.extract import Spec  # 延迟导入：agents.extract 顶层导入本模块，避免环

    report = CheckReport()
    if not isinstance(data, dict):
        report.issues.append(
            Issue("EX01", ERROR, "spec", "spec 必须是 JSON 对象", hint="输出一个 JSON 对象（不是字符串）")
        )
        return report

    spec = Spec()
    spec.reasoning = str(data.get("reasoning", ""))[:800]
    spec.assumptions = [str(a) for a in (data.get("assumptions") or [])]
    spec.missing = [str(m) for m in (data.get("missing") or [])]

    ctx = Context(data=data, result=spec, meta={"question": question}, strict=False)
    rule_shapes(ctx)
    rule_flags(ctx)

    report.result = spec
    report.issues = list(ctx.issues)
    report.warnings = list(ctx.warnings)
    if not report.errors and not answers:
        absent = missing_data(spec)
        if absent:
            report.blocked = True
            report.questions = [f"原文没有给出这些参数的值：{', '.join(absent[:6])}"]
    return report
