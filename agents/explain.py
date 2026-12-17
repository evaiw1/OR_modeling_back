"""explain：报告的数据结构、提示词、输入渲染与三道代码护栏。

看得到 Model / RunResult / ReviewResult，看不到原文。
活跃入口是 `agents.explain_agent.aexplain_agent`。"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import prompts
from agents.model import Model
from judge.review import ReviewResult
from runtime.sandbox import RunResult

MAX_ITEMS = 10                 # 方案里最多列几个变量
MAX_LIST = 4                   # assumptions / caveats 之类最多几条
MAX_LEN = 400                  # 单个字段的字符上限
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


class ExplainError(RuntimeError):
    """解释失败（只在内部用，对外一律降级）。"""


@dataclass
class Report:
    """给用户看的报告。字段固定，前端照着渲染即可。"""

    summary: str = ""
    answer: str = ""
    assumptions: list[str] = field(default_factory=list)
    how_to_use: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    source_refs: list[str] = field(default_factory=list)
    degraded: bool = False       # True = 走的是模板，不是模型写的
    usage: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- 输入渲染


def _kind(built: Model, checked: ReviewResult, spec=None) -> str:
    """决定用哪组示例：reject / multi / feasible / optimal。"""
    if not checked.ok:
        return "reject"
    kind = getattr(spec, "problem_kind", "") if spec is not None else ""
    if kind == "feasibility" or not built.objectives:
        return "feasible"
    if len(built.objectives) > 1:
        return "multi"
    return "optimal"


def _input_text(built: Model, run: RunResult, checked: ReviewResult, spec=None) -> str:
    """把三份结构化结果压成一段紧凑文本（约 600 字符）。"""
    lines = [
        f"题类：{getattr(spec, 'problem_kind', '未知') if spec is not None else '未知'}",
        (
            f"模型：{built.model_class}（推导 {built.derived_class or '-'}），"
            f"变量 {len(built.variables)} 个，约束 {len(built.constraints)} 条"
        ),
    ]
    for obj in built.objectives:
        lines.append(f"目标[{obj['kind']}]：{obj['expr'][:160]}")
    if not built.objectives:
        lines.append("目标：无（可行性题，只求可行）")

    lines.append("变量：")
    for v in built.variables[:MAX_ITEMS]:
        lines.append(
            f"- {v['symbol']} {v['type']} {v['bounds'] or '默认'} {v.get('meaning', '')[:40]}"
        )
    if built.resolved_params:
        pairs = [f"{k}={v}" for k, v in list(built.resolved_params.items())[:6]]
        lines.append("参数：" + ", ".join(pairs))
    if built.gaps:
        lines.append("缺口：" + ", ".join(g["name"] for g in built.gaps[:5]))

    lines.append(f"求解：status={run.status}，目标值={run.objective}")
    if run.objectives and not run.pareto:
        lines.append("多目标值：" + str(run.objectives))
    if run.pareto:
        lines.append(f"候选方案（{len(run.pareto)} 个，前 5 个）：")
        for i, point in enumerate(run.pareto[:5]):
            shown = ", ".join(f"{k}={_fmt_value(v)}" for k, v in point["objectives"].items())
            lines.append(f"- 方案{i + 1}：{shown}")
    items = list(run.x.items())[:MAX_ITEMS]
    if items:
        # 解里可能有 None（求解器没给某个变量赋值），这里必须用 _fmt_value
        lines.append("解：" + ", ".join(f"{k}={_fmt_value(v)}" for k, v in items))
    else:
        lines.append("解：无变量取值")

    checks = "；".join(f"{c.name}={c.ok}" for c in checked.checks)
    lines.append(f"审核：{checked.verdict}" + (f"（{checks}）" if checks else ""))
    if checked.violations:
        lines.append("违反约束：" + ", ".join(v["constraint"] for v in checked.violations[:3]))
    for note in checked.notes[:3]:
        lines.append(f"审核备注：{note}")
    return "\n".join(lines)


def build_messages(
    built: Model, run: RunResult, checked: ReviewResult, spec=None
) -> tuple[list[dict], str]:
    """system + 单组 few-shot（按情形挑）+ 输入清单。返回 (messages, 用到的组)。"""
    kind = _kind(built, checked, spec)
    messages: list[dict] = [{"role": "system", "content": prompts.system("explain")}]
    messages.extend(prompts.fewshot("explain", [kind]))
    messages.append({"role": "user", "content": _input_text(built, run, checked, spec)})
    return messages, kind


# ---------------------------------------------------------------- 校验


def allowed_numbers_by_source(built: Model, run: RunResult) -> dict[str, object]:
    """报告里允许出现的数值，按来源分组（保留变量/参数名，便于模型知道谁是谁）。

    与 `_allowed_numbers` 同一来源集合（护栏与工具不漂移）：
    objective / objectives / x / params / pareto / size。空来源不出现。
    """
    out: dict[str, object] = {}
    if isinstance(run.objective, (int, float)):
        out["objective"] = float(run.objective)

    def _numeric_map(value: object) -> dict[str, float]:
        if not isinstance(value, dict):
            return {}
        return {
            str(k): float(v)
            for k, v in value.items()
            if isinstance(v, (int, float))
        }

    objectives = _numeric_map(run.objectives)
    if objectives:
        out["objectives"] = objectives
    x_values = _numeric_map(run.x)
    if x_values:
        out["x"] = x_values

    params: dict[str, float] = {}
    for name, value in (built.resolved_params or {}).items():
        if isinstance(value, (int, float)):
            params[str(name)] = float(value)
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                if isinstance(item, (int, float)):
                    params[f"{name}[{i}]"] = float(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, (int, float)):
                    params[f"{name}[{key}]"] = float(item)
    if params:
        out["params"] = params

    if run.pareto:
        points = []
        for point in run.pareto:
            objectives_point = _numeric_map(point.get("objectives") or {})
            x_point = _numeric_map(point.get("x") or {})
            if objectives_point or x_point:
                points.append({"objectives": objectives_point, "x": x_point})
        if points:
            out["pareto"] = points
    if built.size:
        out["size"] = built.size
    return out


def _flatten_numbers(value: object) -> set[float]:
    if isinstance(value, (int, float)):
        return {float(value)}
    if isinstance(value, dict):
        out: set[float] = set()
        for item in value.values():
            out |= _flatten_numbers(item)
        return out
    if isinstance(value, (list, tuple)):
        out = set()
        for item in value:
            out |= _flatten_numbers(item)
        return out
    return set()


def _allowed_numbers(built: Model, run: RunResult) -> set[float]:
    """报告里允许出现的数值：全部来自求解结果和参数。"""
    return _flatten_numbers(allowed_numbers_by_source(built, run))


def _decimals(token: str) -> int:
    """token 的小数位数：`66.67` → 2，`135000` → 0（兼容科学计数法 5.25e+04）。"""
    if "e" in token.lower():
        return 0
    return len(token.split(".", 1)[1]) if "." in token else 0


def _matches_allowed(token: str, value: float, allowed: set[float]) -> bool:
    """这个数能不能由某个允许值**按 token 的精度四舍五入**得到。

    报告里的数通常被舍短了（66.666665 → 66.6667），严格相等会误判成编造；
    但真乱写的数（999）在任何精度下都凑不出来，仍会被拦。
    """
    if not allowed:
        return False
    places = _decimals(token)
    for ok in allowed:
        if abs(value - ok) <= max(1e-6, abs(ok) * 1e-9):
            return True                      # 原值直接命中
        if round(float(ok), places) == value:
            return True                      # 按报告精度四舍五入后一致
    return False


def _invented_numbers(text: str, allowed: set[float]) -> list[str]:
    """找出报告里编出来的数。

    只放行两类：与允许值接近的、以及 0~99 的整数（当计数/下标用，如"2 个变量"）。
    其余一律算编造。千分位（135,000）先归一，否则会被当成 135 和 000 两个数。
    """
    cleaned = text
    for _ in range(3):                      # 1,234,567 要拆两次
        cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", cleaned)

    bad: list[str] = []
    for token in _NUMBER_RE.findall(cleaned):
        try:
            value = float(token)
        except ValueError:          # pragma: no cover - 正则保证可转
            continue
        if value == int(value) and 0 <= value <= 99:
            continue
        if _matches_allowed(token, value, allowed):
            continue
        bad.append(token)
    return bad


def _as_list(raw: object, limit: int = MAX_LIST) -> list[str]:
    if not isinstance(raw, list):
        return []
    items = [str(x).strip()[:MAX_LEN] for x in raw if str(x).strip()]
    return items[:limit]


def report_from_dict(
    data: object, built: Model, run: RunResult, checked: ReviewResult
) -> Report:
    """从 dict 组装 Report 并跑三道护栏；不合规抛 ExplainError。

    ExplainAgent 共用这套护栏，避免两处维护。
    """
    if not isinstance(data, dict):
        raise ExplainError("顶层不是对象")

    report = Report(
        summary=str(data.get("summary", "")).strip()[:MAX_LEN],
        answer=str(data.get("answer", "")).strip()[:MAX_LEN],
        assumptions=_as_list(data.get("assumptions")),
        how_to_use=_as_list(data.get("how_to_use")),
        caveats=_as_list(data.get("caveats")),
        source_refs=_as_list(data.get("source_refs"), limit=6),
    )
    if not report.summary:
        raise ExplainError("summary 为空")

    # 护栏 1：不许编数字
    body = " ".join([report.summary, report.answer, *report.caveats, *report.assumptions])
    invented = _invented_numbers(body, _allowed_numbers(built, run))
    if invented:
        raise ExplainError(f"报告里出现了求解结果之外的数值：{invented[:3]}")

    # 护栏 2：reject 时不许下结论（summary 和 answer 都查）
    if not checked.ok:
        claim = re.compile(r"最优|最佳|最低|最高|答案是|可行解|求解成功")
        hit = claim.search(report.summary) or claim.search(report.answer)
        if hit:
            raise ExplainError(f"审核未通过，正文不该给结论（出现了「{hit.group()}」）")

    return report


# ---------------------------------------------------------------- 降级模板


def _fmt_value(value: object) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def _template(
    built: Model, run: RunResult, checked: ReviewResult, why: str = "", spec=None
) -> Report:
    """纯代码拼报告：数值全部来自 run，不用模型。"""
    if not checked.ok:
        summary = f"没有得到可信结果（{checked.verdict}，问题出在 {checked.layer or '未知'} 层）"
        answer = checked.notes[0] if checked.notes else "请查看审核意见后重试"
    elif not built.objectives:
        summary = "已给出一个可行方案，没有做优化"
        answer = "按模型约束求得可行解，详见变量取值"
    elif run.pareto:
        rows = []
        for i, point in enumerate(run.pareto[:5]):
            pairs = "、".join(
                f"{k}={_fmt_value(v)}" for k, v in point["objectives"].items()
            )
            rows.append(f"方案{i + 1}：{pairs}")
        summary = f"给出 {len(run.pareto)} 个候选方案（按偏好选一个）"
        answer = "多目标题没有单一最优；候选如下 —— " + "；".join(rows)
    elif run.objectives:
        pairs = "、".join(f"{k}={_fmt_value(v)}" for k, v in list(run.objectives.items())[:4])
        summary = f"给出 {len(run.objectives)} 个目标值（{pairs}）"
        answer = f"多目标题没有单一最优；按偏好从这些目标组合里选：{pairs}"
    else:
        summary = f"求得最优解，目标值 = {_fmt_value(run.objective)}"
        answer = f"目标 {built.objectives[0]['kind']} 的最优值是 {_fmt_value(run.objective)}"

    # 多目标题的解在 pareto 里、run.x 为空；无解时也不该硬凑一句"方案：无变量取值"
    items = list(run.x.items())[:MAX_ITEMS]
    plan = "；".join(f"{k}={_fmt_value(v)}" for k, v in items)
    if len(run.x) > MAX_ITEMS:
        plan += f"（共 {len(run.x)} 个变量，只列前 {MAX_ITEMS} 个）"
    tail = f"；方案：{plan}" if plan else ""

    caveats: list[str] = []
    if built.gaps:
        caveats.append("缺参数：" + ", ".join(g["name"] for g in built.gaps[:3]) + "，结果仅供参考")
    if checked.notes:
        caveats.extend(checked.notes[:2])
    if why:
        caveats.append(why)

    return Report(
        summary=summary,
        answer=f"{answer}{tail}",
        assumptions=[str(a)[:MAX_LEN] for a in getattr(spec, "assumptions", []) or []][
            :MAX_LIST
        ],
        how_to_use=["修改模型里的参数后重新运行即可"],
        caveats=caveats[:MAX_LIST],
        source_refs=[f"Spec.objectives[{i}]" for i in range(len(built.objectives))][:6],
        degraded=True,
    )

