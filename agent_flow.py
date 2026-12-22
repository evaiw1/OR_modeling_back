"""阶段 agent 的编排：preflight → extract → model → code → run → review → explain。

跨阶段闭环：review 判 `layer=model` 时把诊断回灌给 model 重写，判 `layer=code` 时回灌给 code。
只保留带工具的阶段 agent 主流程；旧的固定 pipeline 与图编排在 `old_arch/`。

用法：`result = await asolve_agents("某工厂……")`，产物见 `SolveResult`。
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.base_agent import save_trace, trace_of
from agents.code import CodeResult
from agents.code_agent import acode_agent
from agents.explain import Report
from agents.explain_agent import aexplain_agent
from agents.extract import Spec
from agents.extract_agent import aextract_agent
from agents.model import Model
from agents.model_agent import amodel_agent
from agents.preflight import Preflight
from agents.preflight_agent import apreflight_agent
from checks import format_issues, issue_texts
from checks.extract import check_extract
from checks.model import check_model
from judge.review import ReviewResult, check_code
from runtime.llm import Gateway, GatewayLike
from runtime.sync import run_sync

MAX_EXTRACT_RETRIES = 1        # verify_spec 判不合格时，最多重抽几次
MAX_MODEL_RETRIES = 1          # verify_model / review 判 model 错时，最多重写几次
MAX_CODE_RETRIES = 1           # review 判 code 错时，最多回头重写几次代码
MAX_SECONDS = float(os.getenv("SOLVE_TIMEOUT", "120"))   # 单题总时长上限（秒）


@dataclass(frozen=True)
class Stages:
    """五个 AI 阶段的可注入实现，编排逻辑只写一份。"""

    preflight: Callable[..., Awaitable[Any]]
    extract: Callable[..., Awaitable[Any]]
    model: Callable[..., Awaitable[Any]]
    code: Callable[..., Awaitable[Any]]
    explain: Callable[..., Awaitable[Any]]


def _agent_stages() -> Stages:
    """带工具的阶段 agent 实现（主流程）。"""
    return Stages(
        preflight=apreflight_agent,
        extract=aextract_agent,
        model=amodel_agent,
        code=acode_agent,
        explain=aexplain_agent,
    )


def _artifact_value(obj: Any) -> Any:
    as_dict = getattr(obj, "as_dict", None)
    if not callable(as_dict):
        raise TypeError(f"{type(obj).__name__} 缺少 as_dict，无法写产物快照")
    return as_dict()


def _save_artifact(name: str, obj: Any, trace_dir: str | None) -> None:
    """把阶段结果完整快照写到 `<trace_dir>/artifacts/<name>.json`（失败复盘用）。"""
    if not trace_dir or obj is None:
        return
    folder = Path(trace_dir) / "artifacts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(
        json.dumps(_artifact_value(obj), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _save_stage(name: str, obj: Any, trace_dir: str | None) -> None:
    """阶段完成即落 trace + 完整产物快照（后续阶段失败也能查前序过程）。"""
    if not trace_dir or obj is None:
        return
    usage = getattr(obj, "usage", None)
    record = usage.get("trace") if isinstance(usage, dict) else None
    if isinstance(record, dict):
        save_trace(record, trace_dir)
    _save_artifact(name, obj, trace_dir)


def _rag_requested(use_rag: bool | None) -> bool:
    if use_rag is not None:
        return use_rag
    from rag.integration import rag_enabled_default

    return rag_enabled_default()


def _load_rag_context(question: str) -> tuple[str | None, dict[str, Any]]:
    """检索可选 RAG 上下文；异常一律回退到固定 few-shot。"""
    try:
        from rag.integration import retrieve_context

        context = retrieve_context(question, enabled=True)
        return context.card or None, context.as_trace()
    except Exception as exc:  # noqa: BLE001 - RAG 是可选增强，失败不能阻断主流程
        return None, {
            "enabled": True,
            "rag_cases": [],
            "rag_scores": [],
            "rag_fallback": True,
            "rag_error": f"{type(exc).__name__}: 检索失败，已回退固定 few-shot",
            "rag_injected": False,
        }


def _save_rag_trace(payload: dict[str, Any], trace_dir: str | None) -> None:
    if not trace_dir or not payload.get("enabled"):
        return
    folder = Path(trace_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rag.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


@dataclass
class SolveResult:
    """一次完整求解的产物。字段和管道阶段一一对应。"""

    preflight: Preflight
    spec: Spec | None = None
    model: Model | None = None
    coded: CodeResult | None = None
    checked: ReviewResult | None = None
    report: Report | None = None
    blocked: bool = False                 # preflight 拦下：需要先问用户
    timed_out: bool = False               # 超过单题时长上限，提前停止
    extract_retries: int = 0              # 重抽了几次
    model_retries: int = 0                # 回头重写了 model 几次
    code_retries: int = 0                 # 回头重写了 code 几次
    feedback: list[str] = field(default_factory=list)   # 每次重写的诊断
    issues: dict = field(default_factory=dict)          # {层: 最后一次没解决的问题}
    questions: list[str] = field(default_factory=list)  # blocked 时要问用户的话
    rag: dict = field(default_factory=dict)             # extract 可选检索的留痕
    elapsed_s: float = 0.0
    cost_usd: float = 0.0

    @property
    def ok(self) -> bool:
        """能对外交付：跑到了 review 且结论不是 reject（含 `pass_with_notes`）。"""
        return bool(self.checked and self.checked.ok)

    def as_dict(self) -> dict:
        """给 Web 与批跑用的可序列化视图；`x` 不在这里，调用方决定要不要给全量。"""
        checked, run = self.checked, (self.coded.run if self.coded else None)
        return {
            "blocked": self.blocked,
            "timed_out": self.timed_out,
            "questions": list(self.questions),
            "rag": dict(self.rag),
            "elapsed_s": self.elapsed_s,
            "cost_usd": round(self.cost_usd, 5),
            "retries": {
                "extract": self.extract_retries,
                "model": self.model_retries,
                "code": self.code_retries,
            },
            "verdict": checked.verdict if checked else None,
            "layer": checked.layer if checked else None,
            "unverified": list(checked.unverified) if checked else [],
            "violations": [
                f"{v.get('constraint')}: {v.get('detail')}"
                for v in (checked.violations if checked else [])
            ],
            "status": run.status if run else None,
            "objective": run.objective if run else None,
            "x": dict(run.x) if run else {},
            "model_class": self.model.model_class if self.model else None,
            "gaps": [str(g.get("name")) for g in self.model.gaps] if self.model else [],
            "report": _report_dict(self.report),
            "debug": _debug_dict(self),
        }


def _debug_dict(result: SolveResult) -> dict:
    """失败复盘用：把各阶段的约束原样留一份，否则只能重跑才知道错在哪。"""
    spec, built, checked = result.spec, result.model, result.checked
    coded = result.coded
    return {
        "spec_constraints": [
            {"name": str(c.get("name", "")), "text": str(c.get("text", ""))[:200]}
            for c in (spec.constraints if spec else [])
        ],
        "model_constraints": [
            {
                "name": str(c.get("name", "")),
                "expr": str(c.get("expr", ""))[:200],
                "for_all": [str(x) for x in (c.get("for_all") or [])],
            }
            for c in (built.constraints if built else [])
        ],
        "model_objectives": [str(o.get("expr", ""))[:200] for o in (built.objectives if built else [])],
        "model_variables": [str(v.get("symbol", "")) for v in (built.variables if built else [])],
        "spec_missing": list(spec.missing) if spec else [],
        "code_lines": len((getattr(coded, "code", "") or "").splitlines()) if coded else 0,
        "review_notes": list(checked.notes)[:5] if checked else [],
    }


def _report_dict(report: Report | None) -> dict | None:
    """把 Report 展平成 dict；reject / blocked 时没有报告，返回 None。"""
    if report is None:
        return None
    return {
        "summary": report.summary,
        "answer": report.answer,
        "assumptions": list(report.assumptions),
        "how_to_use": list(report.how_to_use),
        "caveats": list(report.caveats),
        "source_refs": list(report.source_refs),
        "degraded": report.degraded,
    }


def _violation_details(checked: ReviewResult, limit: int = 5) -> str:
    """把违反明细压成一段：表达式 + 绑定的下标 + 实算结果。"""
    pieces: list[str] = []
    for violation in checked.violations[:limit]:
        binding = ", ".join(
            f"{key}={value}" for key, value in (violation.get("binding") or {}).items()
        )
        detail = violation.get("detail") or "?"
        prefix = f"{binding} 时 " if binding else ""
        pieces.append(f"{str(violation['expr'])[:60]}（{prefix}{detail}）")
    return "；".join(pieces)


def _feedback_of(checked: ReviewResult) -> str:
    """把 review 的诊断压成一段可回灌的说明，给 model 层用。"""
    parts: list[str] = [f"审核结论 {checked.verdict}，问题出在 {checked.layer or '未知'} 层。"]
    if checked.violations:
        names = "、".join(dict.fromkeys(v["constraint"] for v in checked.violations))
        parts.append(f"这些约束被违反：{names}。")
        details = _violation_details(checked)
        if details:
            parts.append(f"具体：{details}。")
    parts.extend(checked.notes[:5])
    parts.append("请检查变量定义、目标方向与约束是否与原文一致后重写。")
    return " ".join(part for part in parts if part)


def _budget(deadline: float) -> float:
    """还剩多少秒。"""
    # 耗尽时给极小值而非 1 秒兜底：每阶段各白拿 1 秒，总时长会远超上限。
    return max(0.001, deadline - time.perf_counter())


def _code_feedback_of(checked: ReviewResult) -> str:
    """把「解违反了哪些约束」压成一段给 code 的说明。"""
    if not checked.violations:
        # coverage 类 reject 没有违反项，不拿 notes 顶替就只剩一句「违反了：未知」。
        return "解不可用：" + "；".join(checked.notes[-2:])
    names = "、".join(dict.fromkeys(v["constraint"] for v in checked.violations))
    details = _violation_details(checked)
    parts = [
        f"上一版代码算出的解违反了模型里的约束：{names}。",
        f"具体：{details}。" if details else "",
        "请逐项核对代码是否照抄了模型：",
        "① 变量的下标顺序（模型 x[m][r] 就不要写成 x[r][m]）；",
        "② 约束方向（<= / >= / ==）与系数；③ 是否漏写某条约束。",
    ]
    return " ".join(p for p in parts if p)


def admissible(result: SolveResult) -> tuple[bool, list[str]]:
    """这个结果能不能当案例存进案例库。返回 (是否合格, 原因列表)。"""
    reasons: list[str] = []
    if result.blocked:
        reasons.append("blocked：缺数据")
    if result.timed_out:
        reasons.append("超时未完成")

    checked = result.checked
    if checked is None:
        reasons.append("没有审核结论")
        return False, reasons
    if checked.verdict != "pass":
        reasons.append(f"结论是 {checked.verdict}，不是 pass")
    if checked.unverified:
        reasons.append(f"{len(checked.unverified)} 条约束没验上：{checked.unverified[:3]}")

    if result.model and result.model.gaps:
        gaps = [g.get("name") for g in result.model.gaps][:3]
        reasons.append(f"模型有 {len(result.model.gaps)} 个缺口：{gaps}")

    coverage = [c for c in checked.checks if c.name == "coverage"]
    if coverage and not coverage[0].ok:
        reasons.append(f"解里缺变量：{coverage[0].detail}")

    ok = not reasons
    if ok and result.report is not None and result.report.degraded:
        # 只提示，不拦：报告模板其实比模型措辞更保守
        reasons.append("备注：报告走了降级模板（不影响案例可用性）")
    return ok, reasons


def _accumulate(result: SolveResult, usage: dict | None) -> None:
    if usage:
        result.cost_usd += float(usage.get("cost_usd", 0.0))



def _apply_answers(spec: Spec, answers: dict | None) -> None:
    """把用户补充的值补进 Spec.parameters，只覆盖标量参数。"""
    if not answers:
        return
    by_name = {str(p.get("name")): p for p in spec.parameters}
    applied: set[str] = set()
    for name, value in answers.items():
        key = str(name).strip()
        if not key:
            continue
        existing = by_name.get(key)
        if existing is not None:
            kind = str(existing.get("kind") or "scalar")
            # vector/matrix 被单个值覆盖会破坏形状，且此时校验已跑完，下游会拿坏参数建模。
            if kind == "scalar" and not existing.get("index"):
                existing["value"] = str(value)
                applied.add(key)
            else:
                spec.warnings.append(
                    f"用户补充的 {key}={value!r} 未采用：原参数是 {kind}"
                    f"（index={existing.get('index')}），单个值会破坏形状"
                )
            continue
        spec.parameters.append(
            {
                "name": key,
                "kind": "scalar",
                "index": [],
                "value": str(value),
                "unit": "",
                "source": "assumption",
            }
        )
        applied.add(key)
    # 只有真的填进去了才算"不再缺失"（被拒的形状不符仍算缺）
    spec.missing = [m for m in spec.missing if str(m) not in applied]


async def _extract_verified(
    question: str, expected_kind: str | None, gw: GatewayLike, result: SolveResult,
    max_retries: int, answers: dict | None = None, *, stages: Stages,
    trace_dir: str | None = None, rag_card: str | None = None,
) -> Spec:
    """extract ⇄ verify_spec：不合格就带问题重抽。"""
    feedback: str | None = None
    spec = await stages.extract(
        question, gw, expected_kind=expected_kind, feedback=feedback, answers=answers,
        rag_card=rag_card,
    )
    _accumulate(result, spec.usage)
    _save_stage("spec", spec, trace_dir)
    for _ in range(max_retries + 1):
        report = check_extract(spec.as_dict(), question, answers=answers)
        errors = report.errors
        if not errors or result.extract_retries >= max_retries:
            result.issues["extract"] = issue_texts(errors)
            return spec
        feedback = format_issues(errors)
        result.feedback.append(feedback)
        result.extract_retries += 1
        spec = await stages.extract(
            question, gw, expected_kind=expected_kind, feedback=feedback, answers=answers,
            rag_card=rag_card,
        )
        _accumulate(result, spec.usage)
        _save_stage("spec", spec, trace_dir)
    return spec


async def _model_verified(
    spec: Spec, gw: GatewayLike, result: SolveResult, max_retries: int, *, stages: Stages,
    trace_dir: str | None = None,
) -> tuple[Model, str | None]:
    """model ⇄ verify_model：不合格就带问题重写。返回 (模型, 首轮 code 反馈)。"""
    feedback: str | None = None
    built = await stages.model(spec, gw, feedback=feedback)
    _accumulate(result, built.usage)
    _save_stage("model", built, trace_dir)
    for _ in range(max_retries + 1):
        # 显式校验而非读 built.issues：打回策略要对任何来源的 Model 生效。
        errors = check_model(built.as_dict(), spec).errors
        if not errors or result.model_retries >= max_retries:
            result.issues["model"] = issue_texts(errors)
            return built, None
        feedback = format_issues(errors)
        result.feedback.append(feedback)
        result.model_retries += 1
        built = await stages.model(spec, gw, feedback=feedback)
        _accumulate(result, built.usage)
        _save_stage("model", built, trace_dir)
    return built, None


async def _leg_preflight(
    question: str, gw: GatewayLike, deadline: float, stages: Stages,
    trace_dir: str | None = None,
) -> Preflight:
    """阶段 1：预检，超时按放行处理。"""
    try:
        pre = await asyncio.wait_for(stages.preflight(question, gw), timeout=_budget(deadline))
    except TimeoutError:
        # 校验型阶段的失败不该变成新的失败点，所以放过。
        pre = Preflight(can_start=True, skipped=True, reason="preflight 超时，已放行")
    _save_stage("preflight", pre, trace_dir)
    return pre


async def _leg_extract(
    question: str,
    pre: Preflight,
    gw: GatewayLike,
    result: SolveResult,
    deadline: float,
    max_retries: int,
    answers: dict | None,
    stages: Stages,
    trace_dir: str | None = None,
    rag_card: str | None = None,
) -> Spec | None:
    """阶段 2：extract ⇄ verify_spec；缺数据就 blocked。返回 None 表示提前结束。"""
    try:
        spec = await asyncio.wait_for(
            _extract_verified(
                question, pre.problem_kind, gw, result, max_retries, answers,
                stages=stages, trace_dir=trace_dir, rag_card=rag_card,
            ),
            timeout=_budget(deadline),
        )
    except TimeoutError:
        result.timed_out = True
        return None

    # 先留痕再判缺：blocked 的结果也要能回看原文被抽成了什么
    result.spec = spec

    # 用户补过数据就先用上（可能因此不再缺）；随后只剩真缺的才算 blocked
    _apply_answers(spec, answers)
    _save_stage("spec", spec, trace_dir)
    report = check_extract(spec.as_dict(), question, answers=answers)
    if report.blocked:
        result.blocked = True
        result.questions = report.questions
        return None
    return spec


async def _leg_model(
    spec: Spec, gw: GatewayLike, result: SolveResult, deadline: float, max_retries: int,
    stages: Stages,
    trace_dir: str | None = None,
) -> tuple[Model, str | None] | None:
    """阶段 3：model ⇄ verify_model。返回 (模型, 首轮代码反馈)。"""
    try:
        built, code_feedback = await asyncio.wait_for(
            _model_verified(spec, gw, result, max_retries, stages=stages, trace_dir=trace_dir),
            timeout=_budget(deadline),
        )
    except TimeoutError:
        result.timed_out = True
        return None
    return built, code_feedback


async def _leg_code(
    built: Model,
    spec: Spec,
    gw: GatewayLike,
    result: SolveResult,
    deadline: float,
    code_feedback: str | None,
    max_model_retries: int,
    max_code_retries: int,
    stages: Stages,
    trace_dir: str | None = None,
) -> tuple[Model, CodeResult, ReviewResult] | None:
    """阶段 4：code ⇄ review 闭环，按 review 判定的层决定重写模型还是重写代码。"""
    while True:
        try:
            coded = await asyncio.wait_for(
                stages.code(built, gw, initial_feedback=code_feedback),
                timeout=_budget(deadline),
            )
        except TimeoutError:
            result.timed_out = True
            return None
        result.coded = coded
        _accumulate(result, coded.usage)
        _save_stage("code", coded, trace_dir)

        checked = check_code(built, coded.run, spec).result
        result.checked = checked
        _save_stage("review", checked, trace_dir)
        if checked.ok:
            return built, coded, checked

        if checked.layer == "model" and result.model_retries < max_model_retries:
            model_feedback = _feedback_of(checked)
            result.feedback.append(model_feedback)
            result.model_retries += 1
            code_feedback = None
            built = await stages.model(spec, gw, feedback=model_feedback)
            _accumulate(result, built.usage)
            _save_stage("model", built, trace_dir)
            result.model = built
            continue

        if checked.layer == "code" and result.code_retries < max_code_retries:
            code_feedback = _code_feedback_of(checked)
            result.feedback.append(code_feedback)
            result.code_retries += 1
            continue
        return built, coded, checked


async def _leg_explain(
    built: Model,
    coded: CodeResult,
    checked: ReviewResult,
    spec: Spec,
    gw: GatewayLike,
    result: SolveResult,
    deadline: float,
    stages: Stages,
    trace_dir: str | None = None,
) -> bool:
    """阶段 5：解释，只处理超时（失败降级在 aexplain_agent 内部）。"""
    try:
        report = await asyncio.wait_for(
            stages.explain(built, coded.run, checked, gw, spec), timeout=_budget(deadline)
        )
    except TimeoutError:
        result.timed_out = True
        return False
    result.report = report
    _accumulate(result, report.usage)
    _save_stage("report", report, trace_dir)
    return True


def _persist_traces(result: SolveResult, trace_dir: str | None) -> None:
    """把各阶段留下的 StageTrace 落到 `trace_dir`（通常是 runs/trace/<task_id>）。"""
    if not trace_dir:
        return
    stages = (result.preflight, result.spec, result.model, result.coded, result.report)
    for obj in stages:
        if obj is None:
            continue
        usage = getattr(obj, "usage", None)
        record = usage.get("trace") if isinstance(usage, dict) else None
        if isinstance(record, dict):
            save_trace(record, trace_dir)


def _finish(result: SolveResult, started: float, trace_dir: str | None = None) -> SolveResult:
    """收尾：记总耗时 + 落阶段 trace。"""
    result.elapsed_s = round(time.perf_counter() - started, 1)
    _persist_traces(result, trace_dir)
    return result


def _persist_error(exc: BaseException, trace_dir: str | None) -> None:
    """主链路阶段抛错时也落一份 trace（与图节点同一口径），然后原样上抛。"""
    if not trace_dir:
        return
    trace = trace_of(exc)
    if trace is None:
        record: dict = {
            "stage": "unknown",
            "outcome": "error",
            "turns": 0,
            "tool_calls": [],
            "notes": [f"{type(exc).__name__}: {exc}"[:200]],
        }
    else:
        record = trace.as_dict()
        record["outcome"] = "error"
        record.setdefault("notes", []).append(f"{type(exc).__name__}: {exc}"[:200])
    save_trace(record, trace_dir)


async def _asolve(
    question: str,
    stages: Stages,
    gateway: GatewayLike | None = None,
    max_extract_retries: int = MAX_EXTRACT_RETRIES,
    max_model_retries: int = MAX_MODEL_RETRIES,
    with_explain: bool = True,
    max_code_retries: int = MAX_CODE_RETRIES,
    max_seconds: float | None = None,
    answers: dict | None = None,
    trace_dir: str | None = None,
    use_rag: bool | None = None,
) -> SolveResult:
    """编排主体：五个阶段的具体实现在 `stages` 里，打回与预算逻辑共用。"""
    started = time.perf_counter()
    deadline = started + (max_seconds if max_seconds is not None else MAX_SECONDS)
    gw: GatewayLike
    if gateway is None:
        gw = Gateway()
    else:
        gw = gateway

    pre = await _leg_preflight(question, gw, deadline, stages, trace_dir)
    result = SolveResult(preflight=pre)
    _accumulate(result, pre.usage)
    if not pre.can_start:
        result.blocked = True
        result.questions = list(pre.questions)
        return _finish(result, started, trace_dir)

    rag_card: str | None = None
    if _rag_requested(use_rag):
        rag_card, rag_trace = _load_rag_context(question)
        result.rag = rag_trace
        _save_rag_trace(result.rag, trace_dir)
    else:
        result.rag = {"enabled": False}

    spec = await _leg_extract(
        question, pre, gw, result, deadline, max_extract_retries, answers, stages, trace_dir,
        rag_card=rag_card,
    )
    if spec is None:
        return _finish(result, started, trace_dir)

    model_leg = await _leg_model(
        spec, gw, result, deadline, max_model_retries, stages, trace_dir
    )
    if model_leg is None:
        return _finish(result, started, trace_dir)
    built, code_feedback = model_leg
    result.model = built

    code_leg = await _leg_code(
        built, spec, gw, result, deadline, code_feedback,
        max_model_retries, max_code_retries, stages, trace_dir,
    )
    if code_leg is None:
        return _finish(result, started, trace_dir)
    built, coded, checked = code_leg

    if with_explain and not await _leg_explain(
        built, coded, checked, spec, gw, result, deadline, stages, trace_dir
    ):
        return _finish(result, started, trace_dir)
    return _finish(result, started, trace_dir)


async def asolve_agents(
    question: str,
    gateway: GatewayLike | None = None,
    max_extract_retries: int = MAX_EXTRACT_RETRIES,
    max_model_retries: int = MAX_MODEL_RETRIES,
    with_explain: bool = True,
    max_code_retries: int = MAX_CODE_RETRIES,
    max_seconds: float | None = None,
    answers: dict | None = None,
    trace_dir: str | None = None,
    use_rag: bool | None = None,
) -> SolveResult:
    """主流程：五个 AI 阶段走带工具的阶段 agent，编排/校验/打回仍走同一套。"""
    try:
        return await _asolve(
            question,
            _agent_stages(),
            gateway=gateway,
            max_extract_retries=max_extract_retries,
            max_model_retries=max_model_retries,
            with_explain=with_explain,
            max_code_retries=max_code_retries,
            max_seconds=max_seconds,
            answers=answers,
            trace_dir=trace_dir,
            use_rag=use_rag,
        )
    except Exception as exc:
        _persist_error(exc, trace_dir)
        raise


def solve(
    question: str,
    gateway: GatewayLike | None = None,
    max_extract_retries: int = MAX_EXTRACT_RETRIES,
    max_model_retries: int = MAX_MODEL_RETRIES,
    with_explain: bool = True,
    max_code_retries: int = MAX_CODE_RETRIES,
    max_seconds: float | None = None,
    answers: dict | None = None,
    use_rag: bool | None = None,
) -> SolveResult:
    """同步版本：自己建 gateway 并负责关连接。"""
    return run_sync(
        asolve_agents,
        question,
        gateway=gateway,
        max_extract_retries=max_extract_retries,
        max_model_retries=max_model_retries,
        with_explain=with_explain,
        max_code_retries=max_code_retries,
        max_seconds=max_seconds,
        answers=answers,
        use_rag=use_rag,
    )

if __name__ == "__main__":
    import sys

    text = " ".join(sys.argv[1:]) or (
        "一家饲料厂要配 1 吨饲料，蛋白质不低于 30%、纤维不超过 5%。"
        "豆粕：蛋白 45%、纤维 3%、3200 元/吨; 玉米：蛋白 9%、纤维 2%、1800 元/吨。"
        "求成本最低的配方。"
    )
    out = solve(text)
    print(f"阶段：preflight={'拦下' if out.blocked else 'ok'}"
          f"  extract_retries={out.extract_retries}"
          f"  model_retries={out.model_retries}  code_retries={out.code_retries}"
          f"  verdict={out.checked.verdict if out.checked else '-'}")
    if out.blocked:
        print("需要问用户：", out.questions or out.preflight.questions)
    else:
        objective = out.coded.run.objective if out.coded else "-"
        status = out.coded.run.status if out.coded else "-"
        print(f"目标值：{objective}  求解状态：{status}  耗时 {out.elapsed_s}s  成本 ${out.cost_usd:.4f}")
        if out.checked and out.checked.violations:
            print(f"违反约束：{[v['constraint'] for v in out.checked.violations]}")
        print("审核备注：", (out.checked.notes if out.checked else ["-"])[:2])
        print("报告：", out.report.summary if out.report else "-")
    for note in out.feedback:
        print("重写诊断：", note[:100])
