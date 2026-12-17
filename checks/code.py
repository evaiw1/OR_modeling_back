"""code 阶段的检查：解的输出契约（`solution_contract_problem`）与统一报告。

`check_contract` 只做输出契约的轻量检查（变量齐全 / 未平铺在顶层），供 `acode` 循环与
code agent 的 `run_code` / accept 在真值审核前先自查；完整的真值审核（约束代回、目标、
覆盖）在 `judge.review`，`judge.review.check_code` 把两者合成统一报告（`result=ReviewResult`）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from checks import ERROR, CheckReport, Issue

if TYPE_CHECKING:
    # 只为了类型注解：checks 不该在运行时依赖 agents（依赖方向是 agents → checks）。
    from agents.model import Model
    from runtime.sandbox import RunResult


def solution_contract_problem(built: Model, run: RunResult) -> str | None:
    """解里缺变量时返回给模型的修改指引；变量齐全则返回 None。

    两种真实情况都见过：

    1. `industryor-33` 第一版把变量**平铺在顶层** `{"x[apple]": 60}`，
       契约要求 `{"x": {"x[apple]": 60}}`；
    2. 同题第二版只输出了连续变量 `x[f]`，**漏了 0-1 变量 `y[f]`**，
       于是所有用到 `y` 的约束都 `NameError`，降级成 `pass_with_notes`。

    这类问题到 review 阶段只能降级或拒收，代价是一整道题；在这里发现就能让它自己改一次。
    """
    if not built.variables:
        return None
    declared: list[str] = []
    for var in built.variables:
        base = str(var.get("symbol", "")).split("[")[0]
        if base and base not in declared:
            declared.append(base)
    got = {str(key).split("[")[0] for key in run.x}
    missing = [base for base in declared if base not in got]
    if not missing:
        return None

    if not run.x:
        for line in (run.stdout or "").splitlines():
            if any(f'"{base}[' in line or f'"{base}":' in line for base in declared):
                return (
                    "结果 JSON 的结构不对：变量取值被平铺在了顶层。\n"
                    '要求形如 {"status": "optimal", "objective": 123.0, '
                    '"x": {"x[a]": 1.0, "x[b]": 2.0}}\n'
                    "也就是**所有变量放进 `x` 字段**的 dict 里，键写成模型中声明的符号写法。"
                )
        return (
            "结果 JSON 里没有任何变量取值。\n"
            '要求形如 {"status": "optimal", "objective": 123.0, "x": {"x[a]": 1.0}}\n'
            f"请把模型里的每个变量都写进 `x` 字段：{declared[:6]}"
        )

    return (
        f"结果 JSON 里的变量不全，缺 {missing}。\n"
        "`x` 里必须包含**模型声明的每一个变量**，包括 0-1 变量与辅助变量；"
        "哪怕取值为 0 也要写出来，否则用到它们的约束无法验算。\n"
        f"当前只给了 {sorted(got)}，应包含 {declared}"
    )


def check_contract(built: Model, run: RunResult) -> CheckReport:
    """输出契约的统一报告：有问题时 `errors` 里是一条 CD01（message 即修改指引）。"""
    report = CheckReport()
    problem = solution_contract_problem(built, run)
    if problem is not None:
        report.issues.append(
            Issue(
                "CD01",
                ERROR,
                "solution",
                problem,
                hint="把模型声明的每个变量都写进结果 JSON 的 x 字段（键用声明的符号写法）",
            )
        )
    return report
