"""求解器注册表：能力探测 + 按模型类型选型 + 各自的 API 卡。

为什么要有这一层：
1. `code` agent 只会写"当前这个求解器"的代码，不该在提示词里赌它记得哪个 API;
2. 一个求解器失败（超时/不支持），能自动换下一个;
3. 每个后端只需要一张 150~250 token 的 API 卡，比灌官方文档便宜两个数量级。

用法：

    from runtime.solvers import pick, describe
    plan = pick("MILP")            # → [Solver(pulp_cbc), Solver(gurobi)]
    print(plan[0].card)            # 注入提示词

协议：每个 Solver 的代码最后都要打印同一行 JSON，见 sandbox.py 的约定。
"""

from __future__ import annotations

import importlib
import importlib.util
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, lru_cache, partial

# pulp 探测 Gurobi 时会 warn「license expired」，不是错误，只是噪音。
# 放在模块级：probe 有 lru_cache，注册晚一次就漏一次。
warnings.filterwarnings("ignore", message="GUROBI error", module=r"pulp.*")

# 统一的输出协议（三个后端共用）
OUTPUT_PROTOCOL = """
最后**必须**只打印一行 JSON（其它行都不要打印）：
{"status": "optimal|feasible|infeasible|unbounded|error", "objective": <数值>, "x": {"变量名": 数值}}
- 状态映射：最优→optimal、可行→feasible、不可行→infeasible、无界→unbounded
- 多目标时用 "objectives": {"目标名": 数值} 代替 "objective"
- 变量取值 round(…, 6)，键用符号原名（如 "x[i]"）
"""


# ---------------------------------------------------------------- PuLP + CBC


def _probe_pulp() -> bool:
    try:
        pulp = importlib.import_module("pulp")
    except ImportError:
        return False
    return "PULP_CBC_CMD" in pulp.listSolvers(onlyAvailable=True)




# ---------------------------------------------------------------- CP-SAT


def _probe_cpsat() -> bool:
    try:
        importlib.import_module("ortools.sat.python.cp_model")
    except ImportError:
        return False
    return True




# ---------------------------------------------------------------- Gurobi


def _probe_gurobi() -> bool:
    """真建一个空模型，确认 license 有效。

    只 import 是不够的：license 过期时 import 照样成功，要到 `gp.Model()` 才抛错。
    不在这里拦住的话，`pick("QP")` 会给出 gurobi，然后到 code 运行阶段才炸。
    探测有副作用（建 env），用 lru_cache 挡住重复调用。
    """
    try:
        gp = importlib.import_module("gurobipy")
    except ImportError:
        return False
    try:
        probe = gp.Model()
        probe.setParam("OutputFlag", 0)
        probe.dispose()
    except gp.GurobiError:       # license 过期/缺失，或 license 服务连不上
        return False
    return True


_probe_gurobi = lru_cache(maxsize=1)(_probe_gurobi)


def _gurobi_installed() -> bool:
    """装没装（不管 license），用于给出更准的提示。"""
    return importlib.util.find_spec("gurobipy") is not None




# ---------------------------------------------------------------- SciPy（免费 QP 兜底）


def _probe_scipy() -> bool:
    try:
        from scipy.optimize import minimize  # noqa: F401 — 只探可导入性
    except ImportError:
        return False
    return True




# ---------------------------------------------------------------- SCIP


def _probe_scip() -> bool:
    """建一个空模型确认能用（SCIP 免费、无 license，正常不会失败）。"""
    try:
        from pyscipopt import Model
    except ImportError:
        return False
    try:
        probe = Model()
        probe.hideOutput()
    except Exception:            # noqa: BLE001 — 原生库缺失/损坏时什么都可能抛
        return False
    return True


_probe_scip = lru_cache(maxsize=1)(_probe_scip)




# ---------------------------------------------------------------- API 卡
def _version(module: str | None) -> str:
    """取后端版本号（取不到就 `?`）：卡片里的版本号是唯一动态部分。"""
    if not module:
        return ""
    try:
        return str(importlib.import_module(module).__version__)
    except (ImportError, AttributeError):
        return "?"


def _card(key: str, module: str | None) -> str:
    """后端 API 卡：文本在 `prompts/solvers.json`——它最终注入 code 阶段的提示词。"""
    from prompts import solver_card

    return solver_card(key, version=_version(module))



# ---------------------------------------------------------------- 注册表


@dataclass(frozen=True)
class Solver:
    """一个可用的后后端。"""

    key: str
    label: str
    kinds: frozenset[str]      # 支持的 model_class
    license: str
    install: str               # 装不上时给用户的提示
    probe: Callable[[], bool]
    card_fn: Callable[[], str]
    # True 表示只能解全连续模型：模型里有整数/0-1 变量时不能选它
    continuous_only: bool = False

    @cached_property
    def available(self) -> bool:
        """探一次就缓存：Gurobi 的 license 探测一次 ~90ms，每轮 code 都要 pick 好几次。

        探测本身有副作用（gurobipy 会往 cwd 写 gurobi.log），缓存也顺带减少这些噪音。
        """
        return bool(self.probe())

    @property
    def card(self) -> str:
        """注入提示词的 API 卡：后端用法 + 统一的输出协议。

        卡文本在 `prompts/solvers.json`（按提示词存），这里只负责拼上
        「最后一行 print JSON」的协议——`code` 阶段的输出契约只有这一处。
        """
        return self.card_fn() + OUTPUT_PROTOCOL

    def __repr__(self) -> str:  # 便于打印选型结果
        return f"<{self.key} {self.label} kinds={sorted(self.kinds)}>"


SOLVERS: tuple[Solver, ...] = (
    Solver(
        key="pulp_cbc",
        label="PuLP + CBC",
        kinds=frozenset({"LP", "MILP"}),
        license="开源 (EPL)",
        install="pip install pulp",
        probe=_probe_pulp,
        card_fn=partial(_card, "pulp_cbc", "pulp"),
    ),
    Solver(
        key="cpsat",
        label="OR-Tools CP-SAT",
        kinds=frozenset({"CP"}),
        license="开源 (Apache-2.0)",
        install="pip install ortools",
        probe=_probe_cpsat,
        card_fn=partial(_card, "cpsat", "ortools"),
    ),
    Solver(
        key="gurobi",
        label="Gurobi",
        kinds=frozenset({"LP", "MILP", "QP"}),
        license="商业（学术免费，需 license）",
        install="pip install gurobipy && 配置 license",
        probe=_probe_gurobi,
        card_fn=partial(_card, "gurobi", None),
    ),
    Solver(
        key="scipy_qp",
        label="SciPy SLSQP",
        kinds=frozenset({"QP"}),
        license="开源 (BSD)",
        install="pip install scipy",
        probe=_probe_scipy,
        card_fn=partial(_card, "scipy_qp", "scipy"),
        continuous_only=True,
    ),
    Solver(
        key="scip",
        label="SCIP (PySCIPOpt)",
        kinds=frozenset({"QP"}),
        license="开源 (Apache-2.0)",
        install="pip install pyscipopt",
        probe=_probe_scip,
        card_fn=partial(_card, "scip", "pyscipopt"),
    ),
)


# 越靠前越优先; 不可用的会被 pick() 自动剔除。
PREFERENCE: dict[str, tuple[str, ...]] = {
    "LP": ("pulp_cbc", "gurobi"),
    "MILP": ("pulp_cbc", "gurobi"),
    # CBC 不支持二次目标：Gurobi > SciPy（连续 QP，快）> SCIP（支持整数+二次）
    # 有整数变量时 SciPy 会被 continuous_only 过滤掉，自动落到 SCIP
    "QP": ("gurobi", "scipy_qp", "scip"),
    "CP": ("cpsat",),
}



def reason_unavailable(model_class: str, flags: dict | None = None) -> str:
    """没有可用求解器时给一条能照着办的说明。"""
    flags = flags or {}
    if model_class == "QP":
        if flags.get("nonlinear_in_constraint"):
            return (
                "约束里有变量相乘或 max/min 带变量，不是标准 QP。"
                "先线性化（0-1 × 连续用 McCormick，含 max 的引入辅助变量）再解。"
            )
        if flags.get("convex") is False:
            return (
                "二次目标不是凸的（Q 非半正定），凸 QP 求解器解不了；"
                "要么装 Gurobi 用非凸求解，要么线性化。"
            )
        if flags.get("has_integer"):
            return (
                "二次目标 + 整数变量（MIQP）：SciPy SLSQP 只能解连续模型。"
                "装 SCIP（pip install pyscipopt，免费免 license）即可解。"
            )
        return "二次目标需要 Gurobi（pip install gurobipy 并配 license）或 SciPy（pip install scipy）。"
    return f"{model_class} 没有可用求解器。"


def available_solvers() -> list[Solver]:
    """当前环境里真正可用的求解器（探测过一遍）。"""
    return [s for s in SOLVERS if s.available]


def pick(model_class: str, *, has_integer: bool | None = None) -> list[Solver]:
    """按模型类型返回候选求解器（已可用的排前面，不可用的直接剔除）。

    `has_integer=True` 时剔除只支持连续变量的后端（如 SciPy SLSQP）——
    不然会选出 SLSQP 去解一个带整数变量的模型，然后必然失败。
    """
    order = PREFERENCE.get(model_class.upper(), ("pulp_cbc",))
    by_key = {s.key: s for s in SOLVERS}
    plan = [by_key[k] for k in order if k in by_key and by_key[k].available]
    if has_integer:
        plan = [s for s in plan if not s.continuous_only]
    return plan


def describe() -> str:
    """打印当前环境的求解能力，排查问题用。"""
    lines = ["求解器能力："]
    for s in SOLVERS:
        mark = "✅" if s.available else "❌"
        lines.append(
            f"  {mark} {s.key:<10}{s.label:<18}"
            f"kinds={','.join(sorted(s.kinds)):<14}{s.license}"
        )
        if not s.available:
            if s.key == "gurobi" and _gurobi_installed():
                lines.append(
                    "     已安装但 license 不可用：检查 gurobi.lic 是否过期"
                    "（gurobi.com 可申请免费 license，变量 ≤2000 够用）"
                )
            else:
                lines.append(f"     装法：{s.install}")
    for kind in ("LP", "MILP", "QP", "CP"):
        plan = pick(kind)
        names = " → ".join(s.key for s in plan) or "（无可用求解器）"
        lines.append(f"  {kind:<5} 选型：{names}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
