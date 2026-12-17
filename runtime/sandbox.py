"""沙箱：把生成的代码放进独立子进程执行，返回状态、目标值、变量取值与错误分类。

用法：`result = run_code(code)` 拿 `RunResult`，异步调用用 `await arun_code(code)`。
不做禁网与内存硬上限（Windows 上要容器才能真隔离）。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# 生成代码须在最后一行打印结果 JSON，status 取下列值之一
STATUSES = {"optimal", "feasible", "infeasible", "unbounded", "error"}

# 生成代码的临时目录根：放在工作区内，不依赖系统 TEMP 是否可写
_TMP_ROOT = Path(__file__).resolve().parent.parent / "runs" / ".tmp"

# 只保留运行必需的环境变量，避免把密钥带进不可信进程
KEEP_ENV = (
    "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP",
    "HOMEDRIVE", "HOMEPATH", "USERPROFILE", "COMSPEC", "PATHEXT",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
)

_PY_ENV = {
    "PYTHONIOENCODING": "utf-8",
    # pulp 探测 Gurobi 时会 warn（license 过期），不是错误，别混进 stderr
    "PYTHONWARNINGS": "ignore:GUROBI error",
    "PYTHONUTF8": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
}


class SandboxError(RuntimeError):
    """沙箱自身出错，与生成代码无关。"""


@dataclass
class RunResult:
    """一次执行的结果。"""

    ok: bool = False
    status: str = "error"
    objective: float | None = None
    objectives: dict = field(default_factory=dict)
    # 多目标时的一组互不支配解：每点 {"objectives": {...}, "x": {...}}
    pareto: list[dict] = field(default_factory=list)
    x: dict = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    elapsed_s: float = 0.0
    error_type: str | None = None   # syntax | dependency | timeout | semantic | runtime
    exit_code: int | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _clean_env(extra: dict | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in KEEP_ENV}
    env.update(_PY_ENV)
    if extra:
        # 显式传入的变量不许覆盖 python 运行参数
        env.update({k: str(v) for k, v in extra.items() if k not in _PY_ENV})
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    """Windows 上 taskkill /T 杀整棵树; 其它平台 killpg。"""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        else:  # pragma: no cover — 只在 POSIX 上走这里
            # Windows 上 os 没有 killpg/getpgid，用 getattr 取，避免静态检查报错
            killpg = getattr(os, "killpg", None)
            getpgid = getattr(os, "getpgid", None)
            if killpg is not None and getpgid is not None:
                killpg(getpgid(proc.pid), 9)
    except (OSError, subprocess.SubprocessError):
        # 杀不掉也不要紧，下面还会 proc.kill() 兜一次
        pass
    finally:
        if proc.poll() is None:
            proc.kill()


def _classify(stderr: str, exit_code: int, timed_out: bool) -> str | None:
    """按 stderr 与退出码把失败归类成 timeout/syntax/dependency/runtime。"""
    if timed_out:
        return "timeout"
    if re.search(r"^\s*(SyntaxError|IndentationError|TabError)", stderr, re.MULTILINE):
        return "syntax"
    if re.search(r"^\s*(ModuleNotFoundError|ImportError)", stderr, re.MULTILINE):
        return "dependency"
    if exit_code != 0:
        return "runtime"
    return None     # 退出码 0 但解析不出结果，由调用方判 semantic


def _parse_result(stdout: str) -> tuple[dict | None, str | None]:
    """从 stdout 里找最后一行合法 JSON。返回 (结果, 错误说明)。"""
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "status" in payload:
            return payload, None
    return None, "stdout 里没有约定的结果 JSON"


def _parse_pareto(raw: object) -> list[dict]:
    """解析 Pareto 点列表，丢弃目标值不是数字的点；解可以为空。"""
    if not isinstance(raw, list):
        return []
    points: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        objs = item.get("objectives")
        if not isinstance(objs, dict):
            continue
        clean = {str(k): float(v) for k, v in objs.items() if isinstance(v, (int, float))}
        if not clean:
            continue
        solution = item.get("x")
        points.append(
            {"objectives": clean, "x": {str(k): v for k, v in solution.items()}
             if isinstance(solution, dict) else {}}
        )
    return points


def run_code(
    code: str,
    *,
    timeout: float = 60.0,
    extra_env: dict | None = None,
    keep_dir: bool = False,
) -> RunResult:
    """跑一段生成的代码，返回结构化结果。"""
    if not code.strip():
        raise SandboxError("代码为空")

    started = time.perf_counter()
    try:
        # 建在工作区内而非系统 temp：受限环境下系统 temp 不可写
        _TMP_ROOT.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix="dsh_run_", dir=str(_TMP_ROOT))
    except OSError as exc:  # pragma: no cover - 环境问题
        raise SandboxError(f"创建临时目录失败：{exc}") from exc
    path = Path(tmp)
    script = path / "main.py"
    try:
        script.write_text(code, encoding="utf-8")
        cmd = [sys.executable, "-I", "-X", "utf8", str(script)]
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        # 子进程 TEMP 也指向沙箱目录，防 PuLP 写 MPS 时落到系统 temp
        env = _clean_env(
            {**(extra_env or {}), "TEMP": tmp, "TMP": tmp, "TMPDIR": tmp}
        )
        proc = subprocess.Popen(
            cmd,
            cwd=str(path),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
            stdout, stderr = proc.communicate()
        elapsed = time.perf_counter() - started
        exit_code = proc.returncode
    finally:
        if not keep_dir:
            import shutil

            shutil.rmtree(path, ignore_errors=True)

    result = RunResult(
        stdout=(stdout or "")[-8000:],
        stderr=(stderr or "")[-8000:],
        elapsed_s=round(elapsed, 3),
        exit_code=exit_code,
    )
    error_type = _classify(result.stderr, exit_code or 0, timed_out)
    if error_type:
        result.error_type = error_type
        result.status = "error"
        return result

    payload, why = _parse_result(result.stdout)
    if payload is None:
        result.error_type = "semantic"
        result.status = "error"
        result.stderr = (result.stderr + "\n" + (why or "")).strip()
        return result

    status = str(payload.get("status", "error")).strip().lower()
    result.status = status if status in STATUSES else "error"
    objective = payload.get("objective")
    result.objective = float(objective) if isinstance(objective, (int, float)) else None
    objectives = payload.get("objectives")
    if isinstance(objectives, dict):
        result.objectives = {
            str(k): float(v) for k, v in objectives.items() if isinstance(v, (int, float))
        }
    result.pareto = _parse_pareto(payload.get("pareto"))
    values = payload.get("x")
    if not isinstance(values, dict):
        # 解偶尔写在别的键下（如 "y"）：只收 dict 型候选，跳过控制字段
        for key, candidate in payload.items():
            if key in {"status", "objective", "objectives"}:
                continue
            if isinstance(candidate, dict):
                values = candidate
                break
    if isinstance(values, dict):
        result.x = {str(k): v for k, v in values.items()}
    result.ok = result.status in {"optimal", "feasible"} and result.error_type is None
    return result


async def arun_code(
    code: str,
    *,
    timeout: float = 60.0,
    extra_env: dict | None = None,
    keep_dir: bool = False,
) -> RunResult:
    """异步版 run_code，子进程调用丢到线程里跑。"""
    return await asyncio.to_thread(
        run_code, code, timeout=timeout, extra_env=extra_env, keep_dir=keep_dir
    )


if __name__ == "__main__":
    demo = """
import json
print(json.dumps({"status": "optimal", "objective": 12.5, "x": {"x1": 3.0, "x2": 1.5}}))
"""
    print(run_code(demo).as_dict())
