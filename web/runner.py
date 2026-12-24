"""进程内任务池：从存储里认领 queued 任务，限并发跑阶段 agent，把结果写回。

一个进程一个池；要扩容就多开 uvicorn worker，各自认领，靠 SQLite 的原子 UPDATE 互斥。
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Any

import agent_flow
from web.store import BLOCKED, CANCELED, DONE, FAILED, Store

LOG = logging.getLogger("web.runner")

Solver = Callable[[str, dict | None], Awaitable[Any]]


def preview(x: dict[str, float], limit: int = 100) -> dict[str, float]:
    """只给前 limit 个键：TSP 类问题有几百个变量。"""
    return {key: value for key, value in list(x.items())[:limit]}


class Runner:
    """提交任务、限并发执行、异常兜底。"""

    def __init__(
        self,
        store: Store,
        concurrency: int = 4,
        solve: Solver | None = None,
        max_seconds: float | None = None,
        trace_dir: Path | None = None,
        user_max_running: int | None = None,
        admin_bypass_quota: bool = False,
    ) -> None:
        self.store = store
        self.semaphore = asyncio.Semaphore(max(1, concurrency))
        self.solve = solve or self._default_solve
        self._custom_solve = solve is not None
        self.max_seconds = max_seconds
        self.trace_dir = trace_dir
        self.user_max_running = user_max_running
        self.admin_bypass_quota = admin_bypass_quota
        self._user_semaphores: dict[str, asyncio.Semaphore] = {}
        self.tasks: set[asyncio.Task] = set()
        self._task_ids: dict[str, asyncio.Task[None]] = {}

    def _user_semaphore(self, owner: str) -> asyncio.Semaphore | None:
        if self.user_max_running is None:
            return None
        if self.admin_bypass_quota:
            user = self.store.get_user(owner)
            if user is not None and user.get("role") == "admin":
                return None
        limit = max(1, self.user_max_running)
        semaphore = self._user_semaphores.get(owner)
        if semaphore is None:
            semaphore = asyncio.Semaphore(limit)
            self._user_semaphores[owner] = semaphore
        return semaphore

    async def _default_solve(
        self, question: str, answers: dict | None, task_id: str = ""
    ) -> Any:
        # 统一入口：阶段 agent 主流程
        trace_dir = str(self.trace_dir / task_id) if self.trace_dir and task_id else None
        return await agent_flow.asolve_agents(
            question, answers=answers, max_seconds=self.max_seconds, trace_dir=trace_dir
        )

    def submit(self, task_id: str) -> None:
        """后台跑，不等结果；返回后任务状态会由 runner 自己推进。"""
        self._spawn(self._run(task_id), task_id)

    def cancel(self, task_id: str) -> bool:
        """取消对应的 asyncio 任务；没有在跑的任务时返回 False。"""
        task = self._task_ids.get(task_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    def _spawn(self, coro: Coroutine[Any, Any, None], task_id: str) -> None:
        task: asyncio.Task[None] = asyncio.create_task(coro)
        self.tasks.add(task)
        self._task_ids[task_id] = task

        def _done(finished: asyncio.Task[None]) -> None:
            self.tasks.discard(finished)
            if self._task_ids.get(task_id) is finished:
                self._task_ids.pop(task_id, None)

        task.add_done_callback(_done)

    async def drain(self) -> None:
        """等所有在跑的任务结束（测试与优雅关闭用）。"""
        while self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)

    async def _run(self, task_id: str) -> None:
        row = self.store.get(task_id)
        if row is None:
            return
        user_sem = self._user_semaphore(str(row["owner"]))
        if user_sem is None:
            await self._run_global(task_id)
            return
        async with user_sem:
            await self._run_global(task_id)

    async def _run_global(self, task_id: str) -> None:
        async with self.semaphore:
            row = self.store.claim(task_id)
            if row is None:
                LOG.info("任务 %s 已被别人认领，跳过", task_id)
                return
            await self._execute(task_id, row)

    async def _run_claimed(self, task_id: str, row: dict[str, Any]) -> None:
        """recover 已经认领过，这里只补并发信号量。"""
        user_sem = self._user_semaphore(str(row["owner"]))
        if user_sem is None:
            await self._run_claimed_global(task_id, row)
            return
        async with user_sem:
            await self._run_claimed_global(task_id, row)

    async def _run_claimed_global(self, task_id: str, row: dict[str, Any]) -> None:
        async with self.semaphore:
            await self._execute(task_id, row)

    async def _execute(self, task_id: str, row: dict[str, Any]) -> None:
        answers = json.loads(row["answers"]) if row.get("answers") else None
        try:
            if self._custom_solve:
                result = await self.solve(row["question"], answers)
            else:
                result = await self._default_solve(row["question"], answers, task_id)
        except asyncio.CancelledError:
            self.store.finish(task_id, CANCELED, error="用户取消")
            raise
        except Exception as exc:
            LOG.exception("任务 %s 失败", task_id)
            self.store.finish(task_id, FAILED, error=f"{type(exc).__name__}: {exc}")
            return

        payload = result.as_dict()
        cost = float(getattr(result, "cost_usd", 0.0) or 0.0)
        status = BLOCKED if payload.get("blocked") else DONE
        full_x = dict(payload.pop("x", {}) or {})
        payload["x_preview"] = preview(full_x)
        payload["x_count"] = len(full_x)
        self.store.finish(task_id, status, result=payload, solution=full_x, cost_usd=cost)

    async def recover(self, stale_after_s: int = 180) -> int:
        """启动时回收卡死的 running，并把排队中的任务都提上来。"""
        moved = self.store.recover(stale_after_s)
        if moved:
            LOG.info("回收了 %d 个超时任务", moved)
        for _ in range(1000):
            task_id = self.store.claim_next()
            if task_id is None:
                break
            row = self.store.get(task_id)
            if row is None:
                continue
            self._spawn(self._run_claimed(task_id, row), task_id)
        return moved
