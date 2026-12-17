"""FastAPI 应用：6 个路由 + 限流 + 统一错误格式 + 请求 id。

    uvicorn web.app:app --port 8000

业务逻辑全在 agent_flow；这里只做参数校验、任务调度与结果整形。
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from web import config as config_module
from web.config import Config
from web.runner import Runner
from web.schemas import (
    AnswersIn,
    ErrorBody,
    ErrorDetail,
    Health,
    SolutionOut,
    TaskAccepted,
    TaskCreate,
    TaskList,
    TaskSummary,
    TaskView,
    TraceOut,
)
from web.store import BLOCKED, DONE, FAILED, QUEUED, RUNNING, Store

LOG = logging.getLogger("web")

X_PREVIEW_KEYS = 100


def _client_ip(request: Request) -> str:
    """反代后面真实 IP 在 X-Forwarded-For 的第一跳。"""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _error(code: str, message: str, request: Request) -> JSONResponse:
    body = ErrorBody(
        error=ErrorDetail(code=code, message=message, request_id=getattr(request.state, "request_id", ""))
    )
    status = {"invalid_question": 400, "invalid_answers": 400, "task_not_found": 404,
              "task_not_blocked": 409, "rate_limited": 429}.get(code, 500)
    return JSONResponse(status_code=status, content=body.model_dump())


def _view(row: dict[str, Any], trace: list[dict[str, Any]] | None = None) -> TaskView:
    """把库里的行整成对外视图。`trace` 是各阶段摘要（没有 trace 时为 None）。"""
    payload: dict[str, Any] = json.loads(row["result"]) if row.get("result") else {}
    return TaskView(
        task_id=row["id"],
        question=row.get("question", ""),
        status=row["status"],
        stage=row.get("stage"),
        elapsed_s=payload.get("elapsed_s"),
        cost_usd=float(row.get("cost_usd") or 0.0),
        verdict=payload.get("verdict"),
        layer=payload.get("layer"),
        objective=payload.get("objective"),
        unverified=list(payload.get("unverified") or []),
        violations=list(payload.get("violations") or []),
        gaps=list(payload.get("gaps") or []),
        report=payload.get("report"),
        questions=list(payload.get("questions") or []),
        x_preview=dict(payload.get("x_preview") or {}),
        x_count=int(payload.get("x_count") or 0),
        error=row.get("error"),
        created_at=row.get("created_at"),
        debug=payload.get("debug"),
        trace=trace,
    )


def _load_traces(trace_dir: Path, task_id: str) -> list[dict[str, Any]]:
    """读 `runs/trace/<task_id>/*.json`；目录不存在或文件坏掉都只当没有 trace。"""
    folder = trace_dir / task_id
    if not folder.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            items.append(data)
    return items


def _trace_summary(item: dict[str, Any]) -> dict[str, Any]:
    """给 TaskView 用的摘要：每阶段一行，能看出轮次、工具、成本与结论。"""
    calls = [str(call.get("name", "")) for call in item.get("tool_calls") or []]
    return {
        "stage": item.get("stage"),
        "turns": item.get("turns"),
        "outcome": item.get("outcome"),
        "cost_usd": item.get("cost_usd"),
        "tool_calls": calls,
    }


def create_app(cfg: Config | None = None, solve: Any = None) -> FastAPI:
    """建应用。`solve` 可注入，测试用它替换真实管道。"""
    conf = cfg or config_module.load()
    store = Store(conf.db_path)
    runner = Runner(
        store, concurrency=conf.concurrency, solve=solve, trace_dir=conf.trace_dir
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        store.init()
        store.prune(conf.retention_days)
        await runner.recover()
        yield
        await runner.drain()

    app = FastAPI(title="OR 建模", version="0.1", lifespan=lifespan)
    app.state.cfg = conf
    app.state.store = store
    app.state.runner = runner
    app.add_middleware(
        CORSMiddleware,
        allow_origins=conf.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id"],
    )

    @app.middleware("http")
    async def _request_id(request: Request, call_next: Any) -> Any:
        request.state.request_id = uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Request-Id"] = request.state.request_id
        LOG.info("%s %s -> %s", request.method, request.url.path, response.status_code)
        return response

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        message = str(first.get("msg", "参数不合法"))
        code = "invalid_answers" if "answers" in str(first.get("loc", "")) else "invalid_question"
        return _error(code, message, request)

    @app.exception_handler(HTTPException)
    async def _http(request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, dict) else {"code": "internal", "message": str(exc.detail)}
        return _error(str(detail.get("code", "internal")), str(detail.get("message", "")), request)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        LOG.exception("未预期异常")
        return _error("internal", f"{type(exc).__name__}", request)

    def rate_limit(request: Request) -> None:
        """每 IP 每分钟 N 次；计数在 SQLite，跨进程也准。"""
        if not store.take_token(_client_ip(request), conf.rate_per_min):
            raise HTTPException(
                status_code=429,
                detail={"code": "rate_limited", "message": f"每分钟最多 {conf.rate_per_min} 次"},
            )

    @app.post("/api/tasks", response_model=TaskAccepted, status_code=202,
              dependencies=[Depends(rate_limit)])
    async def create_task(body: TaskCreate, request: Request) -> TaskAccepted:
        if len(body.question) > conf.max_question_chars:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_question", "message": f"原文超过 {conf.max_question_chars} 字符"},
            )
        task_id = store.create(body.question, body.answers)
        runner.submit(task_id)
        LOG.info("新任务 %s（%d 字符）", task_id, len(body.question))
        return TaskAccepted(task_id=task_id)

    @app.get("/api/tasks/{task_id}", response_model=TaskView)
    async def get_task(task_id: str, request: Request) -> TaskView:
        row = store.get(task_id)
        if row is None:
            raise HTTPException(status_code=404, detail={"code": "task_not_found", "message": "没有这个任务"})
        traces = _load_traces(conf.trace_dir, task_id)
        summary = [_trace_summary(item) for item in traces] or None
        return _view(row, summary)

    @app.get("/api/tasks/{task_id}/trace", response_model=TraceOut)
    async def get_trace(task_id: str, request: Request) -> TraceOut:
        if store.get(task_id) is None:
            raise HTTPException(status_code=404, detail={"code": "task_not_found", "message": "没有这个任务"})
        return TraceOut(task_id=task_id, stages=_load_traces(conf.trace_dir, task_id))

    @app.post("/api/tasks/{task_id}/answers", response_model=TaskAccepted, status_code=202)
    async def submit_answers(task_id: str, body: AnswersIn, request: Request) -> TaskAccepted:
        row = store.get(task_id)
        if row is None:
            raise HTTPException(status_code=404, detail={"code": "task_not_found", "message": "没有这个任务"})
        if row["status"] != BLOCKED:
            raise HTTPException(
                status_code=409,
                detail={"code": "task_not_blocked", "message": f"任务当前状态是 {row['status']}，不接受补充数据"},
            )
        store.requeue(task_id, body.answers)
        runner.submit(task_id)
        return TaskAccepted(task_id=task_id)

    @app.get("/api/tasks/{task_id}/solution", response_model=SolutionOut)
    async def get_solution(task_id: str, request: Request) -> SolutionOut:
        row = store.get(task_id)
        if row is None:
            raise HTTPException(status_code=404, detail={"code": "task_not_found", "message": "没有这个任务"})
        solution = json.loads(row["solution"]) if row.get("solution") else {}
        return SolutionOut(task_id=task_id, count=len(solution), x=solution)

    @app.get("/api/tasks", response_model=TaskList)
    async def list_tasks(limit: int = 20, offset: int = 0) -> TaskList:
        limit = min(max(limit, 1), 100)
        rows, total = store.history(limit, max(offset, 0))
        items = []
        for row in rows:
            payload = json.loads(row["result"]) if row.get("result") else {}
            items.append(
                TaskSummary(
                    task_id=row["id"],
                    status=row["status"],
                    verdict=payload.get("verdict"),
                    objective=payload.get("objective"),
                    cost_usd=float(row.get("cost_usd") or 0.0),
                    created_at=row.get("created_at"),
                    question_preview=row["question"][:80],
                )
            )
        return TaskList(total=total, items=items)

    @app.get("/healthz", response_model=Health)
    async def health() -> Health:
        stats = store.stats()
        return Health(ok=True, queued=stats["queued"], running=stats["running"],
                      cost_today_usd=stats["cost_today_usd"])

    return app


app = create_app()


def main() -> int:
    """本地启动：`python -m web.app`。"""
    import uvicorn

    conf = config_module.load()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    uvicorn.run(app, host=conf.host, port=conf.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["BLOCKED", "DONE", "FAILED", "QUEUED", "RUNNING", "app", "create_app"]
