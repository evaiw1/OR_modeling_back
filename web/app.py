"""FastAPI 应用：认证、任务路由、限流与统一错误格式。

    uvicorn web.app:app --port 8000

业务逻辑全在 agent_flow；这里只做参数校验、认证授权、任务调度与结果整形。
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from web import config as config_module
from web.auth import (
    AuthContext,
    User,
    current_auth,
    ensure_admin,
    hash_password,
    new_csrf_token,
    new_session_token,
    require_admin,
    require_admin_csrf,
    require_csrf,
    session_expiry,
    session_token_hash,
    verify_password,
)
from web.config import Config
from web.runner import Runner
from web.schemas import (
    AnswersIn,
    AuthOut,
    ErrorBody,
    ErrorDetail,
    Health,
    LoginIn,
    LogoutOut,
    OkOut,
    PasswordChangeIn,
    PasswordResetIn,
    SolutionOut,
    TaskAccepted,
    TaskCreate,
    TaskList,
    TaskSummary,
    TaskView,
    TraceOut,
    UserCreateIn,
    UserOut,
    UserUpdateIn,
)
from web.store import BLOCKED, DONE, FAILED, QUEUED, RUNNING, Store, TaskQuotaExceeded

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
    status = {
        "invalid_question": 400,
        "invalid_answers": 400,
        "invalid_request": 400,
        "task_not_found": 404,
        "task_not_blocked": 409,
        "task_not_cancelable": 409,
        "task_not_retryable": 409,
        "username_taken": 409,
        "user_not_found": 404,
        "user_disabled": 403,
        "cannot_modify_self": 409,
        "password_incorrect": 400,
        "rate_limited": 429,
        "user_rate_limited": 429,
        "task_quota_exceeded": 429,
        "unauthorized": 401,
        "invalid_credentials": 401,
        "forbidden": 403,
        "invalid_csrf": 403,
    }.get(code, 500)
    return JSONResponse(status_code=status, content=body.model_dump())


def _user_out(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        username=user.username,
        role=user.role,
        active=user.active,
    )


def _user_row_out(row: dict[str, Any]) -> UserOut:
    return UserOut(
        id=str(row["id"]),
        username=str(row["username"]),
        role=str(row["role"]),
        active=bool(row.get("active", 1)),
        created_at=str(row.get("created_at", "")),
    )


def _owner_scope(user: User) -> str | None:
    """管理员看全部任务，普通用户只看自己的任务。"""
    return None if user.role == "admin" else user.id


def _view(
    row: dict[str, Any],
    trace: list[dict[str, Any]] | None = None,
    owner_username: str = "",
) -> TaskView:
    """把库里的行整成对外视图。`trace` 是各阶段摘要（没有 trace 时为 None）。"""
    payload: dict[str, Any] = json.loads(row["result"]) if row.get("result") else {}
    return TaskView(
        task_id=row["id"],
        owner_username=owner_username,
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
        store,
        concurrency=conf.concurrency,
        solve=solve,
        trace_dir=conf.trace_dir,
        user_max_running=conf.user_max_running,
        admin_bypass_quota=conf.admin_bypass_quota,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        store.init()
        store.prune(conf.retention_days)
        store.prune_sessions()
        admin = ensure_admin(store, conf)
        if admin is None and not store.list_users():
            LOG.warning("未配置 WEB_ADMIN_USERNAME/WEB_ADMIN_PASSWORD，当前没有可登录账号")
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
        if request.url.path.startswith(("/api/auth/", "/api/admin/")):
            code = "invalid_request"
        else:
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

    def login_rate_limit(request: Request) -> None:
        if not store.take_token(f"login:{_client_ip(request)}", conf.login_rate_per_min):
            raise HTTPException(
                status_code=429,
                detail={"code": "rate_limited", "message": "登录尝试过于频繁，请稍后重试"},
            )

    def find_task(task_id: str, auth: AuthContext) -> dict[str, Any] | None:
        return store.get(task_id, _owner_scope(auth.user))

    def quota_max_queued(user: User) -> int | None:
        if conf.admin_bypass_quota and user.role == "admin":
            return None
        return conf.user_max_queued

    def quota_error() -> HTTPException:
        return HTTPException(
            status_code=429,
            detail={
                "code": "task_quota_exceeded",
                "message": (
                    f"任务配额已用完：最多同时运行 {conf.user_max_running} 个、"
                    f"排队 {conf.user_max_queued} 个任务，请等待已有任务完成"
                ),
            },
        )

    def user_rate_limit(user: User) -> None:
        if not store.take_token(f"task:{user.id}", conf.user_rate_per_min):
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "user_rate_limited",
                    "message": f"当前用户每分钟最多提交 {conf.user_rate_per_min} 次",
                },
            )

    def task_not_found() -> HTTPException:
        return HTTPException(
            status_code=404,
            detail={"code": "task_not_found", "message": "没有这个任务"},
        )

    @app.post("/api/auth/login", response_model=AuthOut)
    async def login(body: LoginIn, request: Request, response: Response) -> AuthOut:
        login_rate_limit(request)
        row = store.user_by_username(body.username)
        if row is None or not verify_password(body.password, str(row["password_hash"])):
            raise HTTPException(
                status_code=401,
                detail={"code": "invalid_credentials", "message": "用户名或密码错误"},
            )
        if not bool(row.get("active", 1)):
            raise HTTPException(
                status_code=403,
                detail={"code": "user_disabled", "message": "账号已被禁用"},
            )
        token = new_session_token()
        csrf_token = new_csrf_token()
        store.create_session(
            str(row["id"]),
            session_token_hash(token),
            csrf_token,
            session_expiry(conf.session_ttl_hours),
        )
        store.prune_sessions()
        response.set_cookie(
            key=conf.session_cookie_name,
            value=token,
            httponly=True,
            secure=conf.cookie_secure,
            samesite="lax",
            max_age=conf.session_ttl_hours * 3600,
            path="/",
        )
        return AuthOut(
            user=_user_out(
                User(
                    id=str(row["id"]),
                    username=str(row["username"]),
                    role=str(row["role"]),
                    active=True,
                )
            ),
            csrf_token=csrf_token,
        )

    @app.post("/api/auth/logout", response_model=LogoutOut)
    async def logout(
        response: Response,
        auth: Annotated[AuthContext, Depends(require_csrf)],
    ) -> LogoutOut:
        store.delete_session(auth.token_hash)
        response.delete_cookie(
            key=conf.session_cookie_name,
            path="/",
            secure=conf.cookie_secure,
            samesite="lax",
        )
        return LogoutOut()

    @app.get("/api/auth/me", response_model=AuthOut)
    async def me(auth: Annotated[AuthContext, Depends(current_auth)]) -> AuthOut:
        return AuthOut(user=_user_out(auth.user), csrf_token=auth.csrf_token)

    @app.post("/api/auth/change-password", response_model=OkOut)
    async def change_password(
        body: PasswordChangeIn,
        response: Response,
        auth: Annotated[AuthContext, Depends(require_csrf)],
    ) -> OkOut:
        row = store.get_user(auth.user.id)
        if row is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "user_not_found", "message": "用户不存在"},
            )
        if not verify_password(body.current_password, str(row["password_hash"])):
            raise HTTPException(
                status_code=400,
                detail={"code": "password_incorrect", "message": "当前密码不正确"},
            )
        store.set_user_password(auth.user.id, hash_password(body.new_password))
        store.delete_user_sessions(auth.user.id)
        response.delete_cookie(
            key=conf.session_cookie_name,
            path="/",
            secure=conf.cookie_secure,
            samesite="lax",
        )
        return OkOut()

    @app.post("/api/admin/users", response_model=UserOut, status_code=201)
    async def create_user(
        body: UserCreateIn,
        _auth: Annotated[AuthContext, Depends(require_admin_csrf)],
    ) -> UserOut:
        try:
            row = store.create_user(body.username, hash_password(body.password), body.role)
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail={"code": "username_taken", "message": "用户名已存在"},
            ) from None
        return _user_row_out(row)

    @app.get("/api/admin/users", response_model=list[UserOut])
    async def list_users(
        _auth: Annotated[AuthContext, Depends(require_admin)],
    ) -> list[UserOut]:
        return [_user_row_out(row) for row in store.list_users()]

    @app.patch("/api/admin/users/{user_id}", response_model=UserOut)
    async def update_user(
        user_id: str,
        body: UserUpdateIn,
        auth: Annotated[AuthContext, Depends(require_admin_csrf)],
    ) -> UserOut:
        row = store.get_user(user_id)
        if row is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "user_not_found", "message": "用户不存在"},
            )
        if user_id == auth.user.id and (
            (body.role is not None and body.role != "admin") or body.active is False
        ):
            raise HTTPException(
                status_code=409,
                detail={"code": "cannot_modify_self", "message": "不能禁用或降级当前登录管理员"},
            )
        if body.role is not None:
            store.set_user_role(user_id, body.role)
        if body.active is not None:
            store.set_user_active(user_id, body.active)
            if not body.active:
                store.delete_user_sessions(user_id)
        updated = store.get_user(user_id)
        if updated is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "user_not_found", "message": "用户不存在"},
            )
        return _user_row_out(updated)

    @app.post("/api/admin/users/{user_id}/reset-password", response_model=OkOut)
    async def reset_user_password(
        user_id: str,
        body: PasswordResetIn,
        auth: Annotated[AuthContext, Depends(require_admin_csrf)],
    ) -> OkOut:
        if user_id == auth.user.id:
            raise HTTPException(
                status_code=409,
                detail={"code": "cannot_modify_self", "message": "请使用修改密码功能"},
            )
        row = store.get_user(user_id)
        if row is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "user_not_found", "message": "用户不存在"},
            )
        store.set_user_password(user_id, hash_password(body.new_password))
        store.delete_user_sessions(user_id)
        return OkOut()

    @app.delete("/api/admin/users/{user_id}", response_model=OkOut)
    async def delete_user(
        user_id: str,
        auth: Annotated[AuthContext, Depends(require_admin_csrf)],
    ) -> OkOut:
        if user_id == auth.user.id:
            raise HTTPException(
                status_code=409,
                detail={"code": "cannot_modify_self", "message": "不能删除当前登录管理员"},
            )
        row = store.get_user(user_id)
        if row is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "user_not_found", "message": "用户不存在"},
            )
        store.delete_user(user_id)
        return OkOut()

    @app.post("/api/tasks", response_model=TaskAccepted, status_code=202,
              dependencies=[Depends(rate_limit)])
    async def create_task(
        body: TaskCreate,
        request: Request,
        auth: Annotated[AuthContext, Depends(require_csrf)],
    ) -> TaskAccepted:
        if len(body.question) > conf.max_question_chars:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_question", "message": f"原文超过 {conf.max_question_chars} 字符"},
            )
        user_rate_limit(auth.user)
        try:
            task_id = store.create_with_quota(
                body.question,
                auth.user.id,
                body.answers,
                max_queued=quota_max_queued(auth.user),
            )
        except TaskQuotaExceeded:
            raise quota_error() from None
        runner.submit(task_id)
        LOG.info("新任务 %s（%d 字符，用户 %s）", task_id, len(body.question), auth.user.username)
        return TaskAccepted(task_id=task_id)

    @app.get("/api/tasks/{task_id}", response_model=TaskView)
    async def get_task(
        task_id: str, auth: Annotated[AuthContext, Depends(current_auth)]
    ) -> TaskView:
        row = find_task(task_id, auth)
        if row is None:
            raise task_not_found()
        traces = _load_traces(conf.trace_dir, task_id)
        summary = [_trace_summary(item) for item in traces] or None
        owner = store.get_user(str(row.get("owner", "")))
        return _view(row, summary, str(owner["username"]) if owner else "")

    @app.post("/api/tasks/{task_id}/cancel", response_model=TaskAccepted, status_code=202)
    async def cancel_task(
        task_id: str,
        auth: Annotated[AuthContext, Depends(require_csrf)],
    ) -> TaskAccepted:
        row = find_task(task_id, auth)
        if row is None:
            raise task_not_found()
        if not store.cancel(task_id, owner=_owner_scope(auth.user)):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "task_not_cancelable",
                    "message": f"任务当前状态是 {row['status']}，不能取消",
                },
            )
        runner.cancel(task_id)
        return TaskAccepted(task_id=task_id, status="canceled")

    @app.post("/api/tasks/{task_id}/retry", response_model=TaskAccepted, status_code=202)
    async def retry_task(
        task_id: str,
        auth: Annotated[AuthContext, Depends(require_csrf)],
    ) -> TaskAccepted:
        row = find_task(task_id, auth)
        if row is None:
            raise task_not_found()
        if row["status"] not in (FAILED, BLOCKED, "canceled"):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "task_not_retryable",
                    "message": f"任务当前状态是 {row['status']}，不能重试",
                },
            )
        try:
            requeued = store.requeue(
                task_id,
                owner=_owner_scope(auth.user),
                max_queued=quota_max_queued(auth.user),
            )
        except TaskQuotaExceeded:
            raise quota_error() from None
        if not requeued:
            raise HTTPException(
                status_code=409,
                detail={"code": "task_not_retryable", "message": "任务状态已变化，无法重试"},
            )
        runner.submit(task_id)
        return TaskAccepted(task_id=task_id)

    @app.delete("/api/tasks/{task_id}", response_model=OkOut)
    async def delete_task(
        task_id: str,
        auth: Annotated[AuthContext, Depends(require_csrf)],
    ) -> OkOut:
        row = find_task(task_id, auth)
        if row is None:
            raise task_not_found()
        if row["status"] in (QUEUED, RUNNING):
            store.cancel(task_id, owner=_owner_scope(auth.user))
            runner.cancel(task_id)
        if not store.delete_task(task_id, owner=_owner_scope(auth.user)):
            raise task_not_found()
        shutil.rmtree(conf.trace_dir / task_id, ignore_errors=True)
        return OkOut()

    @app.get("/api/tasks/{task_id}/trace", response_model=TraceOut)
    async def get_trace(
        task_id: str, auth: Annotated[AuthContext, Depends(current_auth)]
    ) -> TraceOut:
        if find_task(task_id, auth) is None:
            raise task_not_found()
        return TraceOut(task_id=task_id, stages=_load_traces(conf.trace_dir, task_id))

    @app.post("/api/tasks/{task_id}/answers", response_model=TaskAccepted, status_code=202)
    async def submit_answers(
        task_id: str,
        body: AnswersIn,
        auth: Annotated[AuthContext, Depends(require_csrf)],
    ) -> TaskAccepted:
        row = find_task(task_id, auth)
        if row is None:
            raise task_not_found()
        if row["status"] != BLOCKED:
            raise HTTPException(
                status_code=409,
                detail={"code": "task_not_blocked", "message": f"任务当前状态是 {row['status']}，不接受补充数据"},
            )
        try:
            requeued = store.requeue(
                task_id,
                body.answers,
                owner=_owner_scope(auth.user),
                max_queued=quota_max_queued(auth.user),
            )
        except TaskQuotaExceeded:
            raise quota_error() from None
        if not requeued:
            raise HTTPException(
                status_code=409,
                detail={"code": "task_not_blocked", "message": "任务状态已变化，请刷新后重试"},
            )
        runner.submit(task_id)
        return TaskAccepted(task_id=task_id)

    @app.get("/api/tasks/{task_id}/solution", response_model=SolutionOut)
    async def get_solution(
        task_id: str, auth: Annotated[AuthContext, Depends(current_auth)]
    ) -> SolutionOut:
        row = find_task(task_id, auth)
        if row is None:
            raise task_not_found()
        solution = json.loads(row["solution"]) if row.get("solution") else {}
        return SolutionOut(task_id=task_id, count=len(solution), x=solution)

    @app.get("/api/tasks", response_model=TaskList)
    async def list_tasks(
        auth: Annotated[AuthContext, Depends(current_auth)],
        limit: int = 20,
        offset: int = 0,
        q: str = "",
        status: str = "",
        model_class: str = "",
    ) -> TaskList:
        limit = min(max(limit, 1), 100)
        rows, total = store.history(
            limit,
            max(offset, 0),
            _owner_scope(auth.user),
            status=status or None,
            search=q.strip() or None,
            model_class=model_class or None,
        )
        users = {str(row["id"]): str(row["username"]) for row in store.list_users()}
        items = []
        for row in rows:
            payload = json.loads(row["result"]) if row.get("result") else {}
            items.append(
                TaskSummary(
                    task_id=row["id"],
                    owner_username=users.get(str(row.get("owner", "")), ""),
                    status=row["status"],
                    verdict=payload.get("verdict"),
                    objective=payload.get("objective"),
                    cost_usd=float(row.get("cost_usd") or 0.0),
                    created_at=row.get("created_at"),
                    question_preview=row["question"][:80],
                )
            )
        return TaskList(total=total, items=items)

    @app.get("/api/stats", response_model=Health)
    async def stats(
        auth: Annotated[AuthContext, Depends(current_auth)],
    ) -> Health:
        data = store.stats(_owner_scope(auth.user))
        return Health(ok=True, **data)

    @app.get("/healthz", response_model=Health)
    async def health() -> Health:
        return Health(ok=True)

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
