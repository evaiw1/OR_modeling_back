"""请求与响应的数据结构：校验在边界处，业务层拿到的都是干净值。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MAX_QUESTION = 64_000


class LoginIn(BaseModel):
    """用户名密码登录。"""

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)

    @field_validator("username")
    @classmethod
    def _username(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("username 不能为空")
        return text


class UserCreateIn(BaseModel):
    """管理员创建用户。"""

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=8, max_length=256)
    role: Literal["user", "admin"] = "user"

    @field_validator("username")
    @classmethod
    def _username(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("username 不能为空")
        return text


class UserOut(BaseModel):
    id: str
    username: str
    role: str
    active: bool = True
    created_at: str = ""


class UserUpdateIn(BaseModel):
    """管理员修改用户角色或启用状态。"""

    role: Literal["user", "admin"] | None = None
    active: bool | None = None


class PasswordChangeIn(BaseModel):
    """用户修改自己的密码。"""

    current_password: str = Field(..., min_length=1, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=256)


class PasswordResetIn(BaseModel):
    """管理员重置其他用户密码。"""

    new_password: str = Field(..., min_length=8, max_length=256)


class OkOut(BaseModel):
    ok: bool = True


class AuthOut(BaseModel):
    """登录/当前用户响应：csrf_token 用于后续状态修改请求。"""

    user: UserOut
    csrf_token: str


class LogoutOut(BaseModel):
    ok: bool = True


class TaskCreate(BaseModel):
    """提交一道题。"""

    question: str = Field(..., max_length=MAX_QUESTION)
    answers: dict[str, str] | None = None

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("question 不能为空")
        return text


class AnswersIn(BaseModel):
    """blocked 之后补充数据。"""

    answers: dict[str, str] = Field(..., min_length=1)


class TaskAccepted(BaseModel):
    task_id: str
    status: str = "queued"


class TaskView(BaseModel):
    """单个任务的完整视图（`x` 只给摘要）。"""

    task_id: str
    owner_username: str = ""
    question: str = ""
    status: str
    stage: str | None = None
    elapsed_s: float | None = None
    cost_usd: float = 0.0
    verdict: str | None = None
    layer: str | None = None
    objective: float | None = None
    unverified: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    report: dict[str, Any] | None = None
    questions: list[str] = Field(default_factory=list)
    x_preview: dict[str, float] = Field(default_factory=dict)
    x_count: int = 0
    error: str | None = None
    created_at: str | None = None
    debug: dict[str, Any] | None = None
    # 各阶段的 StageTrace 摘要（仅 agent 模式有）；没有 trace 时为 None
    trace: list[dict[str, Any]] | None = None


class TraceOut(BaseModel):
    """单题的完整 trace（每个阶段一份，`runs/trace/<task_id>/*.json`）。"""

    task_id: str
    stages: list[dict[str, Any]] = Field(default_factory=list)


class TaskSummary(BaseModel):
    task_id: str
    owner_username: str = ""
    status: str
    verdict: str | None = None
    objective: float | None = None
    cost_usd: float = 0.0
    created_at: str | None = None
    question_preview: str = ""


class TaskList(BaseModel):
    total: int
    items: list[TaskSummary]


class SolutionOut(BaseModel):
    task_id: str
    count: int
    x: dict[str, float]


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str = ""


class ErrorBody(BaseModel):
    error: ErrorDetail


class Health(BaseModel):
    ok: bool = True
    queued: int = 0
    running: int = 0
    cost_today_usd: float = 0.0
