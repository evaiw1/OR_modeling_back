"""Web 层的配置：环境变量 → 不可变配置对象。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from runtime.llm import load_env

DEFAULT_DB = Path("runs/web.sqlite3")


def _int(name: str, default: int) -> int:
    """读整数环境变量；写错就用默认值，不让服务起不来。"""
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    """一次启动内的全部可调项。"""

    host: str = "127.0.0.1"
    port: int = 8000
    concurrency: int = 4
    rate_per_min: int = 6
    login_rate_per_min: int = 10
    user_max_running: int = 1
    user_max_queued: int = 2
    user_rate_per_min: int = 6
    admin_bypass_quota: bool = False
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:5173"])
    db_path: Path = DEFAULT_DB
    trace_dir: Path = Path("runs/trace")
    retention_days: int = 30
    max_question_chars: int = 64_000
    session_cookie_name: str = "or_session"
    session_ttl_hours: int = 168
    cookie_secure: bool = False
    admin_username: str = ""
    admin_password: str = ""


def load() -> Config:
    """从环境变量组装配置（见 AGENTS 里的表）。"""
    load_env()
    origins = [
        item.strip()
        for item in os.getenv("WEB_CORS_ORIGINS", "http://localhost:5173").split(",")
        if item.strip()
    ]
    return Config(
        host=os.getenv("WEB_HOST", "127.0.0.1"),
        port=_int("WEB_PORT", 8000),
        concurrency=max(1, _int("WEB_CONCURRENCY", 4)),
        rate_per_min=max(1, _int("WEB_RATE_PER_MIN", 6)),
        login_rate_per_min=max(1, _int("WEB_LOGIN_RATE_PER_MIN", 10)),
        user_max_running=max(1, _int("WEB_USER_MAX_RUNNING", 1)),
        user_max_queued=max(1, _int("WEB_USER_MAX_QUEUED", 2)),
        user_rate_per_min=max(1, _int("WEB_USER_RATE_PER_MIN", 6)),
        admin_bypass_quota=_bool("WEB_ADMIN_BYPASS_QUOTA", False),
        cors_origins=origins,
        db_path=Path(os.getenv("WEB_DB", str(DEFAULT_DB))),
        trace_dir=Path(os.getenv("WEB_TRACE_DIR", "runs/trace")),
        retention_days=max(1, _int("WEB_RETENTION_DAYS", 30)),
        session_ttl_hours=max(1, _int("WEB_SESSION_TTL_HOURS", 168)),
        cookie_secure=_bool("WEB_COOKIE_SECURE", False),
        admin_username=os.getenv("WEB_ADMIN_USERNAME", "").strip(),
        admin_password=os.getenv("WEB_ADMIN_PASSWORD", ""),
    )
