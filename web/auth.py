"""认证：密码哈希、Cookie Session 与 FastAPI 依赖。"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request

from web.config import Config
from web.store import Store

CSRF_HEADER = "X-CSRF-Token"
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SALT_BYTES = 16


@dataclass(frozen=True)
class User:
    """已认证的用户。"""

    id: str
    username: str
    role: str
    active: bool = True


@dataclass(frozen=True)
class AuthContext:
    """当前请求的认证上下文。"""

    user: User
    csrf_token: str
    token_hash: str


def user_from_row(row: dict[str, Any]) -> User:
    return User(
        id=str(row["id"]),
        username=str(row["username"]),
        role=str(row["role"]),
        active=bool(row.get("active", 1)),
    )


def hash_password(password: str) -> str:
    """Argon2 不在标准库里；用 scrypt + 随机盐，格式自描述。"""
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return (
        f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}$"
        f"{salt.hex()}${digest.hex()}"
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n_text, r_text, p_text, salt_hex, digest_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_text),
            r=int(r_text),
            p=int(p_text),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def new_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def session_token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def session_expiry(hours: int) -> str:
    return (datetime.now(UTC) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail={"code": "unauthorized", "message": "请先登录"},
    )


async def current_auth(request: Request) -> AuthContext:
    """从 HttpOnly Cookie 解析当前用户与 CSRF Token。"""
    cfg: Config = request.app.state.cfg
    store: Store = request.app.state.store
    token = request.cookies.get(cfg.session_cookie_name)
    if not token:
        raise _unauthorized()
    token_hash = session_token_hash(token)
    session = store.session_by_token_hash(token_hash)
    if session is None:
        raise _unauthorized()
    row = store.get_user(str(session["user_id"]))
    if row is None or not bool(row.get("active", 1)):
        store.delete_session(token_hash)
        raise _unauthorized()
    return AuthContext(
        user=user_from_row(row),
        csrf_token=str(session["csrf_token"]),
        token_hash=token_hash,
    )


async def require_csrf(
    request: Request,
    auth: Annotated[AuthContext, Depends(current_auth)],
) -> AuthContext:
    """状态修改请求必须带与 Session 匹配的 CSRF Token。"""
    if request.method.upper() in _SAFE_METHODS:
        return auth
    supplied = request.headers.get(CSRF_HEADER, "")
    if not supplied or not hmac.compare_digest(supplied, auth.csrf_token):
        raise HTTPException(
            status_code=403,
            detail={"code": "invalid_csrf", "message": "CSRF 校验失败，请刷新页面后重试"},
        )
    return auth


async def require_admin(
    auth: Annotated[AuthContext, Depends(current_auth)],
) -> AuthContext:
    if auth.user.role != "admin":
        raise HTTPException(
            status_code=403,
            detail={"code": "forbidden", "message": "需要管理员权限"},
        )
    return auth


async def require_admin_csrf(
    auth: Annotated[AuthContext, Depends(require_csrf)],
) -> AuthContext:
    if auth.user.role != "admin":
        raise HTTPException(
            status_code=403,
            detail={"code": "forbidden", "message": "需要管理员权限"},
        )
    return auth


def ensure_admin(store: Store, cfg: Config) -> User | None:
    """按环境变量初始化首个管理员，并把旧 owner='local' 的任务归给他。"""
    username = cfg.admin_username.strip()
    password = cfg.admin_password
    if not username and not password:
        return None
    if not username or not password:
        raise ValueError("WEB_ADMIN_USERNAME 和 WEB_ADMIN_PASSWORD 必须同时配置")
    row = store.user_by_username(username)
    if row is None:
        if len(password) < 8:
            raise ValueError("WEB_ADMIN_PASSWORD 至少 8 个字符")
        row = store.create_user(username, hash_password(password), role="admin")
    elif row["role"] != "admin":
        store.set_user_role(str(row["id"]), "admin")
        row = store.get_user(str(row["id"]))
        if row is None:
            raise RuntimeError("管理员角色更新后读取失败")
    if not bool(row.get("active", 1)):
        store.set_user_active(str(row["id"]), True)
        row = store.get_user(str(row["id"]))
        if row is None:
            raise RuntimeError("管理员启用后读取失败")
    store.claim_legacy_tasks(str(row["id"]))
    return user_from_row(row)
