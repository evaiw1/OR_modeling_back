"""任务与计数表的读写。SQLite 单文件，表即队列。

状态迁移都收在这里，`app` 与 `runner` 只调用本模块，不直接写 SQL。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
  id          TEXT PRIMARY KEY,
  owner       TEXT NOT NULL DEFAULT 'local',
  status      TEXT NOT NULL,
  stage       TEXT,
  question    TEXT NOT NULL,
  answers     TEXT,
  result      TEXT,
  solution    TEXT,
  error       TEXT,
  cost_usd    REAL NOT NULL DEFAULT 0,
  created_at  TEXT NOT NULL,
  claimed_at  TEXT,
  finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_created ON tasks(created_at);

CREATE TABLE IF NOT EXISTS counters (
  scope   TEXT NOT NULL,
  subject TEXT NOT NULL,
  window  TEXT NOT NULL,
  count   INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (scope, subject, window)
);

CREATE TABLE IF NOT EXISTS users (
  id            TEXT PRIMARY KEY,
  username      TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  role          TEXT NOT NULL DEFAULT 'user',
  active        INTEGER NOT NULL DEFAULT 1,
  created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  id         TEXT PRIMARY KEY,
  user_id    TEXT NOT NULL,
  token_hash TEXT NOT NULL UNIQUE,
  csrf_token TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_token ON sessions(token_hash);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
"""

QUEUED, RUNNING, BLOCKED, DONE, FAILED, CANCELED = (
    "queued", "running", "blocked", "done", "failed", "canceled"
)


class TaskQuotaExceeded(RuntimeError):
    """用户当前排队任务达到上限。"""

    def __init__(self, running: int, queued: int, max_queued: int) -> None:
        self.running = running
        self.queued = queued
        self.max_queued = max_queued
        super().__init__(
            f"当前运行 {running} 个任务、排队 {queued} 个任务，最多排队 {max_queued} 个"
        )


def now() -> str:
    """UTC ISO8601，秒级。"""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    """任务表 + 计数表。每个方法自己开连接，避免线程间共享。"""

    def __init__(self, path: Path) -> None:
        self.path = path

    # ---------------------------------------------------------------- 基建
    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def init(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(SCHEMA)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(tasks)")}
            if "owner" not in columns:
                conn.execute("ALTER TABLE tasks ADD COLUMN owner TEXT NOT NULL DEFAULT 'local'")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_owner_created ON tasks(owner, created_at)")
            user_columns = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
            if "active" not in user_columns:
                conn.execute("ALTER TABLE users ADD COLUMN active INTEGER NOT NULL DEFAULT 1")

    # ---------------------------------------------------------------- 任务
    @staticmethod
    def _active_counts(conn: sqlite3.Connection, owner: str) -> tuple[int, int]:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS n FROM tasks"
            " WHERE owner = ? AND status IN (?, ?) GROUP BY status",
            (owner, QUEUED, RUNNING),
        ).fetchall()
        counts = {str(row["status"]): int(row["n"]) for row in rows}
        return counts.get(RUNNING, 0), counts.get(QUEUED, 0)

    @staticmethod
    def _insert_task(
        conn: sqlite3.Connection,
        question: str,
        owner: str,
        answers: dict | None,
    ) -> str:
        task_id = uuid.uuid4().hex
        conn.execute(
            "INSERT INTO tasks (id, owner, status, question, answers, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                task_id,
                owner,
                QUEUED,
                question,
                json.dumps(answers, ensure_ascii=False) if answers else None,
                now(),
            ),
        )
        return task_id

    def create(self, question: str, owner: str, answers: dict | None = None) -> str:
        with closing(self._connect()) as conn, conn:
            return self._insert_task(conn, question, owner, answers)

    def create_with_quota(
        self,
        question: str,
        owner: str,
        answers: dict | None = None,
        *,
        max_queued: int | None = None,
    ) -> str:
        """创建任务；排队名额检查和插入在同一个 SQLite 事务里完成。"""
        with closing(self._connect()) as conn, conn:
            if max_queued is not None:
                # 先拿写锁，避免两个并发提交都读到旧配额后同时插入
                conn.execute("BEGIN IMMEDIATE")
                running, queued = self._active_counts(conn, owner)
                if queued >= max_queued:
                    raise TaskQuotaExceeded(running, queued, max_queued)
            return self._insert_task(conn, question, owner, answers)

    def get(self, task_id: str, owner: str | None = None) -> dict[str, Any] | None:
        query = "SELECT * FROM tasks WHERE id = ?"
        params: list[Any] = [task_id]
        if owner is not None:
            query += " AND owner = ?"
            params.append(owner)
        with closing(self._connect()) as conn:
            row = conn.execute(query, params).fetchone()
        return dict(row) if row else None

    def claim(self, task_id: str) -> dict[str, Any] | None:
        """把 queued 改成 running；已被别人抢走则返回 None。"""
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claimed_at = ? WHERE id = ? AND status = ?",
                (RUNNING, now(), task_id, QUEUED),
            )
            if cur.rowcount == 0:
                return None
        return self.get(task_id)

    def next_queued(self) -> str | None:
        """取一条排队最久的任务 id。"""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT id FROM tasks WHERE status = ? ORDER BY created_at LIMIT 1", (QUEUED,)
            ).fetchone()
        return str(row["id"]) if row else None

    def claim_next(self) -> str | None:
        """原子认领排队最久的一条，返回 id；没有可认领的返回 None。"""
        with closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT id FROM tasks WHERE status = ? ORDER BY created_at LIMIT 1", (QUEUED,)
            ).fetchone()
            if row is None:
                return None
            task_id = str(row["id"])
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claimed_at = ? WHERE id = ? AND status = ?",
                (RUNNING, now(), task_id, QUEUED),
            )
            return task_id if cur.rowcount else None

    def finish(
        self,
        task_id: str,
        status: str,
        *,
        result: dict | None = None,
        solution: dict | None = None,
        error: str | None = None,
        cost_usd: float = 0.0,
    ) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE tasks SET status = ?, stage = NULL, result = ?, solution = ?,"
                " error = ?, cost_usd = ?, finished_at = ? WHERE id = ?",
                (
                    status,
                    json.dumps(result, ensure_ascii=False) if result else None,
                    json.dumps(solution, ensure_ascii=False) if solution else None,
                    error,
                    cost_usd,
                    now(),
                    task_id,
                ),
            )

    def requeue(
        self,
        task_id: str,
        answers: dict | None = None,
        owner: str | None = None,
        *,
        max_queued: int | None = None,
    ) -> bool:
        """blocked/failed/canceled 的任务重新排队；只有当前状态允许时才成功。"""
        with closing(self._connect()) as conn, conn:
            if max_queued is not None:
                # 配额检查和重新排队必须在同一个写事务里完成
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, answers, owner FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None or row["status"] not in (BLOCKED, RUNNING, FAILED, CANCELED):
                return False
            if owner is not None and row["owner"] != owner:
                return False
            if max_queued is not None:
                running, queued = self._active_counts(conn, str(row["owner"]))
                if queued >= max_queued:
                    raise TaskQuotaExceeded(running, queued, max_queued)
            merged = json.loads(row["answers"]) if row["answers"] else {}
            merged.update(answers or {})
            conn.execute(
                "UPDATE tasks SET status = ?, answers = ?, result = NULL, solution = NULL,"
                " error = NULL, stage = NULL, claimed_at = NULL, finished_at = NULL"
                " WHERE id = ?",
                (QUEUED, json.dumps(merged, ensure_ascii=False) if merged else None, task_id),
            )
        return True

    def cancel(self, task_id: str, owner: str | None = None) -> bool:
        """取消 queued/running/blocked 任务；已结束任务拒绝。"""
        with closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT status, owner FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None or row["status"] not in (QUEUED, RUNNING, BLOCKED):
                return False
            if owner is not None and row["owner"] != owner:
                return False
            cur = conn.execute(
                "UPDATE tasks SET status = ?, stage = NULL, error = ?, finished_at = ?"
                " WHERE id = ? AND status IN (?, ?, ?)",
                (CANCELED, "用户取消", now(), task_id, QUEUED, RUNNING, BLOCKED),
            )
            return bool(cur.rowcount)

    def delete_task(self, task_id: str, owner: str | None = None) -> bool:
        query = "DELETE FROM tasks WHERE id = ?"
        params: list[Any] = [task_id]
        if owner is not None:
            query += " AND owner = ?"
            params.append(owner)
        with closing(self._connect()) as conn, conn:
            return bool(conn.execute(query, params).rowcount)

    def recover(self, stale_after_s: int = 180) -> int:
        """进程重启或任务卡死：running 超时的改回 queued，返回条数。"""
        deadline = (datetime.now(UTC) - timedelta(seconds=stale_after_s)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claimed_at = NULL"
                " WHERE status = ? AND (claimed_at IS NULL OR claimed_at <= ?)",
                (QUEUED, RUNNING, deadline),
            )
            return cur.rowcount

    def history(
        self,
        limit: int = 20,
        offset: int = 0,
        owner: str | None = None,
        status: str | None = None,
        search: str | None = None,
        model_class: str | None = None,
    ) -> tuple[list[dict], int]:
        conditions: list[str] = []
        params: list[Any] = []
        if owner is not None:
            conditions.append("owner = ?")
            params.append(owner)
        if status:
            conditions.append("status = ?")
            params.append(status)
        if search:
            conditions.append("instr(question, ?) > 0")
            params.append(search)
        if model_class:
            conditions.append("json_extract(result, '$.model_class') = ?")
            params.append(model_class)
        where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
        with closing(self._connect()) as conn:
            total = conn.execute(f"SELECT COUNT(*) AS n FROM tasks{where}", params).fetchone()["n"]
            rows = conn.execute(
                "SELECT id, owner, status, question, result, error, cost_usd, created_at, finished_at"
                f" FROM tasks{where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [dict(row) for row in rows], int(total)

    def stats(self, owner: str | None = None) -> dict[str, Any]:
        day = now()[:10]
        where = " WHERE owner = ?" if owner is not None else ""
        params: list[Any] = [owner] if owner is not None else []
        with closing(self._connect()) as conn:
            counts = {
                row["status"]: row["n"]
                for row in conn.execute(
                    f"SELECT status, COUNT(*) AS n FROM tasks{where} GROUP BY status", params
                )
            }
            cost = conn.execute(
                f"SELECT COALESCE(SUM(cost_usd), 0) AS c FROM tasks{where}"
                + (" AND " if owner is not None else " WHERE ")
                + "created_at LIKE ?",
                [*params, f"{day}%"],
            ).fetchone()["c"]
        return {
            "queued": counts.get(QUEUED, 0),
            "running": counts.get(RUNNING, 0),
            "cost_today_usd": round(float(cost), 5),
        }

    def prune(self, days: int) -> int:
        """删掉超过保留期的任务（连带计数表里的旧窗口）。"""
        deadline = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with closing(self._connect()) as conn, conn:
            removed = conn.execute("DELETE FROM tasks WHERE created_at < ?", (deadline,)).rowcount
            conn.execute("DELETE FROM counters WHERE window < ?", (deadline[:16],))
        return removed

    # ---------------------------------------------------------------- 用户
    def create_user(
        self, username: str, password_hash: str, role: str = "user"
    ) -> dict[str, Any]:
        user_id = uuid.uuid4().hex
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO users (id, username, password_hash, role, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (user_id, username, password_hash, role, now()),
            )
        user = self.get_user(user_id)
        if user is None:
            raise RuntimeError("用户写入后读取失败")
        return user

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None

    def user_by_username(self, username: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
        return dict(row) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, username, role, active, created_at FROM users ORDER BY created_at"
            ).fetchall()
        return [dict(row) for row in rows]

    def set_user_role(self, user_id: str, role: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))

    def set_user_active(self, user_id: str, active: bool) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE users SET active = ? WHERE id = ?", (1 if active else 0, user_id)
            )

    def set_user_password(self, user_id: str, password_hash: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id)
            )

    def delete_user(self, user_id: str) -> bool:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            return bool(cur.rowcount)

    def delete_user_sessions(self, user_id: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

    def claim_legacy_tasks(self, owner: str) -> int:
        """把旧版本默认 owner='local' 的任务归到首个管理员。"""
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE tasks SET owner = ? WHERE owner = 'local'", (owner,)
            )
            return cur.rowcount

    # ---------------------------------------------------------------- 会话
    def create_session(
        self, user_id: str, token_hash: str, csrf_token: str, expires_at: str
    ) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO sessions (id, user_id, token_hash, csrf_token, expires_at, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (uuid.uuid4().hex, user_id, token_hash, csrf_token, expires_at, now()),
            )

    def session_by_token_hash(self, token_hash: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE token_hash = ? AND expires_at > ?",
                (token_hash, now()),
            ).fetchone()
        return dict(row) if row else None

    def delete_session(self, token_hash: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    def prune_sessions(self) -> int:
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now(),)).rowcount

    # ---------------------------------------------------------------- 限流
    def take_token(self, subject: str, limit: int) -> bool:
        """给 `subject` 在本分钟计一次；超过 `limit` 返回 False。"""
        window = now()[:16]
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO counters (scope, subject, window, count) VALUES ('ip', ?, ?, 1)"
                " ON CONFLICT(scope, subject, window) DO UPDATE SET count = count + 1",
                (subject, window),
            )
            count = conn.execute(
                "SELECT count FROM counters WHERE scope = 'ip' AND subject = ? AND window = ?",
                (subject, window),
            ).fetchone()["count"]
        return int(count) <= limit
