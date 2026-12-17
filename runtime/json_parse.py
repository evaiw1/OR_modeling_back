"""JSON 输出解析：模型经常会加解释、加围栏、尾逗号、甚至被截断。

以前三个 agent 各有一份 `_extract_json`（find `{` / rfind `}` + `json.loads`），
只处理"前后有废话"这一种情况；截断或尾逗号会把整段重试掉。
统一用 `json-repair` 兜住这些常见脏输出。
"""

from __future__ import annotations

from typing import Any

import json_repair


def parse_json_object(text: str, *, error: type[Exception] = ValueError) -> dict:
    """从模型输出里取出一个 JSON 对象。

    失败时抛 `error`（各 agent 传自己的异常类：`ExtractError` / `ModelError` / `ValueError`）。
    `json_repair` 对"不是 JSON"会返回空串，所以这里必须自己判返回值类型。
    """
    data: Any = json_repair.loads(text)
    if not isinstance(data, dict):
        raise error(f"输出里没有 JSON 对象：{str(text)[:120]!r}")
    return data
