"""环境开关的统一解析。

同一套「1/on/true 才算开」的判定以前散在多处（`MODEL_THINKING` ×2、`LLM_THINKING`、
`LLM_CACHE`），改一处很容易漏掉另一处，而且默认值的方向容易写反（缓存默认**开**）。

用法：

    from runtime.flags import flag

    use_thinking = flag("MODEL_THINKING")           # 默认关
    use_cache = flag("LLM_CACHE", default=True)     # 默认开

约定：
- 空值 / 没设 → 用默认值；
- `1` / `on` / `true` / `yes` / `y` → 开；
- `0` / `off` / `false` / `no` / `n` → 关；
- 认不出的值 → 用默认值（配置写错不该让流程崩，也不该悄悄反转语义）。
"""

from __future__ import annotations

import os

TRUTHY = frozenset({"1", "on", "true", "yes", "y"})
FALSY = frozenset({"0", "off", "false", "no", "n"})


def flag(name: str, *, default: bool = False) -> bool:
    """读一个布尔环境开关。认不出的值回落到 `default`。"""
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in TRUTHY:
        return True
    if raw in FALSY:
        return False
    return default
