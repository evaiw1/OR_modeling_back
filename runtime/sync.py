"""同步入口：把 async 的 agent 函数跑成同步调用，并负责建 / 关 gateway。

为什么单独一个模块：5 个 agent + pipeline 的同步包装本来是同一段代码抄 6 遍——
"没给 gateway 就自己建一个，跑完必须 aclose（不关会在下个事件循环报 Event loop is closed）"。
"""

from __future__ import annotations

import asyncio
from typing import Any

from runtime.llm import Gateway, GatewayLike


def run_sync(
    fn: Any,
    *args: object,
    gateway: GatewayLike | None = None,
    **kwargs: object,
) -> Any:
    """同步调用一个 async 函数，返回它的结果。

    - 调用方给了 gateway：复用它，**不**负责关闭（谁建谁关）；
    - 没给：临时建一个，跑完在 finally 里 `aclose()`。

    返回 `Any` 是有意的：6 个 agent 的签名各不相同，用泛型绑不住
    （mypy 会报 "function returning TypeVar should receive at least one argument
    containing the same TypeVar"）。调用方自己的 `-> Spec` / `-> Model` 等注解负责约束类型。
    """
    if gateway is not None:
        return asyncio.run(fn(*args, gateway=gateway, **kwargs))

    async def _run() -> Any:
        gw = Gateway()
        try:
            return await fn(*args, gateway=gw, **kwargs)
        finally:
            await gw.aclose()      # 不关会在下个事件循环里报 Event loop is closed

    return asyncio.run(_run())
