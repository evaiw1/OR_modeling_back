"""大模型网关：一个入口，按角色把调用路由到不同厂商的模型，并负责重试、回退与成本记账。

用法：
    from runtime.llm import Gateway
    gw = Gateway(); reply = gw.chat(messages, role="cheap")   # 异步：await gw.achat(...)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from runtime.flags import flag

LOG = logging.getLogger("runtime.llm")

# ---------------------------------------------------------------- 厂商注册表
PROVIDERS: dict[str, dict] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "key_env": "DEEPSEEK_API_KEY",
        "strong": "deepseek-v4-pro",
        "cheap": "deepseek-flash",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "strong": "gpt-4o",
        "cheap": "gpt-4o-mini",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "key_env": "DASHSCOPE_API_KEY",
        "strong": "qwen-max",
        "cheap": "qwen-turbo",
    },
    "local": {  # vLLM / Ollama 的 OpenAI 兼容端点，通常不要密钥
        "base_url": "http://127.0.0.1:8000/v1",
        "key_env": "LOCAL_API_KEY",
        "strong": "qwen2.5-7b-instruct",
        "cheap": "qwen2.5-7b-instruct",
        "optional_key": True,
    },
}

# DeepSeek 官方单价：人民币 / 百万 token，汇率 7.2，取高峰 + 缓存未命中（宁可高估）。
PRICES_CNY: dict[str, tuple[float, float]] = {
    "deepseek-flash": (2.16, 8.64),
    "deepseek-v4-pro": (9.504, 28.512),
    # 旧代号按同档折算，避免换名字就计 0
    "deepseek-chat": (2.16, 8.64),
    "deepseek-reasoner": (9.504, 28.512),
}

# 缓存命中的输入 token 按此比例折价; 不打折会把长提示词的输入成本高估一个数量级。
CACHE_HIT_RATIO: dict[str, float] = {
    "deepseek-flash": 0.02,
    "deepseek-chat": 0.02,
    "deepseek-v4-pro": 1 / 30,
    "deepseek-reasoner": 1 / 30,
}

# 价格表是人民币，账本记美元; 可用环境变量 CNY_PER_USD 覆盖。
CNY_PER_USD = 7.2

# 其它厂商：美元 / 百万 token（估算值，未逐个校准）
PRICES_USD: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "qwen-max": (1.60, 6.40),
    "qwen-turbo": (0.05, 0.20),
}

PLACEHOLDER_KEYS = {"", "sk-replace-me", "sk-xxx", "changeme", "your-key", "none"}



def usage_of(reply: Reply, **extra: object) -> dict:
    """把一次调用的 token、成本、耗时与 extra 合并成留痕字典。"""
    out = {
        "model": reply.route.model,
        "tokens_in": reply.tokens_in,
        "tokens_out": reply.tokens_out,
        "tokens_cached": reply.tokens_cached,
        "cost_usd": reply.cost_usd,
        "latency_s": reply.latency_s,
    }
    out.update(extra)
    return out

class GatewayError(RuntimeError):
    """网关层面的失败：没配密钥、路由不通、上游报错。"""


_RETRY_NAMES = {
    "APITimeoutError",
    "APIConnectionError",
    "RateLimitError",
    "InternalServerError",
    "TimeoutError",
    "ConnectError",
    "ReadError",
    "WriteError",
    "RemoteProtocolError",
    "PoolTimeout",
    "ConnectionError",
    "ConnectionResetError",
    "ConnectionRefusedError",
}
_FALLBACK_NAMES = {
    "AuthenticationError",
    "PermissionDeniedError",
}
_FATAL_NAMES = {
    "BadRequestError",
    "NotFoundError",
    "UnprocessableEntityError",
    "APIResponseValidationError",
    "ContentPolicyViolationError",
}


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return chain


def _status_code(exc: BaseException) -> int | None:
    for item in _exception_chain(exc):
        status = getattr(item, "status_code", None)
        if isinstance(status, int):
            return status
        response = getattr(item, "response", None)
        response_status = getattr(response, "status_code", None)
        if isinstance(response_status, int):
            return response_status
    return None


def _error_kind(exc: BaseException) -> str:
    """把上游异常分成 retry / fallback / fatal，未知错误按 fatal 处理。"""
    status = _status_code(exc)
    if status is not None:
        if status in {401, 402, 403}:
            return "fallback"
        if status in {408, 409, 425, 429} or status >= 500:
            return "retry"
        if 400 <= status < 500:
            return "fatal"
    for item in _exception_chain(exc):
        name = type(item).__name__
        if name in _FALLBACK_NAMES:
            return "fallback"
        if name in _FATAL_NAMES:
            return "fatal"
        if name in _RETRY_NAMES or name.endswith("Timeout"):
            return "retry"
    return "fatal"


def _gateway_error(route: Route, exc: BaseException, attempts: int) -> GatewayError:
    status = _status_code(exc)
    detail = (
        f"provider={route.provider} model={route.model} "
        f"kind={_error_kind(exc)} attempts={attempts}"
    )
    if status is not None:
        detail += f" status={status}"
    return GatewayError(f"调用失败（{detail}）：{type(exc).__name__}: {str(exc)[:300]}")


# ---------------------------------------------------------------- .env
def parse_env_text(text: str) -> dict[str, str]:
    """把 .env 文本解析成键值字典（只认 KEY=值，跳过空行与注释行）。"""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        # 必须剥行内注释: "KEY=v  # 说明" 不剥会把注释当成值
        value = re.split(r"\s+#", value, maxsplit=1)[0]
        out[key.strip()] = value.strip().strip("'\"")
    return out


def load_env(path: str | None = None) -> None:
    """读 .env 并注入环境变量，已存在的变量不覆盖。"""
    env_path = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    for key, value in parse_env_text(env_path.read_text(encoding="utf-8")).items():
        os.environ.setdefault(key, value)


# ---------------------------------------------------------------- 数据类
@dataclass
class Route:
    """一次调用实际走的路线。"""

    provider: str
    base_url: str
    model: str
    role: str = "strong"

    def as_dict(self) -> dict:
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "role": self.role,
        }


class GatewayLike(Protocol):
    """上层实际用到的网关能力：只有 achat 与 aclose，按结构声明以便假网关也满足。"""

    async def achat(
        self,
        messages: list[dict],
        *,
        role: str = "strong",
        model: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> Reply: ...

    async def aclose(self) -> None: ...


@dataclass
class Reply:
    text: str
    route: Route
    tokens_in: int = 0
    tokens_out: int = 0
    # 服务端 prompt 缓存的命中量; _price 按 CACHE_HIT_RATIO 折价，故 cost_usd 仍是上界。
    tokens_cached: int = 0
    latency_s: float = 0.0
    finish_reason: str = "stop"
    cost_usd: float = 0.0
    fallback_from: str | None = None
    # 归一后的工具调用：[{"id", "name", "arguments"(dict)}]；没有工具调用时为空表
    tool_calls: list[dict] = field(default_factory=list)

    @property
    def truncated(self) -> bool:
        """是否被 max_tokens 截断。"""
        return self.finish_reason == "length"

    @property
    def model(self) -> str:
        """实际走的模型名（回退发生时是回退后的模型）。"""
        return self.route.model

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "route": self.route.as_dict(),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "latency_s": self.latency_s,
            "finish_reason": self.finish_reason,
            "cost_usd": self.cost_usd,
            "fallback_from": self.fallback_from,
            "tool_calls": [call.get("name", "") for call in self.tool_calls],
        }


# ---------------------------------------------------------------- 网关
@dataclass
class Gateway:
    """统一出口：解析路由 → 调上游 → 记账 → 失败回退。"""

    provider: str = ""
    fallback_provider: str = ""
    base_url: str = ""
    api_key: str = ""
    model_strong: str = ""
    model_cheap: str = ""
    timeout_s: float = 60.0
    max_tokens: int = 4000
    thinking: bool = False
    max_retries: int = 2
    _clients: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        load_env()
        self.provider = self.provider or os.getenv("LLM_PROVIDER", "deepseek")
        self.fallback_provider = self.fallback_provider or os.getenv("LLM_FALLBACK_PROVIDER", "")
        self.base_url = self.base_url or os.getenv("LLM_BASE_URL", "")
        self.api_key = self.api_key or os.getenv("LLM_API_KEY", "")
        self.model_strong = self.model_strong or os.getenv("LLM_MODEL_STRONG", "")
        self.model_cheap = self.model_cheap or os.getenv("LLM_MODEL_CHEAP", "")
        self.thinking = self.thinking or flag("LLM_THINKING")

    # ------------------------------------------------------------ 路由
    def _provider_conf(self, name: str) -> dict:
        if name not in PROVIDERS:
            raise GatewayError(
                f"未知厂商 {name!r}; 可选：{', '.join(PROVIDERS)}（或设 LLM_BASE_URL 直连网关）"
            )
        return PROVIDERS[name]

    def _key_for(self, name: str) -> str:
        # 直连网关时用 LLM_API_KEY，否则用各厂商自己的变量
        if self.api_key:
            return self.api_key
        env_name = self._provider_conf(name)["key_env"]
        return os.getenv(env_name, "")

    def route(self, *, role: str = "strong", model: str | None = None) -> Route:
        """算这次该走哪个厂商、哪个模型。"""
        if role not in {"strong", "cheap"}:
            raise GatewayError(f"未知角色 {role!r}，只支持 strong / cheap")

        name = self.provider
        conf = self._provider_conf(name)
        chosen = model or (self.model_strong if role == "strong" else self.model_cheap)
        chosen = chosen or conf[role]
        base = self.base_url or conf["base_url"]
        return Route(provider=name, base_url=base, model=chosen, role=role)

    def spec(self) -> dict:
        """当前路由配置快照。"""
        route = self.route()
        cheap = self.route(role="cheap")
        return {
            "provider": route.provider,
            "base_url": route.base_url,
            "strong": route.model,
            "cheap": cheap.model,
            "fallback": self.fallback_provider or None,
            "has_key": bool(self._key_for(route.provider))
            and self._key_for(route.provider).lower() not in PLACEHOLDER_KEYS,
        }

    # ------------------------------------------------------------ 调用
    def _client(self, name: str, base_url: str):
        key = (name, base_url)
        if key not in self._clients:
            from openai import AsyncOpenAI

            self._clients[key] = AsyncOpenAI(
                base_url=base_url,
                api_key=self._key_for(name) or "not-needed",
                timeout=self.timeout_s,
            )
        return self._clients[key]

    def _price(
        self, model: str, tokens_in: int, tokens_out: int, tokens_cached: int = 0
    ) -> float:
        """按 1M token 单价算美元成本（环境变量 > CNY 表 > USD 表）。"""
        price_in, price_out = 0.0, 0.0

        if model in PRICES_CNY:
            cny_in, cny_out = PRICES_CNY[model]
            rate = CNY_PER_USD
            try:
                rate = float(os.environ.get("CNY_PER_USD", CNY_PER_USD)) or CNY_PER_USD
            except ValueError:                      # pragma: no cover - 配错就用默认汇率
                rate = CNY_PER_USD
            price_in, price_out = cny_in / rate, cny_out / rate
        else:
            price_in, price_out = PRICES_USD.get(model, (0.0, 0.0))

        # 环境变量按 1M token 美元计价，优先于上面的表
        if "LLM_PRICE_IN_USD" in os.environ and "LLM_PRICE_OUT_USD" in os.environ:
            try:
                price_in = float(os.environ["LLM_PRICE_IN_USD"])
                price_out = float(os.environ["LLM_PRICE_OUT_USD"])
            except ValueError:                      # pragma: no cover - 配错了就退回表
                pass

        # 缓存命中部分按比例折价；越界值夹住（上报字段来自服务端，不信任）
        cached = max(0, min(int(tokens_cached or 0), int(tokens_in)))
        ratio = CACHE_HIT_RATIO.get(model, 1.0)
        billable_in = (tokens_in - cached) * price_in + cached * price_in * ratio
        return round(billable_in / 1e6 + tokens_out / 1e6 * price_out, 6)

    @staticmethod
    def _tool_calls(message: object) -> list[dict]:
        """把 SDK 的 tool_calls 归一成 [{"id","name","arguments"}]。

        `arguments` 是 JSON 字符串，解析失败时保留成 {"_raw": 原文}——宁可让模型
        自己看到原始参数，也不在这里静默丢调用。
        """
        raw = getattr(message, "tool_calls", None) or []
        calls: list[dict] = []
        for item in raw:
            fn = getattr(item, "function", None)
            name = str(getattr(fn, "name", "") or "")
            arguments = getattr(fn, "arguments", "") or ""
            try:
                parsed = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
            except (TypeError, ValueError):
                parsed = {"_raw": arguments}
            calls.append(
                {"id": str(getattr(item, "id", "") or ""), "name": name, "arguments": parsed}
            )
        return calls

    async def _call(
        self,
        route: Route,
        messages,
        temperature,
        json_mode,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> Reply:
        client = self._client(route.provider, route.base_url)
        kwargs: dict = {
            "model": route.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            # 只在真的给了工具时才带这两个键：有些兼容网关见到 tools 会走不同分支
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        if not (self.thinking if thinking is None else thinking):
            # 思考 token 计入 max_tokens 且可能吃掉大半预算，默认关
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        started = time.perf_counter()
        response = await client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", 0) or 0
        tokens_out = getattr(usage, "completion_tokens", 0) or 0
        tokens_cached = getattr(usage, "prompt_cache_hit_tokens", 0) or 0
        return Reply(
            text=choice.message.content or "",
            route=route,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tokens_cached=tokens_cached,
            latency_s=round(time.perf_counter() - started, 2),
            finish_reason=getattr(choice, "finish_reason", "stop") or "stop",
            cost_usd=self._price(route.model, tokens_in, tokens_out, tokens_cached),
            tool_calls=self._tool_calls(choice.message),
        )

    async def achat(
        self,
        messages: list[dict],
        *,
        role: str = "strong",
        model: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ) -> Reply:
        """异步调用：主厂商重试，仍失败则按配置回退一次。"""
        route = self.route(role=role, model=model)
        conf = self._provider_conf(route.provider)
        key = self._key_for(route.provider)
        if not conf.get("optional_key") and (not key or key.lower() in PLACEHOLDER_KEYS):
            raise GatewayError(
                f"厂商 {route.provider!r} 没有可用密钥：请设置 "
                f"{conf['key_env']}（或 LLM_API_KEY）"
            )

        last_error: Exception | None = None
        attempts = 0
        for attempt in range(self.max_retries + 1):
            attempts += 1
            try:
                return await self._call(
                    route, messages, temperature, json_mode, max_tokens, thinking,
                    tools, tool_choice,
                )
            except Exception as exc:
                kind = _error_kind(exc)
                last_error = exc
                LOG.warning(
                    "LLM 调用失败 provider=%s model=%s attempt=%d/%d kind=%s status=%s",
                    route.provider,
                    route.model,
                    attempts,
                    self.max_retries + 1,
                    kind,
                    _status_code(exc),
                )
                if kind == "fatal":
                    raise _gateway_error(route, exc, attempts) from exc
                if kind == "fallback":
                    break
                if attempt < self.max_retries:
                    await asyncio.sleep(1.5 * (attempt + 1))

        # 主路彻底失败：看有没有配回退
        if self.fallback_provider and self.fallback_provider != route.provider:
            return await self._fallback_call(
                route, role, messages, temperature, json_mode, max_tokens, thinking,
                tools, tool_choice,
            )
        if last_error is None:
            raise GatewayError(f"调用失败：provider={route.provider} 没有返回结果")
        raise _gateway_error(route, last_error, attempts)

    async def _fallback_call(
        self,
        route: Route,
        role: str,
        messages: list[dict],
        temperature: float,
        json_mode: bool,
        max_tokens: int | None,
        thinking: bool | None,
        tools: list[dict] | None,
        tool_choice: str | dict | None,
    ) -> Reply:
        backup = Route(
            provider=self.fallback_provider,
            base_url=self._provider_conf(self.fallback_provider)["base_url"],
            model=self._provider_conf(self.fallback_provider)[role],
            role=role,
        )
        LOG.warning("LLM 主路失败，切换 fallback provider=%s model=%s",
                    backup.provider, backup.model)
        try:
            reply = await self._call(
                backup, messages, temperature, json_mode, max_tokens, thinking,
                tools, tool_choice,
            )
        except Exception as exc:
            raise _gateway_error(backup, exc, 1) from exc
        reply.fallback_from = route.provider
        return reply

    async def aclose(self) -> None:
        """关闭底层连接。"""
        # 必须在创建连接的那个事件循环里关，否则下一个循环报 "Event loop is closed"
        for client in list(self._clients.values()):
            with contextlib.suppress(Exception):  # 关闭失败不该影响主流程
                await client.close()
        self._clients.clear()

    def chat(self, messages: list[dict], **kwargs) -> Reply:
        """同步包装：跑完顺手关连接; 已在事件循环里时请用 achat + aclose。"""

        async def _run() -> Reply:
            try:
                return await self.achat(messages, **kwargs)
            finally:
                await self.aclose()

        return asyncio.run(_run())


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    role = "strong"
    if "--role" in args:
        i = args.index("--role")
        role = args[i + 1] if i + 1 < len(args) else "strong"
        del args[i : i + 2]
    prompt = " ".join(args) or "用一句话解释什么是线性规划"

    gw = Gateway()
    spec = gw.spec()
    print("路由   :", f"{spec['provider']} → {spec['strong']}（cheap: {spec['cheap']}）")
    print("地址   :", spec["base_url"])
    print("密钥   :", "已配置" if spec["has_key"] else "缺失")
    print("回退   :", spec["fallback"] or "未配置")
    print("问题   :", prompt, "\n")

    answer = gw.chat([{"role": "user", "content": prompt}], role=role)
    print("回答   :", answer.text.strip())
    print("实际走 :", answer.route.provider, "/", answer.route.model)
    print("用量   :", answer.tokens_in, "in /", answer.tokens_out, "out")
    print("耗时   :", answer.latency_s, "s   成本: $", answer.cost_usd)
