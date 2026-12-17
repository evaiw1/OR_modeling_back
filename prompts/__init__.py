"""提示词加载与拼接：system 与 few-shot 都放在 prompts/*.json，运行时读取并缓存。

    system = prompts.system("extract")
    messages = prompts.fewshot("extract", keys)"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent

AGENTS = ("preflight", "extract", "model", "code", "explain")


class PromptError(RuntimeError):
    """提示词文件缺失或格式不对。"""


@lru_cache(maxsize=16)
def load(agent: str) -> dict:
    """读一个 agent 的提示词配置（缓存）。"""
    if agent not in AGENTS:
        raise PromptError(f"未知 agent：{agent!r}（可选：{', '.join(AGENTS)}）")
    path = PROMPT_DIR / f"{agent}.json"
    if not path.exists():
        raise PromptError(f"缺少提示词文件：{path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PromptError(f"{path.name} 不是合法 JSON：{exc}") from exc
    if not isinstance(data.get("system"), str):
        raise PromptError(f"{path.name} 缺少 system 字段")
    if not isinstance(data.get("examples"), dict):
        raise PromptError(f"{path.name} 缺少 examples 字段")
    return data


def system(agent: str, **subs: object) -> str:
    """取 system 文本，按需替换占位符（用 replace，避免 JSON 里的花括号冲突）。"""
    text = load(agent)["system"]
    for key, value in subs.items():
        text = text.replace("{" + key + "}", str(value))
    return text


@lru_cache(maxsize=1)
def _solver_cards() -> dict:
    """求解器的 API 卡：它们最终注入 code 阶段的提示词，所以按提示词存。"""
    path = PROMPT_DIR / "solvers.json"
    if not path.exists():
        raise PromptError(f"缺少提示词文件：{path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PromptError(f"{path.name} 不是合法 JSON：{exc}") from exc
    if not isinstance(data, dict) or not data:
        raise PromptError(f"{path.name} 应该是 {{后端 key: 卡片文本}}")
    return data


def solver_card(key: str, version: str = "") -> str:
    """取某个后端的 API 卡（`{version}` 用 replace 填，代码示例里的花括号不受影响）。"""
    cards = _solver_cards()
    if key not in cards:
        raise PromptError(f"solvers.json 里没有 {key!r}（可选：{', '.join(cards)}）")
    return cards[key].replace("{version}", version)


def example_keys(agent: str, keys: list[str] | tuple[str, ...]) -> list[str]:
    """过滤出不存在的示例键（agent 的 json 里没有那一组就跳过）。"""
    valid = set(load(agent)["examples"])
    return [k for k in keys if k in valid]


def _group(agent: str, key: str) -> list[dict]:
    """按 key 取一组示例。"""
    return load(agent)["examples"].get(key, [])


def fewshot(agent: str, keys: list[str] | tuple[str, ...]) -> list[dict]:
    """把若干组示例拼成可直接塞进 messages 的列表。"""
    messages: list[dict] = []
    for key in keys:
        for item in _group(agent, key):
            messages.append({"role": "user", "content": item["user"]})
            answer = item["assistant"]
            content = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
            messages.append({"role": "assistant", "content": content})
    return messages


def describe() -> str:
    """打印各 agent 的提示词规模，排查用。"""
    lines = ["提示词规模："]
    for agent in AGENTS:
        cfg = load(agent)
        ex_count = sum(len(v) for v in cfg["examples"].values())
        st_count = sum(len(v) for v in cfg.get("structure_examples", {}).values())
        lines.append(
            f"  {agent:<10}system {len(cfg['system']):>5} 字符   "
            f"示例 {ex_count} 条（{len(cfg['examples'])} 组）"
            + (f" 结构示例 {st_count} 条" if st_count else "")
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
