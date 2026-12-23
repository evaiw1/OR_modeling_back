"""表达式求值：把模型里的 expr 与「解」拼成可 eval 的环境，只负责算、不判结论。

用法：`_build_env(built, run.x, spec.index_sets)` 拿到 scope，再用 `_compare_sides` / `_compare_holds` 判定。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from agents.model import Model

_SYMBOL_RE = re.compile(r"^([A-Za-z_]\w*)((?:\[[^\]]*\])*)$")
_INDEX_RE = re.compile(r"\[([^\]]*)\]")
_OPS = {"Lt": "<", "LtE": "<=", "Gt": ">", "GtE": ">=", "Eq": "=="}


class _Label(str):
    """时间标签：既能当字符串查表，又能按给定顺序循环做 t-1 / t+1。"""

    order: tuple[str, ...] = ()

    def __new__(cls, value: object, order: tuple[str, ...] = ()) -> Self:
        obj = super().__new__(cls, str(value))
        obj.order = order
        return obj

    def _shift(self, step: int) -> Self:
        order = self.order
        if not order or str(self) not in order:
            raise TypeError(f"{str(self)!r} 不在标签序列里，无法做位移")
        return type(self)(order[(order.index(str(self)) + step) % len(order)], order)

    def __sub__(self, other: object) -> Self:
        if not isinstance(other, int):
            raise TypeError(f"标签只能按整数位移，得到 {type(other).__name__}")
        return self._shift(-other)

    def __add__(self, other: object) -> Self:
        # 时间标签的 t+1 是位移；模型也会用 p + "-" + t 拼复合键，不能把 "-" 当整数。
        if isinstance(other, int):
            return self._shift(other)
        return type(self)(str.__add__(self, str(other)), self.order)

    def __radd__(self, other: object) -> Self:
        if isinstance(other, int):
            return self._shift(other)
        return type(self)(str.__add__(str(other), self), self.order)


class _Indexed:
    """把 expr 里的 x[i]、x[i][j] 转成对解的查表。"""

    def __init__(self, values: dict[tuple[str, ...], float]) -> None:
        self._values = values

    def __getitem__(self, key: object) -> float:
        parts = key if isinstance(key, tuple) else (key,)
        norm = tuple(str(p) for p in parts)
        if norm in self._values:
            return self._values[norm]
        # 部分下标：x[a][e] 先取 x[a] 得到只剩 e 这维的子表
        rest = {
            full[len(norm):]: value
            for full, value in self._values.items()
            if len(full) > len(norm) and full[: len(norm)] == norm
        }
        if rest:
            return _Indexed(rest)  # type: ignore[return-value]
        # 稀疏解：该变量在解里出现过且维度相同就按 0 算，否则仍报错
        if any(len(full) == len(norm) for full in self._values):
            return 0.0
        raise KeyError(norm)


class _Param:
    """参数按索引取值，支持 dict / 嵌套 list，也能直接当标量用。"""

    def __init__(self, value: object, index_sets: dict, numeric_base: int = 1) -> None:
        self._value = value
        self._index_sets = index_sets
        # 集合只给 count 没有成员名时，靠它把参数的数字下标换算成位置
        self._numeric_base = numeric_base

    def __getitem__(self, key: object) -> object:
        parts = key if isinstance(key, tuple) else (key,)
        cur = self._value
        for pos, part in enumerate(parts):
            cur = self._step(cur, part, pos)
        # 取到容器时再包一层，否则 p[i][j] 第二次用成员名取列会 TypeError
        if isinstance(cur, (dict, list, tuple)):
            return _Param(cur, self._index_sets, self._numeric_base)
        return cur

    def __iter__(self):
        """让 `sum(capacity[i] for ...)` 这类用法可以迭代。"""
        if isinstance(self._value, (dict, list, tuple)):
            return iter(self._value)
        raise TypeError("这个参数不是可迭代对象")

    def __len__(self) -> int:
        if isinstance(self._value, (dict, list, tuple)):
            return len(self._value)
        raise TypeError("这个参数没有长度")

    def _step(self, cur: object, part: object, pos: int) -> object:
        if isinstance(cur, dict):
            # 键统一按字符串查，数字下标 `required[1]` 才能命中参数键 "1"
            text = "" if part is None else str(part)
            if text in cur:
                return cur[text]
            if part in cur:                      # 键本来就是数字
                return cur[part]
            raise KeyError(text)
        if isinstance(cur, (list, tuple)):
            idx = self._position(part, pos)
            if idx is None or idx >= len(cur):
                raise KeyError(part)
            return cur[idx]
        raise KeyError(part)

    def _position(self, part: object, pos: int) -> int | None:
        """成员名 → 它在索引集合里的位置，对不上返回 None。"""
        text = str(part).strip()
        for spec in self._index_sets.values():
            if not isinstance(spec, dict):      # 兼容旧的 {"I": "说明"} 写法
                continue
            members = [str(m) for m in (spec.get("members") or [])]
            if text in members:
                return members.index(text)
        if isinstance(part, int):
            return part
        digits = re.sub(r"\D", "", text)        # item_3 → "3"，再按 numeric_base 换算
        if digits:
            value = int(digits)
            return max(0, value - self._numeric_base)
        return None


def _parse_solution(values: dict) -> dict[str, dict[tuple[str, ...], float]]:
    """把 run.x 的 {"x[NY][LA]": 3.0, "x1": 4.0} 拆成按变量分组的下标表。"""
    grouped: dict[str, dict[tuple[str, ...], float]] = {}
    for raw_key, raw_value in values.items():
        match = _SYMBOL_RE.match(str(raw_key).strip())
        if not match:
            continue
        base, brackets = match.group(1), match.group(2)
        idx = tuple(part.strip().strip("'\"") for part in _INDEX_RE.findall(brackets))
        if not isinstance(raw_value, (int, float)):
            continue
        grouped.setdefault(base, {})[idx] = float(raw_value)
    return grouped


def _merged_sets(built: Model, spec) -> dict:
    """合并 Spec 与模型的集合，只有带 members 的条目能覆盖已有集合。"""
    merged: dict = {}
    for source in (getattr(spec, "index_sets", None) or {}, built.index_sets or {}):
        for name, item in (source or {}).items():
            key = str(name)
            if isinstance(item, dict):
                if item.get("members") or key not in merged:
                    merged[key] = item
            elif key not in merged:
                merged[key] = {"name": str(item), "members": []}
    return merged


def _numeric_base(parsed: dict) -> int:
    """解里的数字下标出现 0 就按 0 起编号，否则按 1 起。"""
    numbers: list[int] = []
    for keys in parsed.values():
        if not isinstance(keys, dict):      # 传错形状时保守处理，不抛错
            continue
        for key in keys:
            for part in key:
                text = str(part).strip()
                if text.isdigit():
                    numbers.append(int(text))
    if numbers:
        return 0 if 0 in numbers else 1
    return 1


def _build_env(built: Model, solution_x: dict, index_sets: dict | None = None) -> dict:
    """拼一个只含变量、参数、索引集合和聚合器的求值环境。"""
    env: dict = {"sum": sum, "min": min, "max": max}
    parsed = _parse_solution(solution_x)
    for name, values in parsed.items():
        # set(values) == {()} 说明解里只有无下标的标量
        env[name] = values[()] if set(values) == {()} else _Indexed(values)
    base = _numeric_base(parsed)
    for name, value in (built.resolved_params or {}).items():
        env[name] = (
            _Param(value, built.index_sets, numeric_base=base)
            if isinstance(value, (dict, list, tuple))
            else value
        )
    # 要用 Spec 那份带 members 的集合，模型那份只有集合名，sum(...) 会恒为 0
    source = index_sets if index_sets is not None else built.index_sets
    for name, spec in (source or {}).items():
        members = list(spec.get("members") or []) if isinstance(spec, dict) else []
        env[name] = members
    return env


def _for_all_values(
    index_name: str,
    set_name: str,
    index_sets: dict,
    solution: dict | None = None,
    var_bases: tuple[str, ...] = (),
    index_positions: list[int] | None = None,
) -> list:
    """给 for_all 的自由索引找候选值：集合成员 → 解的键 → count。"""
    count_hint = 0
    # 两轮匹配：先按集合名找，找不到再退回索引名，否则子集会被展开成全集
    for match_on_set_only in (True, False):
        want = (set_name or index_name).lower() if match_on_set_only else index_name.lower()
        if not want:
            continue
        for name, spec in (index_sets or {}).items():
            if not isinstance(spec, dict):
                continue
            names = {str(name).lower(), str(spec.get("name", "")).lower()}
            names |= {str(a).lower() for a in (spec.get("aliases") or [])}
            if want not in names:
                continue
            # 猜到的集合名与写的不一致（写子集 T2 却匹配到父集合）：不猜，判无法验算
            if not match_on_set_only and set_name and str(name).lower() != set_name.lower():
                return []
            members = list(spec.get("members") or [])
            if members:
                return members
            raw_count = spec.get("count")
            if isinstance(raw_count, (int, float)) and raw_count > 0:
                count_hint = int(raw_count)

    for base in var_bases:
        rows = (solution or {}).get(base, {})
        # 位置优先：x[a][e] 里的 e 是第 1 维，不能永远取第 0 维
        for pos in (index_positions or [0]):
            keys = [key[pos] for key in rows if len(key) > pos]
            if keys:
                return list(dict.fromkeys(keys))

    if count_hint:
        return [str(k) for k in range(1, count_hint + 1)]
    return []


def _index_positions(expr: str, names: list[str]) -> dict[str, list[int]]:
    """`x[a][e]` 里 a 是第 0 维、e 是第 1 维。返回 {索引名: [维度...]}。"""
    import ast as _ast

    found: dict[str, list[int]] = {}
    try:
        tree = _ast.parse(expr, mode="eval")
    except SyntaxError:
        return found
    for node in _ast.walk(tree):
        if not isinstance(node, _ast.Subscript):
            continue
        slices: list = []
        cur: _ast.AST = node
        while isinstance(cur, _ast.Subscript):
            slices.append(cur.slice)
            cur = cur.value
        for pos, sub in enumerate(reversed(slices)):
            if isinstance(sub, _ast.Name) and sub.id in names:
                found.setdefault(sub.id, []).append(pos)
    return found


def _compare_sides(expr: str, scope: dict) -> tuple[str, float, float] | None:
    """把「a op b」拆成 (op, 左值, 右值)；不是简单比较或算不出来就返回 None。"""
    import ast as _ast

    try:
        tree = _ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(tree, _ast.Compare) or len(tree.ops) != 1:
        return None
    try:
        left = eval(compile(_ast.Expression(tree.left), "<expr>", "eval"), scope)
        right = eval(compile(_ast.Expression(tree.comparators[0]), "<expr>", "eval"), scope)
        return _OPS[type(tree.ops[0]).__name__], float(left), float(right)
    except (KeyError, TypeError, ValueError, ZeroDivisionError, NameError):
        return None


def _tol_for(right: float, tol: float) -> float:
    """实际容差 = 绝对值容差与相对值容差取大。"""
    return max(tol, abs(right) * 1e-6)  # 解常被 round 到 6 位，乘大系数后误差可达 1e-5


def _compare_holds(op: str, left: float, right: float, tol: float) -> bool:
    """按容差判断比较是否成立，等式与不等式的边界都允许 tol。"""
    if op == "<=":
        return left <= right + tol
    if op == ">=":
        return left >= right - tol
    if op == "==":
        return abs(left - right) <= tol
    if op == "<":
        return left < right - tol
    if op == ">":
        return left > right + tol
    return False
