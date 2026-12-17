"""领域词表：契约里出现的固定取值都从这里取，避免各文件各写一份。

改词表只改这里; `checks/`、`labels.py`、报错信息都引用它。
"""

from __future__ import annotations

# 目标方向
OBJECTIVE_KINDS: frozenset[str] = frozenset({"minimize", "maximize", "satisfy"})

# 参数来源（审计用）
PARAM_SOURCES: frozenset[str] = frozenset({"原文", "assumption", "derived"})

# 参数形状
PARAM_KINDS: frozenset[str] = frozenset({"scalar", "vector", "matrix"})

# 这些"值"不是数值，是占位符：留着会让下游以为参数齐了
PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {"", "已知", "未知", "待定", "暂无", "tbd", "todo", "n/a", "-", "?"}
)

# 模型类型（有序：用于报告和示例表）
MODEL_TYPES: tuple[str, ...] = ("LP", "MILP", "CP", "QP")
MODEL_CLASSES: frozenset[str] = frozenset(MODEL_TYPES)

# 变量
VAR_TYPES: frozenset[str] = frozenset({"continuous", "integer", "binary"})
ROLES: frozenset[str] = frozenset({"decision", "auxiliary"})
