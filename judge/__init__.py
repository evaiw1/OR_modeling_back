"""judge：判定层。不调模型，只做两件事——把解代回约束算一遍（expr_eval），据结果判可不可信（review）。"""

from __future__ import annotations
