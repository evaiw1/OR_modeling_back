"""把原文里的表格转成「表头 + 每行一条」，供 extract 读。

LaTeX tabular（含单元格嵌套）与 Markdown 表格都支持，没有表格时原样返回。

    text = normalize_tables(question)
    # 【表格 1：2 行 × 3 列（LaTeX 已转为行式）】
    # 表头 | Feed | Protein/g | Price
    # 行1 | 1 | 3 | 0.2
"""

from __future__ import annotations

import re

_BEGIN = "\\begin{tabular}"
_END = "\\end{tabular}"
_TABLE = re.compile(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", re.DOTALL)
_MARKDOWN_ROW = re.compile(r"^\s*\|.*\|\s*$")
_NOISE = re.compile(r"\$|\\mathrm\{([^}]*)\}|\\text\{([^}]*)\}|\\mathbf\{([^}]*)\}|\\ |~")


def normalize_tables(text: str) -> str:
    """把表格转成行式文本；没有表格时原样返回。"""
    if "\\begin{tabular}" not in text and not any(
        _MARKDOWN_ROW.match(line) for line in text.splitlines()
    ):
        return text

    flattened = _flatten_inner(text)
    out: list[str] = []
    last = 0
    for index, match in enumerate(_TABLE.finditer(flattened), 1):
        out.append(flattened[last : match.start()])
        out.append(_render(_rows(match.group(1)), index, "LaTeX"))
        last = match.end()
    out.append(flattened[last:])
    text = "".join(out)

    return _convert_markdown(text)


def _flatten_inner(text: str) -> str:
    """把单元格里嵌套的 tabular 摊平成一行，最外层留给 `_render`。"""
    while True:
        starts = [m.start() for m in re.finditer(re.escape(_BEGIN), text)]
        if not starts:
            return text
        start = starts[-1]
        # 前面还有未闭合的 begin → 这是内层
        if text.count(_BEGIN, 0, start) - text.count(_END, 0, start) <= 0:
            return text
        end = text.find(_END, start)
        if end == -1:
            return text
        rows = _rows(text[_spec_end(text, start + len(_BEGIN)) : end])
        # 内层的 `\\` 是换行不是行分隔，用空格接
        inline = " ".join(" ".join(row) for row in rows if any(row))
        text = text[:start] + inline + text[end + len(_END) :]


def _spec_end(text: str, pos: int) -> int:
    """跳过 `\\begin{tabular}` 后面的 `{列格式}`，返回正文起点。"""
    brace = text.find("{", pos)
    if brace == -1:
        return pos
    depth = 0
    for index in range(brace, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return pos


def _rows(body: str) -> list[list[str]]:
    """按 `\\\\` 切行、`&` 切列，去掉 \\hline 等噪声。"""
    body = body.replace("\\hline", "").replace("\\toprule", "").replace("\\midrule", "")
    body = body.replace("\\bottomrule", "")
    rows: list[list[str]] = []
    for raw in body.split("\\\\"):
        cells = [_clean(cell) for cell in raw.split("&")]
        if any(cells):
            rows.append(cells)
    return rows


def _clean(cell: str) -> str:
    """去掉 `$`、`\\mathrm{}` 之类，压掉多余空白。"""
    text = _NOISE.sub(lambda m: m.group(1) or m.group(2) or m.group(3) or "", cell)
    return re.sub(r"\s+", " ", text).strip()


def _render(rows: list[list[str]], index: int, kind: str) -> str:
    """输出表头 + 每行一条，行首带标记。"""
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    header = rows[0]
    has_header = any(cell and not re.search(r"\d", cell) for cell in header)
    body = rows[1:] if has_header else rows
    lines = [f"【表格 {index}：{len(body)} 行 × {width} 列（{kind} 已转为行式）】"]
    if has_header:
        lines.append("表头 | " + " | ".join(header))
    for offset, row in enumerate(body, 1):
        padded = row + [""] * (width - len(row))
        lines.append(f"行{offset} | " + " | ".join(padded))
    return "\n" + "\n".join(lines) + "\n"


def _convert_markdown(text: str) -> str:
    """连续的 `| a | b |` 行同样转成行式。"""
    lines = text.splitlines()
    out: list[str] = []
    block: list[str] = []

    def flush() -> None:
        nonlocal block
        if not block:
            return
        rows = []
        for line in block:
            if re.fullmatch(r"\|[\s:\-|]+\|", line.strip()):
                continue  # |---|---| 分隔行
            rows.append([_clean(cell) for cell in line.strip().strip("|").split("|")])
        if rows:
            out.append(_render(rows, 1, "Markdown").strip("\n"))
        block = []

    for line in lines:
        if _MARKDOWN_ROW.match(line):
            block.append(line)
            continue
        flush()
        out.append(line)
    flush()
    return "\n".join(out)
