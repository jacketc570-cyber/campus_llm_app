#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""C43：把 report/report.md 导出为排版完整的 DOCX（供 LibreOffice 转 PDF）。

流程（在仓库根目录执行）：

    python scripts/export_final_report.py
    soffice --headless --convert-to pdf --outdir report report/final_report.docx
    python scripts/export_final_report.py --extract-pages report/final_report.pdf \
        --out report/toc_pages.json
    python scripts/export_final_report.py
    soffice --headless --convert-to pdf --outdir report report/final_report.docx

第一次生成时目录页码用“—”，导出 PDF 后从 PDF 提取各标题所在页（物理页码），
再生成一次即可得到带页码的静态目录。仓库提交的 `report/toc_pages.json` 与
`report/final_report.docx` 是同一轮生成结果；若报告内容导致分页变化，请按上
述步骤重跑。脚本只依赖 python-docx；`--extract-pages` 额外需要 pypdf，见
`requirements-report.txt`。

脚本不修改 `report/report.md`、`reports/` 或任何实验数据。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = ROOT / "report" / "report.md"
OUT_DOCX = ROOT / "report" / "final_report.docx"
DEFAULT_TOC_MAP = ROOT / "report" / "toc_pages.json"

FONT = "Microsoft YaHei"
FONT_EA = "Microsoft YaHei"
MONO = "Consolas"
DARK = RGBColor(0x1F, 0x2A, 0x44)
BLUE = RGBColor(0x1F, 0x4E, 0x79)
GRAY = RGBColor(0x55, 0x5F, 0x6D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

PAGE_W = 21.0
MARGIN_LR = 2.2
TEXT_WIDTH_CM = PAGE_W - 2 * MARGIN_LR  # 16.6cm

# 每张表的列宽（cm），总和 16.6cm。按报告定稿的表号设置。
TABLE_WIDTHS = {
    1: [4.2, 12.4],
    2: [3.6, 1.8, 11.2],
    3: [3.4, 4.8, 2.8, 2.8, 2.8],
    4: [3.6, 3.0, 3.9, 3.5, 2.6],
    5: [2.9, 2.2, 2.2, 2.35, 2.35, 2.3, 2.3],
    6: [7.0, 3.2, 3.2, 3.2],
    7: [4.2, 4.2, 8.2],
    8: [2.5, 1.95, 1.95, 2.0, 2.0, 1.95, 2.0, 2.25],
    9: [6.0, 5.3, 5.3],
    10: [5.4, 3.7, 3.7, 3.8],
    11: [1.4, 5.2, 10.0],
    12: [2.6, 2.8, 2.2, 2.2, 4.6, 2.2],
}


# ---------------------------------------------------------------------------
# 基础排版工具
# ---------------------------------------------------------------------------


def set_run(run, size=10.5, bold=False, italic=False, color=None, mono=False):
    run.font.name = MONO if mono else FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    latin = MONO if mono else FONT
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), FONT_EA)
    rfonts.set(qn("w:cs"), latin)
    return run


INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))", re.DOTALL)


def add_inline(paragraph, text, size=10.5, bold=False, italic=False, color=None):
    """解析 **粗体**、`代码`、[文字](链接)；链接只显示文字。"""
    pos = 0
    for match in INLINE.finditer(text):
        if match.start() > pos:
            set_run(
                paragraph.add_run(text[pos:match.start()]),
                size=size, bold=bold, italic=italic, color=color,
            )
        token = match.group(0)
        if token.startswith("**"):
            add_inline(paragraph, token[2:-2], size=size, bold=True,
                       italic=italic, color=color)
        elif token.startswith("`"):
            set_run(
                paragraph.add_run(token[1:-1]),
                size=max(size - 0.8, 7.0), mono=True, italic=italic,
                color=color,
            )
        else:
            label = token[1:token.index("]")]
            add_inline(paragraph, label, size=size, bold=bold, italic=italic,
                       color=BLUE)
        pos = match.end()
    if pos < len(text):
        set_run(
            paragraph.add_run(text[pos:]),
            size=size, bold=bold, italic=italic, color=color,
        )


def shade_paragraph(paragraph, fill):
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def shade_cell(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def set_cell_margins(cell, top=40, bottom=40, left=75, right=75):
    tcpr = cell._tc.get_or_add_tcPr()
    tcmar = OxmlElement("w:tcMar")
    for tag, value in (("w:top", top), ("w:left", left), ("w:bottom", bottom), ("w:right", right)):
        node = OxmlElement(tag)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        tcmar.append(node)
    tcpr.append(tcmar)


def bottom_border(paragraph, color="1F4E79", size=8, space=4):
    ppr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(size))
    bottom.set(qn("w:space"), str(space))
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    ppr.append(borders)


def add_field(paragraph, instr, size=8.5, color=GRAY):
    run = paragraph.add_run()
    set_run(run, size=size, color=color)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = f" {instr} "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for node in (begin, instr_text, separate, text, end):
        run._r.append(node)


# ---------------------------------------------------------------------------
# Markdown 解析
# ---------------------------------------------------------------------------


def smart_join(parts):
    out = ""
    for raw in parts:
        nxt = raw.strip()
        if not nxt:
            continue
        if out and re.search(r"[A-Za-z0-9`)\]}>]$", out) and re.match(r"^[A-Za-z0-9`(\[{]", nxt):
            out += " " + nxt
        else:
            out += nxt
    return out


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.strip() for cell in line.split("|")]


SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def is_table_start(lines, i):
    return (
        lines[i].lstrip().startswith("|")
        and i + 1 < len(lines)
        and SEP_RE.match(lines[i + 1].strip()) is not None
    )


LIST_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)$")
BULLET_RE = re.compile(r"^(\s*)-\s+(.*)$")


def parse_blocks(text):
    lines = text.splitlines()
    blocks = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            i += 1
            code = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            blocks.append(("code", code))
            continue
        if stripped.startswith("#"):
            match = re.match(r"^(#{1,4})\s+(.*)$", stripped)
            blocks.append(("heading", len(match.group(1)), match.group(2).strip()))
            i += 1
            continue
        if stripped.startswith("!["):
            match = re.match(r"^!\[(.*?)\]\(([^)]+)\)$", stripped)
            if match:
                blocks.append(("image", match.group(1), match.group(2)))
            i += 1
            continue
        if is_table_start(lines, i):
            header = split_row(lines[i])
            aligns = []
            for cell in split_row(lines[i + 1]):
                if cell.startswith(":") and cell.endswith(":"):
                    aligns.append("center")
                elif cell.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            blocks.append(("table", header, aligns, rows))
            continue
        if stripped.startswith(">"):
            quote = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            blocks.append(("quote", smart_join(quote)))
            continue
        if BULLET_RE.match(line):
            items = []
            while i < n:
                match = BULLET_RE.match(lines[i])
                if not match:
                    break
                parts = [match.group(2)]
                i += 1
                while i < n and lines[i].strip() and lines[i].startswith((" ", "\t")) and not BULLET_RE.match(lines[i]):
                    parts.append(lines[i])
                    i += 1
                items.append(smart_join(parts))
                while i < n and not lines[i].strip():
                    # 列表项之间允许空行；仅当下一非空行仍是列表项时继续
                    j = i
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n and BULLET_RE.match(lines[j]):
                        i = j
                        break
                    j = i
                    break
                if i < n and BULLET_RE.match(lines[i]):
                    continue
                break
            blocks.append(("ul", items))
            continue
        if LIST_RE.match(line):
            items = []
            while i < n:
                match = LIST_RE.match(lines[i])
                if not match:
                    break
                number = match.group(2)
                parts = [match.group(3)]
                i += 1
                while i < n and lines[i].strip() and lines[i].startswith((" ", "\t")) and not LIST_RE.match(lines[i]):
                    parts.append(lines[i])
                    i += 1
                items.append((number, smart_join(parts)))
                j = i
                while j < n and not lines[j].strip():
                    j += 1
                if j < n and LIST_RE.match(lines[j]):
                    i = j
                else:
                    break
            blocks.append(("ol", items))
            continue
        para = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_stripped = nxt.strip()
            if not nxt_stripped:
                break
            if nxt_stripped.startswith(("#", "```", "![", ">", "|")) or BULLET_RE.match(nxt) or LIST_RE.match(nxt):
                break
            para.append(nxt)
            i += 1
        blocks.append(("p", smart_join(para)))
    return blocks


# ---------------------------------------------------------------------------
# DOCX 渲染
# ---------------------------------------------------------------------------


def configure_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_EA)
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.line_spacing = 1.3
    for name, size in (("Heading 1", 15), ("Heading 2", 12)):
        style = doc.styles[name]
        style.font.name = FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = BLUE
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_EA)


def configure_page(doc):
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(MARGIN_LR)
    section.right_margin = Cm(MARGIN_LR)
    section.header_distance = Cm(0.9)
    section.footer_distance = Cm(0.9)
    section.different_first_page_header_footer = True

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    header.paragraph_format.space_after = Pt(0)
    set_run(
        header.add_run("面向校园社群的大模型推荐与内容审核平台 · 实验报告（定稿）"),
        size=8, color=GRAY,
    )
    bottom_border(header, color="C9D4E3", size=4, space=2)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.space_before = Pt(0)
    set_run(footer.add_run("第 "), size=8.5, color=GRAY)
    add_field(footer, "PAGE", size=8.5, color=GRAY)
    set_run(footer.add_run(" 页 / 共 "), size=8.5, color=GRAY)
    add_field(footer, "NUMPAGES", size=8.5, color=GRAY)
    set_run(footer.add_run(" 页"), size=8.5, color=GRAY)


def add_cover(doc, title, subtitle, meta_items, note):
    for _ in range(4):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(16)
    set_run(p.add_run("课程综合项目"), size=11, bold=True, color=GRAY)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.2
    set_run(p.add_run(title), size=22, bold=True, color=DARK)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(14)
    bottom_border(p, color="1F4E79", size=12, space=8)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(36)
    set_run(p.add_run(subtitle), size=16, bold=True, color=BLUE)

    for item in meta_items:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.2
        add_inline(p, item.strip()[2:] if item.strip().startswith("- ") else item.strip(),
                   size=10.5, color=DARK)

    if note:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(26)
        p.paragraph_format.left_indent = Cm(0.25)
        p.paragraph_format.right_indent = Cm(0.2)
        p.paragraph_format.line_spacing = 1.25
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        shade_paragraph(p, "F1F5FA")
        add_inline(p, note, size=9.0, color=GRAY)


def add_body_paragraph(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.3
    if text.startswith("来源："):
        add_inline(p, text, size=9.0, color=GRAY)
    else:
        add_inline(p, text, size=10.5)


def add_list(doc, items, numbered):
    for idx, item in enumerate(items):
        if numbered:
            number, text = item
            marker = f"{number}. "
        else:
            text = item
            marker = "• "
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(0.68)
        p.paragraph_format.first_line_indent = Cm(-0.62)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.28
        set_run(p.add_run(marker), size=10.5, color=DARK)
        add_inline(p, text, size=10.5)


def add_code_block(doc, lines):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.35)
    p.paragraph_format.right_indent = Cm(0.1)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.0
    shade_paragraph(p, "EEF2F7")
    for idx, line in enumerate(lines):
        run = p.add_run(line)
        set_run(run, size=8.5, mono=True, color=DARK)
        if idx < len(lines) - 1:
            run.add_break()


def add_quote(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Cm(0.35)
    p.paragraph_format.right_indent = Cm(0.2)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.25
    shade_paragraph(p, "F1F5FA")
    add_inline(p, text, size=9.0, color=GRAY)


def add_caption(doc, text, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER, keep_next=True):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if keep_next:
        p.paragraph_format.keep_with_next = True
    add_inline(p, text, size=size, bold=True, color=DARK)
    return p


def add_image(doc, alt, rel_path):
    image_path = (REPORT_MD.parent / rel_path).resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {rel_path}")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(image_path), width=Cm(15.2))


def set_repeat_header(row):
    trpr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trpr.append(header)


def prevent_row_split(row):
    trpr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    cant.set(qn("w:val"), "true")
    trpr.append(cant)


def add_table(doc, table_num, header, aligns, rows):
    ncols = len(header)
    table = doc.add_table(rows=1, cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.allow_autofit = False
    widths = TABLE_WIDTHS.get(table_num)
    if not widths or len(widths) != ncols:
        widths = [TEXT_WIDTH_CM / ncols] * ncols
    for idx, width in enumerate(widths):
        table.columns[idx].width = Cm(width)

    font_size = 8.0 if ncols >= 5 else 8.3
    if ncols <= 3 and table_num not in (11, 12):
        font_size = 8.8

    def fill(cell, text, bold=False, align="left", color=None, fill_color=None, size=None):
        cell.width = Cm(widths[cell_idx])
        if fill_color:
            shade_cell(cell, fill_color)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        p.alignment = {
            "left": WD_ALIGN_PARAGRAPH.LEFT,
            "center": WD_ALIGN_PARAGRAPH.CENTER,
            "right": WD_ALIGN_PARAGRAPH.RIGHT,
        }[align]
        add_inline(p, text, size=size or font_size, bold=bold, color=color)

    header_row = table.rows[0]
    set_repeat_header(header_row)
    prevent_row_split(header_row)
    for idx, text in enumerate(header):
        cell_idx = idx
        fill(header_row.cells[idx], text, bold=True, align="center", color=WHITE,
             fill_color="14213D")

    for r_idx, row_values in enumerate(rows):
        row = table.add_row()
        prevent_row_split(row)
        fill_color = "F4F7FB" if r_idx % 2 == 1 else None
        if row_values and row_values[0].strip() == "合计":
            fill_color = "E8EFF9"
        for idx in range(ncols):
            value = row_values[idx] if idx < len(row_values) else ""
            align = aligns[idx] if idx < len(aligns) else "left"
            if idx == 0 and align == "left":
                align = "left"
            cell_idx = idx
            fill(row.cells[idx], value, align=align, fill_color=fill_color)
    if table_num != 11:
        # 除表 11（整页长表）外，让每张表尽可能保持在同一页。
        for row in table.rows[:-1]:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True
    return table


def add_toc(doc, entries, pages):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(12)
    set_run(p.add_run("目  录"), size=18, bold=True, color=DARK)
    bottom_border(p, color="1F4E79", size=8, space=4)

    for level, text in entries:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0.5 if level == 3 else 1.4)
        p.paragraph_format.space_after = Pt(0.2)
        p.paragraph_format.line_spacing = 1.0
        if level == 3:
            p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.tab_stops.add_tab_stop(
            Cm(TEXT_WIDTH_CM - 0.1), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
        )
        page = str(pages.get(text, "—"))
        set_run(p.add_run(text), size=9.8 if level == 2 else 8.9,
                bold=(level == 2), color=DARK)
        set_run(p.add_run("\t" + page), size=9.6 if level == 2 else 8.7,
                bold=(level == 2), color=DARK)


def build_docx(toc_map):
    text = REPORT_MD.read_text(encoding="utf-8")
    blocks = parse_blocks(text)

    title = None
    subtitle = None
    meta_items = []
    note = None
    body = []
    i = 0
    while i < len(blocks):
        block = blocks[i]
        if block[0] == "heading" and block[1] == 1 and title is None:
            title = block[2]
            i += 1
            continue
        if block[0] == "heading" and block[1] == 2 and subtitle is None and title is not None:
            subtitle = block[2]
            i += 1
            continue
        if block[0] == "ul":
            meta_items.extend(block[1])
            i += 1
            continue
        if block[0] == "quote" and note is None:
            note = block[1]
            i += 1
            continue
        body = blocks[i:]
        break

    headings = []
    for block in body:
        if block[0] == "heading" and block[1] in (2, 3):
            headings.append((block[1], block[2]))

    pages = toc_map or {}
    doc = Document()
    configure_styles(doc)
    configure_page(doc)
    doc.core_properties.title = f"{title} · {subtitle}"
    doc.core_properties.author = "Chen WeiWen；廖世豪"
    doc.core_properties.subject = "人工智能课程综合项目 实验报告（定稿）"
    doc.core_properties.keywords = "推荐系统; 内容审核; 大模型; 可解释性; 可复现"
    doc.core_properties.comments = "C43 定稿；源文件 report/report.md，由 scripts/export_final_report.py 生成"

    add_cover(doc, title, subtitle, meta_items, note)
    doc.add_page_break()
    add_toc(doc, headings, pages)
    doc.add_page_break()

    table_num = None
    tables = 0
    figures = 0
    for block in body:
        kind = block[0]
        if kind == "heading":
            level, txt = block[1], block[2]
            if level == 2:
                p = doc.add_paragraph(style="Heading 1")
                p.paragraph_format.space_before = Pt(16)
                p.paragraph_format.space_after = Pt(7)
                p.paragraph_format.keep_with_next = True
                set_run(p.add_run(txt), size=15, bold=True, color=BLUE)
                bottom_border(p, color="C9D4E3", size=4, space=3)
            elif level == 3:
                p = doc.add_paragraph(style="Heading 2")
                p.paragraph_format.space_before = Pt(11)
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.keep_with_next = True
                set_run(p.add_run(txt), size=12, bold=True, color=DARK)
            continue
        if kind == "p":
            txt = block[1]
            caption = re.match(r"^\*\*(表\s*(\d+)：.*?)\*\*$", txt)
            if caption:
                table_num = int(caption.group(2))
                add_caption(doc, caption.group(1))
                continue
            italic = re.match(r"^\*(图\s*\d+.*?)\*$", txt, re.DOTALL)
            if italic:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(9)
                p.paragraph_format.line_spacing = 1.2
                add_inline(p, italic.group(1), size=9.2, color=GRAY)
                continue
            add_body_paragraph(doc, txt)
            continue
        if kind == "ul":
            add_list(doc, block[1], numbered=False)
            continue
        if kind == "ol":
            add_list(doc, block[1], numbered=True)
            continue
        if kind == "code":
            add_code_block(doc, block[1])
            continue
        if kind == "quote":
            add_quote(doc, block[1])
            continue
        if kind == "image":
            add_image(doc, block[1], block[2])
            figures += 1
            continue
        if kind == "table":
            tables += 1
            add_table(doc, table_num, block[1], block[2], block[3])
            table_num = None
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.0
            continue

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    return {
        "docx": str(OUT_DOCX.relative_to(ROOT)),
        "headings": len(headings),
        "tables": tables,
        "figures": figures,
        "toc_pages": "loaded" if toc_map else "placeholder",
    }


# ---------------------------------------------------------------------------
# 从 PDF 提取标题物理页码
# ---------------------------------------------------------------------------


def normalize_ws(text):
    return re.sub(r"\s+", "", text)


def parse_headings_from_md():
    blocks = parse_blocks(REPORT_MD.read_text(encoding="utf-8"))
    seen_subtitle = False
    headings = []
    for block in blocks:
        if block[0] != "heading":
            continue
        level, txt = block[1], block[2]
        if level == 1:
            continue
        if level == 2 and not seen_subtitle:
            seen_subtitle = True
            continue
        if level in (2, 3):
            headings.append((level, txt))
    return headings


def extract_pages(pdf_path, out_path):
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("需要 pypdf：pip install -r requirements-report.txt") from exc
    headings = parse_headings_from_md()
    reader = PdfReader(str(pdf_path))
    page_lines = []
    for page in reader.pages:
        content = page.extract_text() or ""
        page_lines.append({normalize_ws(line) for line in content.splitlines() if line.strip()})
    pages = {}
    missing = []
    for _level, text in headings:
        key = normalize_ws(text)
        found = None
        for idx, lines in enumerate(page_lines):
            if key in lines:
                found = idx + 1
                break
        if found is None:
            missing.append(text)
        else:
            pages[text] = found
    if missing:
        raise SystemExit("未在 PDF 中找到这些标题：" + "、".join(missing))
    data = {"source": Path(pdf_path).name, "pages": pages}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"toc pages written: {out_path} ({len(pages)} headings, pdf pages={len(reader.pages)})")
    for text, page in pages.items():
        print(f"  {page:>3}  {text}")


def load_toc_map(path):
    if not path or not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("pages", data)


def main():
    global OUT_DOCX
    parser = argparse.ArgumentParser(description="导出 C43 最终报告 DOCX")
    parser.add_argument("--docx", type=Path, default=OUT_DOCX, help="输出 DOCX 路径")
    parser.add_argument("--toc-map", type=Path, default=None, help="标题→页码 JSON；缺省读 report/toc_pages.json")
    parser.add_argument("--extract-pages", type=Path, default=None, help="从已导出 PDF 提取标题页码")
    parser.add_argument("--out", type=Path, default=DEFAULT_TOC_MAP, help="--extract-pages 的输出 JSON")
    args = parser.parse_args()
    if args.extract_pages:
        extract_pages(args.extract_pages, args.out)
        return
    toc_path = args.toc_map if args.toc_map is not None else DEFAULT_TOC_MAP
    toc_map = load_toc_map(toc_path)
    OUT_DOCX = args.docx
    result = build_docx(toc_map)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
