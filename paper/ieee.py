"""Small helpers for writing IEEE-conference-style papers with python-docx.

The paper builders in this folder share them: US Letter, Times New Roman, a one-column title block
and a two-column body, roman-numbered small-caps headings, 8 pt tables with top and bottom rules,
and PDF export through LibreOffice.
"""

import os
import subprocess
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FONT = "Times New Roman"
CENTER, JUSTIFY, LEFT = WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.LEFT
MINUS = "−"
COL_W = 3.5       # column width, inches
FULL_W = 7.25     # text width, inches


# ---------------------------------------------------------------- number formatting
def _round(x, d):
    """Round half away from zero, so -0.3215 shows as -32.2% everywhere."""
    q = Decimal(1).scaleb(-d)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def pct(x, d=0, sign=False):
    v = _round(100 * x, d) or 0.0
    s = f"{v:+.{d}f}%" if sign else f"{v:.{d}f}%"
    return s.replace("-", MINUS)


def num(x, d=2, sign=False):
    v = _round(x, d) or 0.0          # no "-0.00"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("-", MINUS)


# ---------------------------------------------------------------- document
class Paper:
    def __init__(self, break_before=()):
        self.doc = Document()
        self.break_before = set(break_before)
        self.tables = []      # (start of caption, text of the last row's first cell), for layout()
        normal = self.doc.styles["Normal"]
        normal.font.name = FONT
        normal.font.size = Pt(10)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = normal.paragraph_format
        pf.space_after = pf.space_before = Pt(0)
        pf.line_spacing = 1.0
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(0.75)
        sec.left_margin = sec.right_margin = Inches(0.625)
        self._cols(sec, 1)
        self.fig_no = 0
        self.tab_no = 0

    # sections ------------------------------------------------------------
    @staticmethod
    def _cols(section, n, space=0.25):
        cols = section._sectPr.find(qn("w:cols"))
        if cols is None:
            cols = OxmlElement("w:cols")
            section._sectPr.append(cols)
        cols.set(qn("w:num"), str(n))
        cols.set(qn("w:space"), str(int(space * 1440)))

    def columns(self, n):
        """Start a continuous section with n columns."""
        self._cols(self.doc.add_section(WD_SECTION.CONTINUOUS), n)

    # text ------------------------------------------------------------------
    def para(self, align=JUSTIFY, indent=True, before=0, after=0):
        p = self.doc.add_paragraph()
        p.alignment = align
        pf = p.paragraph_format
        pf.first_line_indent = Pt(10) if indent else None
        pf.space_before, pf.space_after = Pt(before), Pt(after)
        return p

    @staticmethod
    def run(p, text, size=10, bold=False, italic=False, caps=False):
        r = p.add_run(text)
        r.font.name = FONT
        r.font.size, r.font.bold, r.font.italic, r.font.small_caps = Pt(size), bold, italic, caps
        return r

    def text(self, *parts, size=10, indent=True, align=JUSTIFY, after=0):
        """Body paragraph. Parts are str, or (str, flags) with flags drawn from 'b' and 'i'."""
        p = self.para(align=align, indent=indent, after=after)
        for part in parts:
            if isinstance(part, tuple):
                self.run(p, part[0], size, bold="b" in part[1], italic="i" in part[1])
            else:
                self.run(p, part, size)
        return p

    def bullets(self, items, size=10):
        for item in items:
            parts = item if isinstance(item, list) else [item]
            p = self.para(align=LEFT, indent=False)
            p.paragraph_format.left_indent = Inches(0.18)
            p.paragraph_format.first_line_indent = Inches(-0.12)
            self.run(p, "• ", size)
            for part in parts:
                if isinstance(part, tuple):
                    self.run(p, part[0], size, bold="b" in part[1], italic="i" in part[1])
                else:
                    self.run(p, part, size)

    def heading(self, text):
        p = self.para(align=CENTER, indent=False, before=6, after=3)
        self.run(p, text, 10, caps=True)
        p.paragraph_format.keep_with_next = True

    def subheading(self, text):
        p = self.para(align=LEFT, indent=False, before=4, after=1)
        self.run(p, text, 10, italic=True)
        p.paragraph_format.keep_with_next = True

    def title_block(self, title, kicker, authors, affiliation, size=22):
        if kicker:
            p = self.para(align=CENTER, indent=False, after=2)
            self.run(p, kicker, 10, caps=True)
        p = self.para(align=CENTER, indent=False, after=6)
        self.run(p, title, size)
        p = self.para(align=CENTER, indent=False)
        self.run(p, authors, 11)
        p = self.para(align=CENTER, indent=False, after=10)
        self.run(p, affiliation, 10, italic=True)

    def abstract(self, text, keywords=None):
        p = self.para(after=3)
        self.run(p, "Abstract", 9, bold=True, italic=True)
        self.run(p, "—" + text, 9, bold=True)
        if keywords:
            p = self.para(after=3)
            self.run(p, "Index Terms", 9, bold=True, italic=True)
            self.run(p, "—" + keywords, 9, bold=True)

    # floats ----------------------------------------------------------------
    def figure(self, path, caption, width=COL_W):
        self.fig_no += 1
        p = self.para(align=CENTER, indent=False, before=4)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(width))
        p = self.para(align=JUSTIFY, indent=False, after=5)
        self.run(p, f"Fig. {self.fig_no}. ", 8)
        self.run(p, caption, 8)
        return self.fig_no

    def table(self, caption, rows, widths, align=None, bold_rows=(), size=8, numbered=True):
        """IEEE table: roman-numbered small-caps caption above, rules at top, under header and bottom.

        A row whose cells after the first are all empty becomes a group label spanning the full width.
        LibreOffice ignores "keep with next" inside tables, so a table that would straddle a column
        break is moved instead: list its number in self.break_before and a column break is put first
        (see layout() below).
        """
        self.tab_no += 1
        roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"][self.tab_no - 1]
        if self.tab_no in self.break_before:
            self.doc.add_paragraph().add_run().add_break(WD_BREAK.COLUMN)
        if numbered:
            p = self.para(align=CENTER, indent=False, before=5)
            p.paragraph_format.keep_with_next = True
            self.run(p, f"Table {roman}", 8, caps=True)
        p = self.para(align=CENTER, indent=False, after=2)
        p.paragraph_format.keep_with_next = True
        self.run(p, caption, 8, caps=True)
        t = self.doc.add_table(rows=len(rows), cols=len(widths))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w * 1440)))
        align = align or ["l"] + ["c"] * (len(widths) - 1)
        for i, row in enumerate(rows):
            t.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            group = i > 0 and all(v == "" for v in row[1:])
            for j in range(len(widths)):
                t.cell(i, j).width = Inches(widths[j])
            if group:
                cells = [(t.cell(i, 0).merge(t.cell(i, len(widths) - 1)), row[0], "l")]
            else:
                cells = [(t.cell(i, j), val, align[j]) for j, val in enumerate(row)]
            for c, val, al in cells:
                cp = c.paragraphs[0]
                cp.paragraph_format.keep_with_next = i < len(rows) - 1
                cp.alignment = {"l": LEFT, "c": CENTER, "r": WD_ALIGN_PARAGRAPH.RIGHT}[al]
                if group:
                    cp.paragraph_format.space_before = Pt(2)
                self.run(cp, str(val), size, bold=(i == 0 or i in bold_rows), italic=group)
                edges = {}
                if i == 0:
                    edges.update(top=8, bottom=4)
                if i == len(rows) - 1:
                    edges.update(bottom=8)
                _borders(c, **edges)
        last = str(rows[-1][0])
        self.tables.append((caption[:18], last, sum(str(r[0]) == last for r in rows)))
        self.para(after=4)
        return roman

    def references(self, refs, start_heading=True):
        if start_heading:
            self.heading("References")
        for i, ref in enumerate(refs, 1):
            p = self.para(indent=False)
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            self.run(p, f"[{i}]\t{ref}", 8)

    # output ----------------------------------------------------------------
    def save(self, docx_path):
        docx_path = Path(docx_path)
        self.doc.save(docx_path)
        env = dict(os.environ, FONTCONFIG_FILE=str(ROOT / "presentation" / "assets" / "render-fonts.conf"))
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(docx_path.parent),
                        str(docx_path)], check=True, env=env, capture_output=True)
        return docx_path.with_suffix(".pdf")


def _borders(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        if edge in edges:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(edges[edge]))
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "nil")
        b.append(el)
    tcPr.append(b)


def split_tables(pdf_path, tables):
    """Numbers (1-based) of tables whose caption and last row land in different columns or pages."""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))

    def where(text, after=None):
        for pno, page in enumerate(doc):
            for rect in page.search_for(text):
                key = (pno, 0 if rect.x0 < page.rect.width / 2 else 1, rect.y0)
                if after is None or key > after:
                    return key
        return None

    out = []
    for n, (caption, last, times) in enumerate(tables, 1):
        cap = where(caption)            # search_for is case-insensitive, so small caps match
        end = cap
        for _ in range(times):          # the last row's label may also appear in earlier rows
            end = where(last, after=end) if end else None
        if cap and end and cap[:2] != end[:2]:
            out.append(n)
    return out


def layout(build, out_docx, tries=4):
    """Build, render, move tables that straddle a column break to the next column, and repeat."""
    breaks = set()
    for _ in range(tries):
        paper = build(breaks)
        pdf = paper.save(out_docx)
        bad = set(split_tables(pdf, paper.tables)) - breaks
        if not bad:
            return pdf, sorted(breaks)
        breaks |= bad
    return pdf, sorted(breaks)
