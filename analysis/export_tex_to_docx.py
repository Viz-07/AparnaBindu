"""Convert the three journal LaTeX manuscripts into editable Word (.docx) files.

Outputs:
  paper/submissions/prl/Reading a Kolam Image - PRL.docx
  paper/submissions/sivp/Reading a Kolam Image - SIVP.docx
  paper/submissions/paa/Reading a Kolam Image - PAA.docx
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"

JOBS = [
    (ROOT / "paper" / "submissions" / "prl" / "main.tex",
     ROOT / "paper" / "submissions" / "prl" / "Reading a Kolam Image - PRL.docx",
     "Pattern Recognition Letters"),
    (ROOT / "paper" / "submissions" / "sivp" / "main.tex",
     ROOT / "paper" / "submissions" / "sivp" / "Reading a Kolam Image - SIVP.docx",
     "Signal, Image and Video Processing"),
    (ROOT / "paper" / "submissions" / "paa" / "main.tex",
     ROOT / "paper" / "submissions" / "paa" / "Reading a Kolam Image - PAA.docx",
     "Pattern Analysis and Applications"),
]

# Pre-build citation number map per file
MATH_MAP = [
    (r"\leftrightarrow", "↔"),
    (r"\rightarrow", "→"),
    (r"\leftarrow", "←"),
    (r"\approx", "≈"),
    (r"\times", "×"),
    (r"\cdot", "·"),
    (r"\Delta", "Δ"),
    (r"\alpha", "α"),
    (r"\tau", "τ"),
    (r"\pm", "±"),
    (r"\ge", "≥"),
    (r"\le", "≤"),
    (r"\to", "→"),
    (r"\bar{c}", "c̄"),
    (r"\text{ok}", "ok"),
    (r"\text{err}", "err"),
]


def unescape_common(s: str) -> str:
    """Convert LaTeX spacing/escapes/math to plain Unicode text."""
    s = s.replace("\\ ", " ")
    s = s.replace("\\&", "&").replace("\\%", "%").replace("\\_", "_").replace("\\#", "#")
    s = s.replace("~", " ")
    s = s.replace("\\,", " ").replace("\\;", " ").replace("\\:", " ")
    s = s.replace("---", "—").replace("--", "–")
    s = s.replace("``", "“").replace("''", "”")
    s = s.replace("$-$", "−")
    for k, v in MATH_MAP:
        s = s.replace(k, v)

    def math_repl(m):
        inner = m.group(1)
        inner = inner.replace("{-}", "−")
        inner = re.sub(r"\\text\{([^{}]*)\}", r"\1", inner)
        inner = re.sub(r"_\{([^{}]*)\}", r"\1", inner)
        inner = re.sub(r"\^\{([^{}]*)\}", r"\1", inner)
        inner = re.sub(r"_([A-Za-z0-9])", r"\1", inner)
        inner = inner.replace("{", "").replace("}", "")
        inner = re.sub(r"\\[A-Za-z]+\s*", "", inner)
        if inner.strip() == "-":
            inner = "−"
        return inner

    s = re.sub(r"\$([^$]+)\$", math_repl, s)
    return s


def build_cite_map(tex: str) -> dict[str, int]:
    keys = re.findall(r"\\bibitem\{([^}]+)\}", tex)
    return {k: i + 1 for i, k in enumerate(keys)}


def build_label_map(tex: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    fig_n = 0
    tab_n = 0
    for m in re.finditer(r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", tex, re.S):
        block = m.group(0)
        kind = m.group(1)
        lm = re.search(r"\\label\{([^}]+)\}", block)
        if kind == "figure":
            fig_n += 1
            if lm:
                labels[lm.group(1)] = str(fig_n)
        else:
            tab_n += 1
            if lm:
                labels[lm.group(1)] = str(tab_n)
    return labels


def clean_latex_text(s: str, cite_map: dict[str, int], label_map: dict[str, str]) -> str:
    # Citations & refs
    def repl_cite(m):
        nums = [str(cite_map.get(k.strip(), "?")) for k in m.group(1).split(",")]
        return "[" + ", ".join(nums) + "]"

    s = re.sub(r"\\cite\{([^}]+)\}", repl_cite, s)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_map.get(m.group(1), "?"), s)
    s = re.sub(r"\\url\{([^}]+)\}", r"\1", s)
    s = unescape_common(s)
    s = re.sub(r"\\noindent\s*", "", s)
    s = re.sub(r"\\(?:textbf|emph|textit|texttt|text)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", "", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def add_rich_runs(paragraph, raw: str, cite_map: dict[str, int], label_map: dict[str, str],
                  base_size: float = 10.5, base_italic: bool = False):
    """Add formatted Word runs preserving bold, italic, and monospace spans."""
    # Pre-replace citations, refs, urls, escapes
    def repl_cite(m):
        nums = [str(cite_map.get(k.strip(), "?")) for k in m.group(1).split(",")]
        return "[" + ", ".join(nums) + "]"

    s = re.sub(r"\\cite\{([^}]+)\}", repl_cite, raw)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_map.get(m.group(1), "?"), s)
    s = re.sub(r"\\url\{([^}]+)\}", r"\1", s)
    s = s.replace("\\sep", " · ")
    s = unescape_common(s)
    s = re.sub(r"\\noindent\s*", "", s)

    token_re = re.compile(r"(\\(?:textbf|emph|textit|texttt)\{[^{}]*\})")
    pos = 0
    for m in token_re.finditer(s):
        if m.start() > pos:
            chunk = s[pos:m.start()]
            chunk = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", "", chunk)
            chunk = chunk.replace("{", "").replace("}", "")
            r = paragraph.add_run(chunk)
            r.font.size = Pt(base_size)
            r.font.name = "Calibri"
            r.italic = base_italic
        tok = m.group(1)
        cmd, inner = re.match(r"\\([a-z]+)\{([^{}]*)\}", tok).groups()
        r = paragraph.add_run(inner)
        r.font.size = Pt(base_size - 0.5 if cmd == "texttt" else base_size)
        r.font.name = "Consolas" if cmd == "texttt" else "Calibri"
        r.bold = (cmd == "textbf")
        r.italic = base_italic or (cmd in ("emph", "textit"))
        pos = m.end()
    if pos < len(s):
        chunk = s[pos:]
        chunk = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", "", chunk)
        chunk = chunk.replace("{", "").replace("}", "")
        r = paragraph.add_run(chunk)
        r.font.size = Pt(base_size)
        r.font.name = "Calibri"
        r.italic = base_italic


def add_table_block(doc: Document, block: str, tab_num: int, cite_map, label_map):
    cap_m = re.search(r"\\caption\{(.*?)\}\s*\\label", block, re.S)
    if not cap_m:
        cap_m = re.search(r"\\caption\{(.*?)\}", block, re.S)
    if cap_m:
        cp = doc.add_paragraph()
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(3)
        r0 = cp.add_run(f"Table {tab_num}. ")
        r0.bold = True
        r0.font.size = Pt(9.5)
        r0.font.name = "Calibri"
        add_rich_runs(cp, cap_m.group(1).strip(), cite_map, label_map, base_size=9.5)

    tab_m = re.search(r"\\begin\{tabular\}\{(?:[^{}]|\{[^{}]*\})*\}(.*?)\\end\{tabular\}", block, re.S)
    if not tab_m:
        return
    raw_rows = tab_m.group(1)
    raw_rows = re.sub(r"\\(?:toprule|midrule|bottomrule|hline)", "", raw_rows)
    lines = [ln.strip() for ln in raw_rows.split(r"\\") if ln.strip() and "&" in ln]
    if not lines:
        return
    parsed = [[clean_latex_text(c.strip(), cite_map, label_map) for c in ln.split("&")] for ln in lines]
    ncols = max(len(r) for r in parsed)

    tbl = doc.add_table(rows=len(parsed), cols=ncols)
    tbl.style = "Light Grid Accent 1"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(parsed):
        for ci in range(ncols):
            val = row[ci] if ci < len(row) else ""
            cell = tbl.cell(ri, ci)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            run = p.add_run(val)
            run.font.size = Pt(8.5)
            run.font.name = "Calibri"
            if ri == 0:
                run.bold = True
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure_block(doc: Document, block: str, fig_num: int, cite_map, label_map):
    img_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", block)
    if not img_m:
        return
    img_name = img_m.group(1).strip()
    img_path = FIG_DIR / img_name
    if img_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(img_path), width=Inches(6.2))
    cap_m = re.search(r"\\caption\{(.*?)\}\s*\\label", block, re.S)
    if not cap_m:
        cap_m = re.search(r"\\caption\{(.*?)\}", block, re.S)
    if cap_m:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(8)
        r0 = cp.add_run(f"Figure {fig_num}. ")
        r0.bold = True
        r0.font.size = Pt(9.0)
        r0.font.name = "Calibri"
        add_rich_runs(cp, cap_m.group(1).strip(), cite_map, label_map, base_size=9.0, base_italic=True)


def convert_one(tex_path: Path, out_docx: Path, journal_name: str):
    tex = tex_path.read_text(encoding="utf-8")
    cite_map = build_cite_map(tex)
    label_map = build_label_map(tex)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)

    # Small journal tag
    jt = doc.add_paragraph()
    jt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    jr = jt.add_run(f"Target Journal: {journal_name}")
    jr.font.size = Pt(9)
    jr.italic = True
    jr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # Title
    tm = re.search(r"\\title\{(.*?)\}\s*(?:\\author|\\begin\{document\})", tex, re.S)
    title_str = "Reading a Kolam Image: Structure, Confidence, Cost, and Error Geography in Heritage Image Classification"
    if tm:
        title_str = clean_latex_text(tm.group(1), cite_map, label_map)
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(6)
    tr = tp.add_run(title_str)
    tr.bold = True
    tr.font.size = Pt(15)
    tr.font.name = "Calibri"

    # Authors & affiliation (canonical clean block)
    ap = doc.add_paragraph()
    ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ap.paragraph_format.space_after = Pt(2)
    ar = ap.add_run("Vishal SN* (0009-0002-9102-4122), Omkar Prabhu (0009-0006-8941-8420),\n"
                    "Amruth U (0009-0005-3632-5338), Naren J (0000-0002-0253-5004)")
    ar.font.size = Pt(10)
    ar.font.name = "Calibri"

    af = doc.add_paragraph()
    af.alignment = WD_ALIGN_PARAGRAPH.CENTER
    af.paragraph_format.space_after = Pt(8)
    afr = af.add_run("MS Ramaiah University of Applied Sciences, 4th Phase Peenya, Bengaluru 560058, India\n"
                     "*Corresponding author: vsnnambiar@gmail.com")
    afr.font.size = Pt(9)
    afr.italic = True
    afr.font.name = "Calibri"

    # Abstract
    ab_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if ab_m:
        h = doc.add_heading("Abstract", level=2)
        h.runs[0].font.size = Pt(11)
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        add_rich_runs(p, ab_m.group(1).strip(), cite_map, label_map, base_size=10)

    # Keywords
    kw_m = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", tex, re.S)
    if not kw_m:
        kw_m = re.search(r"\\textbf\{Keywords:\}\s*(.*?)\n", tex)
    if kw_m:
        kp = doc.add_paragraph()
        kp.paragraph_format.space_after = Pt(8)
        r0 = kp.add_run("Keywords: ")
        r0.bold = True
        r0.font.size = Pt(9.5)
        add_rich_runs(kp, kw_m.group(1).strip(), cite_map, label_map, base_size=9.5, base_italic=True)

    # Extract main body starting at first \section
    sec_start = tex.find("\\section")
    body = tex[sec_start:]
    body = re.sub(r"\\end\{document\}.*", "", body, flags=re.S)
    body = body.replace("\\FloatBarrier", "").replace("\\appendix", "")

    # Strip bibliography to render separately at end
    bib_m = re.search(r"\\begin\{thebibliography\}.*?(.*?)\\end\{thebibliography\}", body, re.S)
    bib_raw = bib_m.group(1) if bib_m else ""
    body = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", body, flags=re.S)

    # Walk tokens in order: figures, tables, sections, subsections, enumerate, paragraphs
    pattern = re.compile(
        r"(\\begin\{figure\*?\}.*?\\end\{figure\*?\})"
        r"|(\\begin\{table\*?\}.*?\\end\{table\*?\})"
        r"|(\\section\*?\{[^}]+\})"
        r"|(\\subsection\*?\{[^}]+\})"
        r"|(\\begin\{enumerate\}.*?\\end\{enumerate\})",
        re.S,
    )

    fig_n = 0
    tab_n = 0
    pos = 0

    def emit_prose(chunk: str):
        for para in re.split(r"\n\s*\n", chunk):
            para = para.strip()
            if not para or para.startswith("%"):
                continue
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(5)
            add_rich_runs(p, para, cite_map, label_map, base_size=10)

    for m in pattern.finditer(body):
        if m.start() > pos:
            emit_prose(body[pos:m.start()])
        fig_blk, tab_blk, sec_blk, sub_blk, enum_blk = m.groups()
        if fig_blk:
            fig_n += 1
            add_figure_block(doc, fig_blk, fig_n, cite_map, label_map)
        elif tab_blk:
            tab_n += 1
            add_table_block(doc, tab_blk, tab_n, cite_map, label_map)
        elif sec_blk:
            title = re.search(r"\{([^}]+)\}", sec_blk).group(1)
            doc.add_heading(title, level=1)
        elif sub_blk:
            title = re.search(r"\{([^}]+)\}", sub_blk).group(1)
            doc.add_heading(title, level=2)
        elif enum_blk:
            items = re.split(r"\\item\s+", enum_blk)[1:]
            items[-1] = re.sub(r"\\end\{enumerate\}", "", items[-1])
            for idx, it in enumerate(items, 1):
                p = doc.add_paragraph(style="List Number")
                p.paragraph_format.space_after = Pt(2)
                add_rich_runs(p, it.strip(), cite_map, label_map, base_size=10)
        pos = m.end()
    if pos < len(body):
        emit_prose(body[pos:])

    # References at very end
    if bib_raw:
        doc.add_heading("References", level=1)
        items = re.split(r"\\bibitem\{[^}]+\}\s*", bib_raw)[1:]
        for idx, it in enumerate(items, 1):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.28)
            p.paragraph_format.space_after = Pt(3)
            r0 = p.add_run(f"[{idx}] ")
            r0.bold = True
            r0.font.size = Pt(9.5)
            add_rich_runs(p, it.strip(), cite_map, label_map, base_size=9.5)

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"Saved {out_docx.name} | figs={fig_n} | tabs={tab_n} | size={out_docx.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    for tex_p, out_p, jname in JOBS:
        convert_one(tex_p, out_p, jname)
