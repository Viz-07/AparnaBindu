#!/usr/bin/env python3
"""Convert paper/manuscript.md into a self-contained paper/manuscript.tex.

The Markdown manuscript uses a deliberately restricted dialect (headings,
paragraphs, *italic* / **bold**, `code`, pipe tables, numbered lists, images
followed by a bold caption paragraph, and bold caption paragraphs preceding
tables).  This converter handles exactly that dialect and escapes all
non-ASCII characters into LaTeX macros so the output compiles with pdflatex.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "paper" / "manuscript.md"
TEX_PATH = ROOT / "paper" / "manuscript.tex"

# ---------------------------------------------------------------------------
# Inline conversion
# ---------------------------------------------------------------------------

CODE_RE = re.compile(r"`([^`]+)`")


def escape_latex(text: str) -> str:
    mapping = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
        "|": r"\textbar{}",
    }
    return "".join(mapping.get(ch, ch) for ch in text)


SUPERSCRIPT_MAP = {
    "⁻": "-",
    "⁺": "+",
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
}
SUP_RE = re.compile("[" + "".join(SUPERSCRIPT_MAP) + "]+")


UNICODE_MAP = {
    "±": r"$\pm$",
    "−": r"$-$",
    "–": r"--",
    "—": r"---",
    "’": "'",
    "“": r"``",
    "”": r"''",
    "×": r"$\times$",
    "→": r"$\rightarrow$",
    "Δ": r"$\Delta$",
    "≥": r"$\geq$",
    "≤": r"$\leq$",
    "≈": r"$\approx$",
    "°": r"$^{\circ}$",
    "ü": r'\"u',
    "ö": r'\"o',
    "é": r"\'e",
    "…": r"\ldots{}",
}


def convert_unicode(text: str) -> str:
    def sup(match: re.Match[str]) -> str:
        run = match.group(0)
        return "$^{" + "".join(SUPERSCRIPT_MAP[c] for c in run) + "}$"

    text = SUP_RE.sub(sup, text)
    for src, dst in UNICODE_MAP.items():
        text = text.replace(src, dst)
    return text


def inline(text: str) -> str:
    """Convert one inline Markdown string to LaTeX (no surrounding $)."""
    codes: list[str] = []

    def protect_code(match: re.Match[str]) -> str:
        codes.append(r"\texttt{" + escape_latex(match.group(1)) + "}")
        return f"\x00{len(codes) - 1}\x00"

    text = CODE_RE.sub(protect_code, text)
    text = escape_latex(text)
    text = convert_unicode(text)
    # explicit Markdown hard line break (two trailing spaces)
    text = text.replace("\x01", r"\\")
    # bold then italic (no nested emphasis is used in the manuscript)
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"\*([^*\n]+?)\*", r"\\emph{\1}", text)
    # keep "2.64 x 10^-7" style p-values on one line
    text = re.sub(
        r"(\d+(?:\.\d+)?) \$\\times\$ (10\$\^\{[^{}]+\}\$)",
        r"\\mbox{\1 $\\times$ \2}",
        text,
    )
    for idx, code in enumerate(codes):
        text = text.replace(f"\x00{idx}\x00", code)
    return text


# ---------------------------------------------------------------------------
# Block parsing
# ---------------------------------------------------------------------------


def split_table_row(line: str) -> list[str]:
    cells = line.strip().strip("|").split("|")
    return [c.strip() for c in cells]


def is_table_separator(line: str) -> bool:
    cells = split_table_row(line)
    return all(re.fullmatch(r":?-{2,}:?", c) for c in cells)


def parse_table(lines: list[str]) -> tuple[list[str], list[str], list[list[str]]]:
    header = split_table_row(lines[0])
    sep = split_table_row(lines[1])
    aligns = []
    for token in sep:
        if token.startswith(":") and token.endswith(":"):
            aligns.append("c")
        elif token.endswith(":"):
            aligns.append("r")
        else:
            aligns.append("l")
    rows = [split_table_row(line) for line in lines[2:]]
    return header, aligns, rows


def parse_blocks(lines: list[str]) -> list[dict]:
    blocks: list[dict] = []
    i = 0
    n = len(lines)

    def skip_blank(j: int) -> int:
        while j < n and lines[j].strip() == "":
            j += 1
        return j

    while i < n:
        raw = lines[i]
        line = raw.strip()
        if not line:
            i += 1
            continue
        if re.fullmatch(r"-{3,}|\*{3,}", line):
            i += 1
            continue

        heading = re.match(r"^(#{1,3})\s+(.*)$", line)
        if heading:
            blocks.append(
                {"kind": "heading", "level": len(heading.group(1)), "text": heading.group(2).strip()}
            )
            i += 1
            continue

        image = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", line)
        if image:
            j = skip_blank(i + 1)
            caption_lines: list[str] = []
            while j < n and lines[j].strip() != "":
                caption_lines.append(lines[j].strip())
                j += 1
            caption = " ".join(caption_lines) if caption_lines else ""
            blocks.append(
                {"kind": "image", "path": image.group(2).strip(), "caption": caption}
            )
            i = j
            continue

        if line.startswith("|") and i + 1 < n and is_table_separator(lines[i + 1]):
            table_lines: list[str] = []
            j = i
            while j < n and lines[j].strip().startswith("|"):
                table_lines.append(lines[j].strip())
                j += 1
            header, aligns, rows = parse_table(table_lines)
            blocks.append(
                {"kind": "table", "caption": None, "header": header, "aligns": aligns, "rows": rows}
            )
            i = j
            continue

        list_match = re.match(r"^(?:(\d+)\.|([-*]))\s+(.*)$", line)
        if list_match:
            ordered = list_match.group(1) is not None
            items: list[str] = []
            j = i
            while j < n:
                current = lines[j].strip()
                if current == "":
                    # A blank line terminates the list unless the next nonblank
                    # line starts another item of the same kind.
                    k = skip_blank(j)
                    if k < n and re.match(r"^(?:(\d+)\.|([-*]))\s+", lines[k].strip()):
                        j = k
                        continue
                    break
                marker = re.match(r"^(?:(\d+)\.|([-*]))\s+(.*)$", current)
                if marker and (
                    (ordered and marker.group(1) is not None)
                    or (not ordered and marker.group(2) is not None)
                ):
                    items.append(marker.group(3).strip())
                    j += 1
                else:
                    if items:
                        items[-1] = items[-1] + " " + current
                    j += 1
            blocks.append({"kind": "list", "ordered": ordered, "items": items})
            i = j
            continue

        # Paragraph: collect consecutive nonblank non-block lines.
        para_lines: list[str] = []
        j = i
        while j < n:
            current = lines[j]
            stripped = current.strip()
            if stripped == "":
                break
            if para_lines and (
                stripped.startswith("#")
                or stripped.startswith("|")
                or stripped.startswith("![")
                or re.fullmatch(r"-{3,}|\*{3,}", stripped)
                or re.match(r"^(?:(\d+)\.|([-*]))\s+", stripped)
            ):
                break
            para_lines.append(current)
            j += 1
        joined_parts: list[str] = []
        for idx, part in enumerate(para_lines):
            trailing_break = part.endswith("  ")
            text = part.strip()
            if trailing_break and idx < len(para_lines) - 1:
                joined_parts.append(text + "\x01")
            else:
                joined_parts.append(text)
        paragraph = "\n".join(joined_parts)
        raw_flat = " ".join(p.strip() for p in para_lines).strip()

        # Table caption paragraph immediately before a pipe table.
        if raw_flat.startswith("**Table ") or raw_flat.startswith("**Table A"):
            k = skip_blank(j)
            if k < n and lines[k].strip().startswith("|") and k + 1 < n and is_table_separator(lines[k + 1]):
                table_lines = []
                m = k
                while m < n and lines[m].strip().startswith("|"):
                    table_lines.append(lines[m].strip())
                    m += 1
                header, aligns, rows = parse_table(table_lines)
                blocks.append(
                    {
                        "kind": "table",
                        "caption": raw_flat,
                        "header": header,
                        "aligns": aligns,
                        "rows": rows,
                    }
                )
                i = m
                continue

        blocks.append({"kind": "paragraph", "text": paragraph})
        i = j
    return blocks


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

TABLE_STYLE: dict[str, dict[str, str | None]] = {
    # table number -> column spec override, font size, tabcolsep
    "1": {"spec": None, "font": r"\small", "colsep": None},
    "2": {
        "spec": (
            r">{\raggedright\arraybackslash}p{2.95cm} "
            r">{\raggedright\arraybackslash}p{2.40cm} "
            r">{\raggedright\arraybackslash}p{6.40cm} "
            r">{\raggedright\arraybackslash}p{0.70cm} "
            r">{\raggedright\arraybackslash}p{1.45cm}"
        ),
        "font": r"\footnotesize",
        "colsep": "3pt",
    },
    "3": {"spec": None, "font": r"\small", "colsep": "3pt"},
    "4": {
        "spec": (
            r">{\raggedright\arraybackslash}p{2.7cm} "
            r">{\raggedright\arraybackslash}p{3.1cm} "
            r">{\raggedright\arraybackslash}p{1.8cm} "
            r">{\raggedright\arraybackslash}p{1.5cm} "
            r">{\raggedright\arraybackslash}p{3.1cm} "
            r">{\raggedright\arraybackslash}p{1.8cm} "
            r">{\raggedright\arraybackslash}p{1.5cm}"
        ),
        "font": r"\scriptsize",
        "colsep": "3pt",
    },
    "5": {"spec": None, "font": r"\small", "colsep": "3pt"},
    "6": {"spec": None, "font": r"\footnotesize", "colsep": "3pt"},
    "7": {
        "spec": (
            r">{\raggedright\arraybackslash}p{3.1cm} "
            r">{\raggedright\arraybackslash}p{2.8cm} "
            r">{\raggedright\arraybackslash}p{5.0cm} "
            r">{\raggedright\arraybackslash}p{4.6cm}"
        ),
        "font": r"\footnotesize",
        "colsep": "3pt",
    },
    "A1": {"spec": None, "font": r"\small", "colsep": "3pt"},
    "A2": {"spec": None, "font": r"\footnotesize", "colsep": "3pt"},
    "A3": {"spec": None, "font": r"\footnotesize", "colsep": "3pt"},
}


def render_table(block: dict) -> str:
    caption_raw = block.get("caption") or ""
    number_match = re.search(r"\*\*Table\s+(A?\d+)\.", caption_raw)
    number = number_match.group(1) if number_match else None
    style = TABLE_STYLE.get(number or "", {"spec": None, "font": r"\small", "colsep": None})
    custom_spec = style["spec"]
    font_cmd = style["font"]
    colsep = style["colsep"]
    aligns = block["aligns"]
    spec = custom_spec or "".join(aligns)
    header = block["header"]
    rows = block["rows"]

    out: list[str] = []
    placement = "[H]"
    out.append(r"\begin{table}" + placement)
    out.append(r"\centering")
    if caption_raw:
        out.append(r"\begin{minipage}{\linewidth}")
        out.append(r"\small " + inline(caption_raw))
        out.append(r"\end{minipage}")
        out.append(r"\par\vspace{0.35em}")
    out.append(f"{{{font_cmd}")
    if colsep:
        out.append(f"\\setlength{{\\tabcolsep}}{{{colsep}}}")
    out.append(r"\begin{adjustbox}{max width=0.99\linewidth,center}")
    out.append(r"\begin{tabular}{" + spec + "}")
    out.append(r"\toprule")
    header_cells = []
    for cell in header:
        converted = inline(cell)
        header_cells.append(r"\textbf{" + converted + "}")
    out.append(" & ".join(header_cells) + r" \\")
    out.append(r"\midrule")
    for row in rows:
        cells = [inline(cell) for cell in row]
        out.append(" & ".join(cells) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    out.append(r"\end{adjustbox}")
    out.append("}")
    out.append(r"\par")
    out.append(r"\end{table}")
    return "\n".join(out)


def render_image(block: dict, first_figure_fix: bool = False) -> str:
    out: list[str] = [r"\begin{figure}[H]", r"\centering"]
    out.append(
        r"\includegraphics[width=\linewidth,height=0.78\textheight,keepaspectratio]{"
        + block["path"]
        + "}"
    )
    caption = block.get("caption", "")
    if caption:
        out.append(r"\par\vspace{0.45em}")
        out.append(r"\begin{minipage}{\linewidth}")
        out.append(r"\small " + inline(caption))
        out.append(r"\end{minipage}")
    out.append(r"\end{figure}")
    return "\n".join(out)


def render_list(block: dict) -> str:
    env = "enumerate" if block["ordered"] else "itemize"
    out = [f"\\begin{{{env}}}", r"\setlength{\itemsep}{0.35em}"]
    for item in block["items"]:
        out.append(r"\item " + inline(item))
    out.append(f"\\end{{{env}}}")
    return "\n".join(out)


def render_document(blocks: list[dict]) -> str:
    # Locate title (first level-1 heading), metadata paragraphs before Abstract,
    # and the remaining body blocks.
    title_text = ""
    meta_blocks: list[dict] = []
    body_start = 0
    for idx, block in enumerate(blocks):
        if block["kind"] == "heading" and block["level"] == 1 and not title_text:
            title_text = block["text"]
            body_start = idx + 1
            break
    for idx in range(body_start, len(blocks)):
        block = blocks[idx]
        if block["kind"] == "heading":
            body_start = idx
            break
        meta_blocks.append(block)
    else:
        body_start = len(blocks)

    lines: list[str] = []
    lines.append(r"\documentclass[11pt,a4paper]{article}")
    lines.append(r"\usepackage[T1]{fontenc}")
    lines.append(r"\usepackage[utf8]{inputenc}")
    lines.append(r"\usepackage{lmodern}")
    lines.append(r"\usepackage[margin=2.1cm]{geometry}")
    lines.append(r"\usepackage{microtype}")
    lines.append(r"\usepackage{amsmath,amssymb}")
    lines.append(r"\usepackage{graphicx}")
    lines.append(r"\usepackage{booktabs}")
    lines.append(r"\usepackage{array}")
    lines.append(r"\usepackage{adjustbox}")
    lines.append(r"\usepackage{float}")
    lines.append(r"\usepackage{xcolor}")
    lines.append(
        r"\usepackage[colorlinks=true,linkcolor=blue!45!black,citecolor=blue!45!black,urlcolor=blue!45!black]{hyperref}"
    )
    lines.append(r"\setlength{\parindent}{0pt}")
    lines.append(r"\setlength{\parskip}{0.55em}")
    lines.append(r"\renewcommand{\arraystretch}{1.12}")
    lines.append(r"\setlength{\emergencystretch}{2em}")
    lines.append(r"\hypersetup{pdftitle={" + inline(title_text).replace(r"\textbackslash{}", "") + r"}}")
    lines.append(r"\begin{document}")
    lines.append(r"\sloppy")
    lines.append(r"\begin{center}")
    lines.append(r"{\LARGE\bfseries " + inline(title_text) + r"\par}")
    if meta_blocks:
        lines.append(r"\vspace{1.0em}")
        for block in meta_blocks:
            text = block.get("text", "")
            if text.startswith("*Manuscript draft"):
                lines.append(r"{\footnotesize\itshape " + inline(text) + r"\par}")
            else:
                lines.append(r"{\small " + inline(text) + r"\par}")
            lines.append(r"\vspace{0.2em}")
    lines.append(r"\end{center}")
    lines.append(r"\vspace{0.4em}")

    in_references = False
    for block in blocks[body_start:]:
        kind = block["kind"]
        if kind == "heading":
            level = block["level"]
            text = block["text"]
            if level == 2:
                in_references = text.strip().lower() == "references"
                lines.append(r"\vspace{0.7em}")
                lines.append(r"\section*{" + inline(text) + "}")
                lines.append(r"\vspace{0.15em}")
            else:
                lines.append(r"\subsection*{" + inline(text) + "}")
            continue
        if kind == "paragraph":
            text = inline(block["text"])
            if in_references:
                lines.append(r"\noindent\hangindent=1.35em\hangafter=1 " + text + r"\par")
            else:
                lines.append(text + r"\par")
            continue
        if kind == "list":
            lines.append(render_list(block))
            continue
        if kind == "image":
            lines.append(render_image(block))
            continue
        if kind == "table":
            lines.append(render_table(block))
            continue
        raise ValueError(f"Unknown block kind: {kind}")

    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"


def main() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    lines = md.splitlines()
    blocks = parse_blocks(lines)
    tex = render_document(blocks)
    try:
        tex.encode("ascii")
    except UnicodeEncodeError as exc:  # pragma: no cover - diagnostic aid
        bad = sorted({ch for ch in tex if ord(ch) > 127})
        raise SystemExit(f"Non-ASCII characters remain in generated TeX: {bad!r} ({exc})")
    TEX_PATH.write_text(tex, encoding="ascii")
    n_tables = sum(1 for b in blocks if b["kind"] == "table")
    n_images = sum(1 for b in blocks if b["kind"] == "image")
    print(f"wrote {TEX_PATH.relative_to(ROOT)} ({len(tex)} chars; {n_tables} tables, {n_images} figures)")


if __name__ == "__main__":
    main()
