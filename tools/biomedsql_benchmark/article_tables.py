"""LaTeX (booktabs) versions of the numbered tables of ARTICLE.md.

    python article_tables.py            # writes article_tables/table<N>.tex

A table is a Markdown table preceded by a paragraph starting ``**Table N.**``,
which becomes its caption.  Cells are escaped for LaTeX; code spans become
``\\texttt``; the mathematical symbols used in the tables are mapped to math.
"""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYMBOLS = {
    "−": "$-$", "≥": "$\\geq$", "≤": "$\\leq$", "∃": "$\\exists$", "∨": "$\\vee$",
    "∧": "$\\wedge$", "¬": "$\\neg$", "π": "$\\pi$", "Σ": "$\\Sigma$", "×": "$\\times$",
    "–": "--", "\\|": "$\\mid$", "≈": "$\\approx$",
}


def escape(text):
    out, parts = [], re.split(r"(`[^`]*`)", text)
    for part in parts:
        code = part.startswith("`") and part.endswith("`") and len(part) > 1
        body = part[1:-1] if code else part
        body = body.replace("\\|", "\0")
        for c in "&%$#_{}":
            body = body.replace(c, "\\" + c)
        body = body.replace("~", "\\textasciitilde{}").replace("^", "\\textasciicircum{}")
        body = body.replace("\0", "\\|")
        for k, v in SYMBOLS.items():
            body = body.replace(k, v)
        body = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", body)
        out.append("\\texttt{" + body + "}" if code else body)
    return "".join(out)


def tables(markdown):
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"\*\*Table (\d+)\.\*\* (.*)", lines[i])
        if not m:
            i += 1
            continue
        number, caption = m.group(1), [m.group(2)]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith("|"):
            caption.append(lines[i].strip())
            i += 1
        while i < len(lines) and not lines[i].startswith("|"):
            i += 1
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip())[1:-1]]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                rows.append(cells)
            i += 1
        yield number, " ".join(caption), rows


def main():
    out = HERE / "article_tables"
    out.mkdir(exist_ok=True)
    for number, caption, rows in tables((HERE / "ARTICLE.md").read_text()):
        ncol = len(rows[0])
        tex = ["\\begin{table}[t]", "\\centering", "\\small",
               f"\\caption{{{escape(caption)}}}", f"\\label{{tab:{number}}}",
               "\\begin{tabular}{" + "l" * ncol + "}", "\\toprule",
               " & ".join(escape(c) for c in rows[0]) + " \\\\", "\\midrule"]
        tex += [" & ".join(escape(c) for c in r + [""] * (ncol - len(r))) + " \\\\"
                for r in rows[1:]]
        tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (out / f"table{number}.tex").write_text("\n".join(tex) + "\n")
        print(f"table{number}.tex", len(rows) - 1, "rows")


if __name__ == "__main__":
    main()
