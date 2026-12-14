"""Draw the figures of doc/architecture.rst and doc/expression_system.rst.

Each figure is written twice, ``NAME.svg`` and ``NAME-dark.svg``, with the same
geometry and only the colours of the palette changed, since an image cannot be
recoloured by the page's stylesheet. The pages show the pair with the theme's
``only-light`` and ``only-dark`` classes.

Run ``python doc/tools/make_architecture_figures.py``. The drawings are
schematic: the stages are those of ``NeurolangPDL``, not a profile of a run.
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "_static" / "architecture"

PALETTES = {
    "": dict(
        card="#FFFFFF", line="#D3DCEA", ink="#0F1B33", muted="#4A5874",
        accent="#1A63C2", chip="#EFF4FB", chip_ink="#0E7490", arrow="#5F7396",
    ),
    "-dark": dict(
        card="#101A2E", line="#263653", ink="#E8EEF9", muted="#A9B8D0",
        accent="#5AA3F6", chip="#16243F", chip_ink="#4CC3DE", arrow="#8CA0C2",
    ),
}

SANS = '"Inter", "Helvetica Neue", Arial, sans-serif'
MONO = '"SFMono-Regular", Menlo, Consolas, monospace'


def svg(width, height, title, desc, body, p):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="t d">
  <title id="t">{escape(title)}</title>
  <desc id="d">{escape(desc)}</desc>
  <defs>
    <marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M1 1 L9 5 L1 9" fill="none" stroke="{p['arrow']}" stroke-width="1.6"/>
    </marker>
  </defs>
  <style>
    text {{ font-family: {SANS}; fill: {p['ink']}; font-size: 13px; }}
    .lab {{ font-family: {MONO}; font-size: 12px; letter-spacing: .04em; fill: {p['accent']}; }}
    .mono {{ font-family: {MONO}; font-size: 12px; }}
    .chip {{ font-family: {MONO}; font-size: 12px; fill: {p['chip_ink']}; }}
    .mut {{ fill: {p['muted']}; }}
    .card {{ fill: {p['card']}; stroke: {p['line']}; stroke-width: 1.5; }}
    .top {{ stroke: {p['accent']}; stroke-width: 2; }}
    .tag {{ fill: {p['chip']}; }}
    .wire {{ stroke: {p['arrow']}; stroke-width: 1.5; fill: none; marker-end: url(#ah); }}
    .edge {{ stroke: {p['arrow']}; stroke-width: 1.5; fill: none; }}
    .hole {{ fill: none; stroke: {p['accent']}; stroke-width: 1.5; stroke-dasharray: 5 4; }}
  </style>
{body}
</svg>
"""


def lines(x, y, rows, cls="", step=19):
    out = []
    for i, row in enumerate(rows):
        c = f' class="{cls}"' if cls else ""
        out.append(f'  <text x="{x}" y="{y + i * step}"{c}>{escape(row)}</text>')
    return "\n".join(out)


def path_of_a_query(p):
    W, H = 980, 430
    w, h, gap, x0, y0 = 170, 165, 25, 15, 30
    stages = [
        ("PARSE", ["Datalog text or the", "Python syntax become", "expressions"],
         "neurolang"),
        ("REWRITE", ["Walkers check the", "program, keep the rules", "the query needs and",
                     "split it in strata"], "nl_expr, nl_core"),
        ("CHASE", ["Deterministic rules", "run to a fixpoint on", "relational algebra"],
         "nl_core"),
        ("SOLVE", ["The probabilistic", "stratum goes to the", "solvers in this order:"],
         "nl_core"),
        ("CHASE AGAIN", ["Rules over the", "probabilities are", "chased again"],
         "nl_core"),
    ]
    body = []
    for i, (label, rows, pkg) in enumerate(stages):
        x = x0 + i * (w + gap)
        body.append(f'  <rect class="card" x="{x}" y="{y0}" width="{w}" height="{h}" rx="6"/>')
        body.append(f'  <line class="top" x1="{x}" y1="{y0}" x2="{x + w}" y2="{y0}"/>')
        body.append(f'  <text class="lab" x="{x + 12}" y="{y0 + 28}">{label}</text>')
        body.append(lines(x + 12, y0 + 54, rows))
        body.append(f'  <rect class="tag" x="{x + 12}" y="{y0 + h - 34}" width="{w - 24}" height="22" rx="4"/>')
        body.append(f'  <text class="chip" x="{x + 18}" y="{y0 + h - 18}">{pkg}</text>')
        if i < 4:
            ay = y0 + h // 2
            body.append(f'  <path class="wire" d="M{x + w + 3} {ay} H{x + w + gap - 3}"/>')
    # the cascade under SOLVE
    cx = x0 + 3 * (w + gap)
    solvers = ["small dichotomy", "lifted plans", "weighted model counting"]
    top = y0 + h + 30
    for j, name in enumerate(solvers):
        y = top + j * 50
        body.append(f'  <rect class="card" x="{cx - 10}" y="{y}" width="{w + 20}" height="34" rx="6"/>')
        body.append(f'  <text class="mono" x="{cx + w // 2}" y="{y + 21}" text-anchor="middle">{name}</text>')
        if j < 2:
            body.append(f'  <path class="wire" d="M{cx + w // 2} {y + 36} V{y + 48}"/>')
    body.append(f'  <path class="wire" d="M{cx + w // 2} {y0 + h + 2} V{top - 3}"/>')
    body.append(lines(cx, top + 3 * 50 + 6, ["the next takes over on", "UnsupportedSolverError"],
                      cls="mono mut", step=17))
    # the answer under CHASE AGAIN
    ax = x0 + 4 * (w + gap)
    body.append(f'  <path class="wire" d="M{ax + w // 2} {y0 + h + 2} V{top - 3}"/>')
    body.append(f'  <rect class="card" x="{ax}" y="{top}" width="{w}" height="34" rx="6"/>')
    body.append(f'  <text class="mono" x="{ax + w // 2}" y="{top + 21}" text-anchor="middle">the answer</text>')
    return svg(
        W, H, "The path of a query",
        "A query is parsed into expressions, rewritten by walkers, its deterministic rules are "
        "chased, its probabilistic stratum goes to three solvers tried in order, and the rules "
        "over the probabilities are chased again to give the answer.",
        "\n".join(body), p,
    )


def walker(p):
    W, H = 760, 300

    def node(cx, cy, label, wd=120):
        return (f'  <rect class="card" x="{cx - wd // 2}" y="{cy - 16}" width="{wd}" height="32" rx="6"/>\n'
                f'  <text class="mono" x="{cx}" y="{cy + 4}" text-anchor="middle">{label}</text>')

    def edge(x, y1, y2):
        return f'  <path class="edge" d="M{x} {y1 + 16} V{y2 - 16}"/>'

    lx, rx = 170, 590
    body = [
        node(lx, 50, "Negation"), edge(lx, 50, 110),
        node(lx, 110, "Negation"), edge(lx, 110, 170),
        node(lx, 170, "f"), edge(lx, 170, 230),
        node(lx, 230, "a"),
        f'  <rect class="hole" x="{lx - 70}" y="146" width="140" height="106" rx="8"/>',
        f'  <text class="mono" x="{lx + 80}" y="204">... is f(a)</text>',
        f'  <text class="mono mut" x="{(lx + rx) // 2}" y="132" text-anchor="middle">remove_double_negation</text>',
        f'  <path class="wire" d="M{lx + 190} 150 H{rx - 100}"/>',
        node(rx, 110, "f"), edge(rx, 110, 170), node(rx, 170, "a"),
        f'  <text class="lab" x="{lx}" y="285" text-anchor="middle">EXPRESSION</text>',
        f'  <text class="lab" x="{rx}" y="285" text-anchor="middle">REWRITTEN</text>',
    ]
    return svg(
        W, H, "A walker rule rewriting an expression",
        "The pattern Negation(Negation(...)) matches a doubly negated expression, binds the "
        "hole to the subexpression f(a), and the rule returns that subexpression.",
        "\n".join(body), p,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, palette in PALETTES.items():
        (OUT / f"path_of_a_query{suffix}.svg").write_text(path_of_a_query(palette))
        (OUT / f"walker{suffix}.svg").write_text(walker(palette))


if __name__ == "__main__":
    main()
