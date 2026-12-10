"""Figures and tables of RESULTS.md from ``results/summary.json``.

    python plot.py [RESULTS_DIR]

Writes (vector PDF and PNG at 300 dpi) ``fig1_safe_time``, ``fig2_topk_error``,
``fig3_unsafe_time``, ``fig_memory_safe``, and ``slopes.md`` / ``slopes.tex``.

Conventions: one Okabe-Ito colour per system (both Scallop modes share
Scallop's); exact modes solid with filled markers, approximate (Scallop top-3)
dashed with open markers; the line is the median of 3 repeats of
``load + infer`` and the bars the min-max; the chosen (tuned) option set is
drawn dark, the default, when it differs, lighter and thinner; failures are
markers on the cap line (timeout, out of memory), the real-data anchor a star.
NeuroLang's superseded curve (``superseded_2658dd8/summary.json``, protocol amendment 2),
when present, is drawn thin and dotted, without markers.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from queries import QUERIES  # noqa: E402

COLORS = {"neurolang": "#0072B2", "problog": "#D55E00",
          "scallop-exact": "#009E73", "scallop-topk": "#009E73",
          "provsql": "#CC79A7"}
NAMES = {"neurolang": "NeuroLang (lifted)", "problog": "ProbLog",
         "scallop-exact": "Scallop, exact ($k$ large)",
         "scallop-topk": "Scallop top-3 (approx.)",
         "provsql": "ProvSQL"}
SHORT = {
    "S1": "exists, per disease", "S2": "exists + join", "S3": "shared variable",
    "S4": "union", "S5": "conditional", "S6": "expected count",
    "U1": "unsafe $R(x)S(x,y)T(y)$", "U2": "unsafe $R(d)\\,E(d,g)\\,C(s,g)$",
}
SAFE = ["S1", "S2", "S3", "S4", "S5", "S6"]
SUPERSEDED = "superseded_2658dd8/summary.json"
OLD_LABEL = "NeuroLang at 2658dd8 (superseded)"
CAP = 1800.0
FAIL = {"timeout": ("X", "timeout (30 min)"), "oom": ("v", "out of memory (32 GiB)"),
        "error": ("P", "error"), "mixed": ("X", "mixed")}
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "lines.markersize": 3.2,
})


def style(system, tuned=True):
    approx = system == "scallop-topk"
    return dict(
        color=COLORS[system], marker="o", ls="--" if approx else "-",
        mfc="white" if approx else COLORS[system],
        lw=1.0 if tuned else 0.6, alpha=1.0 if tuned else 0.45, mew=0.7,
    )


def series(summary, system, config, q, key="time"):
    cells = [c for c in summary["cells"] if c["system"] == system
             and c["config"] == config and c["query"] == q
             and isinstance(c["size"], int) and c["tuples"]]
    cells.sort(key=lambda c: c["tuples"])
    ok = [c for c in cells if c["status"] == "ok" and key in c]
    fail = [c for c in cells if c["status"] in FAIL]
    return ok, fail


def configs_of(summary, system, q):
    """(chosen, default) config names of a chain pair: the tuned one is drawn
    dark; the default only when it differs."""
    mine = [c for c in summary["chains"] if c["system"] == system and c["query"] == q]
    chosen = next((c["config"] for c in mine if c["chosen"]), "default")
    names = [c["config"] for c in mine]
    out = [(chosen, True)]
    if "default" in names and chosen != "default":
        out.append(("default", False))
    if system == "provsql":   # amendment 3: d4 forced drawn too (light)
        out += [(n, False) for n in names if n == "method=compilation"
                and n != chosen]
    return [(n, t) for n, t in out if n in names]


def draw_old(ax, old, q, key):
    """NeuroLang's superseded curve: the chosen option set, thin and dotted."""
    config = configs_of(old, "neurolang", q)[0][0]
    ok, _ = series(old, "neurolang", config, q, key)
    if ok:
        ax.plot([c["tuples"] for c in ok],
                [c["time"] if key == "time" else c["max_rss_mb"] for c in ok],
                **OLD_STYLE)


OLD_STYLE = dict(color=COLORS["neurolang"], ls=":", lw=0.9, alpha=0.7, zorder=1)


def draw_panel(ax, summary, q, systems, key="time", cap=CAP, old=None):
    if old is not None and "neurolang" in systems:
        draw_old(ax, old, q, key)
    for system in systems:
        for config, tuned in configs_of(summary, system, q):
            ok, fail = series(summary, system, config, q, key)
            st = style(system, tuned)
            if ok:
                x = np.array([c["tuples"] for c in ok], float)
                if key == "time":
                    y = np.array([c["time"] for c in ok])
                    lo = y - np.array([c["time_min"] for c in ok])
                    hi = np.array([c["time_max"] for c in ok]) - y
                    ax.errorbar(x, y, yerr=[lo, hi], capsize=1.2, elinewidth=0.5,
                                zorder=3 if tuned else 2, **st)
                else:
                    y = np.array([c["max_rss_mb"] for c in ok])
                    ax.plot(x, y, zorder=3 if tuned else 2, **st)
            if tuned:
                for c in fail:
                    m, _ = FAIL[c["status"]]
                    yy = cap if key == "time" else c["max_rss_mb"]
                    jit = c["tuples"] * (1 + 0.12 * systems.index(system))
                    ax.plot([jit], [yy], marker=m, color=COLORS[system],
                            ms=5.5, ls="none", mew=0.6, clip_on=False, zorder=4,
                            mfc="white" if system == "scallop-topk" else COLORS[system])
                    if ok:
                        ax.plot([ok[-1]["tuples"], jit], [y[-1], yy],
                                color=COLORS[system], lw=0.5, ls=":", zorder=1)
                    if key == "time" and c.get("cap2") and c["cap2"]["status"] != "ok":
                        pass
        # real anchor: a star (tuned option set only)
        config = configs_of(summary, system, q)[0][0]
        for c in summary["cells"]:
            if (c["system"] == system and c["config"] == config and c["query"] == q
                    and c["size"] == "real" and c["tuples"]):
                if c["status"] == "ok" and key in c:
                    v = c["time"] if key == "time" else c["max_rss_mb"]
                    ax.plot([c["tuples"]], [v], marker="*", ms=6, ls="none",
                            color=COLORS[system], mec="black", mew=0.3, zorder=5,
                            mfc="white" if system == "scallop-topk" else COLORS[system])
                elif c["status"] in FAIL:
                    m, _ = FAIL[c["status"]]
                    ax.plot([c["tuples"]], [cap if key == "time" else c["max_rss_mb"]],
                            marker=m, ms=5.5, ls="none", color=COLORS[system], mew=0.6)
    if key == "time":
        ax.axhline(cap, color="0.45", lw=0.6, ls=(0, (4, 2)), zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, lw=0.4, which="major")
    ax.set_title(f"{q}: {SHORT[q]}", loc="left", pad=3,
                 color="#9a0000" if QUERIES[q]["kind"] == "unsafe" else "black")


def legend(fig, systems, key="time", y=0.0, ncol=3, old=False):
    h = [Line2D([], [], **style(s)) for s in systems]
    l = [NAMES[s] for s in systems]
    if old:
        h.append(Line2D([], [], **OLD_STYLE))
        l.append(OLD_LABEL)
    if key == "time":
        for m, lab in (("X", "timeout (30 min)"), ("v", "out of memory (32 GiB)")):
            h.append(Line2D([], [], marker=m, ls="none", color="0.25", ms=5.5))
            l.append(lab)
        h.append(Line2D([], [], color="0.45", lw=0.6, ls=(0, (4, 2))))
        l.append("30 min cap")
    else:
        for m, lab in (("X", "timeout"), ("v", "out of memory (32 GiB cap)")):
            h.append(Line2D([], [], marker=m, ls="none", color="0.25", ms=5.5))
            l.append(lab)
    h.append(Line2D([], [], marker="*", ls="none", color="0.25", ms=6.5))
    l.append("real BiomedSQL tables")
    h.append(Line2D([], [], color="0.25", lw=0.6, alpha=0.45, marker="o"))
    l.append("default options (when tuned differs)"
             + ("; ProvSQL: d4 forced" if "provsql" in systems else ""))
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, y), handlelength=2.2, columnspacing=1.2,
               borderaxespad=0.2)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_grid(summary, qs, systems, key, name, out, shape, size, ylabel, ncol=3,
             old=None):
    fig, axes = plt.subplots(*shape, figsize=size, sharex=True, sharey=True,
                             squeeze=False)
    for ax, q in zip(axes.flat, qs):
        draw_panel(ax, summary, q, systems, key, old=old)
    tuples = [c["tuples"] for c in summary["cells"] if c["query"] in qs and c["tuples"]]
    axes.flat[0].set_xlim(min(tuples) / 1.6, max(tuples) * 1.6)
    for ax in axes[-1]:
        ax.set_xlabel("uncertain tuples loaded")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes.flat[len(qs):]:
        ax.set_visible(False)
    fig.tight_layout(rect=(0, 0.13 if ncol == 3 else 0.2, 1, 1), h_pad=0.8, w_pad=0.6)
    drawn = old is not None and any(
        len(series(old, "neurolang", configs_of(old, "neurolang", q)[0][0], q, key)[0]) > 1
        for q in qs)
    legend(fig, systems, key, y=0.0, ncol=ncol, old=drawn)
    save(fig, out, name)


def fig_error(summary, errors, out):
    fig, ax = plt.subplots(figsize=(3.25, 2.5))
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
    marks = "osD^vP*"
    qs = [q for q in SAFE
          if any(e["query"] == q and e.get("median") is not None for e in errors)]
    for i, q in enumerate(qs):
        rows = sorted((e for e in errors if e["query"] == q and isinstance(e["size"], int)
                       and e.get("median") is not None), key=lambda e: e["tuples"])
        x = np.array([e["tuples"] for e in rows], float)
        med = np.array([e["median"] for e in rows])
        mx = np.array([e["max"] for e in rows])
        label = f"{q} {SHORT[q].split('$')[0].strip()}"
        if np.all(med <= 0):
            # median 0 (most answers exact): only the maximum is drawn
            ax.plot(x, mx, color=colors[i % 7], marker=marks[i % 7], ms=3, lw=0.9,
                    ls=":", mfc="white", mew=0.7, label=label + " (max; median 0)")
            continue
        pos = med > 0
        ax.plot(x[pos], med[pos], color=colors[i % 7], marker=marks[i % 7], ms=3, lw=0.9,
                mfc="white", mew=0.7, label=label)
        ax.fill_between(x[mx > 0], np.where(med > 0, med, mx)[mx > 0], mx[mx > 0],
                        color=colors[i % 7], alpha=0.18, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    values = [v for e in errors if e["query"] in qs and isinstance(e["size"], int)
              for v in (e.get("median"), e.get("max")) if v]
    ax.set_ylim(min(values) / 1.5, 1.5)
    ax.set_xlabel("uncertain tuples loaded")
    ax.set_ylabel("relative error of top-3\n(median, band to max)")
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False,
              fontsize=6.5, handlelength=1.8, columnspacing=1.0)
    save(fig, out, "fig2_topk_error")


def slopes_tables(summary, out):
    rows = []
    for c in summary["chains"]:
        if c["query"] not in QUERIES:
            continue
        rows.append(c)
    order = {s: i for i, s in enumerate(NAMES)}
    rows.sort(key=lambda c: (c["query"], order[c["system"]], c["config"] != "default"))

    def fmt(r, tex):
        if r["slope"] is None:
            return "--" if tex else "·"
        pm = "\\pm" if tex else "±"
        se = f" {pm} {r['se']:.2f}" if r["se"] is not None else ""
        s = f"{r['slope']:.2f}{se} ({r['points']})"
        return f"${s}$" if tex else s

    md = ["| Query | System | Options | slope, n ≥ 10³ (points) | slope, n ≥ 10⁵ (points) | wall-time slope, n ≥ 10³ |",
          "|---|---|---|---|---|---|"]
    tex = ["\\begin{tabular}{llllll}", "\\toprule",
           "Query & System & Options & $n\\ge 10^3$ & $n\\ge 10^5$ & wall, $n\\ge 10^3$ \\\\",
           "\\midrule"]
    for c in rows:
        a, b = c["n>=1e3"], c["n>=1e5"]
        wall = "·" if a["slope_wall"] is None else f"{a['slope_wall']:.2f}"
        label = c["config"] + (" (tuned)" if c["chosen"] and c["config"] != "default" else "")
        md.append(f"| {c['query']} | {NAMES[c['system']]} | {label} | {fmt(a, False)} | {fmt(b, False)} | {wall} |")
        tex.append(" & ".join([c["query"], NAMES[c["system"]].replace("$k$", "$k$"),
                               "\\texttt{" + label.replace("_", "\\_") + "}",
                               fmt(a, True), fmt(b, True), wall]) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    Path(out, "slopes.md").write_text("\n".join(md) + "\n")
    Path(out, "slopes.tex").write_text("\n".join(tex) + "\n")


def main(out="results"):
    out = Path(out)
    summary = json.load(open(out / "summary.json"))
    old = json.load(open(out / SUPERSEDED)) if (out / SUPERSEDED).exists() else None
    systems = list(NAMES)
    fig_grid(summary, SAFE, systems, "time", "fig1_safe_time", out, (2, 3), (6.75, 4.5),
             "time, load + infer (s)", old=old)
    fig_grid(summary, ["U1", "U2"], systems, "time", "fig3_unsafe_time", out, (2, 1), (3.25, 4.4),
             "time, load + infer (s)", ncol=2, old=old)
    fig_grid(summary, SAFE, systems, "max_rss_mb", "fig_memory_safe", out, (2, 3), (6.75, 4.5),
             "peak memory (MB)", old=old)
    if (out / "approx_error.json").exists():
        fig_error(summary, json.load(open(out / "approx_error.json")), out)
    slopes_tables(summary, out)


if __name__ == "__main__":
    main(*sys.argv[1:2])
