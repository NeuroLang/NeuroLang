"""Figures of RESULTS.md from ``results/summary.json``.

    python plot.py [RESULTS_DIR]

``scaling_time.{png,pdf}``: one panel per query, ``load + infer`` against the
uncertain tuples the query loads, log-log, one line per system.  A run that
timed out, ran out of memory or failed is drawn at the top of the panel (the
30 min limit) with its marker; larger sizes were not run.  ``scaling_memory``:
the same with the peak resident set.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from queries import QUERIES  # noqa: E402

COLORS = {"neurolang": "#0072B2", "problog": "#D55E00",
          "scallop-exact": "#009E73", "scallop-topk": "#009E73"}
LABELS = {"neurolang": "NeuroLang (lifted)", "problog": "ProbLog (SDD)",
          "scallop-exact": "Scallop top-k proofs, k = $10^9$ (exact)",
          "scallop-topk": "Scallop top-k proofs, k = 3 (approximate)"}
STYLE = {"scallop-topk": dict(ls=(0, (3, 2)), mfc="white")}
FAIL = {"timeout": ("X", "timeout"), "oom": ("v", "out of memory"),
        "error": ("P", "error")}
LIMIT = 1800.0
SHORT = {
    "S1": "exists, by disease", "S2": "exists + join", "S3": "shared variable",
    "S4": "union", "S5": "conditional", "S6": "expected count",
    "U1": "unsafe R(x)S(x,y)T(y)", "U2": "unsafe R(d)te(d,g)C(s,g)",
}
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def panels(summary, key, ylabel, fname, out, limit=None):
    cells = summary["cells"]
    slopes = {(s["system"], s["query"]): s for s in summary["slopes"]}
    qs = list(QUERIES)
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.4), sharex=False)
    for ax, q in zip(axes.flat, qs):
        for system in COLORS:
            pts = sorted(
                (c["tuples"], c[key]) for c in cells
                if c["system"] == system and c["query"] == q
                and c["status"] == "ok" and key in c
            )
            style = STYLE.get(system, {})
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, color=COLORS[system], marker="o", ms=3, lw=1,
                        mfc=style.get("mfc", COLORS[system]),
                        ls=style.get("ls", "-"), label=LABELS[system])
            fails = [c for c in cells if c["system"] == system and c["query"] == q
                     and c["status"] in FAIL]
            for c in fails:
                m, _ = FAIL[c["status"]]
                ytop = limit if limit else c.get("max_rss_mb", 32768)
                ax.plot([c["tuples"]], [ytop], marker=m, color=COLORS[system],
                        ms=6, ls="none", mfc=style.get("mfc", COLORS[system]),
                        clip_on=False)
                if pts:
                    ax.plot([pts[-1][0], c["tuples"]], [pts[-1][1], ytop],
                            color=COLORS[system], lw=0.6, ls=":")
        if limit:
            ax.axhline(limit, color="0.5", lw=0.6, ls="--")
        xs = [c["tuples"] for c in cells if c["query"] == q and c["tuples"]]
        ax.set_xlim(min(xs) * 0.6, max(xs) * 1.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{q}: {SHORT[q]}", loc="left", fontsize=6.5,
                     color="#b00000" if QUERIES[q]["kind"] == "unsafe" else "black")
        ax.grid(alpha=0.25, lw=0.4)
        txt = []
        short = {"neurolang": "NL", "problog": "PL", "scallop-exact": "SE",
                 "scallop-topk": "ST"}
        for system in COLORS:
            sl = slopes.get((system, q), {})
            if key == "time" and sl.get("slope") is not None:
                tail = sl.get("slope_tail")
                txt.append(f"{short[system]} {sl['slope']:.2f}"
                           + (f" / {tail:.2f}" if tail is not None else ""))
        if txt:
            ax.text(0.97, 0.03, "\n".join(txt), transform=ax.transAxes,
                    va="bottom", ha="right", fontsize=5.5, family="monospace")
    note = ("slopes: sizes n >= 1000 / three largest; markers on the dashed 30 min line: "
            "X timeout, v out of memory" if limit else
            "peak resident set; markers: X timeout, v out of memory (at the memory the run reached)")
    fig.text(0.5, 0.075, note, ha="center", fontsize=6)
    for ax in axes[1]:
        ax.set_xlabel("uncertain tuples loaded")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    h, l = axes[0, 0].get_legend_handles_labels()
    seen = dict(zip(l, h))
    for ax in axes.flat:
        h, l = ax.get_legend_handles_labels()
        seen.update(dict(zip(l, h)))
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{fname}.{ext}", bbox_inches="tight")
    plt.close(fig)


def main(out="results"):
    out = Path(out)
    summary = json.load(open(out / "summary.json"))
    panels(summary, "time", "time, load + infer (s)", "scaling_time", out, LIMIT)
    panels(summary, "max_rss_mb", "peak memory (MB)", "scaling_memory", out)


if __name__ == "__main__":
    main(*sys.argv[1:2])
