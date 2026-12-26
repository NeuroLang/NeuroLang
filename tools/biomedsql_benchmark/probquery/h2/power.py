"""Power of the primary comparison, by simulation of the design that was built (items.json). No model call.

    python h2/power.py      # writes power.json

The score of a reading is normal, shifted by d for a wrong program; the sums of a template effect, an error effect and
a language-by-template effect move the shift, and the mean of five readings is scored. d is set, by simulation, to
give the primary statistic of a scenario. The test is the one of the protocol: the 95% interval of
the gap, resampling templates, is above 0.
"""
import json
import sys
from pathlib import Path

import numpy as np

from stats import interval, primary

H = Path(__file__).resolve().parent
LANGS = ("sql", "provsql", "neurolang")
SCENARIOS = [(.60, .60), (.60, .70), (.60, .75), (.60, .80), (.80, .90)]


def simulate(design, d, rng, checkers=2, sd_t=.6, sd_e=.4, sd_lt=.4, sd_item=.5, sd_read=.8, reads=5):
    """design: {lang: (wrong, template, error)} arrays."""
    nt = 1 + max(t.max() for _, t, _ in design.values())
    ne = 1 + max(e.max() for _, _, e in design.values())
    out = {}
    T, E = rng.normal(0, sd_t, nt), rng.normal(0, sd_e, ne)
    for lang, (w, t, e) in design.items():
        LT = rng.normal(0, sd_lt, (2, nt))
        item = rng.normal(0, sd_item, len(w))
        for c in range(checkers):
            shift = np.where(w, d[lang] + T[t] + E[e] + LT[0][t], LT[1][t])
            out[c, lang] = (shift + item + rng.normal(0, sd_read / np.sqrt(reads), len(w)), w, t)
    return out


def calibrate(design, target, rng):
    lo, hi = 0.0, 6.0
    for _ in range(14):
        mid = (lo + hi) / 2
        r = [primary(s[~w], s[w]) for _ in range(200)
             for (c, l), (s, w, t) in simulate(design, dict.fromkeys(LANGS, mid), rng).items() if l == "sql"]
        lo, hi = (mid, hi) if np.mean(r) < target else (lo, mid)
    return (lo + hi) / 2


def main(sims=400, draws=300):
    items = [i for i in json.load(open(H / "items.json")) if i["kind"] in ("right", "planted")]
    ts = sorted({i["template"] for i in items})
    es = sorted({(i["template"], i["error"] or "") for i in items})
    design = {l: tuple(np.array(a) for a in zip(*[(i["kind"] == "planted", ts.index(i["template"]),
                                                  es.index((i["template"], i["error"] or "")))
                                                 for i in items if i["lang"] == l])) for l in LANGS}
    rng = np.random.default_rng(1)
    out = {"templates": len(ts), "items": {l: [int((~w).sum()), int(w.sum())] for l, (w, _, _) in design.items()},
           "sims": sims, "scenarios": []}
    level = {p: calibrate(design, p, rng) for p in sorted({p for s in SCENARIOS for p in s})}
    for a, b in SCENARIOS:
        d = {"sql": level[a], "provsql": level[b], "neurolang": level[b]}
        above, width = 0, []
        for s in range(sims):
            lo, hi = interval(simulate(design, d, rng), draws=draws, seed=s)
            above += lo > 0
            width.append(hi - lo)
        out["scenarios"].append({"sql": a, "probabilistic": b, "power": float(above) / sims,
                                 "mean interval width": float(np.mean(width))})
        print(out["scenarios"][-1], flush=True)
    json.dump(out, open(H / "power.json", "w"), indent=1)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
