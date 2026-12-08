"""Markdown tables of RESULTS.md from results/summary.json and approx_error.json.

    python report_tables.py RESULTS_DIR > RESULTS_DIR/tables.md

NeuroLang's superseded rows (protocol amendment 2) come from
``superseded_2658dd8/summary.json`` when it exists.
"""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
s = json.load(open(out / "summary.json"))
err = (json.load(open(out / "approx_error.json"))
       if (out / "approx_error.json").exists() else [])
old_path = out / "superseded_2658dd8" / "summary.json"
old = json.load(open(old_path)) if old_path.exists() else {"cells": [], "chains": []}
chosen = {(c["system"], c["query"]): c["chosen"] for c in s["chains"]}
SIZES = s["sizes"]
NAMES = {"neurolang": "NeuroLang", "problog": "ProbLog", "scallop-exact": "Scallop exact",
         "scallop-topk": "Scallop top-3 (approx.)", "provsql": "ProvSQL"}


def fmt(c):
    if c is None:
        return "·"
    if c["status"] == "ok":
        t = c["time"]
        txt = f"{t:.2f}" if t < 10 else f"{t:.0f}"
        return f"{txt} [{c['time_min']:.2g}–{c['time_max']:.2g}]" if False else txt
    return {"timeout": "T/O", "oom": "OOM", "error": "ERR", "mixed": "mixed",
            "inexact": "inexact"}[c["status"]]


cells = {(c["system"], c["config"], c["query"], c["size"]): c for c in s["cells"]}
old_cells = {(c["system"], c["config"], c["query"], c["size"]): c for c in old["cells"]}
print("### Time, load + infer (s), median of 3; T/O timeout, OOM out of memory, inexact = finite k, answer not exact; · not run; last two columns: real tables, real tables with scaled probabilities\n")
for q in ["S1", "S2", "S3", "S4", "S5", "S6", "U1", "U2"]:
    tup = s["tuples"][q]
    print(f"**{q}** (uncertain tuples: " + ", ".join(str(tup.get(str(n))) for n in SIZES) + f"; real {tup.get('real')}, realscaled {tup.get('realscaled')})\n")
    print("| System / options | " + " | ".join(f"n={n}" for n in SIZES) + " | real | realscaled | cap2 (2 h, 64 GiB) at failing size |")
    print("|---|" + "---|" * (len(SIZES) + 3))
    for ch in s["chains"]:
        if ch["query"] != q:
            continue
        sysn, cfg = ch["system"], ch["config"]
        label = NAMES[sysn] + (" (default)" if cfg == "default" and chosen.get((sysn, q)) not in (None, "default") else
                               "" if cfg == "default" else f" (tuned: `{cfg}`)"
                               if ch["chosen"] else f" (option: `{cfg}`)")
        row = [fmt(cells.get((sysn, cfg, q, n))) for n in SIZES]
        row += [fmt(cells.get((sysn, cfg, q, a))) for a in ("real", "realscaled")]
        c2 = next((f"{c['size']}: {c['cap2']['status']}" + (f" {c['cap2']['time']:.0f} s" if c['cap2'].get('time') else f" after {c['cap2']['wall']:.0f} s")
                   for c in s["cells"] if c["system"] == sysn and c["config"] == cfg and c["query"] == q and c.get("cap2")), "")
        print(f"| {label} | " + " | ".join(row) + f" | {c2} |")
        if sysn == "neurolang" and any(k[:3] == (sysn, cfg, q) for k in old_cells):
            row = [fmt(old_cells.get((sysn, cfg, q, n))) for n in list(SIZES) + ["real", "realscaled"]]
            print(f"| {label}, at 2658dd8 (superseded) | " + " | ".join(row) + " |  |")
    print()
print("### Largest size finished (all 3 repeats ok and exact) and what ended the chain\n")
print("| Query | System / options | largest n finished | failing size: status (repeats) |")
print("|---|---|---|---|")
for ch in s["chains"]:
    q, sysn, cfg = ch["query"], ch["system"], ch["config"]
    cs = sorted((c for c in s["cells"] if c["system"] == sysn and c["config"] == cfg and c["query"] == q and isinstance(c["size"], int)), key=lambda c: c["size"])
    ok = [c["size"] for c in cs if c["status"] == "ok"]
    last = max(ok) if ok else "none"
    fail = next((f"{c['size']}: {c['status']} ({','.join(c['repeats'])})" for c in cs if c["status"] != "ok"), "all sizes")
    print(f"| {q} | {NAMES[sysn]} `{cfg}` | {last} | {fail} |")
print("\n### Double-cap runs (2 h, 64 GiB; one run at the failing size of each chain)\n")
print("| Query | System / options | failing size | standard caps (3 repeats) | double cap | wall (s) | peak memory (MB) |")
print("|---|---|---|---|---|---|---|")
for c in sorted((c for c in s["cells"] if c.get("cap2")), key=lambda c: (c["query"], list(NAMES).index(c["system"]), c["config"])):
    d = c["cap2"]
    res = d["status"] + (f", {d['time']:.0f} s" if d.get("time") else "")
    print(f"| {c['query']} | {NAMES[c['system']]} `{c['config']}` | {c['size']} | {c['status']} ({','.join(c['repeats'])}) | {res} | {d['wall']:.0f} | {d['max_rss_mb']:.0f} |")
print("\n### Scallop top-3 relative error against the agreed exact answer\n")
print("| Query | n | tuples | answers | median | max | reference |")
print("|---|---|---|---|---|---|---|")
for e in sorted(err, key=lambda e: (e["query"], str(e["size"]) if not isinstance(e["size"], int) else f"{e['size']:09d}")):
    m = "·" if e.get("median") is None else f"{e['median']:.3g}"
    x = "·" if e.get("max") is None else f"{x_:.3g}" if False else ("·" if e.get("max") is None else f"{e['max']:.3g}")
    print(f"| {e['query']} | {e['size']} | {e['tuples']} | {e.get('n_answers', '·')} | {m} | {x} | {e.get('reference')} |")
