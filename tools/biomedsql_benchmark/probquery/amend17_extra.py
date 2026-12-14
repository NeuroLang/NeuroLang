"""Amendment 17, extra readings, output only (read after the analysis): the
non-declarative final programs, the P7 per-element sums (amend13.per_element),
and the shapes the lifted solvers refuse as written (P4d, P5d, P6d, P4e):
how Sonnet's Q0 and QG formulated them, per cell. No model call.

    uv run --no-sync --with duckdb --with sqlglot==30.36.0 --with radon --with psutil python amend17_extra.py
"""
import amend17
import amend13

for st in ("fresh", "orig"):
    for arm in ("q0", "qg"):
        recs = amend17.load_dl(arm, st)
        name = f"{arm.upper()} {st}"
        non = [r for r in recs.values() if r["cls"] != "declarative"]
        p7 = [r for r in recs.values() if r["level"] == "P7"]
        pe = [r for r in p7 if amend13.per_element(r)]
        print(f"\n== {name}: {len(recs)} questions; not declarative {len(non)}; "
              f"P7 {len(p7)} questions, EXPECT[COUNT] in final program "
              f"{sum('EXPECT' in (r.get('final_query') or '') for r in p7)}, "
              f"per-element PROB sums {len(pe)}")
        for r in sorted(non, key=lambda r: r["id"]):
            print(f"  not declarative: {r['id']} class {r['cls']} correct {r['correct']}: "
                  f"{(r.get('final_query') or '')[:400]!r}")
        for lv in ("P4d", "P5d", "P6d", "P4e"):
            ids = sorted(i for i in recs if i.startswith(lv + "-"))
            if not ids:
                continue
            rs = [recs[i] for i in ids]
            print(f"  {lv}: {len(rs)} questions, correct {sum(r['correct'] for r in rs)}, "
                  f"declarative {sum(r['declarative'] for r in rs)}, "
                  f"final programs with PROB/EXPECT {sum(('PROB' in (r.get('final_query') or '') or 'EXPECT' in (r.get('final_query') or '')) for r in rs)}, "
                  f"tool failures {sum(r['failed'] for r in rs)}")
