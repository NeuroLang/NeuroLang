"""Amendment 28, checks without a model, on the engine. Nothing is written in the engine's folder.

    E=/private/tmp/nl-a27-engine; uv run --no-sync --project $E --with duckdb python preflight28.py $E small|gold|prompts

small    both reference programs and the closed form against enumeration of the possible worlds, on small random tables, areas and networks
gold     both reference programs, on the full tables, and the closed form of n3/, against gold_n28.json, and the warnings
prompts  the four arms' prompts, to prompts/, and the comparison of the agents' with those of Amendment 27
Each writes results/preflight28_<name>.txt.
"""
import json
import os
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
E = Path(sys.argv[1]).resolve() / "tools/biomedsql_benchmark/probquery"
PQ = Path.home() / "Neurolang-neurosymbolic-probe/tools/biomedsql_benchmark/probquery"
os.environ |= {"PQ_A28_ENGINE": str(E), "PQ_SET": "n28", "PQ_N3_TABLES": str(Path.home() / "claude/n3/agent_tables")}
sys.path[:0] = [str(E), str(E / "n3"), str(E / "n4"), str(E / "n5")]
mode, out = sys.argv[2], []


def P(s):
    print(s, flush=True)
    out.append(s)


def small(n=12):
    import numpy as np
    import pandas as pd
    import programs_n5 as g
    import programs28 as p
    from check_engine_n3 import worlds
    rng, bad, done, worst = np.random.default_rng(28), 0, 0, 0.0
    label = pd.DataFrame([(r, f"left x{(r + 1) // 2}") for r in range(1, 7)], columns=["region", "name"])
    network = pd.DataFrame([(r, f"N{(r + 1) // 2}") for r in range(1, 7)], columns=["region", "network"])
    for i in range(n):
        studies = [f"s{k}" for k in range(rng.integers(2, 5))]
        cs = [(s, r) for s in studies for r in range(1, 7)]
        facts = [(float(rng.uniform(.05, .95)), *cs[k]) for k in rng.choice(len(cs), size=min(len(cs), 10), replace=False)]
        con = {(s, c) for s in studies for c in ("c1", "c2") if rng.random() < .6} | {(studies[0], "c1"), (studies[0], "c2")}
        df, dc = pd.DataFrame(facts, columns=["prob", "study", "region"]), pd.DataFrame(sorted(con), columns=["study", "concept"])
        nl, ws = g.engine(df, studies, dc, extra=(("region_label", label), ("region_network", network))), list(worlds(facts, studies))
        for kind in ("any", "both", "either", "onlyfirst", "given", "reverse"):
            num = den = 0.0
            for w, s, act in ws:
                k = [sum((s, r) in act for r in R) for R in ([1, 2], [3, 4], [])]
                ok, v = g.event(kind, *k, (s, "c1") in con, False)
                den, num = den + w * ok, num + w * ok * v
            if not den:
                continue
            want = num / den
            got = {"areas": p.program(kind, "c1", "left x1", "left x2"), "networks": p.program(kind, "c1", "N1 network", "N2 network"),
                   "area and network": p.program(kind, "c1", "left x1", "N2 network"), "sets": p.by_sets(kind, "c1", [1, 2], [3, 4])}
            got = {k: g.answer(nl, v) for k, v in got.items()} | {"closed form": g.closed_form(kind, df, studies, dc, "c1", [1, 2], [3, 4])}
            for k, v in got.items():
                e = abs(v - want)
                done, bad, worst = done + 1, bad + (e > 1e-9), max(worst, e)
                if e > 1e-9:
                    P(f"{i} {kind} {k}: {v}, enumeration {want}")
    P(f"{done} checks on {n} random tables, {bad} wrong, largest difference {worst:.1e}")


def gold():
    import n3_harness as h
    import pandas as pd
    import programs_n5 as g
    import programs28 as p
    t = {n: pd.read_parquet(h.TABLES / f"{n}.parquet") for n in h.COLUMNS}
    studies = sorted(t["selected_study"].study)
    nl, d, warned = h.build(), {"names": 0.0, "sets": 0.0, "closed form of n3": 0.0}, 0
    golds = json.load(open(HERE / "gold_n28.json"))
    for i, k in golds.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = {"names": g.answer(nl, p.program(k["kind"], k["concept"], k["a"], k["b"])),
                   "sets": g.answer(nl, p.by_sets(k["kind"], k["concept"], k["A"], k["B"]))}
        got["closed form of n3"] = g.closed_form(k["kind"], t["region_active"], studies, t["concept_of"], k["concept"], k["A"], k["B"])
        warned += any("holds in every possible world" in str(c.message) for c in caught)
        for n, v in got.items():
            d[n] = max(d[n], abs(v - k["gold"]))
            if abs(v - k["gold"]) > 1e-6:
                P(f"{i} {n}: {v}, reference {k['gold']}")
    P(f"{len(golds)} questions, largest difference from the reference: " + ", ".join(f"{n} {v:.1e}" for n, v in d.items()) + f"; {warned} warned of")


def prompts():
    os.environ |= {"PQ_SQL_RULES": "explicit", "PQ_A25_ADVICE": "1", "PQ_GUIDANCE": "v3", "PQ_INSPECT": "1", "PQ_A25_PARTS": "1", "PQ_A26_GIVEN": "1"}
    import runpy
    runpy.run_path(str(HERE / "n3_run.py"))["setup"]()
    import alone28
    import datalog_agent
    import sql_agent
    from arms import schema
    from neurolang_apps.utils.llm import prompts as pr
    agents = "### SQL\n" + sql_agent.system_prompt() + "\n### DATALOG REFERENCE\n" + pr.DATALOG_REFERENCE + "\n### GUIDANCE\n" + datalog_agent.GUIDANCE + "\n"
    d = HERE / "prompts"
    d.mkdir(exist_ok=True)
    first = next(iter(alone28.constants().values()))
    for name, text in {"agents": agents, "nl_description": schema(datalog=True), "alone": alone28.system_prompt() + "\n", "alonebase": alone28.system_prompt(first) + "\n"}.items():
        (d / f"{name}.txt").write_text(text)
    same = (PQ / "amend26/prompts_given.txt").read_text()
    P(f"prompts of the two agents equal to amend26/prompts_given.txt, those of Amendment 27: {agents.strip() == same.strip()}")
    P(f"alonebase: the constant of the question's type; prompts/alonebase.txt shows it for {next(iter(alone28.constants()))!r}")


{"small": small, "gold": gold, "prompts": prompts}[mode]()
(HERE / "results").mkdir(exist_ok=True)
(HERE / f"results/preflight28_{mode}.txt").write_text(f"# preflight28.py {mode}; no model call\n" + "\n".join(out) + "\n")
