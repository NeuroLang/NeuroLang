"""Amendment 29: the one NeuroLang record without the reference answer, computed again from the agents' tables, without the engine."""
import json
import pandas as pd
from pathlib import Path
D, H = Path.home() / "claude/n3/agent_tables", Path(__file__).resolve().parent
ra, co = pd.read_parquet(D / "region_active.parquet"), pd.read_parquet(D / "concept_of.parquet")
pc = next(c for c in ra.columns if c not in ("study", "region"))
k = json.load(open(H / "gold_n29.json"))["given-net-9"]
got = next(r["answer"] for r in map(json.loads, open(H / "results/sonnet55-anthropic-a29-nl-r1/S2.jsonl")) if r["id"] == "given-net-9")


def value(concept):
    s = co[co.concept == concept].study.unique()
    a, b = ((1 - (1 - x[pc]).groupby(x.study).prod()).reindex(s).fillna(0).values for x in (ra[ra.region.astype(int).isin(k[r])] for r in "AB"))
    return (a * b).sum() / a.sum()


out = f"given-net-9: NeuroLang {got!r}\ncomputed again for 'language': {value('language')!r}\ncomputed again for {k['concept']!r}: {value(k['concept'])!r}, reference {k['gold']!r}\n"
(H / "results/check29.txt").write_text(out)
print(out)
