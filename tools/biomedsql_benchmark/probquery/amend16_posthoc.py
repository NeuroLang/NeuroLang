"""POST HOC, after the Amendment 16 analysis was read (not a registered reading):
among the answers of the SQL arms in condition E, how many final queries walk the
hierarchy (WITH RECURSIVE) and how many read only the direct children, and the
accuracy of each. For Q0 and QG: the share whose final query has a recursive rule
is not computed here (their final queries show only the last rule).

    uv run --no-sync --with networkx --with duckdb --with radon python amend16_posthoc.py
"""
import re

import amend16 as a

for arm in ("S1E", "S3"):
    r = a.load(arm, "E")
    rec = {i: bool(re.search(r"(?i)with\s+recursive", x.get("final_query") or ""))
           for i, x in r.items()}
    for label, flag in (("recursive walk", True), ("no recursion", False)):
        ids = [i for i in r if rec[i] == flag]
        ok = sum(r[i]["correct"] for i in ids)
        print(f"{arm} E, {label}: {len(ids)} answers, {ok} correct")
