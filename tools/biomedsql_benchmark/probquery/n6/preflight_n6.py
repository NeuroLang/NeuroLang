"""Amendment 27, no model: in an engine's folder, the 108 reference programs give the reference answers without a warning,
and the prompt of each arm.   PQ_SET=n6 PQ_N3_TABLES=T [PQ_...] python n6/preflight_n6.py gold|prompt"""
import json
import sys
import warnings
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path[:0] = [str(H.parent), str(H), str(H.parent / "n5")]
if sys.argv[1] == "gold":
    import n3_harness as h
    import programs_n5 as g
    nl, gold, d, w = h.build(), json.load(open(h.HERE / "gold_n6.json")), 0, 0
    for k in gold.values():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            d = max(d, abs(g.answer(nl, g.program(k["kind"], k["concept"], k["A"], k["B"], k["D"], k["concept2"])) - k["gold"]))
        w += any("holds in every possible world" in str(c.message) or "summed by EXPECT" in str(c.message) for c in caught)
    print(f"{len(gold)} reference programs: largest difference from the reference answer {d:.1e}, {w} warned of")
else:
    import a27_run  # noqa: F401
    import datalog_agent
    import sql_agent
    from neurolang_apps.utils.llm import prompts
    print("### SQL\n" + sql_agent.system_prompt())
    print("### DATALOG REFERENCE\n" + prompts.DATALOG_REFERENCE + "\n### GUIDANCE\n" + datalog_agent.GUIDANCE)
