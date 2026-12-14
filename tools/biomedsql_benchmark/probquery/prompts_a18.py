"""Write the system prompt each cell of PROTOCOL.md, Amendment 18a, shows the
model (no model call): one file per arm and condition in
``results/prompts/a18/``.

    PQ_SET=hard PQ_MESH=E python prompts_a18.py s1
    PQ_SET=hard PQ_MESH=E PQ_SQL_RULES=explicit python prompts_a18.py s1e
    PQ_MESH=E python prompts_a18.py s3              # needs the template's tools
    PQ_MESH=E python prompts_a18.py q0              # python of the S2 build
    PQ_MESH=E PQ_GUIDANCE=v3 PQ_INSPECT=1 python prompts_a18.py qg

The Datalog prompts are written as ``guidance_dump.py`` writes them (before the
tool definitions, without the listing of the engine's predicates).
"""

import os
import sys
from pathlib import Path

arm = sys.argv[1]
cond = os.environ["PQ_MESH"]
assert cond == "E", cond          # the hard set has the parent edges only
want = {"s1": (None, None, None), "s1e": ("explicit", None, None), "s3": (None, None, None),
        "q0": (None, None, None), "qg": (None, "v3", "1")}[arm]
assert (os.environ.get("PQ_SQL_RULES"), os.environ.get("PQ_GUIDANCE"),
        os.environ.get("PQ_INSPECT")) == want, arm

if arm in ("s1", "s1e"):
    import sql_agent

    text = sql_agent.system_prompt()
elif arm == "s3":
    import provsql_agent

    text = provsql_agent.system_prompt()
else:
    from neurolang_apps.utils.llm import prompts

    import datalog_agent

    text = prompts.system_prompt(
        "datalog", "<the engine's predicates, as in both arms>", [], "react",
        False, datalog_agent.schema(datalog=True), datalog_agent.GUIDANCE)
out = Path(__file__).resolve().parent / "results" / "prompts" / "a18"
out.mkdir(parents=True, exist_ok=True)
(out / f"{arm}_{cond}_system_prompt.txt").write_text(text + "\n")
print(f"{arm} {cond}: {len(text)} characters")

# The four arms of Amendment 16 in condition E show the same prompt: the hard
# set changes the questions, not the prompts.
old = Path(__file__).resolve().parent / "results" / "prompts" / "a16" / f"{arm}_E_system_prompt.txt"
if old.exists():
    print("identical to Amendment 16's:", old.read_text() == (out / f"{arm}_{cond}_system_prompt.txt").read_text())
