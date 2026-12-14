"""Write the texts PROTOCOL.md, amendment 13, shows the model in its two cells
(no model call): S0 original (`sonnet_alone.py`'s system prompt) and S2-orig
(the engine of /private/tmp/nl-a13-engine, `PQ_GUIDANCE` and `PQ_INSPECT`
unset). Run with the python of the S2-orig build:

    PYTHONPATH= /private/tmp/nl-a13-engine/.venv/bin/python prompts_s13.py

Writes results/prompts/s0_system_prompt.txt, s2orig_guidance.txt,
s2orig_syntax_reference.txt and s2orig_system_prompt.txt (the last as
guidance_dump.py writes q0_system_prompt.txt: before the tool definitions,
without the listing of the engine's predicates).
"""
import os
from pathlib import Path

assert not os.environ.get("PQ_GUIDANCE") and not os.environ.get("PQ_INSPECT")
from neurolang_apps.utils.llm import prompts

import datalog_agent
from arms import ANSWER_SQL, UNCERTAINTY, schema
from sonnet_alone import ROLE

out = Path(__file__).resolve().parent / "results" / "prompts"
texts = {
    "s0_system_prompt": "\n\n".join([ROLE, "# Database\n" + schema(),
                                     "# Uncertainty\n" + UNCERTAINTY, ANSWER_SQL]),
    "s2orig_guidance": datalog_agent.GUIDANCE,
    "s2orig_syntax_reference": prompts.reference("datalog"),
    "s2orig_system_prompt": prompts.system_prompt(
        "datalog", "<the engine's predicates, as in both arms>", [], "react",
        False, datalog_agent.schema(datalog=True), datalog_agent.GUIDANCE),
}
for name, text in texts.items():
    (out / f"{name}.txt").write_text(text + "\n")
    print(f"{name}: {len(text)} characters")
