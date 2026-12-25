"""Amendment 25: the frozen run.py on the tables of Amendment 23 and the questions of questions_n4.json (PQ_SET=n4).

    PQ_A25_ADVICE=1   arm S1E+: the SQL agent also reads ADVICE, the advice that NeuroLang's new reference gives
    PQ_A25_PARTS=1    arm QG+: the guidance in two parts, of the language and its engine, then of the dataset
The NeuroLang arms differ by the engine folder this file is started in. As in a24_run.py, EXPECT is written with //.
"""
import os

import n3_harness  # noqa: F401  (first: it replaces the tables, the schema and the engine)
import arms

ADVICE = """\
A question about "an s" or "a random s" is about the one s that the random choice picks, not about some s among all of \
them. What the question takes as given of that s ("an s with c", "among the s with c") restricts the choice: the answer \
is the probability that the chosen s has what is given and satisfies the event, divided by the probability that it has \
what is given. Without the division, the number is the probability of both. An expected number is divided in the same way."""
if os.environ.get("PQ_A25_ADVICE") == "1":
    arms.UNCERTAINTY = arms.UNCERTAINTY + "\n" + ADVICE

import datalog_agent  # noqa: E402
import run  # noqa: E402
from amend23_replay import translate  # noqa: E402

datalog_agent.GUIDANCE = translate(datalog_agent.GUIDANCE)
if os.environ.get("PQ_A25_PARTS") == "1":
    from neurolang_apps.utils.llm import prompts
    prompts.DATALOG_REFERENCE += "- " + translate("\n- ".join([
        datalog_agent.language_notes(), datalog_agent.RULES_V2, datalog_agent.RULES_V3, datalog_agent.RULES_INSPECT])) + "\n"
    datalog_agent.GUIDANCE = "\n".join([arms.UNCERTAINTY_DATALOG, arms.ANSWER_DATALOG])

if __name__ == "__main__":
    run.main()
