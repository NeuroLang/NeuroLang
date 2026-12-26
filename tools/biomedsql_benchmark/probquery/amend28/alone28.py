"""Amendment 28: the LLM alone. One call per question, no tool, no database in the prompt.

    PQ_A28_ALONE=plain|base     base: the prompt also gives the training mean for the type of the question
"""
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLE = ("You estimate the probability of an event in a published neuroimaging study. You have no tool: use what you know of the "
        "brain and of the literature.")
STUDIES = """\
The studies are those of the NeuroStore collection, which report foci of activation as coordinates. A study is about one or \
several concepts of the Cognitive Atlas. A study taken at random is any one of them with the same probability. Your answer \
will be compared with studies published from 2022 on."""
ACTIVE = """\
The cortex is divided into the 400 parcels of the Schaefer atlas. Every parcel belongs to one of 17 networks, such as \
DefaultA or ContB, and most belong to a named area. An area has 2 to 20 parcels, and a network 11 to 39. A parcel is active \
in a study with a probability: the share of its volume that lies within 5 mm of a focus that the study reports. The parcels \
are independent given the study. An area or a network is active when at least one of its parcels is."""
ANSWER = """\
Give your best estimate, a decimal number between 0 and 1, even when you are unsure. The score is the squared difference \
between your number and what the studies show, so state what you expect on average. End your reply with a line \
'ANSWER: <number>'."""
BASE = "For questions of this form, the average over many concepts and parts of the brain is {:.3f} in the earlier studies."


def system_prompt(constant=None):
    return "\n\n".join([ROLE, "# The studies\n" + STUDIES, "# What active means\n" + ACTIVE]
                       + (["# Base rate\n" + BASE.format(constant)] if constant is not None else []) + ["# Your answer\n" + ANSWER])


def constants():
    gold = json.load(open(HERE / "gold_n28.json"))
    return {q["question"]: gold[q["id"]]["type_constant"] for q in json.load(open(HERE / "questions_n28.json"))}


def run(question):
    """The record of sonnet_alone.run, with this prompt."""
    from arms import TEMPERATURE, openrouter_client, parse_answer, usage_of
    from neurolang_apps.utils.llm.providers import LLMError

    mode = os.environ["PQ_A28_ALONE"]
    assert mode in ("plain", "base")
    _, client = openrouter_client()
    messages = [{"role": "system", "content": system_prompt(constants()[question] if mode == "base" else None)},
                {"role": "user", "content": question}]
    t0 = time.time()
    rec = {"answer": None, "error": "", "steps": 1, "final_query": None, "tools": {"calls": 0, "failed": 0, "seconds": 0.0}}
    try:
        reply = client.complete(messages, None, TEMPERATURE)
        rec["answer"] = parse_answer(reply.text)
        rec["log"] = [{"text": reply.text}]
        if rec["answer"] is None:
            rec["error"] = "no 'ANSWER: <number>' in the reply"
    except LLMError as e:
        rec["error"] = f"LLMError: {e}"
    rec["usage"] = usage_of(client)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec
