"""Write the system prompts the two arms send, for the freeze, without any
model call (the client is built with a placeholder key and never used).

    python dump_prompts.py      # results/prompts/{N,S}_system_prompt.txt,
                                # N_syntax_reference.txt

N's prompt is rendered by the pinned NeuroLang's ReactAgent on the engine
of ``nl_engine`` (it lists the relations and the syntax reference); the
question slot holds the placeholder below.
"""

import os

from orig_common import RESULTS

QUESTION = "<the question>"


def main():
    os.environ.setdefault("PQ_MODEL", "qwen-3.8-27b")
    os.environ.setdefault("PQ_BASE_URL", "https://devllm.ilaas.fr/v1")
    os.environ["PQ_API_KEY_ENV"] = "PROMPT_DUMP_NO_KEY"
    os.environ["PROMPT_DUMP_NO_KEY"] = "placeholder"
    from agents import DatalogArm, openrouter_client, system_prompt_sql

    out = RESULTS / "prompts"
    out.mkdir(parents=True, exist_ok=True)
    (out / "S_system_prompt.txt").write_text(system_prompt_sql())
    arm = DatalogArm()
    provider, client = openrouter_client()
    agent = arm.agent(provider, client)
    text = agent.system_prompt(QUESTION, text_tools=not agent.native)
    (out / "N_system_prompt.txt").write_text(text)
    from neurolang_apps.utils.llm.prompts import datalog_reference

    # Part 1 of N's guidance (language and engine): the syntax reference.
    (out / "N_syntax_reference.txt").write_text(datalog_reference())
    assert datalog_reference() in text
    for name in ("S", "N"):
        print(name, len((out / f"{name}_system_prompt.txt").read_text()),
              "characters")


if __name__ == "__main__":
    main()
