"""Write the text each arm of PROTOCOL.md, amendment 8, shows the model, with
its token count (no model call).

    PQ_GUIDANCE=v3 PQ_INSPECT=1 python guidance_dump.py qg [--tokenizer REPO]
    python guidance_dump.py q0

Writes results/prompts/<arm>_guidance.txt (the benchmark's guidance, the
``GUIDANCE`` of datalog_agent.py), <arm>_syntax_reference.txt (the assistant's
syntax reference of the NeuroLang checked out, which every arm gets) and
<arm>_system_prompt.txt (the whole system prompt of the first agent call, before
the tool definitions and without the listing of the engine's predicates,
which is the same in both arms), and prints their lengths in characters and in
tokens of the tokenizer of the model.
"""

import argparse
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["q0", "qg"])
    ap.add_argument("--tokenizer", default="",
                    help="tokenizer repo (needs transformers); else no count")
    args = ap.parse_args()
    want = {"q0": (None, None), "qg": ("v3", "1")}[args.arm]
    assert (os.environ.get("PQ_GUIDANCE"), os.environ.get("PQ_INSPECT")) == want, (
        f"arm {args.arm} needs PQ_GUIDANCE={want[0]} PQ_INSPECT={want[1]}")

    from neurolang_apps.utils.llm import prompts

    import datalog_agent

    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    texts = {
        "guidance": datalog_agent.GUIDANCE,
        "syntax_reference": prompts.reference("datalog"),
        # The listing of the engine's predicates (one line each, the same
        # in both arms) is left out: it needs the engine built.
        "system_prompt": prompts.system_prompt(
            "datalog", "<the engine's predicates, as in both arms>", [],
            "react", False, datalog_agent.schema(datalog=True),
            datalog_agent.GUIDANCE),
    }
    out = HERE / "results" / "prompts"
    out.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (out / f"{args.arm}_{name}.txt").write_text(text + "\n")
        n = f", {len(tok(text)['input_ids'])} tokens" if tok else ""
        print(f"{args.arm} {name}: {len(text)} characters{n}")


if __name__ == "__main__":
    main()
