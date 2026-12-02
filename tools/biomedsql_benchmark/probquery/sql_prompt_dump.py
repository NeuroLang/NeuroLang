"""Write the system prompt text of S1 and S1E (PROTOCOL.md, amendment 9) with
the token count (no model call).

    uv run --no-sync --with duckdb python sql_prompt_dump.py [--tokenizer Qwen/Qwen3.6-27B-FP8]

Writes results/prompts/s1_system_prompt.txt, s1e_system_prompt.txt and
s1e_rule.txt (the rule alone); needs the tokenizer for the counts.
"""
import argparse, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", default="")
args = ap.parse_args()
import sql_agent

tok = None
if args.tokenizer:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
texts = {}
for arm, env in (("s1", None), ("s1e", "explicit")):
    if env:
        os.environ["PQ_SQL_RULES"] = env
    else:
        os.environ.pop("PQ_SQL_RULES", None)
    texts[f"{arm}_system_prompt"] = sql_agent.system_prompt()
texts["s1e_rule"] = "# Final query\n" + sql_agent.RULES_EXPLICIT
out = HERE / "results" / "prompts"
out.mkdir(parents=True, exist_ok=True)
for name, text in texts.items():
    (out / f"{name}.txt").write_text(text + "\n")
    n = f", {len(tok(text)['input_ids'])} tokens" if tok else ""
    print(f"{name}: {len(text)} characters{n}")
