"""Write the system prompt of S3 (PROTOCOL.md, amendment 10) with its token
count (no model call, no database).

    python sql_prompt_dump_s3.py [--tokenizer Qwen/Qwen3.6-27B-FP8]

Writes results/prompts/s3_system_prompt.txt and appends the count to
results/prompts/tokens_s10.txt when the tokenizer is given.
"""
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", default="")
args = ap.parse_args()
import provsql_agent

text = provsql_agent.system_prompt()
out = HERE / "results" / "prompts"
out.mkdir(parents=True, exist_ok=True)
(out / "s3_system_prompt.txt").write_text(text + "\n")
line = f"s3_system_prompt.txt  {len(text)} characters"
if args.tokenizer:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    line += f"  {len(tok(text)['input_ids'])} tokens ({args.tokenizer})"
print(line)
