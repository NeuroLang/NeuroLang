"""Token counts of the prompts of PROTOCOL.md, amendment 12, in the tokenizer
of qwen-3.8-27b as ILAAS serves it (no tokenizer file is available): the
server's ``usage.prompt_tokens`` for a request whose system message is the
prompt and whose user message is 'ok', minus the same request with an empty
system message ('x'). The tool definitions are excluded. The key is read from
the environment variable ILAAS_API_KEY and never printed.

    ( . ~/.secrets_env; python tokens_s12.py > results/prompts/tokens_s12.txt )
"""
import json
import os
import urllib.request
from pathlib import Path

P = Path(__file__).resolve().parent / "results" / "prompts"


def prompt_tokens(system):
    body = {"model": "qwen-3.8-27b", "max_tokens": 1, "temperature": 0,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": "ok"}]}
    req = urllib.request.Request(
        "https://devllm.ilaas.fr/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json",
         "Authorization": "Bearer " + os.environ["ILAAS_API_KEY"]})
    return json.load(urllib.request.urlopen(req, timeout=120))["usage"]["prompt_tokens"]


base = prompt_tokens("x")
print("Tokens as counted by the server of qwen-3.8-27b (usage.prompt_tokens of a "
      "request with the prompt as system message and 'ok' as user message, minus "
      "the same request with the system message 'x'; tool definitions excluded).")
print(f"{'file':<28}{'characters':>11}{'tokens':>8}")
for name in ("s1_system_prompt.txt", "s1e_system_prompt.txt", "q0_system_prompt.txt",
             "qg_system_prompt.txt"):
    text = (P / name).read_text()
    print(f"{name:<28}{len(text):>11}{prompt_tokens(text) - base:>8}")
rule = (P / "s1e_rule.txt").read_text()
print(f"{'s1e_rule.txt':<28}{len(rule):>11}{'(S1E - S1)':>8}")
