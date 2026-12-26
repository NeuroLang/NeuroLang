"""Tokens, cost and time per arm, from stored records. No model call.

    python3 cost.py     # writes results/cost.txt

Sonnet 5.5 at 2 USD per million input tokens and 10 per million output, no discount for cached input. Expected tokens of an
arm = those of Qwen on the region questions x (Sonnet / Qwen on the same questions of an earlier amendment); at most = Qwen's.
"""
import json
from pathlib import Path

PQ = Path.home() / "Neurolang-neurosymbolic-probe/tools/biomedsql_benchmark/probquery/results"
OUT = Path(__file__).resolve().parent / "results"
read = lambda f: [json.loads(x) for x in open(PQ / f)]
mean = lambda v: sum(v) / len(v)
tok = lambda rs, k: mean([r["usage"].get(k) or 0 for r in rs if r["usage"].get("calls")])
PRICE, N, DEV, EXTRA = {"input": 2.0, "output": 10.0}, 192, 16, 400       # EXTRA: input tokens of the added paragraph, per call
Q = "qwen38-27b-ilaas-"
ARMS = {"LLM alone": ([Q + f"a23-s0-r{k}/S0.jsonl" for k in (1, 2, 3)], "S0.jsonl", Q + "s0-original/S0.jsonl"),
        "NeuroLang": ([Q + f"a26-qgs-r{k}/S2.jsonl" for k in (1, 2, 3)], "sonnet55-anthropic-a19-qg/S2.jsonl", Q + "a19-qg/S2.jsonl"),
        "SQL": ([Q + f"a26-s1ep-r{k}/S1.jsonl" for k in (1, 2, 3)], "sonnet55-anthropic-a19-s1e/S1.jsonl", Q + "a19-s1e/S1.jsonl")}
L = [f"# cost.py: {N} scored and {DEV} development questions; Sonnet 5.5 at 2 and 10 USD per million tokens; no model call"]
c = {}
for a, (files, son, qw) in ARMS.items():
    rs, s, q = sum(map(read, files), []), read(son), read(qw)
    t = {k: tok(rs, k) for k in PRICE}
    t["input"] += EXTRA * tok(rs, "calls")
    e = sum(t[k] * tok(s, k) / tok(q, k) * PRICE[k] for k in PRICE) / 1e6
    m = sum(t[k] * PRICE[k] for k in PRICE) / 1e6
    c[a] = e, m, mean([r.get("seconds", 900) for r in rs])
    L.append(f"{a:10s} Qwen tokens per question {t['input']:.0f} in, {t['output']:.0f} out, {c[a][2]:.0f} s; Sonnet {e:.4f} USD per question expected, {m:.4f} at most")
alone, nl, sql = (c[a] for a in ARMS)
h = lambda arms, runs: sum(x[2] for x in arms) * (N * runs + DEV) / 3600 / 4
L.append(f"Qwen on ILAAS, billed 0 USD: alone, alone with base rate, NeuroLang, SQL, three runs and development: {h([alone, alone, nl, sql], 3):.1f} h with four clients")
for name, arms in (("alone and NeuroLang", [alone, nl]), ("the four arms", [alone, alone, nl, sql])):
    for r in (1, 3):
        L.append(f"Sonnet, {name}, {r} run{'s' * (r > 1)} and development: {sum(x[0] for x in arms) * (N * r + DEV):.2f} USD expected, {sum(x[1] for x in arms) * (N * r + DEV):.2f} at most")
# from the tokens Sonnet 5.5 used on the questions of Amendment 27, where that arm ran
real = {}
for a, tag, p in (("NeuroLang", "qgs", "S2"), ("SQL", "s1ep", "S1")):
    rs = sum((read(f"sonnet55-anthropic-a27-{tag}-r{k}/{p}.jsonl") for k in (1, 2, 3)), [])
    real[a] = sum(sum(r["usage"].get(k) or 0 for r in rs) * PRICE[k] for k in PRICE) / 1e6 / len(rs)
    L.append(f"Sonnet 5.5 in Amendment 27, {a}: {real[a]:.4f} USD per question, {real[a] * len(rs):.2f} in all")
for name, e in (("alone and NeuroLang", alone[0] + real["NeuroLang"]), ("the four arms", 2 * alone[0] + real["NeuroLang"] + real["SQL"])):
    for r in (1, 3):
        L.append(f"Sonnet, {name}, {r} run{'s' * (r > 1)} and development, at the cost of Amendment 27: {e * (N * r + DEV):.2f} USD expected")
OUT.mkdir(exist_ok=True)
(OUT / "cost.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
