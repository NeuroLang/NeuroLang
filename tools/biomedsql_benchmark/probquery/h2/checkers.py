"""The checkers: token counts and cost (free), and the paid run by the Batch API.

    python h2/checkers.py count              # cost.json: count_tokens on every real prompt; no reading is made
    python h2/checkers.py run MODEL [SET]    # paid; refused unless APPROVED holds the approval and the protocol's hash

The key is read from the variable ANTHROPIC_API_INRIA_KEY and never written. A run submits one whole replicate of the
readings at a time and stops before a replicate that could pass the cap.
"""
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from prompts import SCHEMA, messages

H = Path(__file__).resolve().parent
CONFIG = json.load(open(H / "config.json"))


def client():
    import anthropic

    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_INRIA_KEY"])


def items(kinds=None):
    return [i for i in json.load(open(H / "items.json")) if kinds is None or i["kind"] in kinds]


def request(model, item):
    system, user = messages(item["lang"], item["question_text"], item["text"])
    return {"model": model, "system": system, "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": CONFIG["effort"], "format": {"type": "json_schema", "schema": SCHEMA}}}


def dollars(model, tokens_in, tokens_out):
    p = CONFIG["price"][model]          # $ per million tokens, input and output, at the Batch API's rate
    return (tokens_in * p[0] + tokens_out * p[1]) / 1e6


def count():
    from concurrent.futures import ThreadPoolExecutor

    c = client()
    todo = items()
    out = {"items": dict(collections.Counter(f"{i['kind']} {i['lang']}" for i in todo)), "models": {}}

    def one(args):
        model, i = args
        for wait in (1, 4, 16, 60):
            try:
                return c.messages.count_tokens(**request(model, i)).input_tokens
            except Exception as e:  # noqa: BLE001
                if getattr(e, "status_code", 0) not in (429, 500, 529):
                    raise
                time.sleep(wait)
        raise RuntimeError("count_tokens refused four times")

    for model, reads in CONFIG["readings"].items():
        with ThreadPoolExecutor(8) as pool:
            n = list(pool.map(one, [(model, i) for i in todo]))
        by = {l: round(sum(k for k, i in zip(n, todo) if i["lang"] == l) / sum(i["lang"] == l for i in todo))
              for l in ("sql", "provsql", "neurolang")}
        total = sum(n) * reads
        calls = len(todo) * reads
        out["models"][model] = {
            "readings": calls, "mean input tokens": by, "input tokens": total,
            "expected $": round(dollars(model, total, calls * CONFIG["output_tokens"]["expected"]), 2),
            "at the output limit $": round(dollars(model, total, calls * CONFIG["output_tokens"]["high"]), 2)}
    for k in ("expected $", "at the output limit $"):
        out[k] = round(sum(m[k] for m in out["models"].values()), 2)
    json.dump(out, open(H / "cost.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def approved():
    want = hashlib.sha256((H / "PROTOCOL_H2.md").read_bytes()).hexdigest()
    a = H / "APPROVED"
    if not a.exists() or want not in a.read_text():
        sys.exit("No approval of this version of the protocol: no call is made.")


def spent():
    total = 0.0
    for f in (H / "readings").glob("*.jsonl"):
        for r in map(json.loads, open(f)):
            total += dollars(r["model"], r["usage"]["input_tokens"], r["usage"]["output_tokens"])
    return total


def run(model, kinds=("right", "planted", "real")):
    approved()
    c = client()
    (H / "readings").mkdir(exist_ok=True)
    todo = items(kinds)
    for rep in range(CONFIG["readings"][model]):
        path = H / "readings" / f"{model}-{'-'.join(kinds)}-{rep}.jsonl"
        if path.exists():
            continue
        worst = dollars(model, 5000 * len(todo), CONFIG["output_tokens"]["high"] * len(todo))
        if spent() + worst > CONFIG["cap_dollars"]:
            sys.exit(f"Stopped before {path.name}: {spent():.2f} $ spent, the cap is {CONFIG['cap_dollars']} $.")
        batch = c.messages.batches.create(requests=[
            {"custom_id": f"i{n}", "params": {**request(model, i), "max_tokens": CONFIG["max_tokens"]}} for n, i in enumerate(todo)])
        print(path.name, batch.id, flush=True)
        while c.messages.batches.retrieve(batch.id).processing_status != "ended":
            time.sleep(60)
        with open(path, "w") as f:
            for r in c.messages.batches.results(batch.id):
                rec = {"item": todo[int(r.custom_id[1:])]["item"], "model": model, "rep": rep, "type": r.result.type,
                       "usage": {"input_tokens": 0, "output_tokens": 0}}
                if r.result.type == "succeeded":
                    m = r.result.message
                    rec.update(stop=m.stop_reason, served=m.model,
                               text=next((b.text for b in m.content if b.type == "text"), ""),
                               usage={"input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens})
                f.write(json.dumps(rec) + "\n")
        print(f"{spent():.2f} $ spent", flush=True)


if __name__ == "__main__":
    count() if sys.argv[1] == "count" else run(sys.argv[2], *[a.split(",") for a in sys.argv[3:]])
