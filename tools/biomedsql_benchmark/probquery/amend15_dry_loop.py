"""Amendment 15's dry check of the Anthropic route end to end: sql_agent.run
on a scripted mock of the messages API (no network, a fake key): a tool call,
a reply without an answer (the nudge), the answer. Shows that no temperature
is sent, that each reply's blocks go back in order and what is cached.

    PQ_PROVIDER=anthropic PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ \
      PQ_API_KEY_ENV=FAKE_A15 uv run --no-sync --with duckdb python amend15_dry_loop.py"""
import json, os, sys
import httpx
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms
sent = []
script = [
    ([{"type": "thinking", "thinking": "", "signature": "s1"},
      {"type": "tool_use", "id": "tu1", "name": "run_sql", "input": {"query": "SELECT 0.5 AS p"}}], "tool_use"),
    ([{"type": "thinking", "thinking": "", "signature": "s2"},
      {"type": "text", "text": "The probability is one half."}], "end_turn"),
    ([{"type": "thinking", "thinking": "", "signature": "s3"},
      {"type": "text", "text": "ANSWER: 0.5"}], "end_turn"),
]
def handler(req):
    sent.append(json.loads(req.content))
    content, stop = script[len(sent) - 1]
    return httpx.Response(200, json={"content": content, "stop_reason": stop,
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 3000, "cache_creation_input_tokens": 400}})
os.environ[arms.API_KEY_ENV] = "fake"
orig = httpx.Client.__init__
def init(self, *a, **k):
    k["transport"] = httpx.MockTransport(handler); orig(self, *a, **k)
httpx.Client.__init__ = init
import sql_agent
rec = sql_agent.run("What is the probability?", sql_agent.Database())
last = sent[-1]
print("temperature sent:", any("temperature" in s for s in sent))
print("roles:", [m["role"] for m in last["messages"]])
for m in last["messages"]:
    if m["role"] == "assistant":
        print(" assistant:", [b["type"] + ":" + (b.get("signature") or b.get("text") or b.get("id") or "") for b in m["content"]])
print("system cached:", last["system"][0].get("cache_control"), "last user cached:", last["messages"][-1]["content"][-1].get("cache_control"))
print("answer", rec["answer"], "steps", rec["steps"], "error", repr(rec["error"]), "final_query", rec["final_query"])
print("usage", rec["usage"])
