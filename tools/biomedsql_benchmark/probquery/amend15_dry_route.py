"""Amendment 15's dry check of the route switch: arms.openrouter_client on a
mock transport (no network, a fake key), a tool call then an answer; prints
the requests sent and the records kept. Run once with the arms.py of the
commit before the switch and once with the current one, and diff:

    git show 15c4a0726:tools/biomedsql_benchmark/probquery/arms.py > OLD/arms.py
    python amend15_dry_route.py old OLD > old.json
    python amend15_dry_route.py new > new.json
    diff old.json new.json      # also with PQ_MODEL/PQ_BASE_URL/PQ_API_KEY_ENV of ILAAS

With PQ_PROVIDER=anthropic (and PQ_API_KEY_ENV set to any name) it shows the
Anthropic route's requests, a 529 retried first."""
import json, os, sys, importlib
import httpx
from pathlib import Path
which = sys.argv[1]       # old (then the folder of the old arms.py) or new
sys.path.insert(0, str(Path(__file__).resolve().parent))
if which == "old":
    sys.path.insert(0, sys.argv[2])
import arms
sent = []
def handler(req):
    body = json.loads(req.content)
    sent.append({"url": str(req.url), "headers": {k: v for k, v in req.headers.items() if k.lower() not in ("authorization", "x-api-key", "content-length")},
                 "auth": sorted(k for k in req.headers if k.lower() in ("authorization", "x-api-key")), "body": body})
    if arms.ANTHROPIC if hasattr(arms, "ANTHROPIC") else False:
        if len(sent) == 1:
            return httpx.Response(529, json={"error": "overloaded"})
        n = len(sent)
        content = [{"type": "thinking", "thinking": "", "signature": "sig%d" % n}]
        if n == 2:
            content += [{"type": "text", "text": "look"}, {"type": "tool_use", "id": "tu1", "name": "run_sql", "input": {"query": "SELECT 1"}}]
            stop = "tool_use"
        else:
            content += [{"type": "text", "text": "ANSWER: 0.5"}]; stop = "end_turn"
        return httpx.Response(200, json={"content": content, "stop_reason": stop,
            "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 10}})
    n = len(sent)
    msg = {"content": "look", "tool_calls": [{"id": "tu1", "type": "function", "function": {"name": "run_sql", "arguments": "{\"query\": \"SELECT 1\"}"}}]} if n == 1 else {"content": "ANSWER: 0.5"}
    return httpx.Response(200, json={"provider": "Anthropic", "choices": [{"message": msg, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 160, "completion_tokens": 20, "cost": 0.001, "completion_tokens_details": {"reasoning_tokens": 5}, "prompt_tokens_details": {"cached_tokens": 50}}})
os.environ[arms.API_KEY_ENV] = "fake"
import neurolang_apps.utils.llm.providers as P
P._retry_delay = lambda r, a: 0
orig = httpx.Client.__init__
def init(self, *a, **k):
    k["transport"] = httpx.MockTransport(handler); orig(self, *a, **k)
httpx.Client.__init__ = init
_, c = arms.openrouter_client()
from sql_agent import TOOL, system_prompt
msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q?"}]
r = c.complete(msgs, [TOOL], arms.TEMPERATURE)
msgs.append({"role": "assistant", "content": r.text, "tool_calls": r.tool_calls})
msgs.append({"role": "tool", "tool_call_id": r.tool_calls[0].id, "name": "run_sql", "content": "1 rows:\n1"})
r2 = c.complete(msgs, [TOOL], arms.TEMPERATURE)
c.model_seconds = 0
u = arms.usage_of(c)
print(json.dumps({"sent": sent, "calls": c.calls, "usage": u, "answer": arms.parse_answer(r2.text), "provider": c.provider.name}, indent=1, sort_keys=True))
