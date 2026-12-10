"""Amendment 17: the Anthropic API's rate limits, read from the
``anthropic-ratelimit-*`` response headers of tiny requests (a burst of N in
parallel). Prints only status codes and header values, never the key (read
from ANTHROPIC_API_INRIA_KEY in the environment).

    python a17_ratelimits.py N [ROUNDS]
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = os.environ["ANTHROPIC_API_INRIA_KEY"]
BODY = json.dumps({"model": "claude-sonnet-5-5", "max_tokens": 8,
                   "messages": [{"role": "user", "content": "Reply OK."}]}).encode()


def call(_):
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", BODY, {
        "x-api-key": KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=60)
        code, h = r.status, r.headers
    except urllib.error.HTTPError as e:
        code, h = e.code, e.headers
    return code, {k: v for k, v in h.items() if k.lower().startswith(("anthropic-ratelimit", "retry-after"))}


n, rounds = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1
for r in range(rounds):
    t = time.time()
    with ThreadPoolExecutor(n) as ex:
        out = list(ex.map(call, range(n)))
    print(f"round {r}: n={n} statuses {sorted(c for c, _ in out)} in {time.time() - t:.1f}s")
    last = max((h for _, h in out), key=lambda h: len(h))
    for k in sorted(last):
        print(f"  {k}: {last[k]}")
