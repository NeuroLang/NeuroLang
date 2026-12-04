"""Amendment 15's preflight: one tiny request on the route of the
environment (PQ_PROVIDER, PQ_MODEL, PQ_BASE_URL, PQ_API_KEY_ENV), through the
harness's client (arms.openrouter_client). Prints the reply, its usage and
the retries; never the key. Exit 1 if the request fails.

    python amend15_preflight.py
"""

import sys

import arms
from neurolang_apps.utils.llm.providers import LLMError

provider, client = arms.openrouter_client()
print(f"route {provider.name} ({provider.api}) model {provider.model} at "
      f"{provider.base_url}")
try:
    reply = client.complete(
        [{"role": "user", "content": "Reply with the single word OK."}],
        None, arms.TEMPERATURE)
except LLMError as e:
    print("FAILED:", e)
    sys.exit(1)
print("reply:", reply.text.strip()[:80])
print("usage:", arms.usage_of(client))
