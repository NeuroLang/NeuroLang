"""Amendment 17's preflight: one tiny request on the route of the environment
(PQ_PROVIDER, PQ_MODEL, PQ_BASE_URL, PQ_API_KEY_ENV) through the harness's
client (arms.openrouter_client), in the request shape of the Datalog arm: a
system message and the assistant's tool definitions (prompts.TOOLS) as in
amend15_preflight.py's request plus those two. Prints the reply, its tool
calls, its usage and the retries; never the key. Exit 1 if the request fails.

    ( . ~/.secrets_env >/dev/null 2>&1; cd probquery; PQ_PROVIDER=anthropic \\
      PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ \\
      PQ_API_KEY_ENV=ANTHROPIC_API_INRIA_KEY PYTHONPATH=. \\
      ENGINE_PYTHON amend17_preflight.py )
"""

import sys

import arms
from neurolang_apps.utils.llm import prompts
from neurolang_apps.utils.llm.providers import LLMError

provider, client = arms.openrouter_client()
print(f"route {provider.name} ({provider.api}) model {provider.model} at "
      f"{provider.base_url}; {len(prompts.TOOLS)} tools")
try:
    reply = client.complete(
        [{"role": "system", "content": "You answer in one word."},
         {"role": "user", "content": "Reply with the single word OK, calling no tool."}],
        prompts.TOOLS, arms.TEMPERATURE)
except LLMError as e:
    print("FAILED:", e)
    sys.exit(1)
print("reply:", reply.text.strip()[:80], "| tool calls:", len(reply.tool_calls))
print("usage:", arms.usage_of(client))
