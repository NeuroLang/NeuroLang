"""The price of a record's calls, USD, at Anthropic's list price for
claude-sonnet-5-5 (per million tokens: input 2.00, output 10.00, cache read
0.10, cache write (5 minutes) 2.50). Qwen on ILAAS is billed 0 USD; its
records are priced the same way only to compare volumes.

``usage`` is ``probquery/arms.usage_of``'s: ``input`` counts all input
tokens (cached and written included), ``cached`` the cache reads,
``cache_write`` the cache writes (Anthropic route only).
"""

PRICE = {"input": 2.00, "output": 10.00, "cache_read": 0.10,
         "cache_write": 2.50}


def usd(usage):
    n_in = usage.get("input", 0) or 0
    read = usage.get("cached", 0) or 0
    write = usage.get("cache_write", 0) or 0
    plain = max(n_in - read - write, 0)
    return (plain * PRICE["input"] + read * PRICE["cache_read"]
            + write * PRICE["cache_write"]
            + (usage.get("output", 0) or 0) * PRICE["output"]) / 1e6
