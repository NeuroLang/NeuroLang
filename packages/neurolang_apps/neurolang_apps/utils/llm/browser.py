"""
The LLM assistant in a web page, with the visitor's own API key.

The page gives the REPL server its visitor's key, with the provider it
is for: :data:`PROVIDERS` are those a visitor can choose, and
:func:`browser_config` is the configuration of the assistant for one of
them and the key of the visitor.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from .config import (
    AssistantConfig,
    LLMConfig,
    LLMConfigError,
    ProviderConfig,
)

# The providers a visitor can bring a key for. "custom" is any server
# speaking the OpenAI API at the address the visitor gives (e.g. Ollama).
PROVIDERS = {
    "anthropic": {
        "label": "Anthropic", "api": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "model": "claude-sonnet-5-5", "tool_calling": "native",
        "headers": {"anthropic-dangerous-direct-browser-access": "true"},
        # Its thinking counts in max_tokens.
        "max_tokens": 16000,
    },
    "openai": {
        "label": "OpenAI", "api": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1", "tool_calling": "native", "headers": {},
    },
    "openrouter": {
        "label": "OpenRouter", "api": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "anthropic/claude-sonnet-5.5", "tool_calling": "native",
        "headers": {"X-Title": "NeuroLang"},
    },
    "custom": {
        "label": "Other, OpenAI-compatible", "api": "openai",
        "base_url": "", "model": "", "tool_calling": "text", "headers": {},
    },
}
DEFAULT_PROVIDER = "anthropic"


def providers_for_form() -> List[dict]:
    """Return the providers of the page's form: id, label, address, model."""
    return [
        {"id": name, "label": entry["label"], "base_url": entry["base_url"],
         "model": entry["model"]}
        for name, entry in PROVIDERS.items()
    ]

# The most rows of a result sent to the page.
MAX_ROWS = 200_000

# What the output is wrapped in: a block as wide as the terminal it
# shows, in the page's monospace font.
HTML_FORMAT = (
    '<pre class="repl-output" style="font-family: inherit">'
    "<code>{code}</code></pre>"
)


@dataclass(frozen=True)
class BrowserProvider(ProviderConfig):
    """A provider whose API key is the visitor's, given to the page."""

    key: str = field(default="", repr=False)

    def api_key(self) -> str:
        """Return the visitor's key, or say where to give it."""
        if not self.key:
            raise LLMConfigError(
                "The assistant needs your own API key: add it with the "
                "“API key” button of this page."
            )
        return self.key


# Not a provider of the page: Claude Code, which the REPL server offers to
# those an admin allows (it needs the claude CLI on the server).
CLAUDE_CODE = "claude-code"


def browser_config(
    provider_id: str, api_key: str = "", model: str = "", base_url: str = "",
    price: Optional[dict] = None, effort: str = "",
    timeout: Optional[float] = None, max_calls: Optional[int] = None,
) -> LLMConfig:
    """
    Return the configuration of the assistant using *provider_id* with
    *api_key*, its *model* and *base_url* defaulting to the provider's, and
    its requests taking *timeout* seconds at most, and a question making
    *max_calls* of them at most, if given.

    Raise ValueError for an unknown provider, or a custom one without
    the address of its API.
    """
    from .config import check_effort

    given = {"timeout": timeout, "max_calls": max_calls}
    assistant = AssistantConfig(**{k: v for k, v in given.items() if v})
    if provider_id == CLAUDE_CODE:  # the sign-in of the server: no key
        provider = ProviderConfig(
            name=CLAUDE_CODE, api=CLAUDE_CODE, model=model or "sonnet",
            tool_calling="native",
            effort=check_effort(CLAUDE_CODE, effort or None, "the assistant"),
        )
        return LLMConfig(
            {CLAUDE_CODE: provider}, CLAUDE_CODE, assistant
        )
    if provider_id not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider_id!r}.")
    entry = PROVIDERS[provider_id]
    base_url = (base_url or entry["base_url"]).strip()
    if not base_url:
        raise ValueError("This provider needs the address of its API.")
    provider = BrowserProvider(
        name=provider_id, api=entry["api"],
        model=(model or entry["model"]).strip(), base_url=base_url,
        headers=dict(entry["headers"]), tool_calling=entry["tool_calling"],
        max_tokens=entry.get("max_tokens", ProviderConfig.max_tokens),
        key=api_key.strip(), price=price,
        effort=check_effort(entry["api"], effort or None, "the assistant"),
    )
    return LLMConfig({provider_id: provider}, provider_id, assistant)
