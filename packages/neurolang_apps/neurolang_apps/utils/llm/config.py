"""
Configuration of the LLM query assistant.

The providers and the settings of the assistant are read from a YAML
file (see ``llm.example.yaml``, next to this module). It is looked up,
in order, at the path given explicitly (``--llm-config``), at the path
of the ``NEUROLANG_LLM_CONFIG`` environment variable, at
``~/.config/neurolang/llm.yaml`` and, failing those, the example file
shipped with NeuroLang is used.

A provider speaks the OpenAI chat completions API (``api: openai``:
OpenRouter, Albert, vLLM, Ollama…), the Anthropic messages API
(``api: anthropic``) or is a local command reading the conversation on
its standard input (``api: command``, e.g. ``claude -p``), or is Claude
Code itself (``api: claude-code``, run by the Agent SDK with the user's
own sign-in to the ``claude`` CLI, no key). Its API key is read from the
environment variable named by ``api_key_env``: keys are never written in
the file.
"""

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

import yaml

CONFIG_ENV = "NEUROLANG_LLM_CONFIG"
USER_CONFIG = Path("~/.config/neurolang/llm.yaml")
EXAMPLE_CONFIG = Path(__file__).with_name("llm.example.yaml")
# The defaults of the settings, those a configuration file does not give.
DEFAULTS_FILE = Path(__file__).with_name("defaults.yaml")
DEFAULTS = yaml.safe_load(DEFAULTS_FILE.read_text(encoding="utf-8"))
_PROVIDER = DEFAULTS["provider"]
_ASSISTANT = DEFAULTS["assistant"]

# The prices of the models of the REPL server (JSON, by provider and
# model, in its sessions' environment), over defaults.yaml's.
PRICES_ENV = "NEUROLANG_LLM_PRICES"


def price_of(provider: str, model: str) -> Optional[dict]:
    """Return the price of *model* at *provider*, ``input`` and ``output``
    (dollars a million tokens): the one set for the provider, else for any
    (``"*"``); that of the environment before that of defaults.yaml
    (``prices``); None if it has none."""
    for prices in (json.loads(os.environ.get(PRICES_ENV) or "{}"),
                   DEFAULTS.get("prices") or {}):
        for name in (provider, "*"):
            if model in (prices.get(name) or {}):
                return prices[name][model]
    return None


def cost(model: str, tokens_in: int, tokens_out: int,
         price: Optional[dict] = None, provider: str = ""
         ) -> Optional[float]:
    """Return the dollars of *tokens_in* and *tokens_out* at *price*
    (``input`` and ``output``, dollars a million tokens), else at that of
    *model* at *provider* (see :func:`price_of`); None if it has none."""
    price = price or price_of(provider, model)
    if not price:
        return None
    return (tokens_in * price["input"] + tokens_out * price["output"]) / 1e6


APIS = ("openai", "anthropic", "command", "claude-code")
# "1" in the sessions of a shared server (neurolang-repl-serve --users): the
# sign-in to Claude of whoever runs it is not theirs, the provider
# claude-code is refused there.
MULTI_USER_ENV = "NEUROLANG_REPL_USERS"
TOOL_CALLING = ("text", "native")
STRATEGIES = ("react", "icl")
LANGUAGES = ("auto", "datalog")
# How hard the model thinks (``effort`` of a provider): the levels of the
# Anthropic API and of Claude Code. The servers speaking the OpenAI API
# differ in which they take (OpenAI's first three; a Qwen behind a LiteLLM
# proxy takes ``xhigh``): they say when they refuse one.
EFFORTS = ("low", "medium", "high", "xhigh", "max")


class LLMConfigError(ValueError):
    """Raised when the LLM configuration is invalid or incomplete."""


@dataclass(frozen=True)
class ProviderConfig:
    """
    An LLM provider: its API, endpoint, model and credentials.

    *api* is ``openai`` or ``anthropic``, the protocol spoken at
    *base_url*, or ``command``: *command* is then run for each request,
    reading the conversation on its standard input and writing the
    reply on its standard output; ``{system}`` in its arguments is
    replaced by the system prompt. The API key is read from the
    environment variable *api_key_env*, if any (local servers need
    none). *tool_calling* tells
    whether the ReAct agent uses the provider's ``native`` tool calls or
    the ``text`` Thought/Action/Observation protocol, which any chat
    model can follow. *requests_per_minute* spaces the requests to the
    provider's rate limit, if any. *effort* (``low``, ``medium``, ``high``,
    ``xhigh`` or ``max``) is how hard the model thinks, none leaving it to
    the model's default (see :func:`check_effort`).
    """

    name: str
    api: str
    model: str
    base_url: str = ""
    api_key_env: Optional[str] = None
    headers: dict = field(default_factory=dict)
    tool_calling: str = _PROVIDER["tool_calling"]
    max_tokens: int = _PROVIDER["max_tokens"]
    command: tuple = ()
    # dollars a million tokens, ``input`` and ``output``, if not those of
    # defaults.yaml's ``prices``
    price: Optional[dict] = None
    requests_per_minute: Optional[float] = None
    effort: Optional[str] = None

    def api_key(self) -> Optional[str]:
        """Return the API key of the provider, read from the environment."""
        if self.api == "claude-code" and os.environ.get(MULTI_USER_ENV) == "1":
            raise LLMConfigError(
                f"The LLM provider {self.name!r} uses the sign-in of the "
                "user who runs it: it is not allowed on a shared server "
                "unless an admin allows it to you (--claude-code)."
            )
        if not self.api_key_env:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise LLMConfigError(
                f"The LLM provider {self.name!r} needs an API key: set the "
                f"environment variable {self.api_key_env}."
            )
        return key


@dataclass
class AssistantConfig:
    """
    Settings of the query assistant.

    *strategy* is ``react`` (an agent exploring the engine with tools)
    or ``icl`` (a few-shot prompt, then validation and repair).
    *language* is ``auto`` or ``datalog``. *samples* above 1 generate
    several candidates and keep the one most of them agree on
    (self-consistency); without a majority, more than half of them giving the same rows, or when none
    is valid, the provider *fallback_provider* (a name in the file),
    if any, answers instead.
    *query_timeout* and *query_memory_mb* stop a query the agent runs
    after that many seconds, or when it uses that much memory: it runs in
    a child process. With *comment_rules*, the accepted query is shown
    with a comment line explaining each rule (see
    :mod:`~neurolang_apps.utils.llm.comments`). *verify_rounds* is the number
    of final answers of the ReAct agent that its verification may reject:
    each final answer is translated back into English, without the
    question, and the model judges whether that answers the question; 0
    turns the verification off. Those two requests go to the provider
    *verify_provider* (a name in the file), if any, else to the agent's:
    a smaller model checks faster than the one writing the query.
    *label_predicates* name the relations (entity, label) of the labels
    of the entities: a query naming a labelled entity by its identifier
    or IRI gets a note, to name it with its label, which its reader can
    check (only stored relations are read). *max_calls* is the most
    requests to the model of one question, all included; none for no
    limit. A question reaching it fails with its usage counted; the
    verification and the comments of rules, which it also stops, are
    skipped as for any other failure of the model. The turns of the
    provider Claude Code are bounded by *max_steps* only (they still
    count in the log, so in *monthly_calls*). A refinement is given the
    first turn of its conversation (its question and query) and the
    *history_turns* most recent ones, the one it refines included.
    """

    # Their defaults are those of defaults.yaml.
    strategy: str = _ASSISTANT["strategy"]
    language: str = _ASSISTANT["language"]
    max_steps: int = _ASSISTANT["max_steps"]
    max_repairs: int = _ASSISTANT["max_repairs"]
    few_shot_k: int = _ASSISTANT["few_shot_k"]
    history_turns: int = _ASSISTANT["history_turns"]
    samples: int = _ASSISTANT["samples"]
    fallback_provider: Optional[ProviderConfig] = None
    verify_provider: Optional[ProviderConfig] = None
    temperature: float = _ASSISTANT["temperature"]
    timeout: float = _ASSISTANT["timeout"]
    preview_rows: int = _ASSISTANT["preview_rows"]
    query_timeout: float = _ASSISTANT["query_timeout"]
    query_memory_mb: float = _ASSISTANT["query_memory_mb"]
    verify_rounds: int = _ASSISTANT["verify_rounds"]
    comment_rules: bool = _ASSISTANT["comment_rules"]
    label_predicates: list = field(
        default_factory=lambda: list(_ASSISTANT["label_predicates"])
    )
    max_calls: Optional[int] = _ASSISTANT["max_calls"]


@dataclass(frozen=True)
class FeedbackConfig:
    """
    Sharing of the questions and answers with a feedback server
    (:mod:`.feedback`): off unless *enabled*, to the server at *url*,
    signed with *user*, if given; or, with *grist_doc*, to that document
    of the Grist instance at *url*, with the API key in *api_key_env*.
    """

    enabled: bool = False
    url: str = ""
    user: str = ""
    grist_doc: str = ""
    api_key_env: str = "GRIST_API_KEY"


@dataclass
class LLMConfig:
    """The providers and the assistant settings of a configuration file."""

    providers: dict
    default_provider: str
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    path: Optional[Path] = None
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)

    def provider(self, name: Optional[str] = None) -> ProviderConfig:
        """Return the provider *name*, by default the default provider."""
        name = name or self.default_provider
        if name not in self.providers:
            available = ", ".join(sorted(self.providers)) or "none"
            raise LLMConfigError(
                f"Unknown LLM provider {name!r}. Available providers: "
                f"{available}."
            )
        return self.providers[name]


def config_path(path=None) -> Path:
    """Return the path of the configuration file to read (see the module)."""
    if path:
        return Path(path).expanduser()
    if os.environ.get(CONFIG_ENV):
        return Path(os.environ[CONFIG_ENV]).expanduser()
    user = USER_CONFIG.expanduser()
    if user.exists():
        return user
    return EXAMPLE_CONFIG


def ratings_path() -> Path:
    """Return the file keeping the ratings of the answers that are not
    shared, beside the user's configuration file."""
    return USER_CONFIG.expanduser().with_name(DEFAULTS["ratings"]["file"])


def _check_choice(value, choices, what: str):
    """Return *value*, raising LLMConfigError if it is not in *choices*."""
    if value not in choices:
        raise LLMConfigError(
            f"Invalid {what} {value!r}: expected one of {', '.join(choices)}."
        )
    return value


def _provider(name: str, entry) -> ProviderConfig:
    """Return the provider *name* described by the YAML mapping *entry*."""
    if not isinstance(entry, dict):
        raise LLMConfigError(f"Provider {name!r} must be a mapping.")
    if "api_key" in entry:
        raise LLMConfigError(
            f"Provider {name!r} has an inline api_key: put the key in an "
            "environment variable and name it with api_key_env."
        )
    required = {
        "command": ("command",), "claude-code": ("model",),
    }.get(entry.get("api"), ("base_url", "model"))
    missing = [key for key in required if not entry.get(key)]
    if missing:
        raise LLMConfigError(
            f"Provider {name!r} lacks {' and '.join(missing)}."
        )
    known = {f.name for f in fields(ProviderConfig)} - {"name"}
    unknown = sorted(set(entry) - known)
    if unknown:
        raise LLMConfigError(
            f"Provider {name!r} has unknown keys: {', '.join(unknown)}."
        )
    entry = {"api": "openai", "model": "", **entry}
    if entry["api"] == "claude-code":
        entry = {"tool_calling": "native", **entry}
    if entry.get("command"):
        entry["command"] = tuple(str(arg) for arg in entry["command"])
    provider = ProviderConfig(name=name, **entry)
    _check_choice(provider.api, APIS, f"api of provider {name!r}")
    _check_choice(
        provider.tool_calling, TOOL_CALLING,
        f"tool_calling of provider {name!r}",
    )
    if provider.api == "command" and provider.tool_calling != "text":
        raise LLMConfigError(
            f"Provider {name!r} is a command: it supports only "
            "tool_calling: text."
        )
    check_effort(provider.api, provider.effort, f"provider {name!r}")
    if provider.api == "claude-code":
        _check_claude_code(provider)
    return provider


def check_effort(api: str, effort, what: str = "the provider"):
    """Return *effort*, raising LLMConfigError unless it is none or a level
    of the five, none for a ``command``; whether *api*'s server takes it is
    for that server to say."""
    if effort is None:
        return None
    levels = () if api == "command" else EFFORTS
    if effort not in levels:
        raise LLMConfigError(
            f"Invalid effort {effort!r} of {what}: "
            + (f"expected one of {', '.join(levels)}." if levels
               else "a command has none.")
        )
    return effort


def _check_claude_code(provider: ProviderConfig) -> None:
    """Raise LLMConfigError if the ``claude-code`` *provider* is invalid."""
    name = provider.name
    if provider.tool_calling != "native":
        raise LLMConfigError(
            f"Provider {name!r} is Claude Code: it supports only "
            "tool_calling: native."
        )
    if provider.base_url or provider.command or provider.api_key_env:
        raise LLMConfigError(
            f"Provider {name!r} is Claude Code: it uses your sign-in to "
            "claude and takes no base_url, command nor api_key_env."
        )


def calls_of(calls) -> int:
    """Return the number of *calls* to a model, a whole number above 0."""
    number = calls
    if isinstance(calls, float) and calls.is_integer():
        number = int(calls)
    if isinstance(number, bool) or not isinstance(number, int) \
            or number < 1:
        raise ValueError("is a whole number of calls, above 0")
    return number


def assistant(entry) -> AssistantConfig:
    """Return the assistant settings of the YAML mapping *entry*."""
    entry = entry or {}
    known = {f.name for f in fields(AssistantConfig)}
    unknown = sorted(set(entry) - known)
    if unknown:
        raise LLMConfigError(
            f"Unknown assistant settings: {', '.join(unknown)}."
        )
    settings = AssistantConfig(**entry)
    _check_choice(settings.strategy, STRATEGIES, "strategy")
    _check_choice(settings.language, LANGUAGES, "language")
    if settings.max_calls is not None:
        try:
            settings.max_calls = calls_of(settings.max_calls)
        except ValueError as error:
            raise LLMConfigError(f"max_calls {error}.") from None
    try:
        settings.history_turns = calls_of(settings.history_turns)
    except ValueError:
        raise LLMConfigError(
            "history_turns is a whole number of turns, above 0."
        ) from None
    return settings


def parse_config(data: dict, path: Optional[Path] = None) -> LLMConfig:
    """Return the configuration described by the YAML mapping *data*."""
    if not isinstance(data, dict):
        raise LLMConfigError("The LLM configuration must be a mapping.")
    providers = {
        name: _provider(name, entry)
        for name, entry in (data.get("providers") or {}).items()
    }
    if not providers:
        raise LLMConfigError("The LLM configuration declares no provider.")
    default = data.get("default_provider") or next(iter(providers))
    try:
        feedback = FeedbackConfig(**(data.get("feedback") or {}))
    except TypeError as exc:
        raise LLMConfigError(f"Invalid feedback settings: {exc}.") from exc
    config = LLMConfig(
        providers, default, assistant(data.get("assistant")), path, feedback
    )
    config.provider()
    if config.assistant.verify_provider is not None:
        config.assistant.verify_provider = config.provider(
            config.assistant.verify_provider
        )
    if config.assistant.fallback_provider is not None:
        config.assistant.fallback_provider = config.provider(
            config.assistant.fallback_provider
        )
    return config


def load_config(path=None) -> LLMConfig:
    """Read the configuration file (see :func:`config_path`)."""
    path = config_path(path)
    try:
        with open(path, encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
    except OSError as exc:
        raise LLMConfigError(
            f"Cannot read the LLM configuration {path}: {exc.strerror}."
        ) from exc
    except yaml.YAMLError as exc:
        raise LLMConfigError(
            f"Invalid YAML in the LLM configuration {path}: {exc}"
        ) from exc
    return parse_config(data, path)
