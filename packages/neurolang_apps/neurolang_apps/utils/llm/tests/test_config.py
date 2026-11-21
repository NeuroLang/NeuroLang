import json

import pytest

import re
from pathlib import Path

import yaml

from ..config import (
    CONFIG_ENV,
    DEFAULTS,
    DEFAULTS_FILE,
    AssistantConfig,
    ProviderConfig,
    EXAMPLE_CONFIG,
    LLMConfigError,
    config_path,
    for_engine,
    load_config,
    parse_config,
)

PROVIDERS = {
    "providers": {
        "remote": {
            "api": "openai", "base_url": "https://llm.test/v1",
            "model": "m", "api_key_env": "TEST_LLM_KEY",
        },
        "local": {"base_url": "http://localhost:1/v1", "model": "small"},
    }
}


def test_example_configuration_is_valid():
    config = load_config(EXAMPLE_CONFIG)
    assert config.default_provider == "albert"
    assert config.provider().model == "gemma-4-31b-it"
    assert {
        "openrouter", "albert", "anthropic", "claude-code", "albert-deepseek",
        "openrouter-gemma", "openrouter-deepseek",
    } <= set(
        config.providers
    )
    assert config.providers["albert"].base_url == (
        "https://albert.api.etalab.gouv.fr/v1"
    )
    assert config.providers["claude-code"].api == "command"
    assert config.assistant.strategy == "react"
    # The example quotes the defaults: they agree.
    for name, value in yaml.safe_load(EXAMPLE_CONFIG.read_text())[
            "assistant"].items():
        assert DEFAULTS["assistant"][name] == value, name


def test_the_defaults_are_those_of_the_defaults_file():
    defaults = yaml.safe_load(DEFAULTS_FILE.read_text())
    assert defaults["assistant"]["max_steps"] == 16
    assistant = for_engine(AssistantConfig(), {})
    for name, value in defaults["assistant"].items():
        assert getattr(assistant, name) == value, name
    provider = ProviderConfig("p", "openai", "m")
    for name, value in defaults["provider"].items():
        assert getattr(provider, name) == value, name
    assert parse_config(PROVIDERS).assistant == AssistantConfig()


def test_the_time_limits_are_the_user_s_then_the_engine_s_then_the_default():
    engine = {"assistant_query_timeout": 300, "assistant_check_timeout": 180}
    # Unset: the engine's, else the defaults.
    assert AssistantConfig().query_timeout is None
    resolved = for_engine(AssistantConfig(), engine)
    assert (resolved.query_timeout, resolved.check_timeout) == (300, 180)
    plain = for_engine(AssistantConfig(), {})
    assert (plain.query_timeout, plain.check_timeout) == (
        DEFAULTS["assistant"]["query_timeout"],
        DEFAULTS["assistant"]["check_timeout"],
    )
    # Set by the configuration file, or by the caller: theirs, 0 included
    # (no limit), the other one still the engine's.
    data = {**PROVIDERS, "assistant": {"query_timeout": 45}}
    given = for_engine(parse_config(data).assistant, engine)
    assert (given.query_timeout, given.check_timeout) == (45, 180)
    assert for_engine(AssistantConfig(check_timeout=0), engine)\
        .check_timeout == 0
    # Resolving again changes nothing.
    assert for_engine(resolved, {}) == resolved


def test_the_docs_quote_the_defaults():
    docs = Path(__file__).parents[6] / "doc" / "query_assistant.rst"
    if not docs.exists():  # not a checkout
        return
    block = docs.read_text().split("    assistant:\n", 1)[1]
    quoted = dict(re.findall(r"^      (\w+): ([^#\n]+?)\s*(?:#.*)?$",
                             block.split("\n\n", 1)[0], re.M))
    assert quoted
    for name, text in quoted.items():
        assert DEFAULTS["assistant"][name] == yaml.safe_load(text), name


def test_lookup_order(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(CONFIG_ENV, raising=False)
    assert config_path() == EXAMPLE_CONFIG
    user = tmp_path / ".config" / "neurolang" / "llm.yaml"
    user.parent.mkdir(parents=True)
    user.write_text("")
    assert config_path() == user
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "env.yaml"))
    assert config_path() == tmp_path / "env.yaml"
    assert config_path(tmp_path / "x.yaml") == tmp_path / "x.yaml"


def test_default_provider_is_the_first():
    config = parse_config(PROVIDERS)
    assert config.provider().name == "remote"
    assert config.provider("local").api == "openai"
    assert config.provider("local").api_key() is None


def test_api_key_from_environment(monkeypatch):
    provider = parse_config(PROVIDERS).provider()
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="TEST_LLM_KEY"):
        provider.api_key()
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    assert provider.api_key() == "secret"


def test_inline_api_key_is_rejected():
    data = {"providers": {"p": {
        "base_url": "https://x/v1", "model": "m", "api_key": "secret",
    }}}
    with pytest.raises(LLMConfigError, match="api_key_env"):
        parse_config(data)


@pytest.mark.parametrize("entry, message", [
    ({"model": "m"}, "lacks base_url"),
    ({"base_url": "u", "model": "m", "api": "soap"}, "Invalid api"),
    ({"base_url": "u", "model": "m", "colour": 1}, "unknown keys: colour"),
    ({"api": "command"}, "lacks command"),
    ({"api": "command", "command": ["x"], "tool_calling": "native"},
     "only tool_calling: text"),
])
def test_invalid_providers(entry, message):
    with pytest.raises(LLMConfigError, match=message):
        parse_config({"providers": {"p": entry}})


def test_unknown_provider_lists_the_available_ones():
    with pytest.raises(LLMConfigError, match="Available providers: local"):
        parse_config(PROVIDERS).provider("nope")
    with pytest.raises(LLMConfigError, match="Unknown LLM provider"):
        parse_config({**PROVIDERS, "default_provider": "nope"})


def test_fallback_provider_is_resolved():
    config = parse_config(
        {**PROVIDERS, "assistant": {"fallback_provider": "local"}}
    )
    assert config.assistant.fallback_provider == config.provider("local")
    assert parse_config(PROVIDERS).assistant.fallback_provider is None
    with pytest.raises(LLMConfigError, match="Unknown LLM provider 'nope'"):
        parse_config({**PROVIDERS, "assistant": {"fallback_provider": "nope"}})


def test_invalid_assistant_settings():
    with pytest.raises(LLMConfigError, match="Invalid strategy"):
        parse_config({**PROVIDERS, "assistant": {"strategy": "guess"}})
    with pytest.raises(LLMConfigError, match="Unknown assistant settings"):
        parse_config({**PROVIDERS, "assistant": {"steps": 3}})


def test_unreadable_and_invalid_files(tmp_path):
    with pytest.raises(LLMConfigError, match="Cannot read"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("providers: [")
    with pytest.raises(LLMConfigError, match="Invalid YAML"):
        load_config(bad)


def test_the_dollars_of_an_anthropic_model_are_its_list_price():
    from ..config import cost

    assert cost("claude-opus-5-5", 1_000_000, 100_000, provider="anthropic") \
        == pytest.approx(6.0)
    assert cost("claude-opus-5-5", 1_000_000, 100_000) is None  # no provider
    assert cost("claude-haiku-5-5", 1000, 100, {"input": 0, "output": 0}) == 0
    assert cost("a-model-without-a-price", 1000, 100) is None


def test_the_prices_of_the_environment_win_over_the_defaults(monkeypatch):
    from ..config import PRICES_ENV, cost

    monkeypatch.setenv(PRICES_ENV, json.dumps({
        "anthropic": {"claude-opus-5-5": {"input": 1, "output": 2}},
        "openrouter": {"claude-opus-5-5": {"input": 5, "output": 5}},
        "*": {"mine": {"input": 3, "output": 3}}}))
    both = (1_000_000, 1_000_000)
    assert cost("claude-opus-5-5", *both, provider="anthropic") == 3
    assert cost("claude-opus-5-5", *both, provider="openrouter") == 10
    assert cost("mine", 1_000_000, 0, provider="albert") == 3  # any
    assert cost("claude-haiku-5-5", 1_000_000, 0, provider="anthropic") \
        == pytest.approx(0.1)


@pytest.mark.parametrize("entry, ok", [
    ({"api": "anthropic", "base_url": "https://x", "model": "m",
      "effort": "xhigh"}, True),
    ({"api": "claude-code", "model": "sonnet", "effort": "max"}, True),
    ({"api": "openai", "base_url": "https://x", "model": "m",
      "effort": "high"}, True),
    ({"api": "openai", "base_url": "https://x", "model": "m",
      "effort": "xhigh"}, True),  # the server says if it takes it
    ({"api": "openai", "base_url": "https://x", "model": "m",
      "effort": "enormous"}, False),
    ({"api": "claude-code", "model": "sonnet", "effort": "fast"}, False),
    ({"api": "command", "command": ["c"], "effort": "low"}, False),
])
def test_the_effort_of_a_provider_is_checked(entry, ok):
    config = {"providers": {"p": entry}}
    if ok:
        assert parse_config(config).provider("p").effort == entry["effort"]
    else:
        with pytest.raises(LLMConfigError, match="effort"):
            parse_config(config)
