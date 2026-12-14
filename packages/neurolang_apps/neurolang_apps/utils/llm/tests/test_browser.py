"""Tests of the assistant of a page with its visitor's key, and of the
queries of the LLM validation where there are no threads."""

import sys

from ..browser import browser_config
from ..config import ProviderConfig
from ..validation import in_child, _with_timeout


def test_queries_run_inline_where_there_are_no_threads_nor_processes(
    monkeypatch,
):
    monkeypatch.setattr(sys, "platform", "emscripten")

    def no_threads(*args, **kwargs):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr("threading.Thread.start", no_threads)
    assert _with_timeout(lambda: 42, 5.0) == 42
    assert in_child(lambda: 43, 5.0, 1024.0) == 43


def test_the_anthropic_preset_leaves_room_for_thinking():
    provider = browser_config("anthropic", "key").provider()
    assert provider.max_tokens == 16000
    assert browser_config("openai", "key").provider().max_tokens == (
        ProviderConfig.max_tokens
    )


def test_the_timeout_of_a_request_is_the_given_one():
    from ..config import AssistantConfig

    assert browser_config("openai", "key", timeout=180).assistant.timeout \
        == 180
    assert browser_config("openai", "key").assistant.timeout \
        == AssistantConfig().timeout
