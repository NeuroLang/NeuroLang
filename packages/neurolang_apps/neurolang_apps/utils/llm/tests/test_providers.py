import json
import sys

import httpx
import pytest

from ..config import ProviderConfig
from ..providers import (
    LLMError,
    ToolCall,
    make_client,
    render_conversation,
)

TOOLS = [{
    "name": "check_query", "description": "Check a query.",
    "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}},
    },
}]

CONVERSATION = [
    {"role": "system", "content": "You write queries."},
    {"role": "user", "content": "Which studies mention pain?"},
    {"role": "assistant", "content": "Let me check.", "tool_calls": [
        ToolCall("c1", "check_query", {"query": "ans(s) :- study(s)"}),
        ToolCall("c2", "check_query", {"query": "ans(s) :- x(s)"}),
    ]},
    {"role": "tool", "tool_call_id": "c1", "name": "check_query",
     "content": "valid"},
    {"role": "tool", "tool_call_id": "c2", "name": "check_query",
     "content": "invalid"},
]


def client(api, handler, monkeypatch, **options):
    """Return a client of *api* whose requests *handler* answers."""
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    provider = ProviderConfig(
        "test", api, "model-x", "https://llm.test/v1",
        api_key_env="TEST_LLM_KEY", headers={"X-Title": "NeuroLang"},
        **options,
    )
    return make_client(provider, transport=httpx.MockTransport(handler))


def test_openai_request_and_tool_calls(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": None, "tool_calls": [{
                "id": "c3", "type": "function", "function": {
                    "name": "run_query",
                    "arguments": '{"query": "ans(s) :- study(s)"}',
                },
            }]}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        })

    reply = client("openai", handler, monkeypatch).complete(
        CONVERSATION, TOOLS, 0.2
    )
    assert seen["url"] == "https://llm.test/v1/chat/completions"
    assert seen["headers"]["authorization"] == "Bearer secret"
    assert seen["headers"]["x-title"] == "NeuroLang"
    body = seen["body"]
    assert body["model"] == "model-x" and body["temperature"] == 0.2
    assert body["messages"][0] == {
        "role": "system", "content": "You write queries."
    }
    call = body["messages"][2]["tool_calls"][0]
    assert call["function"]["name"] == "check_query"
    assert json.loads(call["function"]["arguments"]) == {
        "query": "ans(s) :- study(s)"
    }
    assert body["messages"][3] == {
        "role": "tool", "tool_call_id": "c1", "content": "valid"
    }
    assert body["tools"][0]["function"]["name"] == "check_query"
    assert reply.text == ""
    assert reply.tool_calls == [
        ToolCall("c3", "run_query", {"query": "ans(s) :- study(s)"})
    ]
    assert "cache_control" not in body
    assert reply.usage == {"input": 12, "output": 3, "cached": 0}


def test_openrouter_caches_the_prompts_of_claude(monkeypatch):
    """OpenRouter is asked to cache Claude's prompts, and says how much."""
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ans(s)"}}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 3,
                      "prompt_tokens_details": {"cached_tokens": 1000}},
        })

    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    provider = ProviderConfig(
        "openrouter", "openai", "anthropic/claude-sonnet-5.5",
        "https://openrouter.test/api/v1", api_key_env="TEST_LLM_KEY",
    )
    llm = make_client(provider, transport=httpx.MockTransport(handler))
    reply = llm.complete(CONVERSATION)
    assert bodies[0]["cache_control"] == {"type": "ephemeral"}
    assert reply.usage == {"input": 1200, "output": 3, "cached": 1000}


def test_openrouter_marks_each_system_message_of_claude_for_the_cache(
    monkeypatch,
):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}], "usage": {},
        })

    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    for model in ("anthropic/claude-sonnet-5.5", "google/gemma"):
        provider = ProviderConfig(
            "openrouter", "openai", model, "https://openrouter.test/api/v1",
            api_key_env="TEST_LLM_KEY",
        )
        chat = make_client(provider, transport=httpx.MockTransport(handler))
        chat.complete([
            {"role": "system", "content": "The predicates."},
            {"role": "system", "content": "The task."},
            {"role": "user", "content": "Go."},
        ])
    cached = {"type": "ephemeral"}
    assert [m["content"] for m in bodies[0]["messages"][:2]] == [
        [{"type": "text", "text": "The predicates.", "cache_control": cached}],
        [{"type": "text", "text": "The task.", "cache_control": cached}],
    ]
    assert bodies[0]["messages"][2]["content"] == "Go."
    assert bodies[1]["messages"][0]["content"] == (
        "The predicates.\n\nThe task."
    )  # one system message for the others (one_system_message)


def test_anthropic_caches_each_system_message_apart(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })

    client("anthropic", handler, monkeypatch).complete([
        {"role": "system", "content": "The predicates."},
        {"role": "system", "content": "The task."},
        {"role": "user", "content": "Go."},
    ])
    cached = {"type": "ephemeral"}
    assert seen["body"]["system"] == [
        {"type": "text", "text": "The predicates.", "cache_control": cached},
        {"type": "text", "text": "The task.", "cache_control": cached},
    ]


def test_anthropic_request_and_tool_calls(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "content": [
                {"type": "text", "text": "Running it."},
                {"type": "tool_use", "id": "t1", "name": "run_query",
                 "input": {"query": "ans(s) :- study(s)"}},
            ],
            "usage": {"input_tokens": 20, "output_tokens": 4},
        })

    reply = client("anthropic", handler, monkeypatch).complete(
        CONVERSATION, TOOLS
    )
    assert seen["url"] == "https://llm.test/v1/messages"
    assert seen["headers"]["x-api-key"] == "secret"
    assert seen["headers"]["anthropic-version"]
    body = seen["body"]
    cached = {"type": "ephemeral"}
    assert body["system"] == [
        {"type": "text", "text": "You write queries.", "cache_control": cached}
    ]
    assert [m["role"] for m in body["messages"]] == [
        "user", "assistant", "user"
    ]
    assert body["messages"][0]["content"] == "Which studies mention pain?"
    assistant = body["messages"][1]["content"]
    assert assistant[0] == {"type": "text", "text": "Let me check."}
    assert assistant[1]["type"] == "tool_use"
    results = body["messages"][2]["content"]
    assert [r["tool_use_id"] for r in results] == ["c1", "c2"]
    # The conversation so far is cached at its last block, for the next
    # request of the assistant to read it from the cache.
    assert "cache_control" not in results[0]
    assert results[1]["cache_control"] == cached
    assert body["tools"][0]["input_schema"]["type"] == "object"
    assert "temperature" not in body
    assert reply.text == "Running it."
    assert reply.tool_calls[0].arguments == {"query": "ans(s) :- study(s)"}
    assert reply.usage == {"input": 20, "output": 4, "cached": 0}


def test_anthropic_reply_blocks_are_sent_back_unchanged(monkeypatch):
    """Thinking blocks go back with the tool calls they came with."""
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "t1", "name": "check_query",
         "input": {"query": "ans(s) :- study(s)"}},
    ]
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={
            "content": blocks, "usage": {"input_tokens": 1, "output_tokens": 1},
        })

    llm = client("anthropic", handler, monkeypatch)
    reply = llm.complete(CONVERSATION[:2], TOOLS)
    assert reply.blocks == blocks
    llm.complete(CONVERSATION[:2] + [
        {"role": "assistant", "content": reply.text,
         "tool_calls": reply.tool_calls, "blocks": reply.blocks},
        {"role": "tool", "tool_call_id": "t1", "name": "check_query",
         "content": "valid"},
    ], TOOLS)
    assert bodies[1]["messages"][1] == {"role": "assistant", "content": blocks}


def test_anthropic_cached_tokens_are_counted(monkeypatch):
    """The tokens read from or written to the cache count as input."""
    def handler(request):
        body = json.loads(request.content)
        # A question alone is a string, sent as a block to be marked.
        assert body["messages"] == [{"role": "user", "content": [{
            "type": "text", "text": "Which studies mention pain?",
            "cache_control": {"type": "ephemeral"},
        }]}]
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "ans(s)"}],
            "usage": {"input_tokens": 5, "output_tokens": 2,
                      "cache_read_input_tokens": 1000,
                      "cache_creation_input_tokens": 200},
        })

    reply = client("anthropic", handler, monkeypatch).complete(
        CONVERSATION[:2]
    )
    assert reply.usage == {"input": 1205, "output": 2, "cached": 1000}


def test_invalid_tool_arguments_are_kept(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {
            "content": "", "tool_calls": [{"id": "c", "function": {
                "name": "run_query", "arguments": "{not json",
            }}],
        }}]})

    reply = client("openai", handler, monkeypatch).complete(CONVERSATION)
    assert reply.tool_calls[0].arguments == {"_invalid": "{not json"}


@pytest.mark.parametrize("response, message", [
    (httpx.Response(401, text="bad key"), "HTTP 401: bad key"),
    (httpx.Response(200, json={"nothing": 1}), "unexpected reply"),
    (httpx.Response(200, text="<html>"), "unexpected reply"),
])
def test_errors(monkeypatch, response, message):
    chat = client("openai", lambda request: response, monkeypatch)
    with pytest.raises(LLMError, match=message):
        chat.complete(CONVERSATION)


def test_connection_errors(monkeypatch):
    def unreachable(request):
        raise httpx.ConnectError("refused")

    def slow(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(LLMError, match="cannot reach"):
        client("openai", unreachable, monkeypatch).complete(CONVERSATION)
    with pytest.raises(LLMError, match="timed out"):
        client("anthropic", slow, monkeypatch).complete(CONVERSATION)


def test_render_conversation():
    text = render_conversation(CONVERSATION[:2], with_system=True)
    assert text == "You write queries.\n\nWhich studies mention pain?"
    messages = [
        CONVERSATION[0], CONVERSATION[1],
        {"role": "assistant", "content": "Action: list_predicates"},
        {"role": "user", "content": "Observation: study(c0)"},
    ]
    text = render_conversation(messages, with_system=False)
    assert "You write queries." not in text
    assert "ASSISTANT:\nAction: list_predicates" in text
    assert "USER:\nObservation: study(c0)" in text
    assert text.endswith("without the ASSISTANT: header.")


def command_provider(script, *extra):
    """Return a provider running the Python *script*."""
    return ProviderConfig(
        "cmd", "command", "", command=(sys.executable, "-c", script, *extra),
    )


def test_command_client_reads_stdin_and_substitutes_the_system_prompt():
    script = (
        "import sys; print('system=' + sys.argv[1]); "
        "print('input=' + sys.stdin.read())"
    )
    chat = make_client(command_provider(script, "{system}"))
    reply = chat.complete(CONVERSATION[:2])
    assert reply.text == (
        "system=You write queries.\ninput=Which studies mention pain?"
    )


def test_command_client_without_placeholder_sends_the_system_prompt():
    chat = make_client(command_provider(
        "import sys; print(sys.stdin.read())"
    ))
    assert chat.complete(CONVERSATION[:2]).text.startswith(
        "You write queries."
    )


def test_command_client_errors():
    failing = make_client(command_provider(
        "import sys; sys.stderr.write('no login'); sys.exit(3)"
    ))
    with pytest.raises(LLMError, match="status 3: no login"):
        failing.complete(CONVERSATION[:2])
    missing = make_client(ProviderConfig(
        "cmd", "command", "", command=("neurolang-no-such-command",)
    ))
    with pytest.raises(LLMError, match="command not found"):
        missing.complete(CONVERSATION[:2])


def test_command_client_retries_os_errors(monkeypatch):
    from .. import providers

    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        raise OSError(8, "Exec format error")

    monkeypatch.setattr(providers.subprocess, "run", flaky)
    monkeypatch.setattr(providers, "COMMAND_RETRY_SECONDS", 0)
    chat = make_client(command_provider("print(1)"))
    with pytest.raises(LLMError, match="Exec format error"):
        chat.complete(CONVERSATION[:2])
    assert len(calls) == providers.COMMAND_ATTEMPTS


def test_rate_limits_are_retried(monkeypatch):
    from .. import providers

    replies = [
        httpx.Response(429, headers={"retry-after": "0"}, text="slow down"),
        httpx.Response(503, text="busy"),
        httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        ),
    ]
    waits = []
    monkeypatch.setattr(providers.time, "sleep", waits.append)
    chat = client("openai", lambda request: replies.pop(0), monkeypatch)
    assert chat.complete(CONVERSATION).text == "ok"
    assert waits == [1.0, 4.0]


def test_rate_limit_error_after_the_last_attempt(monkeypatch):
    from .. import providers

    monkeypatch.setattr(providers.time, "sleep", lambda seconds: None)
    chat = client(
        "openai", lambda request: httpx.Response(429, text="limit"),
        monkeypatch,
    )
    with pytest.raises(LLMError, match="HTTP 429: limit"):
        chat.complete(CONVERSATION)


def test_requests_are_paced(monkeypatch):
    from .. import providers

    waits = []
    monkeypatch.setattr(providers.time, "sleep", waits.append)
    chat = client(
        "openai",
        lambda request: httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        ),
        monkeypatch, requests_per_minute=30,
    )
    chat.complete(CONVERSATION)
    chat.complete(CONVERSATION)
    assert len(waits) == 1 and 1.9 < waits[0] <= 2.0


def test_openai_reply_tells_the_cost_the_provider_tells(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3,
                      "cost": 0.0021},
        })

    reply = client("openai", handler, monkeypatch).complete(
        CONVERSATION, TOOLS, 0.2)
    assert reply.usage["cost"] == 0.0021


@pytest.mark.parametrize("api, field, body_of", [
    ("openai", "reasoning_effort", lambda b: b.get("reasoning_effort")),
    ("anthropic", "output_config", lambda b: b.get("output_config")),
])
def test_effort_is_sent_only_when_set(monkeypatch, api, field, body_of):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        if api == "anthropic":
            return httpx.Response(200, json={
                "content": [{"type": "text", "text": "ok"}], "usage": {}})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}], "usage": {}})

    for effort in (None, "high"):
        client(api, handler, monkeypatch, effort=effort).complete(
            CONVERSATION, TOOLS, 0.0)
    assert field not in bodies[0]
    assert body_of(bodies[1]) == ("high" if api == "openai"
                                  else {"effort": "high"})


@pytest.mark.parametrize("model, system_messages", [
    ("qwen-3.8-27b", 1), ("anthropic/claude-sonnet-5.5", 2),
])
def test_open_models_get_one_system_message(
    monkeypatch, model, system_messages
):
    """Consecutive system messages that start a conversation are sent as
    one to a model whose chat template takes no other (Qwen behind
    LiteLLM); Claude's are kept apart for its cache."""
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
        })

    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    provider = ProviderConfig(
        "p", "openai", model, "https://llm.test/v1",
        api_key_env="TEST_LLM_KEY",
    )
    llm = make_client(provider, transport=httpx.MockTransport(handler))
    llm.complete([
        {"role": "system", "content": "engine"},
        {"role": "system", "content": "check"},
        {"role": "user", "content": "question"},
    ])
    roles = [m["role"] for m in bodies[0]["messages"]]
    assert roles.count("system") == system_messages
    assert roles[-1] == "user"
