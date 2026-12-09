import pytest

from ..agent import (
    IclAgent,
    Previous,
    ReactAgent,
    Toolbox,
    extract_query,
    make_agent,
    parse_text_action,
    parse_verdict,
)
from ..context import EngineContext
from ..providers import LLMError, Reply
from .fakes import ScriptedClient, assistant_config, provider

PAIN_DATALOG = "ans(s) :- mentions(s, 'pain')"


def agent(nl, cls, replies, language="datalog", tool_calling="text",
          **options):
    """Return an agent of *cls* answered by the scripted *replies*."""
    steps = []
    instance = cls(
        nl, provider(tool_calling), assistant_config(**options), language,
        client=ScriptedClient(replies), on_step=steps.append,
    )
    return instance, steps


def fenced(query, language="datalog"):
    return f"```{language}\n{query}\n```\nStudies about pain."


def test_extract_query():
    assert extract_query(fenced(PAIN_DATALOG), "datalog") == PAIN_DATALOG
    text = f"```\n{PAIN_DATALOG}\n```"
    assert extract_query(text, "datalog") == PAIN_DATALOG
    both = f"```python\nx = 1\n```\n```datalog\n{PAIN_DATALOG}\n```"
    assert extract_query(both, "datalog") == PAIN_DATALOG
    assert extract_query("I cannot answer that.", "datalog") is None


@pytest.mark.parametrize("text, name, arguments", [
    (
        'Thought: look\nAction: describe_predicate\n'
        'Action Input: {"name": "study"}',
        "describe_predicate", {"name": "study"},
    ),
    (
        "Thought: list\nAction: `list_predicates`\nAction Input: {}\n"
        "Observation: made up",
        "list_predicates", {},
    ),
    (
        'Thought: done\nFinal Answer: {"query": "ans(s) :- study(s)", '
        '"explanation": "all"}',
        "final_answer", {"query": "ans(s) :- study(s)", "explanation": "all"},
    ),
    (
        fenced(PAIN_DATALOG), "final_answer",
        {"query": PAIN_DATALOG, "explanation": ""},
    ),
    (
        'Action: check_query\nAction Input: {"query": "a\\nb"}',
        "check_query", {"query": "a\nb"},
    ),
    (
        'Action: check_query\nAction Input: {\n  "query": "a\nb"\n}',
        "check_query", {"query": "a\nb"},
    ),
])
def test_parse_text_action(text, name, arguments):
    action = parse_text_action(text, "datalog")
    assert not action.error
    assert (action.name, action.arguments) == (name, arguments)


def test_parse_text_action_errors():
    assert "no action" in parse_text_action("Hmm.", "datalog").error
    action = parse_text_action(
        "Action: check_query\nAction Input: query=x", "datalog"
    )
    assert "not a JSON object" in action.error
    action = parse_text_action(
        'Action: check_query\nAction Input: {"query": "ans(s', "datalog"
    )
    assert 'Action Input: {"query": "ans(s) :- study(s)"}' in action.error


def test_react_reply_cut_at_token_limit(nl):
    loop = "Thought: write it\nAction: final_answer\nAction Input: " + (
        '{"query": "ans(s) :- mentions(s, \'pain\')' + ", (s == s)" * 50
    )
    replies = [
        Reply(loop, usage={"input": 10, "output": 2048}),
        f'Action: final_answer\nAction Input: {{"query": "{PAIN_DATALOG}"}}',
    ]
    react, steps = agent(nl, ReactAgent, replies, language="datalog")
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert "cut at 2048 tokens" in steps[0].observation
    messages = react.client.requests[1]["messages"]
    assert messages[-2] == {"role": "assistant", "content": "write it"}


def test_react_empty_reply_is_asked_again(nl):
    replies = [
        "",
        f'Action: final_answer\nAction Input: {{"query": "{PAIN_DATALOG}"}}',
    ]
    react, steps = agent(nl, ReactAgent, replies, language="datalog")
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert result.calls == 2 and len(steps) == 1
    assert react.client.requests[0] == react.client.requests[1]


def test_icl_first_answer(nl):
    icl, steps = agent(nl, IclAgent, [fenced(PAIN_DATALOG)])
    result = icl.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert result.explanation == "Studies about pain."
    assert result.calls == 1 and result.usage == {"input": 10, "output": 5}
    assert [s.observation for s in steps] == ["valid"]
    system = icl.client.requests[0]["messages"][0]["content"]
    assert "NeuroLang Datalog" in system
    assert "fenced code block" in system


def test_icl_repairs_the_query(nl):
    wrong = "ans(s) :- mention(s, 'pain')"
    icl, steps = agent(nl, IclAgent, [fenced(wrong), fenced(PAIN_DATALOG)])
    result = icl.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert "did you mean mentions" in steps[0].observation
    repair = icl.client.requests[1]["messages"][-1]["content"]
    assert wrong in repair and "did you mean mentions" in repair


def test_icl_gives_up_after_the_repairs(nl):
    wrong = fenced("ans(s) :- mention(s, 'pain')", "datalog")
    icl, _ = agent(nl, IclAgent, [wrong] * 3, language="datalog")
    result = icl.run("Which studies mention pain?")
    assert not result.valid and result.calls == 3
    assert "did you mean mentions" in result.error
    assert result.query == "ans(s) :- mention(s, 'pain')"


def test_icl_without_query(nl):
    icl, _ = agent(nl, IclAgent, ["These predicates cannot answer it."])
    result = icl.run("What is the weather?")
    assert not result.valid and "cannot answer" in result.error


def test_icl_self_consistency_votes_on_the_results(nl):
    replies = [
        fenced("ans(s) :- mentions(s, 'pain')", "datalog"),
        fenced("ans(s) :- mentions(s, 'chronic pain')", "datalog"),
        fenced("ans(x) :- study(x), mentions(x, 'pain')", "datalog"),
    ]
    icl, _ = agent(nl, IclAgent, replies, language="datalog", samples=3)
    result = icl.run("Which studies mention pain?")
    assert result.valid and result.query == "ans(s) :- mentions(s, 'pain')"
    assert result.calls == 3
    assert all(r["temperature"] >= 0.7 for r in icl.client.requests)


def react_answer(query):
    return f'Action: final_answer\nAction Input: {{"query": "{query}"}}'


def test_react_samples_vote_on_the_rows(nl):
    replies = [
        react_answer("ans(s) :- mentions(s, 'chronic pain')"),
        react_answer(PAIN_DATALOG),
        react_answer("ans(x) :- study(x), mentions(x, 'pain')"),
    ]
    react, steps = agent(
        nl, ReactAgent, replies, language="datalog", samples=3
    )
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert result.calls == 3 and result.usage["input"] == 30
    assert all(r["temperature"] >= 0.7 for r in react.client.requests)
    assert "fallback" not in [s.action for s in steps]


def test_no_majority_asks_the_fallback_provider(nl):
    replies = [
        react_answer(PAIN_DATALOG),
        react_answer("ans(s) :- mentions(s, 'chronic pain')"),
        "no action",
    ]
    fallback = ScriptedClient([react_answer(PAIN_DATALOG)])
    react, steps = agent(
        nl, ReactAgent, replies, language="datalog", samples=3,
        fallback_provider=provider(), max_steps=1,
    )
    react.fallback_client = fallback
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert result.calls == 4 and result.usage["input"] == 40
    assert fallback.requests[0]["temperature"] == 0.0
    step = next(s for s in steps if s.action == "fallback")
    assert step.arguments == {"provider": "fake", "voted": PAIN_DATALOG}
    assert step in result.steps


def test_a_failed_request_asks_the_fallback_provider(nl):
    react, steps = agent(
        nl, ReactAgent, [], language="datalog",
        fallback_provider=provider(),
    )
    react.client.complete = lambda *args: (_ for _ in ()).throw(
        LLMError("fake: HTTP 503")
    )
    react.fallback_client = ScriptedClient([react_answer(PAIN_DATALOG)])
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert [s.action for s in steps] == ["fallback", "final_answer"]
    assert steps[0].arguments["voted"] == ""


def test_react_text_protocol(nl):
    replies = [
        'Thought: find the term\nAction: search_values\nAction Input: '
        '{"predicate": "mentions", "column": "c1", "pattern": "pain"}',
        "Thought: try\nAction: final_answer\nAction Input: "
        '{"query": "ans(s) :- mention(s, \'pain\')", '
        '"explanation": "x"}',
        "I should give an action.",
        "Thought: run it\nAction: run_query\nAction Input: "
        '{"query": "ans(s) :- mentions(s, \'pain\')"}',
        'Action: final_answer\nAction Input: {"query": '
        '"ans(s) :- mentions(s, \'pain\')", '
        '"explanation": "Studies mentioning pain."}',
    ]
    react, steps = agent(nl, ReactAgent, replies, max_steps=6)
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert result.explanation == "Studies mentioning pain."
    assert [s.action for s in steps] == [
        "search_values", "final_answer", "", "run_query", "final_answer",
    ]
    assert "mentions(2, 'chronic pain')" in steps[0].observation
    assert "rejected" in steps[1].observation
    assert "no action" in steps[2].observation
    assert "1 rows" in steps[3].observation
    messages = react.client.requests[-1]["messages"]
    assert "Action Input:" in messages[0]["content"]
    assert messages[2]["role"] == "assistant"
    assert messages[3]["content"].startswith("Observation: Facts")
    assert react.client.requests[0]["tools"] is None


def test_react_native_tools(nl):
    replies = [
        [("describe_predicate", {"name": "mentions"}),
         ("search_values", {"predicate": "mentions", "column": "c1",
                            "pattern": "fear"})],
        [("final_answer", {"query": PAIN_DATALOG, "explanation": "pain"})],
    ]
    react, steps = agent(
        nl, ReactAgent, replies, language="datalog", tool_calling="native"
    )
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert [s.action for s in steps] == [
        "describe_predicate", "search_values", "final_answer"
    ]
    request = react.client.requests[1]
    assert request["tools"][0]["name"] == "list_predicates"
    assert "Action Input" not in request["messages"][0]["content"]
    assert [m["role"] for m in request["messages"]] == [
        "system", "user", "assistant", "tool", "tool"
    ]
    assert request["messages"][4]["content"].startswith("Facts with")


def test_react_native_text_answer(nl):
    replies = ["Let me think.", fenced(PAIN_DATALOG, "datalog")]
    react, steps = agent(
        nl, ReactAgent, replies, language="datalog", tool_calling="native"
    )
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert [s.action for s in steps] == ["answer", "final_answer"]


def test_react_tool_errors(nl):
    replies = [
        [("teleport", {})],
        [("describe_predicate", {"nme": "study"})],
        [("search_values", {"predicate": "nothing", "column": "c0",
                            "pattern": "x"})],
        [("check_query", {"query": "ans(s) :- mention(s, 'pain')"})],
    ]
    react, steps = agent(
        nl, ReactAgent, replies, language="datalog", tool_calling="native"
    )
    result = react.run("Which studies mention pain?")
    assert not result.valid and "No valid query after 4 steps" in result.error
    assert result.query == "ans(s) :- mention(s, 'pain')"
    observations = [s.observation for s in steps]
    assert observations[0].startswith("Unknown tool 'teleport'")
    assert observations[1].startswith("Wrong arguments for describe_predicate")
    assert "Unknown predicate 'nothing'" in observations[2]
    assert "did you mean mentions" in observations[3]


def test_react_truncates_observations(nl):
    nl.add_tuple_set([(i, "x" * 50) for i in range(500)], name="big")
    replies = [
        [("run_query", {"query": "ans(a, b) :- big(a, b)"})],
        [("final_answer", {"query": "ans(a, b) :- big(a, b)"})],
    ]
    react, steps = agent(
        nl, ReactAgent, replies, language="datalog", tool_calling="native",
        preview_rows=100,
    )
    assert react.run("Show big").valid
    assert "more characters)" in steps[0].observation


def test_make_agent(nl):
    config = assistant_config(strategy="icl")
    client = ScriptedClient([])
    assert isinstance(
        make_agent(nl, provider(), config, "datalog", client=client), IclAgent
    )
    assert isinstance(
        make_agent(nl, provider(), config, "datalog", "react", client=client),
        ReactAgent,
    )


def test_examples_and_description_can_be_given(nl):
    from ..examples import Example

    examples = [Example("Which studies?", {"datalog": "ans(s) :- study(s)"})]
    icl = IclAgent(
        nl, provider(), assistant_config(), "datalog",
        engine_name="not-registered", client=ScriptedClient([]),
        examples=examples, description="A tiny engine.",
    )
    system = icl.system_prompt("Which studies?")
    assert "Question: Which studies?\nans(s) :- study(s)" in system
    assert "The engine: A tiny engine." in system


def test_the_result_records_the_ids_of_the_examples_of_its_prompt(nl):
    from ..examples import Example

    examples = [
        Example("Which studies mention pain?", {"datalog": PAIN_DATALOG},
                "bank.0001"),
        Example("Which voxels?", {"datalog": "ans(i, j, k) :- voxel(i, j, k)"},
                "paper.fig1a"),
        Example("Which terms?", {"python": "nl.query()"},
                "bank.0002"),
    ]
    icl = IclAgent(
        nl, provider(), assistant_config(), "datalog",
        client=ScriptedClient([fenced(PAIN_DATALOG)]), examples=examples,
    )
    result = icl.run("Which studies mention pain?")
    assert result.valid
    # Those of the prompt's language, the most similar first.
    assert result.example_ids == ["bank.0001", "paper.fig1a"]
    # An example given without an id has that of its question.
    from ..examples import question_id
    icl = IclAgent(
        nl, provider(), assistant_config(), "datalog",
        client=ScriptedClient([]),
        examples=[Example("Which studies mention pain?",
                          {"datalog": PAIN_DATALOG})],
    )
    icl.system_prompt("Which studies mention pain?")
    assert icl.example_ids == [question_id("Which studies mention pain?")]


def test_without_the_paper_examples_the_context_quotes_none(nl):
    icl = IclAgent(
        nl, provider(), assistant_config(include_paper_examples=False),
        "datalog", engine_name="neurosynth_iit", client=ScriptedClient([]),
    )
    assert icl.context.paper_examples is False
    icl.system_prompt("Which tasks do studies of the left uncinate use?")
    assert icl.example_ids
    assert not any(i.startswith("paper.") for i in icl.example_ids)


@pytest.mark.parametrize("text, name, arguments", [
    ('**Thought:** look\n**Action:** search_values\n**Action Input:** '
     '{"pattern": "pain"}', "search_values", {"pattern": "pain"}),
    ('Action: `search_values`\naction input: ```json\n'
     '{"pattern": "pain"}\n```',
     "search_values", {"pattern": "pain"}),
    ('Thought: x\nAction: search_values({"pattern": "pain"})',
     "search_values", {"pattern": "pain"}),
    ('### Action: run_query\n- Action_Input: {"query": "ans(x) :- p(x)"}',
     "run_query", {"query": "ans(x) :- p(x)"}),
    ('<Action: search_values>\n<Action Input: {"pattern": "SomMot"}>',
     "search_values", {"pattern": "SomMot"}),
    ('<Thought>Find it.</Thought>\n<Action>search_values</Action>\n'
     '<Action Input>{"pattern": "SomMot"}</Action Input>',
     "search_values", {"pattern": "SomMot"}),
    ('<final_answer>\n{"query": "ans(x) :- p(x)", "explanation": "x"}\n'
     '</final_answer>',
     "final_answer", {"query": "ans(x) :- p(x)", "explanation": "x"}),
    ('Observation: 2 rows\nFinal Answer: {"query": "ans(x) :- p(x)"}',
     "final_answer", {"query": "ans(x) :- p(x)"}),
    ('Action: describe_predicate\nAction Input: "tian"',
     "describe_predicate", {"name": "tian"}),
    ('Observation: The query is valid.\nAction: run_query\n'
     'Action Input: {"query": "ans(x) :- p(x)"}\nObservation: 2 rows',
     "run_query", {"query": "ans(x) :- p(x)"}),
])
def test_parse_text_action_formatting_slips(text, name, arguments):
    action = parse_text_action(text, "datalog")
    assert not action.error
    assert (action.name, action.arguments) == (name, arguments)


def test_react_answers_the_last_query_with_rows_when_out_of_steps(nl):
    replies = [
        'Action: run_query\nAction Input: {"query": "ans(s) :- study(s)"}',
        'Action: run_query\nAction Input: {"query": '
        '"ans(s) :- mentions(s, \'zzz\')"}',
        "Action: list_predicates\nAction Input: {}",
    ]
    react, _ = agent(nl, ReactAgent, replies, language="datalog", max_steps=3)
    result = react.run("Which studies?")
    assert result.valid and result.query == "ans(s) :- study(s)"
    assert result.out_of_steps
    assert result.explanation.startswith("Out of steps")
    assert "after 3 steps" in result.explanation


def test_final_answer_runs_the_query(nl):
    replies = [
        'Action: final_answer\nAction Input: {"query": '
        '"ans(s) :- mentions(s, \'zzz\')"}',
        'Action: final_answer\nAction Input: {"query": '
        '"ans(s) :- mentions(s, \'zzz\')"}',
    ]
    react, steps = agent(nl, ReactAgent, replies, language="datalog")
    result = react.run("Which studies mention zzz?")
    assert "gives no rows" in steps[0].observation
    assert result.valid and steps[1].observation == "Accepted."
    assert not result.out_of_steps


def test_fallback_prefers_the_most_detailed_query(nl):
    replies = [
        'Action: run_query\nAction Input: {"query": '
        '"ans(s) :- study(s), mentions(s, \'pain\')"}',
        'Action: run_query\nAction Input: {"query": '
        '"ans(s, t) :- mentions(s, t)"}',
    ]
    react, _ = agent(nl, ReactAgent, replies, language="datalog", max_steps=2)
    result = react.run("Which studies mention pain?")
    assert result.query == "ans(s) :- study(s), mentions(s, 'pain')"


def test_empty_final_answer_recalls_the_query_with_rows(nl):
    replies = [
        'Action: run_query\nAction Input: {"query": '
        '"ans(s) :- mentions(s, \'pain\')"}',
        'Action: final_answer\nAction Input: {"query": '
        '"ans(s) :- mentions(s, \'zzz\')"}',
        'Action: final_answer\nAction Input: {"query": '
        '"ans(s) :- mentions(s, \'pain\')"}',
    ]
    react, steps = agent(nl, ReactAgent, replies, language="datalog")
    result = react.run("Which studies mention pain?")
    assert "Your query that gave rows was:\nans(s) :- mentions(s, 'pain')" \
        in steps[1].observation
    assert result.query == "ans(s) :- mentions(s, 'pain')"


def test_repeated_call_is_not_run_again(nl):
    search = 'Action: search_values\nAction Input: {"pattern": "pain"}'
    replies = [
        search, search,
        f'Action: final_answer\nAction Input: {{"query": "{PAIN_DATALOG}"}}',
    ]
    react, steps = agent(nl, ReactAgent, replies, language="datalog")
    react.context.search_values = lambda *a: "Facts:\nmentions.c1: pain"
    result = react.run("Which studies mention pain?")
    assert result.valid
    assert steps[1].observation == (
        "You already called search_values with these arguments, which "
        "gave:\nFacts:\nmentions.c1: pain\nDo not call it again: use that "
        "result and take the next step."
    )


def test_searches_without_new_values_ask_for_a_query(nl):
    replies = [
        f'Action: search_values\nAction Input: {{"pattern": "{p}"}}'
        for p in ("pain", "pai", "pain", "ache")
    ] + [f'Action: final_answer\nAction Input: {{"query": "{PAIN_DATALOG}"}}']
    react, steps = agent(
        nl, ReactAgent, replies, language="datalog", max_steps=5
    )
    react.context.search_values = (
        lambda pattern, *a: f"Facts with values containing {pattern!r}:\n"
        f"term('{pattern.replace('pai', 'pain')[:4]}')"
    )
    assert react.run("Which studies mention pain?").valid
    notice = "Your searches find no new values: write the query"
    assert notice not in steps[1].observation
    assert notice in steps[2].observation
    assert steps[2].observation.startswith("You already called")
    assert notice not in steps[3].observation  # 'ache' is new


def test_engine_guidance_is_in_the_prompt(nl, monkeypatch):
    from neurolang_apps.utils import engine_registry

    monkeypatch.setattr(
        engine_registry, "list_engine_names", lambda: ["guided"]
    )
    monkeypatch.setattr(engine_registry, "get_engine_config", lambda *a: {
        "description": "Studies and terms.",
        "assistant_guidance": "Answer with   probabilities.",
    })
    react = ReactAgent(
        nl, provider(), assistant_config(), "datalog", engine_name="guided",
        client=ScriptedClient([]),
    )
    prompt = react.system_prompt("Which studies mention pain?")
    assert "The engine: Studies and terms." in prompt
    assert "# How to answer on this engine\nAnswer with probabilities." \
        in prompt
    given = ReactAgent(
        nl, provider(), assistant_config(), "datalog", engine_name="guided",
        client=ScriptedClient([]), guidance="",
    )
    assert "How to answer" not in given.system_prompt("Which studies?")


def answer(query, explanation="x"):
    """Return a text protocol reply giving *query* as the final answer."""
    return (
        'Action: final_answer\nAction Input: {"query": "'
        + query.replace("'", "\\'").replace('"', '\\"')
        + f'", "explanation": "{explanation}"}}'
    ).replace("\\'", "'")


ALL_STUDIES = "ans(s) :- study(s)"


@pytest.mark.parametrize("text, verdict, reason", [
    ("VERDICT: yes\nIt lists the studies.", True, "It lists the studies."),
    ("**VERDICT: No** — it lists every study.", False,
     "it lists every study."),
    ("No. The query ignores pain.", False, "The query ignores pain."),
    ("I am not sure.", None, "I am not sure."),
    ("The studies are those mentioning pain. VERDICT: no? No, the region "
     "is right.\nVERDICT: yes", True,
     "The studies are those mentioning pain. VERDICT: no? No, the region "
     "is right."),
])
def test_parse_verdict(text, verdict, reason):
    assert parse_verdict(text) == (verdict, reason)


def test_react_verifies_the_final_answer(nl):
    react, steps = agent(nl, ReactAgent, [
        answer(PAIN_DATALOG),
        "The studies that mention the term pain.",
        "VERDICT: yes\nThey are the studies about pain.",
    ], language="datalog", verify_rounds=1)
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert result.verified is True
    assert result.back_translation == "The studies that mention the term pain."
    assert result.calls == 3
    assert steps[-1].action == "verify"
    assert "Reads back as: The studies" in steps[-1].observation
    assert "Answers the question: yes" in steps[-1].observation
    translation, judgement = react.client.requests[1:]
    # The query is translated back without the question.
    assert "Which studies mention pain?" not in str(translation["messages"])
    assert PAIN_DATALOG in translation["messages"][2]["content"]
    assert "1 rows" in translation["messages"][2]["content"]
    judged = judgement["messages"][2]["content"]
    assert "Which studies mention pain?" in judged
    assert "The engine's definitions are the" in (
        judgement["messages"][1]["content"]
    )
    # Both start with the engine and its predicates, the same message,
    # so that the provider can cache it for both.
    assert translation["messages"][0] == judgement["messages"][0]
    assert "# Predicates\n- mentions(" in judgement["messages"][0]["content"]
    # Both read PROB[A // B] as P(A | B), and the rows' text is no
    # evidence against the engine's definitions.
    assert "// conditions: p is P(A | B)" in (
        translation["messages"][1]["content"]
    )
    for text in ("never from the text of its rows", "conditional probability"):
        assert text in judgement["messages"][1]["content"]
    assert "The studies that mention the term pain." in judged


def test_react_corrects_a_rejected_answer(nl):
    react, steps = agent(nl, ReactAgent, [
        answer(ALL_STUDIES),
        "Every study of the database.",
        "VERDICT: no\nIt does not restrict the studies to pain.",
        answer(PAIN_DATALOG),
        "The studies that mention pain.",
        "VERDICT: yes",
    ], language="datalog", verify_rounds=1)
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert result.verified is True
    rejection = react.client.requests[3]["messages"][-1]["content"]
    assert rejection.startswith("Observation: The answer is rejected")
    assert "Every study of the database." in rejection
    assert "does not restrict the studies to pain" in rejection
    assert [s.action for s in steps] == [
        "final_answer", "verify", "final_answer", "verify"
    ]


def test_react_accepts_once_the_rejections_are_spent(nl):
    react, _ = agent(nl, ReactAgent, [
        answer(ALL_STUDIES),
        "Every study.", "VERDICT: no\nNot about pain.",
        answer(ALL_STUDIES),
        "Every study.", "VERDICT: no\nStill not about pain.",
    ], language="datalog", verify_rounds=1)
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == ALL_STUDIES
    assert result.verified is False
    assert result.back_translation == "Every study."


def test_react_verification_off_or_failing(nl):
    react, steps = agent(nl, ReactAgent, [answer(PAIN_DATALOG)],
                         language="datalog", verify_rounds=0)
    result = react.run("Which studies mention pain?")
    assert result.valid and result.verified is None and result.calls == 1

    class Unreachable(ScriptedClient):
        """Gives the final answer, then fails as a provider does."""

        def complete(self, messages, tools=None, temperature=0.0):
            if self.replies:
                return super().complete(messages, tools, temperature)
            raise LLMError("fake: HTTP 503")

    steps = []
    react = ReactAgent(
        nl, provider(), assistant_config(verify_rounds=1), "datalog",
        client=Unreachable([answer(PAIN_DATALOG)]), on_step=steps.append,
    )
    result = react.run("Which studies mention pain?")
    assert result.valid and result.verified is None
    assert "verification failed: fake: HTTP 503" in steps[-1].observation


def test_react_unclear_verdict_accepts(nl):
    react, _ = agent(nl, ReactAgent, [
        answer(PAIN_DATALOG), "Studies about pain.", "Hard to say.",
    ], language="datalog", verify_rounds=1)
    result = react.run("Which studies mention pain?")
    assert result.valid and result.verified is None
    assert result.back_translation == "Studies about pain."


def test_verification_reads_the_engine_description_and_guidance(nl):
    steps = []
    react = ReactAgent(
        nl, provider(), assistant_config(verify_rounds=1), "datalog",
        client=ScriptedClient([
            answer(PAIN_DATALOG), "Studies about pain.", "VERDICT: yes",
        ]),
        on_step=steps.append, description="Terms are lower case.",
        guidance="Answer with probabilities.",
    )
    react.run("Which studies mention Pain?")
    translation, judgement = react.client.requests[1:]
    for request in (translation, judgement):
        assert "# The engine\nTerms are lower case." in (
            request["messages"][0]["content"]
        )
    guidance = "# How to answer on this engine\nAnswer with probabilities."
    assert guidance in judgement["messages"][2]["content"]
    assert guidance not in str(translation["messages"])


def test_explain_translates_a_query_into_english(nl):
    react, _ = agent(nl, ReactAgent, ["The studies that mention pain."],
                     language="datalog")
    english = react.explain(PAIN_DATALOG)
    assert english == "The studies that mention pain."
    messages = react.client.requests[0]["messages"]
    assert PAIN_DATALOG in messages[2]["content"]
    assert "# Predicates\n- mentions(" in messages[0]["content"]


def test_describe_predicate_stops_a_rule_too_slow_to_sample(nl, monkeypatch):
    import time

    context = EngineContext(nl)
    monkeypatch.setattr(
        context, "describe", lambda name: time.sleep(30)
    )
    toolbox = Toolbox(context, "datalog", query_timeout=0.5)
    observation, _ = toolbox.call("describe_predicate", {"name": "mentions"})
    assert observation.startswith("Computing the rows of mentions takes too")


PREVIOUS = Previous(
    "Which studies mention pain?", "ans(s) :- mention(s, 'pain')",
    "Error: Undefined symbol mention",
)


def _user_message(agent_, index=0):
    return agent_.client.requests[index]["messages"][1]["content"]


def test_icl_refines_the_previous_query_for_a_new_question(nl):
    icl, _ = agent(nl, IclAgent, [fenced(PAIN_DATALOG, "datalog")],
                   language="datalog")
    result = icl.run("Only those with a peak?", previous=PREVIOUS)
    assert result.valid and result.query == PAIN_DATALOG
    message = _user_message(icl)
    assert "# Previous question\nWhich studies mention pain?" in message
    assert "ans(s) :- mention(s, 'pain')" in message
    assert "Error: Undefined symbol mention" in message
    assert message.rstrip().endswith("Only those with a peak?") or (
        "# New question\nOnly those with a peak?" in message
    )
    assert "Change the previous query" in message


def test_react_refines_the_previous_query_for_a_new_question(nl):
    react, _ = agent(nl, ReactAgent, [answer(PAIN_DATALOG)],
                     language="datalog")
    result = react.run("Only those with a peak?", previous=PREVIOUS)
    assert result.valid
    message = _user_message(react)
    assert "# Previous Datalog query\nans(s) :- mention(s, 'pain')" in message
    assert "# What happened when it ran\nError: Undefined symbol" in message
    assert "# New question\nOnly those with a peak?" in message


def test_a_question_without_a_previous_query_is_asked_as_it_is(nl):
    icl, _ = agent(nl, IclAgent, [fenced(PAIN_DATALOG, "datalog")],
                   language="datalog")
    icl.run("Which studies mention pain?")
    assert _user_message(icl) == "Which studies mention pain?"
    # and a refinement does not stay for the next question
    icl.client.replies.append(fenced(PAIN_DATALOG, "datalog"))
    icl.run("Only those with a peak?", previous=PREVIOUS)
    icl.client.replies.append(fenced(PAIN_DATALOG, "datalog"))
    icl.run("Another question?")
    assert _user_message(icl, 2) == "Another question?"


def test_the_refinement_leaves_out_what_is_not_known(nl):
    icl, _ = agent(nl, IclAgent, [fenced(PAIN_DATALOG, "datalog")],
                   language="datalog")
    icl.run("Only those with a peak?", previous=Previous("", PAIN_DATALOG, ""))
    message = _user_message(icl)
    assert "# Previous question" not in message
    assert "# What happened when it ran" not in message
    assert f"# Previous Datalog query\n{PAIN_DATALOG}" in message


def test_an_answer_tells_its_dollars_unless_the_provider_did(nl):
    from dataclasses import replace

    icl, _ = agent(nl, IclAgent, [fenced(PAIN_DATALOG)])
    icl.provider = replace(icl.provider, price={"input": 2.0, "output": 10.0})
    result = icl.run("Which studies mention pain?")
    assert result.usage["cost"] == pytest.approx((10 * 2 + 5 * 10) / 1e6)
def test_final_answer_without_a_query_gives_the_last_one_run(nl):
    """final_answer with an explanation only answers with the query run
    last; the step records that query; without one run, it is refused."""
    replies = [
        'Action: final_answer\nAction Input: {"explanation": "Pain."}',
        'Action: run_query\nAction Input: {"query": "' + PAIN_DATALOG + '"}',
        'Action: final_answer\nAction Input: {"explanation": "Pain."}',
    ]
    react, steps = agent(nl, ReactAgent, replies, language="datalog")
    result = react.run("Which studies mention pain?")
    assert "No query" in steps[0].observation
    assert result.valid and result.query == PAIN_DATALOG
    assert steps[-1].action == "final_answer"
    assert steps[-1].arguments["query"] == PAIN_DATALOG
    assert steps[-1].observation == "Accepted."


def test_verification_on_its_own_provider(nl):
    """With verify_provider, the two requests of the verification go to
    its client, the agent's requests to the agent's."""
    react, _ = agent(nl, ReactAgent, [answer(PAIN_DATALOG)],
                     language="datalog", verify_rounds=1,
                     verify_provider=provider("text"))
    react.verify_client = ScriptedClient([
        "The studies that mention the term pain.", "VERDICT: yes",
    ])
    result = react.run("Which studies mention pain?")
    assert result.valid and result.verified is True
    assert len(react.client.requests) == 1
    assert len(react.verify_client.requests) == 2
    assert result.calls == 3


def test_a_refusal_is_asked_again_once(nl):
    from ..providers import LLMRefusal

    class Refusing(ScriptedClient):
        def complete(self, messages, tools=None, temperature=0.0):
            reply = super().complete(messages, tools, temperature)
            if reply.text == "refused":
                raise LLMRefusal("fake: the model's safeguards declined")
            return reply

    final = (
        'Action: final_answer\nAction Input: {"query": "%s"}' % PAIN_DATALOG
    )
    react = ReactAgent(
        nl, provider(), assistant_config(), "datalog",
        client=Refusing(["refused", final]),
    )
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN_DATALOG
    assert result.calls == 2
    twice = ReactAgent(
        nl, provider(), assistant_config(), "datalog",
        client=Refusing(["refused", "refused"]),
    )
    with pytest.raises(LLMRefusal):
        twice.run("Which studies mention pain?")


def _stub_engine(monkeypatch, config):
    """Register the engine ``stub`` of configuration *config*."""
    from neurolang_apps.utils import engine_registry

    monkeypatch.setattr(
        engine_registry, "list_engine_names", lambda: ["stub"]
    )
    monkeypatch.setattr(
        engine_registry, "get_engine_config", lambda *a: dict(config)
    )


STUB_TRACTS = {
    "assistant_query_timeout": 300, "assistant_check_timeout": 180,
    "assistant_timeout_guidance": "Restrict it to one   bundle.\n",
}


def test_the_agent_takes_the_time_limits_of_its_engine(nl, monkeypatch):
    _stub_engine(monkeypatch, STUB_TRACTS)
    react = ReactAgent(
        nl, provider(), assistant_config(), "datalog", engine_name="stub",
        client=ScriptedClient([]),
    )
    assert (react.config.query_timeout, react.config.check_timeout) == (
        300, 180
    )
    given = ReactAgent(
        nl, provider(), assistant_config(query_timeout=30), "datalog",
        engine_name="stub", client=ScriptedClient([]),
    )
    assert (given.config.query_timeout, given.config.check_timeout) == (
        30, 180
    )


def _slow(monkeypatch, dry_run):
    """Make the dry runs of the queries, if *dry_run*, or else their runs,
    hang."""
    import time

    from .. import validation

    execute = validation._execute

    def slow(nl, text, language, **options):
        while options["dry_run"] == dry_run:
            time.sleep(0.01)
        return execute(nl, text, language, **options)

    monkeypatch.setattr(validation, "_execute", slow)


@pytest.mark.parametrize("tool", ["check_query", "run_query", "final_answer"])
def test_a_check_too_slow_is_stopped_with_the_engine_s_hint(
    nl, monkeypatch, tool
):
    _slow(monkeypatch, dry_run=True)
    toolbox = Toolbox(
        EngineContext(nl), "datalog", query_timeout=30, check_timeout=0.3,
        timeout_hint=STUB_TRACTS["assistant_timeout_guidance"],
    )
    observation, final = toolbox.call(tool, {"query": PAIN_DATALOG})
    assert final is None
    assert "Checking the query" in observation
    assert "more than 0 s and was stopped" in observation
    assert "stopped: the program is too large" in observation
    assert "joins.\nRestrict it to one bundle." in observation


def test_a_query_too_slow_is_stopped_with_the_engine_s_hint(nl, monkeypatch):
    _slow(monkeypatch, dry_run=False)
    _stub_engine(monkeypatch, {**STUB_TRACTS, "assistant_query_timeout": 0.3})
    steps = []
    run = 'Action: run_query\nAction Input: {"query": "%s"}' % PAIN_DATALOG
    react = ReactAgent(
        nl, provider(), assistant_config(max_steps=1), "datalog",
        engine_name="stub", client=ScriptedClient([run]),
        on_step=steps.append,
    )
    react.run("Which studies mention pain?")
    assert steps[0].observation == (
        "The query ran for more than 0 s and was stopped: restrict it with "
        "constants or joins before running it again.\n"
        "Restrict it to one bundle."
    )


def test_the_engines_with_tractography_have_longer_time_limits():
    from neurolang_apps.utils import engine_registry

    from ..agent import engine_config
    from ..config import AssistantConfig, for_engine

    tracts = [
        name for name in engine_registry.list_engine_names()
        if "tracts" in name or "iit" in name or "disconnectome7t" in name
    ]
    assert {"neurosynth_iit", "neurostore_iit", "neurosynth_tracts",
            "neurosynth_disconnectome7t", "tracts"} <= set(tracts)
    for name in tracts:
        config = for_engine(AssistantConfig(), engine_config(name))
        assert (config.query_timeout, config.check_timeout) == (300, 300)
        assert "one bundle" in engine_config(name)[
            "assistant_timeout_guidance"]
    plain = for_engine(AssistantConfig(), engine_config("neurosynth"))
    assert plain.query_timeout < 300
    assert "assistant_timeout_guidance" not in engine_config("neurosynth")


def test_the_docs_quote_the_time_limits():
    from pathlib import Path

    from ..agent import engine_config
    from ..config import DEFAULTS

    doc = Path(__file__).parents[6] / "doc"
    if not doc.exists():  # not a checkout
        return
    query, check = (
        f"{DEFAULTS['assistant'][name]:g}"
        for name in ("query_timeout", "check_timeout")
    )
    tracts = engine_config("tracts")
    tract_query, tract_check = (
        f"{tracts[name]:g}"
        for name in ("assistant_query_timeout", "assistant_check_timeout")
    )
    assistant = " ".join((doc / "query_assistant.rst").read_text().split())
    assert f"{query} s for a run, {check} s for a check" in assistant
    assert f"give {tract_query} s for a run and {tract_check} s" in assistant
    assert f"({tract_query} s for a run on the engines" in assistant
    engines = " ".join((doc / "engine_configuration.rst").read_text().split())
    assert f"the defaults ({query} and {check} s" in engines
    assert f"gives {tract_query} and {tract_check} s" in engines
    changelog = " ".join((doc / "changelog.rst").read_text().split())
    assert f"the defaults ({query} and {check} s)" in changelog
    assert f"give {tract_query} and {tract_check} s" in changelog


# The program of Fig. 2b of the paper for one bundle: the left uncinate's
# pairs of Schaefer parcels, then the lift of their co-activation in the
# studies mentioning language.
ONE_BUNDLE_2B = """bundle(x) :- uf(x, "left")
end_near(x, e, n) :- bundle(x), endpoint_point(x, e, ex, ey, ez), \
schaefer_points(mx, my, mz, n), (EUCLIDEAN(ex, ey, ez, mx, my, mz) <= 3)
joined(m, n) :- end_near(x, 0, m), end_near(x, 1, n), (m != n)
coactive(s) :- joined(m, n), schaefer_activated(m, s), \
schaefer_activated(n, s)
language(s) :- mentions(s, 'language')
active(s) :- coactive(s), selected_study(s)
lang(s) :- language(s), selected_study(s)
p1(PROB) :- active(s) // lang(s)
p0(PROB) :- active(s)
ans(p, q, r) :- p1(p), p0(q), (r == log(p / q))
"""


@pytest.mark.slow
def test_a_bundle_program_runs_within_the_limits_of_neurosynth_iit():
    """On the data of ~/neurolang_data (4 GB of memory): the final
    answer of a single-bundle program of Fig. 2b is checked and run within
    the time limits of the engine."""
    import time
    from pathlib import Path

    from neurolang_apps.utils import engine_registry

    from ..agent import engine_config
    from ..config import AssistantConfig, for_engine

    data = Path.home() / "neurolang_data"
    if not (data / "neurosynth_iit").exists():  # not downloaded here
        pytest.skip(f"no neurosynth_iit data in {data}")
    try:
        nl = engine_registry.build_engine("neurosynth_iit", data, 2.0)
    except Exception as e:  # no data, offline
        pytest.skip(f"cannot build neurosynth_iit: {e!r}")
    config = for_engine(AssistantConfig(), engine_config("neurosynth_iit"))
    toolbox = Toolbox(
        EngineContext(nl, "neurosynth_iit"), "datalog", 10,
        config.query_timeout, config.query_memory_mb,
        check_timeout=config.check_timeout,
    )
    start = time.monotonic()
    observation, final = toolbox.call(
        "final_answer", {"query": ONE_BUNDLE_2B}
    )
    seconds = time.monotonic() - start
    assert final is not None, observation
    assert seconds < config.check_timeout + config.query_timeout
