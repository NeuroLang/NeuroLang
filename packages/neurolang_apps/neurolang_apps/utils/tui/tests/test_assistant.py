"""Tests of the LLM query assistant in the REPL: ``.ask`` and ``.llm``."""

import io
import json

import pytest

pytest.importorskip("prompt_toolkit")
pytest.importorskip("rich")
pytest.importorskip("httpx")

from rich.console import Console  # noqa: E402

from neurolang_apps.utils.llm.config import parse_config  # noqa: E402
from neurolang_apps.utils.llm.tests.fakes import ScriptedClient  # noqa: E402
from neurolang_apps.utils.tui import (  # noqa: E402
    InteractiveTuiApp,
    TuiSettings,
)
from neurolang_apps.utils.tui.assistant import parse_ask  # noqa: E402
from neurolang_apps.utils.tui.commands import help_text  # noqa: E402

CONFIG = {
    "providers": {
        "first": {"base_url": "http://llm.test/v1", "model": "m1"},
        "second": {"base_url": "http://llm.test/v1", "model": "m2",
                   "api": "anthropic", "tool_calling": "native"},
    },
    "assistant": {
        "strategy": "icl", "max_repairs": 1, "comment_rules": False,
        "verify_rounds": 0,
    },
}


@pytest.fixture
def app(monkeypatch):
    """A REPL on a small engine whose assistant answers with a script."""
    monkeypatch.delenv("NEUROLANG_LLM_FEEDBACK_URL", raising=False)
    from neurolang.frontend import NeurolangPDL

    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="study")
    nl.add_tuple_set([(1, "pain"), (2, "fear")], name="mentions")
    console = Console(file=io.StringIO(), width=100)
    repl = InteractiveTuiApp(
        nl, TuiSettings(), console=console, err_console=console
    )
    repl.assistant._config = parse_config(CONFIG)
    return repl


def output(app):
    return app.console.file.getvalue()


def script(app, *replies):
    app.assistant.client = ScriptedClient(replies)
    return app.assistant.client


@pytest.mark.parametrize("arg, expected", [
    ("Which studies?", (None, None, "Which studies?", None, False)),
    (
        "--datalog --react what's there",
        ("datalog", "react", "what's there", None, False),
    ),
    ("--datalog   --icl  q", ("datalog", "icl", "q", None, False)),
    ("--steps 12 --react q", (None, "react", "q", 12, False)),
    ("--refine --steps 3 only pain", (None, None, "only pain", 3, True)),
])
def test_parse_ask(arg, expected):
    assert parse_ask(arg) == expected


def test_parse_ask_unknown_option():
    with pytest.raises(ValueError, match="Unknown option --fast"):
        parse_ask("--fast q")


def test_ask_puts_the_query_in_the_prompt(app):
    client = script(app, "```datalog\nans(s) :- mentions(s, 'pain')\n```\n"
                         "Studies mentioning pain.")
    app._run_line(".ask Which studies mention pain?")
    assert not app.failed
    assert app.pending_input == "ans(s) :- mentions(s, 'pain')"
    text = output(app)
    assert "DATALOG query" in text and "Studies mentioning pain." in text
    assert "1 LLM calls, 15 tokens" in text
    system = client.requests[0]["messages"][0]["content"]
    assert "Datalog syntax" in system


def test_ask_is_told_what_the_engine_leaves_out(app):
    """The assistant is told the predicates the engine leaves out, and
    is shown none of the examples using them."""
    app.settings.engine_name = "neurosynth"
    app._nl.left_out_predicates = frozenset({"uniformity", "uniformity_llm"})
    client = script(app, "```datalog\nans(s) :- mentions(s, 'pain')\n```")
    app._run_line(
        ".ask --datalog What is the uniformity map of pain in the brain?"
    )
    system = client.requests[0]["messages"][0]["content"]
    assert "not available" in system and "uniformity_llm" in system
    assert "uniformity('" not in system and "uniformity_llm('" not in system


def test_ask_with_react_strategy_prints_the_steps(app):
    script(
        app,
        'Thought: check\nAction: check_query\nAction Input: {"query": '
        '"ans(s) :- mentions(s, \'pain\')"}',
        'Action: final_answer\nAction Input: {"query": '
        '"ans(s) :- mentions(s, \'pain\')", "explanation": "pain"}',
    )
    app._run_line(".ask --react Which studies mention pain?")
    text = output(app)
    assert "→ check_query()\n      ans(s) :- mentions(s, 'pain')" in text
    assert "The query is valid." in text
    assert app.pending_input == "ans(s) :- mentions(s, 'pain')"


def test_ask_failure_keeps_the_last_attempt(app):
    wrong = "```datalog\nans(s) :- mention(s, 'pain')\n```"
    script(app, wrong, wrong)
    app._run_line(".ask Which studies mention pain?")
    assert app.failed
    text = output(app)
    assert "No valid query" in text and "last attempt" in text
    assert app.pending_input == "ans(s) :- mention(s, 'pain')"


def test_ask_reports_provider_errors(app):
    from neurolang_apps.utils.llm import LLMError

    class Failing:
        def complete(self, *args, **kwargs):
            raise LLMError("first: HTTP 401: bad key")

    app.assistant.client = Failing()
    app._run_line(".ask Which studies?")
    assert app.failed and "HTTP 401: bad key" in output(app)


def test_ask_usage(app):
    app._run_line(".ask")
    assert "Usage: .ask" in output(app)
    app._run_line(".ask --fast q")
    assert "Unknown option --fast" in output(app)


def test_ask_without_httpx(app, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_httpx(name, *args, **kwargs):
        if name == "httpx":
            raise ImportError(name="httpx")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_httpx)
    app._run_line(".ask Which studies?")
    assert 'pip install "neurolang[llm]"' in output(app)


def test_llm_shows_and_changes_the_settings(app):
    app._run_line(".llm")
    text = output(app)
    assert "Provider: first" in text and "Strategy: icl" in text
    app._run_line(".llm provider second")
    app._run_line(".llm strategy react")
    assert app.assistant.provider == "second"
    assert app.assistant.strategy == "react"
    assert "Provider: second — anthropic" in output(app)
    app._run_line(".llm provider third")
    assert app.failed and "Unknown LLM provider 'third'" in output(app)
    for line in (".llm strategy fast", ".llm strategy", ".llm provider"):
        app.failed = False
        app._run_line(line)
        assert app.failed and "Usage: .llm [provider NAME" in output(app)
    assert app.assistant.strategy == "react"


REACT_PAIN = (
    'Thought: run it\nAction: run_query\nAction Input: {"query": '
    '"ans(s) :- mentions(s, \'pain\')"}',
    'Action: final_answer\nAction Input: {"query": '
    '"ans(s) :- mentions(s, \'pain\')", "explanation": "pain"}',
)


def test_llm_question_writes_datalog_with_react(app):
    """
    ``.llm QUESTION`` uses ReAct, although the configuration says ICL.
    """
    client = script(app, *REACT_PAIN)
    app._run_line(".llm Which studies mention pain?")
    text = output(app)
    assert not app.failed
    assert "Asking first (m1, react)" in text
    assert "→ run_query()\n      ans(s) :- mentions(s, 'pain')" in text
    assert "DATALOG query" in text
    assert app.pending_input == "ans(s) :- mentions(s, 'pain')"
    system = client.requests[0]["messages"][0]["content"]
    assert "Answer in Datalog only" in system and "Action Input:" in system
    assert app.assistant.strategy is None


def test_llm_one_word_question(app):
    script(app, *REACT_PAIN)
    app._run_line(".llm pain?")
    assert app.pending_input == "ans(s) :- mentions(s, 'pain')"


def test_llm_steps_of_one_question(app):
    """``.llm --steps 1`` stops the agent after one step: the query it ran
    with rows is the answer."""
    client = script(app, *REACT_PAIN)
    app._run_line(".llm --steps 1 Which studies mention pain?")
    assert len(client.requests) == 1
    assert app.pending_input == "ans(s) :- mentions(s, 'pain')"
    assert "after 1 steps" in output(app)


def test_llm_steps_setting(app):
    app._run_line(".llm steps 12")
    assert app.assistant.steps == 12 and "steps: 12" in output(app)
    for line in (".llm steps none", ".llm --steps 0 q", ".llm --steps"):
        app.failed = False
        app._run_line(line)
        assert app.failed
    assert app.assistant.steps == 12


def test_llm_effort_setting(app):
    app._run_line(".llm effort high")
    assert app.assistant.effort == "high" and "effort high" in output(app)
    assert app.assistant.provider_config().effort == "high"
    app.failed = False
    app._run_line(".llm effort enormous")  # refused: the setting is kept
    assert app.failed and app.assistant.effort == "high"
    app._run_line(".llm effort default")
    assert app.assistant.effort is None


def test_llm_puts_the_commented_query_in_the_prompt(app):
    app.assistant.config().assistant.comment_rules = True
    script(app, *REACT_PAIN, '["The studies mentioning pain"]')
    app._run_line(".llm Which studies mention pain?")
    commented = "% The studies mentioning pain\nans(s) :- mentions(s, 'pain')"
    assert app.pending_input == commented
    assert "% The studies mentioning pain" in output(app)
    app._run_line(app.pending_input)
    assert not app.failed and len(app.results[-1].frame) == 1


def test_llm_question_without_httpx(app, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_httpx(name, *args, **kwargs):
        if name == "httpx":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_httpx)
    app._run_line(".llm Which studies?")
    assert app.failed and 'pip install "neurolang[llm]"' in output(app)


def test_settings_select_the_provider(app):
    settings = TuiSettings(llm_provider="second", llm_config="x.yaml")
    repl = InteractiveTuiApp(app._nl, settings, console=app.console)
    assert repl.assistant.provider == "second"
    assert repl.assistant.config_path == "x.yaml"


def test_help_lists_the_assistant_commands():
    text = help_text()
    assert ".ask" in text and ".llm" in text
    assert "Write a Datalog query with the ReAct agent" in text


def test_next_prompt_is_prefilled(app):
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    script(app, "```datalog\nans(s) :- mentions(s, 'pain')\n```")
    app._run_line(".ask Which studies mention pain?")
    with create_pipe_input() as pipe:
        pipe.send_text("\r")
        session = app._make_session(input=pipe, output=DummyOutput())
        assert app._read_and_run(session)
    assert app.pending_input == ""
    assert app.last_query == ("ans(s) :- mentions(s, 'pain')",)
    assert app.results and list(app.results[0].frame.iloc[:, 0]) == [1]


def test_query_text_styles_the_query():
    from neurolang_apps.utils.tui.assistant import query_text

    text = query_text("q(s) :- study(s)\nans(s) :- q(s)", "datalog", "  ")
    assert text.plain == "  q(s) :- study(s)\n  ans(s) :- q(s)"
    styles = {text.plain[span.start:span.end]: span.style
              for span in text.spans}
    assert styles[":-"] == "bold blue" and styles["study"] == "blue"


ASKED = "```datalog\nans(s) :- mentions(s, 'pain')\n```\nPain."


@pytest.fixture
def shared(app):
    """The app sharing its answers with a mocked feedback server."""
    import httpx

    from neurolang_apps.utils.llm.feedback import FeedbackClient

    posts = []

    def handle(request):
        posts.append((request.url.path, json.loads(request.content)))
        return httpx.Response(201, json={"id": f"{len(posts):032x}"})
    app.assistant._feedback = FeedbackClient(
        "http://fb.test", "ann", lambda text: app.console.print(text),
        httpx.MockTransport(handle),
    )
    return posts


def test_answers_are_shared_when_on(app, shared):
    script(app, ASKED, ASKED)
    app._run_line(".ask Which studies mention pain?")
    app._run_line(".ask Which studies mention pain again?")
    assert [path for path, _ in shared] == ["/api/answers"] * 2
    assert shared[0][1]["question"] == "Which studies mention pain?"
    assert shared[0][1]["query"] == "ans(s) :- mentions(s, 'pain')"
    text = output(app)
    assert text.count("are shared with http://fb.test") == 1
    assert f"Shared as {2:032x}" in text and "unsure [comment]" in text


def test_failures_are_shared(app, shared):
    from neurolang_apps.utils.llm import LLMError

    wrong = "```datalog\nans(s) :- mention(s, 'pain')\n```"
    script(app, wrong, wrong)
    app._run_line(".ask Which studies mention pain?")

    class Failing:
        def complete(self, *args, **kwargs):
            raise LLMError("first: HTTP 401: bad key")

    app.assistant.client = Failing()
    app._run_line(".ask Which studies?")
    assert app.failed and "HTTP 401: bad key" in output(app)
    assert [record["valid"] for _, record in shared] == [False, False]
    assert shared[0][1]["query"] == "ans(s) :- mention(s, 'pain')"
    assert shared[1][1]["error"] == "first: HTTP 401: bad key"


def test_rate_and_refine_on_grist(app, monkeypatch):
    import httpx

    from neurolang_apps.utils.llm.feedback import GristFeedbackClient

    monkeypatch.setenv("GRIST_API_KEY", "k")
    sent = []

    def handle(request):
        sent.append((request.method, json.loads(request.content)))
        return httpx.Response(200, json={"records": [{"id": 3}]})
    app.assistant._feedback = GristFeedbackClient(
        "https://grist.test", "doc1", say=app.console.print,
        transport=httpx.MockTransport(handle),
    )
    script(app, ASKED)
    app._run_line(".ask Which studies mention pain?")
    app._run_line(".rate bad misses chronic pain")
    app._run_line(".refine")
    app._run_line("ans(s) :- mentions(s, 'fear')")
    app._run_line(".refine submit fear")
    assert not app.failed and "answer 3 rated incorrect" in output(app)
    assert [method for method, _ in sent] == ["POST", "PATCH", "PATCH"]
    assert [body["records"][0]["fields"] for _, body in sent[1:]] == [
        {"verdict": "bad", "comment": "misses chronic pain"},
        {"verdict": "bad", "comment": "fear",
         "corrected_query": "ans(s) :- mentions(s, 'fear')"},
    ]


def test_rating_by_id_needs_sharing_on(app):
    script(app, ASKED)
    app._run_line(".ask Which studies mention pain?")
    app._run_line(f".rate {'f' * 32} good")
    assert app.failed and "NEUROLANG_LLM_FEEDBACK_URL" in output(app)
    assert app.assistant.last_answer["id"] is None
    assert ".rate" in help_text() and ".refine" in help_text()
    app._run_line(".help feedback")
    assert "[COMMENT]" in output(app) and ".rate ID" in output(app)


def test_without_sharing_rate_is_kept_and_refine_fills_the_prompt(
    app, tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    from neurolang_apps.utils.llm.config import ratings_path

    app._run_line(".rate good")
    assert app.failed and "No answer to rate" in output(app)
    script(app, ASKED)
    app._run_line(".ask Which studies mention pain?")
    app.failed = False
    app._run_line(".refine")
    assert app.pending_input == "ans(s) :- mentions(s, 'pain')"
    app._run_line(".rate bad misses chronic pain")
    assert not app.failed and "rated incorrect" in output(app)
    (rating,) = [
        json.loads(line) for line in ratings_path().read_text().splitlines()
    ]
    assert rating["id"] is None
    assert rating["question"] == "Which studies mention pain?"
    assert rating["query"] == "ans(s) :- mentions(s, 'pain')"
    assert rating["verdict"] == "incorrect"
    assert rating["comment"] == "misses chronic pain"
    assert rating["time"]
    app._run_line(".refine submit")
    assert app.failed and "NEUROLANG_LLM_FEEDBACK_URL" in output(app)


def test_rate_the_last_answer_or_an_id(app, shared):
    app._run_line(".rate good")
    assert app.failed and "No answer to rate" in output(app)
    script(app, ASKED)
    app._run_line(".ask Which studies mention pain?")
    app.failed = False
    app._run_line(".rate bad it misses chronic pain")
    app._run_line(f".rate {'f' * 32} unsure")
    assert not app.failed
    app._run_line(".rate great")
    assert app.failed and "Usage: .rate" in output(app)
    assert shared[1:] == [
        (f"/api/answers/{1:032x}/feedback",
         {"verdict": "incorrect", "user": "ann",
          "comment": "it misses chronic pain"}),
        (f"/api/answers/{'f' * 32}/feedback",
         {"verdict": "unsure", "user": "ann", "comment": ""}),
    ]


def test_refine_shares_the_checked_query(app, shared):
    script(app, ASKED)
    app._run_line(".ask Which studies mention pain?")
    app._run_line(".refine")
    assert app.pending_input == "ans(s) :- mentions(s, 'pain')"
    app._run_line(".refine submit")
    assert app.failed and "Run the corrected query first" in output(app)
    app._run_line("ans(s) :- mentions(s, 'fear')")
    app.failed = False
    app._run_line(".refine submit pain was wrong")
    assert not app.failed
    path, rating = shared[-1]
    assert path == f"/api/answers/{1:032x}/feedback"
    assert rating["corrected_query"] == "ans(s) :- mentions(s, 'fear')"
    assert rating["corrected_query_checked"] is True
    assert rating["comment"] == "pain was wrong"
    assert "2" in rating["corrected_rows"]


def test_refine_does_not_share_a_failing_query(app, shared):
    script(app, ASKED)
    app._run_line(".ask Which studies mention pain?")
    app._run_line("ans(s) :- mentions(s)")
    app._run_line(".refine submit")
    assert app.failed and "not shared" in output(app)
    assert len(shared) == 1


def test_feedback_end_to_end(app, tmp_path, monkeypatch):
    """.ask, .rate and .refine against a feedback server, then export."""
    import threading
    import urllib.request

    import yaml

    from neurolang_apps.utils.llm.feedback_server import (
        FeedbackStore,
        examples_yaml,
        make_server,
    )

    server = make_server(tmp_path / "fb.sqlite", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("NEUROLANG_LLM_FEEDBACK_URL", url)
    try:
        script(app, ASKED)
        app._run_line(".ask Which studies mention pain?")
        app._run_line(".rate bad")
        app._run_line(".refine")
        app._run_line("ans(s) :- mentions(s, 'fear')")
        app._run_line(".refine submit fear, not pain")
        assert not app.failed
        with urllib.request.urlopen(f"{url}/api/answers") as response:
            (record,) = json.load(response)["answers"]
        with urllib.request.urlopen(url) as response:
            assert b"Assistant answers" in response.read()
    finally:
        server.shutdown()
        server.server_close()
    assert record["question"] == "Which studies mention pain?"
    assert [r["verdict"] for r in record["feedback"]] == ["incorrect"] * 2
    store = FeedbackStore(tmp_path / "fb.sqlite")
    bank = yaml.safe_load(examples_yaml(store))
    assert bank["assistant_examples"] == [{
        "question": "Which studies mention pain?",
        "datalog": "ans(s) :- mentions(s, 'fear')",
    }]


REACT_ANSWER = (
    'Action: final_answer\nAction Input: {"query": '
    '"ans(s) :- mentions(s, \'pain\')", "explanation": "pain"}'
)


@pytest.fixture
def real_runs(app, monkeypatch):
    """The programs the engine runs from now on, for real."""
    runs = []
    execute = app._nl.execute_datalog_program

    def spy(program, *args, **kwargs):
        runs.append(program)
        return execute(program, *args, **kwargs)

    monkeypatch.setattr(app._nl, "execute_datalog_program", spy)
    return runs


def test_react_shows_the_result_it_got_without_running_the_query_again(
    app, real_runs
):
    script(app, REACT_ANSWER)
    app._run_line(".ask --react Which studies mention pain?")
    real_runs.clear()  # the agent's own run is not the one counted
    [block] = app.results
    assert block.frame.values.tolist() == [[1]]
    assert real_runs == []
    assert "press Enter to see its result again" in output(app)
    # Enter on the query as it is shows the result again, still without a run.
    app._run_line(app.pending_input)
    assert real_runs == []
    assert "not run again" in output(app)
    assert app.results[0].frame.values.tolist() == [[1]]


def test_an_edited_query_is_run(app, real_runs):
    script(app, REACT_ANSWER)
    app._run_line(".ask --react Which studies mention pain?")
    real_runs.clear()  # the agent's own run is not the one counted
    app._run_line("ans(s) :- mentions(s, 'fear')")
    assert real_runs == ["ans(s) :- mentions(s, 'fear')"]
    assert app.results[0].frame.values.tolist() == [[2]]


def test_any_other_input_before_enter_means_the_query_is_run(app, real_runs):
    script(app, REACT_ANSWER)
    app._run_line(".ask --react Which studies mention pain?")
    real_runs.clear()  # the agent's own run is not the one counted
    app._run_line(".mode datalog")
    app._run_line(app.pending_input)
    assert real_runs == ["ans(s) :- mentions(s, 'pain')"]


def test_a_result_too_large_to_keep_is_run_when_asked(
    app, real_runs, monkeypatch
):
    from neurolang_apps.utils.llm import validation

    monkeypatch.setattr(validation, "MAX_KEPT_CELLS", 0)
    script(app, REACT_ANSWER)
    app._run_line(".ask --react Which studies mention pain?")
    real_runs.clear()  # the agent's own run is not the one counted
    assert app.results == [] and app.agent_run is None
    assert "edit it or press Enter to run it" in output(app)
    app._run_line(app.pending_input)
    assert real_runs == ["ans(s) :- mentions(s, 'pain')"]


def test_rules_that_are_not_local_to_the_query_are_not_skipped(app, real_runs):
    app.settings.scope_queries = False
    script(app, REACT_ANSWER)
    app._run_line(".ask --react Which studies mention pain?")
    real_runs.clear()  # the agent's own run is not the one counted
    assert app.results == [] and app.agent_run is None
    app._run_line(app.pending_input)
    assert real_runs == ["ans(s) :- mentions(s, 'pain')"]


def test_ask_shows_the_summary_above_the_query_in_a_panel_of_its_own(app):
    app.assistant._config.assistant.verify_rounds = 1
    script(
        app, *REACT_PAIN, "Every study of the database.",
        "VERDICT: no\nIt is not about pain.",
        *REACT_PAIN[1:], "Every study again.", "VERDICT: no\nStill not.",
    )
    app._run_line(".llm Which studies mention pain?")
    text = output(app)
    summary = text.index("Summary")  # the log of the steps has none
    query = text.index("DATALOG query")
    assert summary < text.index("Reads back as: Every study again.", summary)
    assert text.index("Reads back as", summary) < query
    # What the model said the query does is in the panel, not below the query.
    assert summary < text.index("pain", summary) < query
    # The warning of the check stays after the query it is about.
    assert query < text.index("may not answer the question")
    assert "Reads back as" not in text[query:]


def test_ask_out_of_steps_says_it_is_no_final_answer(app):
    """
    Out of steps, the last query that gave rows is shown under a summary
    saying it is no final answer, and the ``done`` event says so too.
    """
    from neurolang_apps.utils.llm.agent import AgentResult
    from neurolang_apps.utils.tui.assistant import _done_event

    script(app, REACT_PAIN[0])
    app._run_line(".llm --steps 1 Which studies mention pain?")
    text = output(app)
    summary = text.index("Summary")
    assert summary < text.index("Out of steps", summary) < text.index(
        "DATALOG query"
    )
    assert app.pending_input.endswith("ans(s) :- mentions(s, 'pain')")
    done = _done_event(AgentResult(valid=True, out_of_steps=True))
    assert done["out_of_steps"]


def test_ask_shows_the_query_read_back(app):
    app.assistant._config.assistant.verify_rounds = 1
    script(
        app, *REACT_PAIN, "Every study of the database.",
        "VERDICT: no\nIt is not about pain.",
        *REACT_PAIN[1:], "Every study again.", "VERDICT: no\nStill not.",
    )
    app._run_line(".llm Which studies mention pain?")
    text = output(app)
    assert "→ verify()" in text
    assert "Reads back as: Every study again." in text
    assert "may not answer the question: Still not." in text


def test_explain_reads_the_last_query_in_english(app):
    app._run_line("ans(s) :- mentions(s, 'pain')")
    client = script(app, "The studies that mention the term pain.")
    app._run_line(".explain")
    assert not app.failed
    assert "Reads as: The studies that mention the term pain." in output(app)
    request = client.requests[0]["messages"][2]["content"]
    assert "ans(s) :- mentions(s, 'pain')" in request
    assert "Datalog" in client.requests[0]["messages"][1]["content"]


def test_explain_without_a_query_or_with_an_arg_says_the_usage(app):
    app._run_line(".explain")
    assert app.failed and "Run a query first" in output(app)
    app._run_line(".explain ans(s) :- study(s)")
    assert "Usage: .explain" in output(app)


SENTENCES = json.dumps([
    {"sentence": "The studies that mention the term pain.", "rules": [1]},
])


def test_describe_puts_the_last_query_in_words(app):
    app._run_line("ans(s) :- mentions(s, 'pain')")
    events = []
    app.agent_events = events.append
    client = script(app, SENTENCES, '["The studies mentioning pain"]')
    app._run_line(".describe")
    assert not app.failed and len(client.requests) == 2
    assert "The studies that mention the term pain." in output(app)
    assert app.pending_input == (
        "% The studies mentioning pain\nans(s) :- mentions(s, 'pain')"
    )
    (done,) = events
    assert done["event"] == "done" and done["valid"]
    assert done["explanation"] == "The studies that mention the term pain."
    assert done["sentences"] == [
        {"text": "The studies that mention the term pain.",
         "rules": ["ans"]},
    ]
    assert done["calls"] == 2


def test_describe_falls_back_to_a_paragraph_on_a_bad_reply(app):
    app._run_line("ans(s) :- mentions(s, 'pain')")
    events = []
    app.agent_events = events.append
    bad = json.dumps([{"sentence": "Pain.", "rules": [2]}])
    client = script(app, bad, "Studies on pain.", '["Pain"]')
    app._run_line(".describe")
    assert not app.failed and len(client.requests) == 3
    (done,) = events
    assert done["explanation"] == "Studies on pain."
    assert done["sentences"] == []
    assert app.pending_input.startswith("% Pain\n")


def test_describe_asks_no_comments_when_nothing_was_explained(app):
    app._run_line("ans(s) :- mentions(s, 'pain')")
    # each empty reply is asked again, once: the sentences, then the text
    client = script(app, "", "", "", "")
    app._run_line(".describe")
    assert len(client.requests) == 4
    assert not client.replies


def test_describe_asks_for_plain_words_and_explain_does_not(app):
    app._run_line("ans(s) :- mentions(s, 'pain')")
    client = script(app, SENTENCES, '["Pain"]', "Studies on pain.")
    app._run_line(".describe")
    app._run_line(".explain")
    described, _, explained = client.requests
    assert "1 to 4 sentences" in described["messages"][1]["content"]
    assert "1. ans(s)" in described["messages"][2]["content"]
    assert "4 sentences" not in explained["messages"][1]["content"]


def test_describe_refuses_a_query_that_did_not_run(app):
    app._run_line("ans(s) :- mentions(s, 'pain')")
    app._run_line("ans(s) :- mentions(s,")
    client = script(app, "unused")
    app._run_line(".describe")
    assert app.failed and not client.requests
    assert "Run a query first (the last one failed)." in output(app)


def test_describe_without_a_query_says_to_run_one(app):
    app._run_line(".describe")
    assert app.failed and "Run a query first" in output(app)


def test_describe_a_text_that_does_not_parse_asks_nothing(app):
    client = script(app, "unused")
    app._run_line(".describe ans(s) :- mentions(s,")
    assert app.failed and not client.requests
    assert app.pending_input == ""


def test_describe_a_text_with_no_rule_asks_nothing(app):
    client = script(app, "unused")
    app._run_line(".describe \n% only a note")
    assert app.failed and not client.requests


def test_describe_a_text_describes_it_without_running_it(app):
    client = script(app, SENTENCES, '["The studies mentioning pain"]')
    app._run_line(
        ".describe \nans(s) :- mentions(s, 'pain')"
    )
    assert not app.failed and len(client.requests) == 2
    assert app.last_query is None
    assert app.pending_input == (
        "% The studies mentioning pain\nans(s) :- mentions(s, 'pain')"
    )


def test_describe_the_last_query_text_passes_its_question(app):
    app._run_line("ans(s) :- mentions(s, 'pain')")
    app.assistant.last_run = ("Which studies?",) + app.assistant.last_run[1:] \
        if app.assistant.last_run else ("Which studies?", None)
    app.assistant.last_ran = app.last_query
    client = script(app, SENTENCES, '["The studies mentioning pain"]')
    app._run_line(".describe \nans(s) :-   mentions(s, 'pain')")
    assert "Which studies?" in client.requests[1]["messages"][-1]["content"]


def test_describe_keeps_the_comments_of_the_author_and_asks_for_the_rest(
    app,
):
    text = (
        "% my own words\nans(s) :- p(s)\n"
        "p(s) :- mentions(s, 'pain')"
    )
    two = json.dumps([
        {"sentence": "Pain studies.", "rules": [1, 2]},
    ])
    client = script(app, two, '["Studies with pain"]')
    app._run_line(f".describe\n{text}")
    assert not app.failed, output(app)
    asked = client.requests[1]["messages"][-1]["content"]
    assert "1. p(s)" in asked and "my own words" not in asked
    assert "ans(s)" not in asked
    assert app.pending_input == (
        "% my own words\nans(s) :- p(s)\n"
        "% Studies with pain\np(s) :- mentions(s, 'pain')"
    )
    # described again, nothing is asked for and nothing is duplicated
    commented, app.pending_input = app.pending_input, ""
    client = script(app, two)
    app._run_line(f".describe\n{commented}")
    assert len(client.requests) == 1
    assert app.pending_input == commented


def test_explain_reports_provider_errors(app):
    from neurolang_apps.utils.llm import LLMError

    class Failing:
        def complete(self, *args, **kwargs):
            raise LLMError("first: HTTP 401: bad key")

    app._run_line("ans(s) :- mentions(s, 'pain')")
    app.assistant.client = Failing()
    app._run_line(".explain")
    assert app.failed and "HTTP 401: bad key" in output(app)


def _first_user_message(client, index=0):
    return client.requests[index]["messages"][1]["content"]


def test_refine_starts_from_the_last_attempt_even_if_it_failed(app):
    wrong = "```datalog\nans(s) :- mention(s, 'pain')\n```"
    script(app, wrong, wrong)
    app._run_line(".ask Which studies mention pain?")
    assert app.failed
    client = script(app, "```datalog\nans(s) :- mentions(s, 'pain')\n```")
    app._run_line(".ask --refine Only the first one")
    assert app.pending_input == "ans(s) :- mentions(s, 'pain')"
    message = _first_user_message(client)
    assert "# Previous question\nWhich studies mention pain?" in message
    assert "ans(s) :- mention(s, 'pain')" in message
    assert "# What happened when it ran\n" in message
    assert "mention" in message.split("# What happened when it ran\n")[1]
    assert "# New question\nOnly the first one" in message


def test_refine_starts_from_the_query_run_since_with_its_error(app):
    script(app, "```datalog\nans(s) :- mentions(s, 'pain')\n```")
    app._run_line(".ask Which studies mention pain?")
    app._run_line("ans(s) :- nothing(s)")  # the visitor changed it
    client = script(app, "```datalog\nans(s) :- study(s)\n```")
    app._run_line(".ask --refine All of them")
    message = _first_user_message(client)
    assert "# Previous question\nWhich studies mention pain?" in message
    assert "ans(s) :- nothing(s)" in message
    assert "# What happened when it ran\n" in message
    assert "The query ran and gave no rows." in message
    assert "note: predicate nothing has no facts or rules" in message


def test_refine_tells_the_error_of_a_query_that_failed(app):
    app._run_line("ans(s) :- study(s")
    client = script(app, "```datalog\nans(s) :- study(s)\n```")
    app._run_line(".ask --refine Close the bracket")
    message = _first_user_message(client)
    assert "ans(s) :- study(s" in message
    assert "# What happened when it ran\nError:" in message


def test_refine_tells_the_rows_of_the_query_that_ran(app):
    app._run_line("ans(s, t) :- mentions(s, t)")
    client = script(app, "```datalog\nans(s) :- mentions(s, 'pain')\n```")
    app._run_line(".ask --refine Only the studies of pain")
    message = _first_user_message(client)
    assert "# Previous question" not in message  # it was typed, not asked
    assert "ans(s, t) :- mentions(s, t)" in message
    assert "2 rows" in message and "pain" in message and "fear" in message


def test_refine_tells_that_the_query_gave_no_rows(app):
    app._run_line("ans(s) :- mentions(s, 'joy')")
    client = script(app, "```datalog\nans(s) :- mentions(s, 'pain')\n```")
    app._run_line(".ask --refine Rather pain")
    assert "gave no rows" in _first_user_message(client)


def test_refine_with_nothing_to_start_from_says_so(app):
    app._run_line(".ask --refine Only the first one")
    assert app.failed and "Nothing to refine" in output(app)


def test_llm_refines_too_and_the_next_question_starts_afresh(app):
    app._run_line("ans(s, t) :- mentions(s, t)")
    client = script(app, *REACT_PAIN)
    app._run_line(".llm --refine Only the studies of pain")
    assert "# Previous Datalog query\nans(s, t) :- mentions(s, t)" in (
        _first_user_message(client)
    )
    client = script(app, *REACT_PAIN)
    app._run_line(".llm Which studies mention pain?")
    assert _first_user_message(client) == "Which studies mention pain?"


def test_refine_needs_a_question(app):
    app._run_line(".ask --refine")
    assert app.failed and "Usage: .ask" in output(app)


def test_describe_that_fails_keeps_the_usage_of_its_requests(app):
    from neurolang_apps.utils.llm import LLMError

    class Failing(ScriptedClient):
        def complete(self, messages, tools=None, temperature=0.0):
            if not self.replies:
                raise LLMError("second: HTTP 500")
            return super().complete(messages, tools, temperature)

    app._run_line("ans(s) :- mentions(s, 'pain')")
    app.assistant.client = Failing(["not sentences"])
    app._run_line(".describe")
    assert app.failed and "HTTP 500" in output(app)
    result, _ = app.assistant.last_usage
    assert result.calls == 1 and result.usage["input"] == 10
