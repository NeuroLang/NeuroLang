"""Tests for the page of how a query was evaluated."""


import re
from html.parser import HTMLParser

import pytest

pytest.importorskip("prompt_toolkit")
pytest.importorskip("rich")

from neurolang.frontend import NeurolangPDL  # noqa: E402
from neurolang_apps.utils.tui.query_plan import (  # noqa: E402
    evaluation, explanation_page, plan_blocks, plan_page, query_html,
    scripted, words_html
)
from neurolang_apps.utils.tui.web import WebRepl  # noqa: E402

class _Buttons(HTMLParser):
    """The ``(data-predicate, text)`` of the buttons of a page."""

    def __init__(self, page):
        super().__init__()
        self.found, self._open = [], None
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        if tag == "button":
            self._open = [dict(attrs).get("data-predicate"), ""]
            self.found.append(self._open)

    def handle_data(self, data):
        if self._open:
            self._open[1] += data

    def handle_endtag(self, tag):
        if tag == "button":
            self._open = None


def buttons(page):
    return [tuple(found) for found in _Buttons(page).found]


PLAN = """── deterministic stratum ──
── rule ans(r, t) :-
    activated(r, s),
    mentions(s, t) ──
[solver: a note]
⋈ ‹3 rows›
├─ activated(r, s) ‹3 rows›
└─ σ[v > 0.05] ‹2 rows›
   └─ tfidf(s, t, v) ‹1,200 rows›
(fixpoint reached after 2 iterations)"""


def test_the_output_of_ra_is_split_by_its_titles():
    blocks = plan_blocks(PLAN)
    assert [title for title, _ in blocks] == [
        "deterministic stratum",
        "rule ans(r, t) :-\n    activated(r, s),\n    mentions(s, t)",
    ]
    assert blocks[0][1] == [] and len(blocks[1][1]) == 6


def test_the_lines_of_a_block_stay_in_it_as_printed():
    text = PLAN.replace(
        "[solver: a note]", "‹1,500 rows from 1,500›\nnumerator:"
    )
    (_, first), (_, second) = plan_blocks(text)
    assert first == []
    assert second[:2] == ["‹1,500 rows from 1,500›", "numerator:"]
    assert second[-1] == "(fixpoint reached after 2 iterations)"
    page = evaluation(text, [])
    assert "<pre>‹1,500 rows from 1,500›\nnumerator:\n⋈ ‹3 rows›" in page
    assert "(fixpoint reached after 2 iterations)</pre></details>" in page


def test_a_page_has_the_plans_and_the_sparql_queries():
    page = evaluation(PLAN, [
        "http://e/sparql: 2 rows in 0.10 s: SELECT ?x WHERE { ?x a <C> }",
        "The labels of 3 IRIs of http://e/sparql were not fetched: x",
        "Traceback (most recent call last):",
    ])
    assert page.count("<details") == 1 + 1  # rule, one sparql
    assert "Each box shows how the engine computed one rule" in page
    assert "<h3>deterministic stratum</h3>" in page
    assert "<pre>SELECT ?x WHERE { ?x a &lt;C&gt; }</pre>" in page
    assert "<summary>http://e/sparql: 2 rows in 0.10 s</summary>" in page
    assert "Traceback" not in page and "labels" not in page
    assert "<h2>SPARQL" not in evaluation(PLAN, ["a warning"])


def test_plan_runs_the_last_query_and_shows_its_plan():
    nl = NeurolangPDL()
    nl.add_tuple_set([("A", 1), ("B", 1), ("A", 2)], name="activated")
    nl.add_tuple_set([(1, "memory", .1), (2, "pain", .2)], name="tfidf")
    repl = WebRepl(nl, html=True)
    reply = repl.submit(
        "ans(r, t) :- activated(r, s), tfidf(s, t, v), (v > 0.05)"
    )
    assert 'id="plan-offer"' in reply.graph
    assert '"neurolang-locate"' in reply.graph
    assert '"neurolang-select"' in reply.graph
    assert "How it was evaluated" not in reply.graph
    reply = repl.submit(".plan")
    assert not reply.failed
    assert "How it was evaluated" in reply.graph
    assert "‹3 rows›" in reply.graph and "tfidf(s, t, v)" in reply.graph
    assert "SPARQL queries" not in reply.graph


def test_plan_with_no_query_says_so():
    reply = WebRepl(NeurolangPDL(), html=False).submit(".plan")
    assert "No query has been run yet." in reply.html


def test_plan_after_a_failing_query_shows_no_page():
    nl = NeurolangPDL()
    nl.add_tuple_set([("A", 1)], name="activated")
    repl = WebRepl(nl, html=True)
    assert repl.submit("ans(x) :- activated(x)").failed
    reply = repl.submit(".plan")
    assert reply.failed
    assert not reply.graph
    assert "Error" in reply.html


def test_a_block_of_a_rule_names_the_node_of_its_predicate():
    """Its graph selects it, and it selects the graph's node: the head of the
    rule without the adornment of the magic sets, nor the magic_ of its
    filter; the blocks of strata and queries name none."""
    page = evaluation(
        "── deterministic stratum ──\n"
        "── rule magic_mentions^bf_0(s) :-\n    activated(r, s) ──\n"
        "activated(r, s) ‹4 rows›\n"
        "── rule ans(r, t) :-\n    mentions^bf_0(s, t) ──\n"
        "mentions^bf_0(s, t) ‹3 rows›", [],
    )
    assert re.findall(r'data-predicate="([^"]*)"', page) == [
        "mentions", "ans",
    ]
    assert "graph-select" in page


COMMENTED = (
    "% the <b>older</b>\nolder(n) :- person(n, a), (a > 4)\n"
    "ans(n) :- older(n)\n% the answer\nans2(n) :- older(n)"
)


def test_the_words_are_a_button_per_commented_rule_escaped():
    page = words_html("Who & why.", COMMENTED)
    assert "<p>Who &amp; why.</p>" in page
    # the rule without a comment: none
    assert buttons(page) == [("older", "the <b>older</b>"),
                             ("ans2", "the answer")]
    assert "<b>" not in page and not buttons(words_html("Why.", "a(x)"))
    assert words_html("", "a(x)") == ""


def test_a_commented_out_rule_is_no_description_and_no_name_no_attribute():
    page = words_html("", "% old(x) :- foo(x)\nans(x) :- p(x)")
    assert page == ""
    page = words_html("", "% about it\n(x) :- p(x)")
    assert buttons(page) == [(None, "about it")]
    assert buttons(query_html("(x) :- p(x)")) == [(None, "(x) :- p(x)")]


def test_the_query_is_text_a_button_per_rule_with_its_comments():
    page = query_html(COMMENTED)
    found = buttons(query_html(COMMENTED))
    assert [name for name, _ in found] == ["older", "ans", "ans2"]
    assert found[0][1].startswith("% the <b>older</b>\n")
    assert "<b>" not in page and query_html("") == ""


class _App:
    failed = False


def _toy_app(monkeypatch, plan):
    from neurolang_apps.utils.tui import query_plan

    monkeypatch.setattr(
        query_plan, "last_query_page",
        lambda app, title="", extra="", before="": (
            f"<h1>{title}</h1>{before}<svg></svg>{extra}"
        ),
    )
    monkeypatch.setattr(query_plan, "plan_output", plan)
    return query_plan


def test_an_explanation_page_has_the_words_then_the_plan(monkeypatch):
    _toy_app(monkeypatch, lambda app: "<div class=evaluation>RA</div>")
    page = explanation_page(_App(), "Why.", COMMENTED, title="T")
    assert page.startswith("<h1>T</h1>")
    # the words come under the title, before the graph, then the plan
    assert page.index("In plain words") < page.index("The query")
    assert page.index("The query") < page.index("<svg>")
    assert page.index("<svg>") < page.index("RA")
    assert "graph-select" in page


def test_an_explanation_page_stands_without_its_plan(monkeypatch):
    calls = []

    def failing(app):
        calls.append(app)
        raise ValueError("no plan")

    _toy_app(monkeypatch, failing)
    page = explanation_page(_App(), "Why.", COMMENTED)
    assert "In plain words" in page and "<div class=evaluation>" not in page
    assert "graph-select" in page
    _toy_app(monkeypatch, lambda app: None)
    assert "RA" not in explanation_page(_App(), "", COMMENTED)
    explanation_page(_App(), "", COMMENTED, plan=False)
    assert len(calls) == 1
    assert plan_page(_App()) is None


def test_an_explanation_page_without_its_graph_has_the_words_and_plan(
    monkeypatch
):
    query_plan = _toy_app(monkeypatch, lambda app: "<div>RA</div>")

    def failing(app, *args, **kwargs):
        raise ValueError("no graph")

    monkeypatch.setattr(query_plan, "last_query_page", failing)
    page = explanation_page(_App(), "Why.", COMMENTED, title="T")
    assert page.startswith("<!DOCTYPE html>") and "<title>T</title>" in page
    assert "In plain words" in page and "RA" in page
    assert "<style>" in page and "graph-select" in page


def test_a_failed_plan_run_restores_the_failed_flag(monkeypatch):
    app = _App()

    def failing(app):
        app.failed = True
        raise ValueError("no plan")

    _toy_app(monkeypatch, failing)
    explanation_page(app, "Why.", COMMENTED)
    assert app.failed is False


def test_the_words_buttons_are_guarded_like_the_plan_blocks():
    script = scripted("")
    words = script[script.index(".words [data-predicate]"):]
    assert "if (node()) select(" in words
