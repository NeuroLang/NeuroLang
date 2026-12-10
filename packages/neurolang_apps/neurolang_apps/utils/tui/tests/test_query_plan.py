"""Tests for the page of how a query was evaluated."""

import pytest

pytest.importorskip("prompt_toolkit")
pytest.importorskip("rich")

from neurolang.frontend import NeurolangPDL  # noqa: E402
from neurolang_apps.utils.tui.query_plan import (  # noqa: E402
    evaluation, plan_blocks, plan_steps
)
from neurolang_apps.utils.tui.web import WebRepl  # noqa: E402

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


def test_a_plan_is_a_tree_of_steps_with_their_rows():
    (_, lines), = plan_blocks(PLAN)[1:]
    (root,), notes = plan_steps(lines)
    assert notes == ["[solver: a note]", "(fixpoint reached after 2 iterations)"]
    assert (root.text, root.rows) == ("⋈ ‹3 rows›", 3)
    first, second = root.children
    assert first.children == [] and first.text == "activated(r, s) ‹3 rows›"
    (leaf,) = second.children
    assert leaf.rows == 1200 and leaf.children == []


def test_a_page_has_the_plans_and_the_sparql_queries():
    page = evaluation(PLAN, [
        "http://e/sparql: 2 rows in 0.10 s: SELECT ?x WHERE { ?x a <C> }",
        "refused in 1 s",
    ])
    assert page.count("<details") == 2 + 2 + 1  # rule, ⋈ and σ, sparql
    assert "<pre>SELECT ?x WHERE { ?x a &lt;C&gt; }</pre>" in page
    assert "<summary>http://e/sparql: 2 rows in 0.10 s</summary>" in page
    assert "<summary>refused in 1 s</summary>" in page


def test_plan_runs_the_last_query_and_shows_its_plan():
    nl = NeurolangPDL()
    nl.add_tuple_set([("A", 1), ("B", 1), ("A", 2)], name="activated")
    nl.add_tuple_set([(1, "memory", .1), (2, "pain", .2)], name="tfidf")
    repl = WebRepl(nl, html=True)
    reply = repl.submit(
        "ans(r, t) :- activated(r, s), tfidf(s, t, v), (v > 0.05)"
    )
    assert 'id="plan-offer"' in reply.graph
    assert "How it was evaluated" not in reply.graph
    reply = repl.submit(".plan")
    assert not reply.failed
    assert "How it was evaluated" in reply.graph
    assert "‹3 rows›" in reply.graph and "tfidf(s, t, v)" in reply.graph
    assert "SPARQL queries" not in reply.graph


def test_plan_with_no_query_says_so():
    reply = WebRepl(NeurolangPDL(), html=False).submit(".plan")
    assert "No query has been run yet." in reply.html
