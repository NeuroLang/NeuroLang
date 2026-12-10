"""Tests for the page of how a query was evaluated."""

import json
import re

import pytest

pytest.importorskip("prompt_toolkit")
pytest.importorskip("rich")

from neurolang.frontend import NeurolangPDL  # noqa: E402
from neurolang_apps.utils.tui.query_graph import query_graph  # noqa: E402
from neurolang_apps.utils.tui.query_plan import (  # noqa: E402
    evaluation, plan_blocks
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
        "refused in 1 s",
    ])
    assert page.count("<details") == 1 + 2  # rule, two sparql
    assert "<h3>deterministic stratum</h3>" in page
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
    assert page.count("data-predicate=") == 2
    assert 'data-predicate="mentions"' in page and 'data-predicate="ans"' in page
    assert "graph-select" in page


def test_the_graph_tells_the_repl_its_selection_and_takes_it_from_it():
    nl = NeurolangPDL()
    nl.add_tuple_set([("A", 1)], name="activated")
    repl = WebRepl(nl, html=True)
    graph = repl.submit("ans(r) :- activated(r, s)").graph
    assert '"neurolang-locate"' in graph and '"neurolang-select"' in graph
    page_nodes = json.loads(
        re.search(r'id="nodes">(.*?)</script>', graph, re.S).group(1)
    )
    noted = {
        node.id: "; ".join(node.notes)
        for node in query_graph(nl, "ans(r) :- activated(r, s)").nodes
    }
    assert {id: node["notes"] for id, node in page_nodes.items()} == noted
