"""Tests for the graph of a query: its data, rules and probabilities."""

import io
import json
import re
from pathlib import Path
from html.parser import HTMLParser

import pandas as pd
import pytest

pytest.importorskip("prompt_toolkit")
pytest.importorskip("rich")

from rich.console import Console  # noqa: E402

from neurolang.frontend import NeurolangPDL  # noqa: E402
from nl_expr.expressions import Symbol  # noqa: E402
from neurolang_apps.utils.tui.app import (  # noqa: E402
    InteractiveTuiApp, TuiSettings
)
from neurolang_apps.utils.tui.query_graph import (  # noqa: E402
    _BAND, _height, _relation_svg, _subtitle, _width,
    PLAN_MESSAGE, PLAN_OFFER, graph_page, last_query_page, query_graph
)
from neurolang_apps.utils.tui.statements import (  # noqa: E402
    DATALOG_CONTINUATIONS,
)
from neurolang_apps.utils.tui.web import WebRepl  # noqa: E402

CO_ACTIVATION = (
    "ans(r1, r2, p) :- PROB[(activated(r1, s), activated(r2, s), "
    "selected_study(s), (r1 < r2)) // (mentions(s, 'memory'), "
    "selected_study(s))] = p"
)


def _engine():
    """An engine as the registry's: data, a choice of a study, rules."""
    nl = NeurolangPDL()
    nl.add_tuple_set([("A", 1), ("B", 1), ("A", 2)], name="activated")
    nl.add_tuple_set([(1, "memory", .1), (2, "pain", .2)], name="tfidf")
    nl.add_uniform_probabilistic_choice_over_set(
        [(1,), (2,)], name="selected_study"
    )
    nl.add_probabilistic_facts_from_tuples([(.5, "A")], name="reliable")
    nl.execute_datalog_program(
        "mentions(s, t) :- tfidf(s, t, v), (v > 0.05)\n"
        "p_given(t, r, PROB) :- (activated(r, s) & selected_study(s)) "
        "// (mentions(s, t) & selected_study(s))"
    )
    return nl


@pytest.fixture
def nl():
    return _engine()


def _name(node):
    """The name of a node in the tests: PROB for a probability in a body."""
    return "PROB" if node.id.startswith("fresh_") else node.id


def _nodes(graph):
    return {_name(node): node for node in graph.nodes}


def _kinds(graph):
    return {name: node.kind for name, node in _nodes(graph).items()}


def _edges(graph):
    """The edges as (source, target, kind), once per atom using them."""
    names = {node.id: _name(node) for node in graph.nodes}
    return sorted(
        (names[e.source], names[e.target], e.kind) for e in graph.edges
    )


def _prob(graph):
    [node] = [n for n in graph.nodes if n.kind == "probability"]
    return node


def test_the_graph_goes_from_the_data_to_the_answer(nl):
    graph = query_graph(nl, CO_ACTIVATION)
    assert _kinds(graph) == {
        "activated": "data", "tfidf": "data", "selected_study": "choice",
        "mentions": "rule", "PROB": "probability", "ans": "answer",
    }
    # activated is used twice, joined with itself: an edge for each use.
    assert _edges(graph) == sorted([
        ("activated", "PROB", "uses"), ("activated", "PROB", "uses"),
        ("selected_study", "PROB", "uses"),
        ("mentions", "PROB", "given"),
        ("selected_study", "PROB", "given"),
        ("tfidf", "mentions", "uses"),
        ("PROB", "ans", "uses"),
    ])


def test_each_atom_is_a_row_where_its_edge_arrives(nl):
    graph = query_graph(nl, CO_ACTIVATION)
    prob = _prob(graph)
    assert [(row.kind, row.text) for row in prob.rows] == [
        ("atom", "activated(r1, s)"), ("atom", "activated(r2, s)"),
        ("atom", "selected_study(s)"), ("filter", "r1 < r2"),
        ("heading", "given"),
        ("atom", "mentions(s, 'memory')"), ("atom", "selected_study(s)"),
    ]
    names = {node.id: _name(node) for node in graph.nodes}
    arrivals = sorted(
        (names[e.source], prob.rows[e.row].text) for e in graph.edges
        if e.target == prob.id
    )
    assert arrivals == [
        ("activated", "activated(r1, s)"), ("activated", "activated(r2, s)"),
        ("mentions", "mentions(s, 'memory')"),
        ("selected_study", "selected_study(s)"),
        ("selected_study", "selected_study(s)"),
    ]
    [answer] = [n for n in graph.nodes if n.kind == "answer"]
    assert answer.rows[0].text.startswith("PROB[")
    assert "fresh" not in answer.rows[0].text


def test_a_rule_tells_how_it_combines_its_rows(nl):
    graph = query_graph(
        nl,
        "pair(r1, r2) :- activated(r1, s), activated(r2, s), (r1 < r2)\n"
        "both(r, t) :- activated(r, s), tfidf(u, t, v)\n"
        "n(r, count(s)) :- activated(r, s)\n"
        "half(r, h) :- n(r, c), (h == c / 2)\n"
        "ans(r1, r2, t, c) :- pair(r1, r2), both(r1, t), n(r1, c), "
        "half(r1, h)",
    )
    nodes = _nodes(graph)
    assert nodes["pair"].label == "pair(r1, r2)"
    assert "joined on s" in nodes["pair"].notes
    assert "a row for each (r1, r2), for some s" in nodes["pair"].notes
    assert "every combination of their rows" in nodes["both"].notes
    assert "count(s) for each (r)" in nodes["n"].notes
    assert [n for n in nodes["half"].notes if n.startswith("h = ")]
    assert not [n for n in nodes["half"].notes if "for some" in n]
    assert "joined on r1" in nodes["ans"].notes


def test_a_probability_tells_how_it_is_computed(nl):
    notes = _prob(query_graph(nl, CO_ACTIVATION)).notes
    assert "joined on s" in notes
    assert "p = P(A, C) / P(C): A above given, C below" in notes
    assert "a probability p for each (r1, r2), summing over s" in notes
    # One line of the formula; what the choice is, is said by its node.
    assert not [n for n in notes if "chooses" in n or "so p is" in n]
    plain = _prob(query_graph(
        nl, "ans(r, p) :- PROB[activated(r, s), selected_study(s)] = p"
    )).notes
    assert "p = P(A), the share of the choices where A holds" in plain
    assert not [n for n in plain if "chooses" in n or "so p is" in n]


def test_a_random_choice_says_its_probabilities_once(nl):
    graph = query_graph(nl, CO_ACTIVATION)
    [choice] = [n for n in graph.nodes if n.kind == "choice"]
    assert (
        "chooses one of its rows, each with probability 1/2"
        in choice.detail.splitlines()
    )
    assert _subtitle(choice) == "random choice · 2 rows, 1/2 each"
    # Said by the choice only, not by the probability that uses it.
    page = graph_page(graph, "q")
    data = json.loads(
        page.split('id="nodes">')[1].split("</script>")[0]
    )
    said = [
        k for k, v in data.items()
        if "each with probability" in v["detail"]
    ]
    assert said == [choice.id]
    assert "random choice · 2 rows, 1/2 each" in page


def test_no_share_is_claimed_with_probabilistic_facts_upstream(nl):
    notes = _prob(query_graph(
        nl,
        "trusted(r) :- reliable(r)\n"
        "ans(r, p) :- PROB[activated(r, s), selected_study(s), trusted(r)]"
        " = p",
    )).notes
    assert not any("share" in note for note in notes)
    assert any(
        "selected_study" in note and "reliable" in note for note in notes
    )


def test_no_share_is_claimed_for_a_choice_not_uniform(nl):
    nl.add_probabilistic_choice_from_tuples(
        [(.9, 1), (.1, 2)], name="weighted"
    )
    notes = _prob(query_graph(
        nl, "ans(r, p) :- PROB[activated(r, s), weighted(s)] = p"
    )).notes
    assert not any("share" in note for note in notes)
    assert any("weighted" in note for note in notes)


def test_the_edges_tell_what_flows_through_them(nl):
    graph = query_graph(nl, CO_ACTIVATION)
    names = {node.id: _name(node) for node in graph.nodes}
    flows = {(names[e.source], names[e.target], e.flow) for e in graph.edges}
    assert ("tfidf", "mentions", "rows") in flows
    assert ("selected_study", "PROB", "uncertain") in flows
    assert ("PROB", "ans", "probabilities") in flows


def test_the_answer_knows_its_probability_columns(nl):
    graph = query_graph(nl, CO_ACTIVATION)
    assert _nodes(graph)["ans"].probabilities == (2,)
    graph = query_graph(nl, "ans(p, r) :- p_given('memory', r, p)")
    assert _nodes(graph)["ans"].probabilities == (0,)


def test_a_conditional_probability_of_the_engine_is_read_back(nl):
    """The engine solves p_given as p_given^cond_num / p_given^cond_den:
    the graph shows p_given as it is written."""
    graph = query_graph(nl, "ans(r, p) :- p_given('memory', r, p)")
    assert _kinds(graph)["p_given"] == "probability"
    assert _nodes(graph)["p_given"].label == "p_given(t, r, PROB)"
    assert _edges(graph) == sorted([
        ("activated", "p_given", "uses"),
        ("selected_study", "p_given", "uses"),
        ("mentions", "p_given", "given"),
        ("selected_study", "p_given", "given"),
        ("tfidf", "mentions", "uses"),
        ("p_given", "ans", "uses"),
    ])


def test_a_copy_of_a_stored_relation_of_no_name_is_data(nl):
    """As activated, which the engine precomputes and stores."""
    stored = Symbol.fresh()
    nl.program_ir.add_extensional_predicate_from_tuples(
        stored, [("A",), ("B",)]
    )
    nl.execute_datalog_program(f"region(r) :- {stored.name}(r)")
    graph = query_graph(nl, "ans(r) :- region(r)")
    assert _kinds(graph) == {"region": "data", "ans": "answer"}
    assert "2 rows" in _nodes(graph)["region"].detail


def test_rules_using_a_random_choice_are_probabilistic(nl):
    graph = query_graph(
        nl,
        "active(r, s) :- activated(r, s), selected_study(s)\n"
        "trusted(r) :- reliable(r)\n"
        "named(r) :- activated(r, s)\n"
        "maybe(r) :: 0.5 :- activated(r, s)\n"
        "likely(r) :- maybe(r)\n"
        "ans(r, p) :- PROB[active(r, s), trusted(r), likely(r)] = p, named(r)",
    )
    kinds = _kinds(graph)
    assert kinds["active"] == kinds["trusted"] == "probabilistic"
    assert kinds["maybe"] == kinds["likely"] == "probabilistic"
    assert kinds["reliable"] == "facts"
    assert kinds["named"] == "rule"
    assert kinds["ans"] == "answer"
    assert any("selected_study" in n for n in _nodes(graph)["active"].notes)


def test_a_negated_atom_is_its_own_kind_of_edge_and_row(nl):
    graph = query_graph(nl, "ans(s) :- activated(r, s), ~mentions(s, 'pain')")
    assert ("mentions", "ans", "negated") in _edges(graph)
    assert ("activated", "ans", "uses") in _edges(graph)
    rows = [(row.kind, row.text) for row in _nodes(graph)["ans"].rows]
    assert ("negated", "not mentions(s, 'pain')") in rows


def test_a_recursive_rule_depends_on_itself(nl):
    graph = query_graph(
        nl,
        "near(x, y) :- activated(x, s), activated(y, s)\n"
        "near(x, z) :- near(x, y), near(y, z)\n"
        "ans(x, y) :- near(x, y)",
    )
    assert ("near", "near", "uses") in _edges(graph)
    assert _kinds(graph)["near"] == "rule"
    assert [row.text for row in _nodes(graph)["near"].rows if (
        row.kind == "heading"
    )] == ["or"]


def test_the_data_show_their_columns_and_size(nl):
    graph = query_graph(
        nl, "ans(s) :- mentions(s, 'pain')",
        descriptions={"tfidf": "TF-IDF of the terms of the studies"},
        columns={"tfidf": ("study", "term", "tfidf")},
    )
    nodes = _nodes(graph)
    assert nodes["tfidf"].columns == "study, term, tfidf"
    assert "TF-IDF of the terms" in nodes["tfidf"].detail
    assert "2 rows" in nodes["tfidf"].detail
    assert "tfidf(s, t, v)" in nodes["mentions"].detail


def test_aggregations_have_no_fresh_names(nl):
    graph = query_graph(
        nl, "q(r, n) :- AGGREGATE[r](activated(r, s) @ count(s)) = n\n"
        "ans(r, n) :- q(r, n)",
    )
    assert _kinds(graph) == {"q": "rule", "activated": "data", "ans": "answer"}
    assert not any("fresh" in n.label for n in graph.nodes)


class _Outline(HTMLParser):
    """The viewport of a page, and the landmarks its h1 is in."""

    VOID = {"meta", "link", "br", "img", "input", "path", "rect", "circle"}

    def __init__(self):
        super().__init__()
        self.open, self.viewport, self.heading_in = [], "", None

    def handle_starttag(self, tag, attrs):
        if tag == "meta" and dict(attrs).get("name") == "viewport":
            self.viewport = dict(attrs).get("content", "")
        if tag == "h1" and self.heading_in is None:
            self.heading_in = [t for t in self.open if t == "main"]
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_endtag(self, tag):
        if tag in self.open:
            while self.open.pop() != tag:
                pass


def test_the_page_draws_every_node_and_explains_the_kinds(nl):
    page = graph_page(query_graph(nl, CO_ACTIVATION), "Last query")
    assert page.startswith("<!DOCTYPE html>") and "<svg" in page
    # at the width of a phone, with its heading in a main landmark
    outline = _Outline()
    outline.feed(page)
    assert outline.viewport and outline.heading_in == ["main"]
    for name in ("activated", "selected_study", "mentions(s, t)", "ans"):
        assert f">{name}" in page
    assert "r1 &lt; r2" in page and "r1 < r2" not in page
    for kind in ("Data", "Random choice", "Probability", "uncertain rows"):
        assert kind in page
    assert 'class="histogram"' not in page


def test_the_page_follows_the_theme_of_the_repl_and_says_its_height(nl):
    page = graph_page(query_graph(nl, CO_ACTIVATION), "Last query")
    style = page.split("<style>")[1].split("</style>")[0]
    # Light is the default, dark that of the REPL's dark theme or, with no
    # theme sent, of the system's.
    assert ":root[data-theme=dark]" in style
    assert ":root:not([data-theme])" in style
    assert "__DARK__" not in style
    assert "'neurolang-theme'" in page and "'neurolang-height'" in page
    assert "parent.postMessage" in page


def test_the_graph_starts_fitted_to_the_page_and_can_be_zoomed(nl):
    page = graph_page(query_graph(nl, CO_ACTIVATION), "Last query")
    assert 'class="graph fit"' in page
    style = page.split("<style>")[1].split("</style>")[0]
    # Fitted: never wider than the page, never larger than drawn.
    assert ".graph.fit svg { max-width: 100%; height: auto; }" in style
    for control in ("zoom-out", "zoom-fit", "zoom-in", "zoom"):
        assert f'id="{control}"' in page
    assert "Actual size" in page and "ctrlKey" in page  # and Ctrl+wheel


def test_the_graph_is_read_at_a_size_its_text_can_be_read_at_and_pans(nl):
    page = graph_page(query_graph(nl, CO_ACTIVATION), "Last query")
    script = page.split("<script>")[-1]
    style = page.split("<style>")[1].split("</style>")[0]
    # Fitted when that shows it at 90% or more, else at its size, on its
    # right (the answer) once it has a width; not the middle of its width,
    # where zooming around the centre leaves it.
    assert "zoomTo(fitted() >= 0.9 ? null : 1);" in script
    assert "graphBox.scrollLeft = graphBox.scrollWidth;" in script
    # The box is as high as a frame can show, so that its scrollbars are
    # within it; it is a region a keyboard can reach and scroll.
    assert ".graph { overflow: auto; max-height: 34rem;" in style
    assert 'tabindex="0" role="region"' in page
    # Dragged by a mouse; a finger scrolls the box by itself.
    for event in ("pointerdown", "pointermove", "pointerup"):
        assert f'"{event}"' in script
    assert 'event.pointerType !== "mouse"' in script
    # Zoom keeps the point under the pointer (or the centre of the box).
    assert "zoomTo((scale ?? fitted()) * (event.deltaY < 0" in script
    assert 'id="hint"' in page and "Drag to pan" in page
    assert "aria-pressed" in script
    # A finger needs 44px.
    assert "@media (pointer: coarse)" in style and "min-height: 44px" in style


def test_the_page_is_short_and_the_long_text_is_folded_away(nl):
    page = graph_page(query_graph(nl, CO_ACTIVATION), "Last query")
    assert '<p class="lead">' in page
    folded = page.split('<details class="how">')[1].split("</details>")[0]
    assert "Read from left to right" in folded and "<ul>" in folded
    assert "Read from left to right" not in page.split("<details")[0]
    # One chip a kind, with its meaning as a tooltip, beside the graph.
    chips = page.split('<ul class="chips"')[1].split("</ul>")[0]
    assert 'title="' in chips and "<b>" not in chips
    assert "Rows" in chips and "Data" in chips


def test_the_name_of_a_table_is_below_the_rim_of_its_cylinder(nl):
    graph = query_graph(nl, CO_ACTIVATION)
    node = next(node for node in graph.nodes if node.kind == "data")
    box = (0, 0, _width(node), _height(node, False))
    first = float(re.search(r'y="([0-9.]+)"', _relation_svg(node, box))[1])
    rim = 12  # the top of the cylinder: its ellipse, 2 * 6 high
    assert first - 11 >= rim  # a label's capitals are about 11 px high


def test_an_ontology_is_drawn_as_a_card_with_the_glyph_of_a_knowledge_graph():
    page = graph_page(query_graph(_ontology_engine(), ONTOLOGY_QUERY), "q")
    group = page.split('class="node ontology')[1].split("</g>")[0]
    # A rounded card with a band at its left, and in it three linked dots:
    # not an ellipse, and no dot or link outside the band.
    assert group.count("<rect") == 1 and 'class="kg-band"' in group
    assert group.count('class="kg-link"') == 3
    assert group.count('class="kg-neighbour"') == 3
    assert "<ellipse" not in group and "<polygon" not in group


def test_the_text_of_an_ontology_is_beside_its_band(nl):
    node = next(
        n for n in query_graph(_ontology_engine(), ONTOLOGY_QUERY).nodes
        if n.kind == "ontology"
    )
    box = (0, 0, _width(node), _height(node, False))
    first = float(re.search(r'x="([0-9.]+)"', _relation_svg(node, box))[1])
    assert first == _BAND + (box[2] - _BAND) / 2  # centred right of the band
    assert _width(node) > _BAND  # and it has room for it


def test_the_page_draws_the_distribution_of_the_probabilities(nl):
    graph = query_graph(nl, CO_ACTIVATION)
    frame = pd.DataFrame({"r1": ["A", "A"], "r2": ["B", "C"], "p": [.5, 1.]})
    page = graph_page(graph, "Last query", frame)
    assert 'class="histogram"' in page
    assert "p over the 2 rows" in page


def _app(nl):
    console = Console(file=io.StringIO(), width=100)
    return InteractiveTuiApp(
        nl, TuiSettings(engine_name="neurosynth"), console=console,
        err_console=console,
    )


def test_graph_shows_the_graph_of_the_last_query(nl):
    app = _app(nl)
    pages = []
    app.show_graph = pages.append
    app._handle_dot_command(".graph")
    assert "No query has been run yet" in app.console.file.getvalue()
    assert not pages
    app._execute_and_display("ans(s) :- mentions(s, 'pain')")
    app._handle_dot_command(".graph")
    [page] = pages
    assert ">mentions(s, t)" in page and ">tfidf" in page


def test_graph_draws_the_probabilities_of_the_last_result_only(nl):
    app = _app(nl)
    pages = []
    app.show_graph = pages.append
    app._execute_and_display(
        "ans(r, p) :- PROB[activated(r, s), selected_study(s)] = p"
    )
    app._handle_dot_command(".graph")
    assert 'class="histogram"' in pages[-1]
    # A query that fails has no rows: those of the last one are not its.
    app._execute_and_display(
        "ans(r, p) :- PROB[activated(r, s), selected_study(s)] = p, "
        "undefined_here(r)"
    )
    app._handle_dot_command(".graph")
    assert 'class="histogram"' not in pages[-1]


def test_the_page_gets_the_graph_of_a_query_it_runs(nl):
    repl = WebRepl(nl, engine_name="neurosynth")
    reply = repl.submit(
        "ans(r, p) :- PROB[activated(r, s), selected_study(s)] = p"
    )
    assert ">activated" in reply.graph
    assert 'class="histogram"' in reply.graph
    assert not repl.submit(".help").graph
    assert ">activated" in repl.submit(".graph").graph


def _ontology_engine():
    """The engine with the triples of an ontology beside a regular table."""
    from neurolang_apps.utils import conftest

    nl = _engine()
    nl.load_ontology(
        str(conftest.MINI_COGAT), individuals=True, names="prefixed"
    )
    return nl


ONTOLOGY_QUERY = "ans(l, s) :- rdfs:label(x, l), tfidf(s, l, v)"


def test_a_relation_from_an_ontology_is_not_a_regular_table():
    graph = query_graph(_ontology_engine(), ONTOLOGY_QUERY)
    nodes = _nodes(graph)
    assert nodes["rdfs:label"].kind == "ontology"
    assert nodes["tfidf"].kind == "data"


def test_the_page_draws_ontologies_apart_and_explains_them():
    nl = _ontology_engine()
    page = graph_page(query_graph(nl, ONTOLOGY_QUERY), "q")
    assert 'class="node ontology' in page
    assert 'class="node data' in page
    assert "swatch ontology" in page
    # With no ontology in the query, its kind is not in the legend.
    plain = graph_page(query_graph(_engine(), "ans(s) :- tfidf(s, t, v)"), "q")
    assert "swatch ontology" not in plain


def test_the_page_follows_the_graph_with_its_extra_html():
    """The page of the graph of a query ends with the HTML given, and the
    selection of a node is told to the page, for the plans."""
    graph = query_graph(_engine(), "ans(s) :- tfidf(s, t, v)")
    page = graph_page(graph, "q", extra="<p id=\"more\">more</p>")
    assert page.index("id=\"detail\"") < page.index("id=\"more\"")
    assert page.index("id=\"more\"") < page.index("id=\"nodes\"")
    assert "graph-select" in page
    assert 'id="more"' not in graph_page(graph, "q")


def test_the_graph_of_the_last_query_offers_the_plan_to_the_repl():
    repl = WebRepl(_engine(), html=True)
    assert not repl.submit("ans(s) :- tfidf(s, t, v)").failed
    assert PLAN_OFFER in last_query_page(repl.app)
    assert PLAN_OFFER not in last_query_page(repl.app, extra="")


def test_the_page_has_the_html_before_its_graph_under_the_title():
    graph = query_graph(_engine(), "ans(s) :- tfidf(s, t, v)")
    page = graph_page(graph, "q", before='<p id="words">words</p>')
    assert page.index("<h1>q</h1>") < page.index('id="words"')
    assert page.index('id="words"') < page.index('id="nodes"')
    assert 'id="words"' not in graph_page(graph, "q")


def test_the_graph_page_tells_the_notes_of_its_rules(nl):
    """Framed by the REPL, it sends how each rule combines its atoms, which
    the REPL words where a rule has no description of its own."""
    graph = query_graph(nl, "ans(s) :- mentions(s, t), selected_study(s)")
    page = graph_page(graph, "query")
    nodes = json.loads(
        re.search(r'id="nodes">(.*?)</script>', page, re.S).group(1)
    )
    noted = {node.id: "; ".join(node.notes) for node in graph.nodes}
    assert any(noted.values())
    assert {id: node["notes"] for id, node in nodes.items()} == noted


def test_the_message_of_the_plan_button_is_the_one_the_repl_listens_for():
    frames = (
        Path(__file__).parents[6] / "doc" / "_static" / "repl" / "frames.js"
    ).read_text()
    assert f'type === "{PLAN_MESSAGE}"' in frames


def test_the_messages_of_the_graph_are_those_the_repl_sends_and_listens_for():
    repl = Path(__file__).parents[6] / "doc" / "_static" / "repl"
    frames = (repl / "frames.js").read_text()
    graph = (Path(__file__).parents[1] / "query_graph.py").read_text()
    for message in ("neurolang-select", "neurolang-locate"):
        assert f'"{message}"' in frames and f'"{message}"' in graph


def test_the_continuations_of_rules_js_are_those_of_the_statements():
    rules = (
        Path(__file__).parents[6] / "doc" / "_static" / "repl" / "rules.js"
    ).read_text()
    listed = json.loads(re.search(r"CONTINUATIONS = (\[.*?\]);", rules).group(1))
    assert sorted(listed) == sorted(DATALOG_CONTINUATIONS)


def test_a_disjunctive_event_is_shown_in_parentheses(nl):
    graph = query_graph(
        nl, "ans(r, p) :- PROB[(reliable(r) | activated(r, 1))] = p"
    )
    assert "PROB[(reliable(r) ∨ activated(r, 1))]" in _prob(graph).detail
