"""Tests of the notes on constants matching no value of their sort."""

import pytest

from neurolang_apps.utils.tui import constant_notes as notes
from neurolang_apps.utils.tui.constant_notes import constant_notes


@pytest.fixture
def terms():
    """Return an engine with the neurosynth ``mentions`` of three terms."""
    from neurolang.frontend import NeurolangPDL

    nl = NeurolangPDL()
    nl.add_tuple_set([(10,), (11,)], name="study")
    nl.add_tuple_set(
        [(10, "pain", 0.5), (11, "fear", 0.4), (10, "memory", 0.5)],
        name="term_in_study_tfidf",
    )
    nl.execute_datalog_program(
        "mentions(s, t) :- term_in_study_tfidf(s, t, v), (v > 0.03)"
    )
    return nl


@pytest.mark.parametrize("program, note", [
    (
        "ans(s) :- mentions(s, 'Pain')",
        "'Pain' is not a term of the engine: mentions(...) matches no row "
        "with it; did you mean 'pain'?",
    ),
    (
        "ans(s) :- mentions(s, 'pian')",
        "'pian' is not a term of the engine: mentions(...) matches no row "
        "with it; did you mean 'pain'?",
    ),
    (
        "ans(s) :- mentions(s, 'fear conditioning')",
        "'fear conditioning' is not a term of the engine: mentions(...) "
        "matches no row with it.",
    ),
    (
        "ans(s) :- mentions(s, pain)",
        "pain in mentions(...) is a variable, matching every term: write "
        "'pain', quoted, for the term.",
    ),
    (
        "near(s, t) :- mentions(s, t)\nans(s) :- near(s, 'pian')",
        "'pian' is not a term of the engine: near(...) matches no row "
        "with it; did you mean 'pain'?",
    ),
])
def test_constants_matching_nothing_are_noted(terms, program, note):
    assert constant_notes(terms, "neurosynth", program) == [note]


@pytest.mark.parametrize("program", [
    "ans(s) :- mentions(s, 'pain')",
    "ans(s) :- mentions(s, t)",
    "ans(s, pain) :- mentions(s, pain)",
    "ans(s) :- mentions(s, 'Pain'",
])
def test_known_constants_and_variables_are_not_noted(terms, program):
    assert constant_notes(terms, "neurosynth", program) == []


def test_the_values_found_before_a_query_are_not_found_again(terms):
    """prepare, run where the engine is built, finds the terms; the notes
    of a query, in a session forked from there, read them."""
    notes.prepare(terms, "neurosynth")
    found = dict(notes._COLUMN_VALUES)
    assert any("pain" in values for _, values in found.values() if values)
    assert constant_notes(
        terms, "neurosynth", "ans(s) :- mentions(s, 'pian')"
    ) == ["'pian' is not a term of the engine: mentions(...) matches no "
          "row with it; did you mean 'pain'?"]
    assert notes._COLUMN_VALUES == found  # nothing more to find
    notes.prepare(terms, "")  # an engine without sorts has none to find


def test_without_declared_sorts_nothing_is_noted(terms):
    assert constant_notes(terms, "", "ans(s) :- mentions(s, 'x')") == []


def test_the_repl_prints_the_notes(terms):
    import io

    from rich.console import Console

    from neurolang_apps.utils.tui.app import InteractiveTuiApp, TuiSettings

    console = Console(file=io.StringIO(), width=200)
    app = InteractiveTuiApp(
        terms, TuiSettings(engine_name="neurosynth"), console=console,
        err_console=console,
    )
    app._execute_and_display("ans(s) :- mentions(s, pain)")
    assert (
        "note: pain in mentions(...) is a variable, matching every term"
        in console.file.getvalue()
    )


def test_the_assistant_tools_observe_the_notes(terms):
    from neurolang_apps.utils.llm.agent import Toolbox
    from neurolang_apps.utils.llm.context import EngineContext
    from neurolang_apps.utils.llm.validation import check_query, run_preview

    note = "Note: 'Pain' is not a term of the engine"
    query = "ans(s) :- mentions(s, 'Pain')"
    check = check_query(terms, query, "datalog", "neurosynth")
    assert check.ok and check.notes.startswith(note)
    assert not check_query(terms, query, "datalog").notes
    preview = run_preview(terms, query, "datalog", engine_name="neurosynth")
    assert preview.text.startswith(note) and preview.text.endswith("0 rows")

    toolbox = Toolbox(EngineContext(terms, "neurosynth"), "datalog")
    for tool in ("check_query", "run_query", "final_answer"):
        observation, _ = getattr(toolbox, f"tool_{tool}")(query)
        assert note in observation


def test_a_final_answer_with_notes_is_confirmed_first(terms):
    """The notes of an answer with rows are told once before it is."""
    from neurolang_apps.utils.llm.agent import Toolbox
    from neurolang_apps.utils.llm.context import EngineContext

    toolbox = Toolbox(EngineContext(terms, "neurosynth"), "datalog")
    query = "ans(s) :- mentions(s, pain)"
    observation, answer = toolbox.tool_final_answer(query)
    assert answer is None
    assert "Note: pain in mentions(...) is a variable" in observation
    observation, answer = toolbox.tool_final_answer(query)
    assert observation == "Accepted." and answer[0] == query


LABELS = ["neurolang:label", "rdf-schema:label"]


@pytest.mark.parametrize("entity, constant", [
    ("T_1", "'T_1'"),
    ("http://example.org/T_1", "<http://example.org/T_1>"),
    ("http://example.org/T_1", "'T_1'"),
    ("T_1", "<http://example.org/T_1>"),
])
def test_a_query_naming_an_entity_by_identifier_is_noted(entity, constant):
    from neurolang.frontend import NeurolangPDL

    nl = NeurolangPDL()
    nl.add_tuple_set([(entity, "pain")], name="neurolang:label")
    nl.add_tuple_set([(1, entity)], name="mentions")
    assert notes.identifier_notes(
        nl, f"ans(s) :- mentions(s, {constant})", LABELS
    ) == [
        f"{constant.strip('<>\'')!r} is an identifier, labelled 'pain' in "
        "neurolang:label: name it by its label, e.g. "
        "`neurolang:label`(x, 'pain'), so the query can be checked by "
        "reading it."
    ]
    by_label = "ans(s) :- neurolang:label(t, 'pain'), mentions(s, t)"
    assert notes.identifier_notes(nl, by_label, LABELS) == []
    assert notes.identifier_notes(
        nl, "ans(s) :- mentions(s, 'PAIN')", LABELS
    ) == []


def test_the_identifiers_of_an_ontology_are_noted_without_the_chase():
    import time

    from neurolang.frontend import NeurolangPDL
    from neurolang_apps.utils import conftest

    nl = NeurolangPDL()
    nl.load_ontology(str(conftest.MINI_COGAT), names="prefixed")
    start = time.time()
    named = notes.identifier_notes(
        nl, "ans(x) :- neurolang:subClassOf(x, 'CAO_00001')", LABELS
    )
    by_label = notes.identifier_notes(
        nl, "ans(x) :- neurolang:label(c, 'Memory'), "
        "neurolang:subClassOf(x, c)", LABELS + ["rdfs:label"],
    )
    assert time.time() - start < 5
    assert len(named) == 1 and "labelled 'Memory'" in named[0]
    assert by_label == []
