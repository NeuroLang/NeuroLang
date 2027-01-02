import io
import warnings

import pytest
from neurolang.frontend import NeurolangPDL
from nl_expr.config import config

from ..context import EngineContext
from ..examples import Example
from ..validation import (
    _undefined_predicates,
    arity_errors,
    check_query,
    run_preview,
)


CUT_ONTOLOGY = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
:C0 a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty :s ; owl:someValuesFrom :C1 ] .
:C1 a owl:Class . :C2 a owl:Class .
:r owl:equivalentProperty :s .
:r owl:propertyChainAxiom ( :p :s ) .
:s rdfs:domain :C2 .
"""


def symbols(nl):
    """Return the names of the symbols of the engine."""
    return {getattr(s, "name", s) for s in nl.symbol_table}


@pytest.mark.parametrize("query, language", [
    ("ans(s) :- mentions(s, 'pain')", "datalog"),
    ("ans[pain](s) :- mentions(s, 'pain')", "datalog"),
    ("ans() :- mentions(1, 'pain')", "datalog"),
    # a predicate defined on a later line than the aggregate that uses it
    ("ans(n) :- AGGREGATE[](q(s) @ count(s)) = n\nq(s) :- study(s)",
     "datalog"),
])
def test_valid_queries(nl, query, language):
    result = check_query(nl, query, language)
    assert result.ok, result.message


@pytest.mark.parametrize("query, language, message", [
    ("", "datalog", "empty"),
    ("ans(s) :- mentions(s, 'pain'", "datalog", "parse error"),
    ("q(s) :- study(s)", "datalog", "add a rule whose head is ans"),
    ("ans(s) :- mention(s, 'pain')", "datalog",
     "predicate mention has no facts or rules — did you mean mentions?"),
    ("ans(s) :- mentions(s)", "datalog",
     "mentions has 2 columns, not 1"),
    # a head variable missing from the body, over a rule (the dry run
    # once passed it, and the run failed with a KeyError) or a relation
    ("p(s) :- mentions(s, 'pain')\nans(study) :- p(s)", "datalog",
     "the variable study of the head does not occur in the body"),
    ("ans(study) :- mentions(s, 'pain')", "datalog",
     "Use in the head the variables of the body (s)"),
])
def test_invalid_queries(nl, query, language, message):
    result = check_query(nl, query, language)
    assert not result.ok
    assert message in result.message


def test_predicates_generated_by_the_rewriting_are_not_undefined():
    """
    The warnings of a dry run name the predicates the rewriting of the
    query generates (magic sets): only those the
    query writes are undefined.
    """
    def warning(name):
        return warnings.WarningMessage(
            f"Symbol {name} used in rule body has no entry in the symbol "
            "table. Types cannot be inferred for this predicate.",
            UserWarning, "", 0,
        )

    caught = [warning(name) for name in (
        "magic_cooccurrence^fb_0", "roi_study_0", "mention",
    )]
    query = "roi_study(s) :- mention(s, 'pain')"
    assert _undefined_predicates(caught, ["mentions"], query) == [
        "predicate mention has no facts or rules — did you mean mentions?"
    ]


def test_checks_leave_the_engine_unchanged(nl):
    before = symbols(nl)
    check_query(nl, "q(s) :- study(s)\nans(s) :- q(s)", "datalog")
    run_preview(nl, "q(s) :- study(s)\nans(s) :- q(s)", "datalog")
    assert symbols(nl) == before


def test_arity_errors_ignore_strings_and_functions(nl):
    assert arity_errors(nl, "ans(s) :- mentions(s, 'a, b'), exp(s)") == []


def test_run_preview(nl):
    preview = run_preview(nl, "ans(s, t) :- mentions(s, t)", "datalog", 2)
    assert preview.ok and preview.rows == 4
    assert preview.text.startswith("4 rows; columns s, t")
    assert len(preview.text.splitlines()) == 4
    pain = run_preview(nl, "ans(study) :- mentions(study, 'pain')", "datalog")
    assert pain.rows == 1 and "columns study" in pain.text


def test_run_preview_of_several_results(nl):
    preview = run_preview(
        nl, "ans[a](s) :- study(s)\n"
        "ans[b](s) :- mentions(s, 'fear')", "datalog",
    )
    assert preview.rows == 4
    assert "a: 3 rows" in preview.text and "b: 1 rows" in preview.text


def test_a_preview_keeps_the_whole_result(nl):
    preview = run_preview(nl, "ans(s, t) :- mentions(s, t)", "datalog", 2)
    [(title, frame)] = preview.frames
    assert title == "" and len(frame) == 4  # the text shows 2 rows only
    several = run_preview(
        nl, "ans[a](s) :- study(s)\n"
        "ans[b](s) :- mentions(s, 'fear')", "datalog",
    )
    assert [(t, len(f)) for t, f in several.frames] == [("a", 3), ("b", 1)]


def test_a_preview_is_ranked_by_its_last_column_of_decimals(nl):
    nl.add_tuple_set(
        [("a", 0.1, 3), ("b", 0.9, 1), ("c", 0.5, 2)], name="score"
    )
    preview = run_preview(nl, "ans(l, x, n) :- score(l, x, n)", "datalog")
    [(_, frame)] = preview.frames
    assert list(frame["l"]) == ["b", "c", "a"]
    assert preview.text.splitlines()[2].split()[0] == "b"


def test_the_whole_result_comes_back_from_the_child_process(forking, nl):
    preview = run_preview(
        nl, "ans(s, t) :- mentions(s, t)", "datalog", 2, timeout=30,
    )
    [(_, frame)] = preview.frames
    assert len(frame) == 4 and list(frame.columns) == ["s", "t"]


def test_a_result_too_large_or_boolean_is_not_kept(nl, monkeypatch):
    from .. import validation

    monkeypatch.setattr(validation, "MAX_KEPT_CELLS", 3)
    large = run_preview(nl, "ans(s, t) :- mentions(s, t)", "datalog")
    assert large.ok and large.frames is None
    assert run_preview(nl, "ans() :- mentions(s, t)", "datalog").frames is None


def test_run_preview_error(nl):
    preview = run_preview(nl, "ans(s) :- mentions(s, 'pain'", "datalog")
    assert not preview.ok and "parse error" in preview.text


def test_schema_summary(nl):
    nl.execute_datalog_program("pain_study(s) :- mentions(s, 'pain')")
    summary = EngineContext(nl).schema_summary()
    lines = summary.splitlines()
    assert "- mentions(c0, c1) [stored, 4 rows]" in lines
    assert "- study(c0) [stored, 3 rows]" in lines
    assert "- pain_study(s) [rule]" in lines
    assert lines[-1].startswith("Functions: ") and "exp" in lines[-1]


def test_schema_summary_uses_the_engine_configuration(nl, monkeypatch):
    declared = {"mentions": {
        "columns": ["study_id", "term"], "description": "Studies and terms",
    }}
    monkeypatch.setattr(
        "neurolang_apps.utils.llm.context.declared_predicates",
        lambda name: declared,
    )
    context = EngineContext(nl, "neurosynth")
    # the sort of a column not named after it follows it
    assert (
        "- mentions(study_id: study, term) — Studies and terms "
        "[stored, 4 rows]" in context.schema_summary()
    )
    assert "mentions(1, 'pain')" in context.search_values(
        "pain", "mentions", "term"
    )


def test_describe_and_search(nl):
    context = EngineContext(nl)
    description = context.describe("mentions", rows=2)
    assert description.startswith("mentions(c0, c1) [stored, 4 rows]")
    assert "4 rows, e.g.:" in description
    assert "Did you mean mentions" in context.describe("mention")
    assert context.search_values("PAIN", "mentions", "c1") == (
        "Facts with values containing 'PAIN':\n"
        "mentions(1, 'pain')\nmentions(2, 'chronic pain')"
    )
    assert context.search_values("pain", "mentions", 1).splitlines()[1:] \
        == ["mentions(1, 'pain')", "mentions(2, 'chronic pain')"]
    assert context.search_values("memroy", "mentions", "c1") == (
        "No value of mentions contains 'memroy'; its values are: "
        "'chronic pain', 'fear', 'memory', 'pain'"
    )
    assert "no column 'term'" in context.search_values(
        "x", "mentions", "term"
    )
    assert "Unknown predicate 'nothing'" in context.search_values(
        "x", "nothing"
    )


def test_describe_a_rule_computed_for_a_given_text(nl, monkeypatch):
    def query_similarity(q: str, s: int) -> float:
        return 1.0 / s

    nl.add_symbol(query_similarity, name="query_similarity")
    nl.execute_datalog_program(
        "study_similarity(q, s, v) :- study(s) & "
        "(v == query_similarity(q, s)) & (v > 0)\n"
        "similar_study(q, s) :- study_similarity(q, s, v) & (v > 0.4)"
    )
    example = "ans(s) :- similar_study('fear', s)"
    monkeypatch.setattr(
        "neurolang_apps.utils.llm.context.load_examples",
        lambda name: [Example("Studies close to fear?", {"datalog": example})],
    )
    context = EngineContext(nl)
    lines = context.describe("study_similarity").splitlines()
    assert lines == [
        "study_similarity(q, s, v) [rule]",
        "Its rows are not listed: a query must give some of its arguments, "
        "e.g. a text as a constant or a variable bound by another atom.",
    ]
    lines = context.describe("similar_study").splitlines()
    assert lines[1].endswith("For example:") and lines[2] == example
    assert "4 rows, e.g.:" in context.describe("mentions")


def test_describe_a_rule_of_an_ontology_named_with_a_hyphen(nl):
    """The name of a predicate of an ontology, ``rdf-schema:label``, is
    written between backticks to read its rows."""
    nl.execute_datalog_program(
        "`rdf-schema:label`(s, t) :- mentions(s, t)"
    )
    description = EngineContext(nl).describe("rdf-schema:label")
    assert "4 rows, e.g.:" in description
    assert "Error" not in description


def test_search_shows_the_closest_of_many_values(nl, monkeypatch):
    monkeypatch.setattr(
        "neurolang_apps.utils.llm.context.MAX_VALUES_LISTED", 2
    )
    context = EngineContext(nl)
    assert "closest are: 'memory'" in context.search_values(
        "memroy", "mentions", "c1"
    )
    assert "matches" in context.search_values("zzzzzz", "mentions", "c1")


def test_schema_summary_counts_the_classes_named_by_iri(nl):
    for i in range(3):
        nl.add_tuple_set([(1,)], name=f"http://x.org/onto#C{i}")
    summary = EngineContext(nl).schema_summary()
    assert "http://x.org/onto#C0" not in summary
    assert (
        "- 3 classes named by IRI in <http://x.org/onto#>, not listed: "
        "search_values finds them by label"
    ) in summary.splitlines()


def test_describe_shows_the_columns_as_written_in_a_query(nl, monkeypatch):
    declared = {"region": {"columns": ["label", "region"]}}
    monkeypatch.setattr(
        "neurolang_apps.utils.llm.context.declared_predicates",
        lambda name: declared,
    )
    nl.add_tuple_set(
        [(f"r{i}", frozenset({i})) for i in range(5)], name="region"
    )
    context = EngineContext(nl, "neurosynth")
    description = context.describe("region")
    lines = description.splitlines()
    assert lines[0] == "region(label, region) [stored, 5 rows]"
    assert lines[2:] == [
        f"region('r{i}', frozenset(…))" for i in range(3)
    ]
    assert context.search_values("r1", "region") == (
        "Facts with values containing 'r1':\nregion('r1', frozenset(…))"
    )


def test_search_all_stored_relations(nl):
    nl.add_tuple_set(
        [("http://x.org/ann", "Ann Lee"), ("_:b0", "fear")], name="pv:name"
    )
    found = EngineContext(nl).search_values("fear")
    assert found.splitlines() == [
        "Facts with values containing 'fear':",
        "mentions(1, 'fear')",
        "pv:name(<_:b0>, 'fear')",
    ]
    by_word = EngineContext(nl).search_values("Professor Lee")
    assert by_word.splitlines() == [
        "Facts with values containing 'Lee':",
        "pv:name(<http://x.org/ann>, 'Ann Lee')",
    ]
    assert "No stored value contains 'zzz'" in (
        EngineContext(nl).search_values("zzz")
    )


def test_search_a_rule_whose_columns_have_the_same_name(nl, monkeypatch):
    monkeypatch.setattr(
        "neurolang_apps.utils.llm.context.declared_predicates",
        lambda name: {"below": {"columns": ["iri", "iri"]}},
    )
    nl.add_tuple_set(
        [("http://x.org/A", "http://x.org/B"),
         ("http://x.org/B", "http://x.org/C")], name="sub",
    )
    nl.execute_datalog_program(
        "below(x, y) :- sub(x, y)\nbelow(x, z) :- below(x, y), sub(y, z)"
    )
    context = EngineContext(nl, "neurosynth")
    facts = [
        "below(<http://x.org/A>, <http://x.org/C>)",
        "below(<http://x.org/B>, <http://x.org/C>)",
    ]
    assert context.search_values("x.org/C", "below", 1).splitlines()[1:] \
        == facts
    assert context.search_values("x.org/C", "below").splitlines()[1:] \
        == facts
    assert context.search_values("x.org/A", "below", 1).endswith(
        "its values are: 'http://x.org/B', 'http://x.org/C'"
    )


def test_search_keeps_the_same_facts_whatever_the_order_of_the_rows(
    nl, monkeypatch
):
    monkeypatch.setattr(
        "neurolang_apps.utils.llm.context.MAX_FACTS_PER_COLUMN", 2
    )
    nl.add_tuple_set(
        [(f"http://x.org/item{i}",) for i in (3, 1, 4, 2)], name="item"
    )
    found = EngineContext(nl).search_values("x.org/item", "item")
    assert found.splitlines()[1:] == [
        "item(<http://x.org/item1>)", "item(<http://x.org/item2>)"
    ]


def test_rows_of_a_rule(nl):
    nl.execute_datalog_program("pain_study(s) :- mentions(s, 'pain')")
    context = EngineContext(nl)
    frame = context.frame("pain_study")
    assert list(frame.columns) == ["s"] and list(frame["s"]) == [1]
    with pytest.raises(ValueError, match="Unknown predicate"):
        context.frame("nothing")


def test_arity_errors_skip_iris_and_read_prefixed_names(nl):
    nl.add_tuple_set([("a", "b")], name="pv:name")
    text = (
        "ans(n) :- pv:name(<http://x.org/Python_(language)>, n), "
        "mentions(n, 'a (b, c)')"
    )
    assert arity_errors(nl, text) == []
    assert arity_errors(nl, "ans(n) :- pv:name(n)") == [
        "pv:name has 2 columns, not 1: use it as pv:name/2"
    ]


def test_arity_errors_count_the_probability_of_a_prob_rule(nl):
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.7, "b")], name="chance"
    )
    nl.execute_datalog_program("p_a(x, PROB(x)) :- chance(x)")
    # the probability is a column of the rule, but not of the fact
    assert arity_errors(nl, "ans(x, p) :- p_a(x, p)") == []
    assert arity_errors(nl, "ans(x) :- chance(x)") == []
    assert arity_errors(nl, "ans(x) :- p_a(x)") == [
        "p_a has 2 columns, not 1: use it as p_a/2"
    ]
    assert arity_errors(nl, "ans(x, p) :- chance(x, p)") == [
        "chance has 1 columns, not 2: use it as chance/1"
    ]


@pytest.mark.parametrize("query, message", [
    ("n(c) :- AGGREGATE[](mentions(s, t), study(s) @ count(s)) = c\n"
     "ans(c) :- n(c)", "takes a single atom"),
    ("n(s, c) :- AGGREGATE[s](mentions(s, t) @ count(s)) = c\n"
     "ans(s, c) :- n(s, c)", "groups by s, the variable it aggregates"),
])
def test_aggregation_misuses(nl, query, message):
    result = check_query(nl, query, "datalog")
    assert not result.ok and message in result.message


def test_aggregation_well_used(nl):
    query = (
        "n(t, c) :- AGGREGATE[t](mentions(s, t) @ count(s)) = c\n"
        "ans(t, c) :- n(t, c)"
    )
    assert check_query(nl, query, "datalog").ok


def test_previews_stop_slow_queries(forking, nl, monkeypatch):
    import time

    from .. import validation

    def slow(*args, **kwargs):
        while True:
            time.sleep(0.01)

    monkeypatch.setattr(validation, "_execute", slow)
    preview = run_preview(nl, "ans(s) :- study(s)", "datalog", timeout=0.2)
    assert not preview.ok and "more than 0 s and was stopped" in preview.text


def test_previews_stop_slow_queries_in_a_thread(nl, monkeypatch):
    """Where the query runs in a thread rather than a child (no fork, or
    numpy's BLAS would crash it), its timeout reads as such, not as an
    internal error."""
    import os
    import time

    def slow(s: int) -> int:
        end = time.monotonic() + 5
        while time.monotonic() < end:  # Python code, which the timeout stops
            time.sleep(0.01)
        return s

    nl.add_symbol(slow, name="slow")
    monkeypatch.delattr(os, "fork", raising=False)
    preview = run_preview(
        nl, "ans(s, x) :- study(s) & (x == slow(s))", "datalog", timeout=1
    )
    assert not preview.ok and "more than 1 s and was stopped" in preview.text


def test_search_matches_iris_and_shows_varied_predicates(nl):
    blake = "http://dbpedia.org/resource/Quentin_Blake"
    nl.add_tuple_set(
        [(f"http://x.org/book{i}", blake) for i in range(6)],
        name="dbo:illustrator",
    )
    nl.add_tuple_set([(blake, "Quentin Blake")], name="rdfs:label")
    found = EngineContext(nl).search_values("Quentin Blake").splitlines()
    assert found[1] == f"rdfs:label(<{blake}>, 'Quentin Blake')"
    illustrated = [f for f in found if f.startswith("dbo:illustrator(")]
    assert len(illustrated) == 3
    assert found[-1] == "… and 3 more"


def test_previews_in_a_child_process(forking, nl):
    preview = run_preview(
        nl, "ans(s, t) :- mentions(s, t)", "datalog", 2, timeout=30,
        memory_mb=4096,
    )
    assert preview.ok and preview.rows == 4
    assert list(preview.frame.columns) == ["s", "t"]
    failed = run_preview(nl, "ans(s) :- mentions(s", "datalog", timeout=30)
    assert not failed.ok and "parse error" in failed.text


def test_previews_stop_queries_using_too_much_memory(forking, nl, monkeypatch):
    import time

    from .. import validation

    def greedy(*args, **kwargs):
        hoard = bytearray(400 * 2 ** 20)
        hoard[::4096] = b"x" * len(hoard[::4096])
        time.sleep(30)

    monkeypatch.setattr(validation, "_execute", greedy)
    preview = run_preview(
        nl, "ans(s) :- study(s)", "datalog", timeout=20, memory_mb=200
    )
    assert not preview.ok and "too much memory" in preview.text


def test_memory_of_a_child_is_not_that_it_reads(forking):
    """A child reading the memory of its parent, as a query reads the
    engine's relations, shares it: only what it allocates counts."""
    import time

    import numpy as np

    from ..validation import QueryTooLarge, in_child

    data = np.ones(300 * 2 ** 20 // 8)

    def read():
        time.sleep(2)  # polled while it holds the pages it read
        return float(data.sum())

    def copy():
        hoard = data.copy()
        time.sleep(30)
        return float(hoard.sum())

    assert in_child(read, 20, 200) == data.size
    with pytest.raises(QueryTooLarge):
        in_child(copy, 20, 200)


def test_previews_report_a_crashed_child(forking, nl, monkeypatch):
    """A child killed by a signal (e.g. a library that cannot run after
    fork) is reported as a crash, not as a query using too much memory.

    The child is killed by SIGTERM: one that dumps core (SIGABRT, SIGSEGV)
    stays alive while the system writes the core of the large process of a
    whole test run, longer than the timeout, whatever RLIMIT_CORE says
    when the dump is piped to a program (systemd-coredump).
    """
    import os
    import signal

    from .. import validation

    monkeypatch.setattr(
        validation, "_execute",
        lambda *a, **k: os.kill(os.getpid(), signal.SIGTERM),
    )
    preview = run_preview(
        nl, "ans(s) :- study(s)", "datalog", timeout=20, memory_mb=4096
    )
    assert not preview.ok
    assert "crashed (SIGTERM)" in preview.text
    assert "too much memory" not in preview.text


def test_previews_without_fork_run_in_a_thread(nl, monkeypatch):
    """A system refusing to fork (ENOMEM) must not fail the preview."""
    import errno
    import os

    def no_memory():
        raise OSError(errno.ENOMEM, "Cannot allocate memory")

    monkeypatch.setattr(os, "fork", no_memory)
    preview = run_preview(
        nl, "ans(s, t) :- mentions(s, t)", "datalog", 2, timeout=30,
        memory_mb=4096,
    )
    assert preview.ok and preview.rows == 4


def test_a_predicate_the_engine_leaves_out_is_not_available(nl):
    """The assistant is told that a predicate the engine leaves out (the
    browser's, see ``WebRepl``) is not available, not that it is
    unknown."""
    nl.left_out_predicates = frozenset({"uniformity"})
    result = check_query(
        nl, "ans(i, j, k, u) :- uniformity('pain', i, j, k, u)", "datalog"
    )
    assert not result.ok
    assert "uniformity is not available" in result.message
    assert "has no facts or rules" not in result.message
    described = EngineContext(nl).describe("uniformity")
    assert "uniformity is not available" in described


@pytest.mark.skipif(
    __import__("sys").platform != "darwin",
    reason="Apple's Accelerate, the BLAS of numpy on macOS",
)
def test_a_child_may_multiply_matrices_after_its_parent_did():
    """
    The BLAS of numpy on macOS, Accelerate, crashes a forked child
    (SIGSEGV) once its parent has run it with threads: a bootstrap
    interval or a similarity of texts, both matrix products, killed the
    child checking the query. neurolang_apps keeps it to one thread, set
    before numpy loads, in a fresh interpreter as the REPL and the server.
    """
    import subprocess
    import sys

    code = (
        "import neurolang_apps, os, numpy as np\n"
        "np.random.rand(500, 3000) @ np.random.rand(3000)\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    np.random.rand(500, 3000) @ np.random.rand(3000)\n"
        "    os._exit(0)\n"
        "_, status = os.waitpid(pid, 0)\n"
        "print(os.WIFSIGNALED(status))\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env={k: v for k, v in __import__("os").environ.items()
             if k != "VECLIB_MAXIMUM_THREADS"},
    )
    assert run.stdout.strip() == "False", run.stderr


def test_a_child_is_not_forked_where_the_blas_would_crash_it(monkeypatch):
    """Where numpy's BLAS loaded before neurolang_apps could keep it to one
    thread (a notebook importing numpy first), the query runs in this
    process, without the memory limit of a child, rather than crash."""
    import os

    import neurolang_apps

    from .. import validation

    monkeypatch.setattr(neurolang_apps, "BLAS_FORK_SAFE", False)
    monkeypatch.setattr(validation, "_accelerate", lambda: True)

    def no_accelerate(*args, **kwargs):  # nor BLASSetThreading
        raise OSError

    monkeypatch.setattr("ctypes.CDLL", no_accelerate)
    assert validation.in_child(os.getpid, 20, 4096) == os.getpid()


def test_a_preview_tells_the_warnings_of_the_run(monkeypatch):
    """A rewriting cut at ``max_rewritings`` is told in the preview, not
    only to the REPL's console."""
    monkeypatch.setitem(config["ONTOLOGIES"], "max_rewritings", "1")
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(CUT_ONTOLOGY), format="turtle")
    nl.add_tuple_set([("a",)], name="C0")
    nl.add_tuple_set([("n1", "a")], name="p")
    preview = run_preview(nl, "ans(x) :- C2(x)", "datalog")
    assert preview.ok and "cut" in preview.text


def test_a_slow_query_is_stopped_after_numpy_loaded_first(forking):
    """
    A query is stopped at its time limit even where numpy loaded before
    neurolang_apps and ran its BLAS with several threads, as in a script
    or a notebook: on macOS, the child that runs it keeps Accelerate to
    its own thread, where it ran in a thread that could not be stopped
    during a call to C, e.g. pandas, or here time.sleep. The child still
    multiplies matrices.
    """
    import os
    import platform
    import subprocess
    import sys

    release = platform.mac_ver()[0]
    if release and int(release.split(".")[0]) < 15:
        pytest.skip("Accelerate before macOS 15 runs the query in a thread")

    code = (
        "import time, numpy as np\n"
        "np.random.rand(1000, 1000) @ np.random.rand(1000, 1000)\n"
        "import neurolang_apps\n"
        "from neurolang_apps.utils.llm import validation as v\n"
        "m = np.random.rand(1000, 1000)\n"
        "print(v.in_child(lambda: float((m @ m).sum()) > 0, 30, None))\n"
        "def slow():\n"
        "    m @ m\n"
        "    time.sleep(60)\n"
        "start = time.monotonic()\n"
        "try:\n"
        "    v.in_child(slow, 1, None)\n"
        "except v.QueryTimeout:\n"
        "    print('stopped', time.monotonic() - start < 10)\n"
    )
    env = {k: v for k, v in os.environ.items()
           if k != "VECLIB_MAXIMUM_THREADS"}
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env=env, timeout=50,
    )
    assert run.stdout.split() == ["True", "stopped", "True"], run.stderr
