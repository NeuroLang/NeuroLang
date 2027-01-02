"""Tests for the session commands of the interactive REPL."""

import gzip
import io
import re
import warnings

import pytest

pytest.importorskip("prompt_toolkit")
pytest.importorskip("rich")

from rich.console import Console  # noqa: E402

from nl_expr.expressions import Symbol  # noqa: E402
from neurolang.frontend import NeurolangPDL  # noqa: E402
from neurolang_apps.utils import engine_registry  # noqa: E402
from neurolang_apps.utils.tui import (  # noqa: E402
    InteractiveTuiApp,
    TuiSettings,
)


def _output(app):
    return app.console.file.getvalue()


@pytest.fixture
def app():
    """Return a REPL whose session defined ``active``."""
    nl = NeurolangPDL()
    nl.add_tuple_set([("alice",), ("bob",)], name="person")
    nl.add_tuple_set([("alice",)], name="plays")
    nl.add_tuple_set([("bob",)], name="sings")
    console = Console(file=io.StringIO(), width=100)
    app = InteractiveTuiApp(
        nl, TuiSettings(engine_name="neurosynth"), console=console,
        err_console=console,
    )
    app._execute_and_display("active(x) :- person(x), plays(x)")
    return app


def _idb_names(app):
    return [s.name for s in app._nl.program_ir.intensional_database()]


def test_an_aggregate_with_a_constant_of_the_session(app):
    """Its rule stays in the session, and .datalog shows its query."""
    app._execute_and_display("n := 0")
    rule = "AGGREGATE[x](person(x), n < 1 @ count(x)) > n"
    app._execute_and_display(f"counted(x) :- {rule}")
    assert "counted" in _idb_names(app)
    app._execute_and_display(f"ans(x) :- {rule}")
    app._handle_dot_command(".datalog")
    # nor is a constant of the query a variable
    app._execute_and_display(
        "k := 0\nans(x) :- AGGREGATE[x](person(x), k < 1 @ count(x)) > k"
    )
    app._handle_dot_command(".datalog")
    assert "Error" not in _output(app)


def test_idb_lists_session_predicate(app):
    app._handle_dot_command(".idb")
    assert "active" in _output(app)


def test_clear_all_removes_session_idb(app):
    app._handle_dot_command(".clear")
    assert "removed active (1 rule)" in _output(app)
    assert "active" not in _idb_names(app)
    app._execute_and_display("again(x) :- person(x)")
    assert "again" in _idb_names(app)


def test_clear_specific_removes_predicate(app):
    app._handle_dot_command(".clear active")
    assert "removed active (1 rule)" in _output(app)
    assert "active" not in _idb_names(app)


def test_clear_rejects_engine_predicate(app):
    app._handle_dot_command(".clear person")
    assert "is part of the engine" in _output(app)
    assert "person" in [s.name for s in app._nl.program_ir.symbol_table]


def test_sets_reuses_cli_listing(app, capsys):
    app._handle_dot_command(".sets")
    out = capsys.readouterr().out
    assert "person" in out and "Total RA sets" in out


def _plain_lines(out):
    """Return the lines of *out* with their spaces collapsed."""
    return [" ".join(line.split()) for line in out.splitlines()]


def test_predicates_lists_the_session_and_loaded_ones(app, tmp_path):
    path = _write(tmp_path / "scores.csv", "Name,Score\nalice,3\n")
    app._handle_dot_command(f".load {path}")
    app._execute_and_display("pair(x, y) :- person(x), scores(y, s)")
    lines = _plain_lines(_command(app, ".predicates"))
    assert lines[:4] == [
        "Predicate Kind Columns",
        "active session active(x)",
        "pair session pair(x, y)",
        "scores loaded scores(Name, Score)",
    ]
    assert "person stored person/1" in lines


def test_engines(app, capsys):
    app._handle_dot_command(".engines")
    out = capsys.readouterr().out
    assert "Available engines:" in out
    for name in ("destrieux", "neurosynth"):
        assert f"  {name}\n" in out
    assert "Destrieux 2009 cortical atlas" in out


def test_credits_tell_the_sources_of_the_data(app):
    out = " ".join(_command(app, ".credits").split())
    assert "The data of neurosynth, and how to acknowledge them:" in out
    assert "doi:10.1038/nmeth.1635" in out  # Neurosynth
    assert "1U54MH091657" in out  # the HCP's acknowledgement


def test_rewritten_shows_last_query(app, capsys):
    app._execute_and_display("ans(x) :- active(x)")
    capsys.readouterr()
    app._handle_dot_command(".rewritten")
    assert "── rewritten program ──" in capsys.readouterr().out
    assert _idb_names(app).count("ans") <= 1


def test_rewritten_without_query(capsys):
    console = Console(file=io.StringIO(), width=100)
    app = InteractiveTuiApp(NeurolangPDL(), console=console)
    app._handle_dot_command(".rewritten")
    assert "No query has been run yet." in _output(app)


def test_datalog_prints_the_last_datalog_query(app, capsys):
    app._execute_and_display("fan(x) :- active(x)\nans(x) :- fan(x)")
    capsys.readouterr()
    out = _command(app, ".datalog") + capsys.readouterr().out
    assert "use .rewritten" not in out
    assert "── rule ──\nfan(x) :-\n    active(x)" in out
    assert "── query ──\nans(x) :-\n    fan(x)" in out


def test_datalog_prints_a_statement_as_written(app, capsys):
    app._execute_and_display("c := 3\nans(x) :- active(x), (x < c)")
    capsys.readouterr()
    out = _command(app, ".datalog") + capsys.readouterr().out
    assert "── rule ──\nc := 3" in out


def _command(app, line):
    """Run the dot-command *line* and return what it printed."""
    app.console.file.seek(0)
    app.console.file.truncate()
    app.console.width = 1000
    app._handle_dot_command(line)
    return _output(app)


def _query(app, query):
    """Run the Datalog *query* and return its rows as a set of tuples."""
    app._execute_and_display(query)
    return set(app.results[0].frame.itertuples(index=False, name=None))


@pytest.fixture
def two_rules(app):
    """Return the REPL *app* where ``both`` has two rules."""
    app._execute_and_display("both(x) :- person(x), plays(x)")
    app._execute_and_display("both(x) :- person(x), sings(x)")
    return app


def test_idb_numbers_the_rules(two_rules):
    out = _command(two_rules, ".idb both")
    assert out.splitlines() == [
        "1  both(x) :- person(x), plays(x)",
        "2  both(x) :- person(x), sings(x)",
    ]


def test_idb_of_unknown_predicate(app):
    assert "'nope' is not an IDB predicate" in _command(app, ".idb nope")



@pytest.fixture
def conditional(app):
    """
    Return the REPL *app* where the conditional ``marg`` is defined.
    """
    nl = app._nl
    nl.add_tuple_set(
        [("s1", "pain"), ("s1", "memory"), ("s2", "pain")], name="mentions"
    )
    nl.add_tuple_set([("pain",), ("memory",)], name="term")
    nl.add_uniform_probabilistic_choice_over_set(
        [("s1",), ("s2",)], name="selected_study"
    )
    app._execute_and_display(
        "marg(t, PROB) :- (selected_study(s) & mentions(s, t)) "
        "// (selected_study(s) & mentions(s, 'pain'))"
    )
    return app


def test_idb_lists_a_conditional_predicate_once(conditional):
    output = _command(conditional, ".idb")
    assert output.count("marg") == 1
    assert "Total session IDB predicates: 2" in output


def test_drop_removes_the_helpers_of_a_conditional(conditional):
    _command(conditional, ".drop marg")
    assert "marg" not in _idb_names(conditional)
    assert "not an IDB predicate" in _command(conditional, ".datalog marg")


def test_datalog_of_a_datalog_predicate(app):
    output = _command(app, ".datalog active")
    assert "active(x) :-" in output
    assert "plays(x)" in output


def test_datalog_of_an_unknown_predicate(app):
    assert "'nothing' is not an IDB predicate" in _command(
        app, ".datalog nothing"
    )

def test_drop_rule_removes_exactly_it(two_rules):
    out = _command(two_rules, ".drop both 1")
    assert "removed rule 1 of both (1 rule left)" in out
    assert _command(two_rules, ".idb both").splitlines() == [
        "1  both(x) :- person(x), sings(x)"
    ]
    assert _query(two_rules, "ans(x) :- both(x)") == {("bob",)}


def test_drop_without_number_removes_all_rules(two_rules):
    assert "removed both (2 rules)" in _command(two_rules, ".drop both")
    assert "both" not in _idb_names(two_rules)
    assert "active" in _idb_names(two_rules)


def test_drop_last_rule_removes_predicate(app):
    out = _command(app, ".drop active 1")
    assert "removed rule 1 of active (no rules left: active removed)" in out
    assert "active" not in _idb_names(app)


def test_drop_session_rule_of_engine_predicate(app):
    nl = NeurolangPDL()
    nl.add_tuple_set([("alice",), ("bob",)], name="person")
    nl.add_tuple_set([("alice",)], name="plays")
    nl.add_tuple_set([("bob",)], name="sings")
    nl.execute_datalog_program("named(x) :- person(x), plays(x)")
    console = Console(file=io.StringIO(), width=100)
    app = InteractiveTuiApp(nl, console=console, err_console=console)
    app._execute_and_display("named(x) :- person(x), sings(x)")
    out = _command(app, ".drop named 1")
    assert "Rule 1 of named is part of the engine" in out
    assert "removed named (1 rule); its 1 engine rule remain" in _command(
        app, ".drop named"
    )
    assert _query(app, "ans(x) :- named(x)") == {("alice",)}


@pytest.mark.parametrize(
    "line, message",
    [
        (".drop person", "'person' is part of the engine"),
        (".drop nope", "'nope' is not defined"),
        (".drop active 2", "active has 1 rule; there is no rule 2"),
        (".drop active 0", "must be a positive integer, not '0'"),
        (".drop active x", "must be a positive integer, not 'x'"),
        (".drop", "Usage: .drop PREDICATE [N]"),
    ],
)
def test_drop_refusals(app, line, message):
    assert message in _command(app, line)
    assert "active" in _idb_names(app)
    assert "person" in [s.name for s in app._nl.program_ir.symbol_table]


def _write(path, text):
    """Write *text* to *path*, gzipped if its name ends with ``.gz``."""
    if path.name.endswith(".gz"):
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path.write_text(text)
    return path


@pytest.mark.parametrize(
    "file_name, text",
    [
        ("scores.csv", "Name,Score\nalice,3\ncarol,5\n"),
        ("scores.tsv", "Name\tScore\nalice\t3\ncarol\t5\n"),
        ("scores.csv.gz", "Name,Score\nalice,3\ncarol,5\n"),
    ],
)
def test_load_and_query(app, tmp_path, file_name, text):
    path = _write(tmp_path / file_name, text)
    out = _command(app, f".load {path}")
    assert f"loaded scores(Name, Score): 2 rows from {path}" in out
    assert _query(app, "ans(x, s) :- scores(x, s), person(x)") == {
        ("alice", 3)
    }


@pytest.mark.parametrize(
    "text, columns",
    [
        ("term\nmemory\npain\n", ["term"]),
        ("term,weight\nmemory,1\npain,2\n", ["term", "weight"]),
        ("term,weight,n\nmemory,1,3\npain,2,4\n", ["term", "weight", "n"]),
    ],
)
def test_loaded_relation_keeps_its_header(
    app, tmp_path, capsys, text, columns
):
    path = _write(tmp_path / "myterms.csv", text)
    app._handle_dot_command(f".load {path}")
    variables = ", ".join(columns)
    app._execute_and_display(f"ans({variables}) :- myterms({variables})")
    assert list(app.results[0].frame.columns) == columns
    app._handle_dot_command(".sets")
    assert str(columns) in capsys.readouterr().out
    frame = app.results[0].frame
    assert sorted(frame[columns[0]]) == ["memory", "pain"]


@pytest.mark.parametrize(
    "aggregate, rows",
    [
        ("count", {("a", 2), ("b", 1)}),
        ("sum", {("a", 3), ("b", 5)}),
        ("max", {("a", 2), ("b", 5)}),
    ],
)
def test_query_with_aggregation_in_head(app, aggregate, rows):
    app._nl.add_tuple_set([(1, "a"), (2, "a"), (5, "b")], name="hits")
    assert _query(app, f"ans(t, {aggregate}(s)) :- hits(s, t)") == rows
    assert list(app.results[0].frame.columns) == ["t", aggregate]
    assert not app.failed


def test_sets_shows_loaded_columns(app, tmp_path, capsys):
    path = _write(tmp_path / "scores.csv", "Name,Score\nalice,3\n")
    app._handle_dot_command(f".load {path}")
    app._handle_dot_command(".sets")
    assert "['Name', 'Score']" in capsys.readouterr().out


@pytest.mark.parametrize(
    "file_name, name",
    [
        ("My Scores-2024.CSV", "my_scores_2024"),
        ("2024.tsv.gz", "rel_2024"),
        ("a.b.csv", "a_b"),
    ],
)
def test_default_relation_name(file_name, name):
    from neurolang_apps.utils.tui.session import default_relation_name

    assert default_relation_name(file_name) == name


def test_load_with_name_in_home(app, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _write(tmp_path / "s.csv", "a\n1\n")
    out = _command(app, ".load ~/s.csv Ones")
    assert f"loaded Ones(a): 1 row from {tmp_path / 's.csv'}" in out


def test_load_name_clashes(app, tmp_path):
    path = _write(tmp_path / "person.csv", "a\n1\n")
    assert "'person' is already defined" in _command(app, f".load {path}")
    assert "'active' is already defined" in _command(
        app, f".load {path} active"
    )
    assert "Invalid relation name '1x'" in _command(app, f".load {path} 1x")
    _command(app, f".load {path} ones")
    out = _command(app, f".load {path} ones")
    assert "(replaces the previous ones)" in out
    other = _write(tmp_path / "ones.csv", "a,b\n1,2\n")
    assert "already loaded; to replace it" in _command(app, f".load {other}")
    out = _command(app, f".load {other} ones")
    assert "loaded ones(a, b)" in out
    assert _query(app, "ans(x, y) :- ones(x, y)") == {(1, 2)}


@pytest.mark.parametrize(
    "file_name, text, message",
    [
        ("missing.csv", None, "No such file: "),
        ("r.xlsx", "a\n1\n", "Unsupported relation file format: r.xlsx"),
        ("empty.csv", "", "the file is empty"),
        ("header.csv", "a,b\n", "the file is empty"),
        ("bad.csv", 'a,b\n1,"x\n', "Cannot load "),
    ],
)
def test_load_errors(app, tmp_path, file_name, text, message):
    path = tmp_path / file_name
    if text is not None:
        path.write_text(text)
    out = _command(app, f".load {path}")
    assert message in out
    assert len(out.strip().splitlines()) == 1
    assert "Traceback" not in out
    assert app.failed


def test_load_usage(app):
    assert "Usage: .load PATH|UPLOADED [NAME]" in _command(app, ".load")


def test_clear_removes_loaded_relations(app, tmp_path, capsys):
    path = _write(tmp_path / "scores.csv", "Name\nalice\n")
    app._handle_dot_command(f".load {path}")
    out = _command(app, ".clear")
    assert out.splitlines() == [
        "removed active (1 rule)", "removed relation scores"
    ]
    assert "scores" not in [s.name for s in app._nl.program_ir.symbol_table]
    assert app.loaded_relations == {}
    assert "loaded scores" in _command(app, f".load {path}")


def test_drop_loaded_relation(app, tmp_path):
    path = _write(tmp_path / "scores.csv", "Name\nalice\n")
    app._handle_dot_command(f".load {path}")
    assert "is a relation, it has no rules" in _command(app, ".drop scores 1")
    assert "removed relation scores" in _command(app, ".drop scores")
    assert "scores" not in [s.name for s in app._nl.program_ir.symbol_table]
    assert "scores" not in app.loaded_relations


def test_rename_loaded_relation(app):
    """The renamed relation keeps its rows, its columns and its description,
    and the assistant and the uploads list know it by the new name."""
    pytest.importorskip("httpx")  # the llm package imports its providers
    from neurolang_apps.utils.llm.context import EngineContext
    from neurolang_apps.utils.tui.session import store_upload

    store_upload(app, "uberon_0002616.csv", b"Name\nalice\n")
    app._handle_dot_command(".load uberon_0002616.csv")
    app._nl.document_predicate("uberon_0002616", "The brain regions.")
    assert "renamed uberon_0002616 as regions" in _command(
        app, ".rename uberon_0002616 regions"
    )
    assert _query(app, "ans(x) :- regions(x)") == {("alice",)}
    assert "uberon_0002616" not in app.loaded_relations
    assert app.loaded_relations == {"regions": ["Name"]}
    assert app.uploads.listing()[0]["loaded"] == ["regions"]
    catalog = EngineContext(app._nl, "", app.loaded_relations).catalog()
    assert "regions" in catalog and "uberon_0002616" not in catalog
    assert catalog["regions"].description == "The brain regions."


@pytest.mark.parametrize(
    "line, message",
    [
        (".rename", "Usage: .rename OLD NEW"),
        (".rename nope other", "'nope' is not defined"),
        (".rename person other", "'person' is part of the engine"),
        (".rename active other", "'active' is not a relation loaded"),
        (".rename scores 1x", "Invalid relation name '1x'"),
        (".rename scores person", "'person' is already defined"),
    ],
)
def test_rename_refusals(app, tmp_path, line, message):
    path = _write(tmp_path / "scores.csv", "Name\nalice\n")
    app._handle_dot_command(f".load {path}")
    assert message in _command(app, line)
    assert app.failed  # a refused rename is not kept by the page's session
    assert "scores" in app.loaded_relations


def test_help_lists_new_commands(app):
    out = _command(app, ".help")
    for usage in (".idb [PREDICATE]", ".drop PREDICATE [N]",
                  ".load PATH|UPLOADED [NAME]", ".format [table|csv|json]"):
        assert usage in out


def _submit(app, program):
    """Run *program* as typed at the prompt and return what it printed."""
    app.console.file.seek(0)
    app.console.file.truncate()
    app.console.width = 1000
    app._run_line(program)
    return _output(app)


def _session_symbols(app):
    """Return the symbols of the session's scope and their values."""
    return list(app._nl.program_ir.symbol_table._symbols.items())


def _same_symbols(before, after):
    """Return whether *after* has exactly the symbols and values *before*."""
    return len(before) == len(after) and all(
        k1 is k2 and v1 is v2 for (k1, v1), (k2, v2) in zip(before, after)
    )


@pytest.mark.parametrize(
    "program",
    [
        "bar(x) :- person(x)\nans(x) :- bar(x, y)",
        "bar(x) :- person(x)\nbaz(x) :- bar(x, y)\nans(x) :- baz(x)",
    ],
)
def test_failed_submission_defines_nothing(app, program):
    session = app._nl.program_ir.symbol_table
    before = _session_symbols(app)
    out = _submit(app, program)
    assert "nothing defined: the submission failed" in out
    assert app.failed
    assert app._nl.program_ir.symbol_table is session
    assert _same_symbols(before, _session_symbols(app))
    assert sorted(_idb_names(app)) == ["active"]
    assert "'bar' is not an IDB predicate" in _command(app, ".datalog bar")


def test_failed_rule_of_a_predicate_is_not_added(app):
    _submit(app, "active(x) :- sings(x)\nans(x) :- active(x, y)")
    assert _command(app, ".idb active").splitlines() == [
        "1  active(x) :- person(x), plays(x)"
    ]


def test_rule_added_to_a_predicate_replaces_its_rules(app):
    _submit(app, "active(x) :- person(x), sings(x)")
    session = app._nl.program_ir.symbol_table
    assert len(session._symbols[Symbol("active")].formulas) == 2
    assert Symbol("active") not in session.enclosing_scope
    assert len(_command(app, ".idb active").splitlines()) == 2
    assert _query(app, "ans(x) :- active(x)") == {("alice",), ("bob",)}


def test_documenting_a_predicate_says_so(app):
    """A description given to a relation of the session (.document), which
    the query assistant reads, is told, not "(nothing defined)"; that of a
    rule given with it (%%) is the rule's definition."""
    out = _submit(app, '.document(person, "The people of my lab.")')
    assert "documented person" in out and "nothing defined" not in out
    assert app._nl.predicate_documentation()["person"].description == (
        "The people of my lab.")
    out = _submit(app, "%% Those who sing.\nsinger(x) :- sings(x)")
    assert "defined singer" in out and "documented" not in out


def test_naming_a_value_says_so(app):
    out = _submit(app, "w := 3\nnext(x) := x + 1")
    assert "defined w" in out and "defined next" in out


def test_documenting_a_named_value_says_defined_only(app):
    out = _submit(app, "%% the threshold\nw := 3")
    assert "defined w" in out and "documented" not in out


def test_failed_query_without_definitions_says_nothing_more(app):
    out = _submit(app, "ans(x) :- person(x, y)")
    assert app.failed
    assert "nothing defined" not in out


def test_interrupted_submission_defines_nothing(app, monkeypatch):
    nl = app._nl

    def interrupted(program):
        nl.execute_datalog_program("bar(x) :- person(x)")
        nl.program_ir.push_scope()
        raise KeyboardInterrupt()

    monkeypatch.setattr(app, "_execute", interrupted)
    session = nl.program_ir.symbol_table
    before = _session_symbols(app)
    out = _submit(app, "bar(x) :- person(x)\nans(x) :- bar(x)")
    assert "Query interrupted" in out
    assert "nothing defined: the submission failed" in out
    assert nl.program_ir.symbol_table is session
    assert _same_symbols(before, _session_symbols(app))


def test_session_works_after_a_failed_submission(app, tmp_path):
    path = _write(tmp_path / "scores.csv", "Name\nalice\n")
    app._handle_dot_command(f".load {path}")
    _submit(app, "bar(x) :- scores(x)\nans(x) :- bar(x, y)")
    assert "scores" in app.loaded_relations
    _submit(app, "bar(x) :- scores(x)")
    assert _query(app, "ans(x) :- bar(x)") == {("alice",)}
    assert "removed bar (1 rule)" in _command(app, ".drop bar")
    assert "removed relation scores" in _command(app, ".drop scores")


def test_failed_submission_is_left_out_of_the_replay_script(app, tmp_path):
    _submit(app, "bar(x) :- person(x)\nans(x) :- bar(x, y)")
    _submit(app, "baz(x) :- person(x)")
    path = tmp_path / "replay.nl"
    _command(app, f".transcript {path} --inputs")
    script = path.read_text()
    assert "baz(x) :- person(x)" in script
    assert "bar" not in script


def _messages(out):
    """Return the lines of *out* that are not part of a table."""
    return [
        line.strip() for line in out.splitlines()
        if line.strip() and line.strip()[0] not in "│╭╰├┃┏┗┡"
    ]


@pytest.mark.parametrize(
    "program, messages",
    [
        ("bar(x) :- person(x)", ["defined bar/1"]),
        ("active(x) :- person(x), sings(x)",
         ["defined active/1 (now 2 rules)"]),
        ("active(x) :- person(x), plays(x)",
         ["active/1 unchanged (1 rule)"]),
        ("two(x, y) :- person(x), plays(y)\n"
         "two(x, y) :- person(x), sings(y)",
         ["defined two/2 (2 rules)"]),
        ("a1(x) :- person(x)\na2(x) :- a1(x)",
         ["defined a1/1", "defined a2/1"]),
        ("foo(1)\nfoo(2)", ["defined foo/1 (2 facts)"]),
    ],
)
def test_definition_says_what_it_defined(app, program, messages):
    out = _submit(app, program)
    assert _messages(out) == messages
    assert not app.failed


def test_facts_added_to_a_relation(app):
    _submit(app, "foo(1)")
    assert _messages(_submit(app, "foo(2)\nfoo(3)")) == [
        "defined foo/1 (now 3 facts)"
    ]
    assert _messages(_submit(app, "foo(3)")) == ["foo/1 unchanged (3 facts)"]


def test_definition_with_a_query_shows_both(app):
    app.settings.scope_queries = False
    out = _submit(app, "bar(x) :- plays(x)\nans(x) :- bar(x)")
    messages = _messages(out)
    assert messages[:2] == ["Running query...", "defined bar/1"]
    assert messages[-1].startswith("Query completed in")
    assert _query(app, "ans(x) :- bar(x)") == {("alice",)}


@pytest.mark.parametrize("program, again", [
    (
        "bar(x) :- plays(x)\nans(x) :- bar(x)",
        "bar(x) :- person(x)\nans(x) :- bar(x)",
    ),
])
def test_the_rules_of_a_query_are_local_to_it(app, program, again):
    """By default, the rules defined with a query do not stay in the
    session: the next query defines its own, of the same names."""
    out = _submit(app, program)
    assert "defined bar/1" in out and "local to it" in out
    assert {r[0] for r in app.results[-1].frame.itertuples(index=False)} == {
        "alice",
    }
    assert "not an IDB predicate" in _command(app, ".idb bar")
    _submit(app, again)
    assert len(app.results[-1].frame) == 2
    assert "not an IDB predicate" in _command(app, ".idb bar")


@pytest.mark.parametrize("program", [
    "0.5::p(1)\n0.4::p(2)\nans(x, PROB) :- p(x)",
    "0.6 ^ p(1)\n0.4 ^ p(2)\nans(x, PROB) :- p(x)",
])
def test_the_probabilistic_facts_of_a_query_are_local_to_it(app, program):
    for _ in range(2):
        _submit(app, program)
        assert len(app.results[-1].frame) == 2 and not app.failed
    assert "not defined" in _command(app, ".drop p")


@pytest.mark.parametrize("facts", [
    "0.5::p(1)", "0.5::p(1)\n0.4::p(2)", "0.6 ^ p(1)\n0.4 ^ p(2)",
])
def test_probabilistic_facts_are_forgotten(app, tmp_path, facts):
    """By .drop, and after the query that has them, with an import too."""
    module = _write(tmp_path / "module.dl", "0.3::q(1)\n")
    _submit(app, facts)
    _command(app, ".drop p")
    assert _query(app, "ans(x) :- plays(x)") == {("alice",)}
    # one submission: _submit would run the import on its own
    app._execute_and_display(
        f'.import("{module}")\n{facts}\nans(x, PROB) :- p(x)'
    )
    assert _query(app, "ans(x) :- plays(x)") == {("alice",)}
    assert _query(app, "ans(x, PROB) :- q(x)") == {(1, 0.3)}
    _submit(app, "p(1)")
    assert _query(app, "ans(x) :- p(x)") == {(1,)}


def test_rules_without_a_query_stay(app):
    out = _submit(app, "bar(x) :- plays(x)")
    assert "local" not in out
    assert _query(app, "ans(x) :- bar(x)") == {("alice",)}


def test_scope_command(app):
    assert _command(app, ".scope") == "Rules of a query local to it: on\n"
    _command(app, ".scope off")
    assert not app.settings.scope_queries
    _submit(app, "bar(x) :- plays(x)\nans(x) :- bar(x)")
    assert _query(app, "ans(x) :- bar(x)") == {("alice",)}


def test_query_says_nothing_about_definitions(app):
    out = _submit(app, "ans(x) :- person(x)")
    assert "Running query..." in out and "Query completed in" in out
    assert "defined" not in out


def test_conditional_is_defined_once(conditional):
    out = _output(conditional)
    assert "defined marg/2" in out
    assert out.count("defined marg") == 1
    assert "(no result)" not in out


def test_failed_facts_are_discarded(app):
    _submit(app, "person('carol')\nans(x) :- person(x, y)")
    assert app.failed
    assert _query(app, "ans(x) :- person(x)") == {("alice",), ("bob",)}


def test_facts_added_to_an_engine_relation(app, capsys):
    out = _submit(app, "person('carol')")
    assert _messages(out) == ["defined person/1 (now 3 facts)"]
    assert _query(app, "ans(x) :- person(x)") == {
        ("alice",), ("bob",), ("carol",)
    }
    capsys.readouterr()
    app._handle_dot_command(".sets")
    sets = [
        line.split()[0] for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]
    assert sets.count("person") == 1
    _command(app, ".clear")
    assert _query(app, "ans(x) :- person(x)") == {("alice",), ("bob",)}


@pytest.fixture
def likes(app):
    """Return the REPL *app* where ``likes`` is a rule of the session."""
    app._execute_and_display("likes(x, y) :- person(x), plays(y)")
    return app


def test_rewritten_shows_the_magic_sets_of_a_query(likes, capsys):
    likes._execute_and_display("ans(x) :- likes(x, 'alice')")
    capsys.readouterr()
    out = _command(likes, ".rewritten") + capsys.readouterr().out
    assert "── rewritten program ──" in out
    assert "likes" in out and "plays(" in out
    assert not likes.failed


def test_rewritten_has_the_rules_of_the_last_query_once(app, capsys):
    app.settings.scope_queries = False
    app._execute_and_display("fan(x) :- person(x), plays(x)\nans(x) :- fan(x)")
    capsys.readouterr()
    out = _command(app, ".rewritten") + capsys.readouterr().out
    assert len(re.findall(r"^fan\(", out, re.MULTILINE)) == 1
    assert _command(app, ".idb fan").count("fan(") == 1


def test_ra_prints_the_plans_of_the_last_query(app, capsys):
    app._execute_and_display("ans(x) :- active(x)")
    rows = list(app.results[0].frame.itertuples(index=False, name=None))
    capsys.readouterr()
    out = _command(app, ".ra") + capsys.readouterr().out
    assert "── deterministic stratum ──" in out
    assert not app.settings.show_ra
    assert not app.failed
    assert list(app.results[0].frame.itertuples(index=False, name=None)) == (
        rows
    )
    assert sorted(_idb_names(app)) == ["active"]


def test_ra_without_a_query(app):
    assert "No query has been run yet." in _command(app, ".ra")
    assert not app.settings.show_ra


@pytest.mark.parametrize("scoped", [True, False])
def test_ra_of_a_query_with_its_rules(app, capsys, scoped):
    app.settings.scope_queries = scoped
    app._execute_and_display("fan(x) :- person(x), plays(x)\nans(x) :- fan(x)")
    capsys.readouterr()
    out = _command(app, ".ra") + capsys.readouterr().out
    assert "fan" in out
    assert not app.failed
    assert _command(app, ".idb fan").count("fan(") == (0 if scoped else 1)


def test_clear_says_what_it_removed(two_rules, capsys):
    _submit(two_rules, "foo(1)\nfoo(2)")
    _submit(two_rules, "person('carol')")
    assert _command(two_rules, ".clear").splitlines() == [
        "removed active (1 rule)",
        "removed both (2 rules)",
        "removed foo (2 facts)",
        "removed person (1 fact); its 2 engine facts remain",
    ]
    assert _command(two_rules, ".clear").splitlines() == ["nothing to clear"]
    assert _query(two_rules, "ans(x) :- person(x)") == {("alice",), ("bob",)}


def test_clear_keeps_the_engine_rules():
    nl = NeurolangPDL()
    nl.add_tuple_set([("alice",), ("bob",)], name="person")
    nl.execute_datalog_program("named(x) :- person(x)")
    console = Console(file=io.StringIO(), width=100)
    app = InteractiveTuiApp(nl, console=console, err_console=console)
    app._execute_and_display("named(x) :- person(x), person(x)")
    assert _command(app, ".clear").splitlines() == [
        "removed named (1 rule); its 1 engine rule remain"
    ]


def test_clear_lists_a_conditional_once(conditional):
    lines = _command(conditional, ".clear").splitlines()
    assert [line for line in lines if "marg" in line] == [
        "removed marg (1 rule)"
    ]
    assert "removed mentions (3 facts)" in lines


@pytest.mark.parametrize("command", [".ra", ".rewritten"])
def test_rerun_warnings_are_short_notes(app, capsys, command):
    app._execute_and_display("fan(x) :- person(x)")
    app._execute_and_display("ans(x) :- fan(x), plays(x)")
    _command(app, ".drop fan")
    capsys.readouterr()
    out = _command(app, command)
    captured = capsys.readouterr()
    assert "note: predicate fan has no facts or rules" in out
    assert "warnings.warn" not in out + captured.out + captured.err


ONTOLOGY = """
@prefix ex: <http://example.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

ex:Employee a owl:Class .
ex:Manager a owl:Class ; rdfs:subClassOf ex:Employee .
"""


@pytest.fixture
def ontology(app, tmp_path):
    """Return the path of a small ontology, its managers in the engine."""
    path = tmp_path / "staff.ttl"
    path.write_text(ONTOLOGY)
    app._nl.add_tuple_set([("alice",)], name="Manager")
    return path


def _said(app):
    """The output of *app*, its lines joined (the console wraps them)."""
    return _output(app).replace("\n", "")


def _employees(app):
    return set(app._nl.execute_datalog_program("ans(x) :- Employee(x)"))


def test_ontology_loads_a_file_into_the_session(app, ontology):
    app._handle_dot_command(f".ontology {ontology}")
    assert f"loaded the ontology {ontology}: 2 predicates (Employee" in (
        _said(app)
    )
    assert "Employee" in app._nl.ontology_predicates
    assert _employees(app) == {("alice",)}
    # the ontology's predicates are not those the session defined
    before = len(_output(app))
    app._handle_dot_command(".idb")
    assert "Employee" not in _output(app)[before:]


def test_the_relations_of_the_types_are_not_listed(app, ontology):
    """Those that the engine makes of an ontology for ``rdf:type``."""
    app._handle_dot_command(f".ontology {ontology}")
    rdf_type = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"
    app._execute_and_display(
        f"{rdf_type}(x, <http://example.org/Manager>) :- person(x)"
    )
    app._execute_and_display(f"t(x, k) :- {rdf_type}(x, k)")
    app._execute_and_display("ans(x, k) :- t(x, k)")
    for command in (".idb", ".sets", ".predicates", ".clear"):
        assert "@" not in _command(app, command)


def test_ontology_prints_the_warnings_of_each_load(app, ontology):
    ontology.write_text(ONTOLOGY + """
ex:Member a owl:Class ; rdfs:subClassOf [ a owl:Class ;
    owl:unionOf ( ex:Employee ex:Guest ) ] .
""")
    for _ in range(2):
        before = len(_output(app))
        app._handle_dot_command(f".ontology {ontology}")
        assert "note: Not implemented yet: unionOf" in _output(app)[before:]
        app._handle_dot_command(".clear")


def test_ontology_prints_the_warnings_of_a_load_that_fails(
    app, ontology, monkeypatch
):
    def fail(*args, **kwargs):
        warnings.warn("left out")
        raise ValueError("no")

    monkeypatch.setattr(engine_registry, "load_ontology_entry", fail)
    app._handle_dot_command(f".ontology {ontology}")
    assert "note: left out" in _output(app)


def test_an_uploaded_ontology_is_listed_as_the_ontology_it_is(app, ontology):
    """Not as a relation, which .rename and .drop would not find: the
    uploads say it is an ontology, with its predicates, until .clear."""
    from neurolang_apps.utils.tui.session import store_upload

    store_upload(app, "staff.ttl", ontology.read_bytes())
    assert "not loaded" in _command(app, ".uploads")
    app._handle_dot_command(".ontology staff.ttl")
    out = _command(app, ".uploads")
    assert "ontology: 2 predicates" in out
    assert app.uploads.listing()[0]["loaded"] == []
    assert "staff.ttl is the ontology loaded in this session: .clear " \
        "unloads it." in _command(app, ".uploads remove staff.ttl")
    assert app.failed
    assert "ontology: 2 predicates" in _command(app, ".uploads")
    _command(app, ".clear")
    assert "not loaded" in _command(app, ".uploads")
    assert "staff.ttl" in app.uploads


def test_uploads_remove_ignores_an_ontology_not_uploaded(app, ontology):
    app._handle_dot_command(f".ontology {ontology}")
    out = _command(app, f".uploads remove {ontology}").replace("\n", "")
    assert f"No file {ontology} was uploaded" in out
    assert "is the ontology loaded" not in out


def test_the_assistant_is_told_the_ontologies_of_the_session(app, ontology):
    """The ontologies loaded with .ontology are listed in what the
    assistant knows of the engine, by source."""
    from neurolang_apps.utils.llm.context import EngineContext

    app._handle_dot_command(f".ontology {ontology}")
    summary = EngineContext(
        app._nl, "neurosynth", app.loaded_relations, app.loaded_ontologies
    ).schema_summary()
    assert f"- ontology {ontology} (loaded in the session): 2 predicates" in (
        summary
    )
    source = engine_registry.engine_ontology_sources("neurosynth")[0]
    assert f"- ontology {source} (loaded by the engine)" in summary


def test_the_context_follows_the_ontologies_loaded_later(app, ontology):
    from neurolang_apps.utils.llm.context import EngineContext

    context = EngineContext(
        app._nl, "neurosynth", app.loaded_relations, app.loaded_ontologies
    )
    app._handle_dot_command(f".ontology {ontology}")
    assert f"- ontology {ontology} (loaded in the session)" in (
        context.schema_summary()
    )


def _ontology_line(app, source):
    """The line of the schema the assistant reads about *source*."""
    from neurolang_apps.utils.llm.context import EngineContext

    summary = EngineContext(
        app._nl, "neurosynth", app.loaded_relations, app.loaded_ontologies,
        app.ontology_descriptions,
    ).schema_summary()
    return next(
        line for line in summary.splitlines()
        if line.startswith(f"- ontology {source} (loaded in the session)")
    )


def test_ontology_description_is_told_to_the_assistant(app, ontology):
    """``--description`` is kept for the session, on one line, and ends the
    line of the ontology in the schema the assistant reads."""
    app._handle_dot_command(
        f".ontology {ontology} --description 'Staff of the lab.\n  Managers "
        "are  employees.'"
    )
    text = "Staff of the lab. Managers are employees."
    assert app.ontology_descriptions == {str(ontology): text}
    assert _ontology_line(app, ontology).endswith(
        f"2 predicates \u2014 {text}"
    )


def test_ontology_without_description_is_listed_as_before(app, ontology):
    app._handle_dot_command(f".ontology {ontology}")
    assert _ontology_line(app, ontology).endswith("2 predicates")


def test_ontology_description_is_cut(app, ontology):
    from neurolang_apps.utils.llm.config import DEFAULTS

    chars = DEFAULTS["ontology"]["description_chars"]
    app._handle_dot_command(f".ontology {ontology} --description {'x' * 2000}")
    line = _ontology_line(app, ontology)
    assert line.endswith("\u2014 " + "x" * chars)


def test_clear_forgets_the_description_of_an_ontology(app, ontology):
    app._handle_dot_command(f".ontology {ontology} --description first")
    app._handle_dot_command(".clear")
    assert app.ontology_descriptions == {}
    app._nl.add_tuple_set([("alice",)], name="Manager")
    app._handle_dot_command(f".ontology {ontology}")
    assert "first" not in _ontology_line(app, ontology)


def test_ontology_description_needs_a_text(app, ontology):
    app._handle_dot_command(f".ontology {ontology} --description")
    assert "--description takes 1 value" in _said(app) and app.failed
    assert app.loaded_ontologies == {}


def test_ontology_description_cannot_start_with_dashes(app, ontology):
    app._handle_dot_command(f".ontology {ontology} --description '--x'")
    assert "--description takes 1 value, none starting with --" in _said(app)
    assert app.failed and app.loaded_ontologies == {}


def test_an_ontology_is_loaded_once(app, ontology):
    app._handle_dot_command(f".ontology {ontology}")
    app._handle_dot_command(f".ontology {ontology}")
    assert (f"The ontology {ontology} is already loaded: .clear unloads "
            "the ontologies of the session.") in _said(app)
    cogat = (
        "https://raw.githubusercontent.com/CognitiveAtlas/cogat-ontology/"
        "master/ontology/cogat.v2.owl"
    )
    app._handle_dot_command(f".ontology {cogat}")  # neurosynth loads it
    assert "is already loaded, by the engine." in _said(app)


def test_clear_removes_the_ontologies_of_the_session(app, ontology):
    for _ in range(2):  # loaded again, as the first time
        app._handle_dot_command(f".ontology {ontology}")
        assert _employees(app) == {("alice",)}
        app._handle_dot_command(".clear")
        assert f"removed ontology {ontology}" in _said(app)
        assert app._nl.ontology_predicates == frozenset()
        assert app._nl.program_ir.get_constraints() == {}
        assert app.loaded_ontologies == {}
        # .clear removed the session's facts too
        app._nl.add_tuple_set([("alice",)], name="Manager")


def test_drop_refuses_a_predicate_of_an_ontology(app, ontology):
    app._handle_dot_command(f".ontology {ontology}")
    app._handle_dot_command(".drop Employee")
    assert "is a predicate of an ontology the session loaded" in _said(app)
    assert _employees(app) == {("alice",)}


def test_ontology_negation_open(app, ontology):
    """``--negation open`` makes the negation of the classes of the
    ontology the entailed one; another value is refused."""
    app._handle_dot_command(f".ontology {ontology} --negation certain")
    assert "negation is one of closed, open" in _said(app) and app.failed
    app._handle_dot_command(f".ontology {ontology} --negation open")
    assert {"Employee", "Manager"} <= {
        s.name for s in app._nl.program_ir.open_world_predicates
    }


@pytest.mark.parametrize(
    "arguments, message",
    [
        ("", "Usage: .ontology"),
        ("a.ttl --names iri", "Usage: .ontology"),
        ("a.ttl --zoom 2", "Unknown option --zoom"),
        # a template may call a service of any endpoint: only an entry of
        # an engine's configuration has them, the REPL's .ontology has none
        ("http://e/sparql --query q --live --templates t",
         "Unknown option --templates"),
        ("no_such_file.ttl", "Cannot load the ontology no_such_file.ttl"),
    ],
)
def test_ontology_tells_what_is_wrong(app, arguments, message):
    app._handle_dot_command(f".ontology {arguments}")
    assert message in _said(app) and app.failed
    assert app.loaded_ontologies == {}


def test_an_uploaded_ontology_is_loaded_on_a_server(
    app, monkeypatch, tmp_path
):
    """A server fetches no address and reads none of its files for a
    statement: it loads the ontologies the page uploads, by their
    name."""
    from neurolang.confine import CONFINE_ENV
    from neurolang_apps.utils.tui.session import store_upload

    monkeypatch.setenv(CONFINE_ENV, str(tmp_path / "data"))
    app._handle_dot_command(".ontology https://example.org/staff.owl")
    assert "fetches no address" in _said(app)
    assert "upload the ontology" in _said(app)
    store_upload(app, "staff.ttl", ONTOLOGY.encode())
    app._nl.add_tuple_set([("alice",)], name="Manager")
    app._handle_dot_command(".ontology staff.ttl --names local")
    assert "loaded the ontology staff.ttl: 2 predicates" in _said(app)
    assert _employees(app) == {("alice",)}
    assert "staff.ttl" in app.loaded_ontologies


def test_ontology_reads_the_triples_of_a_sparql_endpoint(
    app, monkeypatch, tmp_path
):
    """With --classes-under (--query, --graph), the address is that of a
    SPARQL endpoint, of which only these triples are read, once."""
    from neurolang_apps.utils import sparql_endpoint
    from neurolang_apps.utils.tests.test_sparql_endpoint import (
        EX, TRIPLES, Reply,
    )

    queries = []

    def urlopen(request, timeout):
        queries.append(request.data.decode())
        return Reply(TRIPLES, "application/n-triples")

    monkeypatch.setattr(sparql_endpoint, "urlopen", urlopen)
    app.settings.data_dir = str(tmp_path)
    app._nl.add_tuple_set([(f"{EX}m1",)], name="Manager")
    command = (
        f".ontology https://example.org/sparql --classes-under {EX}Employee"
    )
    app._handle_dot_command(command)
    source = f"https://example.org/sparql (classes_under: {EX}Employee)"
    assert f"loaded the ontology {source}" in _said(app)
    assert _employees(app) == {(f"{EX}m1",)}
    app._handle_dot_command(command)
    assert "is already loaded: .clear unloads" in _said(app)
    assert len(queries) == 1
    app._handle_dot_command(".clear")
    app._handle_dot_command(command)  # from the cache
    assert len(queries) == 1 and list((tmp_path / "ontologies").iterdir())


def test_ontology_live_has_the_templates_the_server_trusts_for_the_address(
    monkeypatch, tmp_path
):
    """The templates of a live load of an endpoint are those the server's
    admin trusts for its address (``TEMPLATES_ENV``), none a statement
    gives: the address of another endpoint gets none."""
    import json

    from neurolang_apps.utils import sparql_endpoint
    from neurolang_apps.utils.tests.test_sparql_endpoint import (
        EX, TRIPLES, Reply,
    )

    def urlopen(request, timeout):
        if "CONSTRUCT" in request.data.decode():
            return Reply(TRIPLES, "application/n-triples")
        return Reply(json.dumps({"results": {"bindings": []}}).encode(),
                     "application/sparql-results+json")

    monkeypatch.setattr(sparql_endpoint, "urlopen", urlopen)
    templates = {"pair": {"sparql": f"?v0 <{EX}worksFor> ?v1"}}
    monkeypatch.setenv(sparql_endpoint.TEMPLATES_ENV, json.dumps(
        {"https://example.org/sparql": templates}
    ))
    base = f"--classes-under {EX}Employee --live"
    nl = NeurolangPDL()
    console = Console(file=io.StringIO(), width=100)
    session = InteractiveTuiApp(
        nl, TuiSettings(data_dir=str(tmp_path)), console=console,
        err_console=console,
    )
    session.run_batch([f".ontology https://other.org/sparql {base}"])
    assert "pair" not in sparql_endpoint.live_relations(nl)
    session.run_batch([f".ontology https://example.org/sparql {base}"])
    assert "pair" in sparql_endpoint.live_relations(nl)


def test_ontology_live_asks_the_endpoint_at_each_query(
    app, monkeypatch, tmp_path
):
    """With --live, the classes and properties of the endpoint are asked
    for when a query reads them; a confined server asks only the endpoints
    its admin allows."""
    import json
    import urllib.parse

    from neurolang.confine import CONFINE_ENV, ENDPOINTS_ENV
    from neurolang_apps.utils import sparql_endpoint
    from neurolang_apps.utils.tests.test_sparql_endpoint import (
        EX, TRIPLES, Reply,
    )

    queries = []

    def urlopen(request, timeout):
        query = request.data.decode()
        if "CONSTRUCT" in query:
            return Reply(TRIPLES, "application/n-triples")
        rows = []  # none are labelled
        if "label" not in query:
            queries.append(query)
            row = {"v0": {"type": "uri", "value": f"{EX}e9"}}
            # the classes asked together
            if "VALUES ?c" in urllib.parse.unquote_plus(query):
                row["c"] = {"type": "uri", "value": f"{EX}Employee"}
            rows = [row]
        return Reply(json.dumps({"results": {"bindings": rows}}).encode(),
                     "application/sparql-results+json")

    monkeypatch.setattr(sparql_endpoint, "urlopen", urlopen)
    app.settings.data_dir = str(tmp_path)
    address = "https://example.org/sparql"
    command = f".ontology {address} --classes-under {EX}Employee --live"
    monkeypatch.setenv(CONFINE_ENV, str(tmp_path / "data"))
    app._handle_dot_command(command)
    assert "fetches no address" in _said(app) and queries == []
    assert "ask an admin to allow the endpoint" in _said(app)
    monkeypatch.setenv(ENDPOINTS_ENV, address)
    app._handle_dot_command(command)
    assert "loaded the ontology" in _said(app)
    # the live relations are listed with the ontology's predicates
    (listed,) = app.loaded_ontologies.values()
    assert {"Employee", "Manager", "neurolang:subClassOf"} <= set(listed)
    assert _employees(app) == {(f"{EX}e9",)}
    assert _employees(app) == {(f"{EX}e9",)}
    # the classes the rewriting reads, together, once for each query
    assert len(set(queries)) == 1 and len(queries) == 2
    monkeypatch.delenv(ENDPOINTS_ENV)  # no longer allowed
    with pytest.raises(PermissionError):
        _employees(app)


def test_ontology_live_names_by_label_unless_names_local(
    app, monkeypatch, tmp_path
):
    """With --live, the predicates are named by their labels, by default;
    --names local keeps the names of the IRIs."""
    import json

    from neurolang_apps.utils import sparql_endpoint
    from neurolang_apps.utils.tests.test_sparql_endpoint import Reply

    obo = "http://purl.obolibrary.org/obo/"
    triples = "".join(
        f"<{obo}{name}> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> "
        f"<http://www.w3.org/2002/07/owl#{kind}> .\n"
        for name, kind in [("UBERON_2", "Class"), ("BFO_0000050",
                                                   "ObjectProperty")]
    ).encode()
    labels = {f"{obo}UBERON_2": "brain", f"{obo}BFO_0000050": "part of"}

    def urlopen(request, timeout):
        query = request.data.decode()
        if "CONSTRUCT" in query:
            return Reply(triples, "application/n-triples")
        rows = [
            {"v0": {"type": "uri", "value": iri},
             "v1": {"type": "literal", "value": label}}
            for iri, label in labels.items()
        ] if "label" in query else []
        return Reply(json.dumps({"results": {"bindings": rows}}).encode(),
                     "application/sparql-results+json")

    monkeypatch.setattr(sparql_endpoint, "urlopen", urlopen)
    app.settings.data_dir = str(tmp_path)
    command = (
        f".ontology https://example.org/sparql --classes-under {obo}UBERON_2"
        " --live"
    )
    app._handle_dot_command(command + " --names local")
    (local,) = app.loaded_ontologies.values()
    assert {"UBERON_2", "BFO_0000050"} <= set(local)
    app._handle_dot_command(".clear")
    app._handle_dot_command(command)
    (labelled,) = app.loaded_ontologies.values()
    assert {"uberon_brain", "bfo_part_of"} <= set(labelled)
    assert not {"UBERON_2", "BFO_0000050"} & set(labelled)


def test_ontology_live_asks_an_endpoint(app):
    app._handle_dot_command(".ontology staff.ttl --live")
    assert "--live asks a SPARQL endpoint" in _said(app) and app.failed
