"""Tests for the line editing of the interactive REPL."""

import io
import threading
import time

import pytest

pytest.importorskip("prompt_toolkit")
pytest.importorskip("rich")

from prompt_toolkit.completion import CompleteEvent  # noqa: E402
from prompt_toolkit.document import Document  # noqa: E402
from prompt_toolkit.enums import EditingMode  # noqa: E402
from rich.console import Console  # noqa: E402

from neurolang.frontend import NeurolangPDL  # noqa: E402
from neurolang.frontend.datalog.standard_syntax import (  # noqa: E402
    COMPILED_GRAMMAR,
)
from neurolang.utils.interactive_parsing import LarkCompleter  # noqa: E402
from neurolang_apps.utils.tui import (  # noqa: E402
    InteractiveTuiApp,
    TuiSettings,
)
from neurolang_apps.utils.tui.commands import COMMANDS  # noqa: E402
from neurolang_apps.utils.predicate_catalog import PredicateInfo  # noqa: E402
from neurolang_apps.utils.tui.completion import argument_context  # noqa: E402
from neurolang_apps.utils.tui.editing import (  # noqa: E402
    NeuroLangLexer,
    STYLE,
    NeuroLangReplCompleter,
    toolbar,
    toolbar_text,
)


def _texts(completer, text):
    return [c.text for c in completer.get_completions(Document(text), None)]


def _catalog(*names):
    infos = {name: PredicateInfo(name, "stored") for name in names}
    return lambda: infos


@pytest.fixture
def completer():
    return NeuroLangReplCompleter(
        lark_completer=LarkCompleter(COMPILED_GRAMMAR)
    )


class TestNeuroLangReplCompleter:
    def test_dot_command_completions(self, completer):
        assert ".help" in _texts(completer, ".h")

    def test_dot_command_partial_engines(self, completer):
        assert _texts(completer, ".eng") == [".engines"]

    def test_dot_command_empty_dot(self, completer):
        assert set(_texts(completer, ".")) == set(COMMANDS)

    def test_session_commands_use_dot_prefix(self, completer):
        assert _texts(completer, ".rew") == [".rewritten"]
        assert _texts(completer, ".da") == [".datalog"]
        assert _texts(completer, "/") == []

    def test_non_dot_does_not_crash(self, completer):
        assert isinstance(_texts(completer, "ans(x) :- term"), list)

    def test_grammar_completion(self, completer):
        assert ":-" in _texts(completer, "ans(x) ")

    def test_unlexable_character_does_not_crash(self, completer):
        # The lexer rejects "$"; the grammar then offers nothing.
        assert _texts(completer, "a(x) :- b(x)\nans(x) $ ") == []

    def test_comment_lines_are_skipped(self, completer):
        text = "% the studies\na(x) :- b(x) % b is stored\nans(x) "
        assert ":-" in _texts(completer, text)

    def test_nothing_offered_inside_a_comment(self, completer):
        assert _texts(completer, "ans(x) :- b(x) % b is ") == []

    def test_engine_predicates(self):
        completer = NeuroLangReplCompleter(
            predicates=_catalog("term", "study", "peak")
        )
        texts = _texts(completer, "st")
        assert "study" in texts
        assert "term" not in texts

    def test_predicates_skipped_for_non_identifiers(self):
        completer = NeuroLangReplCompleter(predicates=_catalog("term"))
        assert "term" not in _texts(completer, "12")


def _styles(line):
    return dict(
        (text, style) for style, text in NeuroLangLexer().tokens(line)
    )


def test_lexer_datalog_styles():
    line = 'ans(X, PROB) :- the(a), ~every(a), p(a, "s t", 0.5) // q(X)'
    tokens = list(NeuroLangLexer().tokens(line))
    assert "".join(text for _, text in tokens) == line
    styles = _styles(line)
    assert styles["ans"] == styles["PROB"] == "class:keyword"
    assert styles[":-"] == styles["~"] == styles["//"] == "class:operator"
    assert styles["the"] == styles["every"] == "class:predicate"
    assert styles["a"] == ""
    assert styles['"s t"'] == "class:string"
    assert styles["0.5"] == "class:number"


def test_lexer_no_capitalised_word_style():
    styles = _styles("ans(X) :- P(X, Y), Y > 2")
    assert styles["X"] == styles["Y"] == ""
    assert styles[">"] == "class:operator"


def test_style_uses_ansi_colours():
    rules = dict(STYLE.style_rules)
    assert {"keyword", "operator", "predicate", "string", "number"} <= set(
        rules
    )
    assert not any("#" in value for value in rules.values())


@pytest.fixture
def app():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="P")
    console = Console(file=io.StringIO(), width=100)
    return InteractiveTuiApp(
        nl, TuiSettings(engine_name="neurosynth"), console=console,
        err_console=console,
    )


def test_session_completes_engine_predicates(app):
    session = app._make_session()
    assert session.completer is app.completer
    assert session.style is STYLE
    assert "P" in _texts(app.completer, "ans(x) :- ")


def test_session_colours_the_probabilistic_predicates(app):
    session = app._make_session()
    app._nl.add_uniform_probabilistic_choice_over_set([(1,)], name="pick")
    app._nl.add_probabilistic_facts_from_tuples([(0.5, 1)], name="seen")
    line = session.lexer.lex_document(Document("q(x) :- pick(x), seen(x)"))
    assert [
        fragment for fragment in line(0)
        if fragment[0] in ("class:choice", "class:fact")
    ] == [("class:choice", "pick"), ("class:fact", "seen")]
    rules = dict(STYLE.style_rules)
    assert rules["choice"] != rules["fact"]


def test_toolbar(app):
    app._make_session()
    assert toolbar(app) == (
        " neurosynth · page 20 · emacs · .help · "
        "Tab completes · Ctrl+D quits"
    )
    app._handle_dot_command(".sort x:desc")
    app._handle_dot_command(".format csv")
    app._handle_dot_command(".head 5")
    assert toolbar_text(app.settings, 200) == (
        " neurosynth · page 5 · sort x:desc · csv · emacs · "
        ".help · Tab completes · Ctrl+D quits"
    )


def test_toolbar_fits_the_terminal(app):
    app.settings.sort_by = [("study_id", True), ("term", False)]
    text = toolbar_text(app.settings, 80)
    assert len(text) <= 80
    assert text.endswith("emacs · .help")
    narrow = toolbar_text(app.settings, 30)
    assert len(narrow) == 30 and narrow.endswith("…")
    assert "neurosynth" in narrow


def test_vi_and_emacs_modes(app):
    app.session = app._make_session()
    app._handle_dot_command(".mode vi")
    assert app.session.editing_mode == EditingMode.VI
    assert " vi · " in toolbar(app)
    app._handle_dot_command(".mode emacs")
    assert app.session.editing_mode == EditingMode.EMACS
    app._handle_dot_command(".mode nano")
    assert "Use one of: vi, emacs" in (
        app.console.file.getvalue()
    )


def test_banner_mentions_tab(app):
    app._print_banner()
    assert "Tab completes" in app.console.file.getvalue()


def test_tab_completes_at_the_prompt(app):
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with create_pipe_input() as pipe:
        session = app._make_session(input=pipe, output=DummyOutput())

        def wait_for(text):
            deadline = time.monotonic() + 30
            while (
                session.default_buffer.text != text and
                time.monotonic() < deadline
            ):
                time.sleep(0.01)

        def type_keys():
            # Completion is asynchronous: wait for each key to take effect
            # before typing the next one, however slow the machine.
            pipe.send_text(".hel")
            wait_for(".hel")
            pipe.send_text("\t")
            wait_for(".help")
            pipe.send_text("\r\x04")

        typist = threading.Thread(target=type_keys)
        typist.start()
        app.run(session)
        typist.join()
    assert "Dot commands:" in app.console.file.getvalue()


@pytest.fixture
def neurosynth_app():
    """Return a REPL on a small engine named like neurosynth's."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 2, 3, "s1")], name="peak_reported")
    nl.add_tuple_set([("s1", "pain", 0.5)], name="term_in_study_tfidf")
    nl.execute_datalog_program(
        "mentions(s, t) :- term_in_study_tfidf(s, t, v)"
    )
    console = Console(file=io.StringIO(), width=100)
    app = InteractiveTuiApp(
        nl, TuiSettings(engine_name="neurosynth"), console=console,
        err_console=console,
    )
    app._make_session()
    return app


def _completions(app, text, requested=True):
    event = CompleteEvent(
        text_inserted=not requested, completion_requested=requested
    )
    return list(app.completer.get_completions(Document(text), event))


def _words(app, text):
    return [c.text for c in _completions(app, text)]


def _metas(app, text):
    return {c.text: c.display_meta_text for c in _completions(app, text)}



def test_conditional_predicate_offered_with_its_own_arity(neurosynth_app):
    """
    A conditional is offered as itself, not as one of its helpers.
    """
    app = neurosynth_app
    nl = app._nl
    nl.add_tuple_set([("pain",)], name="term")
    nl.add_uniform_probabilistic_choice_over_set(
        [("s1",)], name="selected_study"
    )
    app._execute_and_display(
        "marg(t, PROB) :- (selected_study(s) & mentions(s, t)) "
        "// (selected_study(s) & mentions(s, 'pain'))"
    )
    assert _metas(app, "ans(t) :- mar")["marg"].endswith("/2 · session")

class TestDynamicCompletion:
    def test_predicate_ranked_before_grammar(self, neurosynth_app):
        texts = _words(neurosynth_app, "ans(x) :- pe")
        assert texts[0] == "peak_reported"
        assert "(" not in texts

    def test_no_placeholders_or_punctuation(self, neurosynth_app):
        for text in ("ans(x) :- ", "ans(x) :- peak_reported(", "ans(x) "):
            for completion in _completions(neurosynth_app, text):
                word = completion.text
                assert not word.startswith("<"), (text, word)
                assert word not in {"(", ")", "@", "...", "-", ",", "lambda"}

    def test_grammar_operator_after_head(self, neurosynth_app):
        assert _words(neurosynth_app, "ans(x) ") == [
            ":-"
        ]

    def test_keywords_after_predicates(self, neurosynth_app):
        texts = _words(neurosynth_app, "ans(x) :- ")
        assert texts.index("peak_reported") < texts.index("EXISTS")
        assert texts.index("PROB") < texts.index("~")

    def test_engine_idb_offered(self, neurosynth_app):
        metas = _metas(neurosynth_app, "ans(x) :- me")
        assert metas["mentions"] == (
            "mentions(study(study_id), term) · derived"
        )

    def test_session_rule_offered_once_defined(self, neurosynth_app):
        assert "myp" not in _metas(neurosynth_app, "ans(x) :- my")
        neurosynth_app._execute_and_display(
            "myp(x) :- peak_reported(x, y, z, s)"
        )
        metas = _metas(neurosynth_app, "ans(x) :- my")
        assert metas["myp"] == "myp(x) · session"

    def test_loaded_relation_offered(self, neurosynth_app, tmp_path):
        path = tmp_path / "regions.csv"
        path.write_text("region,label\n1,amygdala\n")
        neurosynth_app._handle_dot_command(f".load {path}")
        metas = _metas(neurosynth_app, "ans(x) :- reg")
        assert metas["regions"] == "regions(region, label) · loaded"
        assert _metas(neurosynth_app, "ans(x) :- regions(1, ")["label"] == (
            "column 2 of regions"
        )

    def test_declared_columns_and_meta(self, neurosynth_app):
        metas = _metas(neurosynth_app, "ans(x) :- pe")
        assert metas["peak_reported"] == (
            "peak_reported(voxel(i, j, k), study(study_id)) · stored"
        )
        assert _metas(neurosynth_app, "ans(x) :- te")[
            "term_in_study_tfidf"
        ] == "term_in_study_tfidf(study(study_id), term, tfidf) · stored"

    def test_unknown_columns_shown_as_arity(self, neurosynth_app):
        neurosynth_app._nl.add_tuple_set([(1, 2)], name="pairs")
        assert _metas(neurosynth_app, "ans(x) :- pa")["pairs"] == (
            "pairs/2 · stored"
        )

    def test_yaml_predicates_absent_from_engine_not_offered(
        self, neurosynth_app
    ):
        texts = _words(neurosynth_app, "ans(x) :- ")
        assert "voxel" not in texts and "selected_study" not in texts

    def test_column_names_inside_arguments(self, neurosynth_app):
        completions = _completions(
            neurosynth_app, "ans(x) :- peak_reported(x, "
        )
        assert completions[0].text == "j"
        assert completions[0].display_meta_text == (
            "column 2 of peak_reported"
        )
        texts = [c.text for c in completions]
        assert {"x", "i", "k", "study_id"} <= set(texts)
        assert "peak_reported" not in texts

    def test_idb_parameters_as_columns(self, neurosynth_app):
        neurosynth_app._execute_and_display("myp(a, b) :- mentions(a, b)")
        texts = _words(neurosynth_app, "q(y) :- myp(")
        assert texts[:2] == ["a", "y"]

    def test_declared_columns_of_engine_rules(self, neurosynth_app):
        texts = _words(neurosynth_app, "q(y) :- mentions(")
        assert texts[:2] == ["study_id", "y"]

    def test_aggregations_in_rule_head(self, neurosynth_app):
        metas = _metas(neurosynth_app, "q(x, co")
        assert metas["count"] == "aggregation"
        assert "count" not in _metas(neurosynth_app, "q(x) :- p(x, co")

    def test_functions_ranked_after_relations(self, neurosynth_app):
        texts = _words(neurosynth_app, "ans(x) :- me")
        assert texts == ["mentions", "mean"]

    def test_probabilistic_choice(self, neurosynth_app):
        neurosynth_app._nl.add_uniform_probabilistic_choice_over_set(
            [("s1",), ("s2",)], name="selected_study"
        )
        assert _metas(neurosynth_app, "ans(x) :- sel")["selected_study"] == (
            "selected_study(study_id) · probabilistic"
        )

    def test_no_popup_while_typing_without_a_word(self, neurosynth_app):
        assert _completions(neurosynth_app, "ans(x) :- ", False) == []
        assert _completions(neurosynth_app, "ans(x) :- pe", False)

    def test_invalid_prefix_still_offers_predicates(self, neurosynth_app):
        assert "peak_reported" in _words(neurosynth_app, "ans(x) :- ) pe")

    def test_completion_is_fast(self, neurosynth_app):
        # On the full neurosynth engine a completion takes about 1 ms.
        start = time.perf_counter()
        for _ in range(20):
            _completions(neurosynth_app, "ans(x) :- peak_reported(x, y")
            _completions(neurosynth_app, "ans(x) :- pe")
        assert (time.perf_counter() - start) / 40 < 0.05


def test_predicate_info_signature():
    assert PredicateInfo("f", "function").signature() == "f"
    assert PredicateInfo("p", "stored", None, 2).signature() == "p/2"
    assert PredicateInfo("p", "stored", ("a",), 1).meta() == "p(a) · stored"


def test_argument_context():
    assert argument_context("ans(x) :- p(a, (b), ") == ("p", 2)
    assert argument_context("ans(x) :- p(a)") is None
    assert argument_context("ans(x) :- (x ") is None


def test_help_lists_key_bindings(app):
    app._handle_dot_command(".help")
    out = app.console.file.getvalue()
    for key in (
        "Tab", "Alt+Enter", "Ctrl+X Ctrl+E", "$EDITOR", "Ctrl+C", "Ctrl+D",
        "Up/Down", "Ctrl+R",
    ):
        assert key in out, key


def test_ctrl_x_ctrl_e_opens_the_editor(app):
    from prompt_toolkit.keys import Keys

    session = app._make_session()
    assert session.enable_open_in_editor
    bindings = session.app.key_bindings.get_bindings_for_keys(
        (Keys.ControlX, Keys.ControlE)
    )
    assert any(
        b.handler.__name__ == "edit_and_execute" for b in bindings
    )


@pytest.fixture
def sorts_app():
    """Return a REPL on the vocabulary of the neurosynth engine."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(10,), (11,)], name="study")
    nl.add_tuple_set([("pain",)], name="term")
    nl.add_tuple_set([(1, 2, 3)], name="voxel")
    nl.add_tuple_set([(1, 2, 3, 10)], name="peak_reported")
    nl.add_tuple_set([(10, "pain", 0.5)], name="term_in_study_tfidf")
    nl.add_uniform_probabilistic_choice_over_set(
        [(10,), (11,)], name="selected_study"
    )
    nl.execute_datalog_program(
        "mentions(s, t) :- term_in_study_tfidf(s, t, v)\n"
        "reports(s, i, j, k) :- peak_reported(i, j, k, s)"
    )
    console = Console(file=io.StringIO(), width=100)
    app = InteractiveTuiApp(
        nl, TuiSettings(engine_name="neurosynth"), console=console,
        err_console=console,
    )
    app._make_session()
    return app


def test_entity_columns_completed_together(sorts_app):
    completions = _completions(sorts_app, "ans(s) :- reports(s, ")
    assert completions[0].text == "i, j, k"
    assert completions[0].display_meta_text == "voxel(i, j, k) of reports"
    assert completions[1].text == "i"
    first = _words(sorts_app, "ans(s) :- peak_reported(")
    assert first[:2] == ["i, j, k", "i"]
    assert "i, j, k" not in _words(sorts_app, "ans(s) :- reports(")
    assert _metas(sorts_app, "ans(s) :- rep")["reports"] == (
        "reports(study(study_id), voxel(i, j, k)) · derived"
    )


@pytest.fixture
def values_app(sorts_app):
    """Return the REPL of :func:`sorts_app` with several terms."""
    sorts_app._nl.add_tuple_set(
        [("pain",), ("parietal",), ("fear",), ("working memory",),
         ("alzheimer's",)],
        name="term",
    )
    return sorts_app


class TestQuotedValues:
    def test_terms_after_mentions(self, values_app):
        metas = _metas(values_app, "ans(s) :- mentions(s, '")
        assert list(metas) == [
            "fear'", "pain'", "parietal'", "working memory'"
        ]
        assert metas["pain'"] == "term"

    def test_terms_filtered_by_their_prefix(self, values_app):
        assert _words(values_app, "ans(s) :- mentions(s, 'pa") == [
            "pain'", "parietal'"
        ]
        assert _words(
            values_app, "ans(s) :- mentions(s, 'working m"
        ) == ["working memory'"]

    def test_double_quotes(self, values_app):
        words = _words(values_app, 'ans(s) :- mentions(s, "al')
        assert words == ["alzheimer's\""]

    def test_the_completion_replaces_the_quoted_text(self, values_app):
        (completion,) = _completions(
            values_app, "ans(s) :- mentions(s, 'working m"
        )
        assert completion.start_position == -len("working m")

    def test_while_typing_after_the_quote_alone(self, values_app):
        text = "ans(s) :- mentions(s, '"
        assert _words(values_app, text) and not [
            c.text for c in _completions(values_app, text, requested=False)
        ]
        assert _completions(values_app, text + "p", requested=False)

    def test_no_values_for_an_unknown_verb(self, values_app):
        assert _words(values_app, "ans(s) :- plays(s, '") == []

    def test_values_are_read_once(self, values_app, monkeypatch):
        from neurolang_apps.utils.tui import value_completion

        calls = []
        read = value_completion.ColumnValues._read

        def counting(self, name, position):
            calls.append(name)
            return read(self, name, position)

        monkeypatch.setattr(value_completion.ColumnValues, "_read", counting)
        for prefix in ("", "p", "pa"):
            _words(values_app, "ans(s) :- mentions(s, '" + prefix)
        assert calls == ["term"]


def test_arity_error_notes_the_entities(sorts_app):
    """Check a wrong arity on a voxel predicate tells its columns."""
    sorts_app._execute_and_display("ans(s) :- reports(s, i)")
    out = sorts_app.console.file.getvalue()
    assert (
        "note: reports relates study(study_id) to voxel(i, j, k): "
        "write reports(study_id, i, j, k)"
    ) in out


def test_one_declaration_of_the_sorts(monkeypatch, tmp_path):
    """Check completion and .predicates read the same sorts."""
    from neurolang_apps.utils import engine_registry

    path = tmp_path / "engines.yaml"
    path.write_text(
        "engines:\n  grid:\n"
        "    sorts:\n"
        "      voxel: {columns: [x, y, z], type: int, description: a cell}\n"
        "      study: {columns: [study_id], type: int}\n"
        "    predicates:\n"
        "      voxel: {arguments: [voxel]}\n"
        "      reports: {arguments: [study, voxel]}\n"
    )
    monkeypatch.setattr(engine_registry, "_ENGINES_YAML", path)
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 2, 3)], name="voxel")
    nl.add_tuple_set([(10, 1, 2, 3)], name="reports")
    console = Console(file=io.StringIO(), width=200)
    app = InteractiveTuiApp(
        nl, TuiSettings(engine_name="grid"), console=console,
        err_console=console,
    )
    app._make_session()
    completions = _completions(app, "ans(s) :- reports(s, ")
    assert completions[0].text == "x, y, z"
    assert completions[0].display_meta_text == "voxel(x, y, z) of reports"
    app._handle_dot_command(".predicates")
    out = console.file.getvalue()
    assert "reports(study(study_id), voxel(x, y, z))" in out
