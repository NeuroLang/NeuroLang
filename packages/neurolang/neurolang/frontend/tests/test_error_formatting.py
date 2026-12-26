"""
Tests for the error formatting module.

Real Datalog errors are produced with the actual parser and the
formatted output is checked for location, hints and suggestions.
"""

import io

import pytest
from lark import Lark
from lark.exceptions import UnexpectedInput

from nl_expr import exceptions
from nl_expr.exceptions import (
    CouldNotTranslateConjunctionException,
    NeuroLangException,
    ParserError,
    SymbolNotFoundError,
    WrongArgumentsInPredicateError,
)
from ..datalog.standard_syntax import compiled_grammar
from ..datalog.standard_syntax import parser as datalog_parser
from ..error_formatting import (
    describe_terminal,
    format_error,
    print_formatted_error,
    use_color,
)
from ..probabilistic_frontend import NeurolangPDL

PARSERS = {"Datalog": datalog_parser}


def _format_parse_error(code, language):
    """Parse *code*, expect a failure and return the formatted error."""
    with pytest.raises(NeuroLangException) as exc_info:
        PARSERS[language](code)
    return format_error(exc_info.value, code, language=language)


# ── Syntax hints ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "language, wrong, hint, fixed",
    [
        ("Datalog", "ans(x) :- ", "body is empty", "ans(x) :- R(x)"),
        ("Datalog", "ans(x) <- R(x)", "instead of '<-'", "ans(x) :- R(x)"),
        ("Datalog", "ans(x) <- R(x)", "instead of '<-'", "ans(x) ← R(x)"),
        ("Datalog", "R(x) => ans(x)", "head first", "ans(x) :- R(x)"),
        ("Datalog", "SELECT x FROM R", "not SQL", "ans(x) :- R(x)"),
        (
            "Datalog", "ans(x) :- R(x) WHERE x > 0", "with WHERE",
            "ans(x) :- R(x), x > 0",
        ),
        (
            "Datalog", "ans(x) :- R(x), not S(x)", "Use '~'",
            "ans(x) :- R(x), ~S(x)",
        ),
        ("Datalog", "ans(x) :- R(x), ~x > 0", "parentheses",
         "ans(x) :- R(x), ~(x > 0)"),
        ("Datalog", "q(x) :- R(x) // x > 0", "parentheses",
         "q(x) :- R(x) // (x > 0)"),
        ("Datalog", "q(x) :- x > 0 // R(x)", "parentheses",
         "q(x) :- (x > 0) // R(x)"),
    ],
)
def test_hint_shown_and_suggested_fix_parses(language, wrong, hint, fixed):
    out = _format_parse_error(wrong, language)
    assert out.startswith(f"{language} parse error")
    assert "Suggestions:" in out
    assert hint in out
    PARSERS[language](fixed)


@pytest.mark.parametrize(
    "language, code",
    [
        ("Datalog", "ans(x) :- R(x)."),
    ],
)
def test_valid_syntax_formerly_flagged_by_hints(language, code):
    """Trailing dots are valid syntax."""
    PARSERS[language](code)


def test_the_slashes_of_an_iri_are_not_a_condition():
    out = _format_parse_error("ans(x) :- <http://a.org/p>(x) y", "Datalog")
    assert "A comparison after" not in out


def test_a_tuple_is_reported_with_the_parenthesis_of_the_program():
    out = _format_parse_error(
        "ans(x) :- t(x), ~(a(y), b(y)) == x", "Datalog"
    )
    assert "Found: '('" in out
    assert "\N{LEFT WHITE PARENTHESIS}" not in out


def test_hints_only_match_the_error_line():
    code = "A(x) :- R(x) % not where\nans(x) <- A(x)"
    out = _format_parse_error(code, "Datalog")
    assert "instead of '<-'" in out
    assert "Use '~'" not in out
    assert "with WHERE" not in out


# ── Locations ──────────────────────────────────────────────────────────────


def test_caret_on_error_line_of_multiline_program():
    code = "A(x) :- R(x)\nB(x) :- A(x)\nans(x) <- B(x)"
    out = _format_parse_error(code, "Datalog")
    lines = out.splitlines()
    error_line = lines.index("    3 | ans(x) <- B(x)")
    assert lines[error_line + 1] == "      |        ^~~~"
    assert "Location: line 3, column 8" in out


@pytest.mark.parametrize(
    "language, code, location",
    [
        ("Datalog", "\n\nans(x) <- R(x)", "line 3, column 8"),
    ],
)
def test_leading_blank_lines_keep_line_numbers(language, code, location):
    out = _format_parse_error(code, language)
    assert f"Location: {location}" in out
    assert "    3 | " in out


def test_unexpected_end_of_input():
    code = "ans(x) :- R(x) &"
    out = _format_parse_error(code, "Datalog")
    assert out.startswith("Datalog parse error — unexpected end of input")
    assert f"Location: line 1, column {len(code) + 1}" in out
    expected = next(
        line for line in out.splitlines() if "Expected:" in line
    )
    assert expected.endswith("…")
    assert len(expected.split(", ")) == 9
    assert len(out.splitlines()) < 10


def test_expected_terminals_shown_as_literals():
    out = _format_parse_error("ans(x) :- R(x) S", "Datalog")
    assert "'&', '(', '*'" in out
    assert "PROBA_OP" not in out


@pytest.mark.parametrize("code, message, expected", [
    ("ans(x) :- d(st)", "Unexpected token 'st' at line 1, column 13",
     ["a name", "a number", "a text"]),
    ("ans(x) :- d(x, z y)", "Unexpected token 'y' at line 1, column 18",
     ["')'", "','"]),
    ("ans(x) :- not d(x), k(x)", "Unexpected token 'not' at",
     ["a name", "a number"]),
    ("ans(x) : d(x)", "Unexpected token ':' at line 1, column 8", ["':-'"]),
    ("ans(x) // d(x)", "Unexpected token '//' at line 1, column 8", ["':-'"]),
    ("ans(x) :- d(x), 'a'", "Unexpected end of input",
     ["a comparison operator"]),
    ("ans(x) :- d(x", "Unexpected end of input at line 1",
     ["')', ','"]),
    ("ans(x) :- ?d(x)", "Unexpected character '?' at line 1, column 11",
     ["a name", "a number"]),
])
def test_syntax_error_names_what_is_written(code, message, expected):
    """As the exception and as the formatted error say it."""
    with pytest.raises(ParserError) as error:
        datalog_parser(code)
    formatted = format_error(error.value, code)
    assert str(error.value).startswith(message)
    for text in expected:
        assert text in str(error.value)
        assert text in formatted
    if len(expected) == 1:
        assert str(error.value).endswith(f"Expected: {expected[0]}")
    for internal in ("Token(", "SUCC_INNER", "CMD_IDENTIFIER", "FLOAT"):
        assert internal not in str(error.value)
        assert internal not in formatted


@pytest.mark.parametrize("code, word", [
    ("st(x) :- d(x)", "st"),
    ("ans(st) :- d(st)", "st"),
    ("ans(x) :- d(x), st(x)", "st"),
    ("exists(x) :- d(x)", "exists"),
    ("ans(x) :- d(x), exists(x, y)", "exists"),
    ("ans(x) :- exists(y, d(y))", "exists"),
    ("ans(x) :- d(exists)", "exists"),
    ("ans(x) :- d(x), ans(x)", "ans"),
    ("ans(AGGREGATE) :- d(AGGREGATE)", "AGGREGATE"),
])
def test_a_reserved_word_used_as_a_name_is_said_to_be_one(code, word):
    with pytest.raises(ParserError) as error:
        datalog_parser(code)
    message = f"{word} is a reserved word"
    assert message in str(error.value)
    assert message in format_error(error.value, code)


@pytest.mark.parametrize("code", [
    "ans(x) :- d(x", "ans(x) :- d(x), exists(z", "ans(x) :- d(x) and k(x)",
    "ans(x) :- d(x), )", "ans(y) :- d(x), y == 3x",
])
def test_no_reserved_word_is_named_in_another_syntax_error(code):
    with pytest.raises(ParserError) as error:
        datalog_parser(code)
    assert "reserved word" not in str(error.value)


def test_each_terminal_of_the_grammar_has_a_readable_name():
    grammar = compiled_grammar()
    for terminal in grammar.terminals:
        if terminal.name not in grammar.lexer_conf.ignore:
            assert describe_terminal(grammar, terminal.name) != terminal.name


def test_raw_lark_error_is_formatted():
    with pytest.raises(UnexpectedInput) as exc_info:
        Lark('start: "hello" "world"', parser="lalr").parse("hello there")
    out = format_error(exc_info.value, "hello there")
    assert out.startswith("Datalog parse error — unexpected character")
    assert "Location: line 1, column 6" in out
    assert "Found: ' '" in out


# ── NeuroLang exceptions ───────────────────────────────────────────────────


def test_did_you_mean_uses_known_symbols():
    exc = SymbolNotFoundError("Symbol not found regin_reported")
    out = format_error(
        exc, "ans(x) :- regin_reported(x)",
        known_symbols=["region_reported", "Region_Reported", "peak"],
    )
    assert out.startswith("Undefined symbol")
    assert "Did you mean: region_reported" in out
    assert "Region_Reported" not in out


def test_symbol_not_found_without_close_match_gives_tip():
    exc = SymbolNotFoundError("Symbol xyzzy not found")
    out = format_error(exc, "ans(x) :- xyzzy(x)", known_symbols=["item"])
    assert "Did you mean" not in out
    assert f"Tip: {SymbolNotFoundError.suggestion}" in out


def test_lost_predicate_is_not_reported_as_an_undefined_symbol():
    out = format_error(exceptions.LostPredicateError("ans(x) :- R(x)"))
    assert out.startswith("Internal error")
    assert "ans(x) :- R(x)" in out
    assert f"Tip: {exceptions.LostPredicateError.suggestion}" in out


@pytest.mark.parametrize("program, expected", [
    ("ans(p) :- PROB[undefined(x)] = p.", "Symbol not found undefined"),
    ("ans(x, total(y)) :- s(x, y).", "Symbol not found total\n"),
    ("ans(x, y) :- r(x) | s(x, y).", "r(x) ∨ s(x, y)."),
    (
        "ans(p) :- PROB[COUNT(y) >= 2 // (r(x) | s(x, y))] = p.",
        "In a rule body",
    ),
])
def test_engine_messages_show_the_names_of_the_program(program, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",)], name="r")
    nl.add_tuple_set([("a", "b")], name="s")

    with pytest.raises(exceptions.NeuroLangException) as error:
        nl.execute_datalog_program(program)

    out = format_error(error.value, program) + "\n"
    assert expected in out
    assert not any(leak in out for leak in ("fresh_", "S{", "λ"))


def test_arity_mismatch():
    exc = WrongArgumentsInPredicateError("wrong number of arguments")
    out = format_error(exc, "ans(x) :- R(x, y, z)")
    assert out.startswith("Arity mismatch")
    assert f"Tip: {WrongArgumentsInPredicateError.suggestion}" in out


def test_unbound_variables_tip_names_a_binding_atom():
    exc = exceptions.UnboundVariablesError(
        "reports_close", ("i1", "j1", "k1"),
        ("euclidean(i, j, k, i1, j1, k1) < 2.0",), "voxel(i1, j1, k1)",
    )
    out = format_error(exc, "reports_close(i, j, k, s) :- ...")
    assert out.startswith("Error — UnboundVariablesError")
    assert (
        "Error: In reports_close: the variables i1, j1, k1 appear only in "
        "`euclidean(i, j, k, i1, j1, k1) < 2.0`"
    ) in out
    assert "Tip: Add a predicate over i1, j1, k1 to the rule body, such as " \
        "voxel(i1, j1, k1)" in out
    assert "normal form" not in out


def test_unbound_variables_tip_without_example():
    exc = exceptions.UnboundVariablesError(None, ("m",), ("i < m",))
    out = format_error(exc)
    assert "Error: In a rule body: the variable m appears only in `i < m`" \
        in out
    assert "Tip: Add a predicate over m to the rule body" in out
    assert "equality" in out
    assert "normal form" not in out


def test_could_not_translate_conjunction_keeps_normal_form_tip():
    out = format_error(CouldNotTranslateConjunctionException("f(x)"))
    assert "Tip: Rewrite the formula in conjunctive or disjunctive normal " \
        "form" in out


def test_neurolang_exception_with_location():
    exc = ParserError("Parse failure", line=2, column=3)
    out = format_error(exc, "first\nsecond line")
    assert out.startswith("Error — ParserError")
    assert "    2 | second line\n      |   ^~~~" in out
    assert "Error: Parse failure" in out
    assert "Tip:" not in out


def test_non_neurolang_exception():
    out = format_error(ValueError("boom"))
    assert out == "Internal error — ValueError: boom"


# ── Colour ─────────────────────────────────────────────────────────────────


class _Terminal(io.StringIO):
    def isatty(self):
        return True


def test_color_only_on_terminals(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert use_color(_Terminal())
    assert not use_color(io.StringIO())
    monkeypatch.setenv("NO_COLOR", "1")
    assert not use_color(_Terminal())


@pytest.mark.parametrize(
    "stream_type, no_color, coloured",
    [
        (_Terminal, None, True),
        (_Terminal, "1", False),
        (io.StringIO, None, False),
    ],
)
def test_print_formatted_error_colour(
    monkeypatch, stream_type, no_color, coloured
):
    if no_color is None:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", no_color)
    stream = stream_type()
    print_formatted_error(NeuroLangException("boom"), file=stream)
    assert ("\033[" in stream.getvalue()) is coloured
    assert "boom" in stream.getvalue()


def test_print_formatted_error_defaults_to_stderr(capsys):
    print_formatted_error(NeuroLangException("boom"))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Error: boom" in captured.err
