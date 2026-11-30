"""
The words of the standard syntax a relation cannot be named after: the
reserved words of the grammar, ``True`` and ``False`` among them, and the
functions and constants of the engine (``count``, ``log``...).
"""
import re

import pytest

from nl_core.datalog import Implication
from nl_expr.exceptions import ForbiddenExpressionError
from nl_expr.expressions import Symbol

from ...probabilistic_frontend import NeurolangPDL
from ..standard_syntax import compiled_grammar, parser

# Each word of a terminal of the grammar that could be an identifier, and
# whether it is reserved (it cannot name a relation) or contextual (a
# keyword only where the grammar expects it, a relation name elsewhere). A
# new terminal must be added here, so that a keyword that silently shadows
# a relation, as ``True`` did, fails this test.
TERMINAL_WORDS = {
    "AGGREGATE": "reserved",
    "COUNT": "contextual",
    "EXISTS": "reserved",
    "EXPECT": "reserved",
    "EXPECT_NORM": "reserved",
    "False": "reserved",
    "MARG": "reserved",
    "PROB": "reserved",
    "REL_RISK": "reserved",
    "RESAMPLE": "reserved",
    "SUCC": "reserved",
    "True": "reserved",
    "ans": "reserved",
    "exists": "reserved",
    "lambda": "reserved",
    "st": "reserved",
}

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ALTERNATIVES = re.compile(r"\(\?:(.*)\)")


def terminal_words():
    words = set()
    for terminal in compiled_grammar().terminals:
        pattern = terminal.pattern
        if pattern.type == "str":
            candidates = [pattern.value]
        else:
            match = _ALTERNATIVES.fullmatch(pattern.value)
            candidates = match.group(1).split("|") if match else []
        words |= {word for word in candidates if _WORD.fullmatch(word)}
    return words


def test_every_word_of_the_grammar_is_classified():
    assert terminal_words() == set(TERMINAL_WORDS)


@pytest.mark.parametrize("word, kind", sorted(TERMINAL_WORDS.items()))
def test_a_reserved_word_cannot_name_a_relation(word, kind):
    try:
        program = parser(f"{word}(x) :- a(x)")
        rule = program.formulas[0]
        names_a_relation = (
            isinstance(rule, Implication)
            and rule.consequent.functor == Symbol(word)
        )
    except Exception:
        names_a_relation = False
    assert names_a_relation == (kind == "contextual")


def solve(program, query="q"):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="a")
    nl.execute_datalog_program(program)
    solution = nl.solve_all()
    if query not in solution:
        return set()
    return set(solution[query].as_pandas_dataframe().itertuples(
        index=False, name=None
    ))


@pytest.mark.parametrize("program, expected", [
    ("q(x) :- a(x), True", {(1,), (2,)}),
    ("q(x) :- a(x), \N{UP TACK}", set()),
    ("q(x) :- a(x), False", set()),
    ("q(x) :- a(x), ~False", {(1,), (2,)}),
    ("q(x) :- a(x), ~True", set()),
    ("q :- True", {()}),
    ("q :- False", set()),
    ("q(x) :- a(x), (False | x == 1)", {(1,)}),
    # as values
    ("b(1, True)\nb(2, False)\nq(x) :- b(x, True)", {(1,)}),
    ("b(1, True)\nb(2, False)\nq(x) :- b(x, y), (y == False)", {(2,)}),
])
def test_true_and_false_are_truth_values(program, expected):
    assert solve(program) == expected


@pytest.mark.parametrize("truth, expected", [
    ("True", {(1, 0.3), (2, 0.6)}),
    ("~False", {(1, 0.3), (2, 0.6)}),
    ("False", set()),
])
def test_truth_values_in_a_probabilistic_body(truth, expected):
    # P(pa(x) ∧ ⊤) = P(pa(x)) and P(pa(x) ∧ ⊥) = 0 in every world
    program = f"0.3 :: pa(1)\n0.6 :: pa(2)\nq(x, PROB) :- pa(x), {truth}"
    result = {(x, round(p, 6)) for x, p in solve(program)}
    assert result == expected


@pytest.mark.parametrize("name", ["count", "sum", "max", "log"])
@pytest.mark.parametrize("program", [
    "{}(x) :- a(x)",
    "{}(1)",
    "0.5 :: {}(1)",
    "0.5 ^ {}(1)\n0.5 ^ {}(2)",
    "{}(x) :: 0.5 :- a(x)",
    "{}(x) ^ 0.5 :- a(x)",
    "0.3 :: pa(1)\n{}(x, PROB) :- pa(x)",
    "{}(x, PROB) :- a(x) // a(x)",
])
def test_a_function_of_the_engine_cannot_name_a_relation(name, program):
    with pytest.raises(
        ForbiddenExpressionError, match=f"`{name}` is a function of the engine"
    ):
        solve(program.format(name, name))


def test_a_truth_value_is_a_value_of_a_function():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="a")

    @nl.add_symbol
    def scaled(x: int, flag: bool) -> int:
        return 10 * x if flag else x

    result = nl.execute_datalog_program(
        "ans(x, z) :- a(x), (z == scaled(x, True))"
    )
    assert set(result.as_pandas_dataframe().itertuples(
        index=False, name=None
    )) == {(1, 10), (2, 20)}
