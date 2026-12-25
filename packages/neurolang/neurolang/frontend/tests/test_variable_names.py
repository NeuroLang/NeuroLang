"""
A variable may have the name of a predicate, as ``b`` in ``exists(b; b(b))``:
the answers are those of the same program with another name for it.
"""
import pytest

from ...frontend import NeurolangPDL

DETERMINISTIC = "b(x) :- r(x).\n"
PROBABILISTIC = "b(x) :- q(x).\n"


def _solve(program):
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="r")
    nl.add_tuple_set([("a", "b"), ("b", "c"), ("c", "c")], name="e")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.4, "b")], name="q"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a", "b"), (0.3, "b", "c"), (0.2, "a", "c")], name="pe"
    )
    nl.add_probabilistic_choice_from_tuples(
        [(0.3, "a"), (0.7, "c")], name="ch"
    )
    return sorted(
        tuple(
            round(float(v), 8) if isinstance(v, float) else v for v in row
        )
        for row in nl.execute_datalog_program(program)
    )


@pytest.mark.parametrize("program", [
    PROBABILISTIC + "ans(p) :- PROB[exists({v}; b({v}))] = p.",
    DETERMINISTIC + "ans(p) :- PROB[exists({v}; b({v}))] = p.",
    DETERMINISTIC + "ans(c) :- e(c, d), exists({v}; b({v})).",
    PROBABILISTIC + "ans(x, PROB) :- r(x), ~exists({v}; b({v})).",
    DETERMINISTIC + "ans(count({v})) :- b({v}).",
    PROBABILISTIC + "s() :- b({v}).\nans(x, PROB) :- q(x) // s().",
    PROBABILISTIC + "ans(n) :- PROB[COUNT({v}) >= 2 // b({v})] = n.",
    DETERMINISTIC + "ans(x) :- e(x, z), exists({v}; b({v}), ({v} == z)).",
])
def test_a_variable_named_like_a_predicate(program):
    expected = _solve(program.format(v="y"))

    assert expected
    assert _solve(program.format(v="b")) == expected


@pytest.mark.parametrize("program, variable, other", [
    ("ans(x, {v}, PROB) :- pe(x, {v}), exists(z; ch(z), pe(x, z)).",
     "pe", "y"),
    ("ans(p) :- PROB[pe(s, {v}), pe({v}, b)] = p.", "r", "y"),
    ("ans(p) :- PROB[ch({v}), (q({v}), e(x, {v}) | pe(x, 'b'))] = p.",
     "ch", "y"),
])
def test_a_variable_named_like_a_predicate_of_the_query(
    program, variable, other
):
    expected = _solve(program.format(v=other))

    assert expected
    assert _solve(program.format(v=variable)) == expected
