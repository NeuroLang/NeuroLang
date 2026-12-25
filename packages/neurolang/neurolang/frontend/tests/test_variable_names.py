"""
A rule cannot use one name for both a predicate and a variable, as ``b`` in
``exists(b; b(b))``: it is confusing.
"""
import pytest

from nl_expr.exceptions import ForbiddenExpressionError

from ...frontend import NeurolangPDL

RULE = "b(x) :- r(x).\n"


def _engine():
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",)], name="r")
    nl.add_probabilistic_facts_from_tuples([(0.5, "a")], name="q")
    nl.add_probabilistic_choice_from_tuples(
        [(0.3, "a"), (0.7, "b")], name="ch"
    )
    return nl


@pytest.mark.parametrize("program, name", [
    (RULE + "ans(x) :- r(x), exists(b; b(b)).", "b"),
    (RULE + "ans(x) :- r(x), b(b).", "b"),
    (RULE + "ans(b) :- b(b).", "b"),
    (RULE + "ans(count(b)) :- b(b).", "b"),
    (RULE + "ans(x) :- b(x), r(y), (y == b).", "b"),
    ("ans(x) :- r(x), ~exists(r; q(r)).", "r"),
    ("ans(p) :- PROB[q(q)] = p.", "q"),
    ("ans(ch, PROB) :- ch(ch).", "ch"),
    ("ans(x) :- r(x), PROB[q(x)] = r.", "r"),
    ("v(s) :- s(s).", "s"),
    ("v(y) :- r(y), r(t), t(y).", "t"),
    ("ans(x, PROB) :- i(x), ~pe(x, i).", "i"),
])
def test_a_rule_using_one_name_for_both_is_refused(program, name):
    nl = _engine()

    with pytest.raises(
        ForbiddenExpressionError, match=f"rename the variable {name}"
    ):
        nl.execute_datalog_program(program)


@pytest.mark.parametrize("program", [
    RULE + "ans(x) :- r(x), exists(b; r(b)).",
    RULE + "ans(b) :- r(b).",
    "ans(q) :- r(q).",
])
def test_a_name_of_a_predicate_of_another_rule_is_a_variable(program):
    nl = _engine()

    res = nl.execute_datalog_program(program)

    assert set(res) == {("a",), ("b",)}
