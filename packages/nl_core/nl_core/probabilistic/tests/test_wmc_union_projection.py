"""Tests of the union of the rules of a query in weighted model counting."""

import pytest

from nl_expr.expressions import Symbol
from nl_expr.logic import (
    Conjunction, Disjunction, ExistentialPredicate, Implication, Union
)
from ...relational_algebra import str2columnstr_constant

pytest.importorskip("pysdd")

from ..cplogic import testing  # noqa: E402
from ..cplogic.program import CPLogicProgram  # noqa: E402
from ..weighted_model_counting import _project_disjuncts  # noqa: E402
from ..weighted_model_counting import solve_succ_query  # noqa: E402


def test_project_disjuncts_keeps_the_columns_of_the_union():
    """Each disjunct is quantified on the variables it alone has, those
    of the query and of the other conjuncts kept."""
    M, D = Symbol("M"), Symbol("D")
    t, s, s2, u = (Symbol(n) for n in ("t", "s", "s2", "u"))
    union = Disjunction((
        Conjunction((M(s, t),)), Conjunction((M(s, u), M(s2, t))),
    ))
    projected = _project_disjuncts(
        Conjunction((union, D(u))), (str2columnstr_constant("t"),)
    )
    first, second = projected.formulas[0].formulas
    assert first == ExistentialPredicate(s, Conjunction((M(s, t),)))
    quantified = set()
    while isinstance(second, ExistentialPredicate):
        quantified.add(second.head)
        second = second.body
    assert quantified == {s, s2}
    assert projected.formulas[1] == D(u)
    alone = _project_disjuncts(union, (str2columnstr_constant("t"),))
    assert isinstance(alone, Disjunction)


def test_nested_union_of_rules_has_the_same_columns():
    """``V`` is a union nested in the conjunction of ``Z``, whose own
    union gets the variables each of its rules alone has quantified."""
    S, T, U, V, Z = (Symbol(n) for n in "STUVZ")
    ans = Symbol("ans")
    x, y = Symbol("x"), Symbol("y")
    program = CPLogicProgram()
    for symbol, tuples in (
        (S, {(0.31, "a", "b")}), (T, {(0.42, "b")}), (U, {(0.48, "a")})
    ):
        program.add_probabilistic_facts_from_tuples(symbol, tuples)
    program.walk(Union((
        Implication(Z(), Conjunction((S(x, y), V(x)))),
        Implication(Z(), Conjunction((S(x, y), T(y)))),
        Implication(V(x), U(x)),
        Implication(V(x), Conjunction((S(x, y), T(y)))),
    )))
    result = solve_succ_query(Implication(ans(), Z()), program)
    expected = testing.make_prov_set([(0.216504,)], ("_p_",))
    assert testing.eq_prov_relations(result, expected)
