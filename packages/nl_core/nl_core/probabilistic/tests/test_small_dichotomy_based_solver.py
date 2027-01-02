import typing

import pytest

from ...datalog.expression_processing import EQ
from nl_expr.exceptions import UnsupportedSolverError
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction, Implication, Negation, Union
from ..cplogic.program import CPLogicProgram
from ..small_dichotomy_theorem_based_solver import (
    is_hierarchical_without_self_joins,
    solve_succ_query,
)

Q = Symbol("Q")
R = Symbol("R")
S = Symbol("S")
T = Symbol("T")
w = Symbol("w")
x = Symbol("x")
y = Symbol("y")
z = Symbol("z")


def test_hierarchical_without_self_joins():
    q1 = Conjunction((Q(x), R(y), T(x)))
    q2 = Conjunction((Q(x),))
    q3 = Conjunction((Q(x), R(x, y)))
    q4 = Conjunction((Q(x), R(x, y, z), T(x, y)))

    assert is_hierarchical_without_self_joins(q1)
    assert is_hierarchical_without_self_joins(q2)
    assert is_hierarchical_without_self_joins(q3)
    assert is_hierarchical_without_self_joins(q4)


def test_not_hierarchical_without_self_joins():
    q1 = Conjunction((Q(x), T(x, y), R(y)))
    q2 = Conjunction((Q(x), Q(y), T(x, y)))

    assert not is_hierarchical_without_self_joins(q1)
    assert not is_hierarchical_without_self_joins(q2)


def test_hierarchical_despite_multiple_equalities():
    q = Conjunction((Q(x), R(y), EQ(y, z), EQ(x, w)))
    assert is_hierarchical_without_self_joins(q)


def test_non_hierarchical_builtin():
    some_builtin = Constant[typing.Callable[[typing.Any, typing.Any], bool]](
        "some_builtin",
        verify_type=False,
        auto_infer_type=False,
    )
    q = Conjunction((Q(x), R(y), some_builtin(y, z), some_builtin(x, w)))
    assert not is_hierarchical_without_self_joins(q)


def test_union_too_large_once_shattered_is_declined(limit):
    """
    Shattering expands each atom of `R` into one disjunct per part.

    The parts are those the constants of the query partition `R` into.
    """
    # Only an expansion no larger than the query is then accepted.
    limit("max_expansion_terms", 0)
    constants = (Constant("a"), Constant("b"))
    program = CPLogicProgram()
    program.add_probabilistic_facts_from_tuples(
        R, {(0.5, c.value) for c in constants}
    )
    product = (R(x), R(y), R(z))
    program.walk(Union(tuple(
        Implication(Q(x, y, z), Conjunction(product + (R(c),)))
        for c in constants
    )))
    with pytest.raises(UnsupportedSolverError, match="normal form"):
        solve_succ_query(Implication(S(x, y, z), Q(x, y, z)), program)


@pytest.mark.parametrize("add_relation, raises", [
    (CPLogicProgram.add_probabilistic_facts_from_tuples, True),
    (CPLogicProgram.add_probabilistic_choice_from_tuples, False),
])
def test_negated_rule_with_a_negation_projects_disjoint_events(
    add_relation, raises
):
    """¬v(1) with v(x) ← d(x) ∧ ¬n(x), n(x) ← d(x) ∧ q(z) is ∃z q(z): the
    sum over z is right for the labels of a choice, not for facts."""
    cpl = CPLogicProgram()
    add_relation(cpl, Q, [(0.5, 1), (0.5, 2)])
    cpl.add_extensional_predicate_from_tuples(S, [(1,)])
    cpl.walk(Union((
        Implication(T(x), Conjunction((S(x), Q(z)))),
        Implication(R(x), Conjunction((S(x), Negation(T(x))))),
    )))
    query = Implication(Symbol("ans")(), Negation(R(Constant(1))))
    if raises:
        with pytest.raises(UnsupportedSolverError):
            solve_succ_query(query, cpl)
    else:
        result = solve_succ_query(query, cpl)
        assert result.relation.value.as_pandas_dataframe().iloc[0, 0] == (
            pytest.approx(1.0)
        )
