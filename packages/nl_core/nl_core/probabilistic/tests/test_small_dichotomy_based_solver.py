import typing

import pytest

from ...datalog.expression_processing import EQ
from nl_expr.exceptions import UnsupportedSolverError
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction, Implication, Union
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
