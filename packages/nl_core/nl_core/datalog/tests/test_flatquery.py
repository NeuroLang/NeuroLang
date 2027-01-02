import operator

import pytest

from nl_expr.exceptions import RecursiveProgramError, UnsupportedProgramError
from nl_expr.expression_walker import ExpressionWalker
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    FALSE,
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Union,
)
from ..basic_representation import DatalogProgram
from .. import Fact
from ..expression_processing import (
    FlattenQueryInNonRecursiveUCQ,
    extract_logic_free_variables,
    extract_logic_predicates,
    flatten_query,
)


EQ = Constant(operator.eq)

P = Symbol("P")
R = Symbol("R")
Z = Symbol("Z")
Q = Symbol("Q")
S = Symbol("S")
x = Symbol("x")
y = Symbol("y")
z = Symbol("z")

a = Constant("a")
b = Constant("b")


class TestDatalogProgram(DatalogProgram, ExpressionWalker):
    pass


def test_flatten_extensional_predicate_query():
    result = flatten_query(P(x), TestDatalogProgram())
    assert result == Conjunction((P(x),))


def test_flatten_with_renaming():
    code = Union(
        (
            Implication(Z(x), P(x)),
            Implication(R(y), P(y)),
            Implication(Q(y), Conjunction((Z(y), R(x)))),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    result = flatten_query(Q(x), program)
    assert len(result.formulas) == 2
    assert P(x) in result.formulas
    assert any(
        pred.functor == P and pred.args[0] != x for pred in result.formulas
    )


def test_flatten_query_multiple_preds():
    query = Conjunction((P(x), Z(y)))
    result = flatten_query(query, TestDatalogProgram())
    assert len(result.formulas) == 2
    assert P(x) in result.formulas
    assert Z(y) in result.formulas


def test_existential():
    code = Union(
        (
            Implication(P(x), Conjunction((Z(x, y), Z(y, x)))),
            Implication(Q(x), Conjunction((P(x), P(y), R(z)))),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    query = Q(z)
    result = flatten_query(query, program)
    assert any(
        formula.functor == R and formula.args[0] != z
        for formula in result.formulas
    )
    assert any(
        formula.functor == Z
        and formula.args[0] == z
        and "fresh" in formula.args[1].name
        for formula in result.formulas
    )
    match = next(
        formula
        for formula in result.formulas
        if formula.functor == Z
        and "fresh" in formula.args[0].name
        and "fresh" in formula.args[1].name
    )
    expected = match.functor(*reversed(match.args))
    assert expected in result.formulas


def test_flatten_with_top_level_disjunction():
    code = Union(
        (
            Implication(R(x), Z(x)),
            Implication(R(y), P(y)),
            Implication(Q(x), R(x)),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    result = flatten_query(Q(x), program)
    assert isinstance(result, Conjunction)
    assert len(result.formulas) == 1
    result = result.formulas[0]
    assert isinstance(result, Disjunction)
    assert len(result.formulas) == 2
    assert P(x) in result.formulas
    assert Z(x) in result.formulas


def test_flatten_query_that_is_a_disjunction():
    """The disjunction in a query, as ``f(x) or g(x)`` through the Python
    API, is that of the rules of a predicate with each as a disjunct."""
    code = Union(
        (
            Implication(Q(x), P(x)),
            Implication(Q(y), Conjunction((Z(y), S(y)))),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    query = Disjunction((P(x), Conjunction((Z(x), S(x)))))
    result = flatten_query(query, TestDatalogProgram())
    assert isinstance(result, Conjunction)
    assert result == flatten_query(Q(x), program)


def test_flatten_with_2nd_level_disjunction():
    code = Union(
        (
            Implication(R(x), Z(x)),
            Implication(R(y), P(y)),
            Implication(Q(x, z), Conjunction((R(x), Z(z)))),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    result = flatten_query(Q(x, z), program)
    assert isinstance(result, Conjunction)
    assert len(result.formulas) == 2
    assert (
        isinstance(result.formulas[0], Disjunction)
        and set((P(x), Z(x))) == set(result.formulas[0].formulas)
    ) or (
        isinstance(result.formulas[1], Disjunction)
        and set((P(x), Z(x))) == set(result.formulas[1].formulas)
    )
    assert Z(z) == result.formulas[0] or Z(z) == result.formulas[1]


def test_flatten_recursive():
    code = Union(
        (
            Implication(R(x, y), Conjunction((Z(y), Z(x)))),
            Implication(R(x, y), Conjunction((Z(x), R(x, y)))),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    with pytest.raises(UnsupportedProgramError):
        flatten_query(R(x, y), program)


def refuse_to_walk(*args):
    raise AssertionError("The query was walked.")


def test_flatten_recursive_declines_before_walking(monkeypatch):
    code = Union(
        (
            Implication(R(x), Z(x)),
            Implication(R(x), Conjunction((P(x, y), R(y)))),
            Implication(Q(x), R(x)),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    monkeypatch.setattr(FlattenQueryInNonRecursiveUCQ, "walk", refuse_to_walk)
    with pytest.raises(RecursiveProgramError):
        flatten_query(Q(x), program)


def test_flatten_mutually_recursive_declines_before_walking(monkeypatch):
    code = Union(
        (
            Implication(R(x), Conjunction((P(x), Q(x)))),
            Implication(Q(x), Conjunction((P(x), R(x)))),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    monkeypatch.setattr(FlattenQueryInNonRecursiveUCQ, "walk", refuse_to_walk)
    with pytest.raises(RecursiveProgramError):
        flatten_query(R(x), program)


def test_flatten_query_not_reaching_the_recursive_predicate():
    code = Union(
        (
            Implication(R(x), Z(x)),
            Implication(R(x), Conjunction((P(x, y), R(y)))),
            Implication(Q(x), Z(x)),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    assert flatten_query(Q(x), program) == Conjunction((Z(x),))


def test_flatten_declines_the_recursive_predicates_which_are_not_opaque():
    code = Union(
        (
            Implication(R(x), Conjunction((P(x, y), R(y)))),
            Implication(Q(x), Conjunction((Z(x), Q(x), P(x, x)))),
            Implication(S(x), Conjunction((R(x), Q(x)))),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    assert flatten_query(R(x), program, {R}) == Conjunction((R(x),))
    with pytest.raises(RecursiveProgramError):
        flatten_query(S(x), program, {R})
    assert flatten_query(S(x), program, {R, Q}) == Conjunction((R(x), Q(x)))


def test_flatten_ignores_the_recursion_below_an_opaque_predicate():
    T = Symbol("T")
    code = Union(
        (
            Implication(T(x), Conjunction((P(x, y), T(y)))),
            Implication(R(x), T(x)),
            Implication(S(x), Conjunction((R(x), Z(x)))),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    assert flatten_query(S(x), program, {R}) == Conjunction((R(x), Z(x)))
    with pytest.raises(RecursiveProgramError, match="T"):
        flatten_query(S(x), program)


def test_flatten_non_recursive_views_deeper_than_the_walker_can_go(
    recursion_limit
):
    # the walker takes about three frames for each view
    views = [Symbol(f"V{i}") for i in range(recursion_limit // 2)]
    code = Union(
        (Implication(views[0](x), Z(x)),)
        + tuple(
            Implication(view(x), previous(x))
            for previous, view in zip(views, views[1:])
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    with pytest.raises(UnsupportedProgramError) as error:
        flatten_query(views[-1](x), program)
    assert not isinstance(error.value, RecursiveProgramError)


def test_incorrect_program():
    code = Union(
        (
            Implication(
                R(x), ExistentialPredicate(y, Conjunction((Z(y), Z(x))))
            ),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    assert flatten_query(R(x, y), program) == FALSE


def test_flatten_with_variable_equality():
    rule = Implication(R(x, y), Conjunction((Z(x), P(x, y), EQ(x, a))))
    program = TestDatalogProgram()
    program.walk(rule)
    flat = flatten_query(R(x, y), program)
    assert set(flat.formulas) == set(extract_logic_predicates(rule.antecedent))


def test_flatten_repeated_variable_in_rule():
    """
    Given a program with the rule `R(x, x) :- Q(x, x, z)` and a (single
    predicate) conjunctive query `R(x, y)`, we expect the resulting flattened
    query to be either `Q(y, y, _freshvar_), x = y` or `Q(x, x, _freshvar_), y
    = x`.

    """
    rule = Implication(R(x, x), Q(x, x, z))
    program = TestDatalogProgram()
    program.walk(rule)
    flat = flatten_query(R(x, y), program)
    assert len(flat.formulas) == 2
    assert (
        Constant(operator.eq)(x, y) in flat.formulas
        and any(
            (formula.functor == Q and formula.args[:2] == (y, y))
            for formula in flat.formulas
        )
    ) or (
        Constant(operator.eq)(y, x) in flat.formulas
        and any(
            (formula.functor == Q and formula.args[:2] == (x, x))
            for formula in flat.formulas
        )
    )


def test_flatten_not_unifiable_becomes_false():
    code = Union(
        (
            Implication(R(Constant(2), Constant(3)), Conjunction((Q(y, x),))),
            Implication(Z(x), Conjunction((R(x, x),))),
        )
    )
    program = TestDatalogProgram()
    program.walk(code)
    flat = flatten_query(Z(z), program)
    assert flat == FALSE


def test_flatten_query_double_vareq():
    code = Implication(P(x), Conjunction((R(x),)))
    program = TestDatalogProgram()
    program.walk(code)
    query = Conjunction((P(a), P(b)))
    flat = flatten_query(query, program)
    assert isinstance(flat, Conjunction)
    assert set(flat.formulas) == {R(a), R(b)}


def test_flatten_renames_apart_a_repeated_head_variable():
    # Q(y, y) :- P(y) queried as Q(x, y): the rule's y is not the query's.
    code = Union((Implication(Q(y, y), P(y)),))
    program = TestDatalogProgram()
    program.walk(code)
    result = flatten_query(Conjunction((Q(x, y), R(y))), program)
    assert R(y) in result.formulas
    assert P(x) in result.formulas or any(
        formula.functor == EQ and set(formula.args) == {x, y}
        for formula in result.formulas
    )
    assert not any(
        formula.functor == EQ and formula.args[0] == formula.args[1]
        for formula in result.formulas
    )


@pytest.mark.parametrize("comparison, satisfiable", [
    (EQ(x, a), True),
    (EQ(x, x), True),
    (EQ(a, x), True),
    (EQ(x, b), False),
    (Constant(operator.ne)(x, a), False),
    (Constant(operator.ne)(x, b), True),
])
def test_flatten_evaluates_comparisons_of_constants(comparison, satisfiable):
    """
    The constant of the query `R(a)` substituted for the head variable of
    `R(x) :- P(x, y), Q(y), comparison` turns `x = a` and `x = x` into
    `a = a`, true and dropped, and `x = b` into `a = b`, false.
    """
    program = TestDatalogProgram()
    program.walk(Implication(R(x), Conjunction((P(x, y), Q(y), comparison))))
    flat = flatten_query(R(a), program)
    if not satisfiable:
        assert flat == FALSE
    else:
        assert len(flat.formulas) == 2
        p_atom, = (f for f in flat.formulas if f.functor == P)
        assert p_atom.args[0] == a
        assert any(f.functor == Q for f in flat.formulas)


def test_flatten_binds_the_head_variable_to_the_query_constant():
    """
    The query `R(a)` of `R(x) :- P(x, y), Q(z, x, y)` is the body with `a`
    for `x`, in every atom: the selection of the constant is pushed into
    the body, ∃y (P(a, y) ∧ ∃z Q(z, a, y)), not applied to `R` computed
    for all `x`.
    """
    program = TestDatalogProgram()
    program.walk(Implication(R(x), Conjunction((P(x, y), Q(z, x, y)))))
    flat = flatten_query(R(a), program)
    assert len(flat.formulas) == 2
    assert all(a in formula.args for formula in flat.formulas)
    assert x not in extract_logic_free_variables(flat)


def test_flatten_evaluates_ground_deterministic_atoms():
    """An atom of constants of a deterministic relation is true, and
    dropped, or false, and the query with it."""
    program = TestDatalogProgram()
    program.walk(Fact(P(a)))
    assert flatten_query(Conjunction((P(a), R(x))), program) \
        == Conjunction((R(x),))
    assert flatten_query(Conjunction((P(b), R(x))), program) == FALSE
    assert flatten_query(Conjunction((P(x), R(x))), program) \
        == Conjunction((P(x), R(x)))


def test_each_use_of_a_rule_of_fresh_variables_has_its_own():
    """A rule that the frontend adds may have only fresh variables: two
    uses of it must not share the variable that its head does not have."""
    u, v = Symbol.fresh(), Symbol.fresh()
    program = TestDatalogProgram()
    program.walk(Implication(R(u), P(u, v)))
    flat = flatten_query(Conjunction((R(a), R(b))), program)
    first, second = flat.formulas
    assert first.args[1] != second.args[1]
