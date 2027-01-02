import typing

import numpy
import pytest

from ....datalog import Fact
from nl_expr.exceptions import ForbiddenDisjunctionError
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction, Implication, Union
from ....utils.relational_algebra_set import NamedRelationalAlgebraFrozenSet
from ...expression_processing import add_to_union, is_probabilistic_fact
from ...expressions import (
    Grounding,
    ProbabilisticChoiceGrounding,
    ProbabilisticFact,
)
from ..grounding import (
    get_grounding_pred_symb,
    get_query_reachable_predicates,
    ground_cplogic_program,
    ground_cplogic_program_for_query,
)
from ..program import CPLogicProgram

P = Symbol("P")
Q = Symbol("Q")
R = Symbol("R")
Z = Symbol("Z")
W = Symbol("W")
Y = Symbol("Y")
V = Symbol("V")
x = Symbol("x")
y = Symbol("y")
p = Symbol("p")
a = Constant("a")
b = Constant("b")
c = Constant("c")


def test_cplogic_grounding():
    pfact1 = Implication(ProbabilisticFact(p, P(a)), Constant[bool](True))
    pfact2 = Implication(ProbabilisticFact(p, P(b)), Constant[bool](True))
    rule = Implication(Z(x), Conjunction([P(x), Q(x)]))
    code = Union((pfact1, pfact2, rule, Fact(Q(a)), Fact(Q(b))))
    cpl_program = CPLogicProgram()
    cpl_program.walk(code)
    grounded = ground_cplogic_program(cpl_program)
    matching_groundings = [
        grounding
        for grounding in grounded.expressions
        if is_probabilistic_fact(grounding.expression)
        and grounding.expression.consequent.body.functor == P
    ]
    assert len(matching_groundings) == 1
    expected = Grounding(
        rule,
        Constant[typing.AbstractSet](
            NamedRelationalAlgebraFrozenSet(iterable=["a", "b"], columns=["x"])
        ),
    )
    assert expected in grounded.expressions

    code = Union((Fact(P(a, b)), Fact(P(b, b)), Fact(Q(a)), Fact(Q(b))))
    cpl_program = CPLogicProgram()
    cpl_program.walk(code)
    grounded = ground_cplogic_program(cpl_program)
    assert len(grounded.expressions) == 2
    for grounding in grounded.expressions:
        if grounding.expression.consequent.functor == P:
            assert numpy.all(
                numpy.vstack(list(grounding.relation.value.itervalues()))
                == numpy.vstack(
                    [
                        numpy.array(["a", "b"], dtype=str),
                        numpy.array(["b", "b"], dtype=str),
                    ]
                )
            )
        elif grounding.expression.consequent.functor == Q:
            assert numpy.all(
                numpy.array(
                    [tuple(nt) for nt in grounding.relation.value.itervalues()]
                )
                == numpy.array([["a"], ["b"]], dtype=str)
            )


def test_cplogic_grounding_general():
    pfacts = Union(
        tuple(
            Implication(
                ProbabilisticFact(prob, P(const)), Constant[bool](True)
            )
            for (prob, const) in {
                (Constant[float](0.2), a),
                (Constant[float](0.6), b),
            }
        )
    )
    facts = (Fact(Q(a)),)
    rule = Implication(Z(x), Conjunction((P(x), Q(x))))
    code = add_to_union(pfacts, (rule,))
    code = add_to_union(pfacts, facts)
    cpl_program = CPLogicProgram()
    cpl_program.walk(code)
    grounded = ground_cplogic_program(cpl_program)
    pfact_grounding = next(
        grounding
        for grounding in grounded.expressions
        if isinstance(grounding.expression, Implication)
        and isinstance(grounding.expression.consequent, ProbabilisticFact)
        and grounding.expression.consequent.body.functor == P
    )
    assert set(pfact_grounding.relation.value) == {(0.2, "a"), (0.6, "b")}


def test_cplogic_grounding_with_pchoice():
    probchoice_set = {(0.5, "a"), (0.25, "b"), (0.25, "c")}
    code = Union(tuple())
    cpl_program = CPLogicProgram()
    cpl_program.walk(code)
    cpl_program.add_probabilistic_choice_from_tuples(P, probchoice_set)
    grounded = ground_cplogic_program(cpl_program)
    assert isinstance(grounded.expressions[0], ProbabilisticChoiceGrounding)


def test_forbidden_disjunction():
    rule_a = Implication(P(x), Q(x))
    rule_b = Implication(P(y), Z(y))
    code = Union((rule_a, rule_b))
    cpl = CPLogicProgram()
    pfact_sets = {
        Q: {(1.0, "a"), (0.5, "b")},
        Z: {(0.2, "z")},
    }
    for pred_symb, pfact_set in pfact_sets.items():
        cpl.add_probabilistic_facts_from_tuples(pred_symb, pfact_set)
    cpl.walk(code)
    with pytest.raises(ForbiddenDisjunctionError):
        ground_cplogic_program(cpl)


def _groundings_by_pred_symb(grounded):
    return {
        get_grounding_pred_symb(grounding.expression): (
            type(grounding),
            set(grounding.relation.value.to_unnamed()),
        )
        for grounding in grounded.expressions
    }


def _build_program_with_unreachable_rules():
    """
    Build a program with rules unrelated to the query ``Z``.

    ``Z`` depends on ``Y``, ``Q``, ``R`` and ``V``, while ``W`` and ``P``
    are unrelated to it.

    """
    cpl_program = CPLogicProgram()
    cpl_program.add_probabilistic_facts_from_tuples(
        Q, {(1.0, "a"), (0.5, "b")}
    )
    cpl_program.add_probabilistic_facts_from_tuples(
        P, {(0.8, "a"), (0.2, "c")}
    )
    cpl_program.add_probabilistic_choice_from_tuples(
        R, {(0.3, "a"), (0.7, "b")}
    )
    cpl_program.add_extensional_predicate_from_tuples(V, {("a",), ("b",)})
    code = Union((
        Implication(Z(x), Conjunction((Y(x), V(x)))),
        Implication(Y(x), Conjunction((Q(x), R(x)))),
        Implication(W(x), Conjunction((P(x), Q(x)))),
    ))
    cpl_program.walk(code)
    return cpl_program


def test_ground_cplogic_program_for_query_restricts_to_reachable():
    """Grounding with a query predicate should skip unreachable predicates."""
    cpl_program = _build_program_with_unreachable_rules()

    full = _groundings_by_pred_symb(ground_cplogic_program(cpl_program))
    assert set(full) == {Z, Y, W, P, Q, R, V}

    restricted = _groundings_by_pred_symb(
        ground_cplogic_program_for_query(cpl_program, Z(x))
    )
    assert set(restricted) == {Z, Y, Q, R, V}
    for pred_symb, grounding in restricted.items():
        assert grounding == full[pred_symb]


def test_query_reachable_predicates():
    cpl_program = _build_program_with_unreachable_rules()
    assert get_query_reachable_predicates(cpl_program, Z(x)) == {
        Z, Y, Q, R, V
    }
    assert get_query_reachable_predicates(cpl_program, W(x)) == {W, P, Q}
    assert get_query_reachable_predicates(cpl_program, P(x)) == {P}
    assert get_query_reachable_predicates(cpl_program, V(x)) == {V}


def test_ground_cplogic_program_for_query_on_probabilistic_fact():
    cpl_program = _build_program_with_unreachable_rules()
    full = _groundings_by_pred_symb(ground_cplogic_program(cpl_program))
    restricted = _groundings_by_pred_symb(
        ground_cplogic_program_for_query(cpl_program, P(x))
    )
    assert restricted == {P: full[P]}
