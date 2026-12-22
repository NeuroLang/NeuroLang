import operator
import typing

import pytest

from ...datalog.aggregation import (
    AggregationApplication,
    DatalogWithAggregationMixin,
    TranslateToLogicWithAggregation,
)
from ...datalog.basic_representation import DatalogProgram
from nl_expr.exceptions import ForbiddenExpressionError
from nl_expr.expression_walker import ExpressionWalker
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    FALSE,
    Conjunction,
    Disjunction,
    Implication,
    Union,
)
from nl_expr.type_system import Unknown
from nl_expr.utils.testing.logic import logic_exp_commutative_equal
from ..expression_processing import (
    CollapseConjunctiveAntecedents,
    RemoveDuplicatedAntecedentPredicates,
    TranslateToLogic,
    UnifyVariableEqualities,
    UnifyVariableEqualitiesMixin,
)

P = Symbol("P")
Q = Symbol("Q")
R = Symbol("R")
Z = Symbol("Z")
x = Symbol("x")
y = Symbol("y")
z = Symbol("z")
a = Constant("a")
b = Constant("b")
c = Constant("c")

EQ = Constant(operator.eq)
NE = Constant(operator.ne)


class DatalogWithVariableEqualityUnification(
    TranslateToLogic,
    CollapseConjunctiveAntecedents,
    UnifyVariableEqualitiesMixin,
    RemoveDuplicatedAntecedentPredicates,
    DatalogProgram,
    ExpressionWalker,
):
    pass


def test_one_conjunct():
    rule = Implication(R(x), Conjunction((P(x, y), EQ(y, a))))
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    assert R in program.intensional_database()
    expected = Union((Implication(R(x), P(x, a)),))
    result = program.intensional_database()[R]
    assert result == expected


def test_two_conjuncts():
    rule = Implication(R(x, y), Conjunction((P(x, y), EQ(y, a), Q(y, y))))
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    expected = Union((Implication(R(x, a), Conjunction((P(x, a), Q(a, a)))),))
    assert R in program.intensional_database()
    result = program.intensional_database()[R]
    assert logic_exp_commutative_equal(result, expected)


def test_single_equality_antecedent():
    rule = Implication(R(x), Conjunction((EQ(x, a),)))
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    assert R not in program.intensional_database()
    assert R in program.extensional_database()


def test_between_vars_equalities():
    rule = Implication(R(x, y), Conjunction((P(x, y), EQ(y, x), Q(y, y))))
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    assert R in program.intensional_database()
    expecteds = [
        Union((Implication(R(x, x), Conjunction((P(x, x), Q(x, x)))),)),
        Union((Implication(R(y, y), Conjunction((P(y, y), Q(y, y)))),)),
    ]
    result = program.intensional_database()[R]
    assert any(
        logic_exp_commutative_equal(result, expected) for expected in expecteds
    )


def test_multiple_between_vars_equalities():
    rule = Implication(
        R(x, y, z), Conjunction((P(z, x), EQ(y, z), EQ(y, x), Q(y, y)))
    )
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    expecteds = [
        Union((Implication(R(v, v, v), Conjunction((P(v, v), Q(v, v)))),))
        for v in (x, y, z)
    ]
    assert R in program.intensional_database()
    result = program.intensional_database()[R]
    assert any(
        logic_exp_commutative_equal(result, expected) for expected in expecteds
    )


def test_mix_between_var_eqs_var_to_const_eq():
    rule = Implication(
        R(x, y, z),
        Conjunction((P(z, x), EQ(y, z), EQ(y, a), Q(y, y), EQ(b, x))),
    )
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    expected = Union(
        (
            Implication(
                R(b, a, a),
                Conjunction((P(a, b), Q(a, a))),
            ),
        )
    )
    assert R in program.intensional_database()
    result = program.intensional_database()[R]
    assert logic_exp_commutative_equal(result, expected)


def test_collapsable_conjunction():
    rule = Implication(
        R(x, y),
        Conjunction(
            (
                Conjunction((P(z), Q(y, x), EQ(y, z))),
                Conjunction((Q(z, y), P(z), P(y), EQ(z, a))),
                Z(b),
                Z(z),
            )
        ),
    )
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    expected = Union(
        (
            Implication(
                R(x, a),
                Conjunction((P(a), Q(a, x), Q(a, a), Z(b), Z(a))),
            ),
        )
    )
    result = program.intensional_database()[R]
    assert logic_exp_commutative_equal(result, expected)


def test_extra_var_eq_const_eq():
    rule = Implication(
        Z(x, y),
        Conjunction((Q(x, y), EQ(z, y), EQ(y, a))),
    )
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    expected = Union((Implication(Z(x, a), Q(x, a)),))
    result = program.intensional_database()[Z]
    assert logic_exp_commutative_equal(result, expected)
    rule = Implication(
        Z(x, y, z),
        Conjunction((Q(x, y), EQ(z, y), EQ(y, a))),
    )
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    expected = Union((Implication(Z(x, a, a), Q(x, a)),))
    result = program.intensional_database()[Z]
    assert logic_exp_commutative_equal(result, expected)


class DatalogWithVariableEqualityUnificationAndAggregation(
    TranslateToLogicWithAggregation,
    UnifyVariableEqualitiesMixin,
    RemoveDuplicatedAntecedentPredicates,
    DatalogWithAggregationMixin,
    DatalogProgram,
    ExpressionWalker,
):
    def function_sum(
        self,
        x: typing.AbstractSet,
        y: typing.AbstractSet,
    ) -> Unknown:
        return sum(v + w for v, w in zip(x, y))


def test_aggregation_symb_to_symb_eq():
    rule = Implication(
        P(x, Constant(sum)(y)),
        Conjunction(
            (
                R(x, y, z),
                EQ(y, z),
            )
        ),
    )
    program = DatalogWithVariableEqualityUnificationAndAggregation()
    program.walk(rule)
    expected = Union(
        (
            Implication(
                P(x, AggregationApplication(Constant(sum), (y,))), R(x, y, y)
            ),
        )
    )
    result = program.intensional_database()[P]
    assert logic_exp_commutative_equal(result, expected)


def test_aggregation_symb_to_const_eq():
    rule = Implication(
        P(x, Constant(sum)(y)),
        Conjunction(
            (
                R(x, y, z),
                EQ(y, a),
            )
        ),
    )
    program = DatalogWithVariableEqualityUnificationAndAggregation()
    with pytest.raises(ForbiddenExpressionError):
        program.walk(rule)


def test_unify_vareq_builtin():
    some_builtin = Constant[typing.Callable[..., str]](
        lambda s: s + s,
        verify_type=False,
        auto_infer_type=False,
    )
    rule = Implication(
        P(x, y),
        Conjunction((Q(x), Q(y), EQ(x, y), EQ(y, some_builtin(x)))),
    )
    program = DatalogWithVariableEqualityUnification()
    program.walk(rule)
    expected = Union(
        (Implication(P(x, x), Conjunction((Q(x), EQ(x, some_builtin(x))))),)
    )
    result = program.intensional_database()[P]
    assert logic_exp_commutative_equal(result, expected)


def test_equalities_are_unified_in_each_disjunct():
    """
    An equality holds in its disjunct only: the body of a union is not
    rebuilt as the conjunction of its predicates.
    """
    first = Conjunction((P(x, y), EQ(y, a)))
    rule = Implication(R(x), Disjunction((first, Q(x))))
    result = UnifyVariableEqualities().walk(rule)
    expected_first = UnifyVariableEqualities().walk(
        Implication(R(x), first)
    ).antecedent
    assert result == Implication(
        R(x), Disjunction((expected_first, Q(x)))
    )
    assert expected_first == P(x, a)


def test_disjunct_whose_unification_changes_the_head_keeps_its_equality():
    """The head is that of every disjunct: a disjunct whose unification
    would replace a variable of it is left as it is."""
    first = Conjunction((P(x, y), EQ(x, y)))
    rule = Implication(R(y), Disjunction((first, Q(y))))
    result = UnifyVariableEqualities().walk(rule)
    assert result == rule


@pytest.mark.parametrize(
    "conditions, expected",
    [
        ((EQ(x, a), EQ(x, b)), FALSE),
        ((EQ(x, a), NE(x, b)), Q(a)),
        ((EQ(x, a), NE(x, a)), FALSE),
        ((EQ(x, y), EQ(y, x)), Q(x)),
    ],
)
def test_comparisons_of_constants_are_evaluated(conditions, expected):
    rule = Implication(R(z), Conjunction((Q(x),) + conditions))
    result = UnifyVariableEqualities().walk(rule)
    assert result.antecedent == expected


def test_false_disjunct_is_dropped_though_it_changes_the_head():
    contradiction = Conjunction((P(x), EQ(x, a), EQ(x, b)))
    rule = Implication(R(x), Disjunction((contradiction, Q(x))))
    result = UnifyVariableEqualities().walk(rule)
    assert result == Implication(R(x), Q(x))
