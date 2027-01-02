import operator
import typing

import numpy as np
import pytest

from ....datalog.basic_representation import DatalogProgram
from ....datalog.expressions import Fact
from ....datalog.negation import DatalogProgramNegationMixin
from nl_expr.exceptions import (
    ForbiddenDisjunctionError,
    ForbiddenExpressionError,
    ProtectedKeywordError,
)
from nl_expr.expression_walker import ExpressionWalker
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import TRUE, Conjunction, Implication, Negation, Union
from ...exceptions import (
    DistributionDoesNotSumToOneError,
    MalformedProbabilisticTupleError,
)
from ...expressions import (
    PROB,
    Condition,
    ProbabilisticChoice,
    ProbabilisticFact,
    ProbabilisticQuery,
)
from ..program import CPLogicMixin, CPLogicProgram

P = Symbol("P")
Q = Symbol("Q")
R = Symbol("R")
Z = Symbol("Z")
Y = Symbol("Y")
p = Symbol("p")
p_1 = Symbol("p_1")
p_2 = Symbol("p_2")
x = Symbol("x")
y = Symbol("y")
z = Symbol("z")
a = Constant("a")
b = Constant("b")
c = Constant("c")
bernoulli = Symbol("bernoulli")


def test_probfact():
    probfact = Implication(
        ProbabilisticFact(Constant[float](0.2), P(x)),
        Constant[bool](True),
    )
    assert probfact.consequent.probability == Constant[float](0.2)
    assert probfact.consequent.body == P(x)


def test_deterministic_program():
    code = Union(
        (Implication(Z(x), Conjunction((P(x), Q(x)))), Fact(Q(a)), Fact(P(a)))
    )
    cpl_program = CPLogicProgram()
    cpl_program.walk(code)
    assert cpl_program.extensional_database() == {
        Q: Constant(frozenset({(a,)})),
        P: Constant(frozenset({(a,)})),
    }
    assert cpl_program.intensional_database() == {
        Z: Union((Implication(Z(x), Conjunction((P(x), Q(x)))),))
    }


def test_cplogic_program():
    cpl = CPLogicProgram()
    code = Union(
        [
            Implication(
                ProbabilisticFact(Constant[float](0.5), P(x)),
                Constant[bool](True),
            ),
            Implication(Q(x), Conjunction((P(x), Z(x)))),
            Fact(Z(a)),
            Fact(Z(b)),
        ]
    )
    cpl.walk(code)
    assert cpl.extensional_database() == {
        Z: Constant(frozenset({Constant((a,)), Constant((b,))}))
    }
    assert cpl.intensional_database() == {
        Q: Union((Implication(Q(x), Conjunction((P(x), Z(x)))),))
    }
    assert cpl.probabilistic_facts() == {
        P: Union(
            [
                Implication(
                    ProbabilisticFact(Constant[float](0.5), P(x)),
                    Constant[bool](True),
                )
            ]
        )
    }


class CPLogicNegationProgram(
    CPLogicMixin,
    DatalogProgramNegationMixin,
    DatalogProgram,
    ExpressionWalker,
):
    pass


def test_negated_predicate_in_antecedent():
    cpl = CPLogicNegationProgram()
    rule_with_negation = Implication(Q(x), Conjunction((P(x), Negation(R(x)))))
    code = Union(
        (
            rule_with_negation,
            Implication(
                ProbabilisticFact(Constant[float](0.2), P(a)), TRUE
            ),
            Implication(
                ProbabilisticFact(Constant[float](0.7), R(a)), TRUE
            ),
        )
    )
    cpl.walk(code)
    assert rule_with_negation in cpl.intensional_database()[Q].formulas


def test_multiple_probfact_same_pred_symb():
    cpl = CPLogicProgram()
    code = Union(
        [
            Implication(
                ProbabilisticFact(Constant[float](0.5), P(a)),
                Constant[bool](True),
            ),
            Implication(
                ProbabilisticFact(Constant[float](0.2), P(b)),
                Constant[bool](True),
            ),
            Implication(Q(x), Conjunction((P(x), Z(x)))),
            Fact(Z(a)),
            Fact(Z(b)),
        ]
    )
    cpl.walk(code)
    assert cpl.extensional_database() == {
        Z: Constant(frozenset({Constant((a,)), Constant((b,))}))
    }
    assert cpl.intensional_database() == {
        Q: Union((Implication(Q(x), Conjunction((P(x), Z(x)))),))
    }
    assert len(cpl.probabilistic_facts()) == 1
    assert P in cpl.probabilistic_facts()
    probfacts = cpl.probabilistic_facts()[P]
    assert isinstance(probfacts, Constant[typing.AbstractSet])


def test_add_probfacts_from_tuple():
    cpl = CPLogicProgram()
    cpl.walk(Union(tuple()))
    cpl.add_probabilistic_facts_from_tuples(
        P, {(0.3, "hello", "gaston"), (0.7, "hello", "antonia")}
    )
    assert P in cpl.pfact_pred_symbs
    assert (
        Constant[float](0.7),
        Constant[str]("hello"),
        Constant[str]("antonia"),
    ) in cpl.symbol_table[P].value


@pytest.mark.parametrize("add", ["facts", "choice"])
@pytest.mark.parametrize("tuples", [list, iter])
def test_add_no_probabilistic_tuples(add, tuples):
    cpl = CPLogicProgram()
    getattr(cpl, f"add_probabilistic_{add}_from_tuples")(P, tuples([]))
    assert cpl.symbol_table[P].value.is_empty()
    assert cpl.predicate_terms(P) == ()


def test_add_probfacts_from_tuple_no_probability():
    cpl = CPLogicProgram()
    cpl.walk(Union(tuple()))
    with pytest.raises(MalformedProbabilisticTupleError):
        cpl.add_probabilistic_facts_from_tuples(
            P, {("hello", "gaston"), ("hello", "antonia")}
        )


@pytest.mark.parametrize(
    "probability", [1, np.int64(1), np.int32(1), np.float64(1), np.float32(1)]
)
def test_add_probabilistic_tuples_of_any_real_number(probability):
    cpl = CPLogicProgram()
    cpl.add_probabilistic_facts_from_tuples(P, [(probability, "a")])
    cpl.add_probabilistic_choice_from_tuples(Q, [(probability, "a")])
    for pred_symb in (P, Q):
        rows = list(cpl.symbol_table[pred_symb].value.unwrap())
        assert rows == [(1., "a")]


def test_add_probfacts_whose_first_probability_is_an_integer():
    cpl = CPLogicProgram()
    cpl.add_probabilistic_facts_from_tuples(P, [(1, "a"), (0.5, "b")])
    assert set(cpl.symbol_table[P].value.unwrap()) == {(1., "a"), (0.5, "b")}


def test_a_boolean_is_not_a_probability():
    with pytest.raises(MalformedProbabilisticTupleError):
        CPLogicProgram().add_probabilistic_facts_from_tuples(P, [(True, "a")])


def test_add_probchoice_from_tuple():
    probchoice_as_tuples_iterable = {
        (0.5, "a", "a"),
        (0.2, "a", "b"),
        (0.3, "b", "b"),
    }
    cpl = CPLogicProgram()
    cpl.add_probabilistic_choice_from_tuples(P, probchoice_as_tuples_iterable)
    assert P in cpl.symbol_table
    assert (
        Constant[float](0.2),
        Constant[str]("a"),
        Constant[str]("b"),
    ) in cpl.symbol_table[P].value


def test_add_probchoice_from_tuple_no_probability():
    cpl = CPLogicProgram()
    with pytest.raises(MalformedProbabilisticTupleError):
        cpl.add_probabilistic_choice_from_tuples(P, {("a", "b"), ("b", "b")})


def test_add_probchoice_from_tuple_twice_same_pred_symb():
    probchoice_as_tuples_iterable = {(1.0, "a", "a")}
    cpl = CPLogicProgram()
    cpl.add_probabilistic_choice_from_tuples(P, probchoice_as_tuples_iterable)
    with pytest.raises(ForbiddenDisjunctionError):
        cpl.add_probabilistic_choice_from_tuples(
            P, probchoice_as_tuples_iterable
        )


def test_add_probchoice_does_not_sum_to_one():
    probchoice_as_tuples_iterable = {
        (0.5, "a", "a"),
        (0.2, "a", "b"),
        (0.1, "b", "b"),
    }
    cpl = CPLogicProgram()
    with pytest.raises(DistributionDoesNotSumToOneError):
        cpl.add_probabilistic_choice_from_tuples(
            P, probchoice_as_tuples_iterable
        )


def _choice_facts(*facts):
    return Union(tuple(
        Implication(ProbabilisticChoice(Constant(p), P(Constant(v))), TRUE)
        for p, v in facts
    ))


def test_choice_facts_of_a_predicate_are_one_choice():
    cpl = CPLogicProgram()
    cpl.walk(_choice_facts((0.2, "a"), (0.3, "b"), (0.5, "c")))
    assert cpl.pchoice_pred_symbs == {P}
    expected = CPLogicProgram()
    expected.add_probabilistic_choice_from_tuples(
        P, {(0.2, "a"), (0.3, "b"), (0.5, "c")}
    )
    assert cpl.symbol_table[P].value == expected.symbol_table[P].value


def test_choice_facts_do_not_sum_to_one():
    with pytest.raises(DistributionDoesNotSumToOneError):
        CPLogicProgram().walk(_choice_facts((0.2, "a"), (0.3, "b")))


def test_choice_facts_and_a_choice_rule_of_one_predicate():
    rule = Implication(ProbabilisticChoice(Constant(0.5), P(x)), Q(x))
    cpl = CPLogicProgram()
    cpl.walk(_choice_facts((0.4, "a"), (0.6, "b")))
    with pytest.raises(ForbiddenDisjunctionError):
        cpl.walk(rule)
    cpl = CPLogicProgram()
    cpl.walk(rule)
    with pytest.raises(ForbiddenDisjunctionError):
        cpl.walk(_choice_facts((0.4, "a"), (0.6, "b")))


def test_choice_facts_defined_twice():
    cpl = CPLogicProgram()
    cpl.walk(_choice_facts((0.4, "a"), (0.6, "b")))
    with pytest.raises(ForbiddenDisjunctionError):
        cpl.walk(_choice_facts((0.4, "a"), (0.6, "b")))


def _probabilistic_facts(*facts):
    return Union(tuple(
        Implication(ProbabilisticFact(Constant(p), P(Constant(v))), TRUE)
        for p, v in facts
    ))


@pytest.mark.parametrize("define", [
    lambda cpl: cpl.add_probabilistic_facts_from_tuples(P, [(0.5, "a")]),
    lambda cpl: cpl.walk(_probabilistic_facts((0.5, "a"), (0.2, "b"))),
    lambda cpl: cpl.walk(_choice_facts((0.4, "a"), (0.6, "b"))),
    lambda cpl: cpl.add_extensional_predicate_from_tuples(P, [("a",)]),
])
@pytest.mark.parametrize("facts", [
    [(0.4, "c")], [(0.4, "c"), (0.3, "d")],
])
@pytest.mark.parametrize("scoped", [False, True])
def test_probabilistic_facts_of_a_predicate_with_a_relation(
    define, facts, scoped
):
    cpl = CPLogicProgram()
    define(cpl)
    relation = cpl.symbol_table[P]
    if scoped:
        cpl.push_scope()
    with pytest.raises(ForbiddenDisjunctionError, match="from sets and from"):
        cpl.walk(_probabilistic_facts(*facts))
    assert cpl.symbol_table[P] is relation


@pytest.mark.parametrize("n_facts", [1, 2])
def test_refused_probabilistic_facts_write_no_other_predicate(n_facts):
    cpl = CPLogicProgram()
    cpl.add_probabilistic_facts_from_tuples(P, [(0.5, "a")])
    facts = _probabilistic_facts((0.4, "c"), (0.3, "d")).formulas[:n_facts]
    others = tuple(
        Implication(ProbabilisticFact(
            f.consequent.probability, Q(*f.consequent.body.args)
        ), TRUE) for f in facts
    )
    with pytest.raises(ForbiddenDisjunctionError):
        cpl.walk(Union(others + facts))
    assert Q not in cpl.symbol_table


def test_probabilistic_facts_add_to_the_one_written_before():
    cpl = CPLogicProgram()
    cpl.walk(_probabilistic_facts((0.5, "a")))
    cpl.walk(_probabilistic_facts((0.4, "b"), (0.3, "c")))
    assert cpl.symbol_table[P].value == {(0.5, "a"), (0.4, "b"), (0.3, "c")}


def test_within_language_succ_query():
    rule = Implication(
        P(x, y, ProbabilisticQuery(PROB, (x, y))), Conjunction((Q(x), Z(y, z)))
    )
    cpl = CPLogicProgram()
    cpl.walk(rule)
    assert P in cpl.intensional_database()


def test_prob_protected_keyword():
    cpl = CPLogicProgram()
    with pytest.raises(ProtectedKeywordError):
        cpl.walk(Implication(PROB(x), Z(x)))


def test_within_language_succ_query_no_disjunction():
    q1 = Implication(
        P(x, ProbabilisticQuery(PROB, (x,))), Conjunction((Z(x), Q(x)))
    )
    q2 = Implication(
        P(x, ProbabilisticQuery(PROB, (x,))), Conjunction((Z(x), Y(y)))
    )
    cpl = CPLogicProgram()
    cpl.walk(q1)
    with pytest.raises(ForbiddenDisjunctionError):
        cpl.walk(q2)


@pytest.mark.parametrize("prob_first", [True, False])
def test_within_language_succ_query_is_the_only_rule(prob_first):
    rules = [
        Implication(
            P(x, ProbabilisticQuery(PROB, (x,))), Conjunction((Z(x), Q(x)))
        ),
        Implication(P(x, y), Conjunction((Z(x), Y(y)))),
    ]
    cpl = CPLogicProgram()
    first, second = rules if prob_first else reversed(rules)
    cpl.walk(first)
    with pytest.raises(ForbiddenDisjunctionError):
        cpl.walk(second)


def test_within_language_succ_query_invalid():
    q = Implication(
        P(x, y, ProbabilisticQuery(PROB, (x,))), Conjunction((Z(x), Q(y)))
    )
    cpl = CPLogicProgram()
    with pytest.raises(ForbiddenExpressionError):
        cpl.walk(q)
    q = Implication(
        P(x, ProbabilisticQuery(PROB, (x, y))), Conjunction((Z(x), Q(y)))
    )
    cpl = CPLogicProgram()
    with pytest.raises(ForbiddenExpressionError):
        cpl.walk(q)
    q = Implication(
        P(x, ProbabilisticQuery(PROB, (a, x))), Conjunction((Z(x), Q(y)))
    )
    cpl = CPLogicProgram()
    with pytest.raises(ForbiddenExpressionError):
        cpl.walk(q)


def test_wlq_marg_conditioned_conditioning_shared_var():
    """
    MARG task: Prob[ P(x) | Z(x) ] where variable x is shared by the
    conditioned predicate P(x) and by the conditioning predicate Z(x)
    """
    wlq = Implication(
        Q(x, ProbabilisticQuery(PROB, (x,))), Condition(P(x), Z(x))
    )
    cpl = CPLogicProgram()
    cpl.walk(wlq)
    assert Q in cpl.within_language_prob_queries()


def test_wlq_marg_conditioning_empty_conjunction():
    wlq = Implication(
        Q(x, ProbabilisticQuery(PROB, (x,))),
        Condition(P(x), Conjunction(tuple())),
    )
    cpl = CPLogicProgram()
    cpl.walk(wlq)
    assert Q in cpl.within_language_prob_queries()


def test_wlq_marg_conjunctive_conditioning():
    wlq = Implication(
        Q(x, y, ProbabilisticQuery(PROB, (x, y))),
        Condition(P(x), Conjunction((R(x), Q(y)))),
    )
    cpl = CPLogicProgram()
    cpl.walk(wlq)
    assert Q in cpl.within_language_prob_queries()
