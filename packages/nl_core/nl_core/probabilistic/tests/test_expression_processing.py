import typing

import pytest

from ...datalog.expressions import Fact
from ...datalog.magic_sets import probabilistic_symbols
from ...datalog.wrapped_collections import (
    WrappedNamedRelationalAlgebraFrozenSetMixin,
    WrappedRelationalAlgebraSetMixin,
)
from nl_expr.exceptions import UnexpectedExpressionError
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    FALSE,
    TRUE,
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
    Union
)
from ...utils.relational_algebra_set import pandas as pandas_ras
from ..cplogic.program import CPLogicProgram
from ..exceptions import DistributionDoesNotSumToOneError
from ..expression_processing import (
    MergeRulesOfConstants,
    NegatedChoicesAsOtherTuples,
    UnifyChoicesInNegations,
    add_to_union,
    check_probabilistic_choice_set_probabilities_sum_to_one,
    get_probchoice_variable_equalities,
    group_preds_by_functor,
    is_probabilistic_predicate_symbol,
    lift_optimization_for_choice_predicates,
)
from ..expressions import PROB, ProbabilisticFact, ProbabilisticQuery

P = Symbol("P")
Q = Symbol("Q")
x = Symbol("x")
y = Symbol("y")
z = Symbol("z")
a = Constant("a")
b = Constant("b")


def test_concatenate_to_union():
    union1 = Union((P(x),))
    union2 = Union((Q(z), Q(y), Q(x)))
    union3 = Union((P(z), P(y)))
    assert P(y) in add_to_union(union1, [P(y)]).formulas
    for expression in union2.formulas:
        new_union = add_to_union(union1, union2)
        assert expression in new_union.formulas
        new_union = add_to_union(union1, union2)
        assert expression in new_union.formulas
    for expression in union1.formulas + union2.formulas + union3.formulas:
        new_union = add_to_union(add_to_union(union1, union2), union3)
        assert expression in new_union.formulas


def test_concatenate_to_union_not_expression():
    union = Union((P(x),))
    with pytest.raises(UnexpectedExpressionError):
        add_to_union(union, ["this_is_not_an_expression"])
    with pytest.raises(UnexpectedExpressionError):
        add_to_union(union, None)


def test_get_probchoice_variable_equalities():
    pchoice_pred_symbs = {P, Q}
    predicates = {P(x, y), Q(y)}
    assert (
        get_probchoice_variable_equalities(predicates, pchoice_pred_symbs)
        == set()
    )
    predicates = {P(x, y, z), P(y, y, z), Q(z)}
    equalities = get_probchoice_variable_equalities(
        predicates, pchoice_pred_symbs
    )
    assert equalities == {(x, y)}
    assert get_probchoice_variable_equalities(set(), set()) == set()
    predicates = {P(x, y, z), P(x, z, y), Q(z)}
    equalities = get_probchoice_variable_equalities(
        predicates, pchoice_pred_symbs
    )
    assert equalities == {(y, z)}
    predicates = {P(x), P(y)}
    equalities = get_probchoice_variable_equalities(
        predicates, pchoice_pred_symbs
    )
    assert equalities == {(x, y)}
    predicates = {P(x)}
    equalities = get_probchoice_variable_equalities(
        predicates, pchoice_pred_symbs
    )
    assert equalities == set()
    predicates = {P(x), P(y), P(z)}
    equalities = get_probchoice_variable_equalities(
        predicates, pchoice_pred_symbs
    )
    assert equalities in [
        {(x, y), (x, z)},
        {(x, y), (y, z)},
        {(x, z), (y, z)},
    ]


def test_choice_atoms_with_constants():
    """Two atoms of a choice are the same tuple: a variable made equal to
    a constant is replaced by it, and atoms that cannot be the same tuple
    make the conjunction false."""
    C, R = Symbol("C"), Symbol("R")
    w = Symbol("w")
    program = CPLogicProgram()
    program.add_probabilistic_choice_from_tuples(
        C, [(0.25, i, j) for i in (a, b) for j in (a, b)]
    )
    assert get_probchoice_variable_equalities(
        [C(x, y), C(a, a)], {C}
    ) == {(x, a), (y, a)}
    unified = lift_optimization_for_choice_predicates(
        Conjunction((C(x, a), C(b, y), R(x))), program
    )
    assert [f for f in unified.formulas if f.functor == C] == [C(b, a)]
    for conjunction in (
        Conjunction((C(a, a), C(a, b), R(a))),
        Conjunction((C(x, x), C(a, b), R(x))),
        Conjunction((C(x, x), C(a, z), C(w, b), R(x))),
        # unifying x with b leaves the comparison of a with b
        Conjunction((C(x, a), C(b, b), R(x))),
    ):
        assert (
            lift_optimization_for_choice_predicates(conjunction, program)
            == FALSE
        )
        union = Disjunction((conjunction, Conjunction((C(x, y), R(x)))))
        assert lift_optimization_for_choice_predicates(
            union, program
        ) == Disjunction((Conjunction((C(x, y), R(x))),))


def test_group_preds_by_pred_symb():
    predicates = [P(x, y), Q(x)]
    grouped = group_preds_by_functor(predicates, filter_set={Q})
    assert grouped == {Q: {Q(x)}}
    predicates = [P(x, y), Q(x)]
    grouped = group_preds_by_functor(predicates, filter_set=set())
    assert grouped == dict()


def _ras_backends():
    backends = [pandas_ras]
    try:
        from ...utils.relational_algebra_set import polars as polars_ras
        backends.append(polars_ras)
    except ImportError:  # pragma: no cover
        pass
    return backends


def _wrapped_set_classes(backend):
    class WrappedSet(
        WrappedRelationalAlgebraSetMixin, backend.RelationalAlgebraSet
    ):
        pass

    class WrappedNamedSet(
        WrappedNamedRelationalAlgebraFrozenSetMixin,
        backend.NamedRelationalAlgebraFrozenSet,
    ):
        pass

    return WrappedSet, WrappedNamedSet


def _choice_constant(backend, tuples, named=False):
    wrapped_set, wrapped_named_set = _wrapped_set_classes(backend)
    if named:
        ras = wrapped_named_set(columns=("p", "x", "y"), iterable=tuples)
    else:
        ras = wrapped_set(tuples)
    return Constant[typing.AbstractSet](
        ras, auto_infer_type=False, verify_type=False
    )


@pytest.mark.parametrize("backend", _ras_backends())
@pytest.mark.parametrize("named", [False, True])
def test_probabilistic_choice_sums_to_one(backend, named):
    tuples = [(0.1 * (i % 4 + 1), "a", str(i)) for i in range(4)]
    tuples = tuples + [(0.1 * (i % 4 + 1), "a", str(i)) for i in range(4)]
    ra_set = _choice_constant(backend, tuples, named)
    check_probabilistic_choice_set_probabilities_sum_to_one(ra_set)


@pytest.mark.parametrize("backend", _ras_backends())
@pytest.mark.parametrize("named", [False, True])
def test_probabilistic_choice_does_not_sum_to_one(backend, named):
    tuples = [(0.5, "a", "a"), (0.2, "a", "b"), (0.1, "b", "b")]
    ra_set = _choice_constant(backend, tuples, named)
    with pytest.raises(DistributionDoesNotSumToOneError, match=r"sum to 1\. Got 0\.(8|79)"):
        check_probabilistic_choice_set_probabilities_sum_to_one(ra_set)


@pytest.mark.parametrize("backend", _ras_backends())
def test_probabilistic_choice_empty_does_not_sum_to_one(backend):
    ra_set = _choice_constant(backend, [])
    with pytest.raises(DistributionDoesNotSumToOneError, match="Got 0"):
        check_probabilistic_choice_set_probabilities_sum_to_one(ra_set)



def test_probabilistic_predicate_symbols_agree_with_magic_sets():
    """
    Classify the predicates of a program as the magic sets SIPS does.

    The predicates depending on probabilistic facts or choices, other than
    through a within-language probabilistic query (WLQ), are
    probabilistic, recursive ones included; the WLQs and the predicates
    depending on them are not. The frontend check of query predicates and
    the magic sets must agree on these. The magic sets SIPS passes no
    binding from the WLQs and the predicates depending on them either, as
    they are solved after the magic predicates.
    """
    E, PF, PC, D, DR, R, PR, W, PW = (
        Symbol(name)
        for name in ("E", "PF", "PC", "D", "DR", "R", "PR", "W", "PW")
    )
    p = Symbol("p")
    program = CPLogicProgram()
    program.walk(Union((
        Fact(E(a, b)),
        Fact(E(b, a)),
        Implication(ProbabilisticFact(Constant(0.5), PF(a)), TRUE),
        Implication(D(x), E(x, y)),
        Implication(DR(x, y), E(x, y)),
        Implication(DR(x, y), Conjunction((DR(x, z), E(z, y)))),
        Implication(R(x, y), Conjunction((PF(x), E(x, y)))),
        Implication(R(x, y), Conjunction((R(x, z), E(z, y)))),
        Implication(PR(x), Conjunction((D(x), PC(x)))),
        Implication(
            W(x, ProbabilisticQuery(PROB, (x,))), Conjunction((R(x, y),))
        ),
        Implication(PW(x, p), Conjunction((W(x, p), D(x)))),
    )))
    program.add_probabilistic_choice_from_tuples(PC, [(0.5, a), (0.5, b)])
    symbols = (E, PF, PC, D, DR, R, PR, W, PW, Symbol("unknown"))

    probabilistic = {
        symbol for symbol in symbols
        if is_probabilistic_predicate_symbol(symbol, program)
    }

    assert probabilistic == {PF, PC, R, PR}
    assert probabilistic == (
        probabilistic_symbols(program) - {W, PW}
    ).intersection(symbols)


def test_choice_atoms_are_unified_within_a_conjunction_only():
    """Two atoms of a choice are the same tuple when they are true
    together: within a conjunction, not across the disjuncts of a
    disjunction."""
    C, M = Symbol("C"), Symbol("M")
    s, f = Symbol("s"), Symbol("f")
    program = CPLogicProgram()
    program.add_probabilistic_choice_from_tuples(
        C, [(0.5, "a"), (0.5, "b")]
    )
    program.add_extensional_predicate_from_tuples(M, [("a", "x")])
    union = Disjunction((
        Conjunction((C(s), M(s, Constant("x")))),
        Conjunction((C(f), M(f, Constant("y")))),
    ))
    assert lift_optimization_for_choice_predicates(union, program) == union
    nested = Conjunction((M(s, Constant("z")), union))
    assert lift_optimization_for_choice_predicates(nested, program) == nested
    conjunction = Conjunction((C(s), C(f), M(f, Constant("y"))))
    unified = lift_optimization_for_choice_predicates(conjunction, program)
    equalities = [
        set(formula.args) for formula in unified.formulas
        if isinstance(formula.functor, Constant)
    ]
    assert equalities == [{s, f}]


def test_unify_choices_in_negations():
    """C(x) ∧ M(x, y) ∧ ¬∃z (C(z) ∧ M(z, y) ∧ z ≠ x): where C(x) holds,
    C(z) holds for z = x only, which makes the negated conjunction
    false, and the negation true."""
    import operator
    C, M = Symbol("C"), Symbol("M")
    ne = Constant(operator.ne)
    formula = Conjunction((
        C(x), M(x, y), Negation(ExistentialPredicate(
            z, Conjunction((C(z), M(z, y), ne(z, x)))
        ))
    ))
    assert UnifyChoicesInNegations({C}).walk(formula) == Conjunction((
        C(x), M(x, y)
    ))
    formula = Conjunction((
        C(x), Negation(ExistentialPredicate(z, Conjunction((C(z), M(x, z)))))
    ))
    assert UnifyChoicesInNegations({C}).walk(formula) == Conjunction((
        C(x), Negation(Conjunction((C(x), M(x, x))))
    ))


def test_negated_choice_atom_is_another_tuple_of_the_choice():
    """¬C(x) ≡ ∃f (C(f) ∧ f ≠ x), exactly one tuple of C being true;
    negated atoms of other relations are left as they are."""
    import operator
    C, M = Symbol("C"), Symbol("M")
    result = NegatedChoicesAsOtherTuples({C}).walk(
        Conjunction((M(x), Negation(C(x)), Negation(M(y))))
    )
    m, choice, negated = result.formulas
    assert (m, negated) == (M(x), Negation(M(y)))
    f = choice.head
    assert choice == ExistentialPredicate(
        f, Conjunction((C(f), Constant(operator.ne)(f, x)))
    )


def test_negated_choice_atom_of_several_columns_is_another_tuple():
    """¬C(x, 1) ≡ ∃f ∃g (C(f, g) ∧ (f, g) ≠ (x, 1)), the comparison of
    tuples being f ≠ x ∨ g ≠ 1."""
    import operator
    from ..expression_processing import _tuple
    C = Symbol("C")
    one, tuple_ = Constant(1), Constant(_tuple)
    choice = NegatedChoicesAsOtherTuples({C}).walk(Negation(C(x, one)))
    g = choice.head
    f = choice.body.head
    assert choice == ExistentialPredicate(g, ExistentialPredicate(
        f, Conjunction((
            C(f, g), Constant(operator.ne)(tuple_(f, g), tuple_(x, one))
        ))
    ))


def test_contains_expectation_does_not_read_constants():
    """It looks through logic operators and the arguments of applications,
    not into the (possibly huge) contents of a constant."""
    from nl_core.probabilistic.expressions import (
        contains_expectation,
        expectation,
    )

    class Unreadable(frozenset):
        armed = False

        def __iter__(self):
            if Unreadable.armed:
                raise AssertionError("the constant was read")
            return super().__iter__()

    x, e, roll = Symbol("x"), Symbol("e"), Symbol("roll")
    event = Conjunction((roll(x),))
    held = expectation(x, event, e)
    big = Constant(Unreadable({(1, 2)}))
    plain, with_big = Conjunction((roll(big),)), Conjunction((roll(big), held))
    Unreadable.armed = True
    try:
        assert not contains_expectation(plain)
        assert contains_expectation(with_big)
    finally:
        Unreadable.armed = False
    assert contains_expectation(Negation(held))
    assert contains_expectation(Conjunction((roll(x), Negation(held))))
    assert not contains_expectation(event)


def test_rules_which_differ_by_a_constant_are_merged():
    x, y, v, p, q = (Symbol(name) for name in ("x", "y", "v", "p", "q"))
    a, b = Constant("a"), Constant("b")
    merger = MergeRulesOfConstants()
    merged = merger.walk(Union((
        Implication(v(a), p(x, a)), Implication(v(b), p(y, b))
    )))
    ((constants, relation),) = merger.relations.items()
    assert constants == {a, b}
    (rule,) = merged.formulas
    (variable,) = rule.consequent.args
    assert rule.antecedent == Conjunction((p(x, variable), relation(variable)))


@pytest.mark.parametrize("second", [
    lambda v, p, q, x, a, b: Implication(v(b), q(x, b)),
    lambda v, p, q, x, a, b: Implication(v(b), p(x, a)),
    lambda v, p, q, x, a, b: Implication(v(x), p(x, x)),
])
def test_rules_which_differ_in_more_than_a_constant_are_kept(second):
    x, v, p, q = (Symbol(name) for name in ("x", "v", "p", "q"))
    a, b = Constant("a"), Constant("b")
    union = Union((
        Implication(v(a), p(x, a)), second(v, p, q, x, a, b)
    ))
    assert MergeRulesOfConstants().walk(union) is union


def test_rules_with_two_constant_head_positions_are_one_rule():
    x, v, p = (Symbol(name) for name in ("x", "v", "p"))
    c_, d_ = Constant("c"), Constant("d")
    union = Union(tuple(
        Implication(v(c, d), p(x, c, d)) for c in (a, b) for d in (c_, d_)
    ))
    merger = MergeRulesOfConstants()
    (rule,) = merger.walk(union).formulas
    assert not any(isinstance(arg, Constant) for arg in rule.consequent.args)
    assert set(merger.relations) == {frozenset({a, b}), frozenset({c_, d_})}


def test_only_some_rules_are_merged():
    x, v, p, q = (Symbol(name) for name in ("x", "v", "p", "q"))
    apart = Implication(v(Constant("c")), q(x))
    merged = MergeRulesOfConstants().walk(Union((
        Implication(v(a), p(x, a)), apart, Implication(v(b), p(x, b))
    )))
    assert len(merged.formulas) == 2
    assert apart in merged.formulas
