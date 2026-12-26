import operator
from typing import AbstractSet, Tuple
from unittest.mock import Mock

import pytest

from nl_core.datalog import Fact
from nl_core.datalog.expression_processing import extract_logic_atoms
from nl_core.datalog.expressions import AdornedSymbol
from nl_expr.exceptions import ForbiddenExpressionError
from nl_expr.expression_walker import ExpressionWalker, IdentityWalker
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction, ExistentialPredicate, Implication
from nl_core.probabilistic.expressions import (
    PROB,
    Condition,
    ProbabilisticFact,
    ProbabilisticQuery,
)
from ... import sugar


class SymbolTableMixin:
    def __init__(self, symbol_table=None):
        if symbol_table is None:
            symbol_table = dict()
        self.symbol_table = symbol_table


class TranslateColumnsToAtoms(
    sugar.TranslateColumnsToAtoms, SymbolTableMixin, ExpressionWalker
):
    pass


class TranslateSelectByFirstColumn(
    sugar.TranslateSelectByFirstColumn, SymbolTableMixin, ExpressionWalker
):
    pass


def test_columns_to_atoms_rules():
    A = Symbol("A")
    B = Symbol("B")
    C = Symbol("C")
    x = Symbol("x")
    one = Constant(1)

    test_rule = Implication(A(x), C(sugar.Column(B, one), x))

    tcta = TranslateColumnsToAtoms({B: Constant(Mock(arity=3))})
    out_rule = tcta.walk(test_rule)
    antecedent_formulas = out_rule.antecedent.formulas
    if antecedent_formulas[0].functor == "C":
        c = antecedent_formulas[0]
        b = antecedent_formulas[1]
    else:
        c = antecedent_formulas[1]
        b = antecedent_formulas[0]

    assert isinstance(out_rule.antecedent, Conjunction)
    assert c.functor == C
    assert c.args[1] == x
    assert all(arg.is_fresh for arg in b.args)
    assert c.args[0] == b.args[1]

    test_rule = Implication(
        A(sugar.Column(B, one)), C(sugar.Column(B, one), x)
    )

    tcta = TranslateColumnsToAtoms({B: Constant(Mock(arity=3))})
    out_rule = tcta.walk(test_rule)
    antecedent_formulas = out_rule.antecedent.formulas
    if antecedent_formulas[0].functor == "C":
        c = antecedent_formulas[0]
        b = antecedent_formulas[1]
    else:
        c = antecedent_formulas[1]
        b = antecedent_formulas[0]

    assert isinstance(out_rule.antecedent, Conjunction)
    assert c.functor == C
    assert c.args[1] == x
    assert all(arg.is_fresh for arg in b.args)
    assert c.args[0] == b.args[1]
    assert out_rule.consequent.functor == A
    assert out_rule.consequent.args == (b.args[1],)

    test_rule = Implication(A(x), Conjunction((B(x, x, x), C(x))))
    out_rule = tcta.walk(test_rule)

    assert test_rule == out_rule


def test_columns_to_atoms_facts():
    A = Symbol("A")
    B = Symbol("B")
    one = Constant(1)

    test_rule = Fact(A(sugar.Column(B, one)))

    tcta = TranslateColumnsToAtoms({B: Constant(Mock(arity=3))})
    out_rule = tcta.walk(test_rule)
    atoms = extract_logic_atoms(out_rule.antecedent)
    assert len(atoms) == 1
    b = atoms.pop()
    assert b.functor == B
    assert all(arg.is_fresh for arg in b.args)
    assert out_rule.consequent.functor == A
    assert out_rule.consequent.args[0] == b.args[1]


def test_select_by_first_implication():
    A = Symbol("A")
    B = Symbol("B")
    C = Symbol("C")
    c = Constant("c")
    x = Symbol("x")

    test_rule = Implication(A(x), C(sugar.SelectByFirstColumn(B, c), x))

    tr = TranslateSelectByFirstColumn().walk(test_rule)
    fs = next(s for s in tr._symbols if s.is_fresh)
    assert tr == Implication(A(x), Conjunction((C(fs, x), B(c, fs))))


def test_select_by_first_implication_builtin():
    A = Symbol("A")
    B = Symbol("B")
    C = Symbol("C")
    c = Constant("c")
    eq = Constant(lambda x, y: x == y)
    x = Symbol("x")
    y = Symbol("y")

    test_rule = Implication(
        A(x),
        Conjunction(
            (
                C(sugar.SelectByFirstColumn(B, c), x),
                eq(sugar.SelectByFirstColumn(B, c), y),
            )
        ),
    )

    tr = TranslateSelectByFirstColumn().walk(test_rule)
    fs = next(s for s in tr._symbols if s.is_fresh)
    res = Implication(A(x), Conjunction((C(fs, x), eq(fs, y), B(c, fs))))
    assert tr == res


def test_select_by_first_implication_builtin_head():
    A = Symbol("A")
    B = Symbol("B")
    C = Symbol[AbstractSet[Tuple[int, int]]]("C")
    c = Constant("c")
    eq = Constant(lambda x, y: x == y)
    x = Symbol("x")
    y = Symbol("y")

    test_rule = Implication(
        sugar.SelectByFirstColumn(A, c), Conjunction((C(x), eq(y), B(x)))
    )

    tr = TranslateSelectByFirstColumn({C: C, B: B}).walk(test_rule)
    fresh_symbols = [s for s in tr._symbols if s.is_fresh]
    assert len(fresh_symbols) == 1

    fs = fresh_symbols[0]
    res = Implication(A(c, fs), Conjunction((C(fs, x), eq(fs, y), B(x))))
    assert tr == res


class _TestTranslator(
    sugar.TranslateProbabilisticQueryMixin, ExpressionWalker
):
    pass


def test_wlq_floordiv_translation():
    P = Symbol("P")
    Q = Symbol("Q")
    R = Symbol("R")
    x = Symbol("x")
    y = Symbol("y")
    EQ_ = Constant(operator.eq)

    wlq = Implication(
        Q(x, y, PROB(x, y)), Constant(operator.floordiv)(P(x), R(x, y))
    )
    translator = _TestTranslator()
    result = translator.walk(wlq)

    # assert num == Q^cond_num(x, y, PROB) :- P(x) & R(x, y)
    assert len(result) == 3
    num = result[0]
    fnum = num.consequent.functor
    assert isinstance(fnum, AdornedSymbol)
    assert fnum.adornment == "cond_num"
    assert str(fnum) == "Q^cond_num"
    assert num == Implication(
        fnum(x, y, ProbabilisticQuery(PROB, (x, y))),
        Conjunction((P(x), R(x, y))),
    )

    # assert denum == Q^cond_den(x, y, PROB) :- R(x, y)
    denum = result[1]
    fdenum = denum.consequent.functor
    assert isinstance(fdenum, AdornedSymbol)
    assert fdenum.adornment == "cond_den"
    assert str(fdenum) == "Q^cond_den"
    assert denum == Implication(
        fdenum(x, y, ProbabilisticQuery(PROB, (x, y))), R(x, y)
    )

    # assert cond == Q(x, y, p) :- Q^cond_num(x, y, p0) & Q^cond_den(x, y, p1) & (p == p0 / p1)
    cond = result[2]
    p = [a for a in cond.consequent.args if a.is_fresh][0]
    p0 = [a for a in cond.antecedent.formulas[0].args if a.is_fresh][0]
    p1 = [a for a in cond.antecedent.formulas[1].args if a.is_fresh][0]

    assert cond == Implication(
        Q(x, y, p),
        Conjunction(
            (
                fnum(x, y, p0),
                fdenum(x, y, p1),
                EQ_(p, Constant(operator.truediv)(p0, p1)),
            )
        ),
    )


def test_wlq_floordiv_translation_boolean_denominator():
    P = Symbol("P")
    Q = Symbol("Q")
    R = Symbol("R")
    x = Symbol("x")
    y = Symbol("y")
    EQ_ = Constant(operator.eq)

    wlq = Implication(
        Q(x, PROB(x)), Constant(operator.floordiv)(P(x, y), R(y))
    )
    translator = _TestTranslator()
    result = translator.walk(wlq)

    # assert num == Q^cond_num(x, PROB) :- P(x, y) & R(y)
    assert len(result) == 3
    num = result[0]
    fnum = num.consequent.functor
    assert isinstance(fnum, AdornedSymbol)
    assert fnum.adornment == "cond_num"
    assert str(fnum) == "Q^cond_num"
    assert num == Implication(
        fnum(x, ProbabilisticQuery(PROB, (x,))),
        Conjunction((P(x, y), R(y))),
    )

    # assert denum == Q^cond_den(PROB) :- R(y)
    denum = result[1]
    fdenum = denum.consequent.functor
    assert isinstance(fdenum, AdornedSymbol)
    assert fdenum.adornment == "cond_den"
    assert str(fdenum) == "Q^cond_den"
    assert denum == Implication(
        fdenum(ProbabilisticQuery(PROB, tuple())), R(y)
    )

    # assert cond == Q(x, p) :- Q^cond_num(x, p0) & Q^cond_den(p1) & (p == p0 / p1)
    cond = result[2]
    cond_formulas = tuple(cond.antecedent.formulas)
    # The atoms of the conditioning conjunction may be reordered to avoid
    # structural cross products (order_conjunction_for_join), so they are
    # identified by functor adornment rather than by position.
    num_atom = [
        f for f in cond_formulas
        if getattr(f.functor, "adornment", None) == "cond_num"
    ][0]
    den_atom = [
        f for f in cond_formulas
        if getattr(f.functor, "adornment", None) == "cond_den"
    ][0]
    eq_atom = [
        f for f in cond_formulas
        if getattr(f.functor, "adornment", None) is None
    ][0]
    p = [a for a in cond.consequent.args if a.is_fresh][0]
    p0 = [a for a in num_atom.args if a.is_fresh][0]
    p1 = [a for a in den_atom.args if a.is_fresh][0]

    assert len(cond_formulas) == 3
    assert num_atom == fnum(x, p0)
    assert den_atom == fdenum(p1)
    assert eq_atom == EQ_(p, Constant(operator.truediv)(p0, p1))
    assert cond == Implication(Q(x, p), cond.antecedent)


def test_wlq_marg_bad_syntax():
    P = Symbol("P")
    Q = Symbol("Q")
    Z = Symbol("Z")
    x = Symbol("x")
    y = Symbol("y")
    bad_wlq = Implication(Q(x, y), Constant(operator.floordiv)(P(x), Z(x, y)))
    translator = _TestTranslator()
    with pytest.raises(ForbiddenExpressionError):
        translator.walk(bad_wlq)


class TestTranslateQueryBasedProbabilisticFact(
    sugar.TranslateQueryBasedProbabilisticFactMixin,
    IdentityWalker,
):
    pass


def test_translation_sugar_syntax():
    P = Symbol("P")
    Q = Symbol("Q")
    x = Symbol("x")
    p = Symbol("p")
    pfact = Implication(
        Constant(operator.matmul)(P, (p / Constant(2)))(x), Q(x, p)
    )
    translator = TestTranslateQueryBasedProbabilisticFact()
    result = translator.walk(pfact)
    expected = Implication(
        ProbabilisticFact(p / Constant(2), P(x)), Q(x, p)
    )
    assert result == expected


@pytest.mark.parametrize("exists_is_known", [False, True])
def test_a_variable_beside_a_lifted_exists_is_another_one(exists_is_known):
    P, Q, R, x = (Symbol(name) for name in "PQRx")
    sides = ExistentialPredicate(x, P(x)), R(x)
    if exists_is_known:
        sides = sides[::-1]

    rule = _TestTranslator().walk(Implication(
        Q(PROB()), Condition(*sides)
    ))

    (p,), (r,) = (
        atom.args for atom in sorted(
            extract_logic_atoms(rule.antecedent),
            key=lambda atom: atom.functor.name
        )
    )
    assert r == x and p != x
