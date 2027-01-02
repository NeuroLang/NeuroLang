from operator import eq, lt
from typing import AbstractSet, Callable, Tuple

import pytest

from nl_expr.type_system import Unknown

from nl_expr import exceptions
from nl_expr.expression_walker import ExpressionBasicEvaluator, IdentityWalker
from nl_expr.expressions import (
    Constant,
    ExpressionBlock,
    FunctionApplication,
    Lambda,
    NeuroLangException,
    Query,
    Symbol,
    is_leq_informative,
)
from nl_expr.logic import Conjunction, ExistentialPredicate, Implication, Union
from ...utils.relational_algebra_set import RelationalAlgebraFrozenSet
from .. import DatalogProgram, Fact
from ..basic_representation import UnionOfConjunctiveQueries
from ..expressions import TranslateToLogic
from ..wrapped_collections import (
    WrappedNamedRelationalAlgebraFrozenSet,
    WrappedRelationalAlgebraFrozenSet
)

S_ = Symbol
C_ = Constant
Imp_ = Implication
F_ = FunctionApplication
L_ = Lambda
B_ = ExpressionBlock
EP_ = ExistentialPredicate
Q_ = Query
T_ = Fact


class DatalogTranslator(
    TranslateToLogic, IdentityWalker
):
    pass


DT = DatalogTranslator()


class Datalog(
    DatalogProgram,
    ExpressionBasicEvaluator
):
    pass


def test_aggregate_protected_keywords():
    class A(Datalog):
        protected_keywords = {'q1'}

    class B(A):
        protected_keywords = {'q2'}

    class C:
        protected_keywords = {'q3'}

    class D(C, B):
        pass

    datalog = Datalog()
    a = A()
    b = B()
    d = D()
    assert a.protected_keywords == datalog.protected_keywords | {'q1'}
    assert b.protected_keywords == datalog.protected_keywords | {'q1', 'q2'}
    assert d.protected_keywords == (
        datalog.protected_keywords | {'q1', 'q2', 'q3'}
    )


def test_facts_constants():
    dl = Datalog()

    f1 = T_(S_('Q')(C_(1), C_(2)))

    dl.walk(DT.walk(f1))

    assert 'Q' in dl.symbol_table
    assert isinstance(dl.symbol_table['Q'], Constant[AbstractSet])
    fact_set = dl.symbol_table['Q']
    assert isinstance(fact_set, Constant)
    assert is_leq_informative(fact_set.type, AbstractSet)
    expected_result = {C_((C_(1), C_(2)))}
    assert expected_result == fact_set.value

    f2 = T_(S_('Q')(C_(3), C_(4)))
    dl.walk(DT.walk(f2))
    assert (
        {C_((C_(1), C_(2))), C_((C_(3), C_(4)))} ==
        fact_set.value
    )


def test_atoms_variables():
    dl = Datalog()

    eq = S_('equals_not_solve')
    x = S_('x')
    y = S_('y')
    Q = S_('Q')  # noqa: N806
    R = S_('R')  # noqa: N806
    T = S_('T')  # noqa: N806

    f1 = Imp_(Q(x,), eq(x, x))

    dl.walk(DT.walk(f1))

    assert 'Q' in dl.symbol_table
    assert isinstance(dl.symbol_table['Q'], Union)
    fact = dl.symbol_table['Q'].formulas[-1]
    assert isinstance(fact, Implication)
    assert isinstance(fact.consequent, FunctionApplication)
    assert fact.consequent.functor is Q
    assert fact.consequent.args == (x,)
    assert fact.antecedent == eq(x, x)

    f2 = Imp_(T(x, y), eq(x, y))

    dl.walk(DT.walk(f2))

    assert 'T' in dl.symbol_table
    assert isinstance(dl.symbol_table['T'], Union)
    fact = dl.symbol_table['T'].formulas[-1]
    assert isinstance(fact, Implication)
    assert isinstance(fact.consequent, FunctionApplication)
    assert fact.consequent.functor is T
    assert fact.consequent.args == (x, y)
    assert fact.antecedent == eq(x, y)

    f3 = Imp_(R(x, C_(1)), eq(x, x))
    dl.walk(DT.walk(f3))

    assert 'R' in dl.symbol_table
    assert isinstance(dl.symbol_table['R'], Union)
    fact = dl.symbol_table['R'].formulas[-1]
    assert isinstance(fact, Implication)
    assert isinstance(fact.consequent, FunctionApplication)
    assert fact.consequent.functor is R
    assert fact.consequent.args == (x, C_(1))
    assert fact.antecedent == eq(x, x)

    with pytest.raises(NeuroLangException):
        dl.walk(DT.walk(Imp_(Q(x), ...)))

    with pytest.raises(NeuroLangException):
        dl.walk(DT.walk(Imp_(Q(x, y), eq(x, y))))


def test_intensional_extensional_database():

    dl = Datalog()

    Q = S_('Q')  # noqa: N806
    R0 = S_('R0')  # noqa: N806
    R = S_('R')  # noqa: N806
    T = S_('T')  # noqa: N806
    w = S_('w')
    x = S_('x')
    y = S_('y')
    z = S_('z')

    extensional = ExpressionBlock((
        T_(Q(C_(1), C_(1))),
        T_(Q(C_(1), C_(2))),
        T_(Q(C_(1), C_(4))),
        T_(Q(C_(2), C_(4))),
        T_(R0(C_('a'), C_(1), C_(3))),
    ))

    intentional = ExpressionBlock((
        Imp_(R(x, y, z), R0(x, y, z)),
        Imp_(R(x, y, z), Q(x, y) & Q(y, z)),
        Imp_(T(x, z), Q(x, y) & Q(y, z)),
    ))

    dl.walk(DT.walk(extensional))

    edb = dl.extensional_database()

    assert edb.keys() == {'R0', 'Q'}

    assert edb['Q'] == C_(frozenset((
        C_((C_(1), C_(1))),
        C_((C_(1), C_(2))),
        C_((C_(1), C_(4))),
        C_((C_(2), C_(4))),
    )))

    assert edb['R0'] == C_(frozenset((
        C_((C_('a'), C_(1), C_(3))),
    )))

    dl.walk(DT.walk(intentional))
    edb = dl.extensional_database()

    assert edb.keys() == {'R0', 'Q'}

    assert edb['Q'] == C_(frozenset((
        C_((C_(1), C_(1))),
        C_((C_(1), C_(2))),
        C_((C_(1), C_(4))),
        C_((C_(2), C_(4))),
    )))

    assert edb['R0'] == C_(frozenset((
        C_((C_('a'), C_(1), C_(3))),
    )))

    idb = dl.intensional_database()
    assert len(idb) == 2
    assert len(idb['R'].formulas) == 2
    assert len(idb['T'].formulas) == 1
    assert all(
        k.type is UnionOfConjunctiveQueries
        for k in idb.keys()
        if k.name in ('R', 'T')
    )
    assert len([
        k
        for k in idb.keys()
        if k.type is UnionOfConjunctiveQueries
    ]) == 2

    assert dl.predicate_terms('R') == ('x', 'y', 'z')
    assert dl.predicate_terms('R0') == ('0', '1', '2')

    dl.walk(Imp_(R(x, y, w), R0(x, y, w)))
    assert (
        dl.predicate_terms('R') == ('x', 'y', 'z') or
        dl.predicate_terms('R') == ('x', 'y', 'w')
    )

    with pytest.raises(NeuroLangException):
        dl.predicate_terms('QQ')


def test_not_conjunctive():

    dl = Datalog()

    Q = S_('Q')  # noqa: N806
    R = S_('R')  # noqa: N806
    x = S_('x')
    y = S_('y')

    with pytest.raises(NeuroLangException):
        dl.walk(Imp_(Q(x, y), R(x) | R(y)))

    with pytest.raises(NeuroLangException):
        dl.walk(Imp_(Q(x, y), R(x) & R(y) | R(x)))

    with pytest.raises(NeuroLangException):
        dl.walk(Imp_(Q(x, y), ~R(x)))

    with pytest.raises(NeuroLangException):
        dl.walk(Imp_(Q(x, y), R(Q(x))))


def test_unbound_variables_rejected():
    dl = Datalog()
    Q = S_('Q')  # noqa: N806
    R = S_('R')  # noqa: N806
    f = S_('f')
    x = S_('x')
    y = S_('y')
    dl.symbol_table[f] = C_[Callable[[int, int], int]](lambda a, b: a - b)

    with pytest.raises(exceptions.UnboundVariablesError) as exc_info:
        dl.walk(Imp_(Q(x), Conjunction((R(x), C_(lt)(f(x, y), C_(2))))))
    assert exc_info.value.variables == ('y',)
    assert exc_info.value.rule == 'Q'
    assert Q not in dl.symbol_table

    with pytest.raises(exceptions.UnboundVariablesError):
        dl.walk(Imp_(Q(x), Conjunction((R(x), f(x, y)))))

    dl.walk(Imp_(Q(x, y), Conjunction((R(x), C_(eq)(y, f(x, C_(1)))))))
    dl.walk(Imp_(
        Q(x, y), Conjunction((R(x), R(y), C_(lt)(f(x, y), C_(2))))
    ))
    dl.walk(Imp_(Q(x, y), Conjunction((R(x), S_('T')(x, y)))))
    dl.walk(Imp_(Q(x, y), Conjunction((R(x), C_(lt)(x, y)))))
    assert len(dl.symbol_table[Q].formulas) == 4

    generated = S_.fresh()
    dl.walk(Imp_(generated(x), Conjunction((R(x), C_(lt)(x, y)))))
    assert generated in dl.symbol_table


def test_head_variable_missing_from_body_named():
    """A variable of the head absent from the body is reported with the
    rule and the variables of the body, not as a generic error."""
    dl = Datalog()
    Q = S_('Q')  # noqa: N806
    R = S_('R')  # noqa: N806
    x = S_('x')
    y = S_('y')

    with pytest.raises(exceptions.UnboundVariablesError) as exc_info:
        dl.walk(Imp_(Q(x, y), R(x)))
    error = exc_info.value
    assert (error.rule, error.variables, error.occurrences) == (
        'Q', ('y',), ()
    )
    assert str(error).startswith("In Q: the variable y of the head")
    assert "the variables of the body (x)" in error.suggestion


def test_function_arguments_checked_against_its_signature():
    dl = Datalog()
    Q = S_('Q')  # noqa: N806
    R = S_('R')  # noqa: N806
    f = S_('f')
    x = S_('x')

    def shifted(a: int, shift: int = 1) -> int:
        return a + shift

    dl.symbol_table[f] = C_[Callable[[int, int], int]](shifted)
    dl.walk(Imp_(Q(x), Conjunction((R(x), C_(lt)(f(x), C_(2))))))
    dl.walk(Imp_(Q(x), Conjunction((R(x), C_(lt)(f(x, x), C_(2))))))
    with pytest.raises(
        exceptions.WrongArgumentsInPredicateError,
        match=r"`f` is used with 3 arguments but is the function "
        r"f\(a: int, shift: int = 1\) -> int",
    ):
        dl.walk(Imp_(Q(x), Conjunction((R(x), C_(lt)(f(x, x, x), C_(2))))))


def test_infer_iterable_type():
    iterable = range(5)
    type_, it = DatalogProgram.infer_iterable_type(iterable)
    assert type_ is int
    assert list(it) == list(range(5))

    r = RelationalAlgebraFrozenSet([(2, 'a')])
    type_, it = DatalogProgram.infer_iterable_type(r)
    assert type_ is Tuple[int, str]
    assert it is r

    rw = WrappedRelationalAlgebraFrozenSet(r)
    type_, it = DatalogProgram.infer_iterable_type(rw)
    assert type_ is Tuple[int, str]
    assert it is rw

    dee = WrappedNamedRelationalAlgebraFrozenSet.dee()
    type_, it = DatalogProgram.infer_iterable_type(dee)
    assert type_ is Unknown
    assert it is dee

    dum = WrappedNamedRelationalAlgebraFrozenSet.dum()
    type_, it = DatalogProgram.infer_iterable_type(dum)
    assert type_ is Unknown
    assert it is dum


def test_add_extensional_preducate_from_tuples():
    # typing keeps its generic types in a bounded cache: equal ones need
    # not be the same object after a long run, so they are compared with ==.
    iterable = ((i,) for i in range(5))

    Q = S_('Q')

    dl = Datalog()
    dl.add_extensional_predicate_from_tuples(Q, iterable)
    q = dl.extensional_database()[Q]
    assert q.type == AbstractSet[Tuple[int]]
    assert q.value == {(i,) for i in range(5)}

    dl = Datalog()
    r = RelationalAlgebraFrozenSet([(2, 'a')])
    dl.add_extensional_predicate_from_tuples(Q, r)
    q = dl.extensional_database()[Q]
    assert q.type == AbstractSet[Tuple[int, str]]
    assert q.value == r

    dl = Datalog()
    rw = WrappedRelationalAlgebraFrozenSet(r)
    dl.add_extensional_predicate_from_tuples(Q, rw)
    q = dl.extensional_database()[Q]
    assert q.type == AbstractSet[Tuple[int, str]]
    assert q.value == rw


def test_a_rule_cannot_define_a_function_of_the_engine():
    class WithFunction(Datalog):
        def function_left_of(self, a: int, b: int) -> bool:
            return a < b

    dl = WithFunction()
    x = S_('x')
    with pytest.raises(
        exceptions.NeuroLangException,
        match="`left_of` is a function of the engine",
    ):
        dl.walk(Imp_(S_('left_of')(x), S_('R')(x)))


def test_intensional_database_kept_until_the_rules_change(monkeypatch):
    """The rules are read from the symbol table once, until it, or a scope
    enclosing it, changes; a rule added in a scope is gone when it ends."""
    from nl_expr.typed_symbol_table import TypedSymbolTable

    walks = []
    iterate = TypedSymbolTable.__iter__
    monkeypatch.setattr(
        TypedSymbolTable, "__iter__",
        lambda table: walks.append(table) or iterate(table)
    )
    Q, R, T = S_('Q'), S_('R'), S_('T')
    x, y = S_('x'), S_('y')
    dl = Datalog()
    dl.walk(DT.walk(ExpressionBlock((
        T_(Q(C_(1), C_(2))), Imp_(R(x, y), Q(x, y)),
    ))))
    first = dl.intensional_database()
    assert first.keys() == {R}
    with pytest.raises(TypeError):
        first[T] = None  # read-only: the same mapping for every caller
    walks.clear()
    assert dl.intensional_database() is first
    assert walks == []

    dl.walk(DT.walk(Imp_(R(x, y), Q(y, x))))
    assert len(dl.intensional_database()[R].formulas) == 2

    dl.push_scope()
    dl.walk(DT.walk(Imp_(T(x), R(x, y))))
    assert dl.intensional_database().keys() == {R, T}
    dl.pop_scope()
    assert dl.intensional_database().keys() == {R}
    assert len(dl.intensional_database()[R].formulas) == 2

    del dl.symbol_table[R]
    assert dl.intensional_database() == {}
