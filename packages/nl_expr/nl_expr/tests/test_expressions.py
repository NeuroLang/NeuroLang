import copy
import gc
import inspect
import operator as op
import weakref
from decimal import Decimal
from itertools import permutations
from typing import AbstractSet, Callable, Mapping, Sequence, Tuple
from unittest import mock

import pickle
import pytest
import numpy


from ..config import config
from .. import expressions, logic
from ..expression_walker import (
    ExpressionBasicEvaluator,
    ExpressionWalker,
    TypedSymbolTableEvaluator,
)
from ..expressions import Expression, Unknown, expressions_behave_as_objects

C_ = expressions.Constant
S_ = expressions.Symbol
F_ = expressions.FunctionApplication
L_ = expressions.Lambda
E_ = logic.ExistentialPredicate
U_ = logic.UniversalPredicate


class Evaluator(ExpressionBasicEvaluator, TypedSymbolTableEvaluator):
    pass


def test_build_constants():
    a = C_('ab')
    assert a.type is str and a.value == 'ab'

    b = C_(['a'])
    assert b.type is Sequence[str]
    assert b.value[0].type is str and b.value[0].value == 'a'

    b = C_(('a', 1))
    assert b.type is Tuple[str, int]
    assert b.value[0].type is str and b.value[0].value == 'a'
    assert b.value[1].type is int and b.value[1].value == 1

    b = C_({'a'})
    assert b.type is AbstractSet[str]
    v = b.value.pop()
    assert v.type is str and v.value == 'a'

    b = C_({'a': 1})
    assert b.type is Mapping[str, int]
    assert len(b.value) == 1
    assert C_('a') in b.value
    assert C_(1) in b.value.values()


def test_pickle_constants():
    a = C_('ab')
    assert pickle.loads(pickle.dumps(a)) == a
    b = C_(['a'])
    assert pickle.loads(pickle.dumps(b)) == b
    c = C_(('a', 1))
    assert pickle.loads(pickle.dumps(c)) == c
    d = C_({'a'})
    assert pickle.loads(pickle.dumps(d)) == d
    e = C_({'a': 1})
    assert pickle.loads(pickle.dumps(e)) == e


def test_fresh_symbol():
    s1 = S_.fresh()
    s2 = S_.fresh()
    s3 = S_[int].fresh()
    s4 = S_('a')

    assert isinstance(s1, S_) and s1.type is Unknown
    assert s1 != s2
    assert s1 != s2 and s2 != s3 and s3.type is int
    assert s1.is_fresh
    assert s2.is_fresh
    assert s3.is_fresh
    assert not s4.is_fresh


def test_fresh_symbol_2():
    # Reset sequence generators as if the program just started
    if hasattr(S_, "_fresh_generator_"):
        del S_._fresh_generator_
    if hasattr(S_[str], "_fresh_generator_"):
        del S_[str]._fresh_generator_

    s2 = S_[str].fresh()
    s1 = S_.fresh()

    assert s1.name != s2.name


def evaluate(expression, **kwargs):
    ebe = Evaluator()
    for k, v in kwargs.items():
        if not isinstance(v, Expression):
            v = C_(v)
        ebe.symbol_table[k] = v
    return ebe.walk(expression)


def test_expression_behaves_as_object():
    a = S_('a')

    with pytest.raises(AttributeError):
        c = a.b

    with expressions_behave_as_objects():
        c = a.b

    assert c.functor.value is getattr
    assert c.args[0] is a
    assert c.args[1] == C_('b')


def test_symbol_application():
    a = S_('a')
    b = S_('b')

    oadd = C_[Callable[[int, int], int]](op.add)
    osub = C_[Callable[[int, int], int]](op.sub)
    omul = C_[Callable[[int, int], int]](op.mul)
    c = oadd(C_[int](2), C_[int](3))
    assert c.functor == oadd
    assert all((e1.value == e2 for e1, e2 in zip(c.args, (2, 3))))
    assert evaluate(c) == 5

    fva = oadd(a, C_[int](3))
    fvb = osub(fva, C_[int](10))
    fvc = omul(fvb, b)

    assert a in fva._symbols and (len(fva._symbols) == 1)
    assert evaluate(fva, a=C_(2)) == 5
    assert a in fvb._symbols and (len(fvb._symbols) == 1)
    assert evaluate(fvb, a=C_(2)) == -5
    assert b in fvc._symbols and (len(fvc._symbols) == 2)
    assert isinstance(evaluate(fvc, b=C_(2)), expressions.FunctionApplication)
    assert evaluate(
        evaluate(fvc, b=C_(3)), a=C_(2)
    ) == evaluate(
        fvc, a=C_(2), b=C_(3)
    ) == -15


def test_or_operations():

    fx = F_(S_('f'), (S_('x'),))
    gx = F_(S_('b'), (S_('x'),))

    res = fx | gx
    assert res == F_(C_(op.or_), (fx, gx))

    x = S_('x')
    y = S_('y')
    assert (x | y) == F_(C_(op.or_), (x, y))


def test_symbol_method_and_operator():
    with expressions_behave_as_objects():

        a = S_('a')
        fva = a.__len__()
        fvb = a - C_[int](4)
        fvc = C_[int](4) - a
        fve = a[C_(2)]

    assert evaluate(a, a=C_(1)) == 1
    assert evaluate(fva, a=C_[AbstractSet[int]](set((C_(1),)))) == 1
    assert evaluate(fvb, a=C_(1)) == -3
    assert evaluate(fvc, a=C_(1)) == 3
    assert evaluate(fvc * C_(2), a=C_(1)) == 6
    assert evaluate(a | C_(False), a=True)
    assert evaluate(fve, a=C_([C_(x) for x in (0, 1, 2)])) == 2


def test_constant_method_and_operator():
    with expressions_behave_as_objects():
        a = C_[int](1)
        fva = a + C_(1)
        b = C_[AbstractSet[int]]({C_(1)})
        fvb = b.__len__()
        fbc = b.union(C_({C_(1), C_(2)}))

    assert a == 1
    assert evaluate(a) == 1
    assert evaluate(fva) == 2
    assert evaluate(fvb) == 1
    assert evaluate(fbc).value == {1, 2}


def test_lambda_expression():
    l_ = L_[Callable[[], int]](tuple(), C_[int](2))
    fa = F_[int](l_, tuple())
    assert evaluate(fa) == 2

    x = S_[int]('x')
    l_ = L_[Callable[[int], int]]((x,), C_[int](2) + x)
    fa = F_[int](l_, (C_[int](2),))

    assert evaluate(fa) == 4

    y = S_[int]('y')
    l_ = L_[Callable[[int, int], int]]((x, y), x + y)
    fa = F_[int](l_, (C_[int](2), C_[int](3),))

    assert evaluate(fa) == 5


def test_symbol_wrapping():
    def f(a: int) -> float:
        '''
        test help
        '''
        return 2. * int(a)

    fva = C_(f)
    x = S_[int]('x')
    fvb = fva(x)
    assert fva.__annotations__ == f.__annotations__
    assert fva.__doc__ == f.__doc__
    assert fva.__name__ == f.__name__
    assert fva.__qualname__ == f.__qualname__
    assert fva.__module__ == f.__module__
    assert inspect.signature(fva) == inspect.signature(f)
    assert fvb.type == float
    assert x.type == int


def test_compatibility_for_pattern_matching():
    for symbol_name in dir(expressions):
        symbol = getattr(expressions, symbol_name)
        if not (
            type(symbol) == type and
            issubclass(symbol, expressions.Expression) and
            symbol != expressions.Expression and
            symbol != expressions.Definition
        ):
            continue
        signature = inspect.signature(symbol)
        argnames = [
            name for name, param in signature.parameters.items()
            if param.default == signature.empty
        ]
        args = (..., ) * len(argnames)
        instance = symbol(*args)

        for argname in argnames:
            assert getattr(instance, argname) == ...


def test_equality():
    assert C_(1) == C_(1)
    assert C_(1) != C_(2)
    assert S_('a') == S_('a')
    assert S_('a') != S_('b')
    assert S_('a')(C_(1)) == S_('a')(C_(1))
    assert S_('a')(C_(1)) != S_('b')(C_(1))
    assert S_('a')(C_(1)) != S_('a')(C_(2))

    assert C_((C_(1), C_(2))) == C_((C_(1), C_(2)))
    assert C_((C_(1), C_(2))) != C_((C_(1), C_(3)))

    assert C_((C_(1), C_(2))) != C_((C_(1)))
    assert S_('a')(C_(1)) != S_('a')(C_(1), C_(2))


def test_equality_of_a_numpy_value_is_a_bool():
    c = C_[int](numpy.int64(1), verify_type=False)
    assert (c == C_(1)) is True and (c == 1) is True


def test_equality_of_an_expression_typed_two_ways():
    """An application built without a type and ones of types ``Unknown``,
    ``bool``, ``int`` and ``str`` are equal either way round, as a set sees
    them."""
    a, x = S_('a'), S_('x')
    typed = (
        F_(a, (x,)), F_[Unknown](a, (x,)), F_[bool](a, (x,)),
        F_[int](a, (x,)), F_[str](a, (x,)),
    )
    for e in typed:
        for f in typed:
            assert e == f
            s = {e}
            s.remove(f)

    changed = a(x)
    changed.change_type(bool)
    assert type(changed).__generic_class__ is F_
    assert changed == F_[bool](a, (x,)) == changed


def test_equality_is_transitive():
    """Expressions equal to the same one are equal, whatever their types,
    and hash alike."""
    for same in (
        (
            C_[int](1),
            C_[Unknown](1, auto_infer_type=False, verify_type=False),
            C_[Decimal](1, verify_type=False),
        ),
        (S_[int]('a'), S_('a'), S_[str]('a')),
    ):
        for e, f in permutations(same, 2):
            assert e == f
            assert hash(e) == hash(f)


def test_equality_to_a_subclass_is_symmetric():
    class Application(F_):
        pass

    args = (S_('f'), (S_('x'),))
    parent, child = F_[int](*args), Application(*args)

    assert parent != child
    assert child != parent


def test_instance_check():
    c = C_[int](2)
    assert isinstance(c, expressions.Constant)
    assert isinstance(c, expressions.Constant[int])
    assert issubclass(c.__class__, C_)
    assert c.type is int


def test_typecast_check():
    s = S_('a')
    s_float = s.cast(float)

    assert isinstance(s, expressions.Symbol)
    assert s.type is Unknown
    assert isinstance(s_float, expressions.Symbol)
    assert isinstance(s_float, expressions.Symbol[float])
    assert issubclass(s.__class__, S_)
    assert s_float.type is float
    assert s_float.name == 'a'


def test_fa_composition_symbols_correctly_propagated():
    fa1 = S_('fa1')
    fa2 = S_('fa2')
    fa3 = S_('fa3')
    a = S_('a')
    b = S_('b')
    c = S_('c')
    d = S_('d')
    e = S_('e')

    expression = fa1(a, fa2(b, fa3(c, d), e))
    expression_block = expressions.ExpressionBlock((
        fa1(a), fa2(b, fa3(c, d), e)
    ))

    for symbol in [a, b, c, d, e]:
        assert symbol in expression._symbols
        assert symbol in expression_block._symbols


def test_apply_unapply():
    a = C_(1)
    b = a.apply(*a.unapply())
    assert a is not b and a == b

    a = F_(S_('a'), (C_(1),))
    b = a.apply(*a.unapply())
    assert a is not b and a == b


def test_nested_existentials():
    x = S_('x')
    y = S_('y')
    P = S_('P')
    Q = S_('Q')

    exp = E_(x, E_(y, P(x) & Q(y)))

    assert exp._symbols == {Q, P}


def test_nested_universals():
    x = S_('x')
    y = S_('y')
    P = S_('P')
    Q = S_('Q')

    exp = U_(x, U_(y, P(x) & Q(y)))

    assert exp._symbols == {Q, P}


def test_fresh_symbol_subclass():
    class TestSymbol(expressions.Symbol):
        pass

    assert isinstance(TestSymbol.fresh(), TestSymbol)
    assert isinstance(TestSymbol[int].fresh(), TestSymbol[int])


def test_numpy_ufunc_no_qualname_repr():
    exp = C_(numpy.exp)
    repr(exp)


def test_type_printing_option():
    x = S_[int]('x')
    a = C_[str]('a')

    config.enable_expression_type_printing()
    assert repr(x) == "S{x: int}"
    assert repr(a) == "C{'a': str}"

    config.disable_expression_type_printing()
    assert repr(x) == "S{x}"
    assert repr(a) == "C{'a'}"


def test_change_type_clears_instance_attribute():
    """change_type must clear any instance 'type' attribute so that
    the class-level type (set by the class change) is not shadowed.
    FunctionApplication is the primary case because its __init__
    calls _verify_and_set_type which stores 'type' in __dict__."""
    from nl_expr.expressions import FunctionApplication, Symbol

    f = Symbol("f")
    x = Symbol("x")
    fa = FunctionApplication(f, (x,))

    assert fa.type is Unknown, (
        "FunctionApplication with no explicit type should default to Unknown"
    )

    fa.change_type(bool)

    assert fa.type is bool, (
        f"After change_type(bool), fa.type should be bool, got {fa.type}"
    )


def test_hash_computed_once_unless_it_can_change():
    class Counted:
        hashes = 0

        def __hash__(self):
            Counted.hashes += 1
            return 1

    expression = F_(S_('f'), (C_[Unknown](Counted(), verify_type=False),))
    hash(expression)
    hash(expression)
    assert Counted.hashes == 1
    assert '_hash' not in copy.copy(expression).__dict__

    # The cached value is not pickled: str hashes differ between processes.
    expression = F_(S_('f'), (S_('x'),))
    hash(expression)
    assert '_hash' not in pickle.loads(pickle.dumps(expression)).__dict__

    # A relation facts are added to, at any depth, is hashed again. It is a
    # direct argument here: CPython 3.14 keeps the hash of a stored tuple.
    class Growing(set):
        def __hash__(self):
            return len(self)

    relation = Growing()
    constant = C_[AbstractSet[int]](relation, verify_type=False)
    expression = logic.Negation(logic.Negation(constant))
    before = hash(expression)
    relation.add(1)
    assert hash(expression) != before


def test_subclass_checks_cached_per_class():
    class Local(expressions.Constant):
        pass

    checked = Local[float]
    classes = [Local[Tuple[(int,) * arity]] for arity in range(1, 200)]

    with mock.patch.object(
        expressions, 'is_leq_informative',
        wraps=expressions.is_leq_informative
    ) as compared:
        for class_ in classes * 2:
            issubclass(class_, checked)
        assert compared.call_count == 199


def test_instance_check_of_parametrised_subclass_of_parametrised_class():
    class Sub(expressions.Constant[int]):
        pass

    x = Sub[float](1.)
    assert isinstance(x, expressions.Constant[int])
    assert not issubclass(type(x), expressions.Constant[int])
    assert isinstance(x, expressions.Constant[int])


def test_copy_of_parametrised_symbol():
    symbol = S_[int]('x')
    assert copy.copy(symbol) == S_('x')

    expression = F_(S_('f'), (symbol,))
    assert copy.deepcopy(expression) == expression


def test_constant_type_verified_once():
    with mock.patch.object(
        expressions, 'type_validation_value',
        wraps=expressions.type_validation_value
    ) as verified:
        C_(1)
        C_[AbstractSet](frozenset())
    assert verified.call_count == 2


def test_included_functions_constants_kept():
    class Solver(Evaluator):
        def function_double(self, x: int) -> int:
            return 2 * x

    solver = Solver()
    double = solver.included_functions['double']
    assert solver.included_functions['double'] is double


def test_parametrised_classes_are_unique_not_nested_and_freed():
    class Local(expressions.Constant):
        pass

    assert Local[int] is Local[int]
    # Parametrising a parametrised class does not wrap it once more
    assert Local[int][int] is Local[int]
    assert Local[int][str] is Local[str]
    symbol = S_('x')
    for _ in range(1000):
        symbol.change_type(int)
        symbol.change_type(str)
    assert symbol.type is str

    reference = weakref.ref(Local[Tuple[int, str]])
    value = Local[int](1)
    value_class = weakref.ref(type(value))
    # Held to the end: a cache keeping value's class would outlive value
    checked = Local[object]
    assert isinstance(value, checked)
    # Matching it does not keep its class in the walker class's patterns
    ExpressionWalker().walk(value)
    del value
    gc.collect()
    assert reference() is None
    assert value_class() is None


def test_cast_keeps_optional_arguments():
    application = F_(S_('f'), (C_(1),), kwargs={'k': C_(2)})
    assert application.cast(int).kwargs == application.kwargs

    constant = C_[AbstractSet](1, verify_type=False, auto_infer_type=False)
    assert constant.cast(int).verify_type is False


def test_cast_inspects_no_signature():
    expression = F_(S_('f'), (S_('x'),))
    kept = expression.cast(int)  # builds the parametrised class
    with mock.patch.object(
        inspect, 'signature', wraps=inspect.signature
    ) as inspected:
        assert expression.cast(int) == kept
    assert inspected.call_count == 0


def test_cast_keyword():
    assert expressions.Keyword('ONE', 1).cast(float).word == 'ONE'


def test_cast_keeps_symbols_of_constant():
    constant = C_((S_('a'), S_('b')))
    cast = constant.cast(Tuple)
    assert cast is not constant
    assert cast._symbols == {S_('a'), S_('b')}


def test_cast_keeps_freshness_of_symbol():
    assert S_.fresh().cast(int).is_fresh
    assert not S_('a').cast(int).is_fresh
    assert S_(...).__is_pattern__ and S_(...).cast(int).__is_pattern__


def test_a_failed_assignment_keeps_the_symbol_and_its_place():
    from ..typed_symbol_table import TypedSymbolTable

    table = TypedSymbolTable()
    table[expressions.Symbol("a")] = expressions.Constant(1)
    table[expressions.Symbol("b")] = expressions.Constant(2)
    with pytest.raises(ValueError):
        table[expressions.Symbol("a")] = 3
    assert table[expressions.Symbol("a")] == expressions.Constant(1)
    table[expressions.Symbol("a")] = expressions.Constant(4)
    assert [s.name for s in table] == ["a", "b"]  # a keeps its place


def test_projection_leaves_the_symbols_of_its_operands():
    collection = expressions.Symbol("a")
    item = expressions.Symbol("i")
    projection = expressions.Projection(collection, item)
    assert projection._symbols == {collection, item}
    assert collection._symbols == {collection}
    assert item._symbols == {item}
