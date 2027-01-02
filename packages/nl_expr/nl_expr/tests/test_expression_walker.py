import gc
import weakref
from collections import defaultdict
from pytest import raises

from .. import expression_walker
from .. import expressions

from typing import Callable, AbstractSet, Tuple

S_ = expressions.Symbol
C_ = expressions.Constant
F_ = expressions.FunctionApplication


def test_symbol_table_as_parameter():
    symbol_table = expressions.TypedSymbolTable()
    solver = expression_walker.TypedSymbolTableEvaluator(symbol_table)
    s = S_('S1')
    c = C_[str]('S')
    symbol_table[s] = c
    assert solver.symbol_table[s] is c


def test_expression_evaluator():
    ebe = expression_walker.ExpressionBasicEvaluator()
    a = C_(1)
    b = C_(2)

    c = ebe.walk(a + b)
    assert isinstance(c, C_[int])
    assert c.value == 3


def test_evaluating_embedded_functions():
    class Walker(
        expression_walker.ExpressionBasicEvaluator,
        expression_walker.TypedSymbolTableEvaluator
    ):
        def function_add_set(self, a: AbstractSet[int]) -> int:
            return sum(a)

        def function_add_tuple(self, a: Tuple[int, int]) -> int:
            return sum(a)

    a = C_[AbstractSet[int]](frozenset(
        C_[int](i) for i in range(3)
    ))

    w = Walker()
    f = S_[Callable[[AbstractSet[int]], int]]('add_set')

    assert f in w.symbol_table
    assert isinstance(w.symbol_table[f], expressions.Constant)
    assert w.symbol_table[f].value == w.function_add_set

    res = w.walk(F_[int](f, (a,)))
    assert res.value == 3

    f = S_[Callable[[AbstractSet[int]], int]]('add_tuple')
    a = C_[Tuple[int, int, int]](tuple(
        C_[int](i) for i in range(3)
    ))

    res = w.walk(F_[int](f, (a,)))
    assert res.value == 3


def test_pattern_walker_wrong_args():
    with raises(TypeError):
        class PM(expression_walker.PatternWalker):
            @expression_walker.add_match(
                F_(...)
            )
            def __(self, expression):
                return expression


def test_symbol_table_scopes():
    symbol_table = expressions.TypedSymbolTable()
    solver = expression_walker.TypedSymbolTableEvaluator(symbol_table)
    s = S_('S1')
    c = C_[str]('S')
    symbol_table[s] = c
    assert solver.symbol_table[s] is c
    solver.push_scope()
    assert len(solver.symbol_table) == 0
    assert solver.symbol_table[s] == c
    assert symbol_table.is_own(s) and not solver.symbol_table.is_own(s)
    solver.pop_scope()
    assert solver.symbol_table[s] is c
    with raises(expressions.NeuroLangException):
        solver.pop_scope()
        solver.pop_scope()


def test_a_guard_reads_the_symbol_table():
    @expression_walker.SymbolTableGuard
    def is_defined(expression, symbol_table):
        return expression in symbol_table

    class Base(expression_walker.PatternWalker):
        @expression_walker.add_match(S_, lambda s: s.name == "b")
        def b(self, symbol):
            return "b"

    class Walker(expression_walker.SymbolTablePatternWalker, Base):
        def __init__(self, symbol_table):
            self.symbol_table = symbol_table

        @expression_walker.add_match(S_, is_defined)
        def defined(self, symbol):
            return "defined"

        @expression_walker.add_match(S_("c"))
        def c(self, symbol):
            return "c"

    walker = Walker({S_("a"): C_(1)})
    assert walker.walk(S_("a")) == "defined"
    assert walker.walk(S_("b")) == "b"
    assert walker.walk(S_("c")) == "c"
    walker.symbol_table[S_("b")] = C_(2)
    assert walker.walk(S_("b")) == "defined"


def test_entry_point_walker():
    class PM(expression_walker.EntryPointPatternWalker):
        @expression_walker.add_entry_point_match(F_(S_('start'), ...))
        def entry_point(self, expression):
            return expression.functor(*(
                self.walk(arg) for arg in expression.args
            ))

        @expression_walker.add_match(F_)
        def __(self, expression):
            return expression

    pm = PM()

    exp_correct = S_('start')(S_('a')())
    exp_wrong = S_('end')(S_('a')())

    res = pm.walk(exp_correct)
    assert res == exp_correct

    with raises(expressions.NeuroLangException):
        pm.walk(exp_wrong)

    class PM2(PM):
        @expression_walker.add_entry_point_match(
            F_,
            lambda x: x.functor == S_('pre_start')
        )
        def entry_point(self, expression):
            return expression.functor(*(
                self.walk(arg) for arg in expression.args
            ))

    pm2 = PM2()

    exp_pre_correct = S_('pre_start')(S_('a')())
    res = pm2.walk(exp_pre_correct)

    assert res == exp_pre_correct

    with raises(expressions.NeuroLangException):
        pm2.walk(exp_correct)

    with raises(
        expressions.NeuroLangException, match="Entry point not declared"
    ):

        class PM3(expression_walker.EntryPointPatternWalker):
            @expression_walker.add_match(F_)
            def __(self, expression):
                return expression

        PM3()


def test_chained_walker():
    class WalkerA(expression_walker.ExpressionWalker):
        @expression_walker.add_match(S_("A"))
        def match_a(self, expression):
            return S_("B")

    class WalkerB(expression_walker.ExpressionWalker):
        @expression_walker.add_match(S_("A"))
        def match_a(self, expression):
            return S_("Q")

        @expression_walker.add_match(S_("B"))
        def match_a(self, expression):
            return S_("C")

    walker = expression_walker.ChainedWalker(WalkerA, WalkerB)
    exp = S_("A")
    res = walker.walk(exp)
    assert res == S_("C")


def test_convert_to_lambda():
    add = C_(lambda x, y: x + y)
    func = add(S_('x'), C_(1))

    fa2pl = expression_walker.FunctionApplicationToPythonLambda()

    l0, args = fa2pl.walk(func)
    assert l0(x=3) == 4
    assert args == {'x'}

    func = add(S_('x'), S_('y'))
    l1, args = fa2pl.walk(func)
    assert l1(x=3, y=1) == 4
    assert args == {'x', 'y'}

    sub = C_(lambda x, y: x - y)
    func = sub(add(S_('x'), C_(1)), C_(2))
    l2, args = fa2pl.walk(func)
    assert l2(x=3) == 2
    assert args == {'x'}

    one = C_(lambda: 1)
    func = sub(add(S_('x'), one()), C_(2))
    l3, args = fa2pl.walk(func)
    assert l3(x=3) == 2
    assert args == {'x'}


def test_convert_to_lambda_keeps_nothing_alive():
    class Owner:
        def identity(self, x):
            return x

    owner = Owner()
    reference = weakref.ref(owner)
    func = C_(owner.identity)(S_('x'))
    fa2pl = expression_walker.FunctionApplicationToPythonLambda()
    lambda_, _ = fa2pl.walk(func)
    assert lambda_(x=3) == 3

    del owner, func, lambda_, _
    gc.collect()

    assert reference() is None


def test_expression_walker_keep_fresh():
    s = S_.fresh()
    assert s.is_fresh
    walker = expression_walker.ExpressionWalker()
    result = walker.walk(s)
    assert result is s


def test_replace_expression_maintains_symbol_fresh():
    s = S_.fresh()
    assert s.is_fresh
    replacer = expression_walker.ReplaceExpressionWalker({})
    result = replacer.walk(s)
    assert result is s


def test_replace_expression_with_tuple():
    s1 = S_.fresh()
    s2 = S_.fresh()
    s3 = S_("s3")
    replacer = expression_walker.ReplaceExpressionWalker({s1: s3})
    result = replacer.walk((s2, (s1, s2)))
    assert isinstance(result, Tuple)
    assert result[0] is s2 and result[0].is_fresh
    assert isinstance(result[1], Tuple)
    assert result[1][0] == s3
    assert result[1][1] is s2 and result[1][1].is_fresh


def test_replace_expression_leaves_a_tuple_of_plain_values():
    """As in the value of a region of the session."""
    application = expressions.FunctionApplication(S_("f"), (1, 2))
    replacer = expression_walker.ReplaceExpressionWalker({S_("s"): S_("t")})

    assert replacer.walk(application) is application


def test_resolve_symbol_mixin():
    class ResolveSymbols(
        expression_walker.ResolveSymbolMixin,
        expression_walker.ExpressionWalker
    ):
        def __init__(self, symbol_table):
            self.symbol_table = symbol_table

    rs = ResolveSymbols({S_('a'): C_('a')})

    assert rs.walk(S_('a')) == C_('a')
    assert rs.walk(S_('b')) == S_('b')

    symbol_table = defaultdict(lambda: C_(0))
    symbol_table[S_('a')] = C_('a')
    rs = ResolveSymbols(symbol_table)

    assert rs.walk(S_('a')) == C_('a')
    assert rs.walk(S_('b')) == C_(0)


def test_typed_statement_does_not_change_the_value_it_reads():
    solver = expression_walker.TypedSymbolTableEvaluator()
    solver.walk(expressions.Statement(S_('a'), C_[int](3)))
    value = solver.symbol_table['a']

    res = solver.walk(expressions.Statement[float](S_('b'), S_('a')))

    assert res.lhs.type is float
    assert solver.symbol_table['b'].type is float
    assert value.type is int and solver.symbol_table['a'] is value
    del solver.symbol_table['a']


def test_replace_variables_keeps_the_predicate_of_an_atom():
    b, y, R = S_('b'), S_('y'), S_('R')
    replacer = expression_walker.ReplaceVariables({b: y})

    assert replacer.walk(F_(b, (b,))) == F_(b, (y,))
    assert replacer.walk(F_(R, (F_(b, (b,)),))) == F_(R, (F_(b, (y,)),))
    atom = F_(b, (R,))
    assert replacer.walk(atom) is atom


def test_replace_symbols_by_constants_returns_what_it_did_not_change():
    a, b = S_[int]('a'), S_[int]('b')
    walker = expression_walker.ReplaceSymbolsByConstants({a: C_(1)})
    for value in (C_((1, 2)), C_(frozenset({1, 2}))):
        assert walker.walk(value) is value
    assert walker.walk(C_[Tuple[int, int]]((a, b))) == C_((C_(1), b))
    assert walker.walk(C_(frozenset({a}))) == C_(frozenset({C_(1)}))
