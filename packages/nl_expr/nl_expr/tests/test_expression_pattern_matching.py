from pytest import mark, raises
import typing

from .. import expressions
from ..expression_pattern_matching import (
    PatternMatcher, add_match, NeuroLangPatternMatchingNoMatch,
    UndeterminedType
)
from ..expressions import Projection, Statement, Query

C_ = expressions.Constant
S_ = expressions.Symbol
F_ = expressions.FunctionApplication

example_expressions = dict(
    c_int=C_[int](1),
    c_str=C_[str]('a'),
    s_a=S_[str]('a'),
    d_a=Statement(S_('a'), C_[int](2)),
    f_d=F_(C_(lambda x: 2 * x), (C_[int](2), )),
    q_a=Query(S_('a'), F_(C_(lambda x: x % 2 == 0), (C_[int](2), ))),
    t_a=C_((C_[float](1.), S_('a'))),
    t_b=C_((C_[str]('a'), S_('a'))),
    t_c=C_((1, 2)),
    p_a=Projection(C_((C_[str]('a'), S_('a'))), C_[int](1)),
)


def test_construction():
    pm = PatternMatcher()
    assert isinstance(pm, PatternMatcher)


def test_simple_type_inheritance():
    class PM(PatternMatcher[int]):
        pass

    assert PM.type is int


def test_multiple_type_inheritance():
    class PM0(PatternMatcher):
        pass

    class PM(PatternMatcher[int], PM0[int]):
        pass

    assert PM.type is int


def test_undetermined_type_inheritance():
    class PM(PatternMatcher[int], PatternMatcher[float]):
        pass

    assert PM.type is UndeterminedType


def test_default():
    class PM(PatternMatcher):
        @add_match(...)
        def _(self, expression):
            return expression

    pm = PM()

    for e in example_expressions.values():
        assert pm.match(e) is e


def test_match_expression_type():
    class PM(PatternMatcher):
        @add_match(expressions.Constant)
        def _(self, expression):
            return expression

    pm = PM()

    for e in example_expressions.values():
        if isinstance(e, expressions.Constant):
            assert pm.match(e) is e
        else:
            with raises(NeuroLangPatternMatchingNoMatch):
                pm.match(e)


def test_match_expression_type_param():
    class PM(PatternMatcher):
        @add_match(expressions.Constant[typing.AbstractSet])
        def __(self, expression):
            return 1

        @add_match(expressions.Constant[int])
        def _(self, expression):
            return 2

        @add_match(expressions.Constant)
        def ___(self, expression):
            return 3

    pm = PM()

    assert pm.match(C_(set())) == 1
    assert pm.match(C_(1)) == 2
    assert pm.match(C_('a')) == 3


def test_match_expression():
    class PM(PatternMatcher):
        @add_match(expressions.Constant[int](...))
        def _(self, expression):
            return expression

    pm = PM()

    for e in example_expressions.values():
        if isinstance(e, expressions.Constant) and e == 1:
            assert pm.match(e) is e
        else:
            with raises(NeuroLangPatternMatchingNoMatch):
                pm.match(e)


def test_match_expression_value():
    class PM(PatternMatcher):
        @add_match(expressions.Constant[int](...))
        def _(self, expression):
            return expression

        @add_match(Statement(..., expressions.Constant[int](...)))
        def __(self, expression):
            return expression

        @add_match(Query(..., expressions.FunctionApplication))
        def ___(self, expression):
            return expression

    pm = PM()

    for k, e in example_expressions.items():
        if k in ('c_int', 'd_a', 'q_a'):
            assert pm.match(e) is e
        else:
            with raises(NeuroLangPatternMatchingNoMatch):
                pm.match(e)


def test_match_expression_tuple():
    class PM(PatternMatcher):
        @add_match(
            expressions.Constant[typing.Tuple[int, int]](...)
        )
        def ___(self, expression):
            return expression

        @add_match(
            expressions.Constant((expressions.Constant[float](...), ))
        )
        def __(self, expression):
            return False

        @add_match(
            expressions.Constant((expressions.Constant[float](...), ...))
        )
        def _(self, expression):
            return expression

    pm = PM()

    for k, e in example_expressions.items():
        if k == 't_a':
            assert pm.match(e) is e
        elif k == 't_c':
            assert pm.match(e) is e
        else:
            with raises(NeuroLangPatternMatchingNoMatch):
                pm.match(e)


def test_pattern_matching_parametric_type():
    T = typing.TypeVar('T')

    class PM(PatternMatcher[T]):
        @add_match(expressions.Constant[T])
        def _(self, expression):
            return expression

        @add_match(
            expressions.FunctionApplication(..., (expressions.Constant[T], ))
        )
        def __(self, expression):
            return expression

        @add_match(expressions.Constant)
        def ___(self, expression):
            return expression

    pm_int = PM[int]
    assert pm_int.__patterns__[0][0] == expressions.Constant[int]
    assert isinstance(
        pm_int.__patterns__[1][0], expressions.FunctionApplication
    )
    assert pm_int.__patterns__[1][0].args[0] is expressions.Constant[int]
    assert pm_int.__patterns__[2][0] == expressions.Constant


def test_pattern_matching_wrong_args():
    with raises(TypeError):
        class PM(PatternMatcher):
            @add_match(
                expressions.FunctionApplication(...)
            )
            def __(self, expression):
                return expression


class _Dispatch(PatternMatcher):
    @add_match(S_)
    def symbol(self, expression):
        return 'symbol'

    @add_match(C_[str])
    def string(self, expression):
        return 'string'

    @add_match(C_, lambda expression: expression.value == 1)
    def one(self, expression):
        return 'one'

    @add_match((..., ...))
    def pair(self, expression):
        return 'pair'

    @add_match(...)
    def anything(self, expression):
        return 'anything'


def _dispatched(pm):
    return [
        pm.match(e)
        for e in (S_('a'), C_[str]('a'), C_[int](1), C_[int](2), (1, 2))
    ]


def test_match_tries_only_the_patterns_the_class_does_not_rule_out():
    """The patterns tried for an expression are those its class does not
    rule out, in their order: the first that matches is the one it was
    when every pattern was tried."""
    pm = _Dispatch()
    assert _dispatched(pm) == ['symbol', 'string', 'one', 'anything', 'pair']
    assert [
        p.action.__name__ for p in pm._candidate_patterns(C_[int](2))
    ] == ['string', 'one', 'anything']
    assert [
        p.action.__name__ for p in pm._candidate_patterns((1, 2))
    ] == ['pair', 'anything']
    assert [p.action.__name__ for p in pm.patterns] == [
        'symbol', 'string', 'one', 'pair', 'anything'
    ]


def test_a_subclass_made_after_its_base_matched_has_its_own_patterns():
    _dispatched(_Dispatch())

    class Integers(_Dispatch):
        @add_match(C_[int])
        def integer(self, expression):
            return 'integer'

    assert _dispatched(Integers()) == [
        'symbol', 'string', 'integer', 'integer', 'pair'
    ]
    assert _dispatched(_Dispatch())[2:4] == ['one', 'anything']


def test_match_logs_what_it_matched_and_matches_the_same(caplog):
    with caplog.at_level(
        'DEBUG', logger='nl_expr.expression_pattern_matching'
    ):
        assert _dispatched(_Dispatch()) == [
            'symbol', 'string', 'one', 'anything', 'pair'
        ]
    assert 'MATCH' in caplog.text and 'NOMATCH' in caplog.text


class _SubclassOfParametrised(C_[str]):
    pass


def test_a_subclass_of_a_parametrised_class_matches_its_pattern():
    assert _Dispatch().match(_SubclassOfParametrised('a')) == 'string'


_PATTERNS = (
    ..., C_, S_, F_, expressions.Expression, expressions.Definition,
    C_[int], C_[str], C_[float], S_[str], _SubclassOfParametrised,
    C_(...), C_[int](...), C_[int](1), C_[str]('a'), S_(...), S_('a'),
    S_[str]('a'), F_(..., ...), F_(C_, ...), F_(..., (C_[int], )),
    F_[int](..., ...), Statement(S_, C_[int]), Query(..., F_),
    Projection(C_[typing.Tuple](...), C_[int](1)),
    C_[typing.Tuple[float, str]]((C_[float](...), S_[str](...))),
    C_[typing.Tuple](...), (), (...,), (..., ...), (C_[int], S_),
    (1, (..., C_[str])), 'a', 1,
)

_MATCHED = tuple(example_expressions.values()) + (
    S_('a'), C_[int](2), C_[str]('b'), _SubclassOfParametrised('a'),
    (), (1,), (1, 2), (C_[int](1), S_('a')), (1, (2, C_[str]('a'))),
    'a', 1, None,
)


@mark.parametrize('pattern', _PATTERNS, ids=repr)
def test_match_agrees_with_pattern_match(pattern):
    """The compiled check used by ``match`` answers as ``pattern_match``."""
    class Only(PatternMatcher):
        @add_match(pattern)
        def matched(self, expression):
            return True

    pm = Only()
    for expression in _MATCHED:
        try:
            matched = pm.match(expression)
        except NeuroLangPatternMatchingNoMatch:
            matched = False
        assert matched == bool(pm.pattern_match(pattern, expression)), (
            expression
        )


@mark.parametrize('method, pattern, expression', [
    ('pattern_match', C_[int], C_[str]('a')),
    ('pattern_match_expression', S_('a'), S_('b')),
    ('pattern_match_expression_parameters', S_('a'), S_('b')),
    ('pattern_match_tuple', (1,), (2,)),
    ('pattern_match_expression_tuple', S_[tuple]('a'), S_[tuple]('b')),
])
def test_match_asks_the_pattern_match_of_a_class_that_has_its_own(
    method, pattern, expression
):
    def matched(self, expression):
        return 'matched'

    Anything = type(PatternMatcher)('Anything', (PatternMatcher,), {
        'matched': add_match(pattern)(matched),
        method: lambda self, *args: True,
    })

    class Inherits(Anything):
        pass

    assert Anything().match(expression) == 'matched'
    assert Inherits().match(expression) == 'matched'


def test_match_rejects_a_nested_class_that_is_not_of_expressions():
    class Nested(PatternMatcher):
        @add_match(F_(int, ...))
        def matched(self, expression):
            return True

    pm = Nested()
    expression = example_expressions['f_d']
    with raises(ValueError):
        pm.pattern_match(F_(int, ...), expression)
    with raises(ValueError):
        pm.match(expression)


def test_match_fails_on_a_tuple_typed_pattern_as_pattern_match():
    pattern = C_[tuple](...)

    class Only(PatternMatcher):
        @add_match(pattern)
        def matched(self, expression):
            return True

    pm = Only()
    expression = C_[tuple](...)
    with raises(AttributeError):
        pm.pattern_match(pattern, expression)
    with raises(AttributeError):
        pm.match(expression)


class _EqualTo:
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return other == self.value


@mark.parametrize('equal', [(2, 3), (4,)])
def test_match_compares_a_nested_tuple_as_pattern_match(equal):
    pattern = (1, (2, 3))

    class Nested(PatternMatcher):
        @add_match(pattern)
        def matched(self, expression):
            return True

        @add_match(...)
        def other(self, expression):
            return False

    pm = Nested()
    expression = (1, _EqualTo(equal))
    assert pm.match(expression) is (equal == (2, 3))
    assert pm.pattern_match(pattern, expression) is (equal == (2, 3))
