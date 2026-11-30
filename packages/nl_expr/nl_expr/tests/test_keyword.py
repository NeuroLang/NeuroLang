"""
A `Keyword` is registered once per word, at run time, by the front-end or
the solver that gives the word its meaning; it is then always the same
object, matched by identity, and evaluated as the constant it stands for.
"""
import pickle

import pytest

from ..exceptions import NeuroLangException
from ..expression_walker import (
    ExpressionWalker,
    PatternWalker,
    ReplaceExpressionWalker,
    add_match,
)
from ..expressions import Constant, FunctionApplication, Keyword, Symbol


def twice(x: int) -> int:
    return 2 * x


TWICE = Keyword("TWICE_TEST", twice)


def test_a_word_is_one_keyword():
    assert Keyword("TWICE_TEST") is TWICE
    assert Keyword("TWICE_TEST", twice) is TWICE
    assert TWICE.word == "TWICE_TEST" and TWICE.value is twice


def test_a_word_has_one_meaning():
    with pytest.raises(NeuroLangException, match="already"):
        Keyword("TWICE_TEST", abs)


def test_an_unregistered_word_is_not_a_keyword():
    with pytest.raises(NeuroLangException, match="not a keyword"):
        Keyword("NOT_REGISTERED_TEST")


def test_a_keyword_is_the_constant_it_stands_for():
    assert TWICE == Constant(twice)
    assert hash(TWICE) == hash(Constant(twice))
    assert TWICE(Symbol("x")).functor is TWICE


def test_walkers_and_pickling_keep_the_keyword():
    x, y = Symbol("x"), Symbol("y")
    application = TWICE(x)
    assert ExpressionWalker().walk(application).functor is TWICE
    replaced = ReplaceExpressionWalker({x: y}).walk(application)
    assert replaced.functor is TWICE and replaced.args == (y,)
    assert TWICE.apply(*TWICE.unapply()) is TWICE
    assert pickle.loads(pickle.dumps(TWICE)) is TWICE


def test_a_pattern_tells_a_keyword_from_its_constant():
    class Walker(PatternWalker):
        @add_match(FunctionApplication(Keyword, ...))
        def keyword(self, application):
            return "keyword"

        @add_match(FunctionApplication)
        def other(self, application):
            return "other"

    assert Walker().walk(TWICE(Symbol("x"))) == "keyword"
    assert Walker().walk(Constant(twice)(Symbol("x"))) == "other"


def test_a_reloaded_definition_keeps_the_keyword():
    def twice(x: int) -> int:
        return 2 * x

    # a function defined again, as a reloaded module defines it
    twice.__qualname__ = globals()["twice"].__qualname__
    assert Keyword("TWICE_TEST", twice) is TWICE
