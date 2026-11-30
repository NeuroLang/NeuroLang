"""
A `Keyword` is declared by the solver that gives the word its meaning; it
is matched by identity, and evaluated as the constant it stands for.
"""
import copy
import pickle

import pytest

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


def test_a_keyword_has_a_word_and_a_meaning():
    assert TWICE.word == "TWICE_TEST" and TWICE.value is twice
    assert repr(TWICE) == "K{TWICE_TEST}"


def test_a_keyword_has_both_a_word_and_a_meaning():
    with pytest.raises(TypeError):
        Keyword("TWICE_TEST")


def test_a_keyword_is_not_the_one_of_the_same_word_elsewhere():
    assert Keyword("TWICE_TEST", twice) is not TWICE
    assert Keyword("TWICE_TEST", twice) == TWICE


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
    assert copy.deepcopy(TWICE) is TWICE
    assert copy.deepcopy(application).functor is TWICE
    unpickled = pickle.loads(pickle.dumps(TWICE))
    assert isinstance(unpickled, Keyword) and unpickled == TWICE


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
