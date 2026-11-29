"""
A predicate without arguments, written ``event``, is the atom ``event()``.
"""
import pytest

from nl_core.datalog import Fact, Implication
from nl_expr.exceptions import UnexpectedTokenError
from nl_expr.expressions import Constant, Symbol

from ..standard_syntax import parser
from .test_prob_body_parser import weak_eq

# (bare, with parentheses): each position of an atom
POSITIONS = [
    ("event :- a(x)", "event() :- a(x)"),
    ("event.", "event()."),
    ("event.\nq(x) :- a(x).", "event().\nq(x) :- a(x)."),
    ("  event.", "event()"),
    ("q :- event", "q() :- event()"),
    ("q(x) :- a(x), event", "q(x) :- a(x), event()"),
    ("q(x) :- event, a(x)", "q(x) :- event(), a(x)"),
    ("q(x) :- a(x), ~event", "q(x) :- a(x), ~event()"),
    ("q(x) :- a(x), ¬event", "q(x) :- a(x), ¬event()"),
    ("q :- a | b", "q() :- a() | b()"),
    ("q :- (a | b), c", "q() :- (a() | b()), c()"),
    ("q :- (a, x < 3)", "q() :- (a(), x < 3)"),
    ("q :- a & b", "q() :- a() & b()"),
    ("q(x) :- a(x), exists(y; event, b(y))",
     "q(x) :- a(x), exists(y; event(), b(y))"),
    ("q(p) :- PROB[event] = p", "q(p) :- PROB[event()] = p"),
    ("ans(p) :- PROB[event] = p", "ans(p) :- PROB[event()] = p"),
    ("ans[n](p) :- PROB[event] = p", "ans[n](p) :- PROB[event()] = p"),
    ("q(p) :- PROB[a | b] = p", "q(p) :- PROB[a() | b()] = p"),
    ("q(p) :- PROB[a, ~b] = p", "q(p) :- PROB[a(), ~b()] = p"),
    ("q(p) :- PROB[a(x) // event] = p", "q(p) :- PROB[a(x) // event()] = p"),
    ("q(p) :- PROB[event // a(x)] = p", "q(p) :- PROB[event() // a(x)] = p"),
    ("q(p) :- PROB[a(x) | event, x < 3] = p".replace(", x < 3", ""),
     "q(p) :- PROB[a(x) | event()] = p"),
    ("q(p) :- MARG[event] = p", "q(p) :- MARG[event()] = p"),
    ("PROB[event] :- a(x)", "PROB[event()] :- a(x)"),
    ("q :- a // b", "q() :- a() // b()"),
    ("q(e) :- EXPECT[x | a(x), event] = e",
     "q(e) :- EXPECT[x | a(x), event()] = e"),
    ("q(e) :- EXPECT[x | a(x) // event] = e",
     "q(e) :- EXPECT[x | a(x) // event()] = e"),
    ("q(p) :- PROB[COUNT(x) >= 2 | a(x), event] = p",
     "q(p) :- PROB[COUNT(x) >= 2 | a(x), event()] = p"),
    ("q(p) :- PROB[COUNT(x) >= 2 | a(x), event // b] = p",
     "q(p) :- PROB[COUNT(x) >= 2 | a(x), event() // b()] = p"),
    ("0.3 :: event", "0.3 :: event()"),
    ("p :: event", "p :: event()"),
    ("`event` :- a", "`event`() :- a()"),
]


@pytest.mark.parametrize("bare, parenthesised", POSITIONS)
def test_bare_atom_is_the_atom_with_parentheses(bare, parenthesised):
    assert weak_eq(parser(bare), parser(parenthesised))


def test_the_bare_atom_is_a_nullary_application():
    [rule] = parser("event :- a(x)").formulas
    assert isinstance(rule, Implication)
    assert rule.consequent == Symbol("event")()
    assert rule.antecedent.formulas == (Symbol("a")(Symbol("x")),)
    [fact] = parser("event.").formulas
    assert fact == Fact(Symbol("event")())


def test_an_argument_is_never_an_atom():
    [rule] = parser("q(x) :- a(x, y), b(y)").formulas
    assert rule.antecedent.formulas == (
        Symbol("a")(Symbol("x"), Symbol("y")), Symbol("b")(Symbol("y")),
    )
    [rule] = parser("q(x) :- a(x, 'c', 3), b(f(x), x + 1, -2)").formulas
    x = Symbol("x")
    assert rule.antecedent.formulas[0] == Symbol("a")(x, Constant("c"), Constant(3))
    assert rule.antecedent.formulas[1].args[0] == Symbol("f")(x)
    assert rule.antecedent.formulas[1].args[2] == Constant(-2)


@pytest.mark.parametrize("code", [
    "ans(x) :- a(x)", "ans[n](x) :- a(x)", "q(p) :- PROB[a(x)] = p",
    "q(x, count(y)) :- a(x, y)", "q(x) :- a(x), (x < 3)",
    "q(x) :- exists(y; a(x, y))", "f := 3", "f(x) := x", "0.3 :: a(1)",
    "q(x) :- AGGREGATE[x](a(x, y) @ count(y)) = n",
])
def test_keywords_and_other_forms_stay_without_nullary_atoms(code):
    assert "()" not in str(parser(code)).replace("PROB}}()", "").replace(
        "ans}}()", ""
    )


def test_a_call_after_the_bare_atom_is_an_application():
    # `event (a)` has always been the application of event to a
    [rule] = parser("q :- event(a)").formulas
    assert rule.antecedent.formulas == (Symbol("event")(Symbol("a")),)


def test_a_fact_without_arguments_needs_its_dot():
    # without it, a forgotten "," or ":-" would silently be a fact
    with pytest.raises(UnexpectedTokenError):
        parser("event")
    with pytest.raises(UnexpectedTokenError):
        parser("q(x) :- a(x) event")


@pytest.mark.parametrize("code, name", [
    ("ans :- a(x)", "ans"),
    ("ans(p) :- RESAMPLE[b](event) = p", "event"),
    ("event :: 0.3 :- a", "event"),
    ("event :~: 0.3 :- a", "event"),
    ("event ^ 0.3 :- a", "event"),
])
def test_where_parentheses_are_required_the_error_names_the_fix(code, name):
    with pytest.raises(UnexpectedTokenError, match=rf"write {name}\(\) for a"):
        parser(code)
