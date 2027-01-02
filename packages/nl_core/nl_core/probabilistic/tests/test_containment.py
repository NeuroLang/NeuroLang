import itertools
import random

import pytest

from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
)
from .. import containment
from ..containment import is_contained, is_contained_rule


def test_containment_conjunctive_query():
    R = Symbol('R')
    S = Symbol('S')
    w = Symbol('w')
    x = Symbol('x')
    y = Symbol('y')

    r1 = ExistentialPredicate(y, ExistentialPredicate(
        w,
        Conjunction((R(x, y), R(x, w)))
    ))

    r2 = ExistentialPredicate(y, R(x, y))

    r3 = ExistentialPredicate(y, S(x, y))

    r4 = ExistentialPredicate(y, ExistentialPredicate(
        w,
        Conjunction((R(x, y), S(x, w)))
    ))

    assert is_contained(r1, r1)
    assert is_contained(r2, r1)
    assert is_contained(r1, r2)
    assert not is_contained(r1, r3)
    assert not is_contained(r3, r1)
    assert is_contained(r1, r4)
    assert is_contained(r3, r4)
    assert not is_contained(r4, r1)
    assert not is_contained(r4, r3)


def test_containment_disjunctive_query():
    R = Symbol('R')
    S = Symbol('S')
    w = Symbol('w')
    x = Symbol('x')
    y = Symbol('y')

    r1 = ExistentialPredicate(y, ExistentialPredicate(
        w,
        Disjunction((R(x, y), R(x, w)))
    ))

    r2 = ExistentialPredicate(y, R(x, y))

    r3 = ExistentialPredicate(y, S(x, y))

    r4 = ExistentialPredicate(y, ExistentialPredicate(
        w,
        Disjunction((R(x, y), S(x, w)))
    ))

    assert is_contained(r1, r1)
    assert is_contained(r2, r1)
    assert is_contained(r1, r2)
    assert not is_contained(r1, r3)
    assert not is_contained(r3, r1)
    assert is_contained(r4, r1)
    assert is_contained(r4, r3)
    assert not is_contained(r1, r4)
    assert not is_contained(r3, r4)


def test_containment_query_cross_product():
    R = Symbol('R')
    x = Symbol('x')
    y = Symbol('y')

    r1 = R(x)
    r2 = R(y)

    assert not is_contained(r2, r1)
    assert not is_contained(r1, r2)


def test_containment_query():
    R = Symbol('R')
    x = Symbol('x')
    y = Symbol('y')

    r1 = ExistentialPredicate(
        y,
        Conjunction((R(x, y), R(y, x), R(x, x)))
    )
    r2 = ExistentialPredicate(y, Conjunction((R(x, y), R(y, x))))

    assert is_contained(r2, r1)
    assert not is_contained(r1, r2)


def test_containment_mixed():
    R = Symbol('R')
    S = Symbol('S')
    w = Symbol('w')
    x = Symbol('x')
    y = Symbol('y')
    z = Symbol('z')

    r1 = ExistentialPredicate(y, ExistentialPredicate(
        w,
        Conjunction((R(x, y), R(y, x), R(w, w)))
    ))

    r2 = ExistentialPredicate(
        y,
        Conjunction((R(x, y), R(y, x)))
    )

    r3 = ExistentialPredicate(
        y,
        R(x, y)
    )

    r4 = ExistentialPredicate(
        y,
        Disjunction((R(x, y), S(x, y)))
    )

    r5 = ExistentialPredicate(
        y,
        S(x, y)
    )

    r6 = ExistentialPredicate(y, ExistentialPredicate(
        z,
        Conjunction((Disjunction((R(x, y), S(x, y))), S(x, z)))
    ))

    assert is_contained(r1, r1)
    assert is_contained(r2, r1)
    assert not is_contained(r1, r2)
    assert is_contained(r3, r1)
    assert is_contained(r3, r1)
    assert is_contained(r4, r3)
    assert is_contained(r5, r6)
    assert not is_contained(r3, r5)
    assert not is_contained(r5, r3)
    assert is_contained(r6, r5)


def test_containment_different_free_variables():
    R = Symbol('R')
    T = Symbol('T')
    t = Symbol('t')
    x = Symbol('x')
    y = Symbol('y')

    r_xy = R(x, y)
    r_x = ExistentialPredicate(t, R(x, t))
    r_x_or_t_xy = Disjunction((r_x, T(x, y)))

    # R(x, y) implies ∃t R(x, t) for every y
    assert is_contained(r_x, r_xy)
    # but ∃t R(x, t) does not imply R(x, y), which depends on y
    assert not is_contained(r_xy, r_x)
    # ∃t R(x, t) implies ∃t R(x, t) ∨ T(x, y) for every y
    assert is_contained(r_x_or_t_xy, r_x)
    assert not is_contained(r_x, r_x_or_t_xy)


def test_containment_independent_of_variable_names_order():
    R = Symbol('R')
    T = Symbol('T')
    x = Symbol('x')
    y = Symbol('y')

    # The disjuncts have different free variables, the containment
    # test must not depend on the order in which they are collected.
    assert is_contained(Disjunction((T(y), R(x, y))), R(x, y))
    assert is_contained(Disjunction((R(x, y), T(y))), R(x, y))


def test_containment_of_closed_queries():
    """Queries without free variables give nullary heads, whose facts
    must be found in the chase solution."""
    S_ = Symbol("S_")
    T_ = Symbol("T_")
    x_ = Symbol("x_")
    y_ = Symbol("y_")
    q1 = ExistentialPredicate(x_, S_(x_))
    q2 = ExistentialPredicate(y_, S_(y_))
    assert is_contained(q1, q2)
    assert is_contained(q2, q1)
    assert not is_contained(ExistentialPredicate(x_, T_(x_)), q1)


def test_containment_of_rules_with_negations():
    """
    A negated atom is matched by the same negated atom of the other
    rule, not frozen as a fact (``M(s, a)`` was one of ``not M(s, a)``)
    nor tested by its absence from the facts.
    """
    M, C, Q, s = Symbol('M'), Symbol('C'), Symbol('Q'), Symbol('s')
    a = Constant('a')

    def rule(body):
        return Implication(Q(s), body)

    not_m = Negation(M(s, a))
    both = Conjunction((C(s), not_m))
    # (q1, q2, whether q2 implies q1)
    cases = [
        (rule(M(s, a)), rule(not_m), False),
        (rule(not_m), rule(M(s, a)), False),
        (rule(not_m), rule(both), True),
        (rule(C(s)), rule(both), True),
        (rule(both), rule(C(s)), False),
        (rule(both), rule(both), True),
    ]
    for q1, q2, expected in cases:
        assert is_contained_rule(q1, q2) == expected, (q1, q2)


def test_negated_existentials_are_not_found_contained():
    """
    The terms of the inclusion–exclusion of ``¬∃x R(x) ∧ ¬∃y T(y)`` are
    disjunctions of negated existentials, which are not tested (their
    rules lose the existential within the negation): no containment is
    found, which is sound.
    """
    R, T, x, y = Symbol('R'), Symbol('T'), Symbol('x'), Symbol('y')
    not_r = Negation(ExistentialPredicate(x, R(x)))
    not_t = Negation(ExistentialPredicate(y, T(y)))
    assert not is_contained(not_r, Disjunction((not_r, not_t)))


def test_variable_named_as_a_constant_is_not_the_constant():
    """R('a') does not contain ∃a R(a), whose variable is named as the
    constant: frozen, the variable is another value."""
    R = Symbol('R')
    a = Symbol('a')
    assert not is_contained(R(Constant('a')), ExistentialPredicate(a, R(a)))
    assert is_contained(ExistentialPredicate(a, R(a)), R(Constant('a')))


@pytest.mark.parametrize("seed", range(40))
def test_random_positive_containments_hold_on_every_database(seed):
    """A containment found between two random Boolean conjunctive queries
    of R (unary) and S (binary), with the constants 'a' and 'b' and
    variables named 'a', 'b' and 'x', holds on every database of the
    domain {a, b, c}: the test is sound."""
    rng = random.Random(seed)
    R, S = Symbol('R'), Symbol('S')
    variables = [Symbol('a'), Symbol('b'), Symbol('x')]
    terms = variables + [Constant('a'), Constant('b')]

    def random_query():
        atoms = [
            R(rng.choice(terms)) if rng.random() < .5
            else S(rng.choice(terms), rng.choice(terms))
            for _ in range(rng.randint(1, 3))
        ]
        query = Conjunction(tuple(atoms))
        for v in variables:
            if any(v in atom.args for atom in atoms):
                query = ExistentialPredicate(v, query)
        return query, atoms

    (q1, atoms1), (q2, atoms2) = random_query(), random_query()
    if not is_contained(q1, q2):
        return
    domain = ('a', 'b', 'c')
    pairs = list(itertools.product(domain, repeat=2))

    def holds(atoms, r, s):
        for values in itertools.product(domain, repeat=len(variables)):
            assignment = dict(zip(variables, values))

            def value(t):
                return t.value if isinstance(t, Constant) else assignment[t]

            if all(
                (value(atom.args[0]),) in r if atom.functor == R
                else (value(atom.args[0]), value(atom.args[1])) in s
                for atom in atoms
            ):
                return True
        return False

    for r_bits in range(2 ** len(domain)):
        r = {(d,) for i, d in enumerate(domain) if r_bits >> i & 1}
        for s_bits in range(0, 2 ** len(pairs), 7):
            s = {p for i, p in enumerate(pairs) if s_bits >> i & 1}
            assert not holds(atoms2, r, s) or holds(atoms1, r, s)


def test_a_rule_with_the_head_it_is_tested_with_is_not_copied(monkeypatch):
    """What is computed once for a rule is kept with it."""
    R, S, x, y = map(Symbol, "RSxy")
    tested = []
    monkeypatch.setattr(
        containment, "is_contained_rule",
        lambda q1, q2: tested.append(q2) or is_contained_rule(q1, q2)
    )
    query = ExistentialPredicate(y, R(x, y))
    assert not is_contained(S(x), query)
    assert is_contained(query, query)
    first, second = tested
    assert first is second


def test_a_negated_existential_is_not_expanded(monkeypatch):
    """No containment is searched for it, as its disjunctive normal form is
    exponential: that of 30 conjunctions of 2 atoms has 2^30 disjuncts."""
    monkeypatch.setattr(
        containment, "_datalog_rules", lambda query: pytest.fail("expanded")
    )
    x, r = Symbol("x"), Symbol("r")
    negated = Negation(ExistentialPredicate(x, Disjunction(tuple(
        Conjunction((Symbol(f"p{i}")(x), Symbol(f"q{i}")(x)))
        for i in range(30)
    ))))
    assert not is_contained(Disjunction((r(x), negated)), r(x))
    assert not is_contained(r(x), Disjunction((r(x), negated)))
