"""
An event and the absence of another one, of an element that a certain
relation restricts, ``chosen(s), c(s), exists(r; ...), ~exists(t; ...)``, on
the lifted solvers alone: compared with the enumeration of the possible worlds.
A negation inside another one is also checked on the default solvers.
"""
from itertools import product

import pytest

from nl_core.probabilistic import dalvi_suciu_lift
from nl_expr.exceptions import NonLiftableException
from ...frontend import NeurolangPDL

CHOSEN = ("s1", "s2", "s3")
A = {
    ("s1", 1): 0.7, ("s1", 2): 0.4, ("s1", 3): 0.3, ("s2", 1): 0.2,
    ("s2", 2): 0.9, ("s2", 3): 0.6, ("s2", 4): 0.1, ("s3", 1): 0.6,
}
LABEL = {1: "A", 2: "A", 3: "B", 4: "B"}
ABOUT = {("s1", "x"), ("s2", "x"), ("s3", "y")}


def lifted_only():
    return NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )


def solve(program):
    nl = lifted_only()
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in CHOSEN], name="chosen"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, *t) for t, p in A.items()], name="a"
    )
    nl.add_tuple_set(list(LABEL.items()), name="label")
    nl.add_tuple_set([(s,) for s, x in ABOUT if x == "x"], name="c")
    nl.add_tuple_set(list(ABOUT), name="about")
    ((p,),) = nl.execute_datalog_program(f"ans(p) :- {program} = p")
    return p


def only_the_first(given_c):
    """P[label A is active and label B is not in the chosen s, which has
    c], knowing that it has if *given_c*."""
    total = 0.
    for s, world in product(CHOSEN, product((0, 1), repeat=len(A))):
        p = 1 / len(CHOSEN)
        for q, holds in zip(A.values(), world):
            p *= q if holds else 1 - q
        active = {
            LABEL[r] for (t, r), holds in zip(A, world) if holds and t == s
        }
        total += p * ((s, "x") in ABOUT and active == {"A"})
    return total / (2 / 3 if given_c else 1)


FIRST = "exists(r; a(s, r), label(r, 'A'))"
SECOND = "exists(t; a(s, t), label(t, 'B'))"


@pytest.mark.parametrize("known", ["c(s)", "about(s, 'x')"])
def test_an_event_without_another(known):
    assert solve(
        f"PROB[chosen(s), {known}, {FIRST}, ~{SECOND}]"
    ) == pytest.approx(only_the_first(False))
    assert solve(
        f"PROB[{FIRST}, ~{SECOND} // chosen(s), {known}]"
    ) == pytest.approx(only_the_first(True))


def test_a_negated_conjunction_with_a_certain_atom():
    """~(E, c(s)) is ~E for the s that c has."""
    assert solve(
        f"PROB[chosen(s), c(s), {FIRST}, ~({SECOND}, c(s))]"
    ) == pytest.approx(only_the_first(False))


@pytest.mark.parametrize("engine", [lifted_only, NeurolangPDL])
def test_a_negation_inside_a_negation_that_does_not_bind(engine):
    """~exists(v; t(v), ~tr('x', v, x)): the outer negation does not bind
    `x`, also once the inner one, which binds it, is taken as an atom."""
    t = {1: 0.4, 2: 0.7}
    tr = {
        ("x", 3, "a"): 0.28, ("a", 1, "b"): 0.6,
        ("x", 2, "x"): 0.5, ("a", 1, "x"): 0.33,
    }
    nl = engine()
    nl.add_probabilistic_facts_from_tuples(
        [(p, v) for v, p in t.items()], name="t"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, *row) for row, p in tr.items()], name="tr"
    )
    nl.add_tuple_set([("a",), ("b",)], name="ks")
    try:
        answers = nl.execute_datalog_program(
            "ans(x, PROB) :- ~exists(v; t(v), ~tr('x', v, x)), ks(x)"
        )
    except NonLiftableException:
        # the lifted solvers may decline it, but not answer it wrong
        assert engine is lifted_only
        return

    events = {**t, **tr}
    expected = {"a": 0.0, "b": 0.0}
    for world in product((False, True), repeat=len(events)):
        holds = dict(zip(events, world))
        p = 1.0
        for event, q in events.items():
            p *= q if holds[event] else 1 - q
        for x in expected:
            expected[x] += p * all(
                holds.get(("x", v, x), False) for v in t if holds[v]
            )
    assert dict(map(tuple, answers)) == pytest.approx(expected)
