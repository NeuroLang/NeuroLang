"""
An event and the absence of another one, of an element that a certain
relation restricts, ``chosen(s), c(s), exists(r; ...), ~exists(t; ...)``, on
the lifted solvers alone: compared with the enumeration of the possible worlds.
"""
from itertools import product

import pytest

from nl_core.probabilistic import dalvi_suciu_lift
from ...frontend import NeurolangPDL

CHOSEN = ("s1", "s2", "s3")
A = {
    ("s1", 1): 0.7, ("s1", 2): 0.4, ("s1", 3): 0.3, ("s2", 1): 0.2,
    ("s2", 2): 0.9, ("s2", 3): 0.6, ("s2", 4): 0.1, ("s3", 1): 0.6,
}
LABEL = {1: "A", 2: "A", 3: "B", 4: "B"}
ABOUT = {("s1", "x"), ("s2", "x"), ("s3", "y")}


def solve(program):
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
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


def test_a_variable_of_a_negation_beside_a_quantified_event():
    """The domain of `w` made for `exists(z; ...)` is not split from it
    and bound again, forever."""
    choice = {("x1", "w1"): 0.4, ("x2", "w1"): 0.35, ("x2", "w2"): 0.25}
    q = {"w1": 0.3, "z1": 0.6, "z2": 0.45}
    r = {("z1", "x1"): 0.4, ("z2", "x1"): 0.5, ("z2", "x2"): 0.3}
    nl = NeurolangPDL()
    nl.add_probabilistic_choice_from_tuples(
        [(p, *t) for t, p in choice.items()], name="cc"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, t) for t, p in q.items()], name="q"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, *t) for t, p in r.items()], name="r"
    )
    ((answer,),) = nl.execute_datalog_program(
        "ans(PROB) :- cc(x, w), ~q(w), exists(z; r(z, x), ~q(z))"
    )

    expected = 0.
    events = (*q, *r)
    for (x, w), p_choice in choice.items():
        for world in product((False, True), repeat=len(events)):
            holds = dict(zip(events, world))
            p = p_choice
            for event, q_event in {**q, **r}.items():
                p *= q_event if holds[event] else 1 - q_event
            expected += p * (not holds.get(w, False) and any(
                holds[z, x_] and not holds[z] for z, x_ in r if x_ == x
            ))
    assert answer == pytest.approx(expected)
