"""
Queries joining predicates defined by one rule per constant, as in
``n('a') :- R('a')`` and ``n('b') :- S('b')``: each rule holds for its
constant only. The probabilities are compared with the enumeration of the
possible worlds, for each solver, which may also refuse the query.
"""
import itertools
import math

import pytest

from nl_core.probabilistic import (
    dalvi_suciu_lift,
    small_dichotomy_theorem_based_solver,
    weighted_model_counting,
)
from nl_expr.exceptions import (
    NegativeFormulaNotSafeRangeException,
    UnsupportedSolverError,
)
from ...frontend import NeurolangPDL

FACTS = {
    "r": {("a",): 0.3, ("b",): 0.5},
    "s": {("a",): 0.4, ("b",): 0.6},
    "u": {("a",): 0.35, ("b",): 0.15},
    "te": {("d1", "a"): 0.4, ("d1", "b"): 0.6, ("d2", "b"): 0.7},
    "dr": {("d1",): 0.8, ("d2",): 0.5},
}
RULES = """
one('a') :- r('a').
one('b') :- s('b').
two(g) :- (g == 'a'), u(g).
two(g) :- (g == 'b'), u(g).
ev(g) :- (g == 'a'), te(d, g), dr(d).
ev(g) :- (g == 'b'), te(d, g), dr(d).
only_a(g) :- (g == 'a'), s(g).
only_b(g) :- (g == 'b'), u(g).
either(g) :- (g == 'b'), r(g).
either(g) :- u(g).
"""


def one(world, g):
    return (g,) in world["r" if g == "a" else "s"]


def two(world, g):
    return (g,) in world["u"]


def ev(world, g):
    return any((d, g) in world["te"] for d, in world["dr"])


def either(world, g):
    return (g,) in world["u"] or (g == "b" and (g,) in world["r"])


# the event of g in each query, and its truth in a world
EVENTS = {
    "one(g), s(g)": lambda w, g: one(w, g) and (g,) in w["s"],
    "one(g), two(g)": lambda w, g: one(w, g) and two(w, g),
    "one(g), ev(g)": lambda w, g: one(w, g) and ev(w, g),
    "one(g), ~u(g)": lambda w, g: one(w, g) and (g,) not in w["u"],
    "only_a(g), ~either(g)":
        lambda w, g: g == "a" and (g,) in w["s"] and not either(w, g),
    "only_a(g), only_b(g)": lambda w, g: False,
    "only_a(g), two(g), (g == 'b')": lambda w, g: False,
}
SOLVERS = {
    "default": None,
    "small dichotomy": small_dichotomy_theorem_based_solver,
    "Dalvi-Suciu": dalvi_suciu_lift,
    "model counting": weighted_model_counting,
}


def probability(event, k):
    """That `event` holds for at least `k` constants, by enumeration."""
    facts = [(n, t, p) for n, ts in FACTS.items() for t, p in ts.items()]
    total = 0
    for truth in itertools.product((True, False), repeat=len(facts)):
        world = {name: set() for name in FACTS}
        for (name, row, _), holds in zip(facts, truth):
            if holds:
                world[name].add(row)
        if sum(event(world, g) for g in "ab") >= k:
            total += math.prod(
                p if holds else 1 - p for (_, _, p), holds in zip(facts, truth)
            )
    return total


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("event", EVENTS)
def test_unions_of_constants(event, k, solver):
    module = SOLVERS[solver]
    nl = NeurolangPDL(**({} if module is None else dict(
        probabilistic_solvers=(module.solve_succ_query,),
        probabilistic_marg_solvers=(module.solve_marg_query,),
    )))
    for name, tuples in FACTS.items():
        nl.add_probabilistic_facts_from_tuples(
            [(p,) + t for t, p in tuples.items()], name=name
        )
    program = RULES + (
        f"sat(g) :- {event}.\n"
        f"ans(p) :- PROB[COUNT(g) >= {k} | sat(g)] = p."
    )
    try:
        rows = [tuple(row) for row in nl.execute_datalog_program(program)]
    except (UnsupportedSolverError, NegativeFormulaNotSafeRangeException):
        if solver == "default":
            raise
        pytest.skip(f"{solver} refuses the query")
    assert sum(p for p, in rows) == pytest.approx(
        probability(EVENTS[event], k), abs=1e-9
    )
