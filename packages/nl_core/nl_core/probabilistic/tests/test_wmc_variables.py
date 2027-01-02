"""The SDD variables of model counting, against enumeration of the possible
worlds and, for the sizes out of its reach, a dynamic programme."""
import itertools
import math
import subprocess
import sys
import textwrap

import pytest

from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction, Disjunction, Implication, Negation, Union

from ..cplogic.program import CPLogicProgram
from ..ground_circuit import Fact
from ..weighted_model_counting import (
    LineageSDDSemiring,
    solve_succ_query
)

te, rel, ev_a, ev_b, ans = (
    Symbol(name) for name in ("te", "rel", "ev_a", "ev_b", "ans")
)
d = Symbol("d")

# The exclusive or of two events that share the facts of ``rel``.
RULES = Union(tuple(
    Implication(event(), Conjunction((te(d, Constant(name)), rel(d))))
    for event, name in ((ev_a, "A"), (ev_b, "B"))
))
XOR = Implication(ans(), Disjunction((
    Conjunction((ev_a(), Negation(ev_b()))),
    Conjunction((Negation(ev_a()), ev_b())),
)))


def solve(a, b, unrelated=0):
    """P(ev_a xor ev_b), with .09 for each fact of ``te`` and .9 for each
    of ``rel``."""
    program = CPLogicProgram()
    program.add_probabilistic_facts_from_tuples(
        te,
        [(.09, x, "A") for x in a] + [(.09, x, "B") for x in b]
        + [(.09, a[i % len(a)], f"G{i}") for i in range(unrelated)]
    )
    program.add_probabilistic_facts_from_tuples(
        rel, [(.9, x) for x in sorted(set(a) | set(b))]
    )
    program.walk(RULES)
    result = solve_succ_query(XOR, program)
    return result.relation.value.as_pandas_dataframe()[
        result.provenance_column.value
    ].item()


def test_exclusive_or_against_possible_worlds():
    a, b = ("d0", "d1", "d2"), ("d1", "d2", "d3")
    facts = (
        [(.09, ("te", x, "A")) for x in a]
        + [(.09, ("te", x, "B")) for x in b]
        + [(.9, ("rel", x)) for x in sorted(set(a) | set(b))]
    )
    expected = 0.
    for present in itertools.product((False, True), repeat=len(facts)):
        world = {fact for (_, fact), here in zip(facts, present) if here}
        holds = [
            any(("te", x, name) in world and ("rel", x) in world for x in xs)
            for name, xs in (("A", a), ("B", b))
        ]
        if holds[0] != holds[1]:
            expected += math.prod(
                p if here else 1 - p for (p, _), here in zip(facts, present)
            )
    assert solve(a, b, unrelated=5) == pytest.approx(expected)


def exclusive_or(a, b):
    """The same probability, a value of ``d`` at a time."""
    states = {(False, False): 1.}
    for x in set(a) | set(b):
        next_states = dict.fromkeys(
            itertools.product((False, True), repeat=2), 0.
        )
        for (in_a, in_b), p in states.items():
            next_states[in_a, in_b] += .1 * p
            for new_a, new_b in itertools.product((False, True), repeat=2):
                q = .9 * p
                for new, values in ((new_a, a), (new_b, b)):
                    q *= (
                        (.09 if new else .91) if x in values
                        else float(not new)
                    )
                next_states[in_a or new_a, in_b or new_b] += q
        states = next_states
    return states[True, False] + states[False, True]


@pytest.mark.parametrize("shared", [4, 200])
def test_exclusive_or_of_events_that_share_facts(shared):
    """With a variable for every fact, in the order of the relations, the
    diagrams are exponential in the values of ``d``, so the query is run in
    a subprocess with a time limit."""
    code = textwrap.dedent(f"""
        from nl_core.probabilistic.tests.test_wmc_variables import solve
        a = [f"d{{i}}" for i in range(200)]
        b = a[:{shared}] + [f"e{{i}}" for i in range(200 - {shared})]
        print(solve(a, b, unrelated=6000))
    """)
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=120
    )
    assert run.returncode == 0, run.stderr
    a = [f"d{i}" for i in range(200)]
    b = a[:shared] + [f"e{i}" for i in range(200 - shared)]
    assert float(run.stdout.split()[-1]) == pytest.approx(exclusive_or(a, b))


def test_long_choice_followed_by_facts():
    """A choice of many options joined to a fact each, under a negation."""
    n = 3000
    P, C, R, x = Symbol("P"), Symbol("C"), Symbol("R"), Symbol("x")
    program = CPLogicProgram()
    program.add_probabilistic_choice_from_tuples(
        C, [(1 / n, i) for i in range(n)]
    )
    program.add_probabilistic_facts_from_tuples(
        P, [(.5 if i % 2 else .25, i) for i in range(n)]
    )
    program.walk(Union((Implication(R(x), Conjunction((C(x), P(x)))),)))
    result = solve_succ_query(
        Implication(ans(), Disjunction((R(x),))), program
    )
    assert result.relation.value.as_pandas_dataframe()[
        result.provenance_column.value
    ].item() == pytest.approx(.375)


def test_fact_that_was_not_prepared_has_no_variable():
    semiring = LineageSDDSemiring()
    semiring.prepare(Union(()), [Fact(1, .5)])
    with pytest.raises(KeyError):
        semiring.walk(Fact(2, .5))
