"""Tests of the probability of each answer row in weighted model counting."""

import itertools
import math

import pytest

from nl_expr.expressions import Symbol
from nl_expr.logic import Conjunction, Implication

pytest.importorskip("pysdd")

from ..cplogic.program import CPLogicProgram  # noqa: E402
from ..weighted_model_counting import solve_succ_query  # noqa: E402


def test_per_row_probabilities_of_a_non_liftable_query():
    """``R(x, u), S(u, v), T(v)`` is not hierarchical in ``u`` and ``v``,
    so it has no lifted plan: each answer has the probability of the
    possible worlds that satisfy it."""
    facts = {
        "R": {
            ("a", 1): 0.3, ("a", 2): 0.6, ("b", 2): 0.5, ("b", 3): 0.8,
            ("c", 1): 0.7, ("c", 3): 0.2,
        },
        "S": {(1, 1): 0.4, (1, 2): 0.9, (2, 2): 0.5, (3, 1): 0.6},
        "T": {(1,): 0.35, (2,): 0.75},
    }
    program = CPLogicProgram()
    for name, rows in facts.items():
        program.add_probabilistic_facts_from_tuples(
            Symbol(name), {(p, *row) for row, p in rows.items()}
        )
    x, u, v = Symbol("x"), Symbol("u"), Symbol("v")
    R, S, T, ans = (Symbol(name) for name in ("R", "S", "T", "ans"))
    result = solve_succ_query(
        Implication(ans(x), Conjunction((R(x, u), S(u, v), T(v)))), program
    )
    df = result.relation.value.as_pandas_dataframe()
    probabilities = dict(zip(
        df[df.columns[0]], df[result.provenance_column.value]
    ))

    items = [
        (n, row, p) for n, rows in facts.items() for row, p in rows.items()
    ]
    expected = dict.fromkeys("abc", 0.)
    for present in itertools.product((False, True), repeat=len(items)):
        world = {
            n: {
                row for (n2, row, _), i in zip(items, present)
                if i and n2 == n
            } for n in facts
        }
        weight = math.prod(
            p if i else 1 - p for (_, _, p), i in zip(items, present)
        )
        for a in expected:
            if any(
                (u_, v_) in world["S"]
                for a_, u_ in world["R"] if a_ == a
                for (v_,) in world["T"]
            ):
                expected[a] += weight
    assert probabilities == pytest.approx(expected)
