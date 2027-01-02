"""Tests of the probability of each answer row in weighted model counting."""

import itertools
import math
import subprocess
import sys
import textwrap

import pytest

from nl_expr.expressions import Symbol
from nl_expr.logic import Conjunction, Implication, Union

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


def run_in_subprocess(code):
    """Run code that aborted the process in pysdd: its output lines."""
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    return run.stdout.split()


@pytest.mark.parametrize("setup, body", [
    ("program.add_extensional_predicate_from_tuples(D, [])", "D(x)"),
    # ``p`` is deliberately not ``P``, the only predicate with facts
    ("program.add_probabilistic_facts_from_tuples(P, [(.5, 'a')])", "p(x, y)"),
], ids=["empty-relation", "undefined-predicate"])
def test_query_without_tuples_has_no_answers(setup, body):
    """A query over relations without any tuple, as one that is empty or
    undefined, has no answer. Its SDD manager has no variable, which aborted
    the process in pysdd, so it is run in a subprocess."""
    assert run_in_subprocess(f"""
        from nl_expr.expressions import Symbol
        from nl_expr.logic import Implication
        from nl_core.probabilistic.cplogic.program import CPLogicProgram
        from nl_core.probabilistic.weighted_model_counting import (
            solve_succ_query
        )
        D, P, p, ans, x, y = (
            Symbol(n) for n in ("D", "P", "p", "ans", "x", "y")
        )
        program = CPLogicProgram()
        {setup}
        result = solve_succ_query(Implication(ans(x), {body}), program)
        print(len(result.relation.value))
    """) == ["0"]


def test_per_row_probability_without_tuples():
    """With an empty symbol table, a row that is true has probability 1 and
    one that is false has probability 0."""
    assert run_in_subprocess("""
        import pandas as pd
        from nl_expr.expressions import Constant
        from nl_expr.typed_symbol_table import TypedSymbolTable
        from nl_core.probabilistic.weighted_model_counting import (
            SDDWMCSemiRingSolver, sdd_solver_per_individual_row
        )
        from nl_core.utils.relational_algebra_set import (
            NamedRelationalAlgebraFrozenSet
        )
        from typing import AbstractSet
        solver = SDDWMCSemiRingSolver(TypedSymbolTable())
        dee = solver.solve(Constant[AbstractSet](
            NamedRelationalAlgebraFrozenSet.dee()
        ))
        true = dee.relation.value.as_pandas_dataframe().iloc[:, 0]
        rows = pd.concat([true, pd.Series([solver.manager.false()])])
        print(*sdd_solver_per_individual_row(solver, rows))
    """) == ["1.0", "0.0"]


def test_a_bare_query_is_solved_as_the_rule_of_its_formula():
    """The query ``SUCC[ P(x) ]`` is a formula, not a rule: it gives the
    probabilities that the rule with the same body gives."""
    program = CPLogicProgram()
    P, Q, R, ans, x = (Symbol(name) for name in ("P", "Q", "R", "ans", "x"))
    program.add_probabilistic_facts_from_tuples(P, [(.5, "a"), (.6, "b")])
    program.add_probabilistic_facts_from_tuples(Q, [(.7, "a"), (.2, "b")])
    program.walk(Union((Implication(R(x), Conjunction((P(x), Q(x)))),)))

    def probabilities(query):
        result = solve_succ_query(query, program)
        df = result.relation.value.as_pandas_dataframe()
        return dict(zip(df[x.name], df[result.provenance_column.value]))

    for body in (P(x), Conjunction((P(x), Q(x))), R(x)):
        assert probabilities(body) == pytest.approx(
            probabilities(Implication(ans(x), body))
        )
    assert probabilities(R(x)) == pytest.approx({"a": .35, "b": .12})
