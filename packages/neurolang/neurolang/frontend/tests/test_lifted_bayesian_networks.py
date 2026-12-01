"""Bayesian networks of binary variables, encoded with a probabilistic
choice per row of each conditional probability table and a rule per row:
the lifted solvers plan the queries they can, with the probability of the
enumeration of the possible worlds, and decline the others in a bounded
time, which weighted model counting then answers (see "Bound of the
expansions" in doc/probabilistic_lifting.rst)."""
import itertools
import time
from pathlib import Path

import pytest
from nl_expr.config import config
from nl_expr.exceptions import UnsupportedSolverError

from .. import NeurolangPDL
from ..probabilistic_frontend import (
    dalvi_suciu_lift,
    small_dichotomy_theorem_based_solver,
)

# node: (parents, {values of the parents: (P[node = T], P[node = F])})
CHAIN = {
    "grey": ((), {(): (0.94, 0.06)}),
    "yellow": (("grey",), {("F",): (0.59, 0.41), ("T",): (0.53, 0.47)}),
    "orange": (("yellow",), {("F",): (0.85, 0.15), ("T",): (0.75, 0.25)}),
}
STAR = {
    "blue": ((), {(): (0.65, 0.35)}),
    "orange": (("blue",), {("F",): (0.54, 0.46), ("T",): (0.88, 0.12)}),
    "cyan": (("blue",), {("F",): (0.57, 0.43), ("T",): (0.3, 0.7)}),
    "yellow": (("blue",), {("F",): (0.49, 0.51), ("T",): (0.75, 0.25)}),
}


def program(network, event, evidence=()):
    lines = []
    for node, (parents, table) in network.items():
        for values, (p_true, p_false) in table.items():
            row = f"{node}_if_{''.join(values)}" if values else f"{node}_prior"
            lines += [f"{p_true} ^ {row}('T')", f"{p_false} ^ {row}('F')"]
            body = [f"{q}('{x}')" for q, x in zip(parents, values)]
            lines.append(f"{node}(v) :- {', '.join(body + [f'{row}(v)'])}")
    atoms = lambda a: " & ".join(f"{n}('{v}')" for n, v in a)  # noqa: E731
    condition = f" // {atoms(evidence)}" if evidence else ""
    lines.append(f"ans(p) :- PROB[{atoms(event)}{condition}] = p")
    return "\n".join(lines)


def enumeration(network, event, evidence=()):
    """P[event | evidence], summed over the possible worlds."""
    joint = condition = 0.
    for values in itertools.product("TF", repeat=len(network)):
        world = dict(zip(network, values))
        p = 1.
        for node, (parents, table) in network.items():
            p_true, p_false = table[tuple(world[q] for q in parents)]
            p *= p_true if world[node] == "T" else p_false
        if all(world[n] == v for n, v in evidence):
            condition += p
            if all(world[n] == v for n, v in event):
                joint += p
    return joint / condition


def answer(nl, text):
    with nl.scope:
        rows = list(nl.execute_datalog_program(text))
    assert len(rows) == 1
    return rows[0][-1]


def lifted_engine():
    solvers = (small_dichotomy_theorem_based_solver, dalvi_suciu_lift)
    return NeurolangPDL(
        probabilistic_solvers=tuple(s.solve_succ_query for s in solvers),
        probabilistic_marg_solvers=tuple(s.solve_marg_query for s in solvers),
    )


NOT_LIFTED = [
    (CHAIN, [("orange", "F"), ("yellow", "F")], ()),
    (STAR, [("orange", "T"), ("cyan", "F")], [("yellow", "T")]),
]
LIFTED = [
    (CHAIN, [("grey", "T")], ()),
    (CHAIN, [("yellow", "T")], [("grey", "F")]),
    (CHAIN, [("grey", "F"), ("yellow", "T")], ()),
    (STAR, [("cyan", "F")], [("blue", "T")]),
    (STAR, [("blue", "F"), ("cyan", "T")], ()),
]


@pytest.mark.parametrize("network, event, evidence", NOT_LIFTED)
def test_the_lifted_solvers_decline_in_a_bounded_time(
    network, event, evidence
):
    """They took 3 and more than 5 minutes to decline these queries."""
    start = time.perf_counter()
    with pytest.raises(UnsupportedSolverError):
        answer(lifted_engine(), program(network, event, evidence))
    assert time.perf_counter() - start < 20


@pytest.mark.parametrize("network, event, evidence", NOT_LIFTED + LIFTED)
def test_the_solvers_answer_the_enumeration(network, event, evidence):
    assert answer(
        NeurolangPDL(), program(network, event, evidence)
    ) == pytest.approx(enumeration(network, event, evidence), abs=1e-9)


@pytest.fixture
def unbounded_expansions():
    bound = config.get("PROBABILISTIC_SOLVER", "max_expansion_terms")
    config.set("PROBABILISTIC_SOLVER", "max_expansion_terms", str(10 ** 9))
    yield
    config.set("PROBABILISTIC_SOLVER", "max_expansion_terms", bound)


@pytest.mark.parametrize("network, event, evidence", LIFTED)
def test_the_lifted_queries_are_lifted_as_without_the_bound(
    network, event, evidence, request
):
    text = program(network, event, evidence)
    bounded = answer(lifted_engine(), text)
    request.getfixturevalue("unbounded_expansions")
    assert answer(lifted_engine(), text) == bounded
    assert bounded == pytest.approx(
        enumeration(network, event, evidence), abs=1e-9
    )



@pytest.mark.parametrize("k", (5, 7))
def test_a_union_about_the_bound_is_lifted(k):
    """The conjunctive normal form of a union of k conjunctions of two
    atoms has 2 ** k clauses, 32 below the bound of 64 and 128 above it,
    where the solver declines the conversion and plans the union by
    projections."""
    probabilities = [(0.1 + 0.05 * i, 0.9 - 0.07 * i) for i in range(k)]
    lines = []
    for i, (p_a, p_b) in enumerate(probabilities):
        lines += [f"{p_a} :: a{i}('u')", f"{p_b} :: b{i}('u')"]
    union = " | ".join(f"(a{i}('u') & b{i}('u'))" for i in range(k))
    lines.append(f"ans(p) :- PROB[{union}] = p")
    none = 1.
    for p_a, p_b in probabilities:
        none *= 1 - p_a * p_b
    assert answer(lifted_engine(), "\n".join(lines)) == pytest.approx(
        1 - none, abs=1e-9
    )


def test_the_documentation_quotes_the_bound():
    text = (
        Path(__file__).resolve().parents[5] / "doc" /
        "probabilistic_lifting.rst"
    )
    if not text.exists():
        pytest.skip("needs the documentation")
    bound = config.getint("PROBABILISTIC_SOLVER", "max_expansion_terms")
    assert f"``nl_expr/config/config.ini``, {bound})" in text.read_text()
