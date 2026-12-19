"""Tests of the weighted model counting of recursive predicates."""

import itertools
import operator

import pytest

from nl_expr.config import config
from nl_expr.exceptions import (
    NeuroLangException, RecursiveProgramError, UnsupportedSolverError
)
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction, Implication, Negation, Union

pytest.importorskip("pysdd")

from ...datalog.expression_processing import flatten_query  # noqa: E402
from .. import dalvi_suciu_lift  # noqa: E402
from .. import small_dichotomy_theorem_based_solver  # noqa: E402
from ..cplogic.program import CPLogicProgram  # noqa: E402
from ..weighted_model_counting import solve_succ_query  # noqa: E402

edge, path, ans = Symbol("edge"), Symbol("path"), Symbol("ans")
x, y, z = Symbol("x"), Symbol("y"), Symbol("z")
PATH_RULES = (
    Implication(path(x, y), edge(x, y)),
    Implication(path(x, y), Conjunction((edge(x, z), path(z, y)))),
)
CYCLIC = {("a", "b"): 0.5, ("b", "c"): 0.6, ("c", "a"): 0.7, ("c", "d"): 0.9}
ACYCLIC = {("a", "b"): 0.5, ("b", "c"): 0.6, ("c", "d"): 0.9, ("a", "c"): 0.7}
# The probabilities that ProbLog gives to `path` on these graphs.
PROBLOG = (
    (CYCLIC, dict(zip(
        ("aa", "ab", "ac", "ad", "ba", "bb", "bc", "bd", "ca", "cb", "cc",
         "cd"),
        (.21, .5, .3, .27, .42, .21, .6, .54, .7, .35, .21, .9)
    ))),
    (ACYCLIC, dict(zip(
        ("ab", "ac", "ad", "bc", "bd", "cd"), (.5, .79, .711, .6, .54, .9)
    ))),
)


def build_program(rules, **facts):
    program = CPLogicProgram()
    for name, probabilities in facts.items():
        program.add_probabilistic_facts_from_tuples(
            Symbol(name), {(p, *row) for row, p in probabilities.items()}
        )
    program.walk(Union(rules))
    return program


def solve(program, head, body):
    result = solve_succ_query(Implication(head, body), program)
    df = result.relation.value.as_pandas_dataframe()
    probabilities = df.pop(result.provenance_column.value)
    return dict(zip(df.itertuples(index=False, name=None), probabilities))


def possible_worlds(facts, answers):
    """The probability of each answer of ``answers(world)`` over the worlds
    of the facts, relation names to sets of tuples."""
    items = [(n, r, p) for n, rows in facts.items() for r, p in rows.items()]
    probabilities = {}
    for present in itertools.product((False, True), repeat=len(items)):
        world = {n: set() for n in facts}
        weight = 1.
        for (name, row, p), included in zip(items, present):
            weight *= p if included else 1 - p
            if included:
                world[name].add(row)
        for answer in answers(world):
            probabilities[answer] = probabilities.get(answer, 0.) + weight
    return probabilities


def closure(pairs):
    pairs = set(pairs)
    while True:
        new = {(a, d) for a, b in pairs for c, d in pairs if b == c}
        if new <= pairs:
            return pairs
        pairs |= new


@pytest.mark.parametrize("edges, paths", PROBLOG)
def test_path_probabilities_are_those_of_problog(edges, paths):
    program = build_program(PATH_RULES, edge=edges)
    expected = {tuple(pair): p for pair, p in paths.items()}
    assert solve(program, ans(x, y), path(x, y)) == pytest.approx(expected)
    boolean = solve(program, ans(), path(Constant("a"), Constant("d")))
    assert boolean == pytest.approx({(): paths["ad"]})


def test_non_linear_and_mutually_recursive_rules():
    odd, even = Symbol("odd"), Symbol("even")
    rules = (
        Implication(path(x, y), edge(x, y)),
        Implication(path(x, y), Conjunction((path(x, z), path(z, y)))),
        Implication(odd(x, y), edge(x, y)),
        Implication(odd(x, y), Conjunction((edge(x, z), even(z, y)))),
        Implication(even(x, y), Conjunction((edge(x, z), odd(z, y)))),
    )
    program = build_program(rules, edge=CYCLIC)

    def walks(world, parity):
        pairs, current = set(), set(world["edge"])
        for length in range(1, 2 * len(CYCLIC) + 1):
            if length % 2 == parity:
                pairs |= current
            current = {
                (a, d) for a, b in world["edge"] for c, d in current if b == c
            }
        return pairs

    for predicate, answers in (
        (path, lambda world: closure(world["edge"])),
        (odd, lambda world: walks(world, 1)),
        (even, lambda world: walks(world, 0)),
    ):
        result = solve(program, ans(x, y), predicate(x, y))
        expected = possible_worlds({"edge": CYCLIC}, answers)
        assert result == pytest.approx(expected)


def test_constants_and_repeated_variables_in_the_head():
    link, reach, loop, base = (
        Symbol(n) for n in ("link", "reach", "loop", "base")
    )
    links = {("a", "b"): 0.5, ("b", "c"): 0.6, ("c", "b"): 0.7}
    bases = {("c",): 0.4, ("a",): 0.3}
    a = Constant("a")
    program = build_program(
        (
            Implication(reach(a, y), link(a, y)),
            Implication(reach(a, y), Conjunction((reach(a, z), link(z, y)))),
            Implication(loop(x, x), base(x)),
            Implication(loop(x, x), Conjunction((link(x, y), loop(y, y)))),
        ),
        link=links, base=bases
    )
    facts = {"link": links, "base": bases}
    expected = possible_worlds(
        facts, lambda w: {(d,) for s, d in closure(w["link"]) if s == "a"}
    )
    assert solve(program, ans(y), reach(a, y)) == pytest.approx(expected)
    expected = possible_worlds(
        facts, lambda w: {
            (n, n) for n, in w["base"] | {(s,) for s, d in closure(w["link"])
                                          if (d,) in w["base"]}
        }
    )
    assert solve(program, ans(x, y), loop(x, y)) == pytest.approx(expected)


def test_negation_of_a_recursive_predicate_by_a_non_recursive_rule():
    node, unreached = Symbol("node"), Symbol("unreached")
    program = build_program(
        PATH_RULES + (Implication(
            unreached(y),
            Conjunction((node(y), Negation(path(Constant("a"), y))))
        ),),
        edge=ACYCLIC
    )
    program.add_extensional_predicate_from_tuples(node, {(n,) for n in "abcd"})
    expected = possible_worlds(
        {"edge": ACYCLIC},
        lambda w: {(n,) for n in "abcd" if ("a", n) not in closure(w["edge"])}
    )
    assert solve(program, ans(y), unreached(y)) == pytest.approx(expected)


f, g, h, k, p, q, r, d = (Symbol(n) for n in "fghkpqrd")
Q = (Implication(q(x), f(x)), Implication(q(x), Conjunction((q(y), g(y, x)))))
P = Implication(p(x), Conjunction((p(y), k(y, x))))
NEGATION = Implication(p(x), Conjunction((h(x), Negation(q(x)))))
DECLINED = {
    "in a cycle": (
        Implication(p(x), Conjunction((f(x), Negation(p(x))))),
    ),
    "of another recursive predicate": Q + (P, NEGATION),
    "through an intermediate rule": Q + (
        P, Implication(p(x), r(x)),
        Implication(r(x), Conjunction((h(x), Negation(q(x))))),
    ),
}


def test_recursive_predicates_joined_by_a_non_recursive_one():
    program = build_program(
        Q + (
            P, Implication(p(x), r(x)), Implication(r(x), q(x)),
        ),
        f={("a",): 0.5}, g={("a", "b"): 0.4}, k={("b", "c"): 0.5}
    )
    expected = {("a",): 0.5, ("b",): 0.2, ("c",): 0.1}
    assert solve(program, ans(x), p(x)) == pytest.approx(expected)


@pytest.mark.parametrize("rules", DECLINED.values(), ids=list(DECLINED))
def test_negation_in_a_recursive_rule_is_declined(rules):
    facts = {
        n: {(c,) * a: 0.5 for c in "ab"} for n, a in zip("fhk", (1, 1, 2))
    } | {"g": {("a", "b"): 0.5}}
    with pytest.raises(UnsupportedSolverError):
        solve(build_program(rules, **facts), ans(x), p(x))


def test_head_that_generates_new_terms_does_not_converge(monkeypatch):
    monkeypatch.setattr(config, "get_chase_max_iterations", lambda: 5)
    rules = (
        Implication(d(x, Constant(0)), f(x)),
        Implication(
            d(x, Constant(operator.add)(y, Constant(1))),
            Conjunction((d(x, y), f(x)))
        ),
    )
    with pytest.raises(NeuroLangException, match="did not converge"):
        solve(build_program(rules, f={("a",): 0.5}), ans(x, y), d(x, y))


@pytest.mark.parametrize(
    "solver",
    [
        small_dichotomy_theorem_based_solver.solve_succ_query,
        dalvi_suciu_lift.solve_succ_query,
        lambda query, program: flatten_query(query.antecedent, program),
    ],
    ids=["small_dichotomy", "dalvi_suciu", "flatten_query"]
)
def test_lifted_solvers_decline_recursive_predicates(solver):
    program = build_program(PATH_RULES, edge=ACYCLIC)
    with pytest.raises(RecursiveProgramError):
        solver(Implication(ans(x, y), path(x, y)), program)
