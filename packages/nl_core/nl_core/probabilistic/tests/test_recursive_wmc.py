"""
Tests of the weighted model counting of recursive predicates, solved by
the least fixpoint of their lineage, as ProbLog does.
"""

import itertools
import operator

import pytest

from nl_expr.exceptions import UnsupportedSolverError
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction, Implication, Negation, Union

pytest.importorskip("pysdd")

from ...datalog.expression_processing import flatten_query  # noqa: E402
from .. import dalvi_suciu_lift  # noqa: E402
from .. import small_dichotomy_theorem_based_solver  # noqa: E402
from ..cplogic.program import CPLogicProgram  # noqa: E402
from ..weighted_model_counting import solve_succ_query  # noqa: E402

edge, path, odd, even, ans = (
    Symbol(name) for name in ("edge", "path", "odd", "even", "ans")
)
x, y, z = Symbol("x"), Symbol("y"), Symbol("z")

# The probability of each pair, as ProbLog computes them for
# `path(X, Y) :- edge(X, Y).`, `path(X, Y) :- edge(X, Z), path(Z, Y).`
# (De Raedt, Kimmig and Toivonen, IJCAI 2007).
CYCLIC_EDGES = {
    ("a", "b"): 0.5, ("b", "c"): 0.6, ("c", "a"): 0.7, ("c", "d"): 0.9
}
CYCLIC_PATHS = {
    ("a", "a"): 0.21, ("a", "b"): 0.5, ("a", "c"): 0.3, ("a", "d"): 0.27,
    ("b", "a"): 0.42, ("b", "b"): 0.21, ("b", "c"): 0.6, ("b", "d"): 0.54,
    ("c", "a"): 0.7, ("c", "b"): 0.35, ("c", "c"): 0.21, ("c", "d"): 0.9,
}
ACYCLIC_EDGES = {
    ("a", "b"): 0.5, ("b", "c"): 0.6, ("c", "d"): 0.9, ("a", "c"): 0.7
}
ACYCLIC_PATHS = {
    ("a", "b"): 0.5, ("a", "c"): 0.79, ("a", "d"): 0.711,
    ("b", "c"): 0.6, ("b", "d"): 0.54, ("c", "d"): 0.9,
}
PATH_RULES = (
    Implication(path(x, y), edge(x, y)),
    Implication(path(x, y), Conjunction((edge(x, z), path(z, y)))),
)


def build_program(rules, **facts):
    program = CPLogicProgram()
    for name, probabilities in facts.items():
        program.add_probabilistic_facts_from_tuples(
            Symbol(name), {(p, *row) for row, p in probabilities.items()}
        )
    program.walk(Union(rules))
    return program


def solve(program, query_rule):
    result = solve_succ_query(query_rule, program)
    df = result.relation.value.as_pandas_dataframe()
    probabilities = df.pop(result.provenance_column.value)
    return dict(zip(df.itertuples(index=False, name=None), probabilities))


def possible_worlds(facts, answers):
    """
    The probability of each answer, by enumerating the possible worlds of
    the probabilistic facts: ``facts`` maps each relation to its tuples
    and probabilities, and ``answers(world)`` gives the answers of a world
    that maps each relation to its set of tuples.
    """
    items = [
        (name, row, p) for name, rows in facts.items()
        for row, p in rows.items()
    ]
    probabilities = {}
    for present in itertools.product((False, True), repeat=len(items)):
        weight, world = 1., {name: set() for name in facts}
        for (name, row, p), included in zip(items, present):
            weight *= p if included else 1 - p
            if included:
                world[name].add(row)
        for answer in answers(world):
            probabilities[answer] = probabilities.get(answer, 0.) + weight
    return probabilities


def transitive_closure(pairs):
    closure = set(pairs)
    while True:
        new = {(a, d) for a, b in closure for c, d in closure if b == c}
        if new <= closure:
            return closure
        closure |= new


@pytest.mark.parametrize(
    "edges, expected",
    [(CYCLIC_EDGES, CYCLIC_PATHS), (ACYCLIC_EDGES, ACYCLIC_PATHS)]
)
def test_path_probabilities_are_those_of_problog(edges, expected):
    program = build_program(PATH_RULES, edge=edges)
    result = solve(program, Implication(ans(x, y), path(x, y)))
    assert result == pytest.approx(expected)


def test_boolean_query_on_a_recursive_predicate():
    program = build_program(PATH_RULES, edge=CYCLIC_EDGES)
    query = Implication(ans(), path(Constant("a"), Constant("d")))
    assert solve(program, query) == pytest.approx({(): 0.27})


@pytest.mark.parametrize("edges", [CYCLIC_EDGES, ACYCLIC_EDGES])
def test_non_linear_recursive_rule(edges):
    rules = (
        Implication(path(x, y), edge(x, y)),
        Implication(path(x, y), Conjunction((path(x, z), path(z, y)))),
    )
    result = solve(
        build_program(rules, edge=edges), Implication(ans(x, y), path(x, y))
    )
    expected = possible_worlds(
        {"edge": edges}, lambda world: transitive_closure(world["edge"])
    )
    assert result == pytest.approx(expected)


def test_mutually_recursive_predicates():
    """The pairs joined by a walk of odd and of even length."""
    rules = (
        Implication(odd(x, y), edge(x, y)),
        Implication(odd(x, y), Conjunction((edge(x, z), even(z, y)))),
        Implication(even(x, y), Conjunction((edge(x, z), odd(z, y)))),
    )
    program = build_program(rules, edge=CYCLIC_EDGES)

    def walks(world, parity):
        pairs, walks_of_length = set(), set(world["edge"])
        for length in range(1, 2 * len(world["edge"]) + 1):
            if length % 2 == parity:
                pairs |= walks_of_length
            walks_of_length = {
                (a, d) for a, b in world["edge"]
                for c, d in walks_of_length if b == c
            }
        return pairs

    for predicate, parity in ((odd, 1), (even, 0)):
        result = solve(program, Implication(ans(x, y), predicate(x, y)))
        expected = possible_worlds(
            {"edge": CYCLIC_EDGES}, lambda world: walks(world, parity)
        )
        assert result == pytest.approx(expected)


def test_constants_and_repeated_variables_in_the_head():
    link, reach, loop, base = (
        Symbol(name) for name in ("link", "reach", "loop", "base")
    )
    links = {("a", "b"): 0.5, ("b", "c"): 0.6, ("c", "b"): 0.7}
    bases = {("c",): 0.4, ("a",): 0.3}
    rules = (
        Implication(reach(Constant("a"), y), link(Constant("a"), y)),
        Implication(
            reach(Constant("a"), y),
            Conjunction((reach(Constant("a"), z), link(z, y)))
        ),
        Implication(loop(x, x), base(x)),
        Implication(loop(x, x), Conjunction((link(x, y), loop(y, y)))),
    )
    program = build_program(rules, link=links, base=bases)
    facts = {"link": links, "base": bases}

    result = solve(program, Implication(ans(y), reach(Constant("a"), y)))
    expected = possible_worlds(
        facts, lambda world: {
            (d,) for s, d in transitive_closure(world["link"]) if s == "a"
        }
    )
    assert result == pytest.approx(expected)

    def loops(world):
        closure = transitive_closure(world["link"])
        return {
            (n, n) for (n,) in world["base"] | {
                (s,) for s, d in closure if (d,) in world["base"]
            }
        }

    result = solve(program, Implication(ans(x, y), loop(x, y)))
    assert result == pytest.approx(possible_worlds(facts, loops))


def test_recursive_rule_with_a_probabilistic_choice():
    """Of the edges leaving ``a``, only one is in each world."""
    choice = {("a", "b"): 0.3, ("a", "c"): 0.7}
    links = {("b", "c"): 0.6, ("c", "d"): 0.9}
    link, pick = Symbol("link"), Symbol("pick")
    program = build_program(
        tuple(
            rule
            for hop in (link, pick)
            for rule in (
                Implication(path(x, y), hop(x, y)),
                Implication(path(x, y), Conjunction((hop(x, z), path(z, y)))),
            )
        ),
        link=links
    )
    program.add_probabilistic_choice_from_tuples(
        pick, {(p, *pair) for pair, p in choice.items()}
    )
    result = solve(program, Implication(ans(x, y), path(x, y)))

    expected = {}
    for picked, p_picked in choice.items():
        paths = possible_worlds(
            {"link": links},
            lambda world: transitive_closure(world["link"] | {picked})
        )
        for pair, p in paths.items():
            expected[pair] = expected.get(pair, 0.) + p_picked * p
    assert result == pytest.approx(expected)


def test_recursive_predicate_negated_by_a_non_recursive_rule():
    """``unreached`` holds for the nodes that no path from ``a`` reaches."""
    node, unreached = Symbol("node"), Symbol("unreached")
    rules = PATH_RULES + (
        Implication(
            unreached(y),
            Conjunction((node(y), Negation(path(Constant("a"), y))))
        ),
    )
    program = build_program(rules, edge=ACYCLIC_EDGES)
    program.add_extensional_predicate_from_tuples(
        node, {(n,) for n in "abcd"}
    )
    result = solve(program, Implication(ans(y), unreached(y)))
    expected = possible_worlds(
        {"edge": ACYCLIC_EDGES},
        lambda world: {
            (n,) for n in "abcd"
            if ("a", n) not in transitive_closure(world["edge"])
        }
    )
    assert result == pytest.approx(expected)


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
    program = build_program(PATH_RULES, edge=ACYCLIC_EDGES)
    with pytest.raises(UnsupportedSolverError):
        solver(Implication(ans(x, y), path(x, y)), program)


f, g, h, k, p, q, r = (Symbol(name) for name in "fghkpqr")
depth = Symbol("depth")
Q_RULES = (
    Implication(q(x), f(x)), Implication(q(x), Conjunction((q(y), g(y, x))))
)
P_RULE = Implication(p(x), Conjunction((p(y), k(y, x))))
UNSUPPORTED_RULES = {
    # Iterating p and q together would derive p where q is not yet, and
    # keep it, while the least model has no such p.
    "negation of a recursive predicate": (p(x), Q_RULES + (
        P_RULE, Implication(p(x), Conjunction((h(x), Negation(q(x))))),
    )),
    "negation through a non-recursive predicate": (p(x), Q_RULES + (
        P_RULE, Implication(p(x), r(x)),
        Implication(r(x), Conjunction((h(x), Negation(q(x))))),
    )),
    # A new tuple is generated at each round, for ever.
    "function application in the head": (depth(x, y), (
        Implication(depth(x, Constant(0)), f(x)),
        Implication(
            depth(x, Constant(operator.add)(y, Constant(1))),
            Conjunction((depth(z, y), g(z, x)))
        ),
    )),
}


@pytest.mark.parametrize(
    "query, rules", UNSUPPORTED_RULES.values(), ids=list(UNSUPPORTED_RULES)
)
def test_unsupported_recursive_rules_are_declined(query, rules):
    facts = {
        "f": {("a",): 0.5}, "g": {("a", "b"): 0.5},
        "h": {("b",): 0.5, ("c",): 0.5},
        "k": {("b", "c"): 0.5, ("c", "b"): 0.5},
    }
    program = build_program(rules, **facts)
    with pytest.raises(UnsupportedSolverError):
        solve_succ_query(Implication(ans(*query.args), query), program)
