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
from .. import weighted_model_counting  # noqa: E402
from ..weighted_model_counting import solve_succ_query  # noqa: E402

edge, path, odd, even, ok, label, ans = (
    Symbol(name)
    for name in ("edge", "path", "odd", "even", "ok", "label", "ans")
)
reach, loop, base, link = (
    Symbol(name) for name in ("reach", "loop", "base", "link")
)
x, y, z = Symbol("x"), Symbol("y"), Symbol("z")

# The probability of each pair of the graphs, as ProbLog computes them
# for `path(X, Y) :- edge(X, Y).`, `path(X, Y) :- edge(X, Z), path(Z, Y).`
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


def build_program(edges, rules, **facts):
    program = CPLogicProgram()
    program.add_probabilistic_facts_from_tuples(
        edge, {(p, *pair) for pair, p in edges.items()}
    )
    for symbol, probabilities in facts.items():
        program.add_probabilistic_facts_from_tuples(
            Symbol(symbol), {(p, *row) for row, p in probabilities.items()}
        )
    program.walk(Union(rules))
    return program


def solve(program, query_rule):
    result = solve_succ_query(query_rule, program)
    df = result.relation.value.as_pandas_dataframe()
    probability = df[result.provenance_column.value]
    return {
        tuple(row): p
        for row, p in zip(
            df.drop(columns=result.provenance_column.value).itertuples(
                index=False, name=None
            ),
            probability
        )
    }


def possible_worlds(facts, answers):
    """
    The probability of each answer by enumerating the possible worlds of
    the probabilistic facts: ``facts`` maps each relation to its tuples
    and probabilities, and ``answers`` maps the true tuples of the
    relations of a world to the set of answers.
    """
    items = [
        (name, row, p) for name, rows in facts.items()
        for row, p in rows.items()
    ]
    probabilities = {}
    for present in itertools.product((False, True), repeat=len(items)):
        weight = 1.
        world = {name: set() for name in facts}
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
        new = {
            (a, d) for a, b in closure for c, d in closure if b == c
        } - closure
        if not new:
            return closure
        closure |= new


@pytest.mark.parametrize(
    "edges, expected",
    [(CYCLIC_EDGES, CYCLIC_PATHS), (ACYCLIC_EDGES, ACYCLIC_PATHS)]
)
def test_path_probabilities_are_those_of_problog(edges, expected):
    program = build_program(edges, PATH_RULES)
    result = solve(program, Implication(ans(x, y), path(x, y)))
    assert result == pytest.approx(expected)


def test_path_probabilities_are_those_of_the_possible_worlds():
    program = build_program(ACYCLIC_EDGES, PATH_RULES)
    result = solve(program, Implication(ans(x, y), path(x, y)))
    expected = possible_worlds(
        {"edge": ACYCLIC_EDGES},
        lambda world: transitive_closure(world["edge"])
    )
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("edges", [CYCLIC_EDGES, ACYCLIC_EDGES])
def test_non_linear_recursive_rule(edges):
    """With two recursive atoms in the body, a derivation can use a tuple
    that changed in the last round for either of them."""
    rules = (
        Implication(path(x, y), edge(x, y)),
        Implication(path(x, y), Conjunction((path(x, z), path(z, y)))),
    )
    program = build_program(edges, rules)
    result = solve(program, Implication(ans(x, y), path(x, y)))
    expected = possible_worlds(
        {"edge": edges}, lambda world: transitive_closure(world["edge"])
    )
    assert result == pytest.approx(expected)


def test_boolean_query_on_a_recursive_predicate():
    program = build_program(CYCLIC_EDGES, PATH_RULES)
    result = solve(program, Implication(ans(), path(Constant("a"), Constant("d"))))
    assert result == pytest.approx({(): CYCLIC_PATHS["a", "d"]})


def test_mutually_recursive_predicates():
    """Paths of odd and of even length, by their possible worlds."""
    rules = (
        Implication(odd(x, y), edge(x, y)),
        Implication(odd(x, y), Conjunction((edge(x, z), even(z, y)))),
        Implication(even(x, y), Conjunction((edge(x, z), odd(z, y)))),
    )
    program = build_program(CYCLIC_EDGES, rules)

    def walks(world):
        odd_walks = set(world["edge"])
        while True:
            even_walks = {
                (a, d) for a, b in world["edge"] for c, d in odd_walks
                if b == c
            }
            new_odd = odd_walks | {
                (a, d) for a, b in world["edge"] for c, d in even_walks
                if b == c
            }
            if new_odd == odd_walks:
                return odd_walks, even_walks
            odd_walks = new_odd

    for predicate, position in ((odd, 0), (even, 1)):
        result = solve(program, Implication(ans(x, y), predicate(x, y)))
        expected = possible_worlds(
            {"edge": CYCLIC_EDGES},
            lambda world: walks(world)[position]
        )
        assert result == pytest.approx(expected)


def test_recursive_predicate_under_a_non_recursive_rule():
    labels = {("c",): 0.4, ("d",): 0.5}
    rules = PATH_RULES + (
        Implication(ok(y), Conjunction((path(Constant("a"), y), label(y)))),
    )
    program = build_program(ACYCLIC_EDGES, rules, label=labels)
    result = solve(program, Implication(ans(y), ok(y)))
    expected = possible_worlds(
        {"edge": ACYCLIC_EDGES, "label": labels},
        lambda world: {
            (b,) for a, b in transitive_closure(world["edge"])
            if a == "a" and (b,) in world["label"]
        }
    )
    assert result == pytest.approx(expected)


def test_recursive_rule_with_a_probabilistic_choice():
    """Of the edges leaving ``a``, only one is in each world."""
    choice = {("a", "b"): 0.3, ("a", "c"): 0.7}
    others = {("b", "c"): 0.6, ("c", "d"): 0.9}
    link, pick = Symbol("link"), Symbol("pick")
    program = CPLogicProgram()
    program.add_probabilistic_facts_from_tuples(
        link, {(p, *pair) for pair, p in others.items()}
    )
    program.add_probabilistic_choice_from_tuples(
        pick, {(p, *pair) for pair, p in choice.items()}
    )
    program.walk(Union(tuple(
        rule
        for hop in (link, pick)
        for rule in (
            Implication(path(x, y), hop(x, y)),
            Implication(path(x, y), Conjunction((hop(x, z), path(z, y)))),
        )
    )))
    result = solve(program, Implication(ans(x, y), path(x, y)))

    expected = {}
    for picked, p_picked in choice.items():
        for edges, weight in possible_worlds_of(others):
            world = set(edges) | {picked}
            for pair in transitive_closure(world):
                expected[pair] = expected.get(pair, 0.) + p_picked * weight
    assert result == pytest.approx(expected)


def possible_worlds_of(edges):
    """The sets of edges of the worlds of independent edges, with their
    probability."""
    items = list(edges.items())
    for present in itertools.product((False, True), repeat=len(items)):
        weight = 1.
        chosen = []
        for (pair, p), included in zip(items, present):
            weight *= p if included else 1 - p
            if included:
                chosen.append(pair)
        yield chosen, weight


@pytest.mark.parametrize(
    "solver",
    [
        small_dichotomy_theorem_based_solver.solve_succ_query,
        dalvi_suciu_lift.solve_succ_query,
    ]
)
def test_lifted_solvers_decline_recursive_predicates(solver):
    program = build_program(ACYCLIC_EDGES, PATH_RULES)
    with pytest.raises(UnsupportedSolverError):
        solver(Implication(ans(x, y), path(x, y)), program)


def test_flattening_a_recursive_program_is_an_unsupported_solver_error():
    program = build_program(ACYCLIC_EDGES, PATH_RULES)
    with pytest.raises(UnsupportedSolverError):
        flatten_query(path(x, y), program)


def test_non_recursive_query_does_not_use_the_step_program(monkeypatch):
    """Without recursive predicates the program is solved as it is."""
    def fail(*args):
        raise AssertionError("A step program was built")

    monkeypatch.setattr(weighted_model_counting, "RecursiveStepProgram", fail)
    program = build_program(ACYCLIC_EDGES, ())
    result = solve(program, Implication(ans(x, y), edge(x, y)))
    assert result == pytest.approx(ACYCLIC_EDGES)


def test_recursive_predicate_negated_by_a_non_recursive_rule():
    """``unreached(y)`` holds when ``y`` is a node of a world that no path
    from ``a`` reaches."""
    nodes = {(n,): 1. for n in "abcd"}
    rules = PATH_RULES + (
        Implication(
            ok(y), Conjunction((
                Symbol("node")(y), Negation(path(Constant("a"), y))
            ))
        ),
    )
    program = build_program(ACYCLIC_EDGES, rules)
    program.add_extensional_predicate_from_tuples(
        Symbol("node"), set(nodes)
    )
    result = solve(program, Implication(ans(y), ok(y)))
    expected = possible_worlds(
        {"edge": ACYCLIC_EDGES},
        lambda world: {
            (n,) for n in "abcd"
            if ("a", n) not in transitive_closure(world["edge"])
        }
    )
    assert result == pytest.approx(expected)


def test_negation_of_another_recursive_predicate_is_unsupported():
    """Iterating ``q`` and ``p`` together would make ``p`` true where
    ``q`` is not yet, and keep it: the least model has no ``p``."""
    f, g, h, k, p, q = (Symbol(n) for n in "fghkpq")
    program = CPLogicProgram()
    for symbol, tuples in (
        (f, {(0.5, "a")}), (g, {(0.5, "a", "b")}), (h, {(0.5, "b"), (0.5, "c")}),
        (k, {(0.5, "b", "c"), (0.5, "c", "b")}),
    ):
        program.add_probabilistic_facts_from_tuples(symbol, tuples)
    program.walk(Union((
        Implication(q(x), f(x)),
        Implication(q(x), Conjunction((q(y), g(y, x)))),
        Implication(p(x), Conjunction((h(x), Negation(q(x))))),
        Implication(p(x), Conjunction((p(y), k(y, x)))),
    )))
    with pytest.raises(UnsupportedSolverError):
        solve_succ_query(Implication(ans(x), p(x)), program)


def test_function_application_in_the_head_of_a_recursive_rule_is_unsupported():
    """The rule generates a new tuple at each round, for ever."""
    n, depth = Symbol("n"), Symbol("depth")
    program = CPLogicProgram()
    program.add_probabilistic_facts_from_tuples(
        edge, {(p, *pair) for pair, p in CYCLIC_EDGES.items()}
    )
    program.walk(Union((
        Implication(depth(x, Constant(0)), edge(x, y)),
        Implication(
            depth(x, Constant(operator.add)(n, Constant(1))),
            Conjunction((depth(y, n), edge(y, x)))
        ),
    )))
    with pytest.raises(UnsupportedSolverError):
        solve_succ_query(Implication(ans(x, n), depth(x, n)), program)


def test_constants_and_repeated_variables_in_the_head_of_a_recursive_rule():
    links = {("a", "b"): 0.5, ("b", "c"): 0.6, ("c", "b"): 0.7}
    bases = {("c",): 0.4, ("a",): 0.3}
    a = Constant("a")
    rules = (
        Implication(reach(a, y), link(a, y)),
        Implication(reach(a, y), Conjunction((reach(a, z), link(z, y)))),
        Implication(loop(x, x), base(x)),
        Implication(loop(x, x), Conjunction((link(x, y), loop(y, y)))),
    )
    program = CPLogicProgram()
    for symbol, tuples in ((link, links), (base, bases)):
        program.add_probabilistic_facts_from_tuples(
            symbol, {(p, *row) for row, p in tuples.items()}
        )
    program.walk(Union(rules))
    facts = {"link": links, "base": bases}

    result = solve(program, Implication(ans(y), reach(a, y)))
    expected = possible_worlds(
        facts,
        lambda world: {
            (d,) for s, d in transitive_closure(world["link"]) if s == "a"
        }
    )
    assert result == pytest.approx(expected)

    result = solve(program, Implication(ans(x, y), loop(x, y)))

    def loops(world):
        has_loop = set(world["base"])
        closure = transitive_closure(world["link"])
        return {
            (n, n) for (n,) in has_loop | {
                (s,) for s, d in closure if (d,) in has_loop
            }
        }

    assert result == pytest.approx(possible_worlds(facts, loops))
