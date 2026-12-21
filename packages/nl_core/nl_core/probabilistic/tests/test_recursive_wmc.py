"""Tests of the weighted model counting of recursive predicates."""

import operator

import pytest

from nl_expr.config import config
from nl_expr.exceptions import (
    NeuroLangException, RecursiveProgramError, UnsupportedSolverError
)
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction, Implication, Negation, Union

pytest.importorskip("pysdd")

from ...datalog.expression_processing import (  # noqa: E402
    FlattenQueryInNonRecursiveUCQ, flatten_query
)
from ...datalog.instance import MapInstance  # noqa: E402
from .. import dalvi_suciu_lift  # noqa: E402
from .. import small_dichotomy_theorem_based_solver  # noqa: E402
from ..cplogic.program import CPLogicProgram  # noqa: E402
from ..weighted_model_counting import (  # noqa: E402
    LineageInstance, solve_succ_query
)

edge, path, odd, even, ans = (
    Symbol(n) for n in ("edge", "path", "odd", "even", "ans")
)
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
ACYCLIC_PATHS = PROBLOG[1][1]
NODES = {(n,): 1. for n in "abcd"}


def solve(rules, head, body, **facts):
    program = CPLogicProgram()
    for name, probabilities in facts.items():
        program.add_probabilistic_facts_from_tuples(
            Symbol(name), {(p, *row) for row, p in probabilities.items()}
        )
    program.walk(Union(rules))
    result = solve_succ_query(Implication(head, body), program)
    df = result.relation.value.as_pandas_dataframe()
    probabilities = df.pop(result.provenance_column.value)
    return dict(zip(df.itertuples(index=False, name=None), probabilities))


@pytest.mark.parametrize("edges, paths", PROBLOG)
def test_path_probabilities_are_those_of_problog(edges, paths):
    expected = {tuple(pair): p for pair, p in paths.items()}
    result = solve(PATH_RULES, ans(x, y), path(x, y), edge=edges)
    assert result == pytest.approx(expected)
    boolean = ans(), path(Constant("a"), Constant("d"))
    result = solve(PATH_RULES, *boolean, edge=edges)
    assert result == pytest.approx({(): paths["ad"]})


@pytest.mark.parametrize("edges, paths", PROBLOG)
def test_non_linear_and_mutually_recursive_rules(edges, paths):
    """Two other definitions of ``path``."""
    non_linear = (
        Implication(path(x, y), edge(x, y)),
        Implication(path(x, y), Conjunction((path(x, z), path(z, y)))),
    )
    mutual = (
        Implication(odd(x, y), edge(x, y)),
        Implication(odd(x, y), Conjunction((edge(x, z), even(z, y)))),
        Implication(even(x, y), Conjunction((edge(x, z), odd(z, y)))),
        Implication(path(x, y), odd(x, y)),
        Implication(path(x, y), even(x, y)),
    )
    for rules in (non_linear, mutual):
        result = solve(rules, ans(x, y), path(x, y), edge=edges)
        assert result == pytest.approx(
            {tuple(pair): p for pair, p in paths.items()}
        )


def test_constants_and_repeated_variables_in_the_head():
    """The paths from ``a``, and the reflexive and transitive closure."""
    walk, from_a, node = Symbol("walk"), Symbol("from_a"), Symbol("node")
    a = Constant("a")
    rules = (
        Implication(walk(x, x), node(x)),
        Implication(walk(x, y), Conjunction((walk(x, z), edge(z, y)))),
        Implication(from_a(a, y), edge(a, y)),
        Implication(from_a(a, y), Conjunction((from_a(a, z), edge(z, y)))),
    )
    expected = {tuple(pair): p for pair, p in ACYCLIC_PATHS.items()}
    result = solve(
        rules, ans(x, y), from_a(x, y), edge=ACYCLIC, node=NODES
    )
    assert result == pytest.approx(
        {pair: p for pair, p in expected.items() if pair[0] == "a"}
    )
    result = solve(rules, ans(x, y), walk(x, y), edge=ACYCLIC, node=NODES)
    assert result == pytest.approx(
        {**expected, **{(n, n): 1. for n in "abcd"}}
    )


def test_negation_of_a_recursive_predicate_by_a_non_recursive_rule():
    unreached, node = Symbol("unreached"), Symbol("node")
    rules = PATH_RULES + (Implication(
        unreached(y), Conjunction((node(y), Negation(path(Constant("a"), y))))
    ),)
    result = solve(
        rules, ans(y), unreached(y), edge=ACYCLIC, node=NODES
    )
    assert result == pytest.approx(
        {(n,): 1 - ACYCLIC_PATHS.get("a" + n, 0.) for n in "abcd"}
    )


f, g, h, k, p, q, r, d = (Symbol(n) for n in "fghkpqrd")
Q = (Implication(q(x), f(x)), Implication(q(x), Conjunction((q(y), g(y, x)))))
P = Implication(p(x), Conjunction((p(y), k(y, x))))
DECLINED = {
    "in a cycle": (Implication(p(x), Conjunction((f(x), Negation(p(x))))),),
    "of another recursive predicate": Q + (
        P, Implication(p(x), Conjunction((h(x), Negation(q(x)))))
    ),
    "through an intermediate rule": Q + (
        P, Implication(p(x), r(x)),
        Implication(r(x), Conjunction((h(x), Negation(q(x))))),
    ),
}
FACTS = {
    "f": {("a",): 0.5}, "g": {("a", "b"): 0.5}, "h": {("b",): 0.5},
    "k": {("b", "c"): 0.5},
}


@pytest.mark.parametrize("rules", DECLINED.values(), ids=list(DECLINED))
def test_negation_in_a_recursive_rule_is_declined(rules):
    with pytest.raises(UnsupportedSolverError):
        solve(rules, ans(x), p(x), **FACTS)


def test_head_with_a_function_application_is_declined():
    rules = (
        Implication(d(x, Constant(0)), f(x)),
        Implication(
            d(x, Constant(operator.add)(y, Constant(1))),
            Conjunction((d(x, y), f(x)))
        ),
    )
    with pytest.raises(UnsupportedSolverError):
        solve(rules, ans(x, y), d(x, y), **FACTS)


def test_union_of_lineage_instances_has_no_empty_relation():
    """An empty relation has no arity: it is left to the symbol table."""
    union = (
        LineageInstance({odd: [("node", "a", "b")]})
        | MapInstance({even: []})
    )
    assert set(union.elements) == {odd}


def test_chase_that_does_not_converge_in_the_iterations_allowed(monkeypatch):
    monkeypatch.setattr(config, "get_chase_max_iterations", lambda: 1)
    with pytest.raises(NeuroLangException, match="did not converge"):
        solve(PATH_RULES, ans(x, y), path(x, y), edge=ACYCLIC)


@pytest.mark.parametrize(
    "solver",
    [
        small_dichotomy_theorem_based_solver.solve_succ_query,
        dalvi_suciu_lift.solve_succ_query,
        lambda query, program: flatten_query(query.antecedent, program),
    ],
    ids=["small_dichotomy", "dalvi_suciu", "flatten_query"]
)
def test_lifted_solvers_decline_recursive_predicates(solver, monkeypatch):
    def refuse_to_walk(*args):
        raise AssertionError("The query was walked.")

    program = CPLogicProgram()
    program.walk(Union(PATH_RULES))
    monkeypatch.setattr(FlattenQueryInNonRecursiveUCQ, "walk", refuse_to_walk)
    with pytest.raises(RecursiveProgramError):
        solver(Implication(ans(x, y), path(x, y)), program)
