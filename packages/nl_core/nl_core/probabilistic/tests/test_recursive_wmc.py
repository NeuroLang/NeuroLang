"""Tests of the weighted model counting of recursive predicates."""

import ast
import itertools
import operator
import os
import random
import subprocess
import sys

import pandas as pd
import pytest

from nl_expr.exceptions import UnsupportedSolverError
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    Conjunction, Implication, Negation, Union
)

pytest.importorskip("pysdd")

from ..cplogic.program import CPLogicProgram  # noqa: E402
from ..weighted_model_counting import (  # noqa: E402
    SDDSemiring,
    deterministic_support,
    solve_succ_query,
    solve_succ_query_sdd_direct,
)
from .test_ground_circuit import Counting, MaxProduct  # noqa: E402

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


def solve(
    rules, head, body, semiring=None, choices=None, deterministic=None,
    **facts
):
    program = CPLogicProgram()
    for name, probabilities in (choices or {}).items():
        program.add_probabilistic_choice_from_tuples(
            Symbol(name), [(p, *row) for row, p in probabilities.items()]
        )
    for name, rows in (deterministic or {}).items():
        program.add_extensional_predicate_from_tuples(Symbol(name), rows)
    for name, probabilities in facts.items():
        program.add_probabilistic_facts_from_tuples(
            Symbol(name), [(p, *row) for row, p in probabilities.items()]
        )
    program.walk(Union(rules))
    query = Implication(head, body)
    result = (
        solve_succ_query(query, program) if semiring is None
        else solve_succ_query_sdd_direct(query, program, semiring=semiring)
    )
    df = result.relation.value.as_pandas_dataframe()
    probabilities = df.pop(result.provenance_column.value)
    columns = [arg.name for arg in head.args if isinstance(arg, Symbol)]
    if columns:
        df = df[columns]
    return dict(zip(df.itertuples(index=False, name=None), probabilities))


@pytest.mark.parametrize("edges, paths", PROBLOG)
def test_path_probabilities_are_those_of_problog(edges, paths):
    expected = {tuple(pair): p for pair, p in paths.items()}
    result = solve(PATH_RULES, ans(x, y), path(x, y), edge=edges)
    assert result == pytest.approx(expected)
    boolean = ans(), path(Constant("a"), Constant("d"))
    result = solve(PATH_RULES, *boolean, edge=edges)
    assert result == pytest.approx({(): paths["ad"]})


# Another definition of ``path``.
MUTUAL = (
    Implication(odd(x, y), edge(x, y)),
    Implication(odd(x, y), Conjunction((edge(x, z), even(z, y)))),
    Implication(even(x, y), Conjunction((edge(x, z), odd(z, y)))),
    Implication(path(x, y), odd(x, y)),
    Implication(path(x, y), even(x, y)),
)


@pytest.mark.parametrize("edges, paths", PROBLOG)
def test_mutually_recursive_rules(edges, paths):
    result = solve(MUTUAL, ans(x, y), path(x, y), edge=edges)
    assert result == pytest.approx(
        {tuple(pair): p for pair, p in paths.items()}
    )


# The edges of a random graph of 20 nodes and the probabilities that ProbLog
# gives to the paths from n0.
RANDOM_20 = {
    ("n0", "n12"): 0.618, ("n0", "n13"): 0.235, ("n0", "n16"): 0.282,
    ("n0", "n17"): 0.11, ("n0", "n19"): 0.26, ("n12", "n11"): 0.836,
    ("n12", "n13"): 0.539, ("n12", "n6"): 0.424, ("n13", "n0"): 0.375,
    ("n14", "n15"): 0.778, ("n14", "n8"): 0.383, ("n14", "n9"): 0.828,
    ("n15", "n0"): 0.627, ("n15", "n1"): 0.587, ("n15", "n17"): 0.684,
    ("n15", "n7"): 0.407, ("n16", "n12"): 0.786, ("n16", "n13"): 0.864,
    ("n16", "n3"): 0.851, ("n16", "n6"): 0.51, ("n17", "n11"): 0.203,
    ("n17", "n3"): 0.722, ("n18", "n1"): 0.264, ("n18", "n12"): 0.86,
    ("n18", "n15"): 0.485, ("n2", "n14"): 0.392, ("n2", "n8"): 0.544,
    ("n3", "n10"): 0.853, ("n3", "n15"): 0.431, ("n4", "n18"): 0.751,
    ("n5", "n11"): 0.432, ("n5", "n16"): 0.101, ("n5", "n9"): 0.532,
    ("n6", "n13"): 0.729, ("n7", "n11"): 0.365, ("n7", "n14"): 0.58,
    ("n7", "n18"): 0.744, ("n7", "n19"): 0.608, ("n9", "n18"): 0.541,
    ("n9", "n19"): 0.245,
}
PROBLOG_FROM_N0 = {
    "n12": 0.707766634447, "n13": 0.676126171875, "n16": 0.282,
    "n17": 0.17296541164, "n19": 0.285502297019, "n11": 0.606339211606,
    "n6": 0.387392421286, "n0": 0.307132184681, "n3": 0.30034262956,
    "n1": 0.080641663636, "n7": 0.05268520305, "n10": 0.256192263015,
    "n15": 0.12944767334, "n8": 0.011703491005, "n9": 0.025301541913,
    "n14": 0.030557417769, "n18": 0.042701953418,
}


def test_random_graph_of_20_nodes_is_that_of_problog():
    result = solve(PATH_RULES, ans(x, y), path(x, y), edge=RANDOM_20)
    assert len(result) == 255
    assert {
        target: p for (source, target), p in result.items() if source == "n0"
    } == pytest.approx(PROBLOG_FROM_N0, abs=1e-11)


def simple_paths(edges, source, target):
    """The probability of each walk from source to target without a repeated
    edge, by brute force."""
    def walks(node, used):
        for (start, end), p in edges.items():
            if start == node and (start, end) not in used:
                if end == target:
                    yield p
                for rest in walks(end, used | {(start, end)}):
                    yield p * rest
    return list(walks(source, frozenset()))


def test_deterministic_relation_in_a_recursive_rule():
    ok = Symbol("ok")
    rules = (
        Implication(path(x, y), Conjunction((edge(x, y), ok(y)))),
        Implication(path(x, y), Conjunction((edge(x, z), path(z, y), ok(y)))),
    )
    result = solve(
        rules, ans(x, y), path(x, y), edge=CYCLIC,
        deterministic={"ok": {("b",), ("c",), ("d",)}}
    )
    assert result == pytest.approx({
        tuple(pair): p for pair, p in PROBLOG[0][1].items() if pair[1] != "a"
    })


def brute_force_reach(start, edges, choice, blocking=False):
    """The probability that each node is reached from `start` over the
    `edges` that hold and the arc picked by `choice` (a mutually exclusive
    choice among arcs) or, with `blocking`, with the node picked by `choice`
    not entered."""
    reached = {}
    for pick, pick_probability in choice.items():
        for kept in itertools.product((True, False), repeat=len(edges)):
            weight = pick_probability
            arcs = [] if blocking else [pick]
            for keep, (arc, probability) in zip(kept, edges.items()):
                weight *= probability if keep else 1 - probability
                if keep and not (blocking and arc[1] == pick[0]):
                    arcs.append(arc)
            seen, frontier = {start}, [start]
            while frontier:
                node = frontier.pop()
                for source, target in arcs:
                    if source == node and target not in seen:
                        seen.add(target)
                        frontier.append(target)
            for node in seen:
                reached[(node,)] = reached.get((node,), 0.) + weight
    return reached


REACH = Symbol("reach")
START = Symbol("start")
REACH_RULES = (
    Implication(REACH(x), START(x)),
    Implication(REACH(y), Conjunction((REACH(x), edge(x, y)))),
)
CHOICE_ARCS = {("a", "b"): .4, ("a", "c"): .3, ("c", "a"): .3}
CYCLE_EDGES = {("b", "c"): .5, ("c", "d"): .9, ("c", "b"): .6}


def test_probabilistic_choice_on_cyclic_data():
    rules = REACH_RULES + (
        Implication(REACH(y), Conjunction((REACH(x), Symbol("step")(x, y)))),
    )
    result = solve(
        rules, ans(x), REACH(x), start={("a",): 1.},
        choices={"step": CHOICE_ARCS}, edge=CYCLE_EDGES
    )
    assert result == pytest.approx(
        brute_force_reach("a", CYCLE_EDGES, CHOICE_ARCS)
    )


CHOSEN_START = {("a",): .4, ("c",): .6}


def reach_from_a_chosen_start(semiring=None):
    return solve(
        REACH_RULES, ans(x), REACH(x), semiring=semiring,
        choices={"start": CHOSEN_START}, edge=CYCLIC
    )


def test_choice_of_the_start_on_a_cyclic_graph_of_independent_facts():
    paths = PROBLOG[0][1]
    assert reach_from_a_chosen_start() == pytest.approx({
        (target,): sum(
            weight * (1. if source == target else paths[source + target])
            for (source,), weight in CHOSEN_START.items()
        )
        for target in "abcd"
    })


class RecordedSDDSemiring(SDDSemiring):
    """The SDDs, keeping the last instance."""

    def __init__(self, *args):
        super().__init__(*args)
        RecordedSDDSemiring.last = self


def test_variables_of_the_choice_are_the_first():
    reach_from_a_chosen_start(RecordedSDDSemiring)
    semiring = RecordedSDDSemiring.last
    options = len(CHOSEN_START)
    # the probabilities of the options of a choice given that none of the
    # options before holds
    assert [semiring.probabilities[v] for v in range(1, options + 1)] == [
        .4, 1.
    ]
    assert sorted(
        semiring.probabilities[v]
        for v in range(options + 1, options + len(CYCLIC) + 1)
    ) == sorted(CYCLIC.values())
    assert len(semiring.probabilities) == options + len(CYCLIC)
    assert semiring.manager.var_count() == options + len(CYCLIC)


def test_choice_of_more_options_than_the_recursion_limit(recursion_limit):
    """The options of a choice are chained: no expression is nested as deep
    as the choice is long."""
    options = recursion_limit
    rules = (
        Implication(REACH(x), START(x)),
        Implication(REACH(y), Conjunction((REACH(x), Symbol("step")(x, y)))),
    )
    arcs = {("a", f"n{i}"): 1. / options for i in range(options)}
    result = solve(
        rules, ans(x), REACH(x), start={("a",): 1.},
        choices={"step": arcs}
    )
    assert result[("a",)] == pytest.approx(1.)
    assert [result[(target,)] for _, target in arcs] == pytest.approx(
        [1. / options] * options
    )


def test_choice_as_the_start_of_a_chain_of_facts():
    """The reach of the nodes of a chain from a node chosen among 300: the
    diagrams of the options are too deep for a linear vtree."""
    options, reach, start, p = 300, Symbol("reach"), Symbol("start"), .9
    rules = (
        Implication(reach(x), start(x)),
        Implication(reach(y), Conjunction((reach(x), edge(x, y)))),
    )
    result = solve(
        rules, ans(x), reach(x),
        choices={"start": {(f"n{i}",): 1. / options for i in range(options)}},
        edge={(f"n{i}", f"n{i + 1}"): p for i in range(options)}
    )
    assert result == pytest.approx({
        (f"n{j}",): sum(
            p ** (j - i) for i in range(min(j + 1, options))
        ) / options
        for j in range(options + 1)
    })


def test_finalize_of_a_false_and_of_a_true_formula():
    semiring = SDDSemiring()
    values = pd.Series([semiring.manager.false(), semiring.manager.true()])
    assert list(semiring.finalize(values)) == [0., 1.]


def test_sdd_semiring_given_explicitly():
    for edges, paths in PROBLOG:
        result = solve(
            PATH_RULES, ans(x, y), path(x, y), semiring=SDDSemiring,
            edge=edges
        )
        assert result == pytest.approx(
            {tuple(pair): p for pair, p in paths.items()}
        )


def test_negated_probabilistic_choice_in_a_recursive_rule():
    """The nodes that the choice blocks are not entered."""
    blocked = {("b",): .3, ("c",): .4, ("e",): .3}
    rules = (
        Implication(REACH(x), START(x)),
        Implication(REACH(y), Conjunction((
            REACH(x), edge(x, y), Negation(Symbol("blocked")(y))
        ))),
    )
    edges = {("a", "b"): .5, ("a", "c"): .4, **CYCLE_EDGES}
    result = solve(
        rules, ans(x), REACH(x), start={("a",): 1.},
        choices={"blocked": blocked}, edge=edges
    )
    assert result == pytest.approx(brute_force_reach(
        "a", edges, {(node,): p for (node,), p in blocked.items()},
        blocking=True
    ))


def test_probabilistic_choice_needs_a_semiring_with_a_monus():
    rules = REACH_RULES + (
        Implication(REACH(y), Conjunction((REACH(x), Symbol("step")(x, y)))),
    )
    with pytest.raises(UnsupportedSolverError):
        solve(
            rules, ans(x), REACH(x), start={("a",): 1.}, semiring=MaxProduct,
            choices={"step": CHOICE_ARCS}, edge=CYCLE_EDGES
        )


def test_variables_are_numbered_whatever_the_hash_seed():
    """The order of the facts in the SDD must not depend on the order of
    sets of strings."""
    script = (
        "from nl_core.probabilistic.tests.test_recursive_wmc import (\n"
        "    PATH_RULES, RANDOM_6, RecordedSDDSemiring, ans, path, solve, x,\n"
        "    y)\n"
        "solve(PATH_RULES, ans(x, y), path(x, y),\n"
        "      semiring=RecordedSDDSemiring, edge=RANDOM_6)\n"
        "print(RecordedSDDSemiring.last.probabilities)\n"
    )
    orders = {
        subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            check=True, env={**os.environ, "PYTHONHASHSEED": seed}
        ).stdout
        for seed in ("1", "2")
    }
    assert len(orders) == 1


def test_recursive_predicate_without_tuples():
    rules = (
        Implication(path(x, y), Conjunction((edge(x, y), Symbol("flag")(y)))),
        Implication(path(x, y), Conjunction((edge(x, z), path(z, y)))),
    )
    result = solve(
        rules, ans(x, y), path(x, y), edge=CYCLIC, flag={("z",): 1.}
    )
    assert result == {}


@pytest.mark.parametrize("head, body", (
    (ans(x, y), path(x, y)), (ans(), path(Constant("a"), Constant("d"))),
), ids=("all pairs", "ground query"))
def test_counting_semiring_on_cyclic_data_is_declined(head, body, breaking):
    """The count of the walks never stops growing: the fixpoint declines
    it, as the semiring does not set `idempotent`."""
    with pytest.raises(UnsupportedSolverError):
        solve(PATH_RULES, head, body, semiring=Counting, edge=CYCLIC)


def test_recursive_query_on_certain_facts():
    """No probabilistic fact in the circuit: every tuple is true."""
    result = solve(
        PATH_RULES, ans(x, y), path(x, y),
        deterministic={"edge": set(ACYCLIC)}
    )
    assert result == {tuple(pair): 1. for pair in ACYCLIC_PATHS}


def test_other_semiring_gives_the_most_probable_derivation():
    result = solve(
        PATH_RULES, ans(x, y), path(x, y), semiring=MaxProduct, edge=CYCLIC
    )
    expected = {
        (source, target): max(walks)
        for source in "abcd" for target in "abcd"
        if (walks := simple_paths(CYCLIC, source, target))
    }
    assert result == pytest.approx(expected)


def test_value_0_of_another_semiring_is_kept():
    """Its values need not be probabilities."""
    edges = {("a", "b"): 0.}
    assert solve(
        PATH_RULES, ans(x, y), path(x, y), semiring=MaxProduct, edge=edges
    ) == edges


NON_LINEAR = (
    Implication(path(x, y), edge(x, y)),
    Implication(path(x, y), Conjunction((path(x, z), path(z, y)))),
)
PATHS = {tuple(pair) for pair in ACYCLIC_PATHS}
# A non-recursive rule that joins a recursive predicate with itself.
SELF_JOIN = (
    Implication(odd(x, y), edge(x, y)),
    Implication(odd(x, y), Conjunction((edge(x, z), odd(z, y)))),
    Implication(even(x, y), Conjunction((odd(x, z), odd(z, y)))),
)


@pytest.mark.parametrize("rules, predicate, expected", (
    (NON_LINEAR, path, PATHS),
    (SELF_JOIN, even, {
        (a, c) for a, b in PATHS for b2, c in PATHS if b == b2
    }),
), ids=("non_linear", "self_join"))
def test_support_of_the_rules(rules, predicate, expected):
    program = CPLogicProgram()
    program.add_probabilistic_facts_from_tuples(
        edge, {(p, *row) for row, p in ACYCLIC.items()}
    )
    program.walk(Union(rules))
    support = deterministic_support(program, [predicate])
    assert set(support.elements[predicate].itervalues()) == expected


def test_non_linear_rule_on_acyclic_data_beside_a_cyclic_component():
    cyc, cedge = Symbol("cyc"), Symbol("cedge")
    rules = NON_LINEAR + (
        Implication(cyc(x, y), cedge(x, y)),
        Implication(cyc(x, y), Conjunction((cedge(x, z), cyc(z, y)))),
    )
    result = solve(
        rules, ans(x, y), Conjunction((path(x, y), cyc(x, y))),
        edge=ACYCLIC, cedge=CYCLIC
    )
    expected = {
        (a, b): ACYCLIC_PATHS[a + b] * PROBLOG[0][1][a + b]
        for a, b in map(tuple, ACYCLIC_PATHS)
    }
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("body, expected", [
    (Negation(Symbol("p")(Constant("a"))), {()}),
    (
        Conjunction((Symbol("s")(x), Negation(Symbol("p")(x)))),
        {("a",), ("b",)},
    ),
    (Negation(Symbol("nd")(Constant("b"))), set()),
], ids=("lone_negation", "conjunction", "deterministic"))
def test_support_of_a_rule_with_negated_atoms(body, expected):
    """The negated probabilistic atoms are dropped, a lone one included;
    a deterministic one is kept."""
    head = Symbol("f")(*[x] * (len(next(iter(expected), ())) > 0))
    program = CPLogicProgram()
    program.add_probabilistic_facts_from_tuples(
        Symbol("p"), [(.25, "a"), (.5, "b")]
    )
    program.add_extensional_predicate_from_tuples(
        Symbol("s"), [("a",), ("b",)]
    )
    program.add_extensional_predicate_from_tuples(Symbol("nd"), [("b",)])
    program.walk(Implication(head, body))
    support = deterministic_support(program, [Symbol("f")])
    assert set(support.elements[Symbol("f")].itervalues()) == expected


# A random graph of 6 nodes and the probabilities that ProbLog gives to the
# paths from n0.
RANDOM_6 = {
    ("n0", "n2"): 0.478, ("n0", "n4"): 0.181, ("n0", "n5"): 0.447,
    ("n1", "n2"): 0.589, ("n2", "n1"): 0.83, ("n2", "n4"): 0.873,
    ("n3", "n2"): 0.482, ("n3", "n5"): 0.792, ("n4", "n1"): 0.308,
    ("n4", "n3"): 0.744, ("n5", "n2"): 0.539, ("n5", "n4"): 0.111,
}
PROBLOG_RANDOM_6 = {
    "n1": 0.57648102153, "n2": 0.649511664101, "n3": 0.466029164272,
    "n4": 0.626383285312, "n5": 0.617344746001,
}


@pytest.mark.parametrize("edges, paths", (
    (CYCLIC, {tuple(pair): p for pair, p in PROBLOG[0][1].items()}),
    (RANDOM_6, {("n0", t): p for t, p in PROBLOG_RANDOM_6.items()}),
))
def test_non_linear_rule_on_cyclic_graph_is_that_of_problog(edges, paths):
    """The paths from the sources of `paths`."""
    sources = {source for source, _ in paths}
    result = solve(NON_LINEAR, ans(x, y), path(x, y), edge=edges)
    assert {
        pair: p for pair, p in result.items() if pair[0] in sources
    } == pytest.approx(paths, abs=1e-11)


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


def test_negation_of_a_fact_in_a_recursive_rule():
    reach, start, blocked = Symbol("reach"), Symbol("start"), Symbol("blocked")
    rules = (
        Implication(reach(x), start(x)),
        Implication(
            reach(y), Conjunction((reach(x), edge(x, y), Negation(blocked(y))))
        ),
    )
    result = solve(
        rules, ans(x), reach(x), edge=CYCLIC, start={("a",): 1.},
        blocked={("c",): .4}
    )
    assert result == pytest.approx(
        {("a",): 1., ("b",): .5, ("c",): .18, ("d",): .162}
    )


cnt, start, limit, m, n = (
    Symbol(name) for name in ("cnt", "start", "limit", "m", "n")
)
# The counter stops at the deterministic limit 3: a probabilistic start at 0
# or at 2 counts up to it, and the negation of `limit` is the same in every
# world.
COUNTER_RULES = (
    Implication(cnt(n), start(n)),
    Implication(cnt(n), Conjunction((
        cnt(m),
        Constant(operator.eq)(n, Constant(operator.add)(m, Constant(1))),
        Negation(limit(m)),
    ))),
)
COUNTER_TIMEOUT = 120


def count_to_the_limit():
    return solve(
        COUNTER_RULES, ans(n), cnt(n),
        deterministic={"limit": [(i,) for i in range(3, 50)]},
        start={(0,): .5, (2,): .4},
    )


def test_deterministic_negation_bounding_a_recursion_terminates():
    """The negation of a deterministic predicate is the same in every world:
    the support of the recursive predicates keeps it, or the chase of the
    support counts up for ever. A subprocess, not to hang if it does."""
    script = (
        "from nl_core.probabilistic.tests.test_recursive_wmc import (\n"
        "    count_to_the_limit)\n"
        "print(sorted(count_to_the_limit().items()))\n"
    )
    try:
        output = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            check=True, timeout=COUNTER_TIMEOUT
        ).stdout
    except subprocess.TimeoutExpired:
        pytest.fail("the support of a recursive predicate does not terminate")
    assert dict(ast.literal_eval(output)) == pytest.approx(
        {(0,): .5, (1,): .5, (2,): .7, (3,): .7}
    )


f, g, h, k, p, q, r, d = (Symbol(n) for n in "fghkpqrd")
Q = (Implication(q(x), f(x)), Implication(q(x), Conjunction((q(y), g(y, x)))))
P = Implication(p(x), Conjunction((p(y), k(y, x))))
NEGATING_P = Implication(p(x), Conjunction((h(x), Negation(q(x)))))
FACTS = {
    "f": {("a",): 0.5}, "g": {("a", "b"): 0.5}, "h": {("b",): 0.5},
    "k": {("b", "c"): 0.5},
}
# p holds at b if h(b) and not q(b) (q(b) needs f(a) and g(a, b)), and at c
# through k(b, c).
STRATIFIED = {
    "of another recursive predicate": Q + (P, NEGATING_P),
    "through an intermediate rule": Q + (
        P, Implication(p(x), r(x)),
        Implication(r(x), Conjunction((h(x), Negation(q(x))))),
    ),
}
DECLINED = {
    "in a cycle": (Implication(p(x), Conjunction((f(x), Negation(p(x))))),),
    "in a mutual cycle": (
        Implication(p(x), Conjunction((f(x), Negation(q(x))))),
        Implication(q(x), p(x)),
    ),
}


@pytest.mark.parametrize(
    "rules", STRATIFIED.values(), ids=list(STRATIFIED)
)
def test_negation_of_a_lower_stratum_in_a_recursive_rule(rules):
    result = solve(rules, ans(x), p(x), **FACTS)
    assert result == pytest.approx({
        ("b",): .5 * (1 - .5 * .5), ("c",): .5 * (1 - .5 * .5) * .5
    })


def test_negation_beside_a_recursive_atom_with_a_repeated_variable():
    """``p(x, x)`` is a selection of ``p``, which is not negated in the
    formula of ``p``."""
    rules = (
        Implication(path(x, y), edge(x, y)),
        Implication(
            path(x, y),
            Conjunction((
                path(x, x), edge(x, y), Negation(Symbol("blocked")(y))
            ))
        ),
    )
    result = solve(
        rules, ans(x, y), path(x, y),
        edge={("a", "a"): .5, ("a", "b"): .6},
        blocked={("b",): .3, ("a",): .4},
    )
    assert result == pytest.approx({("a", "a"): .5, ("a", "b"): .6})


@pytest.mark.parametrize("rules", DECLINED.values(), ids=list(DECLINED))
def test_negation_in_its_own_recursive_component_is_declined(rules):
    with pytest.raises(UnsupportedSolverError):
        solve(rules, ans(x), p(x), **FACTS)


def test_nan_in_a_recursive_predicate_is_declined():
    """A NaN is not equal to itself: the tuples of the steps are not those
    of the support."""
    nan = float("nan")
    with pytest.raises(
        UnsupportedSolverError, match="not in the deterministic support"
    ):
        solve(
            PATH_RULES, ans(x, y), path(x, y),
            edge={(1., nan): .5, (nan, 3.): .6, (3., 1.): .7}
        )


def test_null_in_a_recursive_predicate_beside_text():
    """The support of the rules holds a column of text and, in the rows
    derived from a null, a column of nulls only: the union of the two
    keeps both."""
    edges = {("a", "b"): .5, ("b", None): .6}
    result = solve(PATH_RULES, ans(x, y), path(x, y), edge=edges)
    assert {
        (u, None if pd.isna(v) else v): p for (u, v), p in result.items()
    } == pytest.approx({("a", "b"): .5, ("b", None): .6, ("a", None): .3})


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


def brute_force_path(edges, source, target):
    """The probability that `target` is reached from `source` over the
    `edges` that hold, by brute force over the worlds."""
    probability = 0.
    for kept in itertools.product((True, False), repeat=len(edges)):
        weight, arcs = 1., []
        for keep, (arc, p) in zip(kept, edges.items()):
            weight *= p if keep else 1 - p
            if keep:
                arcs.append(arc)
        seen, frontier = set(), [source]
        while frontier:
            node = frontier.pop()
            for start, end in arcs:
                if start == node and end not in seen:
                    seen.add(end)
                    frontier.append(end)
        probability += weight * (target in seen)
    return probability


def random_cyclic_graph(seed, nodes=6, edges=11):
    rng = random.Random(seed)
    arcs = set()
    while len(arcs) < edges:
        arcs.add(tuple(f"n{i}" for i in rng.sample(range(nodes), 2)))
    return {arc: round(rng.uniform(.1, .9), 3) for arc in sorted(arcs)}


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("rules", (PATH_RULES, NON_LINEAR, MUTUAL), ids=(
    "linear", "non_linear", "mutual"
))
def test_ground_query_on_a_random_cyclic_graph(seed, rules, limit, breaking):
    """A ground query breaks the cycles of its component: the probability
    of the brute force over the worlds, and of the least fixpoint."""
    edges = random_cyclic_graph(seed)
    pair = (Constant("n0"), Constant("n5"))
    expected = {(): pytest.approx(brute_force_path(edges, "n0", "n5"))}
    if expected[()] == 0:
        expected = {}
    assert solve(rules, ans(), path(*pair), edge=edges) == expected
    limit("max_cycle_breaking_states", 0)
    assert solve(rules, ans(), path(*pair), edge=edges) == expected


@pytest.mark.parametrize("node", "abcd")
def test_ground_query_with_a_choice_on_cyclic_data(node, breaking):
    rules = REACH_RULES + (
        Implication(REACH(y), Conjunction((REACH(x), Symbol("step")(x, y)))),
    )
    result = solve(
        rules, ans(), REACH(Constant(node)), start={("a",): 1.},
        choices={"step": CHOICE_ARCS}, edge=CYCLE_EDGES
    )
    expected = brute_force_reach("a", CYCLE_EDGES, CHOICE_ARCS)
    assert result == pytest.approx({(): expected[(node,)]})


@pytest.mark.parametrize("node", "abcde")
def test_ground_query_with_a_negated_choice_on_cyclic_data(node, breaking):
    blocked = {("b",): .3, ("c",): .4, ("e",): .3}
    rules = (
        Implication(REACH(x), START(x)),
        Implication(REACH(y), Conjunction((
            REACH(x), edge(x, y), Negation(Symbol("blocked")(y))
        ))),
    )
    edges = {("a", "b"): .5, ("a", "c"): .4, ("b", "a"): .2, **CYCLE_EDGES}
    result = solve(
        rules, ans(), REACH(Constant(node)), start={("a",): 1.},
        choices={"blocked": blocked}, edge=edges
    )
    expected = brute_force_reach(
        "a", edges, {(n,): p for (n,), p in blocked.items()}, blocking=True
    )
    assert result == (
        pytest.approx({(): expected[(node,)]}) if (node,) in expected else {}
    )


@pytest.mark.parametrize("node", "bc")
def test_ground_query_with_a_negated_lower_stratum(node, limit, breaking):
    """``p`` on the cycle of `k` between b and c: p(c) needs p(b), so the
    cycle adds no derivation."""
    rules = STRATIFIED["of another recursive predicate"]
    facts = {**FACTS, "k": {("b", "c"): .5, ("c", "b"): .5}}
    expected = {"b": .5 * (1 - .5 * .5), "c": .5 * (1 - .5 * .5) * .5}
    for allowed in (None, 0):
        if allowed is not None:
            limit("max_cycle_breaking_states", allowed)
        assert solve(
            rules, ans(), p(Constant(node)), **facts
        ) == pytest.approx({(): expected[node]})
