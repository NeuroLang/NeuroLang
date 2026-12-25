"""Events, all or at least k of them, sharing uncertain rows: the lifted
solvers give the probabilities of an enumeration of the possible worlds."""
import operator
from collections import Counter
from itertools import combinations, product
from math import prod
from random import Random

import pytest

from nl_expr.config import config
from nl_expr.exceptions import NonLiftableException

from neurolang.probabilistic import (
    dalvi_suciu_lift,
    small_dichotomy_theorem_based_solver,
)
from ..probabilistic_frontend import NeurolangPDL

GENES = ("a", "b", "c")
DATASETS = ("d1", "d2")


LIFTED = {
    "probabilistic_solvers": (
        small_dichotomy_theorem_based_solver.solve_succ_query,
        dalvi_suciu_lift.solve_succ_query,
    ),
    "probabilistic_marg_solvers": (
        small_dichotomy_theorem_based_solver.solve_marg_query,
        dalvi_suciu_lift.solve_marg_query,
    ),
}


@pytest.fixture
def inclusion_exclusion_sizes(monkeypatch):
    """The number of clauses of each conjunction that inclusion-exclusion
    plans."""
    sizes = []
    inclusion_exclusion = dalvi_suciu_lift.inclusion_exclusion_conjunction

    def spy(expression, symbol_table):
        sizes.append(len(expression.formulas))
        return inclusion_exclusion(expression, symbol_table)

    monkeypatch.setattr(
        dalvi_suciu_lift, "inclusion_exclusion_conjunction", spy
    )
    return sizes


def _solve(facts, program, tuples=None, solvers=LIFTED):
    nl = NeurolangPDL(**solvers)
    for name, rows in facts.items():
        nl.add_probabilistic_facts_from_tuples(rows, name=name)
    for name, rows in (tuples or {}).items():
        nl.add_tuple_set(rows, name=name)
    return {
        tuple(row[:-1]): row[-1]
        for row in map(tuple, nl.execute_datalog_program(program))
    }


def _enumerate(facts, answers):
    """The probability of each of the `answers` of a world."""
    rows = [(name, row[0], row[1:]) for name in facts for row in facts[name]]
    result = Counter()
    for present in product((False, True), repeat=len(rows)):
        world = {name: set() for name in facts}
        for (name, _, row), here in zip(rows, present):
            if here:
                world[name].add(row)
        for answer in answers(world):
            result[answer] += prod(
                p if here else 1 - p for (_, p, _), here in zip(rows, present)
            )
    return dict(result)


def _facts(seed, **positions):
    """Rows of random probabilities for a random part of the products."""
    random = Random(seed)
    return {
        name: [
            (round(random.uniform(.1, 1), 2),) + row
            for row in product(*domains) if random.random() < .8
        ] or [(.5,) + next(product(*domains))]
        for name, domains in positions.items()
    }


def _evidence(world, gene, *tag):
    return any(
        (d, gene, *tag) in world["te"] and (d,) in world["dr"]
        for d in DATASETS
    )


EVIDENCE = "ev(g) :- te(d, g), dr(d).\n"
CHOSEN = {"chosen": [(g,) for g in GENES]}


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("genes", [GENES[:2], GENES])
def test_all_of_the_events(genes, seed):
    facts = _facts(seed, te=(DATASETS, GENES), dr=(DATASETS,))
    program = EVIDENCE + "ans(p) :- PROB[" + ", ".join(
        f"ev('{g}')" for g in genes
    ) + "] = p."
    expected = _enumerate(facts, lambda world: [()] * all(
        _evidence(world, g) for g in genes
    ))
    result = _solve(facts, program)
    assert result.get((), 0) == pytest.approx(expected.get((), 0))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("k", [2, 3])
def test_at_least_k_of_the_events(k, seed):
    facts = _facts(seed, te=(DATASETS, GENES), dr=(DATASETS,))
    expected = _enumerate(facts, lambda world: [()] * (
        sum(_evidence(world, g) for g in GENES) >= k
    ))
    result = _solve(
        facts,
        EVIDENCE + f"ans(p) :- PROB[COUNT(g) >= {k} | chosen(g), ev(g)] = p.",
        CHOSEN
    )
    assert result.get((), 0) == pytest.approx(expected.get((), 0))


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("event, holds", [
    (
        "ev('a', t), ev('b', t)",
        lambda world, t: _tagged(world, "a", t) and _tagged(world, "b", t)
    ),
    (
        "COUNT(g) >= 2 | chosen(g), ev(g, t)",
        lambda world, t: sum(_tagged(world, g, t) for g in GENES[:2]) >= 2
    ),
])
def test_events_of_each_answer(event, holds, seed):
    """The events are grouped by the answer variable, which the shared rows
    have in one relation and not in the other."""
    facts = _facts(
        seed, te=(DATASETS, GENES[:2], "tu"), dr=(DATASETS,),
        rt=(DATASETS, "tu")
    )
    result = _solve(
        facts,
        "ev(g, t) :- te(d, g, t), dr(d), rt(d, t).\n"
        f"ans(t, p) :- PROB[{event}] = p.",
        {"chosen": [("a",), ("b",)]}
    )
    expected = _enumerate(
        facts, lambda world: [(t,) for t in "tu" if holds(world, t)]
    )
    assert {t: p for t, p in result.items() if p} == pytest.approx(expected)


def _tagged(world, gene, tag):
    return any(
        (d, gene, tag) in world["te"] and (d,) in world["dr"] and
        (d, tag) in world["rt"] for d in DATASETS
    )


@pytest.mark.parametrize("seed", range(3))
def test_events_of_different_relations_with_other_variables(seed):
    """Each event has its own relations, one with a variable projected, and
    the deterministic atom of the shared rows restricts the datasets."""
    facts = _facts(
        seed, te=(DATASETS, "xy"), ue=(DATASETS,), ve=(DATASETS,),
        dr=(DATASETS,)
    )
    result = _solve(
        facts,
        "ans(p) :- PROB[exists(d, s; te(d, s), dr(d), brain(d)), "
        "exists(d; ue(d), dr(d), brain(d)), "
        "exists(d; ve(d), dr(d), brain(d))] = p.",
        {"brain": [("d1",), ("d2",), ("d3",)]}
    )

    def holds(world, event):
        return any((d,) in world["dr"] and event(d) for d in DATASETS)

    expected = _enumerate(facts, lambda world: [()] * (
        holds(world, lambda d: any(d == e for e, _ in world["te"])) and
        holds(world, lambda d: (d,) in world["ue"]) and
        holds(world, lambda d: (d,) in world["ve"])
    ))
    assert result.get((), 0) == pytest.approx(expected.get((), 0))


@pytest.mark.parametrize("program", [
    # another conjunct shares the rows
    "ev(g) :- te(d, g), dr(d), sc(g).\n"
    "ans(p) :- PROB[COUNT(g) >= 2 | chosen(g), ev(g), dr(e)] = p.",
    # no variable is in every uncertain atom
    "ev(g) :- te(d, g), dr(d), sc(g).\n"
    "ans(p) :- PROB[COUNT(g) >= 2 | chosen(g), ev(g)] = p.",
    # nothing bounds the number of events
    "ev(g) :- te(d, g), dr(d).\n"
    "ans(p) :- PROB[COUNT(g) >= 2 | ev(g)] = p.",
])
def test_declined(program):
    facts = _facts(0, te=(DATASETS, GENES), dr=(DATASETS,), sc=(GENES,))
    with pytest.raises(NonLiftableException):
        _solve(facts, program, CHOSEN)


@pytest.mark.parametrize("body, datasets, holds", [
    (
        "te(z, g), ~tn(z, u), kk(u)", DATASETS[:1],
        lambda world, d, g: (d, "2") not in world["tn"]
    ),
    (
        "te(d, g), dr(d), ~bl(d, g)", DATASETS,
        lambda world, d, g: (d,) in world["dr"] and (d, g) != ("d1", "a")
    ),
    (
        "te(d, 'a'), te(d, g)", DATASETS,
        lambda world, d, g: (d, "a") in world["te"]
    ),
    (
        "te(d, g), topic(t), ~ex(d, t)", DATASETS,
        lambda world, d, g: any((d, t) not in world["ex"] for t in "tu")
    ),
])
def test_events_with_negation_or_disjunction(body, datasets, holds):
    """The plans of the events that share rows do not take them: the
    default solvers give the probability of the possible worlds."""
    facts = {
        "te": [(.5, d, g) for d in datasets for g in GENES[:2]],
        "tn": [(.5, "d2", "2")], "dr": [(.5, "d1"), (.4, "d2")],
        "ex": [(.3, "d1", "t")],
    }
    result = _solve(
        facts,
        f"ev(g) :- {body}.\n"
        "ans(p) :- PROB[COUNT(g) >= 2 | chosen(g), ev(g)] = p.",
        {
            "chosen": [("a",), ("b",)], "kk": [("2",)],
            "bl": [("d1", "a")], "topic": [("t",), ("u",)],
        },
        solvers={}
    )
    expected = _enumerate(facts, lambda world: [()] * all(
        any((d, g) in world["te"] and holds(world, d, g) for d in DATASETS)
        for g in GENES[:2]
    ))
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("n", range(2, 9))
def test_all_of_n_events(n, seed, inclusion_exclusion_sizes):
    """Without inclusion-exclusion, whatever their number."""
    genes = [f"g{i}" for i in range(n)]
    facts = _facts(seed, te=(DATASETS, genes), dr=(DATASETS,))
    result = _solve(facts, EVIDENCE + "ans(p) :- PROB[" + ", ".join(
        f"ev('{g}')" for g in genes
    ) + "] = p.")
    expected = _enumerate(facts, lambda world: [()] * all(
        _evidence(world, g) for g in genes
    ))
    assert inclusion_exclusion_sizes == []
    assert result.get((), 0) == pytest.approx(expected.get((), 0))


def test_inclusion_exclusion_when_events_share_different_rows(
    inclusion_exclusion_sizes
):
    """The last two events also share `qr`, which the first does not have:
    the shared rows, tried first, decline."""
    facts = _facts(0, te=(DATASETS, GENES), dr=(DATASETS,), qr=(DATASETS,))
    result = _solve(
        facts, EVIDENCE + "ans(p) :- PROB[ev('a'), exists(d; te(d, 'b'), "
        "dr(d), qr(d)), exists(d; te(d, 'c'), dr(d), qr(d))] = p."
    )
    expected = _enumerate(facts, lambda world: [()] * (
        _evidence(world, "a") and all(any(
            (d, g) in world["te"] and (d,) in world["dr"] and
            (d,) in world["qr"] for d in DATASETS
        ) for g in "bc")
    ))
    assert inclusion_exclusion_sizes == [3]
    assert result == pytest.approx(expected)


def test_inclusion_exclusion_when_planning_the_shared_rows_raises(
    monkeypatch, inclusion_exclusion_sizes
):
    def decline(conjunction, symbol_table):
        raise NonLiftableException("A part of the events is not lifted")

    monkeypatch.setattr(
        dalvi_suciu_lift.core, "conjunction_sharing_rows_plan", decline
    )
    facts = _facts(0, te=(DATASETS, GENES), dr=(DATASETS,))
    result = _solve(
        facts, EVIDENCE + "ans(p) :- PROB[ev('a'), ev('b')] = p."
    )
    expected = _enumerate(facts, lambda world: [()] * all(
        _evidence(world, g) for g in GENES[:2]
    ))
    assert inclusion_exclusion_sizes == [2]
    assert result == pytest.approx(expected)


def test_events_sharing_two_relations():
    genes = ("a", "b", "c", "e")
    facts = _facts(0, te=(DATASETS, genes), dr=(DATASETS,), rt=(DATASETS,))
    program = "ev(g) :- te(d, g), dr(d), rt(d).\n" + "ans(p) :- PROB[" + (
        ", ".join(f"ev('{g}')" for g in genes)
    ) + "] = p."
    expected = _enumerate(facts, lambda world: [()] * all(
        any(
            (d, g) in world["te"] and (d,) in world["dr"] and
            (d,) in world["rt"] for d in DATASETS
        ) for g in genes
    ))
    assert _solve(facts, program) == pytest.approx(expected)


@pytest.mark.parametrize("merged", ["0", "3"])
@pytest.mark.parametrize("event", [
    "ev('a', t), ev('b', t), ev('c', t)", "COUNT(g) >= 2 | chosen(g), ev(g, t)"
])
def test_many_shared_rows(event, merged, monkeypatch):
    """The rows of the answers, from 1 to 40 each, merged by pairs or added
    one at a time, give the inclusion-exclusion on the sets of genes."""
    monkeypatch.setitem(
        config["PROBABILISTIC_SOLVER"], "max_events_merged_by_pairs", merged
    )
    random = Random(0)
    dr = {d: random.uniform(.05, .2) for d in range(40)}
    te = {
        (d, g, t): random.uniform(.1, .9)
        for t in (1, 2, 3, 7, 40) for d in range(t) for g in GENES
        if d == 0 or random.random() < .8
    }

    def none_of(genes, t):
        return prod(
            1 - p * (1 - prod(1 - te.get((d, g, t), 0) for g in genes))
            for d, p in dr.items()
        )

    def all_of(genes, t):
        return sum(
            (-1) ** r * none_of(part, t) for r in range(len(genes) + 1)
            for part in combinations(genes, r)
        )

    def probability(t):
        if event.startswith("ev"):
            return all_of(GENES, t)
        return sum(
            all_of(pair, t) for pair in combinations(GENES, 2)
        ) - 2 * all_of(GENES, t)

    result = _solve(
        {
            "te": [(p,) + row for row, p in te.items()],
            "dr": [(p, d) for d, p in dr.items()],
        },
        "ev(g, t) :- te(d, g, t), dr(d).\n"
        f"ans(t, p) :- PROB[{event}] = p.", CHOSEN
    )
    assert result == pytest.approx(
        {(t,): probability(t) for t in (1, 2, 3, 7, 40)}
    )


@pytest.mark.parametrize("merged", ["0", "4"])
def test_answers_with_different_events(merged, monkeypatch):
    """Each answer has its own genes among the four of all of them, one
    answer having fewer than the two counted."""
    monkeypatch.setitem(
        config["PROBABILISTIC_SOLVER"], "max_events_merged_by_pairs", merged
    )
    random = Random(0)
    dr = [(random.uniform(.1, .9), d) for d in DATASETS]
    genes = [("a", "b"), ("c",), ("b", "c", "e"), ("a", "e")]
    te = [
        [(random.uniform(.1, .9), d, g) for g in own for d in DATASETS]
        for own in genes
    ]
    # Enough answers for the 3 ** 4 rows of the plans that merging needs.
    answers = range(44)
    result = _solve(
        {"te": [row + (t,) for t in answers for row in te[t % 4]], "dr": dr},
        "ev(g, t) :- te(d, g, t), dr(d).\n"
        "ans(t, p) :- PROB[COUNT(g) >= 2 | chosen(g), ev(g, t)] = p.",
        {"chosen": [(g,) for g in "abce"]}
    )
    expected = [
        _enumerate({"te": rows, "dr": dr}, lambda world: [()] * (
            sum(_evidence(world, g) for g in own) >= 2
        )).get((), 0)
        for own, rows in zip(genes, te)
    ]
    assert {t: result.get((t,), 0) for t in answers} == pytest.approx(
        {t: expected[t % 4] for t in answers}
    )


@pytest.mark.parametrize("merged", ["0", "2"])
def test_repeated_facts(merged, monkeypatch):
    """A shared row given two probabilities keeps the result it had when
    inclusion-exclusion planned these two events, and when the rows were
    added one at a time. Weighted model counting, which takes the row once,
    gives 0.51576: the lifted solvers differ from it on repeated facts, with
    or without shared rows."""
    monkeypatch.setitem(
        config["PROBABILISTIC_SOLVER"], "max_events_merged_by_pairs", merged
    )
    answers = (1, 2, 3)
    facts = {
        "r": [(.5, 1), (.4, 1), (.3, 2)],
        "e": [
            (p, d, g, t)
            for p, d, g in ((.9, 1, "a"), (.8, 1, "b"), (.7, 2, "a"))
            for t in answers
        ],
    }
    result = _solve(
        facts, "u(g, t) :- e(d, g, t), r(d).\n"
        "ans(t, p) :- PROB[u('a', t), u('b', t)] = p."
    )
    assert result == pytest.approx({(t,): 0.5588832 for t in answers})


@pytest.mark.parametrize("probability, gene", [
    (1.0000000000000002, "b"), (1., None)
])
def test_probability_rounded_above_one_or_null_event(probability, gene):
    facts = {
        "te": [(probability, "d1", "a"), (.5, "d1", gene)],
        "dr": [(.5, "d1")]
    }
    result = _solve(
        facts, EVIDENCE +
        "ans(p) :- PROB[COUNT(g) >= 2 | chosen(g), ev(g)] = p.",
        {"chosen": [("a",), (gene,)]}
    )
    assert result == {(): pytest.approx(.25)}


def test_declined_above_the_configured_number_of_events(monkeypatch):
    monkeypatch.setitem(
        config["PROBABILISTIC_SOLVER"], "max_events_sharing_rows", "2"
    )
    facts = _facts(0, te=(DATASETS, GENES), dr=(DATASETS,))
    with pytest.raises(NonLiftableException):
        _solve(
            facts, EVIDENCE +
            "ans(p) :- PROB[COUNT(g) >= 2 | chosen(g), ev(g)] = p.", CHOSEN
        )


@pytest.mark.parametrize("event", [
    ", ".join(f"ev('g{i}')" for i in range(12)),
    "COUNT(g) >= 12 | chosen(g), ev(g)"
])
def test_many_events(event):
    """Twelve events in two datasets: P[all] is the sum on the sets of
    reliable datasets of the products of the events."""
    genes = [f"g{i}" for i in range(12)]
    facts = {
        "te": [(.9, "d1", g) for g in genes] + [(.8, "d2", g) for g in genes],
        "dr": [(.7, "d1"), (.6, "d2")]
    }
    result = _solve(
        facts, EVIDENCE + f"ans(p) :- PROB[{event}] = p.",
        {"chosen": [(g,) for g in genes]}
    )
    assert result == {(): pytest.approx(
        .7 * .4 * .9 ** 12 + .3 * .6 * .8 ** 12 + .7 * .6 * .98 ** 12
    )}


def _rule_per_value(values, comparison, k):
    """One rule per value, with other variables in each."""
    rules = "".join(
        f"v({c}) :- te(d{i}, {c}), dr(d{i}).\n" for i, c in enumerate(values)
    )
    return rules + f"ans(p) :- PROB[COUNT(g) {comparison} {k} | v(g)] = p."


def _rule_per_equality(values, comparison, k):
    rules = "".join(
        f"v(g{i}) :- te(d, g{i}), dr(d), (g{i} == {c}).\n"
        for i, c in enumerate(values)
    )
    return rules + f"ans(p) :- PROB[COUNT(g) {comparison} {k} | v(g)] = p."


def _disjunction_of_values(values, comparison, k):
    event = " | ".join(f"g == {c}" for c in values)
    return (
        f"ans(p) :- PROB[COUNT(g) {comparison} {k} | "
        f"te(d, g), dr(d), ({event})] = p."
    )


# repeated values, and one of no row
VALUES = {
    "strings": (("'a'", "'b'", "'c'", "'a'", "'z'"), ("a", "b", "c")),
    "numbers": (("1", "2", "3", "1", "9"), (1, 2, 3)),
}
COMPARISONS = {
    ">=": operator.ge, ">": operator.gt, "==": operator.eq,
    "!=": operator.ne, "<": operator.lt, "<=": operator.le,
}


def _rows_of_the_values(seed, genes):
    """Random rows, one at least of the first value in the answer."""
    facts = _facts(seed, te=(DATASETS, genes), dr=(DATASETS,))
    for name, row in (("te", ("d1", genes[0])), ("dr", ("d1",))):
        if all(fact[1:] != row for fact in facts[name]):
            facts[name].append((.5,) + row)
    return facts


@pytest.mark.parametrize("writing", [
    _rule_per_value, _rule_per_equality, _disjunction_of_values
])
@pytest.mark.parametrize("comparison, k", [
    (">=", 0), (">=", 2), (">=", 4), (">", 1), ("==", 1), ("==", 3),
    ("!=", 2), ("<", 3), ("<=", 0), ("<=", 4),
])
@pytest.mark.parametrize("values", ["strings", "numbers"])
def test_count_of_the_listed_values(values, comparison, k, writing):
    listed, genes = VALUES[values]
    facts = _rows_of_the_values(k, genes)
    expected = _enumerate(facts, lambda world: [()] * COMPARISONS[comparison](
        sum(_evidence(world, g) for g in genes), k
    ))
    result = _solve(facts, writing(listed, comparison, k))
    assert result.get((), 0) == pytest.approx(expected.get((), 0))


@pytest.mark.parametrize("writing", [
    _rule_per_value, _disjunction_of_values
])
def test_more_listed_values_than_copies_of_a_disjunction(writing):
    """A disjunction of values is a relation: COUNT of it is not bounded
    by `max_unlifted_count`."""
    genes = ("a", "b", "c", "e", "f", "h")
    k = config.getint("PROBABILISTIC_SOLVER", "max_unlifted_count") + 1
    facts = _rows_of_the_values(0, genes)
    expected = _enumerate(facts, lambda world: [()] * (
        sum(_evidence(world, g) for g in genes) >= k
    ))
    result = _solve(
        facts, writing([f"'{g}'" for g in genes], ">=", k)
    )
    assert result.get((), 0) == pytest.approx(expected.get((), 0))


def test_count_of_listed_values_given_an_event():
    facts = _rows_of_the_values(1, GENES)
    facts["tg"] = [(.6, "d1"), (.3, "d2")]

    def two(world, d):
        return (d,) in world["dr"] and sum(
            (d, g) in world["te"] for g in GENES
        ) >= 2

    joint = _enumerate(facts, lambda world: [
        (d,) for d in DATASETS if two(world, d) and (d,) in world["tg"]
    ])
    result = _solve(
        facts,
        "".join(
            f"v(h, '{g}') :- te(h, '{g}'), dr(h).\n" for g in GENES
        ) + "ans(h, p) :- PROB[COUNT(g) >= 2 | v(h, g) // tg(h)] = p."
    )
    assert result == pytest.approx({
        (d,): joint.get((d,), 0) / p for p, d in facts["tg"]
    })


def test_rules_which_differ_in_more_than_a_constant():
    facts = _rows_of_the_values(2, GENES)
    facts["rt"] = [(.4, "d1"), (.7, "d3")]
    expected = _enumerate(facts, lambda world: [()] * (
        ("d1", "a") in world["te"] and (
            ("d3",) in world["rt"] or _evidence(world, "a")
        )
    ))
    result = _solve(
        facts,
        "v('a') :- te('d1', 'a').\nv('b') :- rt('d3').\n"
        "v('b') :- te(d, 'a'), dr(d).\n"
        "ans(p) :- PROB[COUNT(g) >= 2 | v(g)] = p."
    )
    assert result[()] == pytest.approx(expected[()])


@pytest.mark.parametrize("event, holds", [
    ("v(g), tg(g)", lambda count: count >= 1),
    ("COUNT(g) >= 2 | v(g), tg(g)", lambda count: count >= 2),
])
def test_values_lifted_only_apart(event, holds):
    """With one rule for both values these are refused: the rules as
    written are lifted."""
    genes = GENES[:2]
    facts = _rows_of_the_values(3, genes)
    facts["tg"] = [(.6, "a"), (.3, "b")]
    expected = _enumerate(facts, lambda world: [()] * holds(sum(
        _evidence(world, g) and (g,) in world["tg"] for g in genes
    )))
    result = _solve(
        facts,
        "v('a') :- te(d, 'a'), dr(d).\nv('b') :- te(d, 'b'), dr(d).\n"
        f"ans(p) :- PROB[{event}] = p."
    )
    assert result[()] == pytest.approx(expected[()])


@pytest.mark.parametrize("certain", [
    [("d1", "A"), ("d1", "B"), ("d2", "A")], [("d1", "A")]
])
@pytest.mark.parametrize("comparison, k", [
    ("<", 2), ("<=", 1), ("!=", 1), ("!=", 2), ("==", 0), (">=", 0)
])
def test_count_of_rules_with_a_negated_certain_relation(
    comparison, k, certain
):
    facts = {
        "e": [(.5, "d1", "A"), (.3, "d2", "A"), (.4, "d1", "B")],
        "r": [(.5, "d1"), (.7, "d2")],
    }
    result = _solve(
        facts,
        "v('A') :- e(d, 'A'), r(d), ~b(d, 'A').\n"
        "v('B') :- e(d, 'B'), r(d), ~b(d, 'B').\n"
        f"ans(p) :- PROB[COUNT(g) {comparison} {k} | v(g)] = p.",
        {"b": certain}, solvers={}
    )
    expected = _enumerate(facts, lambda world: [()] * COMPARISONS[comparison](
        sum(any(
            (d, g) in world["e"] and (d,) in world["r"]
            and (d, g) not in certain for d in DATASETS
        ) for g in "AB"), k
    ))
    assert result.get((), 0) == pytest.approx(expected.get((), 0))


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("comparison, k", [
    (">=", 2), ("==", 1), ("!=", 2), ("<", 3)
])
def test_count_when_only_some_rules_merge(comparison, k, seed):
    facts = _facts(seed, te=(DATASETS, GENES), dr=(DATASETS,), sc=(GENES,))
    facts["sc"].append((.3, "d"))
    result = _solve(
        facts,
        "v('a') :- te(d, 'a'), dr(d).\nv('b') :- te(d, 'b'), dr(d).\n"
        "v('d') :- sc('d').\n"
        f"ans(p) :- PROB[COUNT(g) {comparison} {k} | v(g)] = p.",
        solvers={}
    )
    expected = _enumerate(facts, lambda world: [()] * COMPARISONS[comparison](
        _evidence(world, "a") + _evidence(world, "b")
        + (("d",) in world["sc"]), k
    ))
    assert result.get((), 0) == pytest.approx(expected.get((), 0))


def test_partly_merged_program_within_the_bound():
    """The rules as written are declined, the partly merged ones lifted."""
    facts = _facts(
        0, sc=(GENES[:2],), rt=(GENES[:2],), te=(DATASETS, DATASETS)
    )
    facts["te"].append((.5, "d1", "d1"))
    result = _solve(
        facts,
        "v('a') :- sc('a'), tg(h), te(h, h).\n"
        "v('b') :- sc('b'), tg(h), te(h, h).\n"
        "v(d) :- sc(d).\n"
        "ans(p) :- PROB[v(g), rt(g)] = p.",
        {"tg": [(d,) for d in DATASETS]}
    )
    expected = _enumerate(facts, lambda world: [()] * any(
        g in world["sc"] and g in world["rt"]
        for g in ((gene,) for gene in GENES[:2])
    ))
    assert result[()] == pytest.approx(expected[()])


def test_partly_merged_program_above_the_bound():
    facts = _facts(
        0, sc=(GENES,), rt=(GENES,), te=(GENES, GENES)
    )
    with pytest.raises(NonLiftableException, match="A normal form of"):
        _solve(
            facts,
            "v('a') :- sc('a'), rt('a').\n"
            "v('c') :- sc('c'), rt('c').\n"
            "v('b') :- te('b', 'b').\n"
            "ans(p) :- PROB[COUNT(g) >= 3 | v(g)] = p."
        )


def test_partly_merged_program_too_large_to_shatter():
    """The bound is checked before shattering, which recurses too deep on
    this program: the default engine answers it by model counting."""
    genes = ("A", "B", "C", "D")
    facts = _facts(
        0, e=(DATASETS[:2], genes), r=(DATASETS[:2],), s=(DATASETS,)
    )
    result = _solve(
        facts,
        "".join(f"v('{g}') :- r(h), e(d, '{g}').\n" for g in genes)
        + "v(d) :- s(d).\nans(p) :- PROB[COUNT(g) >= 5 | v(g)] = p.",
        solvers={}
    )
    expected = _enumerate(facts, lambda world: [()] * (sum(
        bool(world["r"]) and any((d, g) in world["e"] for d in DATASETS)
        for g in genes
    ) + len(world["s"]) >= 5))
    assert result[()] == pytest.approx(expected[()])


@pytest.mark.parametrize("comparison, k", [
    (">=", 2), ("==", 1), ("!=", 2), ("<=", 0)
])
def test_count_of_rules_with_two_constants_in_the_head(comparison, k):
    facts = _facts(k, te=(DATASETS, GENES[:2]), dr=(DATASETS,))
    result = _solve(
        facts,
        "".join(
            f"v('{g}', '{h}') :- te(d, '{g}'), dr(d).\n"
            for g, h in product(GENES[:2], "ab")
        ) + f"ans(p) :- PROB[COUNT(g) {comparison} {k} | v(g, 'a')] = p.",
        solvers={}
    )
    expected = _enumerate(facts, lambda world: [()] * COMPARISONS[comparison](
        sum(_evidence(world, g) for g in GENES[:2]), k
    ))
    assert result.get((), 0) == pytest.approx(expected.get((), 0))
