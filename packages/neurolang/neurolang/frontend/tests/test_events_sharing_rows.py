"""Events, all or at least k of them, sharing uncertain rows: the lifted
solvers give the probabilities of an enumeration of the possible worlds."""
from collections import Counter
from itertools import product
from math import prod
from random import Random

import pytest

from nl_expr.config import config
from nl_expr.exceptions import NonLiftableException

from neurolang import relational_algebra_provenance as rap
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
def without_inclusion_exclusion(monkeypatch):
    """Conjunctions are left to `conjunction_sharing_rows_plan`."""
    monkeypatch.setitem(
        config["PROBABILISTIC_SOLVER"], "max_expansion_terms", "1"
    )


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
def test_all_of_the_events(genes, seed, without_inclusion_exclusion):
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
def test_events_of_each_answer(
    event, holds, seed, without_inclusion_exclusion
):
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
def test_events_of_different_relations_with_other_variables(
    seed, without_inclusion_exclusion
):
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


def test_small_conjunction_uses_inclusion_exclusion(
    monkeypatch, inclusion_exclusion_sizes
):
    monkeypatch.delattr(rap, "SharedRowsProjection")
    facts = _facts(0, te=(DATASETS, GENES), dr=(DATASETS,))
    result = _solve(
        facts, EVIDENCE + "ans(p) :- PROB[ev('a'), ev('b')] = p."
    )
    expected = _enumerate(facts, lambda world: [()] * all(
        _evidence(world, g) for g in GENES[:2]
    ))
    assert inclusion_exclusion_sizes == [2]
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("n", range(2, 9))
def test_all_of_n_events(n, seed, inclusion_exclusion_sizes):
    """With the configured choice of the plan."""
    genes = [f"g{i}" for i in range(n)]
    facts = _facts(seed, te=(DATASETS, genes), dr=(DATASETS,))
    result = _solve(facts, EVIDENCE + "ans(p) :- PROB[" + ", ".join(
        f"ev('{g}')" for g in genes
    ) + "] = p.")
    expected = _enumerate(facts, lambda world: [()] * all(
        _evidence(world, g) for g in genes
    ))
    assert bool(inclusion_exclusion_sizes) == (n < config.getint(
        "PROBABILISTIC_SOLVER", "shared_rows_first_events_boolean"
    ))
    assert result.get((), 0) == pytest.approx(expected.get((), 0))


@pytest.mark.parametrize("option, te, head, args", [
    ("shared_rows_first_events_boolean", "te(d, g)", "p", ""),
    ("shared_rows_first_events", "te(d, g, t)", "t, p", ", t"),
])
def test_shared_rows_are_tried_first_from_the_configured_number_of_events(
    option, te, head, args, monkeypatch, inclusion_exclusion_sizes
):
    for name in (
        "shared_rows_first_events", "shared_rows_first_events_boolean"
    ):
        monkeypatch.setitem(
            config["PROBABILISTIC_SOLVER"], name,
            "3" if name == option else "9"
        )
    facts = _facts(
        0, te=(DATASETS, GENES) + (("t", "u"),) * bool(args), dr=(DATASETS,)
    )
    tags = [("t",), ("u",)] if args else [()]
    for genes in (GENES[:2], GENES):
        result = _solve(
            facts, f"ev(g{args}) :- {te}, dr(d).\n"
            f"ans({head}) :- PROB[" + ", ".join(
                f"ev('{g}'{args})" for g in genes
            ) + "] = p."
        )
        expected = _enumerate(facts, lambda world: [
            tag for tag in tags
            if all(_evidence(world, g, *tag) for g in genes)
        ])
        assert {t: p for t, p in result.items() if p} == pytest.approx(
            expected
        )
    assert inclusion_exclusion_sizes == [2]


def test_inclusion_exclusion_when_events_share_different_rows(
    monkeypatch, inclusion_exclusion_sizes
):
    """The last two events also share `qr`, which the first does not have:
    the shared rows, tried first, decline."""
    monkeypatch.setitem(
        config["PROBABILISTIC_SOLVER"], "shared_rows_first_events_boolean",
        "3"
    )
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


def test_events_that_inclusion_exclusion_declines(monkeypatch):
    """A normal form of a term of inclusion-exclusion, tried first on these
    four events, is over `max_expansion_terms`."""
    monkeypatch.setitem(
        config["PROBABILISTIC_SOLVER"], "shared_rows_first_events_boolean",
        "5"
    )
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
