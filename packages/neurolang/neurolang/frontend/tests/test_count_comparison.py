"""
``PROB[COUNT(x; a) θ COUNT(y; b) // c] = p``, the comparison of two counts
in each possible world, against the enumeration of the worlds.
"""
import itertools
import operator
import random
from collections import defaultdict
from math import comb

import pytest

from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NeuroLangException,
    UnsupportedSolverError,
)
from ...frontend import NeurolangDL, NeurolangPDL, probabilistic_frontend

OPERATORS = {
    ">=": operator.ge, ">": operator.gt, "==": operator.eq,
    "!=": operator.ne, "<": operator.lt, "<=": operator.le,
}
GROUPS = ["g1", "g2", "g3"]


def random_facts(seed):
    """Independent facts of `ra(g, x)`, `rb(g, x)`, `sw(x)`, `e(x, z)` and
    `flag(g)`, some certain, some of probability 0, `rb` lacking a group."""
    rng = random.Random(seed)

    def probability():
        return rng.choice([0.0, 1.0, 0.2, 0.5, 0.7])

    facts = {}
    for name, keys, size in (
        ("ra", itertools.product(GROUPS, range(3)), 4),
        ("rb", itertools.product(GROUPS[:2], range(3)), 3),
        ("sw", itertools.product(range(3)), 2),
        ("e", itertools.product(range(3), "uv"), 3),
        ("flag", itertools.product(GROUPS), 2),
    ):
        facts[name] = {t: probability() for t in rng.sample(list(keys), size)}
    return facts


def engine(facts):
    nl = NeurolangPDL()
    for name, tuples in facts.items():
        nl.add_probabilistic_facts_from_tuples(
            [(p,) + t for t, p in tuples.items()], name=name
        )
    return nl


def worlds(facts):
    """(probability, world) of each possible world."""
    items = [(n, t, p) for n, ts in facts.items() for t, p in ts.items()]
    uncertain = [(n, t, p) for n, t, p in items if 0 < p < 1]
    certain = {(n, t) for n, t, p in items if p == 1}
    for present in itertools.product((False, True), repeat=len(uncertain)):
        probability = 1.
        world = set(certain)
        for (n, t, p), is_present in zip(uncertain, present):
            probability *= p if is_present else 1 - p
            if is_present:
                world.add((n, t))
        yield probability, world


def holds(world, name, *args):
    return (name, args) in world


def values(world, name, group):
    return {t[1] for n, t in world if n == name and t[0] == group}


def keys(facts, *names):
    return {(t[0],) for name in names for t in facts[name]}


# name: (events of the two counts, what each counts in a world for a group,
#        the groups with an answer)
EVENTS = {
    "disjoint": (
        "COUNT(x; ra(g, x))", "COUNT(y; rb(g, y))",
        lambda w, g: len(values(w, "ra", g)),
        lambda w, g: len(values(w, "rb", g)),
        lambda facts: keys(facts, "ra", "rb"),
    ),
    "shared": (
        "COUNT(x; ra(g, x), sw(x))", "COUNT(y; rb(g, y), sw(y))",
        lambda w, g: sum(holds(w, "sw", x) for x in values(w, "ra", g)),
        lambda w, g: sum(holds(w, "sw", x) for x in values(w, "rb", g)),
        lambda facts: keys(facts, "ra", "rb"),
    ),
    "same_relation": (
        "COUNT(x; ra(g, x))", "COUNT(y; ra(g, y), sw(y))",
        lambda w, g: len(values(w, "ra", g)),
        lambda w, g: sum(holds(w, "sw", x) for x in values(w, "ra", g)),
        lambda facts: keys(facts, "ra"),
    ),
    "join": (
        "COUNT(x; ra(g, x), e(x, z))", "COUNT(y; rb(g, y))",
        lambda w, g: sum(
            any(holds(w, "e", x, z) for z in "uv")
            for x in values(w, "ra", g)
        ),
        lambda w, g: len(values(w, "rb", g)),
        lambda facts: keys(facts, "ra", "rb"),
    ),
    "negation": (
        "COUNT(x; ra(g, x), ~sw(x))", "COUNT(y; rb(g, y))",
        lambda w, g: sum(
            not holds(w, "sw", x) for x in values(w, "ra", g)
        ),
        lambda w, g: len(values(w, "rb", g)),
        lambda facts: keys(facts, "ra", "rb"),
    ),
    "one_side_without_the_group": (
        "COUNT(x; ra(g, x))", "COUNT(y; rb('g1', y))",
        lambda w, g: len(values(w, "ra", g)),
        lambda w, g: len(values(w, "rb", "g1")),
        lambda facts: keys(facts, "ra"),
    ),
    "projected": (
        "COUNT(x; ra(g, x), e(x, z))", "COUNT(y; rb(g, y), e(y, z))",
        lambda w, g: sum(
            any(holds(w, "e", x, z) for z in "uv")
            for x in values(w, "ra", g)
        ),
        lambda w, g: sum(
            any(holds(w, "e", x, z) for z in "uv")
            for x in values(w, "rb", g)
        ),
        lambda facts: keys(facts, "ra", "rb"),
    ),
}
# what is known after //: (text, whether it holds in a world for a group)
KNOWN = {
    "nothing": ("", lambda w, g: True),
    "independent": (" // flag(g)", lambda w, g: holds(w, "flag", g)),
    "shared_fact": (" // sw(0)", lambda w, g: holds(w, "sw", 0)),
    "count_event": (
        " // exists(z; ra(g, z))", lambda w, g: bool(values(w, "ra", g))
    ),
    # z, where the events project it too, is one with theirs
    "shared_projected": (
        " // e(0, z)", lambda w, g: any(holds(w, "e", 0, z) for z in "uv")
    ),
}


def expected(facts, events, comparison, known):
    _, _, first, second, groups = EVENTS[events]
    _, known_holds = KNOWN[known]
    joint, condition = defaultdict(float), defaultdict(float)
    found_groups = groups(facts)
    for p, world in worlds(facts):
        for (g,) in found_groups:
            if known_holds(world, g):
                condition[g] += p
                if events in ("join", "projected") and (
                    known == "shared_projected"
                ):
                    world = {
                        (n, t) for n, t in world
                        if n != "e" or holds(world, "e", 0, t[1])
                    }
                if OPERATORS[comparison](first(world, g), second(world, g)):
                    joint[g] += p
    return {g: joint[g] / condition[g] for g in joint if joint[g] > 0}


def assert_answer(found, expected):
    """A probability 0 has no row, one that rounds to 0 may have one."""
    for g in found.keys() | expected.keys():
        assert found.get(g, 0.) == pytest.approx(
            expected.get(g, 0.), abs=1e-9
        ), g


def query(events, comparison, known):
    first, second = EVENTS[events][:2]
    return (
        f"ans(g, p) :- PROB[{first} {comparison} {second}"
        f"{KNOWN[known][0]}] = p"
    )


@pytest.mark.parametrize("seed", [0, 1, 6])
@pytest.mark.parametrize("known", list(KNOWN))
@pytest.mark.parametrize("comparison", list(OPERATORS))
@pytest.mark.parametrize("events", list(EVENTS))
def test_against_the_possible_worlds(events, comparison, known, seed):
    facts = random_facts(seed)
    found = {
        g: p for g, p in engine(facts).execute_datalog_program(
            query(events, comparison, known)
        )
    }
    assert_answer(found, expected(facts, events, comparison, known))


def trials():
    return engine({
        "succeeds": {("x", "t1"): 0.5, ("x", "t2"): 0.5, ("y", "t3"): 0.5},
        "never": {("t1",): 0.0},
        "always": {("t1",): 1.0},
    })


def probabilities(nl, program):
    return [p for (p,) in nl.execute_datalog_program(program)]


def test_one_drug_succeeds_in_more_trials_than_another():
    found = probabilities(trials(), (
        "ans(p) :- PROB[COUNT(t; succeeds('x', t)) "
        "> COUNT(t; succeeds('y', t))] = p"
    ))
    assert found == pytest.approx([0.5])


@pytest.mark.parametrize("program, answer", [
    # both empty
    ("PROB[COUNT(t; succeeds('z', t)) == COUNT(t; succeeds('w', t))]", [1.]),
    ("PROB[COUNT(t; succeeds('z', t)) > COUNT(t; succeeds('w', t))]", []),
    # one empty
    ("PROB[COUNT(t; succeeds('z', t)) < COUNT(t; succeeds('y', t))]", [.5]),
    # facts of probability 0 and 1
    ("PROB[COUNT(t; never(t)) < COUNT(t; always(t))]", [1.]),
    ("PROB[COUNT(t; never(t)) >= COUNT(t; always(t))]", []),
    # an impossible condition
    (
        "PROB[COUNT(t; succeeds('x', t)) > COUNT(t; succeeds('y', t)) "
        "// never('t1')]", []
    ),
])
def test_edge_cases(program, answer):
    found = probabilities(trials(), f"ans(p) :- {program} = p")
    assert found == pytest.approx(answer)


def test_a_group_bound_by_the_query():
    """`g` bound by a constant of the outer rule, which magic sets push
    down: a group only the second count has is still answered."""
    nl = engine({"ra": {("g1", 0): 0.5}, "rb": {("g2", 0): 0.5}})
    found = nl.execute_datalog_program(
        "cmp(g, p) :- PROB[COUNT(x; ra(g, x)) < COUNT(y; rb(g, y))] = p\n"
        "ans(p) :- cmp('g2', p)"
    )
    assert [p for (p,) in found] == pytest.approx([0.5])


def test_counts_of_a_probabilistic_choice():
    """The options of a choice exclude each other."""
    nl = engine({"rb": {("c", 0): 0.5}})
    nl.add_probabilistic_choice_from_tuples(
        [(0.3, "a", 0), (0.7, "b", 1)], name="pick"
    )
    found = probabilities(nl, (
        "ans(p) :- PROB[COUNT(x; pick(g, x)) > COUNT(y; rb('c', y))] = p"
    ))
    assert found == pytest.approx([0.5])


def test_counts_of_a_deterministic_and_a_random_relation():
    nl = trials()
    nl.add_tuple_set([("t1",)], name="done")
    found = probabilities(nl, (
        "ans(p) :- PROB[COUNT(t; done(t)) "
        "> COUNT(t; succeeds('x', t))] = p"
    ))
    assert found == pytest.approx([0.25])


@pytest.mark.parametrize("program", [
    "PROB[COUNT(t; never(t)) > COUNT(u, v; succeeds(u, v))] = p",
    # the counted variable is elsewhere in the rule
    "PROB[COUNT(t; never(t)) > COUNT(u; succeeds(t, u))] = p, never(t)",
    # a count after // is of a single count
    "PROB[COUNT(t; never(t)) > COUNT(t; always(t)) "
    "// COUNT(t; always(t)) >= 1] = p",
])
def test_refused(program):
    with pytest.raises(NeuroLangException):
        trials().execute_datalog_program(f"ans(p) :- {program}")


@pytest.mark.parametrize("size", [10, 50])
def test_many_independent_facts(size):
    """P[A > B] of two binomials of `size` trials of probability 1/2."""
    nl = engine({"s": {(d, t): 0.5 for d in "xy" for t in range(size)}})
    found = probabilities(nl, (
        "ans(p) :- PROB[COUNT(t; s('x', t)) > COUNT(t; s('y', t))] = p"
    ))
    total = 4 ** size
    ties = sum(comb(size, k) ** 2 for k in range(size + 1))
    assert found == pytest.approx([(total - ties) / (2 * total)])


def test_counts_of_a_recursive_predicate_and_of_a_disjunction():
    nl = engine({
        "edge": {(0, 1): 0.5, (1, 2): 0.5},
        "ra": {("g", 5): 0.5},
    })
    found = probabilities(nl, (
        "path(x, y) :- edge(x, y)\n"
        "path(x, z) :- path(x, y), edge(y, z)\n"
        "ans(p) :- PROB[COUNT(y; path(0, y)) > "
        "COUNT(x; (ra('g', x) | ra('h', x)))] = p"
    ))
    # P(count of paths = 1, 2) = 1/4, 1/4, against one fact of 1/2
    assert found == pytest.approx([0.25 * 0.5 + 0.25])


def all_half(**tuples):
    return engine({
        name: {t: 0.5 for t in ts} for name, ts in tuples.items()
    })


@pytest.mark.parametrize("program, answer", [
    ("COUNT(y; b(g, y)) == COUNT(x; b(g, x))", 1.),
    ("COUNT(x; a(g, x)) > COUNT(y; b(g, y))", 0.125),
    ("COUNT(y; b(g, y)) < COUNT(x; a(g, x))", 0.125),
])
def test_what_is_known_shares_a_projected_variable(program, answer):
    nl = all_half(
        a=[("g", 0)], b=[("g", 0), ("h", 1)], s=[("g",), ("h",)]
    )
    found = probabilities(nl, f"ans(p) :- PROB[{program} // s(g)] = p")
    assert found == pytest.approx([answer])


@pytest.mark.parametrize("missing", [float("nan"), None])
def test_a_group_of_a_missing_value(missing):
    nl = all_half(a=[(missing, 0), ("g", 0)], b=[(missing, 0), ("g", 0)])
    found = nl.execute_datalog_program(
        "ans(g, p) :- PROB[COUNT(x; a(g, x)) >= COUNT(y; b(g, y))] = p"
    )
    assert sorted((str(g), p) for g, p in found) == [
        ("g", 0.75), ("nan", 0.75)
    ]


def test_only_the_groups_of_the_counts():
    nl = all_half(a=[("g", 0)], b=[("g", 0)], c=[("g", "k"), ("g9", "k")])
    found = nl.execute_datalog_program(
        "ans(g, k, p) :- PROB[COUNT(x; a(g, x)) <= COUNT(y; b(g, y)) "
        "// c(g, k)] = p"
    )
    assert [tuple(row) for row in found] == [("g", "k", 0.75)]


COMPARISON = "PROB[COUNT(x; a(x)) > COUNT(y; b(y))] = p"


def test_refused_without_a_solver(monkeypatch):
    monkeypatch.setattr(probabilistic_frontend, "solve_count_comparison", None)
    with pytest.raises(UnsupportedSolverError, match="two counts"):
        all_half(a=[(0,)], b=[(0,)]).execute_datalog_program(
            f"ans(p) :- {COMPARISON}"
        )


@pytest.mark.parametrize("head", ["ans(p)", "res(p)"])
@pytest.mark.parametrize("event", [
    COMPARISON,
    "PROB[COUNT(x; z(x)) > COUNT(y; z(y))] = p",
    "PROB[COUNT(x; a(x)) > 0] = p",
    "PROB[a(x)] = p",
])
def test_refused_by_the_deterministic_engine(head, event):
    nl = NeurolangDL()
    nl.add_tuple_set([(0,)], name="a")
    nl.add_tuple_set([(0,)], name="b")
    with pytest.raises(ForbiddenExpressionError, match="probabilistic"):
        nl.execute_datalog_program(f"{head} :- {event}")
