"""
``REL_RISK[a // b] = r``, the relative risk P(a | b) / P(a | not b) of the
event
``a`` given the event ``b``, per group. It is compared to the possible worlds
of the facts, enumerated, over engines that have only the lifted solvers
(which solve the program the sugar is rewritten to, or refuse it) and over
the default ones.
"""
import itertools
from collections import defaultdict

import pytest

from nl_expr.exceptions import NeuroLangException, NonLiftableException
from ...frontend import NeurolangPDL
from .test_count_threshold import CHOICES, GROUPS, KEPT, engine, worlds

# a probability this close to 0 or 1 is that of an impossible or certain event
EPSILON = 1e-12
BOTH_ENGINES = pytest.mark.parametrize("lifted_only", [True, False])


def relative_risks(events, names, choices=()):
    """The relative risk of each group by enumerating the possible worlds,
    those with a defined one: `events(chosen, world)` gives, for each group,
    whether the events `a` and `b` hold."""
    probabilities = defaultdict(lambda: [0., 0., 0.])
    for p, chosen, world in worlds(names, choices):
        for group, (a, b) in events(chosen, world).items():
            probabilities[group][0] += p * a
            probabilities[group][1] += p * b
            probabilities[group][2] += p * (a and b)
    return {
        group: (p_ab / p_b) / ((p_a - p_ab) / (1 - p_b))
        for group, (p_a, p_b, p_ab) in probabilities.items()
        if EPSILON < p_b < 1 - EPSILON and p_a - p_ab > EPSILON
    }


def assert_relative_risks(found, expected):
    assert found.keys() == expected.keys()
    for group, value in expected.items():
        assert found[group] == pytest.approx(value), group


def rows(program, lifted_only=True):
    return [
        tuple(r)
        for r in engine(lifted_only).execute_datalog_program(program)
    ]


def by_group(program, lifted_only):
    return {row[:-1]: row[-1] for row in rows(program, lifted_only)}


def seen_in(world, g, keep=lambda x: True):
    return any(
        n == "seen" and t[0] == g and keep(t[1]) for n, t in world
    )


@BOTH_ENGINES
def test_events_that_share_tuples_per_group(lifted_only):
    """Groups with certain tuples (g4: P(b) = 1) and without any tuple of
    b (g3: P(b) = 0) have no row."""
    program = (
        "ans(g, r) :- REL_RISK[exists(x; seen(g, x), (x < 3)) // "
        "exists(y; seen(g, y), (y > 1))] = r"
    )
    expected = relative_risks(
        lambda c, w: {
            (g,): (
                seen_in(w, g, lambda x: x < 3),
                seen_in(w, g, lambda x: x > 1),
            ) for g in GROUPS
        },
        ["seen"]
    )
    assert set(expected) == {("g1",), ("g2",)}
    assert_relative_risks(by_group(program, lifted_only), expected)


@BOTH_ENGINES
def test_variables_projected_without_exists(lifted_only):
    """The variables that occur in an event alone are projected."""
    explicit = (
        "ans(g, r) :- REL_RISK[exists(x; seen(g, x), (x < 3)) // "
        "exists(y; seen(g, y), (y > 1))] = r"
    )
    implicit = (
        "ans(g, r) :- "
        "REL_RISK[seen(g, x), (x < 3) // seen(g, y), (y > 1)] = r"
    )
    assert_relative_risks(
        by_group(implicit, lifted_only), by_group(explicit, lifted_only)
    )


@BOTH_ENGINES
def test_a_group_missing_from_the_probability_of_the_conjunction(lifted_only):
    """The values of a choice exclude each other: P(a and b) = 0, which
    PROB leaves out, is read as 0 for the pairs of different values, and
    the pair of the same one has P(a and not b) = 0, no row."""
    found = by_group(
        "ans(s, t, r) :- REL_RISK[sel(s) // sel(t)] = r", lifted_only
    )
    assert found == {
        (s, t): 0. for s, t in itertools.permutations(CHOICES["sel"], 2)
    }


@BOTH_ENGINES
@pytest.mark.parametrize("a, b", [
    ("flag(g)", "seen(g, 1)"), ("seen(g, 1)", "flag(g)"),
])
def test_a_group_missing_from_one_event(a, b, lifted_only):
    """flag has no g4 and seen(g, 1) has it: a group of one event only has
    no row, whichever the event."""
    found = by_group(f"ans(g, r) :- REL_RISK[{a} // {b}] = r", lifted_only)
    assert set(found) == {("g1",), ("g2",), ("g3",)}
    # independent facts: the events are independent
    for value in found.values():
        assert value == pytest.approx(1.)


@BOTH_ENGINES
def test_groups_of_the_two_events_differ(lifted_only):
    """The events have different variables: the relative risk is of each
    pair of values, from the probabilities of the two groups."""
    program = "ans(x, u, r) :- REL_RISK[solo(x) // other(u)] = r"
    found = by_group(program, lifted_only)
    assert found == {
        (x, u): pytest.approx(1.) for x in (1, 2, 3) for u in ("u", "v")
    }


@BOTH_ENGINES
def test_deterministic_atoms_and_a_group_bound_outside(lifted_only):
    program = (
        "ans(g, r) :- groups(g), "
        "REL_RISK[exists(x; seen(g, x), kept(g, x)) // "
        "exists(y; seen(g, y), (y > 1))] = r"
    )
    expected = relative_risks(
        lambda c, w: {
            (g,): (
                any(n == "seen" and t in KEPT and t[0] == g for n, t in w),
                seen_in(w, g, lambda x: x > 1),
            ) for g in GROUPS
        },
        ["seen"]
    )
    assert expected
    assert_relative_risks(by_group(program, lifted_only), expected)


@BOTH_ENGINES
def test_a_choice(lifted_only):
    """a and b depend on each other through the choice of s."""
    program = (
        "ans(r) :- REL_RISK[exists(s; sel(s), inside(s, 1)) // "
        "exists(u; sel(u), inside(u, 2))] = r"
    )
    expected = relative_risks(
        lambda c, w: {(): (
            ("inside", (c["sel"], 1)) in w, ("inside", (c["sel"], 2)) in w
        )},
        ["inside"], ["sel"]
    )
    assert_relative_risks(by_group(program, lifted_only), expected)


@BOTH_ENGINES
def test_a_choice_as_the_group(lifted_only):
    program = "ans(s, r) :- REL_RISK[sel(s), inside(s, 1) // inside(s, 2)] = r"
    expected = relative_risks(
        lambda c, w: {
            (s,): (
                c["sel"] == s and ("inside", (s, 1)) in w,
                ("inside", (s, 2)) in w,
            ) for s in CHOICES["sel"]
        },
        ["inside"], ["sel"]
    )
    assert_relative_risks(by_group(program, lifted_only), expected)


@pytest.mark.parametrize("a, b, case", [
    ("seen('g1', 1)", "seen('g1', 7)", "no tuple of b"),
    ("seen('g1', 1)", "seen('g4', 1)", "certain b"),
    ("seen('g1', 1)", "exists(x; seen('g1', x))", "a implies b"),
    ("seen('g1', 1)", "seen('g1', 1)", "a is b"),
    ("seen('g7', 1)", "seen('g1', 1)", "no tuple of a"),
])
@BOTH_ENGINES
def test_undefined_relative_risks_have_no_row(
    a, b, case, lifted_only
):
    assert rows(f"ans(r) :- REL_RISK[{a} // {b}] = r", lifted_only) == []
    assert rows(
        f"ans(g, r) :- groups(g), REL_RISK[{a} // {b}] = r", lifted_only
    ) == []


@BOTH_ENGINES
def test_a_defined_relative_risk_of_0_has_a_row(lifted_only):
    """a and b exclude each other, P(b) in ]0, 1[: P(a | b) = 0."""
    [(found,)] = rows(
        "ans(r) :- REL_RISK[sel('s1') // sel('s2')] = r", lifted_only
    )
    assert found == 0.


def test_the_values_of_the_definition():
    """P(a | b) / P(a | not b) from P(a) = .6, P(b) = .54 and P(a and b) =
    .54 (b implies a), and the two conditional probabilities of PROB."""
    a, b = "exists(y; link(1, y))", "exists(y; link(1, y), other(y))"
    [(found,)] = rows(f"ans(r) :- REL_RISK[{a} // {b}] = r", lifted_only=False)
    assert found == pytest.approx(
        (.54 / .54) / ((.6 - .54) / (1 - .54))
    )
    [(given_b,)] = rows(f"ans(p) :- PROB[{a} // {b}] = p", lifted_only=False)
    [(given_not_b,)] = rows(
        f"ans(p) :- PROB[{a} // ~{b}] = p", lifted_only=False
    )
    assert found == pytest.approx(given_b / given_not_b)


def test_a_relative_risk_that_the_negation_form_does_not_lift():
    """PROB[a // ~b] negates what has link twice: the lifted solvers refuse
    it, and the default engine counts the models. The relative risk is lifted
    from the three positive queries."""
    a = "exists(y; link(1, y))"
    b = "link(1, 'u'), exists(y; link(1, y), other(y))"
    with pytest.raises(NonLiftableException):
        rows(f"ans(p) :- PROB[{a} // ~({b})] = p", lifted_only=True)
    expected = relative_risks(
        lambda c, w: {(): (
            any(("link", (1, y)) in w for y in ("u", "v")),
            any(
                ("link", (1, y)) in w and ("other", (y,)) in w
                for y in ("u", "v")
            ),
        )},
        ["link", "other"]
    )
    assert expected[()] == pytest.approx((.54 / .54) / (.06 / .46))
    [(found,)] = rows(f"ans(r) :- REL_RISK[{a} // {b}] = r", lifted_only=True)
    assert found == pytest.approx(expected[()])
    assert found == pytest.approx(7.6666666666)


@pytest.mark.parametrize("program, message", [
    (
        "ans(r) :- REL_RISK[seen('g1', x) // seen('g2', x)] = r",
        "share no projected variable",
    ),
    (
        "ans(g, r) :- REL_RISK[seen(g, x) // flag(g), kept(g, x)] = r",
        "share no projected variable",
    ),
    (
        "ans(n) :- "
        "AGGREGATE[](REL_RISK[flag(g) // seen(g, 1)] = m @ sum(m)) = n",
        "AGGREGATE",
    ),
    (
        "ans(r) :- REL_RISK[EXPECT[1; solo(x)] = e // flag('g1')] = r",
        "EXPECT",
    ),
    ("ans(r) :- REL_RISK[flag('g1')] = r", None),
])
def test_what_is_refused(program, message):
    with pytest.raises(NeuroLangException, match=message):
        rows(program)


@pytest.mark.parametrize("keyword", ["PROB", "EXPECT", "REL_RISK"])
def test_rel_risk_is_reserved_as_prob_and_expect(keyword):
    with pytest.raises(NeuroLangException, match="Unexpected token"):
        rows(f"{keyword}(1)\nans(x) :- {keyword}(x)", lifted_only=False)


def test_the_tutorial_block():
    """The statements of the tutorial, as written, typed one at a time as
    the REPL does."""
    block = """
        0.9 :: peak('s1', 1).
        0.6 :: peak('s1', 2).
        0.3 :: peak('s1', 3).
        0.5 :: peak('s2', 1).
        0.5 :: peak('s2', 2).
        0.4 :: peak('s3', 1).
        ans(s, rr) :- REL_RISK[peak(s, x), (x < 3) // peak(s, y), (y > 1)] = rr
    """
    nl = NeurolangPDL()
    for statement in block.strip().splitlines():
        answers = nl.execute_datalog_program(statement.strip())
    assert {s: round(rr, 3) for s, rr in map(tuple, answers)} == {
        "s1": 1.093, "s2": 2.,
    }
