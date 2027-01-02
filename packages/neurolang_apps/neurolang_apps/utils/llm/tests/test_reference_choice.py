"""
What the syntax reference says of the element a probabilistic choice picks,
against the enumeration of the possible worlds, and that the reference is
of the language alone.
"""
import re
from itertools import product

import pytest

from ..prompts import datalog_reference

CHOSEN = ("s1", "s2", "s3")
WITH_C = {"s1", "s2"}
FACTS = {
    ("s1", 1): 0.7, ("s1", 2): 0.4, ("s2", 1): 0.2, ("s2", 2): 0.9,
    ("s2", 3): 0.5, ("s3", 1): 0.6, ("s3", 3): 0.8,
}


def _of_the_chosen(c):
    """P[the chosen s, which is one of *c*, has some a(s, x)], knowing that
    it is one of *c*."""
    total = known = 0.0
    for s, world in product(CHOSEN, product((0, 1), repeat=len(FACTS))):
        if s not in c:
            continue
        p, some = 1 / len(CHOSEN), False
        for ((t, _), q), holds in zip(FACTS.items(), world):
            p *= q if holds else 1 - q
            some |= holds and t == s
        known += p
        total += p * some
    return total / known


@pytest.mark.parametrize("given, c", [("", CHOSEN), (", c(s)", WITH_C)])
def test_the_reference_conditions_on_the_chosen_element(given, c):
    """The program of the reference, and what it says to add to it."""
    from neurolang.frontend import NeurolangPDL

    program = "PROB[a(s, x) // chosen(s)]"
    assert program in " ".join(datalog_reference().split())
    nl = NeurolangPDL()
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in CHOSEN], name="chosen"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, *t) for t, p in FACTS.items()], name="a"
    )
    nl.add_tuple_set([(s,) for s in WITH_C], name="c")
    program = program.replace("]", f"{given}]")
    ((answer,),) = nl.execute_datalog_program(f"ans(v) :- {program} = v")
    assert answer == pytest.approx(_of_the_chosen(c))


@pytest.mark.parametrize("shown, program, answer", [
    (
        "ans(a) :- author(a, _), ~exists(b; author(a, b), "
        "tagged(b, 'poetry'))",
        "{}", {("c",)},
    ),
    (
        "(x, y) != ('a', 'b')",
        "ans(x, y) :- author(x, y), {}", {("c", "d")},
    ),
    (
        "ans(c) :- city(c), PROB[rainy(c)] > PROB[snowy(c)]",
        "{}", {("Rome",)},
    ),
    (
        "ans(c, w) :- forecast(c, w), (w > threshold)",
        "threshold := 0.25\n{}", {("Rome", 0.9)},
    ),
    (
        "ans(city, PROB) :- rainy(city)",
        "{}", {("Rome", 0.9), ("Oslo", 0.1), ("Lima", 0.5)},
    ),
    (
        "wet(c) :: w :- forecast(c, w)",
        "{}\nans(PROB) :- wet(c)", {(0.91,)},
    ),
    (
        "wet(c) ^ w :- forecast(c, w)",
        "{}\nans(PROB) :- wet(c)", {(1.0,)},
    ),
    (
        "Several rules with the same head are a union, and a rule may be "
        "recursive, but not `ans`, which has one rule. `%` starts a comment.",
        "% {}\n"
        "reach(x, y) :- link(x, y)  % a union of two rules\n"
        "reach(x, y) :- reach(x, z), link(z, y)\n"
        "ans(x, y) :- reach(x, y)",
        {("a", "b"), ("b", "c"), ("c", "d"), ("a", "c"), ("b", "d"),
         ("a", "d")},
    ),
])
def test_the_examples_of_the_reference_run(shown, program, answer):
    from neurolang.frontend import NeurolangPDL

    assert shown in " ".join(datalog_reference().split())
    nl = NeurolangPDL()
    nl.add_tuple_set([("a", "b"), ("c", "d")], name="author")
    nl.add_tuple_set([("b", "poetry")], name="tagged")
    nl.add_tuple_set([("a", "b"), ("b", "c"), ("c", "d")], name="link")
    nl.add_tuple_set([("Rome",), ("Oslo",), ("Lima",)], name="city")
    nl.add_tuple_set([("Rome", 0.9), ("Oslo", 0.1)], name="forecast")
    nl.add_probabilistic_facts_from_tuples(
        [(0.9, "Rome"), (0.1, "Oslo"), (0.5, "Lima")], name="rainy"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "Rome"), (0.5, "Oslo")], name="snowy"
    )
    rows = nl.execute_datalog_program(program.format(shown))
    assert {
        tuple(round(v, 6) if isinstance(v, float) else v for v in row)
        for row in rows
    } == answer


def test_the_comparisons_of_counts_of_the_reference_run():
    from neurolang.frontend import NeurolangPDL

    programs = [
        " ".join(p.split())
        for p in re.findall(r"`(ans[^`]*)`", datalog_reference())
        if len(re.findall("COUNT", p)) == 2
    ]
    nl = NeurolangPDL()
    for name, days in (("rainy_day", 2), ("windy_day", 1), ("cold_day", 1)):
        nl.add_probabilistic_facts_from_tuples(
            [(0.5, "Rome", d) for d in range(days)], name=name
        )
    answers = [
        [tuple(row) for row in nl.execute_datalog_program(program)]
        for program in programs
    ]
    # Bin(2, 1/2) > 0 for Rome, as Oslo has no rainy day; then
    # Bin(2, 1/2) > Bin(1, 1/2), which the cold day does not change
    assert answers == [
        [(pytest.approx(0.75),)], [("Rome", pytest.approx(0.5))]
    ]


def test_the_reference_is_of_the_language_alone():
    """What is particular to a dataset goes in the ``assistant_guidance`` of
    its engine, not in the reference that every engine gives."""
    words = set(re.findall(r"[a-z]+", datalog_reference().lower()))
    assert words.isdisjoint({
        "study", "studies", "region", "regions", "parcel", "voxel", "voxels",
        "brain", "term", "mentions", "schaefer", "destrieux", "pain",
    })
