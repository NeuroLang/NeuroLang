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


def test_the_comparisons_of_the_reference_run():
    from neurolang.frontend import NeurolangPDL

    reference = " ".join(datalog_reference().split())
    nl = NeurolangPDL()
    nl.add_tuple_set([("ann", "b1"), ("bob", "b2")], name="author")
    nl.add_tuple_set([("b1", "poetry")], name="tagged")
    nl.add_tuple_set([("Rome",), ("Oslo",)], name="city")
    nl.add_probabilistic_facts_from_tuples(
        [(0.9, "Rome"), (0.1, "Oslo")], name="rainy"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "Rome"), (0.5, "Oslo")], name="snowy"
    )
    for start, answer in (
        ("ans(a) :- author(a, _), ~", {("bob",)}),
        ("ans(c) :- city(c), PROB", {("Rome",)}),
    ):
        program = re.search(
            "`(" + re.escape(start) + "[^`]*)`", reference
        ).group(1)
        rows = nl.execute_datalog_program(program)
        assert {tuple(row) for row in rows} == answer


@pytest.mark.parametrize("examples, query, answer", [
    (
        ("threshold := 0.25", "ans(c, w) :- forecast(c, w), (w > threshold)"),
        "", {"Rome": 0.9},
    ),
    (("ans(city, PROB) :- rainy(city)",), "", {"Rome": 0.9, "Oslo": 0.1}),
    *(
        (
            (f"wet(c) {op} w :- forecast(c, w)",),
            "ans(c, PROB) :- wet(c)", {"Rome": 0.9, "Oslo": 0.1},
        )
        for op in ("::", "^")
    ),
])
def test_the_declarations_of_the_reference_run(examples, query, answer):
    from neurolang.frontend import NeurolangPDL

    reference = " ".join(datalog_reference().split())
    assert all(example in reference for example in examples)
    nl = NeurolangPDL()
    nl.add_tuple_set([("Rome", 0.9), ("Oslo", 0.1)], name="forecast")
    nl.add_probabilistic_facts_from_tuples(
        [(0.9, "Rome"), (0.1, "Oslo")], name="rainy"
    )
    rows = nl.execute_datalog_program("\n".join((*examples, query)))
    assert dict(rows) == pytest.approx(answer)


def test_the_reference_is_of_the_language_alone():
    """What is particular to a dataset goes in the ``assistant_guidance`` of
    its engine, not in the reference that every engine gives."""
    words = set(re.findall(r"[a-z]+", datalog_reference().lower()))
    assert words.isdisjoint({
        "study", "studies", "region", "regions", "parcel", "voxel", "voxels",
        "brain", "term", "mentions", "schaefer", "destrieux", "pain",
    })
