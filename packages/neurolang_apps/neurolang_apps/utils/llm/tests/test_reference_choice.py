"""
The programs that the syntax reference gives for a question on the element
a probabilistic choice picks: each is in the reference as it is run here,
and its answer is that of the enumeration of the possible worlds.
"""
from itertools import product

import pytest

from ..prompts import datalog_reference

CHOSEN = ("s1", "s2", "s3")
WITH_C = {"s1", "s2"}
FACTS = {
    ("s1", 1): 0.7, ("s1", 2): 0.4, ("s2", 1): 0.2, ("s2", 2): 0.9,
    ("s2", 3): 0.5, ("s3", 1): 0.6, ("s3", 3): 0.8,
}
# the text between the brackets, and its value in a world for the chosen s
PROGRAMS = {
    "PROB[a(s, x) // chosen(s), c(s)]": lambda n: n > 0,
    "PROB[COUNT(x) >= 2 // chosen(s), c(s), a(s, x) // chosen(t), c(t)]":
        lambda n: n >= 2,
    "EXPECT[COUNT(x) // chosen(s), c(s), a(s, x) // chosen(t), c(t)]":
        lambda n: n,
}


def _given_c(value):
    """The mean of *value* of the number of a(s, x) of the chosen s, over
    the worlds where s has c."""
    total = known = 0.0
    for s, world in product(CHOSEN, product((0, 1), repeat=len(FACTS))):
        if s not in WITH_C:
            continue
        p, n = 1 / len(CHOSEN), 0
        for ((study, _), q), holds in zip(FACTS.items(), world):
            p *= q if holds else 1 - q
            n += holds and study == s
        known += p
        total += p * value(n)
    return total / known


@pytest.mark.parametrize("program", PROGRAMS)
def test_the_reference_conditions_on_the_chosen_element(program):
    from neurolang.frontend import NeurolangPDL

    assert program in " ".join(datalog_reference().split())
    nl = NeurolangPDL()
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in CHOSEN], name="chosen"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, *t) for t, p in FACTS.items()], name="a"
    )
    nl.add_tuple_set([(s,) for s in WITH_C], name="c")
    ((answer,),) = nl.execute_datalog_program(f"ans(v) :- {program} = v")
    assert answer == pytest.approx(_given_c(PROGRAMS[program]))
