"""
A condition that cannot change a probability, and one that ``EXPECT`` ties
to each of its terms, are warned of: the answer is that of another question
than the one they look like, as the enumeration of the worlds shows.
"""
import warnings
from itertools import product

import pytest

from nl_expr.exceptions import NeuroLangFrontendException
from ...frontend import NeurolangPDL

CHOSEN = ("s1", "s2", "s3")
WITH_C = ("s1", "s2")
FACTS = {
    ("s1", 1): 0.7, ("s1", 2): 0.4, ("s2", 1): 0.2, ("s2", 2): 0.9,
    ("s3", 1): 0.6,
}


def solve(program):
    """The answers of *program* and the messages of its warnings."""
    nl = NeurolangPDL()
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in CHOSEN], name="chosen"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, *t) for t, p in FACTS.items()], name="a"
    )
    nl.add_tuple_set([(s,) for s in WITH_C], name="c")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = [tuple(r) for r in nl.execute_datalog_program(program)]
    return rows, [
        str(w.message) for w in caught if issubclass(w.category, UserWarning)
    ]


def enumerate_worlds(event, known):
    """E[event | known], both functions of the chosen s and of the facts."""
    total = given = 0.0
    for s, world in product(CHOSEN, product((0, 1), repeat=len(FACTS))):
        p, true = 1 / len(CHOSEN), set()
        for (t, q), holds in zip(FACTS.items(), world):
            p *= q if holds else 1 - q
            true |= {t} if holds else set()
        if known(s, true):
            given += p
            total += p * event(s, true)
    return total / given


def some_with_c(s, true):
    return any(t[0] in WITH_C for t in true)


def about_c(s, true):
    return s in WITH_C


@pytest.mark.parametrize("program", [
    "ans(p) :- PROB[a(s, x) // c(s)] = p",
    "ans(p) :- PROB[a(s, x) // exists(s; c(s))] = p",
    "d(s) :- c(s)\nans(p) :- PROB[a(s, x) // d(s)] = p",
    "ans(x, p) :- PROB[a(s, x) // c(s)] = p",
    "ans(p) :- PROB[COUNT(x) == 1 // a(s, x) // c(t)] = p",
])
def test_a_certain_condition_is_warned_of(program):
    # COUNT == 1 is two queries, with the same message
    (message,) = set(solve(program)[1])
    assert "holds in every possible world" in message
    assert "PROB[a(x) // chosen(x), c(x)]" in message


def test_the_certain_condition_is_part_of_the_event():
    """What the warning says: s is any s with c, not the chosen one."""
    ((some,),), _ = solve("ans(p) :- PROB[a(s, x) // c(s)] = p")
    ((of_chosen,),), messages = solve(
        "ans(p) :- PROB[a(s, x) // chosen(s), c(s)] = p"
    )
    assert messages == []
    assert some == pytest.approx(
        enumerate_worlds(some_with_c, lambda s, true: True)
    )
    assert of_chosen == pytest.approx(enumerate_worlds(
        lambda s, true: any(t[0] == s for t in true), about_c
    ))


@pytest.mark.parametrize("program", [
    # an uncertain condition, directly or through a rule
    "ans(p) :- PROB[a(s, x) // chosen(s), c(s)] = p",
    "ans(p) :- PROB[c(s) // a(s, x)] = p",
    "d(s) :- a(s, 1)\nans(p) :- PROB[a(s, x) // d(s)] = p",
    # its variables are those of the answer: it selects the rows
    "ans(s, p) :- PROB[a(s, x) // c(s)] = p",
    "ans(p) :- PROB[a(s, x) // c('s1')] = p",
    # no condition
    "ans(p) :- PROB[a(s, x), c(s)] = p",
])
def test_other_conditions_are_not_warned_of(program):
    assert solve(program)[1] == []


def test_expect_tied_to_its_condition_is_warned_of():
    ((tied,),), messages = solve(
        "ans(n) :- EXPECT[1 // a(s, x) // chosen(s), c(s)] = n"
    )
    assert len(messages) == 1
    assert "s is summed" in messages[0]
    assert "EXPECT[f // chosen(x), a(x) // chosen(y), c(y)]" in messages[0]
    apart = "EXPECT[1 // chosen(s), a(s, x) // chosen(t), c(t)]"
    ((expected,),), messages = solve(f"ans(n) :- {apart} = n")
    assert messages == []
    assert expected == pytest.approx(enumerate_worlds(
        lambda s, true: sum(t[0] == s for t in true), about_c
    ))
    # what the warning says: a sum of probabilities, each knowing its own s
    assert tied == pytest.approx(sum(
        p for (s, _), p in FACTS.items() if s in WITH_C
    ))


def test_expect_grouped_by_the_shared_variable_is_not_warned_of():
    assert solve(
        "ans(s, n) :- EXPECT[1 // a(s, x) // chosen(s)] = n"
    )[1] == []


def test_a_counted_event_sharing_its_condition_says_what_to_write():
    with pytest.raises(NeuroLangFrontendException, match="another name"):
        solve("ans(p) :- PROB[COUNT(x) >= 1 // a(s, x) // chosen(s)] = p")
