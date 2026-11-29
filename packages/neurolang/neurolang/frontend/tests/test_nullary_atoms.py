"""
A predicate without arguments, written ``event``, is the atom ``event()``:
the programs of the two forms give the same results.
"""
import pytest

from nl_core.probabilistic import dalvi_suciu_lift
from ...frontend import NeurolangPDL


def _solve(program, name="q"):
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.3, "a"), (0.6, "b")], name="item"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.2, "c")], name="flag"
    )
    nl.add_tuple_set([(1,), (2,)], name="det")
    nl.execute_datalog_program(program)
    df = nl.solve_all()[name].as_pandas_dataframe()
    return sorted(tuple(r) for r in df.itertuples(index=False))


PROGRAMS = [
    # (bare, with parentheses): the probability of a nullary event
    (
        "event :- item('a')\nq(p) :- PROB[event] = p",
        "event() :- item('a')\nq(p) :- PROB[event()] = p",
    ),
    (
        "ev :- item('a')\nq(p) :- PROB[ev | flag('c')] = p",
        "ev() :- item('a')\nq(p) :- PROB[ev() | flag('c')] = p",
    ),
    (
        "ev :- item('a')\nlow :- flag('c')\nq(p) :- PROB[ev | low] = p",
        "ev() :- item('a')\nlow() :- flag('c')\nq(p) :- PROB[ev() | low()] = p",
    ),
    (
        "ev :- item('a')\nq(p) :- PROB[flag('a'), ~ev] = p",
        "ev() :- item('a')\nq(p) :- PROB[flag('a'), ~ev()] = p",
    ),
    (
        "ev :- item('a')\nq(p) :- PROB[ev // flag('a')] = p",
        "ev() :- item('a')\nq(p) :- PROB[ev() // flag('a')] = p",
    ),
    # a nullary event in the body of a rule, and as a negation
    (
        "ev :- det(5)\nq(x) :- det(x), ~ev",
        "ev() :- det(5)\nq(x) :- det(x), ~ev()",
    ),
    # a nullary probabilistic fact and a nullary deterministic fact
    (
        "0.4 :: ev\nq(p) :- PROB[ev] = p",
        "0.4 :: ev()\nq(p) :- PROB[ev()] = p",
    ),
    (
        "go.\nq(x) :- det(x), go",
        "go().\nq(x) :- det(x), go()",
    ),
]


@pytest.mark.parametrize("bare, parenthesised", PROGRAMS)
def test_bare_and_parenthesised_atoms_give_the_same_answers(
    bare, parenthesised
):
    found = _solve(bare)
    assert found == _solve(parenthesised)
    assert found


def test_the_probability_of_a_bare_event():
    [(p,)] = _solve("event :- item('a')\nq(p) :- PROB[event] = p")
    assert p == pytest.approx(0.3)


def test_the_probability_of_a_disjunction_of_bare_events():
    [(p,)] = _solve(
        "e1 :- item('a')\ne2 :- item('b')\nq(p) :- PROB[e1 | e2] = p"
    )
    assert p == pytest.approx(1 - 0.7 * 0.4)


def test_a_single_probabilistic_fact_is_queried():
    # one fact of a predicate was left as a rule, which the query of the
    # probabilistic stratum read as query-based: AttributeError
    [(p,)] = _solve("0.4 :: ev()\nq(p) :- PROB[ev()] = p")
    assert p == pytest.approx(0.4)
    [(p,)] = _solve("0.4 :: item2(1)\nq(p) :- PROB[item2(1)] = p")
    assert p == pytest.approx(0.4)


def test_the_negation_of_an_empty_nullary_relation():
    # the difference with a relation without rows or column types was
    # a ValueError
    assert _solve("ev :- det(5)\nq(x) :- det(x), ~ev") == [(1,), (2,)]
