"""
``PROB[...] = p``, ``MARG[...] = p``, ``PROB[COUNT(x) θ k | ...] = p`` and
``REL_RISK[...] = r`` are nodes of the body of a rule, which the engine
rewrites into rules: checked against the enumeration of the possible
worlds, and refused clearly where they are not a conjunct of a rule body.
"""
import itertools

import pytest

from nl_core.probabilistic.expressions import (
    EventStatistic,
    Expectation,
    Probability,
    ProbabilityNode,
    ProbabilityOfCount,
    RelativeRisk,
)
from nl_expr.exceptions import ForbiddenExpressionError
from ...frontend import NeurolangDL, NeurolangPDL

def test_the_nodes_of_a_body_share_their_ancestors():
    assert issubclass(Probability, ProbabilityNode)
    assert issubclass(ProbabilityOfCount, ProbabilityNode)
    assert issubclass(RelativeRisk, ProbabilityNode)
    assert not issubclass(Expectation, ProbabilityNode)
    assert issubclass(Expectation, EventStatistic)
    assert issubclass(ProbabilityNode, EventStatistic)


FACTS = {1: 0.3, 2: 0.6, 3: 0.5}


def worlds():
    """The possible worlds of the independent facts pa(x), with their
    probabilities."""
    for present in itertools.product((False, True), repeat=len(FACTS)):
        world = {x for x, keep in zip(FACTS, present) if keep}
        weight = 1.
        for x, keep in zip(FACTS, present):
            weight *= FACTS[x] if keep else 1 - FACTS[x]
        yield world, weight


def probability(event):
    return sum(weight for world, weight in worlds() if event(world))


def rows(program):
    nl = _builder()
    result = nl.execute_datalog_program(program)
    if result is None:
        result = nl.solve_all()["q"]
    return {
        tuple(round(v, 9) if isinstance(v, float) else v for v in row)
        for row in result.as_pandas_dataframe().itertuples(
            index=False, name=None
        )
    }


def test_prob_inside_an_aggregate_is_translated():
    """It was left as a marker atom, an error at evaluation."""
    by_value = {
        (x, round(probability(lambda w, x=x: x in w), 9)) for x in FACTS
    }
    assert rows(
        "q(x, s) :- AGGREGATE[x](PROB[pa(x)] = p @ sum(p)) = s"
    ) == by_value
    # x occurs nowhere else: it is projected, as in any PROB
    assert rows(
        "q(s) :- AGGREGATE[](PROB[pa(x)] = p @ sum(p)) = s"
    ) == {(round(probability(bool), 9),)}


@pytest.mark.parametrize("k", [1, 2, 3])
def test_prob_of_a_count_is_that_of_the_worlds(k):
    expected = round(probability(lambda w: len(w) >= k), 9)
    assert rows(f"ans(p) :- PROB[COUNT(x) >= {k} | pa(x)] = p") == {
        (expected,)
    }


def test_the_probability_of_a_count_is_not_a_sum_over_the_answers():
    """``Expectation`` is the sum over the answers of the event of f times
    their probability, linear in them, as ``EXPECT[COUNT(x) | pa(x)]``
    is; the probability of a count is not such a sum, which is why
    ``PROB[COUNT]`` is a node of its own."""
    expected_count = sum(len(w) * weight for w, weight in worlds())
    at_least_two = probability(lambda w: len(w) >= 2)
    assert rows("ans(n) :- EXPECT[COUNT(x) | pa(x)] = n") == {
        (round(expected_count, 9),)
    }
    assert rows("ans(p) :- PROB[COUNT(x) >= 2 | pa(x)] = p") == {
        (round(at_least_two, 9),)
    }
    assert round(expected_count, 9) != round(at_least_two, 9)


@pytest.mark.parametrize("program", [
    "q(x, p) :- a(x), (PROB[pa(x)] = p | a(x))",
    "q(x, p) :- a(x), ~(PROB[pa(x)] = p)",
    "q(x, p) :- a(x), ~(MARG[pa(x)] = p)",
    "q(x, n) :- a(x), exists(y; a(y), PROB[COUNT(z) >= 1 | pa(z)] = n)",
    "ans(x, p) :- a(x), (PROB[pa(x)] = p | a(x))",
    "q(x, r) :- a(x), ~(REL_RISK[pa(x) // a(x)] = r)",
])
def test_a_probability_out_of_a_conjunct_is_refused(program):
    with pytest.raises(ForbiddenExpressionError, match="conjunct"):
        rows(program)


def test_a_deterministic_engine_refuses_a_probability():
    nl = NeurolangDL()
    nl.add_tuple_set([(1,)], name="a")
    with pytest.raises(ForbiddenExpressionError, match="probabilistic"):
        nl.execute_datalog_program("q(x, p) :- PROB[a(x)] = p")


def _builder():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(p, x) for x, p in FACTS.items()], name="pa"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.4, 1), (0.7, 2), (0.2, 3)], name="pb"
    )
    nl.add_tuple_set([(1,), (2,), (3,)], name="a")
    return nl


def _solved(nl, name):
    return {
        tuple(round(v, 9) if isinstance(v, float) else v for v in row)
        for row in nl.solve_all()[name].as_pandas_dataframe().itertuples(
            index=False, name=None
        )
    }


@pytest.mark.parametrize("text, build", [
    (
        "q(x, p) :- a(x), PROB[pa(x)] = p",
        lambda nl, e: nl.prob(e.pa[e.x], e.p),
    ),
    (
        "q(x, p) :- a(x), PROB[pa(x), pb(y), (y >= x)] = p",
        lambda nl, e: nl.prob(e.pa[e.x] & e.pb[e.y] & (e.y >= e.x), e.p),
    ),
    (
        "q(x, p) :- a(x), PROB[pa(x) // pb(x)] = p",
        lambda nl, e: nl.prob(e.pa[e.x], e.p, known=e.pb[e.x]),
    ),
    (
        "q(x, p) :- a(x), PROB[COUNT(y) >= 2 | pa(y), pb(y)] = p",
        lambda nl, e: nl.prob_count(
            e.y, ">=", 2, e.pa[e.y] & e.pb[e.y], e.p
        ),
    ),
    (
        "q(x, p) :- a(x), REL_RISK[pa(x) // pb(x)] = p",
        lambda nl, e: nl.rel_risk(e.pa[e.x], e.pb[e.x], e.p),
    ),
])
def test_the_builder_gives_the_parser_s_node(text, build):
    """The query builder builds the node the parser does (whose events the
    parser writes as conjunctions), and the engine answers it the same."""
    from ..datalog.standard_syntax import parser

    parsed = parser(text).formulas[0].antecedent.formulas[1]
    expected = rows(text)
    nl = _builder()
    with nl.scope as e:
        built = build(nl, e)
        node = built.expression.formulas[0]
        assert type(node) is type(parsed)
        assert node.result == parsed.result
        assert getattr(node, "known_count", None) == getattr(
            parsed, "known_count", None
        )
        e.q[e.x, e.p] = e.a[e.x] & built
        assert _solved(nl, "q") == expected
