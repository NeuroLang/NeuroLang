"""
``PROB[...] = p``, ``MARG[...] = p``, ``PROB[COUNT(x) θ k // ...] = p`` and
``REL_RISK[...] = r`` are nodes of the body of a rule, which the engine
rewrites into rules: checked against the enumeration of the possible
worlds, and refused clearly where they are not a conjunct of a rule body.
"""
import itertools
import operator
import warnings

import pytest

from nl_core.probabilistic.expressions import (
    EventStatistic,
    Expectation,
    Probability,
    ProbabilityNode,
    ProbabilityOfCount,
    RelativeRisk,
)
from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NeuroLangFrontendException,
)
from ...frontend import NeurolangDL, NeurolangPDL
from .test_count_threshold import LIFTED_ONLY

def test_the_nodes_of_a_body_share_their_ancestors():
    assert issubclass(Probability, ProbabilityNode)
    assert issubclass(ProbabilityOfCount, ProbabilityNode)
    assert issubclass(RelativeRisk, ProbabilityNode)
    assert not issubclass(Expectation, ProbabilityNode)
    assert issubclass(Expectation, EventStatistic)
    assert issubclass(ProbabilityNode, EventStatistic)


FACTS = {1: 0.3, 2: 0.6, 3: 0.5}
PB = {1: 0.4, 2: 0.7, 3: 0.2}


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
    assert rows(f"ans(p) :- PROB[COUNT(x) >= {k} // pa(x)] = p") == {
        (expected,)
    }


def test_the_probability_of_a_count_is_not_a_sum_over_the_answers():
    """``Expectation`` is the sum over the answers of the event of f times
    their probability, linear in them, as ``EXPECT[COUNT(x) // pa(x)]``
    is; the probability of a count is not such a sum, which is why
    ``PROB[COUNT]`` is a node of its own."""
    expected_count = sum(len(w) * weight for w, weight in worlds())
    at_least_two = probability(lambda w: len(w) >= 2)
    assert rows("ans(n) :- EXPECT[COUNT(x) // pa(x)] = n") == {
        (round(expected_count, 9),)
    }
    assert rows("ans(p) :- PROB[COUNT(x) >= 2 // pa(x)] = p") == {
        (round(at_least_two, 9),)
    }
    assert round(expected_count, 9) != round(at_least_two, 9)


@pytest.mark.parametrize("program", [
    "q(x, p) :- a(x), (PROB[pa(x)] = p | a(x))",
    "q(x, p) :- a(x), ~(PROB[pa(x)] = p)",
    "q(x, p) :- a(x), ~(MARG[pa(x)] = p)",
    "q(x, n) :- a(x), exists(y; a(y), PROB[COUNT(z) >= 1 // pa(z)] = n)",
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


def _builder(**solvers):
    nl = NeurolangPDL(**solvers)
    nl.add_probabilistic_facts_from_tuples(
        [(p, x) for x, p in FACTS.items()], name="pa"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, x) for x, p in PB.items()], name="pb"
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
        "q(x, p) :- a(x), PROB[COUNT(y) >= 2 // pa(y), pb(y)] = p",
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
        e.q[e.x, e.p] = e.a[e.x] & built
        assert _solved(nl, "q") == expected


def _rounded(rows_):
    return {tuple(round(v, 9) for v in row) for row in rows_}


AT_LEAST_ONE = probability(bool)
AT_LEAST_TWO = probability(lambda w: len(w) >= 2)


@pytest.mark.parametrize("lifted_only", [True, False])
@pytest.mark.parametrize("program, columns, expected", [
    (
        "ans(p) :- PROB[COUNT(x) >= 2 // pa(x)] = q, (p == (1 - q))",
        ("p",), [(1 - AT_LEAST_TWO,)],
    ),
    (
        "ans(p) :- PROB[COUNT(x) >= 2 // pa(x)] = p, "
        "PROB[COUNT(x) >= 1 // pa(x)] = p2",
        ("p",), [(AT_LEAST_TWO,)],
    ),
    (
        "ans(p) :- PROB[COUNT(x) >= 2 // pa(x)] = p1, "
        "PROB[COUNT(x) >= 1 // pa(x)] = p2, (p == (p1 / p2))",
        ("p",), [(AT_LEAST_TWO / AT_LEAST_ONE,)],
    ),
    (
        "ans(p, x) :- PROB[pa(x)] = q, (p == (1 - q))",
        ("p", "x"), [(1 - p, x) for x, p in FACTS.items()],
    ),
    # equal rows merge once x is left out
    (
        "ans(p) :- a(x), PROB[pa(x)] = q, (p == (q * 0))",
        ("p",), [(0,)],
    ),
    (
        "ans(x, p) :- a(x), MARG[pa(x) // a(x)] = q, (p == (1 - q))",
        ("x", "p"), [(x, 1 - p) for x, p in FACTS.items()],
    ),
    (
        "ans(n) :- EXPECT[1 // pa(x)] = m, (n == (m * 10))",
        ("n",), [(10 * sum(FACTS.values()),)],
    ),
    # pa and pb are independent: the relative risk is 1
    (
        "ans(x, s) :- a(x), REL_RISK[pa(x) // pb(x)] = r, (s == (r * 2))",
        ("x", "s"), [(x, 2) for x in FACTS],
    ),
])
def test_the_answer_has_the_variables_of_the_head(
    program, columns, expected, lifted_only
):
    nl = _builder(**(LIFTED_ONLY if lifted_only else {}))
    result = nl.execute_datalog_program(program)
    assert tuple(result.columns) == columns
    assert _rounded(result) == _rounded(expected)
    # equal rows are merged
    assert len(result) == len(expected)


def test_a_rule_keeps_the_variables_of_its_head_only():
    assert rows("q(x, s) :- PROB[pa(x)] = p, (s == (1 - p))") == {
        (x, round(1 - p, 9)) for x, p in FACTS.items()
    }


def test_an_aggregate_does_not_group_by_the_result():
    assert rows("q(count(x)) :- PROB[pa(x)] = p, (p > 0.4)") == {(2,)}


def test_an_aggregate_query_with_a_statistic():
    result = _builder().execute_datalog_program(
        "ans(count(x)) :- PROB[pa(x)] = p, (p > 0.4)"
    )
    assert _rounded(result) == {(2,)}


def test_constant_results_of_statistics():
    # pb(1) has probability 0.4, not 1
    nl = _builder()
    nl.execute_datalog_program("q(p) :- PROB[pa(1)] = p, PROB[pb(1)] = 1")
    # an empty relation is not in the solution
    assert "q" not in nl.solve_all()


@pytest.mark.parametrize("threshold, expected", [(0.2, True), (0.9, False)])
def test_a_nullary_head(threshold, expected):
    program = f"ans() :- PROB[pa(1)] = p, (p > {threshold})"
    assert _builder().execute_datalog_program(program) is expected


def test_named_queries_keep_the_variables_of_their_heads():
    answers = _builder().execute_datalog_program(
        "ans[two](p) :- PROB[COUNT(x) >= 2 // pa(x)] = q, (p == (1 - q))\n"
        "ans[one](p) :- PROB[COUNT(x) >= 1 // pa(x)] = q, (p == (1 - q))"
    )
    for name, p in (("two", AT_LEAST_TWO), ("one", AT_LEAST_ONE)):
        assert tuple(answers[name].columns) == ("p",)
        assert _rounded(answers[name]) == _rounded([(1 - p,)])


def test_a_result_read_by_another_event_is_grouped():
    """Though not in the head, n is not projected in the second event."""
    nl = _builder()
    nl.add_tuple_set([(1, FACTS[3]), (2, 0.)], name="w")
    result = nl.execute_datalog_program(
        "ans(m) :- PROB[pa(3)] = n, PROB[w(y, n), pa(y)] = m"
    )
    assert _rounded(result) == _rounded([(FACTS[1],)])


def test_the_builder_groups_a_result_read_by_another_event():
    nl = _builder()
    nl.add_tuple_set([(1, FACTS[3]), (2, 0.)], name="w")
    with nl.scope as e:
        e.q[e.m] = (
            nl.prob(e.pa[3], e.n)
            & nl.prob(e.w[e.y, e.n] & e.pa[e.y], e.m)
        )
        assert _solved(nl, "q") == _rounded([(FACTS[1],)])


STATISTICS = {
    "PROB[pa(x)]": lambda x: FACTS[x],
    "MARG[pa(x)]": lambda x: FACTS[x],
    "PROB[COUNT(y) >= 2 // pa(x), pa(y)]": lambda x: probability(
        lambda w: x in w and len(w) >= 2
    ),
    "EXPECT[x // pa(x)]": lambda x: x * FACTS[x],
    # P(a | b) = 1 and P(a | ~b) = P(pb(x)), independent of pa(x)
    "REL_RISK[(pa(x) | pb(x)) // pa(x)]": lambda x: 1 / PB[x],
}


@pytest.mark.parametrize("statistic", STATISTICS)
@pytest.mark.parametrize("conjunct, values", [
    ("(m(x) | k(x))", {1, 3}),
    ("exists(z; r(x, z))", {1}),
    ("~m(x)", {2, 3}),
    ("~exists(z; r(x, z))", {2, 3}),
    ("(x + 1 < 4)", {1, 2}),
    ("m(z), (z == x - 1)", {2}),
    ("(m(z), z == x - 1 | k(x))", {2, 3}),
    ("t((x, 'b'))", {2}),
])
def test_a_variable_free_in_another_conjunct_groups(
    statistic, conjunct, values
):
    """x is shared with any conjunct it is free in, not with the plain
    arguments of atoms only: a value per x that the conjunct lets through."""
    assert rows(
        "m(1)\nk(3)\nr(1, 7)\nt((2, 'b'))\n"
        f"ans(w) :- {statistic} = w, {conjunct}"
    ) == {(round(STATISTICS[statistic](x), 9),) for x in values}


def test_a_variable_bound_in_another_conjunct_does_not_group():
    assert rows("ans(w) :- PROB[pa(x)] = w, exists(x; a(x))") == {
        (round(AT_LEAST_ONE, 9),)
    }


@pytest.mark.parametrize("statistic", [
    "PROB[COUNT(x) >= 1 // pa(x)]", "EXPECT[COUNT(x) // pa(x)]",
])
def test_a_counted_variable_is_not_free_in_another_conjunct(statistic):
    with pytest.raises(
        NeuroLangFrontendException, match="does not occur elsewhere"
    ):
        rows(f"m(1)\nk(3)\nans(w) :- {statistic} = w, (m(x) | k(x))")


def shared_warnings(run):
    """The warnings of *run* on a variable that several brackets share."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    return [
        str(w.message) for w in caught if "each its own" in str(w.message)
    ]


SHARED = {
    "PROB[pa(x)] = u, PROB[pb(x)] = v": "x",
    "MARG[pa(x)] = u, PROB[pb(x)] = v": "x",
    "PROB[pa(x)] = u, EXPECT[x // pb(x)] = v": "x",
    "EXPECT_NORM[x // pa(x)] = u, EXPECT[x // pb(x)] = v": "x",
    "PROB[COUNT(x) >= 2 // pa(x)] = u, PROB[pb(x)] = v": "x",
    "REL_RISK[pa(x) // pb(y)] = u, PROB[pb(x)] = v": "x",
    "PROB[pa(1) // pb(x)] = u, PROB[pa(x)] = v": "x",
    "PROB[pa(x), pb(y)] = u, PROB[pa(y), pb(x)] = v": "x, y",
    "PROB[pa(1)] = w, EXPECT[x // pa(x)] = u, EXPECT[x // pb(x)] = v": "x",
    "PROB[pa(x)] = w, EXPECT[x // pa(x)] = u, EXPECT[x // pb(x)] = v": "x",
    # an anonymous variable is not shared, x is
    "PROB[r(x, _)] = u, PROB[s(x, _)] = v": "x",
}


@pytest.mark.parametrize("body", SHARED)
@pytest.mark.parametrize("head", ["ans", "q"])
def test_a_variable_projected_in_several_brackets_is_warned_of(head, body):
    """One warning per rule, though a program is translated in several
    passes, and the answer is that of the brackets renamed apart."""
    messages = shared_warnings(
        lambda: rows(f"r(1, 2)\ns(1, 2)\n{head}(u, v) :- {body}")
    )
    assert len(messages) == 1
    assert f" project {SHARED[body]}, each its own" in messages[0]


def test_the_warning_names_its_rule():
    messages = " ".join(shared_warnings(lambda: rows(
        "q(u, v) :- PROB[pa(x)] = u, PROB[pb(x)] = v\n"
        "r(u, v) :- PROB[pa(x)] = u, EXPECT[x // pb(x)] = v\n"
        "ans(u, v) :- PROB[pa(x)] = u, PROB[pb(x)] = v"
    )))
    for name in ("q", "r", "ans"):
        assert messages.count(f"the rule for {name} project x") == 1


def test_the_warned_answer_is_that_of_the_brackets_renamed_apart():
    assert rows("ans(u, v) :- PROB[pa(x)] = u, PROB[pb(x)] = v") == rows(
        "ans(u, v) :- PROB[pa(x)] = u, PROB[pb(y)] = v"
    )


def test_the_builder_warns_of_a_variable_projected_in_several_brackets():
    nl = _builder()

    def run():
        with nl.scope as e:
            e.q[e.u, e.v] = (
                nl.prob(e.pa[e.x], e.u) & nl.prob(e.pb[e.x], e.v)
            )
            nl.solve_all()

    assert len(shared_warnings(run)) == 1


@pytest.mark.parametrize("rule", [
    # joined, by the head or by another atom
    "ans(x, u, v) :- PROB[pa(x)] = u, PROB[pb(x)] = v",
    "ans(u, v) :- PROB[pa(x)] = u, PROB[pb(x)] = v, m(x)",
    # renamed apart, anonymous or bound in the bracket
    "ans(u, v) :- PROB[pa(x)] = u, PROB[pb(y)] = v",
    "ans(u, v) :- PROB[pa(_)] = u, PROB[pb(_)] = v",
    "ans(u, v) :- PROB[exists(x; pa(x))] = u, PROB[exists(x; pb(x))] = v",
    # the two sides of one bracket
    "ans(u) :- PROB[pa(x) // pb(x)] = u",
    # the statistics of one event, its condition apart
    "ans(u, v) :- EXPECT_NORM[x * x // pa(x)] = u, "
    "EXPECT_NORM[x // pa(x)] = v",
    "ans(u, v) :- PROB[COUNT(x) >= 2 // pa(x)] = u, "
    "PROB[COUNT(x) >= 1 // pa(x)] = v",
    "ans(u, v) :- PROB[pa(x) // pb(x)] = u, PROB[pa(x)] = v",
    "ans(u, v) :- PROB[pa(x)] = u, EXPECT[x // pa(x)] = v",
    # the same event with anonymous variables, each its own symbol
    "ans(u, v) :- PROB[r(x, _) // m(x)] = u, PROB[r(x, _)] = v",
    "ans(u, v) :- EXPECT[x // r(x, _)] = u, EXPECT[x * x // r(x, _)] = v",
    "ans(u, v) :- PROB[COUNT(x) >= 1 // r(x, _)] = u, "
    "PROB[COUNT(x) >= 2 // r(x, _)] = v",
])
def test_a_variable_not_shared_by_different_events_is_not_warned_of(rule):
    assert shared_warnings(
        lambda: rows(f"m(1)\nr(1, 2)\n{rule}")
    ) == []


@pytest.mark.parametrize("written, holds", [
    (">", operator.gt), (">=", operator.ge), ("<", operator.lt),
    ("<=", operator.le), ("==", operator.eq), ("!=", operator.ne),
])
def test_a_bracket_is_compared_directly(written, holds):
    """``PROB[e] > 0.5`` is ``PROB[e] = w, w > 0.5``, on either side."""
    possible = {(x,) for x, p in FACTS.items() if holds(p, 0.5)}
    assert rows(f"ans(x) :- PROB[pa(x)] {written} 0.5") == possible
    assert rows(f"q(x) :- a(x), PROB[pa(x)] {written} 1 / 2") == possible
    assert rows(f"ans(x) :- 0.5 {written} PROB[pa(x)]") == {
        (x,) for x, p in FACTS.items() if holds(0.5, p)
    }


@pytest.mark.parametrize("compared, bound", [
    ("PROB[pa(x) // pb(x)] > 0.3", "PROB[pa(x) // pb(x)] = w, (w > 0.3)"),
    ("MARG[pa(x), pb(x)] > 0.15", "MARG[pa(x), pb(x)] = w, (w > 0.15)"),
    # the other brackets, x being that of a(x)
    (
        "PROB[COUNT(y) >= 1 // pa(y), (y >= x)] > 0.6",
        "PROB[COUNT(y) >= 1 // pa(y), (y >= x)] = w, (w > 0.6)",
    ),
    (
        "PROB[1 <= COUNT(y) // pa(y), (y >= x) // COUNT(y) >= 1 // "
        "pa(y), (y >= x)] == 1",
        "PROB[1 <= COUNT(y) // pa(y), (y >= x) // COUNT(y) >= 1 // "
        "pa(y), (y >= x)] = w, (w == 1)",
    ),
    ("EXPECT[x // pa(x)] >= 1", "EXPECT[x // pa(x)] = w, (w >= 1)"),
    (
        "1.4 < EXPECT[y // pa(y), (y >= x) // pb(x)]",
        "EXPECT[y // pa(y), (y >= x) // pb(x)] = w, (1.4 < w)",
    ),
    (
        "EXPECT_NORM[y // pa(y), (y >= x)] > 2.2",
        "EXPECT_NORM[y // pa(y), (y >= x)] = w, (w > 2.2)",
    ),
    (
        "REL_RISK[pa(x) // pb(y), (y >= x)] < 2",
        "REL_RISK[pa(x) // pb(y), (y >= x)] = w, (w < 2)",
    ),
    # a variable of the expression compared is a group
    ("PROB[pa(y), (y <= x)] > y / 5", "PROB[pa(y), (y <= x)] = w, (w > y / 5)"),
    # both sides
    (
        "PROB[pa(x)] > PROB[pb(x)]",
        "PROB[pa(x)] = u, PROB[pb(x)] = v, (u > v)",
    ),
])
def test_a_compared_bracket_is_the_bracket_and_a_comparison(compared, bound):
    found = rows(f"ans(x) :- a(x), {compared}")
    assert found == rows(f"ans(x) :- a(x), {bound}")
    assert found


def test_a_bracket_has_a_result_for_what_can_happen_only():
    """What has the probability 0 does not exist, so that no row has it,
    below a bound included; an expected value of 0 is a value."""
    assert rows("ans(x) :- a(x), PROB[pa(x), (x < 3)] < 0.4") == {(1,)}
    assert rows("ans(x) :- a(x), PROB[pa(x), (x < 3)] == 0") == set()
    assert rows("ans(x) :- a(x), EXPECT[x - 1 // pa(x)] == 0") == {(1,)}
    assert rows("ans(x) :- a(x), EXPECT_NORM[x - 1 // pa(x)] == 0") == {(1,)}


def test_a_bracket_compared_inside_an_aggregate():
    assert rows(
        "ans(n) :- AGGREGATE[](PROB[pa(x)] > 0.4 @ count(x)) = n"
    ) == {(2,)}
    with pytest.raises(NeuroLangFrontendException, match="EXPECT cannot be"):
        rows("ans(n) :- AGGREGATE[](EXPECT[x // pa(x)] > 1 @ count(x)) = n")


def test_a_bracket_compared_in_a_query_that_aggregates():
    assert rows("ans(count(x)) :- PROB[pa(x)] > 0.4") == {(2,)}


@pytest.mark.parametrize("body", [
    "a(x), ~(PROB[pa(x)] > 0.4)",
    "a(x), (x > 2 | PROB[pa(x)] > 0.4)",
    "a(x), exists(y; a(y), PROB[pa(x)] > 0.4)",
    "a(x), exists(y; 0.4 < EXPECT[y // pa(y)])",
])
@pytest.mark.parametrize("head", ["ans", "q"])
def test_a_bracket_compared_out_of_a_conjunct_is_refused(head, body):
    with pytest.raises(ForbiddenExpressionError, match="conjunct"):
        rows(f"{head}(x) :- {body}")
