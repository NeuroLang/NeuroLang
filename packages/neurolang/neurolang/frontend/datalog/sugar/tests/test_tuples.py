"""Tests of the tuples written in rules and queries."""
from collections import namedtuple

import pandas as pd
import pytest

from nl_expr.expression_walker import ExpressionWalker
from nl_expr.expressions import Symbol
from nl_expr.logic import Conjunction, Implication
from nl_expr.logic.expression_processing import extract_conjuncts
from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NeuroLangFrontendException,
    UnboundVariablesError,
    UnexpectedTokenError,
)

from ....deterministic_frontend import NeurolangDL
from ....probabilistic_frontend import NeurolangPDL
from ...standard_syntax import parser
from .. import tuples
from ..tuples import EQ, element, has_length


def assert_almost_equal(rows, expected):
    """The *rows*, ending with a probability, are the *expected* ones."""
    rows = {tuple(row)[:-1]: tuple(row)[-1] for row in rows}
    assert rows == pytest.approx({row[:-1]: row[-1] for row in expected})


def engine_with_tuples():
    nl = NeurolangPDL()
    nl.add_tuple_set([(("z", "b"),), (("w", "c"),)], name="t")
    nl.add_tuple_set([("z",), ("w",)], name="v")
    nl.add_tuple_set([("b",)], name="s")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "z"), (0.25, "w")], name="pv"
    )
    return nl


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(x) :- t(x), v(y), (x == (y,'b'))", {("z", "b")}),
        ("ans(x) :- v(y), (x == (y,'b'))", {("z", "b"), ("w", "b")}),
        ("ans(x) :- t(x), v(y), s(z), (x == (y,z))", {("z", "b")}),
        ("ans(x) :- t(x), v(y), (y == 'z'), (x == (y,'b'))", {("z", "b")}),
        (
            "ans(x) :- t(x), v(y), ((x == (y,'b')) | (x == (y,'c')))",
            {("z", "b"), ("w", "c")},
        ),
        ("ans(x) :- v(y), (x == (up(y),'b'))", {("Z", "b"), ("W", "b")}),
        (
            "p(x) :- t(x), v(y), (x == (y,'b'))\nans(x) :- p(x)",
            {("z", "b")},
        ),
    ],
)
def test_equality_to_a_tuple_holding_variables(program, expected):
    nl = engine_with_tuples()
    nl.add_symbol(lambda s: s.upper(), name="up")

    res = nl.execute_datalog_program(program)

    assert {tuple(row)[0] for row in res} == expected


@pytest.mark.parametrize(
    "program, expected",
    [
        (
            "ans(x, PROB) :- t(x), pv(y), (x == (y,'b'))",
            {(("z", "b"), 0.5)},
        ),
        (
            "ans(x, PROB) :- pv(y), (x == (y,'b'))",
            {(("z", "b"), 0.5), (("w", "b"), 0.25)},
        ),
        (
            "ans(x, PROB) :- pv(y), (y == 'z'), (x == (y,'b'))",
            {(("z", "b"), 0.5)},
        ),
        (
            "r(x) :- pv(y), (x == (y,'b'))\nans(x, PROB) :- r(x)",
            {(("z", "b"), 0.5), (("w", "b"), 0.25)},
        ),
    ],
)
def test_probabilistic_equality_to_a_tuple_holding_variables(
    program, expected
):
    nl = engine_with_tuples()

    res = nl.execute_datalog_program(program)

    assert_almost_equal(res, expected)


def test_probabilistic_rule_with_an_equality_to_a_tuple_holding_variables():
    nl = engine_with_tuples()

    res = nl.execute_datalog_program(
        "p(y, PROB) :- t(x), pv(y), (x == (y,'b'))\nans(y, q) :- p(y, q)"
    )

    assert_almost_equal(res, {("z", 0.5)})


def test_equality_to_a_nested_tuple_gives_values():
    nl = engine_with_tuples()

    res = nl.execute_datalog_program(
        "ans(x) :- v(y), (x == (y, ('b','c')))"
    )

    values = {tuple(row)[0] for row in res}
    assert values == {("z", ("b", "c")), ("w", ("b", "c"))}
    assert all(
        type(element) is str for _, inner in values for element in inner
    )


def test_equality_to_a_tuple_holding_variables_in_the_query_builder():
    nl = engine_with_tuples()

    with nl.scope as e:
        res = nl.query(
            (e.x,), e.t(e.x) & e.v(e.y) & (e.x == (e.y, "b"))
        )

    assert {tuple(row) for row in res} == {(("z", "b"),)}


def test_probabilistic_equality_to_a_tuple_of_constants_stays_a_value():
    """A tuple holding no variable is not built by a function."""
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.5, ("z", "b"))], name="pt")

    res = nl.execute_datalog_program("ans(x, PROB) :- pt(x), (x == ('z','b'))")

    assert_almost_equal(res, {(("z", "b"), 0.5)})


@pytest.mark.parametrize(
    "program, expected",
    [
        # a tuple of as many elements as the relation has rows
        ("ans(y) :- v(y), (y == ('z','w'))", set()),
        ("ans(y) :- v(y), (y != ('z','w'))", {"z", "w"}),
        ("ans(x) :- v(y), (x == ('z','w'))", {("z", "w")}),
        (
            "ans(x) :- v(y), (x == ('z', ('b','c')))",
            {("z", ("b", "c"))},
        ),
        (
            "ans(x) :- t(x), ((x == ('z','b')) | (x == ('q','b')))",
            {("z", "b")},
        ),
        (
            "ans(x) :- v(y), (x == (('b','c'),y)), (x == (('b','c'),'z'))",
            {(("b", "c"), "z")},
        ),
        (
            "p(('z','b')) :- v(y)\np(x) :- v(x)\nans(x) :- p(x)",
            {("z", "b"), "z", "w"},
        ),
    ],
)
def test_a_tuple_of_constants_is_a_value(program, expected):
    nl = engine_with_tuples()

    res = nl.execute_datalog_program(program)

    assert {tuple(row)[0] for row in res} == expected


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(y, PROB) :- pv(y), (y == ('z','w'))", set()),
        (
            "0.3 :: f(('z','b'))\nans(x, PROB) :- f(x)",
            {(("z", "b"), 0.3)},
        ),
        (
            "ans(x, PROB) :- pv(y), (x == ('z','b'))",
            {(("z", "b"), 0.625)},
        ),
        (
            "0.5 :: f(('z',('b','c')))\n"
            "ans(x, PROB) :- f(x), (x == ('z',('b','c')))",
            {(("z", ("b", "c")), 0.5)},
        ),
        (
            "0.5 :: f(('z','b'))\n0.25 :: f(('w','c'))\n"
            "0.75 :: f(('q','b'))\n"
            "ans(x, PROB) :- f(x), ((x == ('z','b')) | (x == ('w','c')))",
            {(("z", "b"), 0.5), (("w", "c"), 0.25)},
        ),
    ],
)
def test_probabilistic_tuple_of_constants_is_a_value(program, expected):
    nl = engine_with_tuples()

    res = nl.execute_datalog_program(program)

    assert_almost_equal(res, expected)
    # their repr: the values themselves, not constants equal to them
    assert sorted(repr(tuple(row)[0]) for row in res) == sorted(
        repr(row[0]) for row in expected
    )


@pytest.mark.parametrize(
    "program, expected",
    [
        (
            "ans(y) :- v(y), v(z), (z == 'w'), (y == first((z,'b')))",
            {"w"},
        ),
        ("ans(y) :- v(y), (y == first((y,'b')))", {"z", "w"}),
    ],
)
def test_function_of_a_tuple_holding_a_variable(program, expected):
    nl = engine_with_tuples()
    nl.add_symbol(lambda t: t[0], name="first")

    res = nl.execute_datalog_program(program)

    assert {tuple(row)[0] for row in res} == expected


@pytest.mark.parametrize(
    "program, expected",
    [
        (
            "ans(x, y) :- t(x), v(y), (x != (y,'b'))",
            {(("z", "b"), "w"), (("w", "c"), "z"), (("w", "c"), "w")},
        ),
        (
            "ans(x, y) :- t(x), v(y), (y == 'z'), (x < (y,'a'))",
            {(("w", "c"), "z")},
        ),
        (
            "ans(l, y) :- r(l, s), v(y), contains(s, (y,'b'))",
            {("l1", "z")},
        ),
        (
            "ans(l, y) :- r(l, s), v(y), ~contains(s, (y,'b'))",
            {("l1", "w")},
        ),
    ],
)
def test_variables_of_a_tuple_are_seen_by_every_operator(program, expected):
    nl = engine_with_tuples()
    nl.add_tuple_set([("l1", frozenset({("z", "b")}))], name="r")

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == expected


def test_probabilistic_difference_to_a_tuple_holding_variables():
    nl = engine_with_tuples()

    res = nl.execute_datalog_program(
        "ans(y, PROB) :- t(x), pv(y), (x != (y,'b'))"
    )

    assert_almost_equal(res, {("z", 0.5), ("w", 0.25)})


def test_difference_to_a_tuple_holding_variables_in_the_query_builder():
    nl = engine_with_tuples()

    with nl.scope as e:
        res = nl.query(
            (e.x,), e.t(e.x) & e.v(e.y) & (e.y == "z") & (e.x != (e.y, "b"))
        )

    assert {tuple(row) for row in res} == {(("w", "c"),)}


def engine_with_mixed_rows():
    """`m` holds values that are not pairs beside one, `zb` among them."""
    nl = engine_with_tuples()
    nl.add_tuple_set(
        [(("z", "b"),), ("zb",), (1,), (("w", "b", "c"),)], name="m"
    )
    nl.add_tuple_set([(("z", ("b", "c")),), (("w", "c"),)], name="n")
    return nl


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(y, z) :- m((y, z))", {("z", "b")}),
        ("ans(y) :- m((y, 'b')), (y < 'zz')", {("z",)}),
        ("ans(y) :- v(y), n((y, ('b', 'c')))", {("z",)}),
        ("ans(y) :- v(y), ~t((y, 'b'))", {("w",)}),
        ("ans(y, z) :- m(x), (x == (y, z))", {("z", "b")}),
        ("ans(y) :- m(x), (y < 'zz'), (x == (y, 'b'))", {("z",)}),
        ("p(x) :- t(x)\nans(y) :- p((y, 'b'))", {("z",)}),
        (
            "p((y, 'b')) :- v(y)\nans(x) :- p(x)",
            {(("z", "b"),), (("w", "b"),)},
        ),
    ],
)
def test_tuple_patterns(program, expected):
    nl = engine_with_mixed_rows()

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == expected


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(y, PROB) :- pv(y), t((y, 'b'))", {("z", 0.5)}),
        ("ans(y, p) :- v(y), PROB[pt((y, 'b'))] = p", {("z", 0.3)}),
    ],
)
def test_probabilistic_tuple_patterns(program, expected):
    nl = engine_with_tuples()
    nl.add_probabilistic_facts_from_tuples(
        [(0.3, ("z", "b")), (0.6, ("w", "c"))], name="pt"
    )

    res = nl.execute_datalog_program(program)

    assert_almost_equal(res, expected)


def test_tuple_pattern_in_the_query_builder():
    nl = engine_with_mixed_rows()

    with nl.scope as e:
        res = nl.query((e.y,), e.m((e.y, "b")))

    assert {tuple(row) for row in res} == {("z",)}


@pytest.mark.parametrize(
    "program",
    [
        "ans(y, z) :- r(l, s), contains(s, (y, z))",
        "ans(y, z) :- r(l, s), v(y), contains(s, (y, z))",
    ],
)
def test_contains_binds_the_variables_of_a_tuple(program):
    nl = engine_with_tuples()
    nl.add_tuple_set([("l1", frozenset({("z", "b")}))], name="r")

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == {("z", "b")}


@pytest.mark.parametrize(
    "program, expected",
    [
        (
            "p((y,'b')) :: 0.5 :- v(y)\nans(x, PROB) :- p(x)",
            {(("z", "b"), 0.5), (("w", "b"), 0.5)},
        ),
        (
            "p((y,'b'), PROB) :- pv(y) // v(y)\nans(x, q) :- p(x, q)",
            {(("z", "b"), 0.5), (("w", "b"), 0.25)},
        ),
        ("ans(y, PROB) :- pv(y) // t((y,'b'))", {("z", 0.5)}),
    ],
)
def test_tuples_in_probabilistic_and_conditional_rules(program, expected):
    nl = engine_with_tuples()

    assert_almost_equal(nl.execute_datalog_program(program), expected)


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(y) :- v(y), contains(kt, y)", {"z"}),
        ("ans(x) :- t(x), contains(kt, first(x))", {("z", "b")}),
        ("ans(x) :- t(x), contains(kn, x)", {("z", "b")}),
        ("ans(y) :- v(y), contains(('z', 'b'), y)", {"z"}),
        ("ans(y) :- v(y), contains(kt, y), (y == 'z' | y == 'w')", {"z"}),
        ("ans(y, u) :- PROB[pv(y)] = u, contains(kt, y)", {"z"}),
    ],
)
def test_contains_of_a_constant_tuple(program, expected):
    nl = engine_with_tuples()
    nl.add_symbol(("z", "b"), name="kt")
    nl.add_symbol((("z", "b"), ("a", ("d", "e"))), name="kn")
    nl.add_symbol(lambda x: x[0], name="first")

    res = nl.execute_datalog_program(program)

    assert {tuple(row)[0] for row in res} == expected


def test_tuple_pattern_in_a_constraint_is_refused():
    nl = engine_with_tuples()

    with pytest.raises(ForbiddenExpressionError, match="constraint"):
        with nl.environment as e:
            nl.add_constraint(e.t((e.x, "b")), e.g(e.x))


def test_expression_in_an_atom_of_a_constraint_is_refused():
    nl = engine_with_tuples()

    with pytest.raises(ForbiddenExpressionError, match="constraint"):
        with nl.environment as e:
            nl.add_constraint(e.c(e.x, e.x + "b"), e.g(e.x))


def test_function_of_an_expression_in_a_constraint():
    nl = engine_with_tuples()
    nl.add_tuple_set([(1,), (2,)], name="d")

    def positive(v: int) -> bool:
        return v > 0

    nl.add_symbol(positive)

    with nl.environment as e:
        nl.add_constraint(e.d(e.x) & e.positive(e.x + 1), e.c(e.x))
    with nl.scope as s:
        res = nl.query((s.x,), s.c(s.x))

    assert set(res) == {(1,), (2,)}


def test_tuple_pattern_in_a_query_through_a_rule():
    """With a constraint, a conjunction is queried through a fresh rule."""
    nl = engine_with_tuples()
    with nl.environment as e:
        nl.add_constraint(e.t(e.x), e.g(e.x))

    with nl.scope as e:
        nl.add_tuple_set([("z",)], name="g")
        res = nl.query((e.y,), e.t((e.y, "b")) & e.g(e.y))

    assert {tuple(row) for row in res} == {("z",)}


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(y, z) :- n((y, (z, 'c')))", {("z", "b")}),
        ("ans(y, z) :- n(x), (x == (y, (z, 'c')))", {("z", "b")}),
        ("ans(count((y, z))) :- m((y, z))", {(1,)}),
        ("ans(y, count((y, z))) :- m((y, z))", {("z", 1)}),
    ],
)
def test_nested_and_aggregated_tuples(program, expected):
    nl = engine_with_mixed_rows()

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == expected


def test_tuple_pattern_in_a_negated_conjunction():
    nl = engine_with_tuples()

    res = nl.execute_datalog_program(
        "ans(y) :- v(y), ~(t((y, 'b')), v(y))"
    )

    assert {tuple(row) for row in res} == {("w",)}


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(y) :- v(y), ~~t((y, 'b'))", {("z",)}),
        # a double negation binds, as the atom it is equivalent to
        ("ans(y) :- ~~t((y, 'b'))", {("z",)}),
        ("ans(y) :- v(y), ~~~t((y, 'b'))", {("w",)}),
    ],
)
def test_tuple_pattern_under_several_negations(program, expected):
    nl = engine_with_tuples()

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == expected


def test_tuple_patterns_in_a_disjunction_of_a_query():
    nl = engine_with_tuples()

    with nl.scope as e:
        res = nl.query(
            (e.y,), e.v(e.y) & (e.t((e.y, "b")) | e.t((e.y, "d")))
        )

    assert {tuple(row) for row in res} == {("z",)}


def test_tuple_pattern_in_a_probabilistic_disjunction():
    nl = engine_with_tuples()
    nl.add_probabilistic_facts_from_tuples([(0.5, ("u", "b"))], name="pt")

    with nl.scope as e:
        e.p[e.y, e.PROB[e.y]] = e.pv(e.y) | e.pt((e.y, "b"))
        res = nl.query((e.y, e.q), e.p(e.y, e.q))

    assert {tuple(row) for row in res} == {("z", 0.5), ("w", 0.25), ("u", 0.5)}


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(x) :- v(y), (x == (y, 'b'))", {("z", "b"), ("w", "b")}),
        ("ans(y) :- t((y, 'b'))", {"z"}),
        ("ans(y) :- v(y), ~t((y, 'b'))", {"w"}),
        ("ans(x) :- t(x), (x != (k, 'b'))", {("w", "c")}),
        ("ans((y, 'b')) :- v(y)", {("z", "b"), ("w", "b")}),
        ("ans(x) :- (v(x) | t(x))", {"z", "w", ("z", "b"), ("w", "c")}),
    ],
)
def test_tuples_in_the_deterministic_engine(program, expected):
    nl = NeurolangDL()
    nl.add_tuple_set([(("z", "b"),), (("w", "c"),)], name="t")
    nl.add_tuple_set([("z",), ("w",)], name="v")
    nl.add_symbol("z", name="k")

    res = nl.execute_datalog_program(program)

    assert {tuple(row)[0] for row in res} == expected


def test_tuple_holding_a_constant_tuple_and_a_variable():
    nl = engine_with_tuples()

    res = nl.execute_datalog_program(
        "ans(x) :- v(y), (x == (('b','c'),y))"
    )

    assert {tuple(row)[0] for row in res} == {
        (("b", "c"), "z"), (("b", "c"), "w")
    }


def test_tuple_holding_a_variable_in_a_fact():
    nl = engine_with_tuples()

    with pytest.raises(NeuroLangFrontendException, match="read as a fact"):
        nl.execute_datalog_program("f((k,'b')).")


def test_tuple_holding_a_variable_in_a_probabilistic_fact():
    nl = engine_with_tuples()

    with pytest.raises(UnboundVariablesError, match="k"):
        nl.execute_datalog_program(
            "0.5 :: f((k,'b')).\nans(x, PROB) :- f(x)"
        )


@pytest.mark.parametrize(
    "program, expected",
    [
        ("r(x) :- t((x,y)), (y == 'b')\nans(x) :- r(x)", {"z"}),
        ("ans(x) :- v(x), ~exists(y; t((x,y)), (y == 'z'))", {"z", "w"}),
    ],
)
def test_equality_to_a_constant_of_a_variable_in_a_tuple(program, expected):
    res = engine_with_tuples().execute_datalog_program(program)

    assert {tuple(row)[0] for row in res} == expected


@pytest.mark.parametrize("symbol", ["k", "@k"])
def test_session_symbol_in_a_negated_tuple(symbol):
    nl = engine_with_tuples()
    nl.add_symbol("z", name="k")

    res = nl.execute_datalog_program(f"ans(x) :- v(x), ~t(({symbol},'c'))")

    assert {tuple(row)[0] for row in res} == {"z", "w"}


@pytest.mark.parametrize("relation", ["t", "pt"])
def test_probabilistic_session_symbol_in_a_negated_tuple(relation):
    nl = engine_with_tuples()
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, ("z", "b")), (0.25, ("w", "c"))], name="pt"
    )
    nl.add_symbol("z", name="k")

    res = nl.execute_datalog_program(
        f"ans(x, PROB) :- pv(x), ~{relation}((k,'c'))"
    )

    assert_almost_equal(res, {("z", 0.5), ("w", 0.25)})


@pytest.mark.parametrize(
    "program",
    [
        "ans(v) :- t((v, 'b'))",
        "q(x) :- v(x)\nans(q) :- t((q, 'b'))",
        "q(x) :- v(x)\nans(q) :- r(s), contains(s, (q, 'b'))",
        "q(x) :- v(x)\nans(q) :- (t((q, 'b')) | t((q, 'd')))",
    ],
)
def test_variable_of_a_tuple_with_the_name_of_a_relation(program):
    nl = engine_with_tuples()
    nl.add_tuple_set([(frozenset({("z", "b")}),)], name="r")

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == {("z",)}


@pytest.mark.parametrize("function, argument", [(element, 1), (has_length, 2)])
def test_taking_apart_a_column_is_taking_apart_each_value(function, argument):
    values = [("z", "b"), "zb", ("w",), None, ((1, 2), (3, 4))]

    column = function(pd.Series(values, index=range(5, 10)), argument)

    assert function.columnwise
    pd.testing.assert_series_equal(column, pd.Series(
        [function(value, argument) for value in values], index=range(5, 10)
    ))
    assert function(pd.Series([], dtype=object), argument).empty


def test_taking_apart_a_tuple_with_a_field_named_map():
    value = namedtuple("Named", "map area")("z", "b")

    assert has_length(value, 2)
    assert element(value, 0) == "z"


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(y, z) :- t((y, z)), u((y, z))", {("z", "b")}),
        ("ans(y, z) :- t((y, z)), c(y, z)", {("w", "c")}),
        ("ans(y, z) :- t(x), c(y, z), (x == (y, z))", {("w", "c")}),
        ("ans(y, z) :- c(y, z), ~t((y, z))", {("z", "d")}),
        ("ans(y) :- c(y, z), (x == (y, z)), t(x)", {("w",)}),
        ("ans(y) :- c(y, z), t((up(up(y)), low(z)))", set()),
        ("ans(y) :- c(y, z), t((low(y), low(z)))", {("w",)}),
    ],
)
def test_tuples_are_compared_by_their_elements(program, expected, monkeypatch):
    """No tuple is built to compare it with those of a relation."""
    nl = engine_with_tuples()
    nl.add_tuple_set([(("z", "b"),), (("z", "c"),)], name="u")
    nl.add_tuple_set([("w", "c"), ("z", "d")], name="c")
    nl.add_symbol(lambda text: text.upper(), name="up")
    nl.add_symbol(lambda text: text.lower(), name="low")
    monkeypatch.setattr(tuples, "BUILD_TUPLES", None)

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == expected


# The values of t(x), and of v(y) and v(z)
T = (("z", "b"), ("w", "c"))
V = ("z", "w")
OTHER = {"z": "w", "w": "z"}

# Comparisons with a tuple on the left, and what each one says
LEFT_TUPLES = [
    ("((y, 'b') == x)", lambda x, y, z: (y, "b") == x),
    ("((y, 'b') != x)", lambda x, y, z: (y, "b") != x),
    ("((y, z) == x)", lambda x, y, z: (y, z) == x),
    ("((y, 'b') == ('z', 'b'))", lambda x, y, z: y == "z"),
    ("((y, 'b') != (k, 'b'))", lambda x, y, z: y != "w"),
    ("((y, 'b') == (z, 'b'))", lambda x, y, z: y == z),
    ("((other(y), 'b') == x)", lambda x, y, z: (OTHER[y], "b") == x),
    ("(((y, 'b'), z) == (x, y))", lambda x, y, z: (y, "b") == x and z == y),
    (
        "((y, 'b') == x | (y, 'c') == x)",
        lambda x, y, z: x in ((y, "b"), (y, "c")),
    ),
    (
        "(y == z, (y,\n 'b') != x)  % (y, ')') == x",
        lambda x, y, z: y == z and (y, "b") != x,
    ),
]


def engine_for_left_tuples():
    nl = engine_with_tuples()
    nl.add_symbol(OTHER.get, name="other")
    nl.add_symbol("w", name="k")
    return nl


def rows_where(holds):
    return {(x, y, z) for x in T for y in V for z in V if holds(x, y, z)}


@pytest.mark.parametrize("comparison, holds", LEFT_TUPLES)
def test_tuple_on_the_left_of_a_comparison(comparison, holds):
    nl = engine_for_left_tuples()

    res = nl.execute_datalog_program(
        f"ans(x, y, z) :- t(x), v(y), v(z), {comparison}"
    )

    assert {tuple(row) for row in res} == rows_where(holds)


@pytest.mark.parametrize("comparison, holds", LEFT_TUPLES)
def test_probabilistic_tuple_on_the_left_of_a_comparison(comparison, holds):
    nl = engine_for_left_tuples()

    res = nl.execute_datalog_program(
        f"ans(x, y, z, PROB) :- t(x), pv(y), v(z), {comparison}"
    )

    probability = {"z": 0.5, "w": 0.25}
    assert_almost_equal(
        res, {(*row, probability[row[1]]) for row in rows_where(holds)}
    )


def test_tuple_on_the_left_of_a_comparison_after_such_that():
    """``st (`` opens a tuple, not the arguments of a call."""
    nl = engine_for_left_tuples()

    res = nl.execute_datalog_program(
        "ans(x) :- t(x), exists(y st (y, 'b') == x, v(y))"
    )

    assert {tuple(row) for row in res} == {(T[0],)}


@pytest.mark.parametrize(
    "comparison",
    ["((y & 'b') == x)", "((y, 'b') < x)", "((y, y < 'b') == x)"],
)
def test_only_a_tuple_is_read_on_the_left_of_a_comparison(comparison):
    nl = engine_for_left_tuples()

    with pytest.raises(UnexpectedTokenError):
        nl.execute_datalog_program(f"ans(x) :- t(x), v(y), {comparison}")


def test_completion_after_a_tuple_on_the_left_of_a_comparison():
    options = parser("ans(x) :- ((y, 'b') == ", interactive=True)

    assert options["Signs"]["values"] == {"(", "...", "@"}


class Desugar(tuples.DesugarTuplesMixin, ExpressionWalker):
    symbol_table = {}


def rule_of(program):
    query = parser(program).formulas[0]
    return Implication(query.head, query.body)


def test_an_expression_in_an_aggregate_is_named_by_an_equality():
    """``P(x, sum(f(y))) <- phi`` is ``P(x, sum(v)) <- phi, v == f(y)``."""
    rule = rule_of("ans(x, sum(y + 1)) :- d2(x, y)")

    walked = Desugar().walk(rule)

    (name,) = walked.consequent.args[1].args
    assert isinstance(name, Symbol) and name.is_fresh
    assert extract_conjuncts(walked.antecedent)[1:] == (
        EQ(name, rule.consequent.args[1].args[0]),
    )


def test_a_tuple_in_the_head_is_named_beside_the_atoms():
    """The body of ``h((1, x)) <- d(x), d2(x, y)`` has no conjunction in
    its conjuncts."""
    walked = Desugar().walk(
        parser("h((1, x)) :- d(x), d2(x, y)").formulas[0]
    )

    conjuncts = extract_conjuncts(walked.antecedent)
    assert len(conjuncts) == 3
    assert not any(isinstance(c, Conjunction) for c in conjuncts)


@pytest.mark.parametrize("aggregate", ["sum(y)", "sum(y - mean(y))"])
def test_an_aggregate_of_no_expression_or_of_one_with_an_aggregate_stays(
    aggregate
):
    rule = rule_of(f"ans(x, {aggregate}) :- d2(x, y)")

    assert Desugar().walk(rule) == rule
