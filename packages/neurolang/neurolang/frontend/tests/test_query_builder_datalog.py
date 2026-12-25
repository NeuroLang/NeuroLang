"""Tests for QueryBuilderDatalog's public API."""

import pytest

from neurolang.frontend import NeurolangDL, NeurolangPDL
from nl_expr.exceptions import ForbiddenExpressionError


def test_querybuilder_accepts_show_ra():
    """
    Check that execute_datalog_program accepts show_ra=True.

    show_ra=True should be accepted by execute_datalog_program
    and threaded through the call chain without error at the
    signature level (the actual RA printing is implemented later).
    """
    from neurolang.frontend import NeurolangPDL

    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="P")
    nl.execute_datalog_program("ans(x) :- P(x).", show_ra=True)


def test_execute_datalog_program_takes_the_expression_of_a_program():
    """The result of the parsed program is that of its text."""
    from neurolang.frontend import NeurolangDL

    program = "p(x) :- e(x, y)\nans(x) :- p(x), (x > 1)"
    results = []
    for code in (program, None):
        nl = NeurolangDL()
        nl.add_tuple_set([(1, 2), (2, 3), (3, 4)], name="e")
        results.append(set(nl.execute_datalog_program(
            code or nl.datalog_parser(program)
        )))
    assert results[0] == results[1] == {(2,), (3,)}


def test_show_ra_deterministic_frontend_reports_wrong_arity_error():
    """
    Check that show-ra in the deterministic frontend reports arity errors.

    ``schaefer`` has one column but the rule uses two: evaluating the
    query raises, so printing its RA plan must raise too.
    """
    import pytest

    from nl_expr.exceptions import WrongArgumentsInPredicateError
    from neurolang.frontend import NeurolangDL

    for show_ra in (False, True):
        nl = NeurolangDL()
        nl.add_tuple_set([("A",), ("B",)], name="schaefer")
        with pytest.raises(WrongArgumentsInPredicateError):
            nl.execute_datalog_program(
                "label(l) :- schaefer(l, r).\nans(l) :- label(l).",
                show_ra=show_ra,
            )


def test_query_with_two_constants_on_a_derived_predicate():
    """Magic sets seed ``magic_q2^bbf(5, 'a')``, a rule of two constants."""
    from neurolang.frontend import NeurolangDL

    nl = NeurolangDL()
    nl.add_tuple_set([(5, "a", 2), (5, "b", 3), (2, "a", 4)], name="e")
    nl.execute_datalog_program(
        "q(x, y, z) :- e(x, y, z)\nq2(x, y, z) :- q(x, y, z)"
    )
    with nl.scope as e:
        res = nl.query((e.z,), e.q2(5, "a", e.z))
    assert set(res) == {(2,)}


def test_negation_within_an_existential_is_kept():
    """
    Check that ``exists(y; …, ~B(y))`` keeps the negation of ``B``.

    The parser used to drop the negated conjuncts of an existential, so
    the query below answered the rows of ``R`` without any ``S`` instead
    of those without an ``S`` outside ``U``.
    """
    from neurolang.frontend import NeurolangDL

    nl = NeurolangDL()
    nl.add_tuple_set([("a",), ("b",)], name="R")
    nl.add_tuple_set([("a", 1), ("b", 2)], name="S")
    nl.add_tuple_set([("a", 1)], name="U")
    res = nl.execute_datalog_program(
        "ans(x) :- R(x), ~exists(y; S(x, y), ~U(x, y))"
    )
    assert set(res.as_pandas_dataframe()["x"]) == {"a"}


def _near_engine(frontend):
    """
    An engine of 14371 studies, uniformly chosen, 158 of which are near
    a first focus and 50 others near a second, as in issue #1072.
    """
    nl = frontend()
    studies = [(s,) for s in range(14371)]
    if hasattr(nl, "add_uniform_probabilistic_choice_over_set"):
        nl.add_uniform_probabilistic_choice_over_set(studies, name="study")
    else:
        nl.add_tuple_set(studies, name="study")
    nl.add_tuple_set(
        [(s, "first") for s in range(158)]
        + [(s, "second") for s in range(158, 208)],
        name="focus",
    )
    return nl


def _near_query(focus, frontend):
    head = "ans(PROB)" if frontend.__name__ == "NeurolangPDL" else "ans(s)"
    return (
        f"near(s) :- focus(s, '{focus}').\n"
        f"{head} :- near(s), study(s)."
    )


def _near_count(result, frontend):
    """The studies near in *result*: its rows, or P times their number."""
    rows = result.as_pandas_dataframe()
    if frontend.__name__ == "NeurolangPDL":
        return round(rows.iloc[0, 0] * 14371)
    return len(rows)


def test_rules_of_a_second_query_are_added_with_a_warning():
    """
    A query program redefining a rule of an earlier query's adds to it:
    the result is their union (158 + 50 = 208 of 14371 studies, P =
    0.014474 for NeurolangPDL), with a warning; the scoped query gets
    the 50 studies of its own rule (brute force).
    """
    import warnings

    import pytest

    from neurolang.frontend import NeurolangDL, NeurolangPDL

    for frontend in (NeurolangDL, NeurolangPDL):
        nl = _near_engine(frontend)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            first = nl.execute_datalog_program(_near_query("first", frontend))
        assert _near_count(first, frontend) == 158
        with pytest.warns(UserWarning, match="near already defined"):
            second = nl.execute_datalog_program(
                _near_query("second", frontend)
            )
        assert _near_count(second, frontend) == 208

        nl = _near_engine(frontend)
        for focus, expected in (("first", 158), ("second", 50)):
            with warnings.catch_warnings(), nl.scope:
                warnings.simplefilter("error")
                result = nl.execute_datalog_program(
                    _near_query(focus, frontend)
                )
            assert _near_count(result, frontend) == expected


def test_rules_added_without_a_query_do_not_warn():
    """
    A rules-only program extends a predicate without warnings, and so
    does a query program defining a new one with several rules.
    """
    import warnings

    from neurolang.frontend import NeurolangDL

    nl = _near_engine(NeurolangDL)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nl.execute_datalog_program("near(s) :- focus(s, 'first').")
        nl.execute_datalog_program("near(s) :- focus(s, 'second').")
        result = nl.execute_datalog_program(
            "far(s) :- near(s), focus(s, 'first').\n"
            "far(s) :- near(s), focus(s, 'second').\n"
            "ans(s) :- far(s), study(s)."
        )
    assert len(result) == 208


def test_a_query_of_an_atom_and_a_quantified_formula():
    """``atom & nl.exists(...)`` is a query of both frontends: the check
    of the variables of the head reads the formula under ``and_``."""
    from neurolang.frontend import NeurolangDL, NeurolangPDL

    for frontend in (NeurolangDL, NeurolangPDL):
        nl = frontend()
        nl.add_tuple_set([(1,), (2,)], name="a")
        nl.add_tuple_set([(1, 5), (3, 6)], name="b")
        with nl.scope as e:
            result = nl.query(
                (e.x,), e.a[e.x] & nl.exists(e.y, e.b[e.x, e.y])
            )
        assert [tuple(row) for row in result] == [(1,)]
        with nl.scope as e:
            result = nl.query(
                (e.x,), e.a[e.x] & ~nl.exists(e.y, e.b[e.x, e.y])
            )
        assert [tuple(row) for row in result] == [(2,)]


DATA = "d('a', 1)\nd('a', 2)\nd('b', 1)\n"
PROBABILISTIC_DATA = "0.5::p('a')\n0.25::p('b')\n"


@pytest.mark.parametrize("frontend", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("program, expected", [
    ("ans('found', x) :- d('a', x)", {("found", 1), ("found", 2)}),
    ("ans(x, 1, 'k') :- d(x, y)", {("a", 1, "k"), ("b", 1, "k")}),
    ("ans('found') :- d(x, y)", {("found",)}),
    ("ans('found') :- d('zz', y)", set()),
    ("ans(('a', 1), x) :- d(x, y)", {(("a", 1), "a"), (("a", 1), "b")}),
    ("h(x) :- d(x, y)\nans('found', x) :- h(x)",
     {("found", "a"), ("found", "b")}),
])
def test_constant_in_the_head_of_a_query(frontend, program, expected):
    answer = frontend().execute_datalog_program(DATA + program)
    assert set(answer) == expected


@pytest.mark.parametrize("program, expected", [
    ("ans('found', w) :- PROB[p('a')] = w", {("found", 0.5)}),
    ("ans(x, 1, w) :- PROB[p(x)] = w", {("a", 1, 0.5), ("b", 1, 0.25)}),
    ("h(x, PROB) :- p(x)\nans('found', x) :- h(x, w)",
     {("found", "a"), ("found", "b")}),
])
def test_constant_in_the_head_of_a_probabilistic_query(program, expected):
    answer = NeurolangPDL().execute_datalog_program(
        PROBABILISTIC_DATA + program
    )
    assert set(answer) == expected


@pytest.mark.parametrize("program, expected", [
    ("ans('a', PROB) :- p('a')", {("a", 0.5)}),
    ("ans('t', x, PROB(x), 1) :- p(x)",
     {("t", "a", 0.5, 1), ("t", "b", 0.25, 1)}),
    ("k(1)\nans('a', PROB) :- k(x)", {("a", 1.0)}),
    ("k('a')\nans('t', x, PROB) :- p(x) // k(x)", {("t", "a", 0.5)}),
    ("ans('t', PROB) :- p('a') | p('b')", {("t", 0.625)}),
    ("r('found', PROB) :- p('a')\nans(x, w) :- r(x, w)", {("found", 0.5)}),
])
def test_constant_beside_a_probability_in_a_head(program, expected):
    answer = NeurolangPDL().execute_datalog_program(
        PROBABILISTIC_DATA + program
    )
    assert set(answer) == expected


@pytest.mark.parametrize("head", ["ans('t', PROB(x))", "ans('t', y, PROB(x))"])
def test_variables_beside_a_probability_and_a_constant(head):
    """They are those of ``PROB(...)``, as without the constant."""
    with pytest.raises(ForbiddenExpressionError, match="the same variables"):
        NeurolangPDL().execute_datalog_program(
            PROBABILISTIC_DATA + DATA + head + " :- p(x), d(x, y)"
        )


@pytest.mark.parametrize("program, expected", [
    ("ans(x, x, PROB) :- p(x)", {("a", "a", 0.5), ("b", "b", 0.25)}),
    ("ans(x, PROB(x), x, 1) :- p(x)",
     {("a", 0.5, "a", 1), ("b", 0.25, "b", 1)}),
    ("ans(x, x, PROB) :- p(x), d(x, 2)", {("a", "a", 0.5)}),
    ("k('a')\nans(x, x, PROB) :- p(x) // k(x)", {("a", "a", 0.5)}),
    ("r(x, x, PROB) :- p(x)\nans(x, w) :- r(x, y, w)",
     {("a", 0.5), ("b", 0.25)}),
    ("ans(x, x, w) :- PROB[p(x)] = w", {("a", "a", 0.5), ("b", "b", 0.25)}),
    ("ans(x, w, w) :- PROB[p(x)] = w", {("a", 0.5, 0.5), ("b", 0.25, 0.25)}),
    ("ans(x, x, w) :- EXPECT[y // p(x), d(x, y)] = w",
     {("a", "a", 1.5), ("b", "b", 0.25)}),
])
def test_repeated_variable_beside_a_probability_in_a_head(program, expected):
    answer = NeurolangPDL().execute_datalog_program(
        PROBABILISTIC_DATA + DATA + program
    )
    assert set(answer) == expected


@pytest.mark.parametrize("frontend", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("program, columns, expected", [
    ("h(x) :- d(x, y)\nans(x, x) :- h(x)", ("x", "x_1"),
     {("a", "a"), ("b", "b")}),
    ("ans(x, x) :- d(x, 1) | d(x, 2)", ("x", "x_1"),
     {("a", "a"), ("b", "b")}),
    ("ans(x, x, sum(y)) :- d(x, y)", ("x", "x_1", "sum"),
     {("a", "a", 3), ("b", "b", 1)}),
    ("ans(x, x, percentile(y, 100)) :- d(x, y)", ("x", "x_1", "percentile"),
     {("a", "a", 2), ("b", "b", 1)}),
    ("h(x, x, sum(y)) :- d(x, y)\nans(x, y, z) :- h(x, y, z)",
     ("x", "y", "z"), {("a", "a", 3), ("b", "b", 1)}),
])
def test_repeated_variable_in_a_head(frontend, program, columns, expected):
    answer = frontend().execute_datalog_program(DATA + program)
    assert answer.columns == columns
    assert set(answer) == expected


@pytest.mark.parametrize("frontend", [NeurolangDL, NeurolangPDL])
def test_constant_in_the_head_of_named_queries(frontend):
    answers = frontend().execute_datalog_program(
        DATA + "ans[one]('found', x) :- d('a', x)\nans[two](x, 1) :- d(x, 2)"
    )
    assert set(answers["one"]) == {("found", 1), ("found", 2)}
    assert set(answers["two"]) == {("a", 1)}


@pytest.mark.parametrize("frontend", [NeurolangDL, NeurolangPDL])
def test_constant_in_the_head_of_a_query_of_the_builder(frontend):
    """The variables name their columns, each constant has a name apart."""
    nl = frontend()
    nl.add_tuple_set([("a", 1), ("b", 2)], name="d")
    with nl.scope as e:
        answer = nl.query(("k", e.x, "k"), e.d[e.x, e.y])
    assert set(answer) == {("k", "a", "k"), ("k", "b", "k")}
    first, second, third = answer.columns
    assert second == "x" and first != third
