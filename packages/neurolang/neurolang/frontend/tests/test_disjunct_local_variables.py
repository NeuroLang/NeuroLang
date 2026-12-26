"""
A variable local to one disjunct, not in the head, is existentially
quantified in it: ``c(x) :- a(x), (b(x, y) | d(x))``. The expected answers
are computed by enumerating the values and the possible worlds.
"""
import itertools

import pytest

from nl_expr.exceptions import NeuroLangException
from ...frontend import NeurolangDL, NeurolangPDL

E = {("d1", "A"), ("d2", "B"), ("d1", "B"), ("d3", "C"), ("d2", "A")}
R = {"d1", "d2"}
GROUPS = "ABCD"
STUDIES = ("d1", "d2", "d3")
VALUES = STUDIES + tuple(GROUPS)
PR = {"d1": 0.5, "d2": 0.4, "d3": 0.3}
Q = {"d1": 0.6, "d3": 0.7}


def _engine(engine=NeurolangPDL):
    nl = engine()
    nl.add_tuple_set(sorted(E), name="e")
    nl.add_tuple_set(sorted((x,) for x in R), name="r")
    nl.add_tuple_set([(g,) for g in GROUPS], name="gr")
    nl.add_symbol("C", name="k")
    if engine is NeurolangPDL:
        for name, facts in (("pr", PR), ("q", Q)):
            nl.add_probabilistic_facts_from_tuples(
                [(p, d) for d, p in facts.items()], name=name
            )
    return nl


def _solve(program, engine=NeurolangPDL):
    return {
        tuple(row)
        for row in _engine(engine).execute_datalog_program(program)
    }


def _probability(event, knowing=lambda pr, q: True):
    """P(event | knowing) over the worlds of the facts of pr and q."""
    joint = total = 0.0
    for chosen in itertools.product((False, True), repeat=len(PR) + len(Q)):
        weight = 1.0
        for p, present in zip((*PR.values(), *Q.values()), chosen):
            weight *= p if present else 1 - p
        pr = {d for d, c in zip(PR, chosen) if c}
        q = {d for d, c in zip(Q, chosen[len(PR):]) if c}
        if knowing(pr, q):
            total += weight
            joint += weight * event(pr, q)
    return joint / total


def _holds(group, pr):
    return any((d, group) in E for d in pr)


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("program, holds", [
    ("ans(x) :- r(x) | e(x, y).",
     lambda x: x in R or any((x, y) in E for y in VALUES)),
    ("ans(x) :- r(x), (e(x, y) | gr(y)).", lambda x: x in R),
    ("ans(x) :- r(x), (e(x, y) | e(y, x)).", lambda x: x in R),
    ("ans(x) :- r(x), (e(x, k) | e(x, 'D')).",
     lambda x: x in R and (x, "C") in E),
    ("ans(x) :- (e(x, k) | e(x, 'D')).", lambda x: (x, "C") in E),
    ("c(x) :- r(x) | (e(x, y), y == 'C').\nans(x) :- c(x).",
     lambda x: x in R or (x, "C") in E),
    ("ans(x) :- r(x), exists(y; e(x, y), (y == 'B')), (e(x, y) | gr(x)).",
     lambda x: (x, "B") in E and x in R),
    ("ans(x) :- r(x), exists(y; e(x, y), y == 'B' | gr(y), y == 'Z').",
     lambda x: (x, "B") in E and x in R),
    ("ans(x) :- r(x), ~exists(y; e(x, y), y == 'B' | gr(x)).",
     lambda x: (x, "B") not in E and x in R),
])
def test_deterministic_disjunct_local_variable(engine, program, holds):
    assert _solve(program, engine) == {(x,) for x in VALUES if holds(x)}


@pytest.mark.parametrize("program, event, knowing", [
    ("ans(p) :- PROB[((pr(x), r(x)) | q(y))] = p.",
     lambda pr, q: bool(pr & R) or bool(q), None),
    ("ans(p) :- PROB[(pr(x) | (q(y), e(y, z)))] = p.",
     lambda pr, q: bool(pr) or bool(q), None),
    ("ans(PROB) :- pr(x) | q(y).",
     lambda pr, q: bool(pr) or bool(q), None),
    ("ans(PROB) :- exists(x; pr(x), r(x) | q(x)).",
     lambda pr, q: bool(pr & R) or bool(q), None),
    ("ans(p) :- PROB[COUNT(g; ((g == 'A', e(d1, g), pr(d1)) | "
     "(g == 'B', e(d2, g), pr(d2)) | (g == 'C', e(d3, g), pr(d3)))) >= 2] = p.",
     lambda pr, q: sum(_holds(g, pr) for g in GROUPS) >= 2, None),
    ("ans(p) :- PROB[(pr(x) | q(y)) // q('d1')] = p.",
     lambda pr, q: bool(pr) or bool(q), lambda pr, q: "d1" in q),
    ("ans(p) :- PROB[pr('d1') // (pr(x) | q(y))] = p.",
     lambda pr, q: "d1" in pr, lambda pr, q: bool(pr) or bool(q)),
])
def test_probability_of_disjuncts_with_local_variables(
    program, event, knowing
):
    result = _solve(program)

    expected = _probability(event, knowing or (lambda pr, q: True))
    assert len(result) == 1
    assert next(iter(result))[0] == pytest.approx(expected)


def test_local_variables_beside_a_grouped_probability():
    program = (
        "ans(g, p) :- gr(g), PROB[((e(x, g), pr(x)) | (e(y, g), q(y)))] = p."
    )
    expected = {
        g: _probability(lambda pr, q: _holds(g, pr) or _holds(g, q))
        for g in GROUPS
    }

    result = dict(_solve(program))

    assert result == pytest.approx({g: p for g, p in expected.items() if p})


@pytest.mark.parametrize("program", [
    # in the head
    "ans(x, y) :- (r(x) | e(x, y)).",
    "ans(x, p) :- PROB[(pr(x) | q(y))] = p.",
    "ans(x, p) :- r(x), PROB[(pr(x) | q(y))] = p.",
    # read elsewhere in the rule, where one disjunct does not bind it
    "ans(x) :- r(x), (e(x, y) | gr(x)), (y > 'B').",
    # bound only by a negation
    "ans(x) :- r(x), (gr(x) | ~e(x, y)).",
    "ans(x) :- r(x), ~e(x, y), (gr(x) | gr(y)).",
    "ans(p) :- PROB[(pr(x) | ~q(y))] = p.",
    # counted, and in one disjunct only
    "ans(p) :- PROB[COUNT(x; (pr(x) | q(y))) >= 2] = p.",
])
def test_refused_unbound_variables(program):
    with pytest.raises(NeuroLangException):
        _solve(program)


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("program, expected", [
    # an aggregate reads a value once per binding of the body
    ("ans(sum(x)) :- s(x, y) | t(x, y).", {(9,)}),
    ("ans(sum(x)) :- s(x, y) | s(x, y), u(x).", {(5,)}),
    ("ans(sum(x)) :- exists(y; s(x, y)) | exists(y; t(x, y)).", {(6,)}),
])
def test_aggregate_over_disjuncts_sharing_variables(
    engine, program, expected
):
    nl = engine()
    nl.add_tuple_set([(1, "u"), (1, "v"), (3, "u")], name="s")
    nl.add_tuple_set([(1, "u"), (2, "u"), (2, "v")], name="t")
    nl.add_tuple_set([(1,), (2,)], name="u")

    result = nl.execute_datalog_program(program)

    assert {tuple(row) for row in result} == expected


def _aggregate(engine, program):
    nl = engine()
    nl.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(1,), (2,)], name="k")
    nl.add_symbol(sum, name="total")
    return {tuple(row) for row in nl.execute_datalog_program(program)}


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("program, expected", [
    ("ans(sum(x)) :- exists(g; d2(g, x)).", {(6,)}),
    ("r(sum(x)) :- exists(g; d2(g, x)).\nans(x) :- r(x).", {(6,)}),
    ("ans(total(x)) :- exists(g; d2(g, x)).", {(6,)}),
    ("ans(n) :- AGGREGATE[](exists(g; d2(g, x)) @ sum(x)) = n.", {(6,)}),
    # beside other conjuncts, which bind variables of their own
    ("ans(g, sum(x)) :- exists(h; d2(h, x)), k(g).", {(1, 6), (2, 6)}),
    ("ans(sum(x)) :- d(x), exists(g; d2(g, x)).", {(6,)}),
    ("ans(sum(y)) :- exists(g; d2(g, x)), (y == x + 1).", {(9,)}),
    ("ans(sum(x)) :- d2(h, x), exists(g; d2(g, x)).", {(7,)}),
    # several quantified variables
    ("ans(sum(x)) :- exists(g, h; d2(g, x), k(h)).", {(6,)}),
])
def test_aggregate_does_not_range_over_quantified_variables(
    engine, program, expected
):
    """An aggregate reads a value per binding of the free variables."""
    assert _aggregate(engine, program) == expected


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("program", [
    "ans(sum(x)) :- d2(g, x).",
    "ans(sum(x)) :- d2(_, x).",
    "ans(sum(x)) :- d2(g, x), ~exists(h; d2(h, g), d2(h, x), (h > 2)).",
])
def test_aggregate_ranges_over_the_other_variables(engine, program):
    assert _aggregate(engine, program) == {(7,)}


@pytest.mark.parametrize("program, expected", [
    ("ans(one, sum(x)) :- d2(one, x), exists(g; k(g)).", {(1, 3), (2, 4)}),
    ("ans(sum(one)) :- exists(g; d2(g, one)).", {(6,)}),
])
def test_aggregate_of_a_variable_named_as_a_session_constant(
    program, expected
):
    """It is a variable, as in a body without an ``exists``."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    nl.add_tuple_set([(1,), (2,)], name="k")
    nl.add_symbol(1, name="one")
    assert set(nl.execute_datalog_program(program).to_unnamed()) == expected


def test_aggregate_of_probabilities_beside_a_quantifier():
    """``d1`` and ``d2`` have two groups each, and one probability."""
    program = "ans(sum(p)) :- PROB[pr(x)] = p, exists(g; e(x, g), r(x))."
    (total,), = _solve(program)
    assert total == pytest.approx(PR["d1"] + PR["d2"])


@pytest.mark.parametrize("program", [
    "ans(count(x)) :- r(x) | e(x, y).",
    "ans(x, count(y)) :- r(x) | e(x, y).",
])
def test_aggregate_refuses_a_variable_missing_from_a_disjunct(program):
    with pytest.raises(NeuroLangException):
        _solve(program)


@pytest.mark.parametrize("program, expected", [
    ("ans(PROB) :- p('b') // d('a').", {(0.6,)}),
    ("ans(PROB) :- p('b') // exists(z; d(z)).", {(0.6,)}),
    ("ans(PROB) :- p('b') // (d(w), exists(z; d(z), e(w, z))).", {(0.6,)}),
    ("ans(p) :- PROB[d('a')] = p.", {(1.0,)}),
    ("ans(PROB) :- p('b') // d('c').", set()),
    ("ans(x, PROB) :- p(x) // exists(z; d(z)).", {("a", 0.3), ("b", 0.6)}),
])
def test_a_condition_that_always_holds(program, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",)], name="d")
    nl.add_tuple_set([("a", "b"), ("b", "a")], name="e")
    nl.add_probabilistic_facts_from_tuples([(0.3, "a"), (0.6, "b")], name="p")

    res = nl.execute_datalog_program(program)

    assert set(res) == expected


@pytest.mark.parametrize("program, variable", [
    ("ans(p) :- PROB[(pr(x) | (y != 'd1'))] = p.", "y"),
    ("ans(p) :- PROB[(pr(x) | (y == 'd1'))] = p.", "y"),
    ("ans(x) :- e(x, y), (r(w) | (y > v)).", "v"),
    ("ans(x) :- r(x), (e(x, y) | (z > 'A')).", "z"),
    ("ans(x) :- r(x) | (y != 'd1').", "y"),
    ("c(x) :- e(x, y), (r(w) | (y > v)).\nans(x) :- c(x).", "v"),
])
def test_the_error_names_an_unbound_variable_of_a_disjunct(
    program, variable
):
    with pytest.raises(
        NeuroLangException,
        match=f"not safe range: the variable {variable} of a disjunct",
    ):
        _solve(program)


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("program", [
    "ans(x) :- r(x), (e(x, y) | (z == 'A')).",
    "ans(x) :- r(x), ((y == 'A') | (y == 'B')).",
    "ans(x) :- e(x, y), (r(x) | (w == y, w != 'C')).",
])
def test_an_equality_binds_the_variable_of_a_disjunct(engine, program):
    assert _solve(program, engine) == {(x,) for x in R}
