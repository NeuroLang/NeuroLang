"""Programs with constraints ``-:`` drawn at random, and their answers,
computed apart from the engine by a script that is not kept here: the rows
without an unnamed value of the chase of ``FACTS`` with the constraints.  A
probability sums those of the possible worlds of ``PROBABLE``.  No W3C case of
``test_w3c_owl_tests.py`` has two positive atoms of a predicate."""

import warnings

import pytest
from nl_core.probabilistic.weighted_model_counting import solve_succ_query
from nl_expr.config import config
from nl_expr.exceptions import PredicateArityError

from ...frontend import NeurolangPDL

FACTS = {
    "a": [(1,), (2,)],
    "b": [(2,), (3,)],
    "c": [(3,)],
    "r": [(3, 1), (4, 4)],
    "s": [(1, 2), (4, 3)],
    "t": [(3, 3, 1), (4, 2, 2)],
}
PROBABLE = {"p": [(0.5, 1), (0.4, 3)]}


def _answer(program, **solvers):
    nl = NeurolangPDL(**solvers)
    for name, rows in FACTS.items():
        nl.add_tuple_set(rows, name=name)
    for name, rows in PROBABLE.items():
        nl.add_probabilistic_facts_from_tuples(rows, name=name)
    return {tuple(row) for row in nl.execute_datalog_program(program)}


@pytest.mark.parametrize("program, expected", [
    # one atom can be rewritten, another of the same predicate cannot
    ("(a(x), b(y)) -: r(v, x)\n"
     "(r(y, x)) -: t(x, v, v)\n"
     "ans(y) :- t(2, w, w), r(y, 1), ~s(y, y)",
     {(3,)}),
    # a constraint on the values of its own predicate makes a chain of them
    ("(r(x, y)) -: r(y, v)\n"
     "(a(x)) -: r(x, v)\n"
     "ans(u) :- r(u, y), r(y, w)",
     {(1,), (2,), (3,), (4,)}),
    ("(a(x), c(y)) -: r(x, v)\n"
     "ans(u) :- r(y, u), r(1, x)",
     {(1,), (4,)}),
    ("(r(x, y)) -: t(v, y, y)\n"
     "ans(x) :- t(x, w, u), t(y, u, u)",
     {(3,), (4,)}),
    # applied to two atoms at once, as with one r(u, x) is still of the query
    ("(r(x, y), b(v)) -: r(y, x)\n"
     "(a(y)) -: r(y, v)\n"
     "ans(x) :- r(u, x), r(w, x), a(x)",
     {(1,), (2,)}),
    ("(a(y)) -: s(2, v)\n"
     "ans(x) :- s(1, x), s(x, y), ~r(x, x)",
     {(2,)}),
    ("(s(x, y)) -: r(x, v)\n"
     "ans(w, count(x)) :- r(w, u), r(x, x)",
     {(1, 1), (3, 1), (4, 1)}),
    ("(a(y)) -: r(y, v)\n"
     "(c(x)) -: r(x, x)\n"
     "ans(x, count(y)) :- r(y, x), r(x, u)",
     {(1, 1), (3, 1), (4, 1)}),
    ("(a(y)) -: s(v, y)\n"
     "ans(x, y) :- s(w, y), s(x, u)",
     {(1, 1), (1, 2), (1, 3), (4, 1), (4, 2), (4, 3)}),
    ("(a(x)) -: r(x, v)\n"
     "ans(u) :- r(w, y), r(u, w), ~a(u)",
     {(3,), (4,)}),
    ("(a(x)) -: r(1, v)\n"
     "ans(u) :- r(y, y), r(u, x)",
     {(1,), (3,), (4,)}),
    # every atom can be rewritten
    ("(b(x), a(x)) -: r(v, x)\n"
     "ans(w) :- r(y, w), ~c(w)",
     {(1,), (2,), (4,)}),
    ("(a(y)) -: r(v, y)\n"
     "ans(u, count(x)) :- b(u), r(y, x)",
     {(2, 3), (3, 3)}),
    ("(r(x, y)) -: s(x, v)\n"
     "(a(x)) -: r(x, v)\n"
     "ans(w) :- s(w, u)",
     {(1,), (2,), (3,), (4,)}),
    ("(a(x)) -: t(v, 2, v)\n"
     "ans(x) :- t(u, x, u)",
     {(2,)}),
    ("(a(x), c(y)) -: s(v, x)\n"
     "ans(w) :- s(y, w)",
     {(1,), (2,), (3,)}),
    # no unnamed value: the constraints are only chased
    ("(a(y)) -: r(y, y)\n"
     "(r(x, x), b(y)) -: s(y, x)\n"
     "ans(x, count(u)) :- b(u), s(u, x)",
     {(1, 2), (2, 2), (4, 2)}),
    ("(b(x)) -: r(x, x)\n"
     "(r(x, y)) -: s(y, y)\n"
     "ans(y, x) :- s(y, x), s(x, 2), ~s(x, y)",
     {(1, 2)}),
    ("(a(y)) -: s(y, y)\n"
     "ans(x, count(y)) :- s(4, x), s(y, y)",
     {(3, 2)}),
    ("(a(x), b(x)) -: r(2, x)\n"
     "ans(x) :- r(x, x)",
     {(2,), (4,)}),
    ("(a(x), b(y)) -: s(x, x)\n"
     "ans(y) :- s(y, y)",
     {(1,), (2,)}),
    ("(a(x)) -: r(1, x)\n"
     "ans(y) :- r(1, y), ~b(y)",
     {(1,)}),
    ("(a(x)) -: r(x, x)\n"
     "ans(u) :- b(u), ~r(u, u)",
     {(3,)}),
    ("(a(x)) -: r(x, 3)\n"
     "ans(u) :- r(2, y), r(y, u)",
     {(1,)}),
    ("(a(x)) -: s(x, 1)\n"
     "ans(x) :- s(u, x), s(u, u)",
     {(1,), (2,)}),
    ("(a(x)) -: s(x, x)\n"
     "ans(y) :- s(1, x), s(x, y)",
     {(1,), (2,)}),
    ("(a(x)) -: r(x, x)\n"
     "ans(u, count(x)) :- r(u, x)",
     {(1, 1), (2, 1), (3, 1), (4, 1)}),
    ("(a(x)) -: s(v, x)\n"
     "ans(y) :- s(w, u), s(w, y), s(y, x)",
     {(1,)}),
    # two atoms of a value, beside another one of their predicate
    ("(a(x)) -: r(x, v)\n"
     "ans(x, u) :- r(x, y), r(u, y), r(w, 4)",
     {(1, 1), (2, 2), (3, 3), (4, 4)}),
    # an atom that the query does not need
    ("(a(x)) -: k(x, v)\n"
     "(k(x, y)) -: m(y)\n"
     "ans(y) :- c(y), m(x), m(u)",
     {(3,)}),
    ("(a(x)) -: k(x, v)\n"
     "(k(x, y)) -: m(y)\n"
     "ans(y) :- c(y), m(u), m(v), m(w), m(x), m(z)",
     {(3,)}),
    # an atom that a rewriting does not need
    ("(a(x)) -: k(x, v)\n"
     "(k(x, y)) -: m(y)\n"
     "(m(x)) -: n(x)\n"
     "ans(y) :- c(y), m(x), n(u)",
     {(3,)}),
    ("(b(x)) -: r(x, v)\n"
     "(r(x, y)) -: k(x, y)\n"
     "ans(x) :- k(x, y), r(x, u)",
     {(2,), (3,), (4,)}),
    # a step that only turns an atom round
    ("(b(x)) -: r(x, v)\n"
     "(r(x, y)) -: r(y, x)\n"
     "ans(x) :- r(y, x), r(z, x), x < 3",
     {(1,), (2,)}),
    # like atoms, each of them with a condition
    ("(a(x)) -: m(x)\n"
     "ans(y) :- c(y), m(x), m(u), x < 2, ~b(u)",
     {(3,)}),
    # a constraint that gives a value twice replaces several atoms at once
    ("(a(x)) -: t(x, x, v)\n"
     "ans(x) :- t(x, y, u), t(y, x, w)",
     {(1,), (2,), (3,)}),
    ("(a(x)) -: t(x, x, v)\n"
     "ans(x) :- t(x, y, u1), t(y, z, u2), t(z, w, u3), t(w, x, u4)",
     {(1,), (2,), (3,)}),
    ("(a(x)) -: t(x, x, v)\n"
     "ans(x) :- t(x, y, u1), t(y, z, u2), t(z, w, u3), t(w, x, u4), b(x)",
     {(2,), (3,)}),
    ("(a(x)) -: t(x, x, v)\n"
     "ans(x) :- t(w, x, u), t(y, z, v1), t(y, w, v2), t(z, y, v3)",
     {(1,), (2,), (3,)}),
    # a body of several atoms holds of an unnamed value
    ("(a(x)) -: k(v, x)\n"
     "(k(y, x), a(x)) -: m(y)\n"
     "ans(u) :- m(y), a(u)",
     {(1,), (2,)}),
    # one of them has no rows
    ("(k(y, x), c(y)) -: r(y, v)\n"
     "ans(x) :- r(x, y)",
     {(3,), (4,)}),
    # no constraint introduces a value: none is read in the rewritings
    ("(s(y, x), a(x)) -: r(y, x)\n"
     "(r(x, y)) -: n(x)\n"
     "(n(y)) -: a(y)\n"
     "ans(x) :- n(x), n(u)",
     {(1,), (3,), (4,)}),
])
def test_constraints_against_the_chase(program, expected):
    assert _answer(program) == expected


def test_a_loop_through_the_parts_of_a_constraint_ends(monkeypatch):
    """``a(y) → m(y) → b(y) → s(y, w), a(w)``, with ``b`` the body of the
    first constraint, is left to the chase, as a loop of one constraint."""
    monkeypatch.setitem(config["ONTOLOGIES"], "max_rewritings", "20")
    with warnings.catch_warnings(action="error"):
        assert _answer(
            "(c(x)) -: s(x, v)\n(s(x, y), a(y)) -: m(x)\n(m(x)) -: a(x)\n"
            "ans(x) :- s(x, y), a(y)"
        ) == {(1,)}


def test_a_loop_with_a_constant_is_rewritten():
    """``k(x, 1)`` has no variable that a rewriting step renews."""
    assert _answer(
        "(a(x)) -: m(x, v)\n(m(x, v)) -: r(v, x)\n(m(x, v)) -: k(v, 1)\n"
        "(k(x, 1), r(x, y)) -: c(x)\n(c(x)) -: k(x, 1)\n"
        "ans(x) :- m(x, v), c(v)"
    ) == {(1,), (2,)}


@pytest.mark.parametrize("program, expected", [
    ("(b(x)) -: r(v, 3)\n"
     "ans(w, PROB) :- r(u, u), r(x, w), r(3, y), p(w)",
     {(1,): 0.5, (3,): 0.4}),
    ("(c(x), r(x, y)) -: s(v, 1)\n"
     "ans(x, PROB) :- s(u, x), s(x, y), p(x)",
     {(1,): 0.5}),
    ("(a(x)) -: r(x, v)\n"
     "ans(x, y, PROB) :- r(x, y), r(y, u), p(y)",
     {(3, 1): 0.5}),
    ("(r(y, x)) -: s(x, y)\n"
     "(a(y)) -: r(1, y)\n"
     "ans(y, PROB) :- s(y, y), p(y)",
     {(1,): 0.5}),
    ("(s(y, x)) -: r(x, y)\n"
     "ans(y, PROB) :- r(2, y), p(y)",
     {(1,): 0.5}),
    ("(c(x)) -: r(3, x)\n"
     "ans(u, PROB) :- r(u, x), p(x)",
     {(3,): 0.7}),
])
def test_probabilities_with_constraints_against_the_chase(program, expected):
    answer = {row[:-1]: row[-1] for row in _answer(program)}
    assert answer == pytest.approx(expected)


def test_the_solver_gets_no_rule_contained_in_another():
    rules = []

    def solver(query, program, **kwargs):
        rules.extend(
            rule for union in program.intensional_database().values()
            for rule in union.formulas
        )
        return solve_succ_query(query, program, **kwargs)

    assert _answer(
        "(a(y)) -: t(y, 2, y)\n"
        "(c(y), b(y)) -: t(y, v, y)\n"
        "ans(y, PROB) :- t(z1, x, z2), t(x, z3, z4), t(y, z5, y), "
        "t(z6, z7, x), p(y)",
        probabilistic_solvers=(solver,), probabilistic_marg_solvers=(None,),
    ) == {(1, 0.5), (3, 0.4)}
    assert len(rules) == 5  # 4 of the rewritings and the query


def test_a_rule_of_the_program_contained_in_a_rewriting_is_checked():
    with pytest.raises(PredicateArityError):
        _answer(
            "(a(x)) -: r(x, v, w)\n"
            "ans(x, PROB) :- a(x), r(x, y, z), p(x)"
        )
