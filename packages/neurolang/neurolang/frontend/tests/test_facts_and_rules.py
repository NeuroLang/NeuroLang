"""
A program may give a predicate facts and rules, as
``u('z'). u(x) :- q(x).``. The expected probabilities are computed by
enumerating the possible worlds.
"""
import itertools
import warnings

import pytest

from nl_expr.exceptions import NeuroLangException
from ...frontend import NeurolangDL, NeurolangPDL
from ...regions import Region, SphericalVolume

Q = {("a",): 0.5, ("b",): 0.4}
LINKS = {("a", "b"): 0.5, ("b", "c"): 0.3, ("z", "c"): 0.2, ("c", "a"): 0.6}


def _engine(engine=NeurolangPDL):
    nl = engine()
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="r")
    nl.add_tuple_set([("c2", "c1"), ("c3", "c2"), ("c4", "c5")], name="sub")
    if engine is NeurolangPDL:
        nl.add_probabilistic_facts_from_tuples(
            [(p,) + t for t, p in Q.items()], name="q"
        )
        nl.add_probabilistic_facts_from_tuples(
            [(p,) + t for t, p in LINKS.items()], name="link"
        )
    return nl


def _solve(program, engine=NeurolangPDL):
    return {
        tuple(row)
        for row in _engine(engine).execute_datalog_program(program)
    }


def _probabilities(facts, holds):
    """The probability of each tuple of *holds*, over the worlds of *facts*."""
    probabilities = {}
    for chosen in itertools.product((False, True), repeat=len(facts)):
        weight = 1.0
        for p, present in zip(facts.values(), chosen):
            weight *= p if present else 1 - p
        for tuple_ in holds({f for f, c in zip(facts, chosen) if c}):
            probabilities[tuple_] = probabilities.get(tuple_, 0) + weight
    return probabilities


def _assert_probabilities(program, expected):
    result = {row[:-1]: row[-1] for row in _solve(program)}
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("program", [
    "under('c1').\nunder(c) :- sub(c, p), under(p).\nans(c) :- under(c).",
    "under(c) :- sub(c, p), under(p).\nunder('c1').\nans(c) :- under(c).",
])
def test_facts_seed_a_recursion_in_either_order(engine, program):
    assert _solve(program, engine) == {("c1",), ("c2",), ("c3",)}


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("query, rules, expected", [
    (
        "ans(n) :- AGGREGATE[](u(x) @ count(x)) = n",
        ("u(x) :- sub(x, y)",),
        {(3,)}
    ),
    (
        "ans(x) :- v(x)",
        ("v(x) :- u(x), ~w(x)", "u(x) :- sub(x, y)",
         "w(x) :- u(x), sub(y, x)"),
        {("c3",), ("c4",)}
    ),
    # a self recursion whose base is a rule
    (
        "ans(x) :- v(x)",
        ("v(x) :- under(x)", "under(c) :- sub(c, p), under(p)",
         "under(c) :- sub(c, 'c1')"),
        {("c2",), ("c3",)}
    ),
    # a mutual recursion
    (
        "ans(x) :- even(x)",
        ("even(x) :- sub(x, 'c1')", "even(x) :- sub(x, y), odd(y)",
         "odd(x) :- sub(x, y), even(y)"),
        {("c2",)}
    ),
])
def test_rules_in_any_order(engine, query, rules, expected):
    """The types of a rule are inferred from the predicates of its body,
    also those defined on a later line: without a warning that they are
    not defined."""
    nl = _engine(engine)
    for permutation in itertools.permutations(rules):
        with nl.scope, warnings.catch_warnings():
            warnings.simplefilter("error")
            result = nl.execute_datalog_program(
                "\n".join((query,) + permutation)
            )
        assert {tuple(row) for row in result} == expected


def test_rules_and_a_constraint_in_any_order():
    """The body of a constraint is typed after the rules it reads."""
    test_rules_in_any_order(
        NeurolangPDL, "ans(x) :- v(x)",
        ("u(x) :- sub(x, y)", "v(x) :- sub(y, x)", "v(x) :- sub(x, 'c1')",
         "(u(x), (x > 'c2')) -: v(x)"),
        {("c1",), ("c2",), ("c3",), ("c4",), ("c5",)}
    )


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
def test_the_first_rule_names_the_columns(engine):
    """The rules of a predicate keep their order, though the second does
    not wait on another rule."""
    nl = _engine(engine)
    with nl.scope:
        nl.execute_datalog_program(
            "u(x, y) :- sub(x, y)\n"
            "linked(x, y) :- u(x, y)\n"
            "linked(y, x) :- sub(y, x)"
        )
        assert nl.solve_all()["linked"].columns == ("x", "y")


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
def test_negation_of_a_predicate_with_facts_and_rules(engine):
    program = (
        "u('a').\nu(x) :- sub(x, y).\nans(x) :- r(x), ~u(x)."
    )

    assert _solve(program, engine) == {("b",), ("c",)}


def test_facts_beside_a_probabilistic_rule():
    _assert_probabilities(
        "u('z').\nu('a').\nu(x) :- q(x).\nans(x, PROB) :- u(x).",
        _probabilities(Q, lambda world: {("z",), ("a",)} | world),
    )


def test_facts_seed_a_probabilistic_recursion():
    def reached(world):
        nodes = {"a"}
        while True:
            more = {y for x, y in world if x in nodes} - nodes
            if not more:
                return {(n,) for n in nodes}
            nodes |= more

    _assert_probabilities(
        "u('a').\nu(y) :- u(x), link(x, y).\nans(x, PROB) :- u(x).",
        _probabilities(LINKS, reached),
    )


@pytest.mark.parametrize("program, message", [
    ("r(x) :- sub(x, y).", "`r` already has facts.*r_facts"),
    ("u('a').\n0.5::u('b').\nu(x) :- r(x).", "`u` already has facts"),
    ("0.5::u('b').\nu(x) :- r(x).", "`u` already has facts"),
    ("0.3^u('a').\n0.7^u('b').\nu(x) :- r(x).", "`u` already has facts"),
    ("u('a').\nu(x, y) :- sub(x, y).", "`u` is defined with different"),
    ("u(x) :- r(x).\nu(x, y) :- sub(x, y).", "1 and 2 argument"),
])
def test_refused_definitions_name_the_predicate(program, message):
    with pytest.raises(NeuroLangException, match=message):
        _solve(program)


@pytest.mark.parametrize("first, second, message", [
    ("u('a').", "u(x) :- r(x).", "`u` already has facts"),
    ("u(x) :- r(x).", "u('a').", "`u` is already defined by rules"),
])
def test_facts_and_rules_of_separate_programs_are_refused(
    first, second, message
):
    nl = _engine()
    nl.execute_datalog_program(first)

    with pytest.raises(NeuroLangException, match=message):
        nl.execute_datalog_program(second)


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
def test_a_fact_written_again_after_a_query_counts_once(engine):
    nl = engine()
    nl.add_tuple_set([(9,), (1,)], name="em")

    def solve(query):
        with nl.scope:
            return [tuple(row) for row in nl.execute_datalog_program(query)]

    assert solve("ans(sum(x)) :- em(x)") == [(10,)]
    nl.execute_datalog_program("em(9)")
    assert sorted(solve("ans(x) :- em(x)")) == [(1,), (9,)]
    assert solve("ans(sum(x)) :- em(x)") == [(10,)]
    nl.execute_datalog_program("em(2)\nem(2)")
    assert solve("ans(sum(x)) :- em(x)") == [(12,)]


def test_a_region_of_another_kind_written_after_a_query():
    nl = NeurolangPDL()
    nl.add_tuple_set([(SphericalVolume((0, 0, 0), 2),)], name="em")
    box = Region((0, 0, 0), (1, 1, 1))
    for _ in range(2):
        with nl.scope:
            nl.execute_datalog_program("ans(count(x)) :- em(x)")
        with nl.environment as e:
            e.em[box] = True
    with nl.scope:
        result = nl.execute_datalog_program("ans(count(x)) :- em(x)")
        assert [tuple(row) for row in result] == [(2,)]


def _em(nl):
    return {tuple(row) for row in nl.execute_datalog_program("ans(x) :- em(x)")}


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("define", [
    lambda nl: nl.add_tuple_set([(9,)], name="em"),
    lambda nl: nl.execute_datalog_program("em(9)"),
])
def test_the_facts_of_a_scope_go_with_it(engine, define):
    nl = engine()
    define(nl)
    with nl.scope:
        nl.execute_datalog_program("em(1)\nem(2)")
        with nl.scope:
            nl.execute_datalog_program("em(3)")
            assert _em(nl) == {(9,), (1,), (2,), (3,)}
            nl.execute_datalog_program("em(3)")
            assert len(nl.symbol_table["em"].value) == 4
        assert _em(nl) == {(9,), (1,), (2,)}
    assert _em(nl) == {(9,)}
    with pytest.raises(NeuroLangException):
        with nl.scope:
            nl.execute_datalog_program("em(1)")
            nl.execute_datalog_program("em(x) :- em(x)")
    assert _em(nl) == {(9,)}
    nl.execute_datalog_program("em(4)")
    assert _em(nl) == {(9,), (4,)}


def test_facts_of_a_scope_share_the_relation_of_the_enclosing_one():
    """It is copied once, the first fact, and its rows never."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(9,)], name="em")
    outer = nl.symbol_table["em"]
    with nl.scope:
        nl.execute_datalog_program("em(1)")
        inner = nl.symbol_table["em"]
        nl.execute_datalog_program("em(2)")
        assert nl.symbol_table["em"] is inner
        assert inner.type == outer.type
        assert inner.value.row_type == outer.value.row_type
    assert nl.symbol_table["em"] is outer


def test_probabilistic_facts_of_a_later_program():
    """They add to the only one of an earlier program; those of a relation
    are refused, as a single one is, and leave it as it was."""
    nl = _engine()
    with pytest.raises(NeuroLangException, match="from sets and from rules"):
        nl.execute_datalog_program("0.4::q('c')\n0.3::q('d')")
    nl.execute_datalog_program("0.5::k('a')")
    nl.execute_datalog_program("0.4::k('b')\n0.3::k('c')")
    for name, expected in (
        ("q", Q), ("k", {("a",): 0.5, ("b",): 0.4, ("c",): 0.3}),
    ):
        with nl.scope:
            result = nl.execute_datalog_program(f"ans(x, PROB) :- {name}(x)")
        assert {r[:-1]: r[-1] for r in result} == pytest.approx(expected)
