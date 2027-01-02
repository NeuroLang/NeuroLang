"""
A rule cannot use one name for both a predicate and a variable, as ``b`` in
``exists(b; b(b))``: it is confusing. A variable of a rule can be named like a
relation that the rule does not use. It cannot be named like a function, as
``count``. A constant of the session is no variable: a rule with its name in
the head and in the body gives a warning. The name of an ``exists`` used
outside of it is another variable, which a warning tells, with the body as
the engine reads it.
"""
import re
import warnings
from collections import defaultdict
from itertools import product

import pytest

from nl_core.datalog.horn_clauses import Fol2DatalogTranslationException
from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NeuroLangException,
    NeuroLangWarning,
)

from ...frontend import NeurolangDL, NeurolangPDL
from ..datalog.standard_syntax import parser as datalog_parser

RULE = "b(x) :- r(x).\n"


def _engine():
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",)], name="r")
    nl.add_probabilistic_facts_from_tuples([(0.5, "a")], name="q")
    nl.add_probabilistic_choice_from_tuples(
        [(0.3, "a"), (0.7, "b")], name="ch"
    )
    return nl


@pytest.mark.parametrize("program, name", [
    (RULE + "ans(x) :- r(x), exists(b; b(b)).", "b"),
    (RULE + "ans(x) :- r(x), b(b).", "b"),
    (RULE + "ans(b) :- b(b).", "b"),
    (RULE + "ans(count(b)) :- b(b).", "b"),
    (RULE + "ans(x) :- b(x), r(y), (y == b).", "b"),
    ("ans(x) :- r(x), ~exists(r; q(r)).", "r"),
    ("ans(p) :- PROB[q(q)] = p.", "q"),
    ("ans(ch, PROB) :- ch(ch).", "ch"),
    ("ans(x) :- r(x), PROB[q(x)] = r.", "r"),
    ("v(s) :- s(s).", "s"),
    ("v(y) :- r(y), r(t), t(y).", "t"),
    ("ans(x, PROB) :- i(x), ~pe(x, i).", "i"),
])
def test_a_rule_using_one_name_for_both_is_refused(program, name):
    nl = _engine()

    with pytest.raises(
        ForbiddenExpressionError, match=f"rename the variable {name}"
    ):
        nl.execute_datalog_program(program)


@pytest.mark.parametrize("program", [
    RULE + "ans(x) :- r(x), exists(b; r(b)).",
    RULE + "ans(b) :- r(b).",
    "ans(q) :- r(q).",
])
def test_a_name_of_a_predicate_of_another_rule_is_a_variable(program):
    nl = _engine()

    res = nl.execute_datalog_program(program)

    assert set(res) == {("a",), ("b",)}


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("program", [
    "ans(x, count) :- r(x, count).",
    "ans(x) :- r(x, count).",
    "ans(x) :- r(x, y), (y == count).",
    "ans(x) :- r(x, y), ~r(x, count).",
    "ans(x) :- r(x, y), exists(count; r(x, count)).",
    "ans(count(count)) :- r(x, count).",
    "q(x, count) :- r(x, count).",
    "q(x) :- r(x, count).\nans(x) :- q(x).",
    "(r(x, count) & r(x, y)) → q(x).",
    "q(x, c) :- AGGREGATE[x](r(x, count) @ max(count)) = c.",
])
def test_a_variable_named_like_a_function_is_refused(engine, program):
    nl = engine()
    nl.add_tuple_set([("a", 1)], name="r")

    with pytest.raises(
        ForbiddenExpressionError, match="rename the variable count"
    ):
        nl.execute_datalog_program(program)


@pytest.mark.parametrize("program", [
    "q(x, PROB) :- r(x, count).",
    "ans(x, p) :- PROB[r(x, count)] = p.",
    "ans(x, p) :- MARG[r(x, y) // r(x, count)] = p.",
    "ans(p) :- PROB[COUNT(count; q(count)) >= 2] = p.",
    "f(x) :: 0.5 :- r(x, count).",
    "ans(x, PROB) :- r(x, y) // r(x, count).",
    "ans(e) :- EXPECT[count; r(x, count)] = e.",
])
def test_refused_in_probabilistic_rules(program):
    nl = NeurolangPDL()
    nl.add_tuple_set([("a", 1)], name="r")
    nl.add_probabilistic_facts_from_tuples([(0.5, "a")], name="q")

    with pytest.raises(
        ForbiddenExpressionError, match="rename the variable count"
    ):
        nl.execute_datalog_program(program)


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("name", ["sum", "exp", "double", "mean"])
def test_a_registered_function_or_another_one_is_refused(engine, name):
    nl = engine()
    nl.add_symbol(lambda x: 2 * x, name="double")
    nl.add_tuple_set([("a", 1)], name="r")

    with pytest.raises(
        ForbiddenExpressionError, match=f"rename the variable {name}"
    ):
        nl.execute_datalog_program(f"ans(x, {name}) :- r(x, {name}).")


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("rule, name", [
    ("v(x) :- r(x, count).", "count"),
    ("v(s) :- s(s).", "s"),
])
def test_a_module_with_such_a_variable_is_refused(
    engine, rule, name, tmp_path
):
    nl = engine()
    nl.add_tuple_set([("a", 1)], name="r")
    module = tmp_path / "module.dl"
    module.write_text(rule)

    with pytest.raises(
        NeuroLangException,
        match=f"In the Datalog module .*rename the variable {name}",
    ):
        nl.execute_datalog_program(f'.import("{module}")')


def _constant_warnings(run, nl):
    """The warnings of *run* of names that are constants, not variables."""
    def successor(x: int) -> int:
        return x + 1

    nl.add_tuple_set([(1, 1), (1, 2), (2, 1)], name="d")
    nl.add_symbol(1, name="one")
    nl.add_symbol(successor)
    nl.add_symbol(len, name="total")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(nl)
    return [
        str(w.message) for w in caught if "not a variable" in str(w.message)
    ]


@pytest.mark.parametrize("engine, program, name, value, head", [
    *(
        (engine, program, "one", 1, head)
        for engine in (NeurolangDL, NeurolangPDL)
        for program, head in [
            ("ans(one, y) :- d(one, y)", "ans"),
            ("ans(one, count(y)) :- d(one, y)", "ans"),
            ("ans((one, y)) :- d(one, y)", "ans"),
            ("ans(one, y) :- d(one, y) | d(y, one)", "ans"),
            ("ans(one) :- d(x, y), (x == one)", "ans"),
            ("ans(one, n) :- AGGREGATE[one](d(one, y) @ count(y)) = n",
             "ans"),
            ("ans(one, n) :- d(z, n), AGGREGATE[](d(one, y) @ count(y)) = n",
             "ans"),
            ("ans[a](one) :- d(one, y)\nans[b](x) :- d(x, y)", "ans[a]"),
            ("e(3)\nh(one, y) :- d(one, y)", "h"),
            ("h(one, y) :- d(one, y)\nans(x) :- h(x, y)", "h"),
        ]
    ),
    (NeurolangPDL, "ans(one, PROB) :- d(one, y)", "one", 1, "ans"),
    (NeurolangPDL, "ans(one, PROB) :- d(one, y) // d(y, one)", "one", 1,
     "ans"),
    (NeurolangPDL, "ans(one, e) :- EXPECT[y; d(one, y)] = e", "one", 1,
     "ans"),
    (NeurolangPDL, "ans[a](one, e) :- d(one, y), EXPECT[z; d(y, z)] = e\n"
     "ans[b](x) :- d(x, y)", "one", 1, "ans[a]"),
    (NeurolangPDL, "h(one) :: .5 :- d(one, y)", "one", 1, "h"),
    (NeurolangPDL, "h(x) :: one / 2 :- d(x, one)", "one", 1, "h"),
    (NeurolangDL, "ans(x, sum(exp(one) + y)) :- d(x, y), d(one, y)", "one",
     1, "ans"),
    (NeurolangDL, "ans((x, exp(one))) :- d(x, one)", "one", 1, "ans"),
    (NeurolangDL, "ans(successor(one), y) :- d(one, y)", "one", 1, "ans"),
    (NeurolangDL, "ans(k, max(y)) :- d(k, y)\nk := 2", "k", 2, "ans"),
    (NeurolangDL, "ans(k) :- d(k, y)\nk := 'a' * 99", "k",
     "'aaaaaaaaaaaa...aaaaaaaaaaaaa'", "ans"),
])
def test_a_constant_in_a_head_and_its_body_gives_one_warning(
    engine, program, name, value, head
):
    assert _constant_warnings(
        lambda nl: nl.execute_datalog_program(program), engine()
    ) == [
        f"`{name}` is the constant {value} in the rule for {head}, not a "
        "variable: use another name for a variable."
    ]


def test_constants_of_one_rule_give_one_warning():
    def run(nl):
        nl.execute_datalog_program("k := 2\nans(one, k) :- d(one, k)")

    message, = _constant_warnings(run, NeurolangDL())
    assert message.startswith("`k` is the constant 2, `one` is the constant 1")


@pytest.mark.parametrize("program", [
    "ans(count(one)) :- d(x, one)",
    "ans(x, count(one)) :- d(x, one)",
    "ans(x, total(one)) :- d(x, one)",
    "ans(one, count(one)) :- d(x, one)",
    "ans(one, y) :- d(x, y)",
    "h(x) :: one :- d(x, y)",
    "h(x) :: max(one) :- d(x, one)",
    "ans(x) :- d(x, one)",
    "ans(one, x) :- d(x, y), exists(one; d(one, y))",
    "ans(n) :- AGGREGATE[](d(x, one) @ count(one)) = n",
    "ans(x) :- stored(x, y)",
    "ans(one, x, e) :- d(x, z), EXPECT[y; d(x, y)] = e",
    "ans(max(one)) :- d(one, z), EXPECT[y; d(z, y)] = e",
    "ans((x, count(one))) :- d(x, one)",
])
def test_no_warning_of_a_constant_that_is_not_in_both(program):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 1)], name="d")
    nl.execute_datalog_program("stored(one, y) :- d(one, y)")

    assert not _constant_warnings(
        lambda nl: nl.execute_datalog_program(program), nl
    )


def test_a_constant_in_a_rule_of_a_module_gives_one_warning(tmp_path):
    module = tmp_path / "module.dl"
    module.write_text("h(one, y) :- d(one, y)")

    def run(nl):
        for _ in range(2):
            nl.execute_datalog_program(f'.import("{module}")')

    message, = _constant_warnings(run, NeurolangDL())
    assert "in the rule for h," in message


def _undefined_names(program, nl):
    nl.add_tuple_set([(1, 1), (1, 2), (2, 1)], name="d")
    nl.add_symbol(1, name="one")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nl.execute_datalog_program(program)
    return [
        str(w.message) for w in caught if "has no value" in str(w.message)
    ]


@pytest.mark.parametrize("engine, program, equality", [
    *(
        (engine, program, equality)
        for engine in (NeurolangDL, NeurolangPDL)
        for program, equality in [
            ("ans(x) :- d(x, y), (x == ww)", "x = ww"),
            ("ans(x) :- d(x, y), ww == y", "ww = y"),
            ("ans(x) :- d(x, y), (ww == 2)", "ww = 2"),
            ("h(x) :- d(x, y), (x == ww)\nans(x) :- h(x)", "x = ww"),
            ("ans(x) :- d(x, y), (x == ww | y == 2)", "x = ww"),
            ("ans(x) :- d(x, y), (x == ww | y == ww)", "x = ww"),
        ]
    ),
    (NeurolangPDL, "h(x) :: .5 :- d(x, y), (x == ww)", "x = ww"),
    (NeurolangPDL, "(d(x, y), (x == ww)) -: h(x)\nans(x) :- h(x)",
     "x = ww"),
])
def test_an_undefined_name_in_an_equality_gives_one_warning(
    engine, program, equality
):
    assert _undefined_names(program, engine()) == [
        "ww has no value and is only in equalities of the rule, as "
        f"`{equality}`: it is a variable. "
        "If a value is meant, define it, or write a text in quotes."
    ]


def test_a_relation_in_an_equality_gives_one_warning():
    nl = NeurolangDL()
    nl.add_tuple_set([(1,)], name="q")
    message, = _undefined_names("ans(x) :- d(x, y), (x == q)", nl)
    assert message.startswith("q has no value")


@pytest.mark.parametrize("program", [
    "ans(z) :- d(x, y), (z == x)",
    "ans(x) :- d(x, y), (x == one)",
    "ww := 1\nans(x) :- d(x, y), (x == ww)",
    "ans(x) :- d(x, y), (x == ww)\nww := 1",
    "ans(x) :- d(x, y), (z == x), d(z, y)",
    "ans(x) :- d(x, y), exists(z; z == y)",
    "ans(x, w) :- d(x, y), (w == y + 1)",
    "ans(x) :- d(x, y), (w == y + 1), (w == x)",
])
def test_no_warning_of_the_names_of_other_equalities(program):
    assert not _undefined_names(program, NeurolangPDL())


def test_an_undefined_name_in_a_module_gives_one_warning(tmp_path):
    module = tmp_path / "module.dl"
    module.write_text("h(x) :- d(x, y), (x == ww)")
    message, = _undefined_names(f'.import("{module}")', NeurolangDL())
    assert "`x = ww`" in message


UNCERTAIN = {
    "q": {"a": 0.5, "c": 0.4},
    "q2": {"a": 0.3, "b": 0.6},
    "s": {"a": 0.2, "c": 0.7},
}
PAIRS = {("a", "c"): 0.3, ("c", "a"): 0.8, ("a", "a"): 0.5}


def _by_enumeration(answers):
    """The probability of each tuple ``answers`` gives in some world."""
    facts = [
        (name, value, p)
        for name, relation in UNCERTAIN.items()
        for value, p in relation.items()
    ] + [("e", pair, p) for pair, p in PAIRS.items()]
    probabilities = defaultdict(float)
    for world in product((False, True), repeat=len(facts)):
        db = defaultdict(set)
        weight = 1.0
        for holds, (name, value, p) in zip(world, facts):
            weight *= p if holds else 1 - p
            if holds:
                db[name].add(value)
        for answer in set(answers(db)):
            probabilities[answer] += weight
    return probabilities


def _only_q(db):
    return db["q"] - db["q2"]


def _not_e(db):
    return {
        (x, y) for x in db["q"] for y in db["q"] if (x, y) not in db["e"]
    }


def test_a_probability_named_like_its_predicate():
    """The predicate is in the rule of the ``PROB``, not in the query."""
    query = "(q) :- PROB[q('a')] = q.\n"
    assert set(_engine().execute_datalog_program("ans" + query)) == {(.5,)}
    answers = _engine().execute_datalog_program(
        f"ans[one]{query}ans[two]{query}"
    )
    assert set(answers["one"]) == set(answers["two"]) == {(.5,)}


@pytest.mark.parametrize("program, answers", [
    (
        "g(x) :- q(x), ~q2(x).\nans(p) :- PROB[g(q2)] = p.",
        lambda db: [()] if _only_q(db) else [],
    ),
    (
        "g(x) :- q(x), ~q2(x).\nans(p) :- PROB[g(q)] = p.",
        lambda db: [()] if _only_q(db) else [],
    ),
    (
        "g(x) :- q(x), ~q2(x), s(z).\nans(p) :- PROB[g(e), g(q)] = p.",
        lambda db: [()] if _only_q(db) and db["s"] else [],
    ),
    (
        "g(x, y) :- q(x), q(y), ~e(x, y).\n"
        "ans(q, h, PROB) :- g(h, q), s(h).",
        lambda db: [(y, x) for x, y in _not_e(db) if x in db["s"]],
    ),
    (
        "g(x) :- q2(x), q(x).\nans(s, p) :- PROB[g(q2), q(s)] = p.",
        lambda db: [(s,) for s in db["q"]] if db["q2"] & db["q"] else [],
    ),
    (
        "g(x, y) :- q(x), s(y), (y == x), ~q2(x).\n"
        "g(x, y) :- q2(x), s(y).\n"
        "ans(p) :- PROB[g(q2, q)] = p.",
        lambda db: [()]
        if (_only_q(db) & db["s"]) or (db["q2"] and db["s"]) else [],
    ),
    (
        "ans(p) :- PROB[exists(x; q(x)), q2(x)] = p.",
        lambda db: [()] if db["q"] and db["q2"] else [],
    ),
    (
        "ans(p) :- PROB[(q(x) | q2(x)), ~exists(x; s(x))] = p.",
        lambda db: [()] if (db["q"] | db["q2"]) and not db["s"] else [],
    ),
    (
        "g(x, y) :- q(x), e(y, y), s(x).\n"
        "g(x, y) :- e(z, x), s(y).\n"
        "ans(s, e, p) :- PROB[g(s, e)] = p.",
        lambda db: [
            (x, y)
            for x in db["q"] & db["s"]
            for v, y in db["e"] if v == y
        ] + [(x, y) for _, x in db["e"] for y in db["s"]],
    ),
])
def test_variables_named_like_relations_of_other_rules(program, answers):
    nl = NeurolangPDL()
    for name, relation in UNCERTAIN.items():
        nl.add_probabilistic_facts_from_tuples(
            [(p, value) for value, p in relation.items()], name=name
        )
    nl.add_probabilistic_facts_from_tuples(
        [(p, *pair) for pair, p in PAIRS.items()], name="e"
    )

    res = nl.execute_datalog_program(program)

    expected = _by_enumeration(answers)
    assert {tuple(row[:-1]) for row in res} == set(expected)
    for row in res:
        assert row[-1] == pytest.approx(expected[tuple(row[:-1])])


@pytest.mark.parametrize("program, event, known", [
    (
        "ans(p) :- PROB[exists(x; e(s, x)) // ch(s), q(x)] = p.",
        lambda db: any(x == db["ch"] for x, _ in db["e"]), lambda db: db["q"],
    ),
    (
        "ans(p) :- PROB[ch(s), q(x) // exists(x; e(s, x))] = p.",
        lambda db: db["q"] and any(x == db["ch"] for x, _ in db["e"]),
        lambda db: db["e"],
    ),
])
def test_a_variable_beside_an_exists_of_its_name_is_another_one(
    program, event, known
):
    choice = {"a": 0.3, "c": 0.7}
    nl = NeurolangPDL()
    nl.add_probabilistic_choice_from_tuples(
        [(p, value) for value, p in choice.items()], name="ch"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, value) for value, p in UNCERTAIN["q"].items()], name="q"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, *pair) for pair, p in PAIRS.items()], name="e"
    )

    res = nl.execute_datalog_program(program)

    facts = [("q", *fact) for fact in UNCERTAIN["q"].items()] + [
        ("e", *fact) for fact in PAIRS.items()
    ]
    both = condition = 0
    for chosen, weight in choice.items():
        for world in product((False, True), repeat=len(facts)):
            db = {"ch": chosen, "q": set(), "e": set()}
            probability = weight
            for holds, (name, value, p) in zip(world, facts):
                probability *= p if holds else 1 - p
                if holds:
                    db[name].add(value)
            if known(db):
                condition += probability
                both += probability * bool(event(db))
    assert list(res) == [(pytest.approx(both / condition),)]


WARNING = "The variable of an exists"


def _execute(program):
    """The answers of *program*, and the readings that its warnings show."""
    nl = _engine()
    nl.add_tuple_set([(1,), (2,), (3,)], name="n")
    nl.add_tuple_set([("a",), ("c",)], name="d")
    nl.add_tuple_set([("b",), ("c",)], name="d2")
    nl.add_tuple_set([("a", "b"), ("c", "a"), ("c", "c")], name="dd")
    nl.add_tuple_set([("a", 1)], name="w")
    for name, probabilities in UNCERTAIN.items():
        if name != "q":
            nl.add_probabilistic_facts_from_tuples(
                [(p, value) for value, p in probabilities.items()], name=name
            )
    nl.add_probabilistic_facts_from_tuples(
        [(p, *pair) for pair, p in PAIRS.items()], name="e"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = nl.execute_datalog_program(program)
    rows = sorted(
        tuple(round(v, 6) if isinstance(v, float) else v for v in row)
        for row in (() if res is None else res)
    )
    return rows, [
        w.message.reading for w in caught
        if getattr(w.message, "reading", None) is not None
    ]


@pytest.mark.parametrize("program, read_as", [
    (
        "ans(y) :- exists(x; d(x)), dd(x, y).",
        "exists(x1; d(x1)) ∧ dd(x, y)",
    ),
    (
        "ans(y) :- d(x), r(y), ~d2(x), exists(x; d(x)).",
        "d(x) ∧ r(y) ∧ ¬(d2(x)) ∧ exists(x1; d(x1))",
    ),
    (
        "ans(x) :- exists(x; d(x)), r(x).",
        "exists(x1; d(x1)) ∧ r(x)",
    ),
    (
        "ans(count(x)) :- r(x), exists(x; d(x)).",
        "r(x) ∧ exists(x1; d(x1))",
    ),
    (
        "ans(y) :- r(y), exists(x; dd(x, y), exists(x; d(x))).",
        "r(y) ∧ exists(x; dd(x, y) ∧ exists(x1; d(x1)))",
    ),
    (
        "ans(y) :- r(y), r(x), (d(x) | exists(x; d2(x))), dd(x, y).",
        "r(y) ∧ r(x) ∧ (d(x) ∨ exists(x1; d2(x1))) ∧ dd(x, y)",
    ),
    (
        "ans(p) :- PROB[exists(x; q(x)), r(x)] = p.",
        "PROB[exists(x1; q(x1)) ∧ r(x)] = p",
    ),
    (
        "ans(p) :- PROB[exists(x; q(x)) // r(x)] = p.",
        "PROB[exists(x1; q(x1)) // r(x)] = p",
    ),
    (
        "ans(p) :- PROB[q(x), q2(x) // exists(x; e(s, x))] = p.",
        "PROB[q(x) ∧ q2(x) // exists(x1; e(s, x1))] = p",
    ),
    (
        "ans(p, t) :- PROB[q(x)] = p, PROB[q2(x)] = t, exists(x; r(x)).",
        "PROB[q(x)] = p ∧ PROB[q2(x)] = t ∧ exists(x1; r(x1))",
    ),
    (
        "ans(PROB) :- q(x) // exists(x; q2(x)).",
        "q(x) // exists(x1; q2(x1))",
    ),
    (
        "ans(p) :- PROB[COUNT(y; e(y, x), exists(x; q(x))) >= 1] = p.",
        "PROB[COUNT(y; e(y, x) ∧ exists(x1; q(x1))) >= 1] = p",
    ),
    (
        "ans(t) :- EXPECT[z; n(z) // q(x), exists(x; q2(x))] = t.",
        "EXPECT[z; n(z) // q(x) ∧ exists(x1; q2(x1))] = t",
    ),
    (
        "PROB[h(y)] :- dd(y, x), exists(x; r(x)).\nans(y, p) :- h(y, p).",
        "dd(y, x) ∧ exists(x1; r(x1))",
    ),
    (
        "h(y) :: 0.5 :- dd(x, y), exists(x; r(x)).\nans(y, PROB) :- h(y).",
        "dd(x, y) ∧ exists(x1; r(x1))",
    ),
    (
        "ans(y, count(z)) :- dd(z, y), d(x), exists(x; r(x)).",
        "dd(z, y) ∧ d(x) ∧ exists(x1; r(x1))",
    ),
    (
        "ans(y, c) :- AGGREGATE[y](dd(z, y), d(x), exists(x; r(x)) @ "
        "count(z)) = c.",
        "AGGREGATE[y](dd(z, y) ∧ d(x) ∧ exists(x1; r(x1)) @ count(z)) = c",
    ),
    (
        "ans(y) :- r(y), d(x), PROB[q(y)] > 0.1, exists(x; d(x)).",
        "r(y) ∧ d(x) ∧ PROB[q(y)] = p1 ∧ p1 > 0.1 ∧ exists(x1; d(x1))",
    ),
    # an aggregate reads a value once per variable of its body
    (
        "ans(y, sum(v)) :- w(y, v), d(x), exists(x; r(x)).",
        "w(y, v) ∧ d(x) ∧ exists(x1; r(x1))",
    ),
    (
        "ans(y) :- r(y), ~dd(y, _), dd(y, x), exists(x; d(x)).",
        "r(y) ∧ ¬(dd(y, _)) ∧ dd(y, x) ∧ exists(x1; d(x1))",
    ),
    (
        "ans(y) :- r(y), y != 'a\\b', d(x), exists(x; d(x)).",
        "r(y) ∧ y != 'a\\b' ∧ d(x) ∧ exists(x1; d(x1))",
    ),
    (
        "ans(y) :- r(y), y != \"it's\", d(x), exists(x; d(x)).",
        "r(y) ∧ y != \"it's\" ∧ d(x) ∧ exists(x1; d(x1))",
    ),
    (
        "ans(y) :- <urn:x:y>(y), d(x), exists(x; d(x)).\n<urn:x:y>(x) :- "
        "r(x).",
        "<urn:x:y>(y) ∧ d(x) ∧ exists(x1; d(x1))",
    ),
    (
        "ans(y) :- <http://ex.org/a?b=c>(y), d(x), exists(x; "
        "d(x)).\n<http://ex.org/a?b=c>(x) :- r(x).",
        "<http://ex.org/a?b=c>(y) ∧ d(x) ∧ exists(x1; d(x1))",
    ),
    (
        "ans(y) :- `a.b`(y), d(x), exists(x; d(x)).\n`a.b`(x) :- r(x).",
        "`a.b`(y) ∧ d(x) ∧ exists(x1; d(x1))",
    ),
    (
        "ans[q](y) :- r(y), d(x), exists(x; d(x)).",
        "r(y) ∧ d(x) ∧ exists(x1; d(x1))",
    ),
    (
        "ans(n) :- AGGREGATE[](PROB[q(x)] > 0.1 @ count(x)) = n, "
        "exists(x; r(x)).",
        "AGGREGATE[](PROB[q(x)] = p1 ∧ p1 > 0.1 @ count(x)) = n ∧ "
        "exists(x1; r(x1))",
    ),
    (
        "ans(y, c) :- AGGREGATE[y]((dd(y, z) | dd(z, y)) @ count(z)) = c, "
        "d(x), exists(x; r(x)).",
        "AGGREGATE[y]((dd(y, z) ∨ dd(z, y)) @ count(z)) = c ∧ d(x) ∧ "
        "exists(x1; r(x1))",
    ),
    (
        "ans(y) :- my_ont:p(y), d(x), exists(x; d(x)).\nmy_ont:p(x) :- "
        "r(x).",
        "`my_ont:p`(y) ∧ d(x) ∧ exists(x1; d(x1))",
    ),
])
def test_a_name_of_an_exists_used_outside_of_it_warns(program, read_as):
    answers, [shown] = _execute(program)

    assert shown == read_as
    # the rule with the body shown is the program it is read as, and clear
    rule, *others = program.split("\n")
    rule = f"{rule.split(' :- ')[0]} :- {shown}."
    rewritten = "\n".join([rule] + others)
    again, readings = _execute(rewritten)
    assert not readings
    assert again == [
        pytest.approx(row) for row in answers
    ]


@pytest.mark.parametrize("program", [
    "ans(y) :- r(y), exists(x; d(x)), exists(x; d2(x)).",
    "ans(y) :- r(y), ~dd(y, _), exists(x; dd(y, x), ~d2(x)).",
    "ans(p) :- PROB[exists(x; q(x)), exists(x; r(x))] = p.",
    "h(x, p) :- PROB[r(x), exists(z; q(z))] = p.\nans(x, p) :- h(x, p).",
    "h(x, x) :- d(x).\nans(x, y) :- h(x, y).",
])
def test_names_of_exists_used_nowhere_else_do_not_warn(program):
    _, readings = _execute(program)

    assert not readings


def test_a_constraint_using_the_name_of_its_exists_outside_warns():
    program = "(q(x), exists(x; r(x))) -: s(y)."

    with pytest.warns(NeuroLangWarning, match=re.escape(
        "q(x) ∧ exists(x1; r(x1))"
    )):
        _engine().execute_datalog_program(program)


@pytest.mark.parametrize("declare", [
    lambda nl, e: nl.query(
        (e.y,),
        nl.symbols.r(e.y) & nl.symbols.d(e.x)
        & nl.exists(e.x, nl.symbols.d2(e.x)),
    ),
    lambda nl, e: e.h.__setitem__(
        e.y,
        nl.symbols.r(e.y) & nl.symbols.d(e.x)
        & nl.exists(e.x, nl.symbols.d2(e.x)),
    ),
])
def test_the_query_builder_warns_of_a_name_of_an_exists(declare):
    nl = _engine()
    nl.add_tuple_set([("a",), ("c",)], name="d")
    nl.add_tuple_set([("b",), ("c",)], name="d2")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with nl.scope as e:
            declare(nl, e)

    [message] = [
        str(w.message) for w in caught
        if str(w.message).startswith(WARNING)
    ]
    assert message.endswith("r(y) ∧ d(x) ∧ exists(x1; d2(x1))")


@pytest.mark.parametrize("declare", [
    lambda nl, e, body: nl.query((e.y, e.PROB[e.y]), body),
    lambda nl, e, body: e.h.__setitem__((e.y, e.PROB[e.y]), body),
])
def test_the_query_builder_warns_of_a_name_of_an_exists_beside_a_given(
    declare
):
    nl = _engine()
    nl.add_tuple_set([("a",), ("c",)], name="d")

    with pytest.warns(NeuroLangWarning, match=re.escape(
        "(exists(x1; r(x1)) ∧ q(y)) // d(x)"
    )):
        with nl.scope as e:
            declare(nl, e, (
                nl.exists(e.x, nl.symbols.r(e.x)) & nl.symbols.q(e.y)
            ) // nl.symbols.d(e.x))


def test_the_query_builder_warns_of_a_name_of_a_forall():
    nl = _engine()

    # the engine applies no constraint with a forall, and says so after
    with pytest.warns(NeuroLangWarning, match=re.escape(
        "r(x) ∧ ¬(exists(x1; ¬(q(x1))))"
    )):
        with pytest.raises(Fol2DatalogTranslationException):
            with nl.scope as e:
                nl.add_constraint(
                    nl.symbols.r(e.x) & nl.all(e.x, nl.symbols.q(e.x)),
                    nl.symbols.s(e.y),
                )


@pytest.mark.parametrize("show_ra", [False, True])
def test_each_of_several_queries_warns_once(show_ra):
    program = (
        "ans[a](y) :- r(y), d(x), exists(x; d2(x)).\n"
        "ans[b](y) :- r(y)."
    )
    nl = _engine()
    nl.add_tuple_set([("a",), ("c",)], name="d")
    nl.add_tuple_set([("b",), ("c",)], name="d2")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nl.execute_datalog_program(program, show_ra=show_ra)

    assert len([
        w for w in caught if str(w.message).startswith(WARNING)
    ]) == 1


def test_a_constraint_of_the_query_builder_warns_of_a_name_of_an_exists():
    nl = _engine()

    with pytest.warns(NeuroLangWarning, match=WARNING):
        with nl.scope as e:
            nl.add_constraint(
                nl.symbols.r(e.x) & nl.exists(e.x, nl.symbols.q(e.x)),
                nl.symbols.s(e.y),
            )


@pytest.mark.parametrize("program, read_as", [
    (
        "a(b, x) :- RESAMPLE[boot, 20](r(x)) = b, d(y), exists(y; d(y)).",
        "RESAMPLE[boot, 20](r(x)) = b ∧ d(y) ∧ exists(y1; d(y1))",
    ),
    (
        "ans(y) :- r(y), d(`a.b`), exists(`a.b`; d2(`a.b`)).",
        "r(y) ∧ d(`a.b`) ∧ exists(`a.b1`; d2(`a.b1`))",
    ),
])
def test_names_are_shown_as_the_parser_reads_them(program, read_as):
    with pytest.warns(NeuroLangWarning) as caught:
        datalog_parser(program)

    assert caught[0].message.reading == read_as


def test_the_warning_of_a_name_of_an_exists_can_be_an_error():
    nl = _engine()

    with warnings.catch_warnings():
        warnings.simplefilter("error", NeuroLangWarning)
        with pytest.raises(NeuroLangWarning) as error:
            nl.execute_datalog_program("ans(y) :- r(y), exists(y; r(y)).")

    assert error.value.reading == "r(y) ∧ exists(y1; r(y1))"


def test_a_program_parsed_for_autocompletion_does_not_warn():
    program = "ans(y) :- r(y), d(x), exists(x; d(x))."

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _engine().compute_datalog_program_for_autocompletion(program, program)

    assert not [w for w in caught if str(w.message).startswith(WARNING)]
