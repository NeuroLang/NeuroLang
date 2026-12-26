"""
A rule cannot use one name for both a predicate and a variable, as ``b`` in
``exists(b; b(b))``: it is confusing. A variable of a rule can be named like a relation that the rule
does not use, or like a function, as ``count``.
"""
from collections import defaultdict
from itertools import product

import pytest

from nl_expr.exceptions import ForbiddenExpressionError

from ...frontend import NeurolangDL, NeurolangPDL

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
@pytest.mark.parametrize("name", ["count", "sum", "max", "exp"])
@pytest.mark.parametrize("program, expected", [
    ("ans(x, {v}) :- r(x, {v}).", {("a", 1), ("b", 2)}),
    ("ans(x) :- r(x, {v}).", {("a",), ("b",)}),
    ("ans(x, y) :- r(x, {v}), (y == {v} + 1).", {("a", 2), ("b", 3)}),
    ("ans(x) :- r(x, {v}), ~({v} == 1).", {("b",)}),
    ("ans(x, y) :- r(x, y), exists({v}; r(x, {v})).", {("a", 1), ("b", 2)}),
    ("ans(count({v})) :- r(x, {v}).", {(2,)}),
    ("ans({v}, count(x)) :- r(x, {v}).", {(1, 1), (2, 1)}),
])
def test_a_variable_is_not_the_function_of_its_name(
    engine, name, program, expected
):
    nl = engine()
    nl.add_tuple_set([("a", 1), ("b", 2)], name="r")

    res = nl.execute_datalog_program(program.replace("{v}", name))

    assert set(map(tuple, res)) == expected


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
        "g(x, y) :- q(x), e(y, y), s(x).\n"
        "g(x, y) :- e(z, x), s(y).\n"
        "ans(s, e, p) :- PROB[g(s, e)] = p.",
        lambda db: [
            (x, y)
            for x in db["q"] & db["s"]
            for v, y in db["e"] if v == y
        ] + [(x, y) for _, x in db["e"] for y in db["s"]],
    ),
    (
        "ans(count, PROB) :- q(sum), e(sum, count), ~s(count).",
        lambda db: [
            (y,) for x, y in db["e"] if x in db["q"] and y not in db["s"]
        ],
    ),
    (
        "ans(p) :- PROB[COUNT(max; q(max)) >= 2] = p.",
        lambda db: [()] if len(db["q"]) >= 2 else [],
    ),
])
def test_variables_named_like_relations_or_functions(program, answers):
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
