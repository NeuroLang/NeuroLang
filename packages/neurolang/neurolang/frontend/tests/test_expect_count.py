"""
``EXPECT[COUNT(x) | a(g, x, Y)] = n``, the expected number of distinct values
of ``x`` per group ``g``, the other variables ``Y`` of the event projected,
is ``EXPECT[1 | exists(Y; a(g, x, Y))] = n``. The values are those of the
enumeration of the possible worlds, on the lifted solvers alone and on the
default ones.
"""
import itertools
import re
from collections import defaultdict
from pathlib import Path

import pytest

from nl_core.probabilistic import dalvi_suciu_lift
from nl_expr.exceptions import NeuroLangException
from ...frontend import NeurolangPDL

# independent facts: name -> {tuple: probability}
FACTS = {
    "a": {
        ("g1", 1, "p"): 0.5, ("g1", 1, "q"): 0.4, ("g1", 2, "p"): 0.3,
        ("g2", 1, "p"): 0.6, ("g2", 3, "q"): 0.7,
    },
    "kn": {("r",): 0.5, ("s",): 0.4},
}
# a probabilistic choice of x
CHOICE = {1: 0.5, 2: 0.3, 3: 0.2}
OK = [(1,), (3,)]  # deterministic
LIFTED_ONLY = dict(
    probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
    probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
)
ENGINES = pytest.mark.parametrize(
    "lifted_only", [True, False], ids=["lifted", "default"]
)


def _engine(lifted_only):
    nl = NeurolangPDL(**(LIFTED_ONLY if lifted_only else {}))
    for name, tuples in FACTS.items():
        nl.add_probabilistic_facts_from_tuples(
            [(p,) + t for t, p in tuples.items()], name=name
        )
    nl.add_probabilistic_choice_from_tuples(
        [(p, x) for x, p in CHOICE.items()], name="c"
    )
    nl.add_tuple_set(OK, name="ok")
    return nl


def _solve(program, lifted_only):
    nl = _engine(lifted_only)
    nl.execute_datalog_program(program)
    df = nl.solve_all()["q"].as_pandas_dataframe()
    return {tuple(row)[:-1]: row[-1] for row in df.itertuples(index=False)}


def _expected_count(answers, knowing=None):
    """E[number of distinct x of each group g | knowing], by enumeration of
    the worlds; answers(chosen, present) are the (g, x) that hold."""
    facts = [(n, t) for n, ts in FACTS.items() for t in ts]
    total, p_known = defaultdict(float), 0.
    for chosen, p_chosen in CHOICE.items():
        for present in itertools.product((False, True), repeat=len(facts)):
            p = p_chosen
            for (n, t), here in zip(facts, present):
                p *= FACTS[n][t] if here else 1 - FACTS[n][t]
            world = {f for f, here in zip(facts, present) if here}
            if knowing is not None and not knowing(world):
                continue
            p_known += p
            for g in {g for g, _ in answers(chosen, world)}:
                total[(g,)] += p * len({
                    x for h, x in answers(chosen, world) if h == g
                })
    return {g: v / p_known for g, v in total.items() if v > 0}


def _a(world, position=1):
    return [(t[0], t[position]) for (n, t) in world if n == "a"]


def _assert_close(found, expected):
    assert found.keys() == expected.keys()
    for k, v in expected.items():
        assert found[k] == pytest.approx(v)


@ENGINES
def test_the_other_variables_of_the_event_are_projected(lifted_only):
    found = _solve("q(g, n) :- EXPECT[COUNT(x) | a(g, x, y)] = n", lifted_only)
    _assert_close(found, _expected_count(lambda c, w: _a(w)))
    # g1 holds x = 1 once, however many y: 1 - 0.5 * 0.6 = 0.7, and x = 2
    assert found[("g1",)] == pytest.approx(0.7 + 0.3)


@ENGINES
@pytest.mark.parametrize(
    "program, position",
    [
        ("q(g, n) :- EXPECT[COUNT(x) | a(g, x, y)] = n", 1),
        ("q(g, n) :- EXPECT[COUNT(x) | a(g, y, x)] = n", 2),
        ("q(g, n) :- EXPECT[COUNT(y) | a(g, x, y)] = n", 2),
    ],
)
def test_the_counted_variable_before_or_after_the_projected_one(
    lifted_only, program, position
):
    # position 2 holds the letters, whose a(g, x, y) are checked the same
    found = _solve(program, lifted_only)
    _assert_close(
        found, _expected_count(lambda c, w: _a(w, position))
    )


@ENGINES
def test_no_group_counts_all_the_values(lifted_only):
    found = _solve("q(n) :- EXPECT[COUNT(x) | a(g, x, y)] = n", lifted_only)
    assert found.keys() == {()}
    # the pairs (g, x), the groups g being projected
    facts = [(n, t) for n, ts in FACTS.items() for t in ts]
    expected = 0.
    for present in itertools.product((False, True), repeat=len(facts)):
        p = 1.
        for (n, t), here in zip(facts, present):
            p *= FACTS[n][t] if here else 1 - FACTS[n][t]
        world = {f for f, here in zip(facts, present) if here}
        expected += p * len({x for _, x in _a(world)})
    assert found[()] == pytest.approx(expected)


@ENGINES
def test_a_deterministic_atom_in_the_event(lifted_only):
    found = _solve(
        "q(g, n) :- EXPECT[COUNT(x) | a(g, x, y), ok(x)] = n", lifted_only
    )
    ok = {x for (x,) in OK}
    _assert_close(
        found,
        _expected_count(lambda c, w: [(g, x) for g, x in _a(w) if x in ok]),
    )


@ENGINES
def test_a_choice_in_the_event(lifted_only):
    found = _solve(
        "q(g, n) :- EXPECT[COUNT(x) | c(x), a(g, x, y)] = n", lifted_only
    )
    _assert_close(
        found,
        _expected_count(
            lambda c, w: [(g, x) for g, x in _a(w) if x == c]
        ),
    )


@ENGINES
def test_conditioning_is_that_of_expect(lifted_only):
    found = _solve(
        "q(g, n) :- EXPECT[COUNT(x) | a(g, x, y) // kn(t)] = n", lifted_only
    )
    _assert_close(
        found,
        _expected_count(
            lambda c, w: _a(w), knowing=lambda w: ("kn", ("r",)) in w
            or ("kn", ("s",)) in w
        ),
    )


@ENGINES
def test_a_group_bound_outside_the_event(lifted_only):
    nl = _engine(lifted_only)
    nl.add_tuple_set([("g2",)], name="groups")
    nl.execute_datalog_program(
        "q(g, n) :- groups(g), EXPECT[COUNT(x) | a(g, x, y)] = n"
    )
    df = nl.solve_all()["q"].as_pandas_dataframe()
    expected = _expected_count(lambda c, w: _a(w))
    assert [tuple(r) for r in df.itertuples(index=False)] == [
        ("g2", pytest.approx(expected[("g2",)]))
    ]


@ENGINES
@pytest.mark.parametrize(
    "count, exists",
    [
        ("EXPECT[COUNT(x) | a(g, x, y)]", "EXPECT[1 | exists(y; a(g, x, y))]"),
        (
            "EXPECT[COUNT(x) | a(g, x, y), ok(x)]",
            "EXPECT[1 | exists(y; a(g, x, y), ok(x))]",
        ),
        (
            "EXPECT[COUNT(x) | c(x), a(g, x, y)]",
            "EXPECT[1 | exists(y; c(x), a(g, x, y))]",
        ),
        (
            "EXPECT[COUNT(x) | a(g, x, y) // kn(t)]",
            "EXPECT[1 | exists(y; a(g, x, y)) // kn(t)]",
        ),
    ],
)
def test_it_is_the_expectation_of_one_over_the_projected_event(
    lifted_only, count, exists
):
    _assert_close(
        _solve(f"q(g, n) :- {count} = n", lifted_only),
        _solve(f"q(g, n) :- {exists} = n", lifted_only),
    )


def test_the_pairs_differ_from_the_distinct_values():
    pairs = _solve("q(g, n) :- EXPECT[1 | a(g, x, y)] = n", True)
    distinct = _solve("q(g, n) :- EXPECT[COUNT(x) | a(g, x, y)] = n", True)
    assert pairs[("g1",)] == pytest.approx(0.5 + 0.4 + 0.3)
    assert distinct[("g1",)] == pytest.approx(0.7 + 0.3)


@pytest.mark.parametrize(
    "program, message",
    [
        (
            "q(x, n) :- EXPECT[COUNT(x) | a(g, x, y)] = n",
            "does not occur elsewhere in the rule",
        ),
        (
            "q(g, n) :- EXPECT[COUNT(z) | a(g, x, y)] = n",
            "does not occur elsewhere in the rule",
        ),
        (
            "q(g, n) :- EXPECT[COUNT(x) | a(g, x, y) // kn(y)] = n",
            "are projected or counted by the event",
        ),
        (
            "q(g, n) :- EXPECT_NORM[COUNT(x) | a(g, x, y)] = n",
            "EXPECT_NORM\\[COUNT",
        ),
    ],
)
def test_the_refusals(program, message):
    nl = _engine(True)
    with pytest.raises(NeuroLangException, match=message):
        nl.execute_datalog_program(program)


def test_several_counted_variables_are_not_parsed():
    with pytest.raises(NeuroLangException):
        _engine(True).execute_datalog_program(
            "q(g, n) :- EXPECT[COUNT(x, y) | a(g, x, y)] = n"
        )


def test_the_tutorial_example_counts_studies_not_pairs():
    text = (
        Path(__file__).resolve().parents[5] / "doc" / "tutorial_datalog.rst"
    )
    if not text.exists():
        pytest.skip("needs the documentation")
    # the block of the example: the pairs, then the distinct studies
    programs = re.findall(
        r"^    (ans\(n\) :- EXPECT\[1 \|.*)\n    (ans\(n\) :- EXPECT\[COUNT\(s\).*)$",
        text.read_text(), re.M,
    )
    assert len(programs) == 1
    programs = programs[0]
    values = []
    for program in programs:
        nl = NeurolangPDL(**LIFTED_ONLY)
        nl.add_probabilistic_choice_from_tuples(
            [(0.5, "s1"), (0.5, "s2")], name="selected_study"
        )
        nl.add_tuple_set(
            [("s1", "t1"), ("s1", "t2"), ("s2", "t1")], name="mentions"
        )
        values.append(next(iter(nl.execute_datalog_program(program)))[-1])
    assert values == [pytest.approx(1.5), pytest.approx(1.0)]
