"""
``COUNT(x)`` of an event that shares a projected variable with what is known,
as the chosen ``s`` of ``PROB[COUNT(x; a(s, x)) >= 2 // chosen(s), c(s)]``,
counts the x of an s that both hold of, knowing that such an s is known:
compared with the enumeration of the possible worlds.
"""
from itertools import product

import pytest

from nl_core.probabilistic import dalvi_suciu_lift
from nl_expr.exceptions import NeuroLangFrontendException
from ...frontend import NeurolangPDL

CHOSEN = {"s1": 0.5, "s2": 0.3, "s3": 0.2}
WITH_C = {"s1", "s2"}
A = {
    ("s1", 1): 0.7, ("s1", 2): 0.4, ("s2", 1): 0.2, ("s2", 2): 0.9,
    ("s2", 3): 0.5, ("s3", 1): 0.6,
}
K = {"s1": 0.3, "s2": 0.8}


@pytest.fixture(params=[True, False], ids=["lifted", "default"])
def solve(request):
    def solve(program):
        nl = NeurolangPDL(**(dict(
            probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
            probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
        ) if request.param else {}))
        nl.add_probabilistic_choice_from_tuples(
            [(p, s) for s, p in CHOSEN.items()], name="chosen"
        )
        nl.add_probabilistic_facts_from_tuples(
            [(p, *t) for t, p in A.items()], name="a"
        )
        nl.add_probabilistic_facts_from_tuples(
            [(p, s) for s, p in K.items()], name="k"
        )
        nl.add_tuple_set([(s,) for s in WITH_C], name="c")
        return {
            tuple(row[:-1]): row[-1]
            for row in nl.execute_datalog_program(program)
        }
    solve.lifted = request.param
    return solve


def enumerate_worlds(value, known):
    """E[value | some s is known], *known* the s known in a world and *value*
    a function of the number of x that a gives them."""
    total = given = 0.
    facts = [*A.items(), *K.items()]
    for s, world in product(CHOSEN, product((0, 1), repeat=len(facts))):
        p, true = CHOSEN[s], set()
        for (t, q), holds in zip(facts, world):
            p *= q if holds else 1 - q
            true |= {t} if holds else set()
        known_s = known(s, true)
        if known_s:
            given += p
            total += p * value(len({
                t[1] for t in true if isinstance(t, tuple) and t[0] in known_s
            }))
    return total / given


KNOWN = {
    "chosen(s), c(s)": lambda s, true: {s} & WITH_C,
    "chosen(s), k(s)": lambda s, true: {s} & true,
    "k(s)": lambda s, true: set(K) & true,
}


@pytest.mark.parametrize("known", KNOWN)
@pytest.mark.parametrize("count, holds", [
    (">= 1", lambda n: n >= 1), (">= 2", lambda n: n >= 2),
    ("== 1", lambda n: n == 1), ("< 2", lambda n: n < 2),
    ("== 0", lambda n: n == 0),
])
def test_probability_of_a_count(solve, count, holds, known):
    if solve.lifted and known == "k(s)" and count in (">= 2", "== 1", "< 2"):
        pytest.skip("not liftable: several s may be known at once")
    found = solve(f"ans(p) :- PROB[COUNT(x; a(s, x)) {count} // {known}] = p")
    assert found[()] == pytest.approx(enumerate_worlds(holds, KNOWN[known]))


@pytest.mark.parametrize("known", KNOWN)
def test_expected_count(solve, known):
    found = solve(f"ans(n) :- EXPECT[COUNT(x; a(s, x)) // {known}] = n")
    assert found[()] == pytest.approx(enumerate_worlds(float, KNOWN[known]))


def test_it_is_the_form_that_names_what_is_known_apart(solve):
    shared = "a(s, x)", "chosen(s), c(s)"
    apart = "a(s, x), chosen(s), c(s)", "chosen(t), c(t)"
    for statistic in (
        "PROB[COUNT(x; {}) >= 2 // {}]", "EXPECT[COUNT(x; {}) // {}]"
    ):
        first, second = (
            solve(f"ans(p) :- {statistic.format(*e)} = p")
            for e in (shared, apart)
        )
        assert first == pytest.approx(second)


def test_a_group_shared_with_what_is_known(solve):
    """An s of the answers stays a group: each s knows its own."""
    found = solve("ans(s, n) :- EXPECT[COUNT(x; a(s, x)) // k(s)] = n")
    assert found == pytest.approx({
        (s,): sum(p for (t, _), p in A.items() if t == s) for s in K
    })


@pytest.mark.parametrize("program", [
    "ans(p) :- PROB[COUNT(x; a(s, x)) >= 2 // a(t, x)] = p",
    "ans(p) :- PROB[COUNT(x; k(s)) >= 1 // a(s, x)] = p",
    "ans(n) :- EXPECT[COUNT(x; k(s)) // a(s, x)] = n",
])
def test_what_is_known_cannot_hold_the_counted_variable(solve, program):
    with pytest.raises(NeuroLangFrontendException, match="counted"):
        solve(program)


def test_a_variable_only_known_is_renamed(solve):
    """Knowing some a(s, y), the count of a(s, x) is at least one."""
    found = solve("ans(p) :- PROB[COUNT(x; a(s, x)) == 0 // a(s, y)] = p")
    assert found.get((), 0.) == pytest.approx(0., abs=1e-9)
