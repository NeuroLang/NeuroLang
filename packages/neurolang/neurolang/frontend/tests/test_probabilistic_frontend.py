import itertools
import math
import re
import subprocess
import sys
import textwrap
import warnings
from functools import partial
from typing import AbstractSet, Callable, Tuple
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NegativeFormulaNotNamedRelationException,
    NegativeFormulaNotSafeRangeException,
    NeuroLangException,
    NeuroLangWarning,
    NonLiftableException,
    UnboundVariablesError,
    UnsupportedProgramError,
    UnsupportedQueryError,
    WrongArgumentsInPredicateError,
)
from nl_expr import type_system
from nl_expr.expression_walker import add_match
from nl_expr.expressions import Symbol
from nl_expr.logic import Conjunction, Disjunction, Union
from nl_core.datalog.horn_clauses import Fol2DatalogTranslationException
from nl_core.probabilistic import (
    dalvi_suciu_lift,
    small_dichotomy_theorem_based_solver,
    weighted_model_counting,
)
from nl_core.probabilistic.exceptions import (
    DistributionDoesNotSumToOneError,
    ForbiddenConditionalQueryNonConjunctive,
    MalformedProbabilisticTupleError,
    RepeatedTuplesInProbabilisticRelationError,
    UnsupportedSolverError,
)
from nl_core.probabilistic.ground_circuit import Evaluate, Fact
from ...regions import ExplicitVBR, SphericalVolume
from nl_core.utils.relational_algebra_set import (
    NamedRelationalAlgebraFrozenSet,
    RelationalAlgebraFrozenSet,
)
from ..deterministic_frontend import NeurolangDL
from ..probabilistic_frontend import NeurolangPDL


def assert_almost_equal(set_a, set_b):
    for tupl_a in set_a:
        assert any(
            all(
                np.isclose(term_a, term_b)
                if isinstance(term_a, (float, np.float32, np.float64))
                else term_a == term_b
                for term_a, term_b in zip(tupl_a, tupl_b)
            )
            for tupl_b in set_b
        )


def test_add_uniform_probabilistic_choice_set():
    nl = NeurolangPDL()

    prob = [(a,) for a in range(10)]
    prob_set = nl.add_uniform_probabilistic_choice_over_set(prob, "prob")
    res = nl[prob_set]

    assert prob_set.type == AbstractSet[Tuple[float, int]]
    assert res.type == AbstractSet[Tuple[float, int]]
    assert res.value == frozenset((1 / len(prob), a) for a in range(10))

    d = [("a",), ("b",), ("c",), ("d",)]
    data = nl.add_uniform_probabilistic_choice_over_set(d, name="data")
    res_d = nl[data]

    assert data.type == AbstractSet[Tuple[float, str]]
    assert res_d.type == AbstractSet[Tuple[float, str]]

    d = pd.DataFrame([("a",), ("b",), ("c",), ("d",)], columns=["ids"])
    data2 = nl.add_uniform_probabilistic_choice_over_set(d, name="data2")
    res_d2 = nl[data]

    assert data2.type == AbstractSet[Tuple[float, str]]
    assert res_d2.type == AbstractSet[Tuple[float, str]]


def test_probabilistic_tuples_from_a_dataframe():
    nl = NeurolangPDL()
    facts = nl.add_probabilistic_facts_from_tuples(
        pd.DataFrame({"p": [0.5, 0.2], "x": ["a", "b"]}), name="facts"
    )
    choice = nl.add_probabilistic_choice_from_tuples(
        pd.DataFrame({"p": [0.4, 0.6], "x": ["a", "b"]}), name="choice"
    )
    assert facts.type == AbstractSet[Tuple[float, str]]
    assert choice.type == AbstractSet[Tuple[float, str]]
    with nl.scope:
        nl.execute_datalog_program("q(x, p) :- PROB[facts(x) & choice(x)] = p")
        result = nl.solve_all()["q"].as_pandas_dataframe()
    assert dict(result.itertuples(index=False)) == pytest.approx(
        {"a": 0.2, "b": 0.12}
    )


def build_neurosynth_like_engine():
    """
    Build a small engine with the EDB of the neurosynth engine.

    It holds a few studies, peaks, terms and (label, region) Schaefer
    pairs, and a uniform probabilistic choice over the studies.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [(10, 20, 30, "s1"), (11, 21, 31, "s2")], name="peak_reported"
    )
    nl.add_tuple_set([("s1",), ("s2",)], name="study")
    nl.add_uniform_probabilistic_choice_over_set(
        [("s1",), ("s2",)], name="selected_study"
    )
    nl.add_tuple_set(
        [("memory", "s1", 0.5), ("memory", "s2", 0.6)],
        name="term_in_study_tfidf",
    )
    nl.add_tuple_set([("A", "rA"), ("B", "rB")], name="schaefer")
    nl.add_tuple_set([(10, 20, 30), (11, 21, 31)], name="voxel")
    return nl


def test_show_ra_deterministic_stratum(capsys):
    from neurolang.frontend import NeurolangPDL
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="P")
    nl.execute_datalog_program("ans(x) :- P(x).", show_ra=True)
    captured = capsys.readouterr()
    assert "── deterministic stratum ──" in captured.out
    assert "P" in captured.out


def test_show_ra_conditional_query_provenance():
    """
    Check that show-ra builds the plan of a conditional (MARG) rule.

    The frontend usually rewrites ``//`` into SUCC queries, but a rule
    whose body is still a ``Condition`` (e.g. one built directly in the
    IR) reaches the show-ra MARG branch, which referenced an unbound
    solver and failed.
    """
    from nl_core.datalog import Implication
    from nl_core.datalog.instance import MapInstance
    from nl_expr.expressions import Symbol
    from nl_core.probabilistic.expressions import (
        PROB,
        Condition,
        ProbabilisticQuery,
    )
    from nl_core.probabilistic.query_resolution import (
        build_probabilistic_program,
    )
    from nl_core.relational_algebra_provenance import ProvenanceAlgebraSet
    from ..show_ra import ShowRAStratumSolver

    nl = NeurolangPDL()
    nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("b",)], name="P"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.3, "b")], name="Q"
    )
    x = Symbol("x")
    rule = Implication(
        Symbol("Z")(x, ProbabilisticQuery(PROB, (x,))),
        Condition(Symbol("P")(x), Symbol("Q")(x)),
    )
    cpl, prob_idb = build_probabilistic_program(
        MapInstance(),
        nl.program_ir.probabilistic_facts(),
        nl.program_ir.probabilistic_choices(),
        Union((rule,)),
        nl.check_qbased_pfact_tuple_unicity,
    )
    provset = ShowRAStratumSolver(nl).rule_provenance_set(
        prob_idb.formulas[0], cpl
    )
    assert isinstance(provset, ProvenanceAlgebraSet)


def test_show_ra_probabilistic_with_det_idb():
    """
    Regression: --show-ra with a conditional query over deterministic IDB.

    --show-ra crashed with IndexError at
    relational_algebra_provenance.py:423 when a conditional MARG query
    depends on deterministic IDB rules and magic rewrite fails.
    """
    nl = build_neurosynth_like_engine()
    with nl.scope as e:
        e.schaefer_label[e.l] = e.schaefer[e.l, e.r]
        e.labels[e.l, e.x, e.y, e.z] = (
            e.voxel[e.x, e.y, e.z] & e.schaefer[e.l, e.r]
        )
        e.reports[e.s, e.x, e.y, e.z] = e.peak_reported[e.x, e.y, e.z, e.s]
        e.mentions[e.s, e.t] = (
            e.term_in_study_tfidf[e.s, e.t, e.v] & (e.v > 0.03)
        )
        nl.execute_datalog_program(
            "label_reports(l, PROB) :- (schaefer_label(l) & "
            "labels(l, x, y, z) & reports(s, x, y, z) & selected_study(s)) "
            "// (selected_study(s) & mentions(s, 'memory'))"
        )
        # Direct query on the WLQ predicate (no ans(...) wrapper) hits the
        # probabilistic IDB path, which falls back to _solve after magic
        # rewrite fails and crashes in selection_rap_eq_columnint.
        # Before the fix this raises IndexError; after the fix it returns
        # without error and the probabilistic stratum is printed.
        res = nl.query(
            (e.l, e.p), e.label_reports[e.l, e.p], show_ra=True
        )
        assert res is not None


@pytest.mark.parametrize("show_ra", [False, True])
def test_show_ra_reports_wrong_arity_error(show_ra):
    """
    Check that show-ra reports an arity error as evaluation does.

    ``schaefer`` has one column but the rule uses two. The show-ra chase
    used to swallow the error and print the plan of an empty relation.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set([("A",), ("B",)], name="schaefer")
    with pytest.raises(WrongArgumentsInPredicateError):
        nl.execute_datalog_program(
            "label(l) :- schaefer(l, r).\nans(l) :- label(l).",
            show_ra=show_ra,
        )


def test_disjunction_in_deterministic_rule_of_probabilistic_program():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, "a"), (2, "b"), (3, "c")], name="t")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, 1), (0.2, 2), (0.3, 3)], name="p"
    )
    res = nl.execute_datalog_program(
        """
        q(x) :- t(x, "a") | t(x, "b")
        ans(x, PROB) :- q(x), p(x)
        """
    )

    assert set(res.to_unnamed()) == {(1, 0.5), (2, 0.2)}


def test_disjunction_of_functions_in_probabilistic_program():
    """The variables of a disjunct of functions are bound outside it."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, "a"), (2, "b"), (3, "c")], name="t")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, 1), (0.2, 2), (0.3, 3)], name="p"
    )
    nl.add_symbol(lambda prefix, s: s.startswith(prefix), name="startswith")
    res = nl.execute_datalog_program(
        """
        q(x) :- t(x, y), (startswith("a", y) | startswith("b", y))
        ans(x, PROB) :- q(x), p(x)
        """
    )

    assert set(res.to_unnamed()) == {(1, 0.5), (2, 0.2)}


def test_disjunction_with_a_constant_in_the_query(capsys):
    """Magic sets rewrite a disjunctive rule queried with a constant."""
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [(1, "orbital"), (2, "middle"), (3, "superior"), (4, "middle")],
        name="traverses",
    )
    nl.add_tuple_set([(2,), (3,)], name="temporal")
    nl.add_probabilistic_facts_from_tuples([(0.5, 2), (0.2, 4)], name="p")
    res = nl.execute_datalog_program(
        """
        q(x, y) :- traverses(x, y), (temporal(x) | (y == "orbital"))
        ans(x, PROB) :- q(x, "middle"), p(x)
        """,
        show_rewritten=True,
    )

    assert set(res.to_unnamed()) == {(2, 0.5)}
    assert "magic_q" in capsys.readouterr().out


def test_probability_of_a_disjunction():
    """
    PROB[(p2(x) | p3(x))] is the probability of the disjunction, of two
    independent facts even when they have the same probability, and
    PROB[p2(x) // p3(x)] that of p2(x) given p3(x).
    """
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (3,)], name="u")
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.2, 3)], name="p2")
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.5, 3)], name="p3")

    res = nl.execute_datalog_program(
        "ans(x, p) :- u(x), PROB[(p2(x) | p3(x))] = p"
    )
    assert dict(res.to_unnamed()) == pytest.approx({1: 0.75, 3: 0.6})

    res = nl.execute_datalog_program(
        "ans(x, p) :- u(x), PROB[p2(x) // p3(x)] = p"
    )
    assert dict(res.to_unnamed()) == pytest.approx({1: 0.5, 3: 0.2})


def test_show_rewritten_datalog_prints_all_rules(capsys):
    """--show-rewritten must print all reachable Datalog rules, not just the final query."""
    nl = NeurolangPDL()
    nl.add_tuple_set([("alice",), ("bob",), ("carol",)], name="person")
    nl.add_tuple_set([("alice",), ("carol",)], name="plays")
    nl.execute_datalog_program(
        """
        active(x) :- person(x), plays(x).
        fanatic(x) :- active(x), plays(x).
        ans(x) :- fanatic(x).
        """,
        show_rewritten=True,
        dry_run=True,
    )
    captured = capsys.readouterr()
    assert "active" in captured.out
    assert "fanatic" in captured.out


@pytest.mark.parametrize(
    "flags",
    [
        dict(dry_run=True),
        dict(show_rewritten=True),
        dict(show_rewritten=True, show_ra=True),
    ],
)
def test_show_rewritten_query_on_rule_with_constant(flags, capsys):
    """
    Check that the rewritten program of a query on a rule is printed.

    The query on ``found`` is rewritten with magic sets, through the
    constant ``'pain'``. Printing it used to fail with a KeyError on the
    rewritten query predicate, whose rules were not in the program yet.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set([("s1", "pain"), ("s2", "noise")], name="mentions")
    nl.add_tuple_set([("s1",), ("s2",)], name="study")
    nl.execute_datalog_program(
        "talks(s, t) :- mentions(s, t)\n"
        "found(s) :- study(s), talks(s, 'pain')"
    )
    with nl.scope as e:
        nl.query((e.s,), e.found(e.s), **flags)
    out = capsys.readouterr().out
    assert "── rewritten program ──" in out
    assert "magic_talks" in out


def test_dry_run_prints_magic_rules_of_a_bound_query(capsys):
    """
    A dry run of a query binding a rule's argument prints its magic rules.

    They used to be missing from the program when the rewritten program
    was printed, which made the dry run fail with a KeyError.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="study")
    nl.add_tuple_set([(1, "pain", 0.5), (2, "fear", 0.5)], name="tfidf")
    nl.execute_datalog_program("mentions(s, t) :- tfidf(s, t, v), (v > 0.03)")
    with nl.scope:
        nl.execute_datalog_program(
            "ans(s) :- study(s), mentions(s, 'pain')", dry_run=True
        )
    out = capsys.readouterr().out
    assert "magic_mentions" in out
    assert "tfidf(s, t, v)" in out


SIMILARITIES = {
    ("math", "a"): .9, ("math", "b"): .8, ("math", "c"): .1,
    ("lang", "c"): .9,
}

CLOSE = "close(q, s) :- study(s) & (sim == f(q, s)) & (sim > .5)\n"
P_GIVEN_CLOSE = (
    "p_given_close(q, i, PROB) :- (peak(i, s) & selected_study(s)) "
    "// (close(q, s) & selected_study(s))\n"
)


def build_similarity_engine():
    """
    Build an engine with a scalar function ``f(q, s)`` of a query text.

    ``close(q, s)`` holds for the studies ``s`` similar to ``q``: a and b
    for 'math', c for 'lang'. Study a reports peaks 1 and 2, b reports
    3 and c reports 1.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, "a"), (2, "a"), (3, "b"), (1, "c")], name="peak")
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="study")
    nl.add_tuple_set([("math",)], name="topic")
    nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("b",), ("c",)], name="selected_study"
    )

    @nl.add_symbol
    def f(q: str, s: str) -> float:
        return SIMILARITIES.get((q, s), 0.)

    return nl


def test_marg_query_constant_flows_through_rule_head():
    """
    Check that a constant of a query binds a variable of a MARG rule.

    ``q`` is bound only by the constant 'math' of the query, which magic
    sets carry through the head of ``p_given_close`` into ``close``. The
    result is that of binding ``q`` with ``topic(q)`` in ``close``.
    """
    expected = {(1, .5), (2, .5), (3, .5)}
    nl = build_similarity_engine()
    res = nl.execute_datalog_program(
        CLOSE + P_GIVEN_CLOSE + "ans(i, p) :- p_given_close('math', i, p)"
    )
    assert set(res) == expected

    nl = build_similarity_engine()
    res = nl.execute_datalog_program(
        CLOSE.replace("study(s)", "topic(q) & study(s)") + P_GIVEN_CLOSE
        + "ans(i, p) :- p_given_close('math', i, p)"
    )
    assert set(res) == expected


def test_marg_query_conditioned_on_rule_with_constant():
    """Check a MARG rule conditioned on a rule with a constant."""
    nl = build_similarity_engine()
    res = nl.execute_datalog_program(
        CLOSE
        + "math_study(s) :- close('math', s)\n"
        + "p_given_math(i, PROB) :- (peak(i, s) & selected_study(s)) "
        "// (math_study(s) & selected_study(s))\n"
        + "ans(i, p) :- p_given_math(i, p)"
    )
    assert set(res) == {(1, .5), (2, .5), (3, .5)}


def test_marg_query_several_constants():
    """
    Check a MARG rule called with two constants in one rule.

    The probabilities of 'math' cannot bind the call for 'lang', as they
    are computed after the magic sets.
    """
    nl = build_similarity_engine()
    res = nl.execute_datalog_program(
        CLOSE + P_GIVEN_CLOSE
        + "both(i, p, r) :- p_given_close('math', i, p) "
        "& p_given_close('lang', i, r)\n"
        + "ans(i, p, r) :- both(i, p, r)"
    )
    assert set(res) == {(1, .5, 1.)}


def test_function_argument_bound_by_a_rule():
    """
    Check a function argument bound by a rule left of it, with no constant.

    ``q`` of ``close(q, s)`` is bound by ``definition(t, q)``, a rule:
    magic sets restrict ``close`` to its definitions. Without a constant
    in the query they used not to rewrite it, and ``q`` was unbound.
    """
    nl = build_similarity_engine()
    nl.add_tuple_set([("t1", "math"), ("t2", "lang")], name="topic_def")
    res = nl.execute_datalog_program(
        CLOSE
        + "definition(t, q) :- topic_def(t, q)\n"
        + "ans(t, s) :- definition(t, q), close(q, s)"
    )
    assert set(res) == {("t1", "a"), ("t1", "b"), ("t2", "c")}


def test_marg_query_unbound_variable():
    """Check the error of a MARG query leaving a function argument free."""
    nl = build_similarity_engine()
    with pytest.raises(UnboundVariablesError, match=r"In close: .*\bq\b"):
        nl.execute_datalog_program(
            CLOSE + P_GIVEN_CLOSE + "ans(q, i, p) :- p_given_close(q, i, p)"
        )


@pytest.mark.parametrize("program, variables, body", [
    # a query on a rule, solved on its own path, once failed with a
    # KeyError of pandas
    ('ans(streamline) :- uf(x, "left")', ("streamline",), "x"),
    ('both(s) :- uf(s, "left")\nans(study) :- both(s)', ("study",), "s"),
    ('n(count(x)) :- uf(x, h)\nans(total) :- n(c)', ("total",), "c"),
    ('ans(study, year) :- uf(s, "left"), year_of(s, y)', ("study", "year"),
     "s, y"),
    ('ans[a](study) :- uf(s, "left")\nans[b](x) :- uf(x, "left")',
     ("study",), "s"),
    ('ans(streamline) :- t(x, "left")', ("streamline",), "x"),
    ('ans(u, PROB) :- (uf(s, h) & c(s)) // c(s)', ("u",), "s, h"),
])
@pytest.mark.parametrize("dry_run", [False, True])
def test_query_head_variable_missing_from_body(
    program, variables, body, dry_run
):
    """A variable of a query's head absent from its body is reported,
    with the variables of the body, also by a dry run."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, "left"), (2, "right")], name="t")
    nl.add_tuple_set([(1, 2000), (2, 2001)], name="year")
    nl.add_probabilistic_choice_from_tuples([(.5, 1), (.5, 2)], name="c")
    nl.execute_datalog_program("uf(x, h) :- t(x, h)")
    with pytest.raises(UnboundVariablesError) as exc_info:
        nl.execute_datalog_program(program, dry_run=dry_run)
    error = exc_info.value
    assert (error.variables, error.occurrences, error.query) == (
        variables, (), True
    )
    assert f"variables of the body ({body})" in error.suggestion


def test_rule_head_variable_missing_from_body():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, "left")], name="t")
    with pytest.raises(
        UnboundVariablesError, match="In q: the variable s of the head"
    ):
        nl.execute_datalog_program('q(s) :- t(x, "left")')


def test_deterministic_query():
    nl = NeurolangPDL()
    d1 = [(1,), (2,), (3,), (4,), (5,)]
    data1 = nl.add_tuple_set(d1, name="data1")

    d2 = [(2, "a"), (3, "b"), (4, "d"), (5, "c"), (7, "z")]
    data2 = nl.add_tuple_set(d2, name="data2")

    with nl.scope as e:
        e.query1[e.y] = data1[e.x] & data2[e.x, e.y]
        res = nl.solve_all()

    assert "query1" in res.keys()
    q1 = res["query1"].as_pandas_dataframe().values
    assert len(q1) == 4
    for elem in q1:
        assert elem[0] in ["a", "b", "c", "d"]


def test_probabilistic_query():
    nl = NeurolangPDL()
    d1 = [(1,), (2,), (3,), (4,), (5,)]
    data1 = nl.add_uniform_probabilistic_choice_over_set(d1, name="data1")

    d2 = [(2, "a"), (3, "b"), (4, "d"), (5, "c"), (7, "z")]
    data2 = nl.add_uniform_probabilistic_choice_over_set(d2, name="data2")

    d3 = [("a",), ("b",), ("c",)]
    data3 = nl.add_uniform_probabilistic_choice_over_set(d3, name="data3")

    with nl.scope as e:
        e.query1[e.y, e.PROB[e.y]] = data1[e.x] & data2[e.x, e.y]
        e.query2[e.y, e.PROB[e.y]] = e.query1[e.y] & data3[e.y]
        with pytest.raises(UnsupportedProgramError):
            nl.solve_all()


@pytest.mark.parametrize("conditioned", [False, True])
def test_a_query_on_the_result_of_another_is_unsupported(conditioned):
    """
    ``p_top`` is the probability of ``active`` restricted to the regions
    whose probability ``p_l`` is above a threshold: a probabilistic query
    depending on another, which is unsupported, conditioned or not. Bound
    by the constant of ``definition``, the query is rewritten with magic
    sets, whose numerator and denominator of a conditioned query once
    became one predicate of two signatures, an internal error.
    """
    nl = NeurolangPDL()
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in range(6)], name="selected_study"
    )
    nl.add_tuple_set(
        [("a", 0), ("a", 1), ("b", 1), ("b", 2), ("c", 3)], name="act"
    )
    nl.add_tuple_set([("x", "d")], name="defs")
    nl.add_tuple_set([("d", 0), ("d", 1), ("d", 2)], name="tomset")
    given = " // tom(s)" if conditioned else ""
    with pytest.raises(
        UnsupportedProgramError, match="result of another"
    ) as error:
        nl.execute_datalog_program(
            "definition(t, q) :- defs(t, q)\n"
            "tom(s) :- definition('x', q), tomset(q, s), selected_study(s)\n"
            "active(l, s) :- act(l, s), selected_study(s)\n"
            f"p_l(l, p) :- PROB[active(l, s){given}] = p\n"
            "top(l) :- p_l(l, p), (p > 0.25)\n"
            "top_active(l, s) :- active(l, s), top(l)\n"
            f"p_top(l, p) :- PROB[top_active(l, s){given}] = p\n"
            "ans(l, p) :- p_top(l, p)"
        )
    assert "p > 0.25" in error.value.suggestion


def test_marg_query():
    nl = NeurolangPDL()
    nl.add_probabilistic_choice_from_tuples(
        {(0.2, "a"), (0.3, "b"), (0.5, "c")}, name="P"
    )
    nl.add_tuple_set({(4, "a"), (5, "a"), (5, "b")}, name="Q")
    nl.add_probabilistic_facts_from_tuples(
        {
            (0.2, 1, "a"),
            (0.1, 1, "b"),
            (0.7, 2, "b"),
            (0.9, 2, "c"),
        },
        name="R",
    )

    with nl.scope as e:
        e.Z[e.x, e.z, e.PROB[e.x, e.z]] = (
            e.Q(e.x, e.y) & e.P(e.y)
        ) // (e.R(e.z, e.y) & e.P(e.y))
        res = nl.solve_all()

    expected = RelationalAlgebraFrozenSet(
        {
            (4, 1, 0.2 * 0.2 / (0.2 * 0.2 + 0.3 * 0.1)),
            (5, 1, (0.2 * 0.2 + 0.3 * 0.1) / (0.2 * 0.2 + 0.3 * 0.1)),
            (5, 2, 0.3 * 0.7 / (0.3 * 0.7 + 0.9 * 0.5)),
        }
    )
    assert_almost_equal(res["Z"], expected)


def test_mixed_queries():
    nl = NeurolangPDL()
    d1 = [(1,), (2,), (3,), (4,), (5,)]
    data1 = nl.add_tuple_set(d1, name="data1")

    d2 = [(2, "a"), (3, "b"), (4, "d"), (5, "c"), (7, "z")]
    data2 = nl.add_tuple_set(d2, name="data2")

    d3 = [("a",), ("b",), ("c",), ("d",)]
    data3 = nl.add_uniform_probabilistic_choice_over_set(d3, name="data3")

    with nl.scope as e:
        e.tmp[e.x, e.y] = data1[e.x] & data2[e.x, e.y]
        e.query1[e.x, e.y, e.PROB[e.x, e.y]] = e.tmp[e.x, e.y]
        e.query2[e.y, e.PROB[e.y]] = e.tmp[e.x, e.y] & data3[e.y]
        res = nl.solve_all()

    assert "query1" in res.keys()
    assert "query2" in res.keys()
    assert len(res["query2"].columns) == 2
    q2 = res["query2"].as_pandas_dataframe().values
    assert len(q2) == 4
    for elem in q2:
        assert elem[1] == 0.25
        assert elem[0] in ["a", "b", "c", "d"]


def test_simple_within_language_succ_query():
    nl = NeurolangPDL()
    P = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("b",), ("c",)], name="P"
    )
    Q = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("d",), ("e",)], name="Q"
    )
    with nl.scope as e:
        e.Z[e.x, e.PROB[e.x]] = P[e.x] & Q[e.x]
        res = nl.solve_all()
    assert "Z" in res.keys()
    df = res["Z"].as_pandas_dataframe()
    assert len(df) == 1
    assert tuple(df.values[0])[0] == "a"
    assert np.isclose(tuple(df.values[0])[1], 1 / 9)


def test_within_language_succ_query():
    nl = NeurolangPDL()
    P = nl.add_uniform_probabilistic_choice_over_set(
        [
            ("a", "b"),
            ("b", "c"),
            ("b", "d"),
        ],
        name="P",
    )
    Q = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("b",)], name="Q"
    )
    with nl.scope as e:
        e.Z[e.x, e.PROB[e.x]] = P[e.x, e.y] & Q[e.x]
        res = nl.query((e.x, e.p), e.Z(e.x, e.p))
    expected = RelationalAlgebraFrozenSet(
        [
            ("b", 1 / 3 * 1 / 2 + 1 / 3 * 1 / 2),
            ("a", 1 / 3 * 1 / 2),
        ]
    )
    assert_almost_equal(res, expected)


def test_solve_query():
    nl = NeurolangPDL()
    P = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("b",), ("c",)], name="P"
    )
    Q = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("d",), ("c",)], name="Q"
    )
    with nl.scope as e:
        e.Z[e.x, e.PROB[e.x]] = P[e.x] & Q[e.x]
        res = nl.query((e.x, e.p), e.Z[e.x, e.p])
        res_2 = nl.query(e.p, e.Z(e.x, e.p))
    expected = RelationalAlgebraFrozenSet(
        [
            ("a", 1 / 9),
            ("c", 1 / 9),
        ]
    )
    assert_almost_equal(res, expected)
    assert res.row_type == Tuple[str, float]
    assert_almost_equal(res_2, expected.projection(1))
    assert res_2.row_type == Tuple[float]


def test_solve_query_prob_col_not_last():
    nl = NeurolangPDL()
    P = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("b",), ("c",)], name="P"
    )
    Q = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("d",), ("c",)], name="Q"
    )
    with nl.scope as e:
        e.Z[e.PROB[e.x], e.x] = P[e.x] & Q[e.x]
        res = nl.query((e.p, e.x), e.Z[e.p, e.x])
    expected = RelationalAlgebraFrozenSet(
        [
            (1 / 9, "a"),
            (1 / 9, "c"),
        ]
    )
    assert_almost_equal(res, expected)


def test_solve_boolean_query():
    nl = NeurolangPDL()
    P = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("b",), ("c",)], name="P"
    )
    Q = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("d",), ("c",)], name="Q"
    )
    with nl.scope as e:
        e.ans[e.PROB()] = P[e.x] & Q[e.x]
        res = nl.query((e.p), e.ans[e.p])

    expected = RelationalAlgebraFrozenSet([(2 / 9,)])
    assert_almost_equal(res, expected)


def test_solve_query_with_constant():
    nl = NeurolangPDL()
    P = nl.add_probabilistic_choice_from_tuples(
        {(0.2, "a"), (0.3, "b"), (0.5, "c")}, name="P"
    )
    Q = nl.add_uniform_probabilistic_choice_over_set(
        [("a",), ("d",), ("c",)], name="Q"
    )
    with nl.scope as e:
        e.ans[e.x, e.PROB(e.x)] = P[e.x] & Q[e.x]
        res = nl.query((e.p), e.ans["a", e.p])
    expected = RelationalAlgebraFrozenSet(
        [
            (0.2 * 1/3,),
        ]
    )
    assert_almost_equal(res, expected)


def test_solve_complex_stratified_query():
    """
    R(1, 2) : 0.3
    R(1, 4) : 0.7
    R(2, 2) : 0.2
    R(2, 4) : 0.6
    R(2, 6) : 0.8
    Q(4) : 0.2 v Q(6) : 0.8
    A(x, PROB[x])       :- Q(x), R(1, x), R(2, x)
    B(x, y, PROB[x, y]) :- Q(y), R(1, x), R(2, x)
    C(x, y, p1, p2)     :- A(x, p1), B(x, y, p2)

    """
    nl = NeurolangPDL()
    R = nl.add_probabilistic_facts_from_tuples(
        [(0.3, 1, 2), (0.7, 1, 4), (0.2, 2, 2), (0.6, 2, 4), (0.8, 2, 6)],
        name="R",
    )
    Q = nl.add_probabilistic_choice_from_tuples([(0.2, 4), (0.8, 6)], name="Q")
    with nl.scope as e:
        e.A[e.x, e.PROB[e.x]] = Q[e.x] & R[1, e.x] & R[2, e.x]
        e.B[e.x, e.y, e.PROB[e.x, e.y]] = Q[e.y] & R[1, e.x] & R[2, e.x]
        e.C[e.x, e.y, e.p1, e.p2] = e.A[e.x, e.p1] & e.B[e.x, e.y, e.p2]
        res = nl.query((e.x, e.y, e.h, e.z), e.C[e.x, e.y, e.h, e.z])
    expected = RelationalAlgebraFrozenSet(
        [
            (4, 4, 0.2 * 0.7 * 0.6, 0.2 * 0.7 * 0.6),
            (4, 6, 0.2 * 0.7 * 0.6, 0.8 * 0.7 * 0.6),
        ]
    )
    assert_almost_equal(res, expected)


def test_solve_complex_stratified_query_with_deterministic_part():
    nl = NeurolangPDL()
    A = nl.add_tuple_set([("a",), ("b",), ("c",)], name="A")
    B = nl.add_tuple_set([("a",), ("b",)], name="B")
    P = nl.add_probabilistic_facts_from_tuples(
        [(0.2, "a"), (0.8, "b")],
        name="P",
    )
    with nl.scope as e:
        e.C[e.x, e.y] = A[e.x] & A[e.y] & B[e.x]
        e.D[e.x, e.y, e.PROB[e.x, e.y]] = e.C[e.x, e.y] & P[e.y]
        res = nl.query((e.x, e.y, e.p), e.D[e.x, e.y, e.p])
    expected = RelationalAlgebraFrozenSet(
        [
            ("a", "a", 0.2),
            ("a", "b", 0.8),
            ("b", "a", 0.2),
            ("b", "b", 0.8),
        ]
    )
    assert_almost_equal(res, expected)


def test_neurolange_dl_deterministic_negation():
    neurolang = NeurolangPDL()
    s = neurolang.new_symbol(name="s")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")

    dataset = {(i, i * 2) for i in range(10)}
    q = neurolang.add_tuple_set(dataset, name="q")
    s[x, y] = ~q(x, x) & q(x, y)

    res = neurolang.solve_all()

    assert res["s"].to_unnamed() == {(i, j) for i, j in dataset if i != j}


def test_neurolange_dl_probabilistic_negation():
    neurolang = NeurolangPDL()
    s = neurolang.new_symbol(name="s")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")
    prob = neurolang.new_symbol(name="PROB")

    dataset_det = {(i, i * 2) for i in range(10)}
    dataset = {((1 + i) / 10, i, i * 2) for i in range(10)}
    q = neurolang.add_tuple_set(dataset_det, name="q")
    r = neurolang.add_probabilistic_facts_from_tuples(dataset, name="r")

    s[x, y, prob(x, y)] = ~r(x, y) & q(x, y)

    result = neurolang.solve_all()["s"].to_unnamed()
    expected = {(i, j, 1 - p) for (p, i, j) in dataset}
    assert_almost_equal(result, expected)


@pytest.mark.skip
def test_neurolange_dl_probabilistic_negation_not_safe():
    neurolang = NeurolangPDL()
    s = neurolang.new_symbol(name="s")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")
    z = neurolang.new_symbol(name="z")
    prob = neurolang.new_symbol(name="PROB")

    dataset_det = {(i, i * 2) for i in range(10)}
    dataset = {((1 + i) / 10, i, i * 2) for i in range(10)}
    q = neurolang.add_tuple_set(dataset_det, name="q")
    r = neurolang.add_probabilistic_facts_from_tuples(dataset, name="r")

    s[x, y, prob(x, y)] = ~r(x, z) & q(x, y)

    with pytest.raises(NegativeFormulaNotSafeRangeException):
        neurolang.solve_all()


@pytest.mark.skip
def test_neurolange_dl_probabilistic_negation_rule():
    neurolang = NeurolangPDL()
    s = neurolang.new_symbol(name="s")
    t = neurolang.new_symbol(name="t")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")
    z = neurolang.new_symbol(name="z")
    prob = neurolang.new_symbol(name="PROB")

    dataset_det = {(i, i * 2) for i in range(10)}
    dataset = {((1 + i) / 10, i, i * 2) for i in range(10)}
    q = neurolang.add_tuple_set(dataset_det, name="q")
    r = neurolang.add_probabilistic_facts_from_tuples(dataset, name="r")

    t[x, y] = r(x, y) & q(y, z)
    s[x, y, prob(x, y)] = ~t(x, x) & q(x, y)

    with pytest.raises(NegativeFormulaNotNamedRelationException):
        neurolang.solve_all()


def test_neurolang_dl_aggregation():
    neurolang = NeurolangPDL()
    q = neurolang.new_symbol(name="q")
    p = neurolang.new_symbol(name="p")
    r = neurolang.new_symbol(name="r")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")

    @neurolang.add_symbol
    def sum_(x):
        return sum(x)

    for i in range(10):
        q[i % 2, i] = True

    p[x, sum_(y)] = q[x, y]

    sol = neurolang.query(r(x, y), p(x, y))

    res_q = {(0, 2 + 4 + 8), (1, 1 + 5 + 9)}

    assert len(sol) == 2
    assert sol[r] == res_q
    assert sol[p] == res_q


def test_post_probabilistic_aggregation():
    nl = NeurolangPDL()
    A = nl.add_probabilistic_facts_from_tuples(
        [(0.2, "a"), (0.9, "b"), (0.5, "c")],
        name="A",
    )
    B = nl.add_probabilistic_choice_from_tuples(
        [(0.2, "a", "c"), (0.7, "b", "c"), (0.1, "a", "d")],
        name="B",
    )

    @nl.add_symbol
    def mysum(x):
        return sum(x)

    with nl.scope as e:
        e.C[e.x, e.y, e.PROB[e.x, e.y]] = A[e.x] & B[e.x, e.y]
        e.D[e.x, e.mysum(e.p)] = e.C[e.x, e.y, e.p]
        res = nl.query((e.x, e.s), e.D[e.x, e.s])

    assert len(res) == 2
    expected = {("a", 0.2 * 0.2 + 0.2 * 0.1), ("b", 0.9 * 0.7)}
    assert_almost_equal(res.to_unnamed(), expected)



@pytest.mark.parametrize(
    "query, columns, rows",
    [
        ("ans(count(s)) :- pain(s)", ("count",), {(2,)}),
        (
            "ans(t, count(s)) :- term(s, t)", ("t", "count"),
            {("pain", 2), ("fear", 1)},
        ),
    ],
)
def test_aggregate_query_on_a_rule(query, columns, rows):
    """
    An aggregate in the head of a query on one rule-defined predicate.

    It used to raise AttributeError: 'FunctionApplication' object has no
    attribute 'name', the aggregate being taken for a variable.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [("s1", "pain"), ("s2", "pain"), ("s2", "fear")], name="tfidf"
    )
    nl.execute_datalog_program(
        "pain(s) :- tfidf(s, 'pain')\nterm(s, t) :- tfidf(s, t)"
    )
    res = nl.execute_datalog_program(query)
    assert res.columns == columns
    result = res.as_pandas_dataframe().itertuples(index=False, name=None)
    assert set(result) == rows

def test_empty_result_query():
    nl = NeurolangPDL()
    A = nl.add_tuple_set([("f",), ("d",)], name="A")
    B = nl.add_probabilistic_facts_from_tuples(
        [
            (0.2, "a"),
            (0.7, "b"),
            (0.6, "c"),
        ],
        name="B",
    )
    with nl.scope as e:
        e.Q[e.x, e.PROB[e.x]] = A[e.x] & B[e.x]
        res = nl.query((e.x, e.p), e.Q[e.x, e.p])
    assert res.is_empty()
    with nl.scope as e:
        e.Q[e.x] = A[e.x] & A["b"]
        res = nl.query((e.x,), e.Q[e.x])
    assert res.is_empty()


def test_forbidden_query_on_probabilistic_predicate():
    nl = NeurolangPDL()
    A = nl.add_tuple_set([("f",), ("d",)], name="A")
    B = nl.add_probabilistic_facts_from_tuples(
        [(0.2, "a"), (0.7, "b"), (0.6, "c")], name="B"
    )
    with pytest.raises(UnsupportedQueryError):
        with nl.scope as e:
            e.Q[e.x] = A[e.x] & B[e.x] & A["b"]
            nl.query((e.x,), e.Q[e.x])


@pytest.mark.parametrize("query, condition", [
    (
        "ans(d, o) :- test_evidence(d, 'ZSCAN12', 'AD'), dataset_organ(d, o)",
        "ans(d, o, p) :- PROB[test_evidence(d, 'ZSCAN12', 'AD'), "
        "dataset_organ(d, o)] = p",
    ),
    (
        "ans[a](d) :- test_evidence(d, 'ZSCAN12', 'AD')\n"
        "ans[b](d, o) :- dataset_organ(d, o)",
        None,
    ),
    (
        "ans(o, p) :- test_evidence(d, 'ZSCAN12', 'AD'), "
        "PROB[test_evidence(d, 'ZSCAN12', 'AD') // dataset_organ(d, o)] = p",
        None,
    ),
])
def test_query_on_probabilistic_predicate_error_writes_its_prob_query(
    query, condition
):
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.3, "d1", "ZSCAN12", "AD"), (0.6, "d2", "ZSCAN12", "AD")],
        name="test_evidence",
    )
    nl.add_tuple_set([("d1", "brain"), ("d2", "liver")], name="dataset_organ")
    with pytest.raises(UnsupportedQueryError) as error:
        nl.execute_datalog_program(query)
    message = str(error.value)
    assert "test_evidence is probabilistic" in message
    assert "put the whole condition inside PROB[...]" in message
    queries = message.split("`")[1::2]
    assert queries[0] == (
        "ans(d, p) :- PROB[test_evidence(d, 'ZSCAN12', 'AD')] = p"
    )
    assert queries[1:] == ([condition] if condition else [])
    expected = {("d1", 0.3), ("d2", 0.6)}
    rows = nl.execute_datalog_program(queries[0]).as_pandas_dataframe()
    assert set(rows.itertuples(index=False)) == expected
    if condition:
        rows = nl.execute_datalog_program(condition).as_pandas_dataframe()
        assert set(rows.itertuples(index=False)) == {
            ("d1", "brain", 0.3), ("d2", "liver", 0.6)
        }


def test_empty_boolean_query_result():
    nl = NeurolangPDL()
    A = nl.add_tuple_set([("a",), ("b",), ("c",)], name="A")
    B = nl.add_probabilistic_facts_from_tuples(
        [(0.4, "a"), (0.5, "b")], name="B"
    )
    C = nl.add_probabilistic_choice_from_tuples(
        [(0.8, "c"), (0.2, "f")], name="C"
    )
    with nl.scope as e:
        e.D[e.x, e.PROB[e.x]] = A[e.x] & B[e.x] & C[e.x]
        res = nl.query(tuple(), e.D[e.x, e.p])
    assert not res


def test_trivial_probability_query_result():
    nl = NeurolangPDL()
    b = set(((0.4, "a"), (0.5, "b")))
    B = nl.add_probabilistic_facts_from_tuples(b, name='B')
    with nl.scope as e:
        e.D[e.x, e.PROB[e.x]] = B[e.x]
        res = nl.query((e.p, e.x), e.D[e.x, e.p])
    assert set(res) == b



def _mentions_engine():
    """Return an engine where studies mention terms, a study chosen."""
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [("s1", "pain"), ("s1", "fear"), ("s2", "pain")], name="mentions"
    )
    nl.add_uniform_probabilistic_choice_over_set(
        [("s1",), ("s2",)], name="selected_study"
    )
    return nl


def _rows(result):
    return {
        (t, round(p, 4))
        for t, p in result.as_pandas_dataframe().itertuples(index=False)
    }


def test_datalog_query_with_probability_in_its_head():
    """``ans(t, PROB(t)) :- …`` used to return an empty result."""
    nl = _mentions_engine()
    res = nl.execute_datalog_program(
        "ans(t, PROB(t)) :- mentions(s, t), selected_study(s)"
    )
    assert res.columns == ("t", "PROB")
    assert _rows(res) == {("pain", 1.0), ("fear", 0.5)}


def test_datalog_conditional_query_with_probability_in_its_head():
    """``ans(t, PROB(t)) :- … // …`` used to raise AttributeError."""
    nl = _mentions_engine()
    res = nl.execute_datalog_program(
        "ans(t, PROB(t)) :- (mentions(s, t), selected_study(s)) // "
        "(selected_study(s), mentions(s, 'fear'))"
    )
    assert _rows(res) == {("pain", 1.0), ("fear", 1.0)}




@pytest.mark.parametrize(
    "query",
    [
        "ans(t, PROB) :- mentions(s, t), selected_study(s)",
        "ans(t, PROB(t)) :- mentions(s, t), selected_study(s)",
    ],
)
def test_datalog_query_with_implicit_probability_in_its_head(query):
    """``PROB`` alone in the head stands for ``PROB`` of the other terms."""
    nl = _mentions_engine()
    res = nl.execute_datalog_program(query)
    assert res.columns == ("t", "PROB")
    assert _rows(res) == {("pain", 1.0), ("fear", 0.5)}

@pytest.mark.parametrize(
    "option", [{"dry_run": True}, {"show_rewritten": True}, {"show_ra": True}]
)
def test_query_with_probability_in_its_head_printed(option, capsys):
    nl = _mentions_engine()
    nl.execute_datalog_program(
        "ans(t, PROB(t)) :- mentions(s, t), selected_study(s)", **option
    )
    assert "mentions(s, t)" in capsys.readouterr().out

def test_query_with_probability_in_its_head_leaves_program_unchanged():
    nl = _mentions_engine()
    before = set(nl.symbol_table.symbols_by_type(object))
    nl.execute_datalog_program(
        "ans(t, PROB(t)) :- mentions(s, t), selected_study(s)"
    )
    assert set(nl.symbol_table.symbols_by_type(object)) == before

def test_equality():
    nl = NeurolangPDL()
    r1 = nl.add_tuple_set([(i,) for i in range(5)], name="r1")

    with nl.scope as e:
        e.r2[e.x] = r1(e.y) & (e.x == e.y * 2)

        sol = nl.query((e.x,), e.r2[e.x])

    assert set(sol) == set((2 * i,) for i in range(5))

    r2 = nl.add_tuple_set([("Hola",), ("Hello",), ("Bonjour",)], name="r2")

    @nl.add_symbol
    def lower(input: str) -> str:
        return input.lower()

    with nl.scope as e:
        e.r3[e.x] = r2(e.y) & (e.x == lower(e.y))

        sol = nl.query((e.x,), e.r3[e.x])

    assert set(sol) == set((("hola",), ("hello",), ("bonjour",)))


def test_equality2():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [("Hola", "var"), ("Hello", "var2"), ("Bonjour", "var")],
        name="test_var",
    )

    @nl.add_symbol
    def word_lower(word: str) -> str:
        return str(word).lower()

    with nl.scope as e:
        e.low[e.lower_] = e.test_var[e.word, "var"] & (
            e.lower_ == word_lower(e.word)
        )

        query = nl.query((e.lower_,), e.low[e.lower_])

    assert set(query) == set((("hola",), ("bonjour",)))


def test_result_both_deterministic_and_post_probabilistic():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [
            ("this", "is", "inglese"),
            ("questo", "è", "italiano"),
            ("ceci", "est", "francese"),
        ],
        name="parole",
    )
    nl.add_probabilistic_choice_from_tuples(
        [
            (0.4, "valentino"),
            (0.6, "pietro"),
        ],
        name="persona_scelta",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.1, "italiano"),
            (0.7, "inglese"),
            (0.2, "francese"),
        ],
        name="lingua_parlata",
    )
    with nl.scope as e:
        e.e_una_lingua[e.lingua] = e.parole[e.subject, e.verb, e.lingua]
        e.lingua_da_lua_decisa[
            e.persona, e.lingua, e.PROB[e.persona, e.lingua]
        ] = (
            e.e_una_lingua[e.lingua]
            & e.persona_scelta[e.persona]
            & e.lingua_parlata[e.lingua]
        )
        e.utilizzare_le_probabilita[e.lingua, e.p] = e.lingua_da_lua_decisa[
            ..., e.lingua, e.p
        ] & (e.p > 0.1)
        res = nl.solve_all()
    assert "e_una_lingua" in res
    assert "lingua_da_lua_decisa" in res
    assert "utilizzare_le_probabilita" in res
    assert len(res["utilizzare_le_probabilita"]) == 3
    expected = RelationalAlgebraFrozenSet(
        [
            ("francese", 0.12),
            ("inglese", 0.7 * 0.4),
            ("inglese", 0.7 * 0.6),
        ]
    )
    assert_almost_equal(res["utilizzare_le_probabilita"], expected)


def test_result_query_relation_correct_column_names():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [
            ("alice",),
            ("bob",),
        ],
        name="person",
    )
    nl.add_tuple_set(
        [("alice", "paris"), ("bob", "marseille")],
        name="lives_in",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.8, "bob"),
            (0.9, "alice"),
        ],
        name="does_not_smoke",
    )
    with nl.environment as e:
        e.climbs[e.p, e.PROB[e.p, e.city], e.city] = (
            e.person[e.p] & e.lives_in[e.p, e.city] & e.does_not_smoke[e.p]
        )
        solution = nl.solve_all()
    assert all(name in solution for name in ["climbs", "person", "lives_in"])


def test_add_constraints_and_rewrite():
    nl = NeurolangPDL()

    nl.add_tuple_set(
        [
            ("neurolang"),
        ],
        name="project",
    )

    nl.add_tuple_set(
        [
            ("neurolang", "db"),
            ("neurolang", "logic"),
        ],
        name="inArea",
    )

    with nl.scope as e:
        nl.add_constraint(
            e.project[e.x] & e.inArea[e.x, e.y],
            e.hasCollaborator[e.z, e.y, e.x],
        )

        e.p[e.b] = e.hasCollaborator[e.a, "db", e.b]
        res = nl.solve_all()

    assert list(res["p"])[0] == ("neurolang",)


CONSTRAINT_BODIES = [
    lambda nl, e: e.d(e.x) & (e.x > 1),
    lambda nl, e: (e.x != 2) & e.d(e.x),
    lambda nl, e: e.d(e.x) & (e.x == 2),
    lambda nl, e: e.d(e.x) & e.d(e.y) & (e.x < e.y),
    lambda nl, e: e.d(e.y) & (e.x == e.y + 1),
    lambda nl, e: e.d(e.x) & (e.e(e.x) | (e.x > 2)),
    lambda nl, e: e.d(e.x) & nl.exists(e.y, e.d2(e.x, e.y) & (e.y > 1)),
    lambda nl, e: e.d(e.x) & ~nl.exists(e.y, e.d2(e.x, e.y) & (e.y > 1)),
    lambda nl, e: e.d(e.x) & ((e.x < 2) | (e.x > 2)),
    lambda nl, e: e.d(e.x) & ~((e.x < 2) | (e.x > 2)),
    lambda nl, e: e.d(e.x) & (~e.e(e.x) | (e.x == 2)),
]


@pytest.mark.parametrize("body, expected", list(zip(
    CONSTRAINT_BODIES,
    [
        {2, 3}, {1, 3}, {2}, {1, 2}, {2, 3, 4}, {2, 3}, {1, 2}, {3},
        {1, 3}, {2}, {1, 2, 3},
    ],
)))
def test_constraint_applies_where_its_body_holds(body, expected):
    """The body of a constraint is read as the body of a rule: a comparison
    needs no facts and may be under ``|``, ``exists`` or a negation."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(2,)], name="e")
    nl.add_tuple_set([(1, 2), (2, 3), (3, 1)], name="d2")
    with nl.environment as e:
        nl.add_constraint(body(nl, e), e.c(e.x))
        nl.add_constraint(body(nl, e), e.has(e.x, e.z))

    for query in ("ans(x) :- c(x)", "ans(x) :- has(x, y)"):
        assert set(nl.execute_datalog_program(query)) == {
            (x,) for x in expected
        }


def test_constraints_chained_through_an_existential_head():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")

    res = nl.execute_datalog_program(
        "(d(x)) -: has(x, z)\n"
        "(has(x, z), (x < 3)) -: g(x)\n"
        "ans(x) :- g(x)"
    )

    assert set(res) == {(1,), (2,)}


def test_solve_marg_query():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [
            ("alice",),
            ("bob",),
        ],
        name="person",
    )
    nl.add_tuple_set(
        [("alice", "paris"), ("bob", "marseille")],
        name="lives_in",
    )
    nl.add_probabilistic_choice_from_tuples(
        [
            (0.2, "alice", "running"),
            (0.8, "bob", "climbing"),
        ],
        name="practice",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.8, "bob"),
            (0.9, "alice"),
        ],
        name="does_not_smoke",
    )
    with nl.environment as e:
        e.query[e.p, e.PROB[e.p, e.city, e.sport], e.city, e.sport] = (
            e.person[e.p] & e.lives_in[e.p, e.city] & e.does_not_smoke[e.p]
        ) // e.practice[e.p, e.sport]
        solution = nl.solve_all()
    assert all(name in solution for name in ["query", "person", "lives_in"])
    with nl.environment as e:
        result = nl.query(
            (e.p, e.prob, e.city, e.sport),
            e.query(e.p, e.prob, e.city, e.sport),
        )
    expected = RelationalAlgebraFrozenSet(
        iterable=[
            ("alice", 0.9, "paris", "running"),
            ("bob", 0.8, "marseille", "climbing"),
        ],
    )
    assert_almost_equal(result, expected)


def test_query_based_pfact():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [
            (2, 0.2),
            (7, 0.8),
            (4, 0.4),
        ],
        name="A",
    )
    with nl.environment as e:
        (e.B @ (e.p / 2))[e.x] = e.A[e.x, e.p]
        e.Query[e.PROB[e.x], e.x] = e.B[e.x]
        result = nl.query((e.x, e.p), e.Query[e.p, e.x])
    expected = RelationalAlgebraFrozenSet(
        [
            (2, 0.1),
            (7, 0.4),
            (4, 0.2),
        ]
    )
    assert_almost_equal(result, expected)


def test_query_based_pfact_empty():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [
            (2, 0.2),
            (7, 0.8),
            (4, 0.4),
        ],
        name="A",
    )
    with nl.environment as e:
        (e.B @ (e.p / 2))[e.x] = e.A[e.x, e.p] & (e.p > 0.8)
        e.Query[e.PROB[e.x], e.x] = e.B[e.x]
        result = nl.query((e.x, e.p), e.Query[e.p, e.x])
    expected = RelationalAlgebraFrozenSet(
        []
    )
    assert_almost_equal(result, expected)


def test_query_based_pfact_region_volume():
    nl = NeurolangPDL()

    @nl.add_symbol
    def volume(s: SphericalVolume) -> float:
        return (4 / 3) * np.pi * s.radius ** 3

    assert volume.symbol_name in nl.functions

    nl.add_tuple_set(
        [
            ("contained", SphericalVolume((0, 0, 0), 1)),
            ("container", SphericalVolume((0, 0, 0), 2)),
        ],
        name="my_sphere",
    )

    with nl.environment as e:
        (e.Z @ (e.volume[e.contained] / e.volume[e.container]))[
            e.contained, e.container
        ] = (
            e.my_sphere["contained", e.contained]
            & e.my_sphere["container", e.container]
        )
        e.Query[
            e.contained, e.container, e.PROB[e.contained, e.container]
        ] = e.Z[e.contained, e.container]
        res = nl.query((e.p,), e.Query[e.contained, e.container, e.p])
    expected = NamedRelationalAlgebraFrozenSet(("p",), [(1 / 2 ** 3,)])
    assert_almost_equal(res, expected)


def test_solve_marg_query_disjunction():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [
            ("alice",),
            ("bob",),
        ],
        name="person",
    )
    nl.add_tuple_set(
        [("alice", "paris"), ("bob", "marseille")],
        name="lives_in",
    )
    nl.add_probabilistic_choice_from_tuples(
        [
            (0.2, "alice", "running"),
            (0.8, "bob", "climbing"),
        ],
        name="practice",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.8, "bob"),
            (0.9, "alice"),
        ],
        name="does_not_smoke",
    )
    with pytest.raises(
        (
            ForbiddenConditionalQueryNonConjunctive,
            Fol2DatalogTranslationException,
        )
    ):
        with nl.environment as e:
            e.query[e.p, e.PROB[e.p, e.city, e.sport], e.city, e.sport] = (
                e.person[e.p]
                & (e.lives_in[e.p, e.city] | e.does_not_smoke[e.p])
            ) // e.practice[e.p, e.sport]


def test_query_without_safe_plan():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.2, "alice"),
            (0.8, "bob"),
        ],
        name="names",
    )

    expected = NamedRelationalAlgebraFrozenSet(
        columns=('x', 'y', 'PROB'),
        iterable={
            ('alice', 'alice', 0.2),
            ('bob', 'bob', 0.8),
            ('alice', 'bob', 0.8 * 0.2),
            ('bob', 'alice', 0.8 * 0.2)
        }
    )

    with nl.environment as e:
        e.q[e.x, e.y, e.PROB[e.x, e.y]] = e.names[e.x] & e.names[e.y]

    res = nl.solve_all()['q']
    assert res.columns == expected.columns and len(res) == len(expected)
    assert_almost_equal(res.to_unnamed(), expected.to_unnamed())


def test_query_without_safe_plan_2():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.2, "alice", 1),
            (0.4, "alice", 2),
            (0.8, "bob", 2),
            (0.6, "bob", 1),
        ],
        name="names",
    )

    expected = NamedRelationalAlgebraFrozenSet(
        columns=('x', 'y', 'PROB'),
        iterable={
            ('alice', 'alice', 0.52),
            ('bob', 'bob', 0.92),
            ('alice', 'bob', 0.40160000000000007),
            ('bob', 'alice', 0.40160000000000007)
        }
    )

    with nl.environment as e:
        e.q[e.x, e.y, e.PROB[e.x, e.y]] = e.names[e.x, e.s] & e.names[e.y, e.s]

    res = nl.solve_all()['q']
    assert res.columns == expected.columns and len(res) == len(expected)
    assert_almost_equal(res.to_unnamed(), expected.to_unnamed())


def test_query_with_answer_variables_of_a_relation_is_lifted():
    """names(x) ∧ names(y) is lifted as names(x) for x = y, and as two
    independent atoms for x ≠ y."""
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.2, "alice"),
            (0.8, "bob"),
        ],
        name="names",
    )

    with nl.environment as e:
        e.q[e.x, e.y, e.PROB[e.x, e.y]] = e.names[e.x] & e.names[e.y]

    res = nl.solve_all()['q'].to_unnamed()
    assert len(res) == 4
    assert_almost_equal(res, {
        ("alice", "alice", 0.2), ("bob", "bob", 0.8),
        ("alice", "bob", 0.2 * 0.8), ("bob", "alice", 0.2 * 0.8),
    })


def test_query_self_join_matrix_query_ds():
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.2, "alice", 1),
            (0.8, "bob", 1),
            (0.4, "sam", 2),
            (0.3, "carol", 1)
        ],
        name="names",
    )

    with nl.environment as e:
        e.q[e.PROB()] = e.names[e.x, e.z] & e.names[e.y, e.z]

    res = nl.solve_all()['q']

    assert len(res) == 1
    assert res.arity == 1
    assert list(res)[0].PROB == 0.9328


def test_cbma_two_term_conjunctive_query():
    nl = NeurolangPDL()
    nl.add_uniform_probabilistic_choice_over_set(
        [
            ("s1",),
            ("s2",),
            ("s3",),
        ],
        name="SelectedStudy",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.1, "t1", "s1"),
            (0.2, "t2", "s1"),
            (0.3, "t1", "s2"),
            (0.4, "t2", "s2"),
            (0.5, "t1", "s3"),
            (0.6, "t2", "s3"),
        ],
        name="TermInStudy",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.6, "v1", "s1"),
            (0.5, "v2", "s1"),
            (0.4, "v1", "s2"),
            (0.3, "v2", "s2"),
            (0.2, "v1", "s3"),
            (0.1, "v2", "s3"),
        ],
        name="VoxelReported",
    )
    with nl.environment as e:
        e.TermAssociation[e.t] = e.SelectedStudy[e.s] & e.TermInStudy[e.t, e.s]
        e.Activation[e.v] = e.SelectedStudy[e.s] & e.VoxelReported[e.v, e.s]
        e.probmap[e.v, e.PROB[e.v]] = (e.Activation[e.v]) // (
            e.TermAssociation["t1"] & e.TermAssociation["t2"]
        )
        res = nl.query((e.v, e.p), e.probmap[e.v, e.p])
    expected = RelationalAlgebraFrozenSet(
        [
            (
                "v1",
                (0.6 * 0.1 * 0.2 + 0.4 * 0.3 * 0.4 + 0.2 * 0.5 * 0.6)
                / (0.1 * 0.2 + 0.3 * 0.4 + 0.5 * 0.6),
            ),
            (
                "v2",
                (0.5 * 0.1 * 0.2 + 0.3 * 0.4 * 0.3 + 0.1 * 0.5 * 0.6)
                / (0.1 * 0.2 + 0.3 * 0.4 + 0.5 * 0.6),
            ),
        ]
    )
    assert_almost_equal(res, expected)


def test_cbma_prob_query_with_negation():
    nl = NeurolangPDL()
    nl.add_uniform_probabilistic_choice_over_set(
        [
            ("s1",),
            ("s2",),
            ("s3",),
        ],
        name="SelectedStudy",
    )
    nl.add_tuple_set([("nA",), ("nB",)], name="Network")
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.1, "t1", "s1"),
            (0.2, "t2", "s1"),
            (0.3, "t1", "s2"),
            (0.4, "t2", "s2"),
            (0.5, "t1", "s3"),
            (0.6, "t2", "s3"),
        ],
        name="TermInStudy",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.6, "nA", "s1"),
            (0.5, "nB", "s1"),
            (0.4, "nA", "s2"),
            (0.3, "nB", "s2"),
            (0.2, "nA", "s3"),
            (0.1, "nB", "s3"),
        ],
        name="NetworkReported",
    )
    with nl.environment as e:
        e.ProbTermAssociation[e.t, e.n, e.PROB[e.t, e.n]] = (
            e.TermInStudy[e.t, e.s] & e.SelectedStudy[e.s]
        ) // (
            ~e.NetworkReported[e.n, e.s]
            & e.Network[e.n]
            & e.SelectedStudy[e.s]
        )
        res = nl.query((e.t, e.n, e.p), e.ProbTermAssociation[e.t, e.n, e.p])
    expected = RelationalAlgebraFrozenSet(
        [
            ("t1", "nA", 0.344444),
            ("t1", "nB", 0.338095),
            ("t2", "nA", 0.444444),
            ("t2", "nB", 0.438095),
        ]
    )
    assert_almost_equal(res, expected)


def test_negated_conditioning_literal_with_distinguished_variable():
    """
    Regression test for negating a distinguished-variable literal in `//`.

    A conditional-probability query negating a (deterministic)
    relation whose argument is a free variable shared with the
    query's head returned an incorrect probability.

    `TranslateProbabilisticQueryMixin.rewrite_conditional_query` builds the
    numerator of `//` by flatly conjoining the conditioned and conditioning
    sides into one within-language query. That numerator query was wrong
    whenever it contained a negated literal with a distinguished-variable
    argument (here, `r`) -- in fact wrong for ANY negated deterministic
    literal in a probabilistic query, distinguished or not, `//`-wrapped
    or a bare SUCC query. The actual defect was in
    `small_dichotomy_theorem_based_solver`'s hierarchical-query safety
    check: it only ever inspected the probabilistic-only sub-conjunction
    of the query, so a `Negation` wrapping a plain deterministic relation
    like `Active` (joined with the probabilistic choice `Selected` via a
    shared variable) silently slipped past it instead of triggering the
    `NotHierarchicalQueryException` fallback to the (correct) Dalvi-Suciu
    lifted solver. The fix widens that check
    (`_extract_deterministic_negated_atoms`) to also count negated
    deterministic atoms.

    Fixture: 6 studies, 2 regions (A = {0,1,2}, B = {3,4,5}), 2 terms (pain
    mentioned by {0,1,5}, joy by {2,3,4}). Hand-computed:
    P(pain | not active in A) = P(mentions pain & study in {3,4,5}) / 3
                               = 1/3 (only study 5 qualifies)
    and symmetrically for the other three (term, region) pairs.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set([(s,) for s in range(6)], name="TrainStudy")
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in range(6)], name="Selected"
    )
    nl.add_tuple_set(
        [(0, "A"), (1, "A"), (2, "A"), (3, "B"), (4, "B"), (5, "B")],
        name="Active",
    )
    nl.add_tuple_set(
        [(0, "pain"), (1, "pain"), (2, "joy"), (3, "joy"), (4, "joy"), (5, "pain")],
        name="Mentions",
    )
    nl.add_tuple_set([("A",), ("B",)], name="Region")

    with nl.environment as e:
        e.PTermGivenNotRegion[e.t, e.r, e.PROB[e.t, e.r]] = (
            e.Mentions[e.s, e.t] & e.Selected[e.s]
        ) // (
            ~e.Active[e.s, e.r]
            & e.Region[e.r]
            & e.TrainStudy[e.s]
            & e.Selected[e.s]
        )
        res = nl.query(
            (e.t, e.r, e.p), e.PTermGivenNotRegion[e.t, e.r, e.p]
        )
    expected = RelationalAlgebraFrozenSet(
        [
            ("pain", "A", 1 / 3),
            ("joy", "A", 2 / 3),
            ("pain", "B", 2 / 3),
            ("joy", "B", 1 / 3),
        ]
    )
    assert_almost_equal(res, expected)


def test_negated_conditioning_literal_with_two_distinguished_variables():
    """
    Regression test for a negated literal with two distinguished variables.

    The fix must correctly handle a negated deterministic literal
    regardless of how many of its arguments are distinguished (shared
    with the query head) -- here `r1` AND `r2`, both from the single
    negated literal `~CoActive[s, r1, r2]`. The solver-level fix
    (`small_dichotomy_theorem_based_solver._extract_deterministic_negated_atoms`)
    never special-cases variable count or distinguished-ness at all --
    it forces ANY negated deterministic atom to fall back to the
    (correct) Dalvi-Suciu lifted solver -- so this is mostly a
    confirmation that nothing about multiple shared variables breaks
    that fallback path.

    Fixture: 6 studies, regions {A, B, C}; `CoActive(s, r1, r2)` holds
    (symmetrically) for study 0 in {A, B} and study 3 in {B, C}. Terms:
    pain mentioned by {0,1,5}, joy by {2,3,4}. Hand-computed:
    P(pain | not co-active in (A, B)) = P(mentions pain & study != 0) / 5
                                        = 2/5 (studies {1,2,3,4,5}, pain
                                          in {1,5})
    P(joy | not co-active in (B, C)) = P(mentions joy & study != 3) / 5
                                        = 2/5 (studies {0,1,2,4,5}, joy
                                          in {2,4})
    """
    nl = NeurolangPDL()
    nl.add_tuple_set([(s,) for s in range(6)], name="TrainStudy")
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in range(6)], name="Selected"
    )
    nl.add_tuple_set(
        [(0, "A", "B"), (0, "B", "A"), (3, "B", "C"), (3, "C", "B")],
        name="CoActive",
    )
    nl.add_tuple_set(
        [(0, "pain"), (1, "pain"), (2, "joy"), (3, "joy"), (4, "joy"), (5, "pain")],
        name="Mentions",
    )
    nl.add_tuple_set([("A",), ("B",), ("C",)], name="Region")

    with nl.environment as e:
        e.PTermGivenNotCoActive[
            e.t, e.r1, e.r2, e.PROB[e.t, e.r1, e.r2]
        ] = (e.Mentions[e.s, e.t] & e.Selected[e.s]) // (
            ~e.CoActive[e.s, e.r1, e.r2]
            & e.Region[e.r1]
            & e.Region[e.r2]
            & e.TrainStudy[e.s]
            & e.Selected[e.s]
        )
        res = nl.query(
            (e.t, e.r1, e.r2, e.p),
            e.PTermGivenNotCoActive[e.t, e.r1, e.r2, e.p],
        )
    res_df = res.as_pandas_dataframe().set_index(["t", "r1", "r2"])
    np.testing.assert_almost_equal(res_df.loc[("pain", "A", "B"), "p"], 2 / 5)
    np.testing.assert_almost_equal(res_df.loc[("joy", "B", "C"), "p"], 2 / 5)
    np.testing.assert_almost_equal(res_df.loc[("pain", "A", "A"), "p"], 1 / 2)


def test_query_based_spatial_prior():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [
            (5, 5, 5, "s1"),
            (7, 5, 5, "s1"),
            (5, 5, 5, "s2"),
            (10, 10, 10, "s2"),
            (10, 10, 11, "s2"),
        ],
        name="FocusReported",
    )
    nl.add_tuple_set(
        list(itertools.product(range(15), range(15), range(15))), name="Voxel"
    )
    nl.add_uniform_probabilistic_choice_over_set(
        [("s1",), ("s2",)], name="SelectedStudy"
    )
    exp = nl.add_symbol(np.exp, name="exp", type_=Callable[[float], float])
    with nl.environment as e:
        (e.VoxelReported @ e.max(exp(-(e.d ** 2) / 5.0)))[
            e.i1, e.j1, e.k1, e.s
        ] = (
            e.FocusReported(e.i2, e.j2, e.k2, e.s)
            & e.Voxel(e.i1, e.j1, e.k1)
            & (e.d == e.EUCLIDEAN(e.i1, e.j1, e.k1, e.i2, e.j2, e.k2))
            & (e.d <= 1)
        )
        e.Activation[e.i, e.j, e.k, e.PROB[e.i, e.j, e.k]] = e.VoxelReported(
            e.i, e.j, e.k, e.s
        ) & e.SelectedStudy(e.s)
        result = nl.query(
            (e.i, e.j, e.k, e.p), e.Activation(e.i, e.j, e.k, e.p)
        )
    expected = RelationalAlgebraFrozenSet(
        [
            (4, 5, 5, np.exp(-1 / 5)),
            (5, 4, 5, np.exp(-1 / 5)),
            (5, 5, 4, np.exp(-1 / 5)),
            (5, 5, 5, 1.0),
            (5, 5, 6, np.exp(-1 / 5)),
            (5, 6, 5, np.exp(-1 / 5)),
            (6, 5, 5, np.exp(-1 / 5)),
            (5, 6, 5, np.exp(-1 / 5)),
            (6, 5, 5, np.exp(-1 / 5)),
            (7, 4, 5, np.exp(-1 / 5) / 2),
            (7, 5, 4, np.exp(-1 / 5) / 2),
            (7, 5, 5, 1 / 2),
            (7, 5, 6, np.exp(-1 / 5) / 2),
            (7, 6, 5, np.exp(-1 / 5) / 2),
            (8, 5, 5, np.exp(-1 / 5) / 2),
            (9, 10, 10, np.exp(-1 / 5) / 2),
            (9, 10, 11, np.exp(-1 / 5) / 2),
            (10, 9, 10, np.exp(-1 / 5) / 2),
            (10, 9, 11, np.exp(-1 / 5) / 2),
            (10, 10, 9, np.exp(-1 / 5) / 2),
            (10, 10, 10, 0.5),
            (10, 10, 11, 0.5),
            (10, 10, 12, np.exp(-1 / 5) / 2),
            (10, 11, 10, np.exp(-1 / 5) / 2),
            (10, 11, 11, np.exp(-1 / 5) / 2),
            (11, 10, 10, np.exp(-1 / 5) / 2),
            (11, 10, 11, np.exp(-1 / 5) / 2),
        ]
    )
    assert_almost_equal(result, expected)


def test_simple_sigmoid():
    nl = NeurolangPDL()
    unnormalised = nl.add_tuple_set(
        [
            ("a", 1),
            ("b", 2),
            ("c", 7),
        ],
        name="unnormalised",
    )
    exp = nl.add_symbol(np.exp, name="exp", type_=Callable[[float], float])
    with nl.environment as e:
        (e.prob @ (1 / (1 + exp(-e.x))))[e.l] = unnormalised[e.l, e.x]
        e.Query[e.l, e.PROB[e.l]] = e.prob[e.l]
        res = nl.query((e.l, e.p), e.Query[e.l, e.p])
    expected = {(l, (1 / (1 + np.exp(-x)))) for l, x in unnormalised.value}
    assert_almost_equal(res, expected)


def test_postprob_conjunct_with_wlq_result():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [("s1",), ("s2",)],
        name="S",
    )
    nl.add_uniform_probabilistic_choice_over_set(
        [("s1",), ("s2",)],
        name="SS",
    )
    nl.add_tuple_set(
        [("t1", "s1"), ("t1", "s2"), ("t2", "s2")],
        name="TIS",
    )

    with nl.environment as e:
        e.TheWLQ[e.t, e.PROB(e.t)] = e.SS(e.s) & e.TIS(e.t, e.s)
        e.P[e.t, e.count(e.s)] = e.TIS(e.t, e.s)
        e.Q[e.count(e.s)] = e.S(e.s)
        e.TheQuery[e.t, e.N, e.m, e.p] = (
            e.TheWLQ(e.t, e.p) & e.P(e.t, e.m) & e.Q(e.N)
        )
        sol = nl.query((e.t, e.N, e.m, e.p), e.TheQuery(e.t, e.N, e.m, e.p))
    expected = {
        ("t1", 2, 2, 1.0),
        ("t2", 2, 1, 0.5),
    }
    assert_almost_equal(sol, expected)


def test_no_tuple_unicity_qbased_pfact():
    nl = NeurolangPDL(check_qbased_pfact_tuple_unicity=True)
    nl.add_tuple_set([(0.2, "a"), (0.5, "b"), (0.9, "a")], name="P")
    with nl.scope as e:
        (e.Q @ e.p)[e.x] = e.P(e.p, e.x)
        e.Query[e.x, e.PROB(e.x)] = e.Q(e.x)
        with pytest.raises(RepeatedTuplesInProbabilisticRelationError):
            nl.query((e.x, e.p), e.Query(e.x, e.p))
    nl = NeurolangPDL(check_qbased_pfact_tuple_unicity=False)
    nl.add_tuple_set([(0.2, "a"), (0.5, "b"), (0.9, "a")], name="P")
    with nl.scope as e:
        (e.Q @ e.p)[e.x] = e.P(e.p, e.x)
        e.Query[e.x, e.PROB(e.x)] = e.Q(e.x)
        try:
            nl.query((e.x, e.p), e.Query(e.x, e.p))
        except NeuroLangException:
            pytest.fail(
                "Expected this test not to raise an exception as "
                "the tuple unicity check on query-based probabilistic tables "
                "is disabled"
            )


def test_qbased_pfact_max_prob():
    nl = NeurolangPDL()
    nl.add_tuple_set([(0.2, "a"), (0.5, "b"), (0.9, "a")], name="P")
    with nl.environment as e:
        (e.Q @ e.max(e.p))[e.x] = e.P(e.p, e.x)
        e.Query[e.x, e.PROB(e.x)] = e.Q(e.x)
        sol = nl.query((e.x, e.p), e.Query(e.x, e.p))
    expected = {("a", 0.9), ("b", 0.5)}
    assert_almost_equal(sol, expected)


def test_qbased_pchoice():
    nl = NeurolangPDL()
    nl.add_tuple_set([(0.2, "a"), (0.5, "b"), (0.3, "c")], name="P")
    nl.add_tuple_set([(1, "a"), (1, "c"), (2, "b")], name="R")
    with nl.environment as e:
        (e.Q ^ e.p)[e.x] = e.P(e.p, e.x)
        e.Query[e.x, e.PROB(e.x)] = e.R(e.x, e.y) & e.Q(e.y)
        sol = nl.query((e.x, e.p), e.Query(e.x, e.p))
    expected = {(1, 0.5), (2, 0.5)}
    assert_almost_equal(sol, expected)


def test_qbased_pchoice_equiprobable():
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="P")
    nl.add_tuple_set([(1, "a"), (1, "c"), (2, "b")], name="R")
    with nl.environment as e:
        e.S[e.count(e.x)] = e.P(e.x)
        (e.Q ^ (1. / e.p))[e.x] = e.P(e.x) & e.S(e.p)
        e.Query[e.x, e.PROB(e.x)] = e.R(e.x, e.y) & e.Q(e.y)
        sol = nl.query((e.x, e.p), e.Query(e.x, e.p))
    expected = {(1, 2 / 3.), (2, 1 / 3.)}
    assert_almost_equal(sol, expected)


def test_qbased_pchoice_unused_by_the_query():
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="P")
    nl.add_tuple_set([(1,), (3,)], name="R")
    nl.add_uniform_probabilistic_choice_over_set(
        [(1,), (2,)], name="Selected"
    )
    with nl.environment as e:
        e.S[e.count(e.x)] = e.P(e.x)
        (e.Q ^ (1. / e.p))[e.x] = e.P(e.x) & e.S(e.p)
        e.Query[e.x, e.PROB(e.x)] = e.R(e.x) & e.Selected(e.x)
        sol = nl.query((e.x, e.p), e.Query(e.x, e.p))
    expected = {(1, 0.5)}
    assert_almost_equal(sol, expected)


def test_qbased_pchoice_empty():
    nl = NeurolangPDL()
    nl.add_tuple_set([(0.2, "a"), (0.8, "b")], name="P")
    nl.add_tuple_set([(1, "a"), (2, "b")], name="R")
    with nl.environment as e:
        (e.Q ^ e.p)[e.x] = e.P(e.p, e.x) & (e.p > 0.8)
        e.Query[e.x, e.PROB(e.x)] = e.R(e.x, e.y) & e.Q(e.y)
        sol = nl.query((e.x, e.p), e.Query(e.x, e.p))
    assert_almost_equal(sol, RelationalAlgebraFrozenSet([]))


def test_noisy_or_probabilistic_query():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.2, "a", "b"),
            (0.7, "a", "c"),
            (0.9, "b", "c"),
        ],
        name="R",
    )
    with nl.scope as e:
        e.Query[e.x, e.PROB(e.x)] = e.R(e.x, e.y)
        sol = nl.query((e.x, e.prob), e.Query(e.x, e.prob))
    expected = {
        ("a", 1 - (1 - 0.2) * (1 - 0.7)),
        ("b", 1 - (1 - 0.9)),
    }
    assert_almost_equal(sol, expected)


def test_disjunctive_probfact_rule():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.7, "a"),
            (0.1, "b"),
            (0.8, "c"),
        ],
        name="P",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.4, "a"),
            (0.8, "b"),
        ],
        name="Q",
    )
    with nl.scope as e:
        e.Z[e.x] = e.P(e.x)
        e.Z[e.x] = e.Q(e.x)
        e.Query[e.x, e.PROB(e.x)] = e.Z(e.x)
        sol = nl.query((e.x, e.prob), e.Query(e.x, e.prob))
    expected = {
        ("a", 1 - (1 - 0.7) * (1 - 0.4)),
        ("b", 1 - (1 - 0.1) * (1 - 0.8)),
        ("c", 0.8),
    }
    assert_almost_equal(sol, expected)


def test_probchoice_disjunction():
    nl = NeurolangPDL()
    nl.add_probabilistic_choice_from_tuples(
        [
            (0.7, "a"),
            (0.3, "b"),
        ],
        name="P",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.8, "a"),
            (0.9, "c"),
        ],
        name="Q",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.2, "d", "c"),
            (0.1, "b", "a"),
            (0.4, "b", "b"),
        ],
        name="R",
    )
    with nl.scope as e:
        e.Z[e.x] = e.P(e.x) & e.Q(e.x)
        e.Z[e.x] = e.P(e.x) & e.R(e.x, e.y)
        e.Query[e.x, e.PROB(e.x)] = e.Z(e.x)
        sol = nl.query((e.x, e.prob), e.Query(e.x, e.prob))
    expected = {
        ("a", 0.7 * 0.8),
        ("b", 0.3 * (1 - (1 - 0.1) * (1 - 0.4))),
    }
    assert_almost_equal(sol, expected)


def test_probchoice_disjunction_probfact_probchoice():
    nl = NeurolangPDL()
    nl.add_probabilistic_choice_from_tuples(
        [
            (0.7, "a"),
            (0.3, "b"),
        ],
        name="P",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.8, "a"),
            (0.9, "c"),
        ],
        name="Q",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.2, "d", "c"),
            (0.1, "b", "a"),
            (0.4, "b", "b"),
        ],
        name="R",
    )
    with nl.scope as e:
        e.Z[e.x] = e.P(e.x) & e.Q(e.x)
        e.Z[e.x] = e.R(e.x, e.y)
        e.Query[e.x, e.PROB(e.x)] = e.Z(e.x)
        sol = nl.query((e.x, e.prob), e.Query(e.x, e.prob))
    expected = {
        ("a", 0.7 * 0.8),
        ("b", 1 - (1 - 0.1) * (1 - 0.4)),
        ("d", 0.2),
    }
    assert_almost_equal(sol, expected)


def test_simple_disjunction_probfacts():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.7, "a"),
            (0.3, "b"),
        ],
        name="P",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.8, "a"),
            (0.9, "c"),
        ],
        name="Q",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.2, "d"),
            (0.1, "b"),
        ],
        name="R",
    )
    with nl.scope as e:
        e.Z[e.x] = e.P(e.x) & e.Q(e.x)
        e.Z[e.x] = e.R(e.x)
        e.Query[e.x, e.PROB(e.x)] = e.Z(e.x)
        sol = nl.query((e.x, e.prob), e.Query(e.x, e.prob))
    expected = {
        ("a", 0.7 * 0.8),
        ("b", 0.1),
        ("d", 0.2),
    }
    assert_almost_equal(sol, expected)


def test_pchoice_with_both_eqvar_and_free_var():
    nl = NeurolangPDL()
    nl.add_probabilistic_choice_from_tuples(
        [
            (0.7, "a", "b"),
            (0.2, "a", "c"),
            (0.1, "b", "b"),
        ],
        name="Pchoice",
    )
    nl.add_probabilistic_facts_from_tuples(
        [
            (0.9, "a"),
            (0.2, "b"),
            (1.0, "c"),
        ],
        name="Pfact",
    )
    with nl.scope as e:
        e.Query[e.x, e.PROB(e.x)] = e.Pchoice(e.x, e.y) & e.Pfact(e.y)
        result = nl.query((e.x, e.prob), e.Query(e.x, e.prob))
    expected = {
        ("a", 0.7 * 0.2 + 0.2 * 1.0),
        ("b", 0.1 * 0.2),
    }
    assert_almost_equal(result, expected)


def test_current_program_with_probfact():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [
            (10751455, "emotion", 0.052538),
            (10808134, "emotion", 0.244368),
            (10913505, "emotion", 0.059463),
        ],
        name="TermInStudyTFIDF",
    )
    exp = nl.add_symbol(np.exp, name="exp", type_=Callable[[float], float])
    with nl.environment as e:
        (e.TermInStudy @ (1 / (1 + exp(-300 * (e.tfidf - 0.001)))))[
            e.t, e.s
        ] = e.TermInStudyTFIDF(e.s, e.t, e.tfidf)
    prog = nl.current_program
    assert len(prog) == 2


def test_min_and_avg_aggregations():
    nl = NeurolangPDL()
    nl.add_tuple_set([("a", 3), ("a", 1), ("b", 2)], name="p")
    low = nl.execute_datalog_program(
        "low(x, v) :- AGGREGATE[x](p(x, y) @ min(y)) = v\n"
        "ans(x, v) :- low(x, v)"
    )
    assert set(low) == {("a", 1), ("b", 2)}
    average = nl.execute_datalog_program(
        "average(v) :- AGGREGATE[](p(x, y) @ avg(y)) = v\n"
        "ans(v) :- average(v)"
    )
    assert set(average) == {(2.0,)}


def test_constant_on_empty_deterministic_idb_in_probabilistic_rule():
    """
    Solve a probabilistic rule over an empty deterministic predicate.

    ``m`` has no tuple, and so no relation in the solution of the
    deterministic stratum: selecting ``m(s, "memory")`` crashed.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [("s1", "memory", 0.5), ("s2", "pain", 0.6)], name="tfidf"
    )
    nl.add_uniform_probabilistic_choice_over_set(
        [("s1",), ("s2",)], name="selected_study"
    )
    nl.execute_datalog_program(
        "m(s, t) :- tfidf(s, t, v) & (v > 100)\n"
        "q(x, PROB(x)) :- m(s, 'memory'), selected_study(s), tfidf(s, x, v)"
    )
    with nl.scope as e:
        res = nl.query((e.x, e.p), e.q(e.x, e.p))
    assert len(res) == 0


@pytest.mark.parametrize("equality", ("(t == 't1')", "('t1' == t)"))
@pytest.mark.parametrize("negated", (False, True))
def test_equality_to_a_constant_within_an_existential(equality, negated):
    """
    An equality to a constant within ``exists(…)`` is not inlined.

    The equality rewrites looked for equalities in the whole body but only
    rewrote the top-level conjuncts, rewriting such a rule again and
    again until the recursion limit.
    """
    nl = NeurolangPDL()
    nl.add_probabilistic_choice_from_tuples(
        [(0.4, "s1"), (0.6, "s2")], name="C"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "s1", "t1"), (0.5, "s2", "t2")], name="M"
    )
    negation = "~" if negated else ""
    res = nl.execute_datalog_program(
        f"q(s, PROB) :- C(s), {negation}exists(t; M(s, t), {equality})\n"
        "ans(s, p) :- q(s, p)"
    )
    probabilities = {
        s: p for s, p in res.as_pandas_dataframe().itertuples(index=False)
        if p > 0
    }
    expected = {"s1": 0.2, "s2": 0.6} if negated else {"s1": 0.2}
    assert probabilities.keys() == expected.keys()
    for s, p in expected.items():
        assert probabilities[s] == pytest.approx(p)


def test_forward_inference_given_a_single_term_is_lifted():
    """The probability that the selected study reports a peak near a
    voxel, given that it mentions t and no other term, is lifted: the
    choice within the negation is absorbed by the one outside it.
    """
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
    nl.add_tuple_set(
        [(0, 0, 0, "s0"), (3, 3, 3, "s2"), (0, 0, 1, "s3")],
        name="peak_reported",
    )
    nl.add_tuple_set([(0, 0, 0), (3, 3, 3)], name="voxel")
    nl.add_tuple_set(
        [
            ("s0", "pain"), ("s1", "pain"), ("s1", "joy"),
            ("s2", "joy"), ("s3", "joy"),
        ],
        name="mentions",
    )
    nl.add_tuple_set([("pain",), ("joy",)], name="term")
    nl.add_uniform_probabilistic_choice_over_set(
        [("s0",), ("s1",), ("s2",), ("s3",)], name="selected_study"
    )

    @nl.add_symbol
    def euclidean(
        i: int, j: int, k: int, i1: int, j1: int, k1: int
    ) -> float:
        return float(np.sqrt((i - i1) ** 2 + (j - j1) ** 2 + (k - k1) ** 2))

    nl.execute_datalog_program(
        "near_peak(i, j, k, s) :- voxel(i, j, k) & "
        "peak_reported(i1, j1, k1, s), "
        "(euclidean(i, j, k, i1, j1, k1) <= 2)\n"
        "activation(i, j, k, s) :- near_peak(i, j, k, s), "
        "selected_study(s)\n"
        "term_association(s, t) :- mentions(s, t), selected_study(s)\n"
        "forward(i, j, k, t, PROB) :- activation(i, j, k, s) // "
        "(term_association(s, t) & ~exists(t1; term(t1), "
        "term_association(s, t1), (t1 != t)))\n"
    )
    res = nl.solve_all()["forward"].as_pandas_dataframe()

    assert set(res.itertuples(index=False, name=None)) == {
        (0, 0, 0, "pain", 1.0),
        (0, 0, 0, "joy", 0.5),
        (3, 3, 3, "joy", 0.5),
    }


@pytest.mark.parametrize("kind", ("facts", "choice"))
def test_argument_types_of_probabilistic_relations(kind):
    """The types of the arguments of a probabilistic relation are those of
    its columns after the probability column."""
    nl = NeurolangPDL()
    tuples = [(0.5, "a", "b"), (0.3, "b", "a"), (0.2, "a", "a")]
    if kind == "facts":
        nl.add_probabilistic_facts_from_tuples(tuples, name="R")
    else:
        nl.add_probabilistic_choice_from_tuples(tuples, name="R")
    nl.execute_datalog_program("q(x, PROB) :- R(x, y), R(y, x)")
    q = nl.program_ir.intensional_database()[Symbol("q")].formulas[0]
    assert all(
        arg.type is str
        for atom in q.antecedent.formulas for arg in atom.args
    ), q.antecedent
    result = nl.solve_all()["q"].as_pandas_dataframe()
    probabilities = {
        row[0]: row[1] for row in result.itertuples(index=False)
    }
    if kind == "facts":
        expected = {"a": 1 - (1 - 0.5 * 0.3) * (1 - 0.2), "b": 0.5 * 0.3}
    else:
        expected = {"a": 0.2}
    assert probabilities.keys() == expected.keys()
    for value, p in expected.items():
        assert probabilities[value] == pytest.approx(p)


@pytest.mark.parametrize("last", [0., 1e-6])
def test_model_counting_of_a_choice_ending_with_almost_0(last):
    """The options before the last sum to 1, so that nothing is left to divide
    by for the last one: it raised a ZeroDivisionError."""
    nl = NeurolangPDL(
        probabilistic_solvers=(weighted_model_counting.solve_succ_query,),
        probabilistic_marg_solvers=(weighted_model_counting.solve_marg_query,)
    )
    nl.add_probabilistic_choice_from_tuples(
        [(.4, "a"), (.6, "b"), (last, "c")], name="h"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "a"), (.25, "b"), (1., "c")], name="q"
    )
    ((p,),) = nl.execute_datalog_program(
        "ans(PROB) :- ~exists(x; h(x), q(x))"
    )
    assert p == pytest.approx(1 - .4 * .5 - .6 * .25, abs=1e-5)
    # the last option keeps its probability, and its row if it has one
    result = nl.execute_datalog_program(
        "ans(PROB) :- ~exists(x; h(x), (x != 'c'))"
    )
    assert [p for (p,) in result] == [
        pytest.approx(p, rel=1e-5, abs=0.) for p in (last,) if p
    ]


@pytest.mark.parametrize("program, expected", (
    (
        "q(PROB) :- selected_study(s), "
        "~exists(s2; selected_study(s2), (s2 != s))",
        {(): 1.},
    ),
    (
        "q(t, PROB) :- mentions(s, t), selected_study(s), "
        "~exists(s2; mentions(s2, t), selected_study(s2), (s2 != s))",
        {("a",): (0.4 + 0.7) / 3},
    ),
), ids=("choice twice", "choice twice with facts"))
def test_weighted_model_counting_of_a_choice_occurring_twice(
    program, expected
):
    """A probabilistic choice is a single random variable: a selected
    study is the only one selected."""
    nl = NeurolangPDL(
        probabilistic_solvers=(weighted_model_counting.solve_succ_query,),
        probabilistic_marg_solvers=(weighted_model_counting.solve_marg_query,),
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.4, "s1", "a"), (0.7, "s2", "a")], name="mentions"
    )
    nl.add_uniform_probabilistic_choice_over_set(
        [("s1",), ("s2",), ("s3",)], name="selected_study"
    )
    nl.execute_datalog_program(program)
    result = nl.solve_all()["q"].as_pandas_dataframe()
    probabilities = {
        tuple(row[:-1]): row[-1]
        for row in result.itertuples(index=False)
    }
    assert probabilities.keys() == expected.keys()
    for answer, p in expected.items():
        assert probabilities[answer] == pytest.approx(p)


@pytest.mark.parametrize("query, expected", (
    ("ans(x, p) :- m(x, p), d(x)", {("a", .5), ("b", .5)}),
    ("ans(x, p) :- m(x, p), (x == 'a')", {("a", .5)}),
    ("ans(x, q) :- m(x, p), n(x, p1), (q == p1 / p)",
     {("a", .4 / .5), ("b", .1 / .5)}),
))
def test_conjunctive_query_on_probabilistic_queries(query, expected):
    """A query whose body is a conjunction is solved with the
    probabilistic queries it depends on."""
    nl = NeurolangPDL()
    nl.add_uniform_probabilistic_choice_over_set([("a",), ("b",)], name="c")
    nl.add_probabilistic_facts_from_tuples([(.4, "a"), (.1, "b")], name="f")
    nl.add_tuple_set([("a",), ("b",)], name="d")
    result = nl.execute_datalog_program(
        "m(x, PROB) :- c(x)\n"
        "n(x, PROB) :- f(x)\n" + query
    )

    rows = set(result.as_pandas_dataframe().itertuples(index=False))
    assert len(rows) == len(expected)
    for (x, p), (x_expected, p_expected) in zip(
        sorted(rows), sorted(expected)
    ):
        assert x == x_expected
        assert p == pytest.approx(p_expected)


def _engine_with_two_witnesses(selected, solvers=None):
    """`R` has two rows for x = 1, so ∃y R(1, y) has two witnesses."""
    if solvers is None:
        nl = NeurolangPDL()
    else:
        nl = NeurolangPDL(
            probabilistic_solvers=(solvers.solve_succ_query,),
            probabilistic_marg_solvers=(solvers.solve_marg_query,),
        )
    nl.add_tuple_set([(1, "a"), (1, "c"), (2, "b")], name="R")
    if selected == "facts":
        nl.add_probabilistic_facts_from_tuples(
            [(0.5, 1), (0.5, 2)], name="Selected"
        )
    else:
        nl.add_uniform_probabilistic_choice_over_set(
            [(1,), (2,)], name="Selected"
        )
    return nl


def _query_with_deterministic_existential(nl):
    with nl.environment as e:
        e.Query[e.x, e.PROB(e.x)] = e.R(e.x, e.y) & e.Selected(e.x)
        return nl.query((e.x, e.p), e.Query(e.x, e.p))


@pytest.mark.parametrize("selected", ["facts", "choice"])
@pytest.mark.parametrize(
    "solvers", [None, dalvi_suciu_lift], ids=["default", "lift"]
)
def test_existential_variable_of_deterministic_relation_only(
    selected, solvers
):
    """P(∃y R(1, y) ∧ Selected(1)) is P(Selected(1)) however many rows
    of the deterministic `R` witness ∃y: they are the same event."""
    nl = _engine_with_two_witnesses(selected, solvers)
    sol = _query_with_deterministic_existential(nl)
    assert len(sol) == 2
    assert_almost_equal(sol, {(1, 0.5), (2, 0.5)})


@pytest.mark.parametrize("solver", [
    small_dichotomy_theorem_based_solver, dalvi_suciu_lift,
])
@pytest.mark.parametrize("rule", [
    "u(y) :- d('g1', y), (qb('g1', y) | d('g1', y)), y == 2",
    "u(2) :- d('g1', 2), (qb('g1', 2) | d('g1', 2))",
])
@pytest.mark.parametrize("query, expected", [
    ("ans(y, PROB) :- u(y)", {(2, 1.0)}),
    ("ans(y, y, PROB) :- u(y)", {(2, 2, 1.0)}),
    ("ans(y, PROB) :- u(y) // u(y)", {(2, 1.0)}),
])
def test_a_query_certain_once_its_equalities_are_unified(
    solver, rule, query, expected
):
    nl = NeurolangPDL(
        probabilistic_solvers=(solver.solve_succ_query,),
        probabilistic_marg_solvers=(solver.solve_marg_query,),
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "g1", 2), (0.5, "g1", 3)], name="qb"
    )
    nl.add_tuple_set([("g1", 2)], name="d")

    res = nl.execute_datalog_program(f"{rule}\n{query}")

    assert_almost_equal(res, expected)
    assert len(res) == len(expected)


@pytest.mark.parametrize("query, expected", [
    ("ans(y, z, PROB) :- u(y), z == 7", {(2, 7, 1.0)}),
    ("ans(y, z, PROB) :- u(y), z == y + 1", {(2, 3, 1.0)}),
    ("ans(y, PROB) :- y == 2", {(2, 1.0)}),
])
def test_a_query_reduced_to_comparisons(query, expected):
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "g1", 2), (0.5, "g1", 3)], name="qb"
    )
    nl.add_tuple_set([("g1", 2)], name="d")
    rule = "u(y) :- d('g1', y), (qb('g1', y) | d('g1', y)), y == 2"

    res = nl.execute_datalog_program(f"{rule}\n{query}")

    assert_almost_equal(res, expected)
    assert len(res) == len(expected)


@pytest.mark.parametrize("query, expected", [
    ("ans(p) :- PROB[~exists(y; u(y))] = p", set()),
    ("ans(y, z, PROB) :- q(z) // u(y)", {(2, 5, 0.25), (2, 6, 0.75)}),
])
def test_a_query_with_a_certain_condition_or_its_negation(query, expected):
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.25, 5), (0.75, 6)], name="q")
    nl.add_tuple_set([(2,)], name="d")

    res = nl.execute_datalog_program(f"u(2) :- d(2)\n{query}")

    assert_almost_equal(res, expected)
    assert len(res) == len(expected)


@pytest.mark.parametrize("selected", ["facts", "choice"])
def test_small_dichotomy_declines_existential_of_deterministic_relation(
    selected
):
    nl = _engine_with_two_witnesses(
        selected, small_dichotomy_theorem_based_solver
    )
    with pytest.raises(UnsupportedSolverError):
        _query_with_deterministic_existential(nl)


def test_predicate_with_a_deterministic_and_a_choice_rule():
    """
    A predicate with a rule joining a probabilistic choice and a
    deterministic rule is probabilistic. It was typed from whichever of
    its rules came first, which depended on the hash seed: typed
    deterministic, ``b``, true only of the choice of study 1, was lost.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [(0, "a"), (0, "d"), (0, "e"), (1, "b"), (1, "d"), (2, "d")],
        name="mentions",
    )
    nl.add_uniform_probabilistic_choice_over_set(
        [(0,), (1,), (2,)], name="selected_study"
    )
    res = nl.execute_datalog_program(
        """
        a(t) :- mentions(s, t), selected_study(s).
        a(t) :- mentions(s, t), mentions(s, 'a').
        ans(t, p) :- PROB[a(t)] = p.
        """
    )
    assert {
        (t, round(p, 6)) for t, p in res.as_pandas_dataframe().values
    } == {("a", 1.0), ("b", round(1 / 3, 6)), ("d", 1.0), ("e", 1.0)}


def test_predicate_with_a_deterministic_and_a_post_probabilistic_rule():
    """
    A predicate with a deterministic rule and a rule using the result of
    a probabilistic query is solved after the query, whatever the order
    of its rules: solved before it, it missed the query's results.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set([(0, "a"), (1, "b"), (2, "b")], name="mentions")
    nl.add_tuple_set([("z", 0.5)], name="prior")
    nl.add_uniform_probabilistic_choice_over_set(
        [(0,), (1,), (2,)], name="selected_study"
    )
    res = nl.execute_datalog_program(
        """
        q(t, p) :- PROB[mentions(s, t), selected_study(s)] = p.
        c(t, p) :- prior(t, p).
        c(t, p) :- q(t, p).
        ans(t, p) :- c(t, p).
        """
    )
    assert {
        (t, round(p, 6)) for t, p in res.as_pandas_dataframe().values
    } == {("a", round(1 / 3, 6)), ("b", round(2 / 3, 6)), ("z", 0.5)}


def test_predicate_with_a_choice_rule_and_a_post_probabilistic_rule():
    """
    A predicate with a rule using the result of a probabilistic query and
    a rule joining a probabilistic choice is typed probabilistic: a
    probabilistic query on it depends on the other query, which is
    rejected.
    """
    nl = NeurolangPDL()
    nl.add_tuple_set([(0, "a"), (1, "b"), (2, "b")], name="mentions")
    nl.add_uniform_probabilistic_choice_over_set(
        [(0,), (1,), (2,)], name="selected_study"
    )
    with pytest.raises(UnsupportedProgramError):
        nl.execute_datalog_program(
            """
            q(t, p) :- PROB[mentions(s, t), selected_study(s)] = p.
            c(t) :- q(t, p).
            c(t) :- mentions(s, t), selected_study(s).
            ans(t, p) :- PROB[c(t)] = p.
            """
        )


@pytest.mark.parametrize("probability", [
    "PROB[active(l, s) // motor(s)] = p",
    "PROB[active(l, s)] = p",
])
def test_join_of_a_probability_with_its_maximum(probability):
    """
    The relation of a probabilistic query joined with the maximum of its
    probabilities has every row: the post-probabilistic rules over the
    aggregation, two rules away from it, were left unsolved.
    """
    studies = {0: "a", 1: "a", 2: "b", 3: "ab"}
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [(s, l) for s, ls in studies.items() for l in ls], name="act"
    )
    nl.add_tuple_set([(0,), (1,), (3,)], name="mentions_motor")
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in studies], name="selected_study"
    )
    res = nl.execute_datalog_program(
        "active(l, s) :- act(s, l), selected_study(s)\n"
        "motor(s) :- mentions_motor(s), selected_study(s)\n"
        f"rp(l, p) :- {probability}\n"
        "best(m) :- AGGREGATE[](rp(l, p) @ max(p)) = m\n"
        "ans(l, p, m) :- rp(l, p), best(m)"
    )
    given = {0, 1, 3} if "motor" in probability else set(studies)
    expected = {
        l: sum(l in studies[s] for s in given) / len(given) for l in "ab"
    }
    assert {
        (l, round(p, 6), round(m, 6))
        for l, p, m in res.as_pandas_dataframe().values
    } == {
        (l, round(p, 6), round(max(expected.values()), 6))
        for l, p in expected.items()
    }


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_probability_of_a_study_activating_each_voxel_is_its_share(seed):
    """
    PROB over the uniform choice of a study with a peak within a radius
    of each voxel is the share of the studies with such a peak, computed
    here by brute force: the plan joins the pairs of voxels and studies
    with the probabilities of the choice and sums them per voxel.
    """
    rng = np.random.default_rng(seed)
    voxels = {tuple(v) for v in rng.integers(0, 6, size=(60, 3))}
    peaks = {
        (*p, s) for p, s in zip(
            rng.integers(0, 6, size=(40, 3)), rng.integers(0, 12, 40)
        )
    }
    studies = sorted({s for *_, s in peaks} | {100, 101})
    nl = NeurolangPDL()
    nl.add_tuple_set(voxels, name="voxel")
    nl.add_tuple_set(peaks, name="peak")
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in studies], name="selected_study"
    )
    result = nl.execute_datalog_program(
        "ans(i, j, k, p) :- PROB[voxel(i, j, k), "
        "(euclidean(i, j, k, i1, j1, k1) < 2), peak(i1, j1, k1, s), "
        "selected_study(s)] = p"
    ).as_pandas_dataframe()
    got = {
        (int(i), int(j), int(k)): p
        for i, j, k, p in result.itertuples(index=False, name=None)
    }
    expected = {}
    for v in voxels:
        near = {
            s for *q, s in peaks
            if sum((a - b) ** 2 for a, b in zip(v, q)) < 4
        }
        if near:
            expected[tuple(int(x) for x in v)] = len(near) / len(studies)
    assert got.keys() == expected.keys()
    for voxel, p in expected.items():
        assert got[voxel] == pytest.approx(p)


def test_builtin_on_region_relation_in_probabilistic_rule_is_lifted():
    """
    A builtin filtering the labels of a relation of regions, in the body
    of a probabilistic rule, is lifted: the filtered relation is a
    deterministic one. The query is solved without weighted model
    counting, as when the labels are filtered by a deterministic rule.
    """
    nl = NeurolangPDL(
        probabilistic_solvers=(
            small_dichotomy_theorem_based_solver.solve_succ_query,
            dalvi_suciu_lift.solve_succ_query,
        ),
        probabilistic_marg_solvers=(
            small_dichotomy_theorem_based_solver.solve_marg_query,
            dalvi_suciu_lift.solve_marg_query,
        ),
    )
    nl.add_symbol(
        lambda prefix, s: s.startswith(prefix), name="startswith",
        type_=Callable[[str, str], bool],
    )
    rng = np.random.default_rng(0)
    labels = [f"net{'AB'[i % 2]} {i}" for i in range(8)]
    nl.add_tuple_set(
        [
            (label, ExplicitVBR(rng.integers(0, 5, (3, 3)), np.eye(4)))
            for label in labels
        ],
        name="atlas",
    )
    nl.add_tuple_set(
        [
            (label, s) for label in labels for s in range(6)
            if rng.random() < .5
        ],
        name="activated",
    )
    nl.add_tuple_set([(s,) for s in range(0, 6, 2)], name="mentions")
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in range(6)], name="selected"
    )
    common = (
        "m(s) :- mentions(s), selected(s)\n"
        "ans(l, p) :- PROB[active(l, s) // m(s)] = p\n"
    )
    with nl.scope:
        inline = nl.execute_datalog_program(
            "active(l, s) :- atlas(l, r), startswith('netA', l), "
            "activated(l, s), selected(s)\n" + common
        ).as_pandas_dataframe()
    with nl.scope:
        deterministic = nl.execute_datalog_program(
            "label(l) :- atlas(l, r), startswith('netA', l)\n"
            "active(l, s) :- label(l), activated(l, s), selected(s)\n"
            + common
        ).as_pandas_dataframe()
    assert len(inline) > 0
    assert inline.sort_values("l").reset_index(drop=True).equals(
        deterministic.sort_values("l").reset_index(drop=True)
    )


def test_query_aggregating_probabilities_in_its_head():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [("s1", "r1"), ("s2", "r1"), ("s3", "r2")], name="activates"
    )
    nl.add_uniform_probabilistic_choice_over_set(
        [("s1",), ("s2",), ("s3",)], name="selected"
    )
    nl.execute_datalog_program("p(r, PROB) :- activates(s, r) & selected(s)")
    res = nl.execute_datalog_program("ans(max(x), min(x)) :- p(r, x)")
    assert res.columns == ("max", "min")
    assert list(res) == [pytest.approx((2 / 3, 1 / 3))]
    nl.execute_datalog_program("ans(max(x)) :- p(r, x)", dry_run=True)



@pytest.mark.parametrize(
    "program, expected",
    [
        # GH-1076: a rule whose body is only an equality is a fact.
        ("ans(l) :- (l == 'c')", {("c",)}),
        ("ans(l, m) :- (l == 'c') & (m == 'd')", {("c", "d")}),
        ("nac(l) :- (l == 'a')\nans(s) :- nac(l) & act(l, s)", {(1,)}),
        # Equalities that cannot be inlined are kept.
        ("ans(v) :- act(v, y) & (v == 'a') & (v == 'b')", set()),
        ("ans(v) :- (v == 'a') & (v == 'b')", set()),
        ("ans(v) :- (v == 'b') & ('a' == 'b')", set()),
        ("ans(v) :- act(v, y) & (v == 'b') & (v != 'c')", {("b",)}),
        ("ans(v, w) :- act(w, y) & (v == 'b') & (w == v)", {("b", "b")}),
        ("ans(v) :- act(v, y) & (v == 'b') & ~bad(v)", {("b",)}),
        ("ans(count(v)) :- act(v, y) & (v == 'b')", {(1,)}),
    ],
)
def test_rules_with_equalities_to_constants(program, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([("a", 1), ("b", 2), ("b", 3)], name="act")
    nl.add_tuple_set([("z",)], name="bad")
    assert set(nl.execute_datalog_program(program)) == expected


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(u, PROB) :- pact(u, y) & (u == 'u')", {("u", 0.5)}),
        ("ans(y, PROB) :- pact(u, y) & ('y' == y)", {("y", 0.3)}),
        (
            "ans(u, PROB) :- pact(u, y) & other(u) & (u == 'u')",
            {("u", 0.5)},
        ),
        (
            "ans(u, z, PROB) :- pact(u, y) & (z == 'z')",
            {("u", "z", 0.5), ("a", "z", 0.2), ("y", "z", 0.3)},
        ),
    ],
)
def test_probabilistic_equality_to_a_string_constant_spelled_as_a_variable(
    program, expected
):
    """GH-1086: the constant 'u' is a value, not the column of `u`."""
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "u", "a"), (0.2, "a", "u"), (0.3, "y", "y")], name="pact"
    )
    nl.add_tuple_set([("u",), ("a",)], name="other")
    res = nl.execute_datalog_program(program)
    assert {
        tuple(round(v, 6) if isinstance(v, float) else v for v in row)
        for row in res.to_unnamed()
    } == expected


def test_query_the_lifted_solvers_decline_without_the_unate_check():
    """
    Without the unate check, the lifted solver raised a ValueError on a
    union with a negated component, instead of declining it; the query is
    answered, as possible worlds give.
    """
    from nl_expr.config import config
    from nl_core.probabilistic.tests.test_lifted_negation import (
        possible_worlds_probabilities,
    )

    U, S, R = Symbol("U"), Symbol("S"), Symbol("R")
    probabilistic_facts = {
        U: [(0.3, "c"), (0.2, "a")],
        S: [(0.4, "a", "c"), (0.5, "c", "b")],
        R: [(0.3, "a", "c"), (0.7, "b", "c"), (0.4, "c", "a")],
    }
    check_unate = config.get_probabilistic_solver_check_unate()
    config.disable_probabilistic_solver_check_unate()
    try:
        nl = NeurolangPDL()
        for symbol, rows in probabilistic_facts.items():
            nl.add_probabilistic_facts_from_tuples(rows, name=symbol.name)
        nl.execute_datalog_program(
            "h(x) :- U(x), S(x, y), R(x, z), ~U(y)\n" "q(x, PROB) :- h(x)"
        )
        result = dict(
            nl.solve_all()["q"].as_pandas_dataframe().itertuples(index=False)
        )
    finally:
        if check_unate:
            config.enable_probabilistic_solver_check_unate()

    expected = possible_worlds_probabilities(
        probabilistic_facts,
        {},
        lambda database: {
            a
            for (a,) in database[U]
            for (b, c) in database[S]
            if a == b
            and (c,) not in database[U]
            and any(d == a for d, _ in database[R])
        },
    )
    expected = {a: p for a, p in expected.items() if p > 1e-12}
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uniformity_of_the_activations_given_a_term(seed):
    """
    The uniformity of the neurosynth engine, P(v activated | t) over the
    probability that a voxel chosen at random is, both over the choice of
    a study, is computed as the shares of the studies of the term, by
    brute force. The query binds the term: magic sets restrict the rules
    to it.
    """
    rng = np.random.default_rng(seed)
    voxels = sorted({tuple(v) for v in rng.integers(0, 4, size=(30, 3))})
    studies = list(range(12))
    activated = {
        (*voxels[v], s) for v, s in zip(
            rng.integers(0, len(voxels), 80), rng.choice(studies, 80)
        )
    }
    terms = {(s, t) for s in studies for t in ("a", "b") if rng.random() < .5}
    terms |= {(0, "a")}
    nl = NeurolangPDL()
    nl.add_tuple_set(activated, name="activated")
    nl.add_tuple_set(terms, name="term_in_study")
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in studies], name="selected_study"
    )
    nl.add_uniform_probabilistic_choice_over_set(
        voxels, name="selected_voxel"
    )
    result = nl.execute_datalog_program(
        "p_a_given_t(t, i, j, k, PROB) :- "
        "(activated(i, j, k, s) & selected_study(s)) // "
        "(term_in_study(s, t) & selected_study(s))\n"
        "p_any_voxel_given_t(t, PROB) :- "
        "(activated(i, j, k, s) & selected_voxel(i, j, k) "
        "& selected_study(s)) // (term_in_study(s, t) & selected_study(s))\n"
        "uniformity(t, i, j, k, u) :- p_a_given_t(t, i, j, k, pat) "
        "& p_any_voxel_given_t(t, pbar) & (u == pat / pbar)\n"
        "ans(i, j, k, u) :- uniformity('a', i, j, k, u)"
    ).as_pandas_dataframe()
    got = {
        tuple(int(c) for c in row[:3]): row[3]
        for row in result.itertuples(index=False, name=None)
    }
    term_studies = {s for s, t in terms if t == "a"}
    share = {}
    for *v, s in activated:
        if s in term_studies:
            share[tuple(v)] = share.get(tuple(v), 0) + 1 / len(term_studies)
    average = sum(share.values()) / len(voxels)
    assert got.keys() == share.keys()
    for voxel, p in share.items():
        assert got[voxel] == pytest.approx(p / average)


def _solvers_by_name():
    from ..probabilistic_frontend import (
        wmc_solve_marg_query,
        wmc_solve_succ_query,
    )

    return {
        "default": {},
        "lift": dict(
            probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
            probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
        ),
        "wmc": dict(
            probabilistic_solvers=(wmc_solve_succ_query,),
            probabilistic_marg_solvers=(wmc_solve_marg_query,),
        ),
    }


def _possible_worlds(facts):
    """Yield each world of the tuple-independent *facts*, with its
    probability."""
    items = [(n, t, p) for n, rows in facts.items() for p, *t in rows]
    for kept in itertools.product((False, True), repeat=len(items)):
        world = {n: set() for n in facts}
        probability = 1.
        for keep, (n, t, p) in zip(kept, items):
            probability *= p if keep else 1 - p
            if keep:
                world[n].add(tuple(t))
        yield world, probability


def _solve_q(solvers, facts, query, choice=()):
    nl = NeurolangPDL(**solvers)
    for name, rows in facts.items():
        nl.add_probabilistic_facts_from_tuples(rows, name=name)
    if choice:
        nl.add_uniform_probabilistic_choice_over_set(choice, name="C")
    nl.execute_datalog_program(query)
    return {
        tuple(row[:-1]): row[-1]
        for row in nl.solve_all()["q"].as_pandas_dataframe().itertuples(
            index=False
        )
    }


@pytest.mark.parametrize("solver", ["default", "lift", "wmc"])
@pytest.mark.parametrize("head, answers", [
    ("x, z", lambda w, x, z: (x, z)),
    ("x", lambda w, x, z: (x,)),
    ("z", lambda w, x, z: (z,)),
])
def test_negated_atom_with_an_existential_variable(solver, head, answers):
    """
    ``V(x, z), U(z, w), ~W(z, w)`` with answer variables has, in every
    solver, the probabilities of the enumeration of the possible worlds.
    """
    facts = {
        "V": [(.3, 0, 0), (.6, 0, 1), (.8, 1, 1)],
        "U": [(.5, 0, 0), (.7, 0, 1), (.4, 1, 1)],
        "W": [(.2, 0, 0), (.9, 0, 1), (.6, 1, 1)],
    }
    expected = {}
    for world, probability in _possible_worlds(facts):
        for a in {
            answers(world, x, z) for x, z in world["V"]
            if any(
                u == z and (u, w) not in world["W"] for u, w in world["U"]
            )
        }:
            expected[a] = expected.get(a, 0) + probability
    got = _solve_q(
        _solvers_by_name()[solver], facts,
        f"q({head}, PROB) :- V(x, z), U(z, w), ~W(z, w)",
    )
    assert got == pytest.approx(expected)


@pytest.mark.parametrize("program, answers", [
    ("ans(PROB) :- ~v(1)", lambda w: {()} if w["q"] else set()),
    ("ans(x, PROB) :- d(x), ~v(x)",
     lambda w: {(x,) for x in (1, 2) if w["q"]}),
    ("ans(PROB) :- ~v(1), ~u(1)",
     lambda w: {()} if w["q"] and w["q2"] else set()),
])
@pytest.mark.parametrize("certain", [False, True])
def test_negated_rule_with_a_negation_against_the_possible_worlds(
    program, answers, certain
):
    """``~v(x)`` with ``v(x) :- d(x), ~exists(z; q(z))`` is ``exists z q(z)``,
    a union of events that are independent, not disjoint."""
    facts = {"q": [(.5, 1), (.25, 2)], "q2": [(.4, 1)]}
    if certain:
        facts["q"].append((1., 3))
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    for name, rows in facts.items():
        nl.add_probabilistic_facts_from_tuples(rows, name=name)
    result = nl.execute_datalog_program(
        "v(x) :- d(x), ~exists(z; q(z))\n"
        "u(x) :- d(x), ~exists(z; q2(z))\n" + program
    )
    expected = {}
    for world, probability in _possible_worlds(facts):
        for answer in answers(world):
            expected[answer] = expected.get(answer, 0) + probability
    got = {
        tuple(row[:-1]): row[-1]
        for row in result.as_pandas_dataframe().itertuples(index=False)
    }
    assert got == pytest.approx(expected)


def _some_s(world, x):
    return any((s, x) not in world["n"] for (s,) in world["k"])


@pytest.mark.parametrize("certain", ["k", "k t tc", ""])
@pytest.mark.parametrize("program, answers", [
    ("ans(x, PROB) :- t(x), ~n(s, x), k(s)",
     lambda w: {(x,) for (x,) in w["t"] if _some_s(w, x)}),
    ("ans(PROB) :- t(x), k(s), ~n(s, x)",
     lambda w: {() for (x,) in w["t"] if _some_s(w, x)}),
    ("ans(x, PROB) :- t(x), ~exists(s; k(s), ~n(s, x))",
     lambda w: {(x,) for (x,) in w["t"] if not _some_s(w, x)}),
    ("ans(x, PROB) :- tc(x, 1), ~n(s, x), k(s)",
     lambda w: {(x,) for x, c in w["tc"] if c == 1 and _some_s(w, x)}),
    ("ans(x, PROB) :- t(x), ~n(s, x), k(s), (x != 'b')",
     lambda w: {(x,) for (x,) in w["t"] if x != "b" and _some_s(w, x)}),
    ("ans(x, y, PROB) :- e(x, x, y), k(s), ~n(s, y)",
     lambda w: {(x, y) for x, z, y in w["e"] if x == z and _some_s(w, y)}),
    ("ans(x, PROB) :- e(x, x, y), ~exists(s; k(s), ~n(s, y))",
     lambda w: {(x,) for x, z, y in w["e"] if x == z and not _some_s(w, y)}),
    ("ans(x, PROB) :- e(x, x, x), k(s), ~n(s, x)",
     lambda w: {(x,) for x, y, z in w["e"] if x == y == z and _some_s(w, x)}),
    ("ans(u, PROB) :- e('b', 'b', u), k(s), ~n(s, u)",
     lambda w: {(z,) for x, y, z in w["e"]
                if x == y == "b" and _some_s(w, z)}),
    ("ans(x, p) :- PROB[COUNT(s; t(x), k(s), ~n(s, x)) >= 2] = p",
     lambda w: {(x,) for (x,) in w["t"]
                if sum((s, x) not in w["n"] for (s,) in w["k"]) >= 2}),
])
def test_negated_variable_bound_outside_the_negation(
    program, answers, certain
):
    """Only an atom outside of the negation, or of its conjunction, has a
    variable of the negation."""
    relations = {
        "t": [(.5, "a"), (.3, "b"), (.9, "c")],
        "tc": [(.5, "a", 1), (.3, "b", 1), (.9, "c", 2)],
        "e": [(.5, "a", "a", "b"), (.4, "a", "b", "b"), (.7, "b", "b", "c"),
              (.6, "c", "c", "c")],
        "n": [(.5, 2, "b"), (.4, 3, "b"), (.2, 2, "c"), (.7, 2, "d")],
        "k": [(.6, 2), (.3, 3), (.8, 4)],
    }
    facts, sets = {}, {}
    for name, rows in relations.items():
        if f"{name}(" in program:
            if name in certain.split():
                sets[name] = {tuple(t) for _, *t in rows}
            else:
                facts[name] = rows
    expected = {}
    for world, probability in _possible_worlds(facts):
        for answer in answers({**world, **sets}):
            expected[answer] = expected.get(answer, 0) + probability

    # Not liftable when all the relations are uncertain.
    declined = not certain and (
        program.startswith("ans(PROB)") or "e(x, x, y), ~exists" in program
    )
    for solver in ("default", "lift"):
        nl = NeurolangPDL(**_solvers_by_name()[solver])
        for name, rows in facts.items():
            nl.add_probabilistic_facts_from_tuples(rows, name=name)
        for name, rows in sets.items():
            nl.add_tuple_set(rows, name=name)
        if solver == "lift" and declined:
            with pytest.raises(NonLiftableException):
                nl.execute_datalog_program(program)
            continue
        res = nl.execute_datalog_program(program)
        assert {
            row[:-1]: row[-1] for row in map(tuple, res) if row[-1] > 0
        } == pytest.approx(expected)


def test_separator_projection_declines_unbound_negation():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(.5, 1), (.4, 2)], name="r")
    nl.add_probabilistic_facts_from_tuples(
        [(.6, "c", "a"), (.3, "b", "a"), (.2, "d", "a")], name="ea"
    )
    nl.add_tuple_set([("c", 1)], name="kss")

    res = nl.execute_datalog_program(
        "ans(x, PROB) :- r(x), "
        "~exists(y; ea(y, 'a'), ~kss(y, x), (y != 'b'))"
    )

    assert_almost_equal(res, {(1, .5 * .8), (2, .4 * .4 * .8)})
    assert len(res) == 2


def test_atom_with_more_arguments_than_columns_in_probabilistic_rule():
    """
    A probabilistic relation used with more arguments than its columns
    is reported, as in a deterministic rule, instead of crashing in the
    relational algebra.
    """
    from nl_expr.exceptions import PredicateArityError

    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(.5, 0), (.4, 1)], name="U")
    nl.add_probabilistic_facts_from_tuples([(.5, 0, 1)], name="V")
    nl.execute_datalog_program("q(x, z, PROB) :- V(x, z), U(z, w)")
    with pytest.raises(PredicateArityError):
        nl.solve_all()


@pytest.mark.parametrize("solver", ["default", "lift", "wmc"])
@pytest.mark.parametrize("head, body", [
    ("", "C(x), S(x, y), C(y)"),
    ("", "C(y), C(x), S(x, y)"),
    ("x, ", "C(x), S(x, y), C(y)"),
    ("y, ", "C(x), S(x, y), C(y), R(y)"),
])
def test_choice_joined_twice(solver, head, body):
    """
    Two atoms of a choice in a conjunction are of the same outcome, the
    equality of their variables: weighted model counting crashed on the
    selection of this equality over the join.
    """
    facts = {
        "S": [(.3, 0, 0), (.6, 0, 1), (.8, 1, 1), (.5, 2, 2), (.9, 2, 0)],
        "R": [(.4, 0), (.7, 2)],
    }
    p_s = {(x, y): p for p, x, y in facts["S"]}
    p_r = {(x,): p for p, x in facts["R"]}
    expected = {}
    for a in range(3):
        p = p_s.get((a, a), 0) / 3 * (p_r.get((a,), 0) if "R" in body else 1)
        if p > 0:
            key = (a,) if head else ()
            expected[key] = expected.get(key, 0) + p
    got = _solve_q(
        _solvers_by_name()[solver], facts,
        f"q({head}PROB) :- {body}", [(0,), (1,), (2,)],
    )
    assert got == pytest.approx(expected)


def test_probabilistic_facts_of_a_program_text():
    """Several probabilistic facts of a predicate written in the program
    make a relation of known columns, whose arity a query checks."""
    nl = NeurolangPDL()
    result = nl.execute_datalog_program(
        "0.5 :: p(1)\n0.2 :: p(2)\nq(x) :- p(x)\nans(x, PROB) :- q(x)"
    )
    rows = result.as_pandas_dataframe().itertuples(index=False, name=None)
    assert set(rows) == {(1, 0.5), (2, 0.2)}


@pytest.mark.parametrize("facts", [1, 2, 3])
def test_probabilistic_facts_submitted_one_at_a_time(facts):
    """The facts of a predicate written in separate submissions, as in the
    REPL, are the relation of the facts of one program, whatever their
    number: a query on them failed with an AttributeError."""
    expected = [(1, 0.5), (2, 0.2), (3, 0.9)][:facts]
    statements = [f"{p} :: p({x})" for x, p in expected]
    one_by_one = NeurolangPDL()
    for statement in statements:
        one_by_one.execute_datalog_program(statement)
    together = NeurolangPDL()
    together.execute_datalog_program("\n".join(statements))
    program = "ans(x, pr) :- PROB[p(x)] = pr"
    for nl in (one_by_one, together):
        assert set(map(tuple, nl.execute_datalog_program(program))) == set(
            expected
        )


@pytest.mark.parametrize("solver", ["default", "wmc"])
@pytest.mark.parametrize("facts, expected", [
    ("1::p('a')", {("a", 1.)}),
    ("1::p('a')\n1::p('b')", {("a", 1.), ("b", 1.)}),
    ("0::p('a')\n1::p('b')", {("b", 1.)}),
    ("1/3::p('a')", {("a", 1 / 3)}),
    ("1/3::p('a')\n1 - 0.5 * 0.5::p('b')", {("a", 1 / 3), ("b", .75)}),
    ("1.0 ^ p('a')", {("a", 1.)}),
    ("1 ^ p('a')", {("a", 1.)}),
    ("1/4 ^ p('a')\n3/4 ^ p('b')", {("a", .25), ("b", .75)}),
    ("b('a')\np(x)::1 :- b(x)", {("a", 1.)}),
])
def test_probabilities_written_as_integers_or_arithmetic(
    facts, expected, solver
):
    nl = NeurolangPDL(**_solvers_by_name()[solver])

    res = nl.execute_datalog_program(
        facts + "\nh(x, PROB) :- p(x)\nans(x, p) :- h(x, p), (p > 0)"
    )

    assert len(res) == len(expected)
    assert_almost_equal(res, expected)


def test_certain_facts_joined_with_themselves():
    """The default solvers count the models of this query."""
    res = NeurolangPDL().execute_datalog_program(
        "1::e(1, 2)\n1::e(2, 3)\nans(PROB) :- e(x, y), e(y, z)"
    )
    assert_almost_equal(res, {(1.,)})


@pytest.mark.parametrize("fact", ["p(0.5, 'c')", "0.5::p('b')"])
def test_a_fact_added_to_a_choice_of_one_fact(fact):
    """It is refused, and the program is as it was."""
    nl = NeurolangPDL()
    nl.execute_datalog_program("1 ^ p('a')")
    with pytest.raises(NeuroLangException):
        nl.execute_datalog_program(fact)
    res = nl.execute_datalog_program("ans(x, PROB) :- p(x)")
    assert_almost_equal(res, {("a", 1.)})


def test_certain_facts_joined_with_uncertain_ones():
    nl = NeurolangPDL()

    res = nl.execute_datalog_program(
        "1::p('a')\n1::p('b')\n0.5::q('a')\n1/4::q('b')\n"
        "ans(PROB) :- p(x), q(x)"
    )

    assert len(res) == 1
    assert_almost_equal(res, {(1 - .5 * .75,)})


@pytest.mark.parametrize("solver", ["default", "wmc"])
@pytest.mark.parametrize("empty", [[], pd.DataFrame(columns=["a"])])
def test_empty_deterministic_relation(solver, empty):
    """An empty relation has the arity of its atoms: ~t(0) holds, and
    t(y) does not."""
    from ..probabilistic_frontend import (
        wmc_solve_marg_query,
        wmc_solve_succ_query,
    )

    solvers = {} if solver == "default" else dict(
        probabilistic_solvers=(wmc_solve_succ_query,),
        probabilistic_marg_solvers=(wmc_solve_marg_query,),
    )
    nl = NeurolangPDL(**solvers)
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, 0), (0.5, 1), (0.5, 2), (0.5, 3)], name="r"
    )
    nl.add_tuple_set(empty, name="t")
    nl.execute_datalog_program(
        "a(PROB) :- r(x), ~t(0)\n"
        "b(PROB) :- r(x), t(y), (x < y), ~t(0)"
    )
    solution = nl.solve_all()
    assert solution["a"].as_pandas_dataframe().iloc[0, 0] == pytest.approx(
        1 - 0.5 ** 4
    )
    assert "b" not in solution or solution["b"].is_empty()


def test_the_rules_of_the_magic_sets_rewriting_are_not_warned_about():
    """The rules of the magic-sets rewriting name their predicates after
    the adorned ones (``p^bf_0``): they are not the visitor's, nor
    predicates without rules to tell about."""
    import warnings

    from nl_expr.logic import Implication

    nl = NeurolangPDL()
    x = Symbol("x")
    rule = Implication(Symbol("q")(x), Symbol("p^bf_0")(x))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nl.program_ir.walk(rule)
    assert not [w for w in caught if "symbol table" in str(w.message)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nl.program_ir.walk(Implication(Symbol("q2")(x), Symbol("p")(x)))
    assert [w for w in caught if "symbol table" in str(w.message)]


def test_probabilistic_facts_of_values_of_several_types():
    """The column of `r` has ints, strs and a float: the joins of its
    relations, whose types are inferred from a tuple of each, do not
    have to unify their types."""
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.2, 1), (0.3, "b"), (0.4, 2.5), (0.5, "d")], name="r"
    )
    result = nl.execute_datalog_program(
        "ans(PROB) :- r(x), r(y), (x != y)"
    )
    # 1 - P[no fact] - P[exactly one fact]
    assert result.as_pandas_dataframe().iloc[0, 0] == pytest.approx(
        1 - 0.168 - 0.394
    )


@pytest.mark.parametrize("query, without", [
    ("ans(s) :- study(s), exists(t; mentions(s, t))",
     "ans(s) :- study(s), mentions(s, t)"),
    ("ans(s) :- exists(t; mentions(s, t))", "ans(s) :- mentions(s, t)"),
    ("ans(s) :- exists(t; mentions(s, t), (t == 'x'))",
     "ans(s) :- mentions(s, 'x')"),
    ("ans(s) :- study(s), exists(t, u; mentions(s, t), mentions(u, t))",
     "ans(s) :- study(s), mentions(s, t), mentions(u, t)"),
    ("ans(s) :- study(s), ~exists(t; mentions(s, t))",
     "m(s) :- mentions(s, t)\nans(s) :- study(s), ~m(s)"),
    ("ans(count(s)) :- exists(t; mentions(s, t))",
     "ans(count(s)) :- mentions(s, t)"),
])
def test_exists_in_the_rule_of_the_query(query, without):
    """``exists(t; ...)`` in the query's own rule: the variables of its
    body out of the head, as in the same rule written without it."""
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",)], name="study")
    nl.add_tuple_set([("a", "x"), ("c", "y")], name="mentions")
    with nl.scope:
        expected = set(nl.execute_datalog_program(without))
    assert expected
    assert set(nl.execute_datalog_program(query)) == expected


CHOICE_FACTS = {"a": 0.3, "b": 0.5, "c": 0.2}
FACT_PROBABILITIES = {"a": 0.6, "c": 0.4}


@pytest.mark.parametrize("facts", (
    "0.3 ^ choice('a').\n0.7 ^ choice('b').",
    "0.3 ^ choice('a').\n0.5 ^ choice('b').\n0.2 ^ choice('c')."
))
def test_choice_facts_of_one_predicate(facts):
    """Facts ``p ^ choice(v)`` are the alternatives of one choice."""
    nl = NeurolangPDL()
    nl.execute_datalog_program(
        facts + "\nq(x, p) :- PROB[choice(x)] = p"
    )
    found = dict(
        tuple(r) for r in nl.solve_all()["q"].as_pandas_dataframe().values
    )
    expected = {
        v: float(p) for p, v in (
            (f.split(" ^ ")[0], f.split("'")[1]) for f in facts.split("\n")
        )
    }
    assert found == pytest.approx(expected)


def test_choice_facts_against_the_possible_worlds():
    """P[choice(x) and f(x)] with a choice given by facts and independent
    facts, by the lifted solvers, against the enumeration of the worlds."""
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
    nl.add_probabilistic_facts_from_tuples(
        [(p, v) for v, p in FACT_PROBABILITIES.items()], name="f"
    )
    nl.execute_datalog_program(
        "\n".join(f"{p} ^ choice('{v}')." for v, p in CHOICE_FACTS.items())
        + "\nq(x, p) :- PROB[choice(x), f(x)] = p"
    )
    found = {
        r[0]: r[1] for r in nl.solve_all()["q"].as_pandas_dataframe().values
    }
    expected = {}
    for chosen, p_choice in CHOICE_FACTS.items():
        for present in itertools.product((False, True), repeat=2):
            world = dict(zip(FACT_PROBABILITIES, present))
            p = p_choice
            for v, is_present in world.items():
                q = FACT_PROBABILITIES[v]
                p *= q if is_present else 1 - q
            if world.get(chosen):
                expected[chosen] = expected.get(chosen, 0) + p
    assert found == pytest.approx(expected)


def test_choice_facts_must_sum_to_one():
    nl = NeurolangPDL()
    with pytest.raises(DistributionDoesNotSumToOneError):
        nl.execute_datalog_program(
            "0.3 ^ choice('a').\n0.3 ^ choice('b')."
        )


@pytest.mark.parametrize("program, value", [
    ("1.5 :: p('a').", "1.5"),
    ("-0.5 :: p('a').", "-0.5"),
    ("0.5 :: p('a').\n1.5 :: p('b').", "1.5"),
    ("b('a', 1.5).\np(x) :: w :- b(x, w).", "1.5"),
    ("b('a', -0.5).\np(x) :: w :- b(x, w).", "-0.5"),
    ("b('a', 0.5).\nb('b', 1.5).\np(x) :: w :- b(x, w).", "1.5"),
    ("1.5 ^ p('a').\n-0.5 ^ p('b').", "1.5"),
    ("b('a', 1.5).\nb('b', -0.5).\np(x) ^ w :- b(x, w).", "1.5"),
    ("2 :: p('a').", "2.0"),
    ("-1 :: p('a').", "-1.0"),
    ("3/2 :: p('a').", "1.5"),
    ("2 :: p('a').\n1 :: p('b').", "2.0"),
])
def test_probability_out_of_range(program, value):
    nl = NeurolangPDL()
    with pytest.raises(
        MalformedProbabilisticTupleError, match=f"`p` .* {value}"
    ):
        nl.execute_datalog_program(program + "\nans(x, PROB) :- p(x).")


@pytest.mark.parametrize("add, tuples", [
    ("add_probabilistic_facts_from_tuples", [(2, "a")]),
    ("add_probabilistic_facts_from_tuples", [(.5, "a"), (1.001, "b")]),
    ("add_probabilistic_facts_from_tuples", [(.5, "a"), (np.nan, "b")]),
    ("add_probabilistic_facts_from_tuples",
     pd.DataFrame({"w": [.5, 1.001], "x": ["a", "b"]})),
    ("add_probabilistic_choice_from_tuples", [(1.5, "a"), (-.5, "b")]),
])
def test_probability_out_of_range_of_added_tuples(add, tuples):
    """The relation is not added; the program can still be queried."""
    nl = NeurolangPDL()
    with pytest.raises(MalformedProbabilisticTupleError, match="`p` "):
        getattr(nl, add)(tuples, name="p")
    assert_almost_equal(
        nl.execute_datalog_program("0.5 :: q('a').\nans(x, PROB) :- q(x)."),
        {("a", .5)}
    )


def test_probability_out_of_range_of_a_fact_is_not_kept():
    """A probability is in [0, 1] up to rounding, as the sum of those of a
    choice, and a refused fact leaves the program as it was."""
    nl = NeurolangPDL()
    nl.execute_datalog_program(f"{1 + 1e-9} :: p('a').")
    for facts in ("1.5 :: p('b').", "1.5 :: r('a').\n0.5 :: r('b')."):
        with pytest.raises(MalformedProbabilisticTupleError):
            nl.execute_datalog_program(facts)
    assert_almost_equal(
        nl.execute_datalog_program("ans(x, PROB) :- p(x)."), {("a", 1.)}
    )


def test_probability_below_zero_by_rounding():
    """1 - 1 of single-precision numbers is a 0, as 1 + 1e-9 is a 1."""
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(-float(np.finfo(np.float32).eps), "a"), (.5, "b")], name="p"
    )
    assert_almost_equal(
        nl.execute_datalog_program("ans(x, PROB) :- p(x)."), {("b", .5)}
    )


@pytest.mark.parametrize("program, repeated", [
    ("0.9 :: p('a').\n0.8 :: p('a').\nans(PROB) :- p('a').", ("a",)),
    ("0.9 :: p('a', 1).\n0.8 :: p('a', 1).\n0.8 :: p('a', 2).\n"
     "ans(PROB) :- p('a', 1).", ("a", 1)),
    ("0.9 :: p.\n0.8 :: p.\nans(PROB) :- p().", ()),
    ("0.4 ^ p('a').\n0.6 ^ p('a').\nans(PROB) :- p('a').", ("a",)),
    ("b('v', 1.0).\nb('v', 2.0).\np(x) :: exp(-d) :- b(x, d).\n"
     "ans(PROB) :- p('v').", ("v",)),
    ("b('v', 0.4).\nb('v', 0.6).\np(x) ^ w :- b(x, w).\n"
     "ans(PROB) :- p('v').", ("v",)),
])
def test_tuple_of_several_probabilities(program, repeated):
    nl = NeurolangPDL()
    with pytest.raises(
        RepeatedTuplesInProbabilisticRelationError,
        match=re.escape(f"`p` has the tuple {repeated} ")
    ):
        nl.execute_datalog_program(program)


@pytest.mark.parametrize("add", [
    "add_probabilistic_facts_from_tuples",
    "add_probabilistic_choice_from_tuples",
])
def test_added_tuple_of_several_probabilities(add):
    nl = NeurolangPDL()
    with pytest.raises(
        RepeatedTuplesInProbabilisticRelationError,
        match=re.escape("`p` has the tuple ('a',) ")
    ):
        getattr(nl, add)([(.4, "a"), (.6, "a")], name="p")


def test_added_tuple_of_several_probabilities_and_a_missing_value():
    """A NaN is not equal to itself, but the tuple is the same."""
    with pytest.raises(
        RepeatedTuplesInProbabilisticRelationError,
        match=re.escape("`p` has the tuple (1.0, nan) ")
    ):
        NeurolangPDL().add_probabilistic_facts_from_tuples(
            [(.4, 1., np.nan), (.5, 1., np.nan)], name="p"
        )


def test_no_check_of_the_tuples_of_a_choice_rule():
    nl = NeurolangPDL(check_qbased_pfact_tuple_unicity=False)
    res = nl.execute_datalog_program(
        "b('a', 0.3).\nb('a', 0.7).\np(x) ^ w :- b(x, w).\n"
        "ans(PROB) :- p('a')."
    )
    assert_almost_equal(res, {(1.,)})


def test_fact_repeated_in_another_submission():
    """The same fact again is the same tuple; with another probability it is
    refused, and the program is as it was."""
    nl = NeurolangPDL()
    nl.execute_datalog_program("0.9 :: p('a').")
    nl.execute_datalog_program("0.9 :: p('a').")
    with pytest.raises(RepeatedTuplesInProbabilisticRelationError):
        nl.execute_datalog_program("0.8 :: p('a').")
    assert_almost_equal(
        nl.execute_datalog_program("ans(x, PROB) :- p(x)."), {("a", .9)}
    )


def _indications():
    """`succeeds(d, m)` probabilistic and `indication(k, d, m)`
    deterministic: m3 has no indication, m4 no probability, and the
    indication (a, m2) has two rows."""
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a", "m1"), (0.4, "a", "m2"), (0.2, "a", "m3"),
         (0.3, "b", "m1")],
        name="succeeds",
    )
    nl.add_tuple_set(
        [("x", "a", "m1"), ("y", "a", "m2"), ("y2", "a", "m2"),
         ("z", "b", "m1"), ("w", "a", "m4")],
        name="indication",
    )
    return nl


@pytest.mark.parametrize("comparison, expected", [
    ("(d == 'a')", {(0.7,)}),
    ("('a' == d)", {(0.7,)}),
    ("(d == d)", {(0.7,)}),
    ("(d != 'b')", {(0.7,)}),
    ("(d == 'b')", set()),
    ("(d != 'a')", set()),
])
def test_comparison_of_the_head_constant_in_a_probabilistic_rule(
    comparison, expected
):
    """
    The constant of `PROB[ind('a')]` substituted for `d` turns the
    comparison into one of two constants, as `'a' == 'a'`, which is
    true and dropped, or false, and the rule then gives nothing, as for
    a drug without indications. P(ind(a)) = 1 - (1 - 0.5)(1 - 0.4).
    """
    nl = _indications()
    res = nl.execute_datalog_program(
        "ind(d) :- succeeds(d, m), indication(k, d, m), " + comparison +
        "\nans(p) :- PROB[ind('a')] = p"
    )
    assert {
        tuple(round(v, 6) for v in row) for row in res.to_unnamed()
    } == expected


@pytest.mark.parametrize("drug, expected", [("a", 0.7), ("b", 0.3)])
def test_comparison_of_the_head_constant_in_a_union(drug, expected):
    """The rule whose comparison is false for the query's constant is a
    false disjunct, removed; the other gives the probability."""
    nl = _indications()
    res = nl.execute_datalog_program(
        "ind(d) :- succeeds(d, m), indication(k, d, m), (d == 'a')\n"
        "ind(d) :- succeeds(d, m), (d == 'b')\n"
        f"ans(p) :- PROB[ind('{drug}')] = p"
    )
    (p,), = res.to_unnamed()
    assert p == pytest.approx(expected)


def test_equality_of_a_variable_with_itself_in_a_deterministic_rule():
    """`d == d` is true: substituting d for d in the rule looped."""
    nl = _indications()
    res = nl.execute_datalog_program(
        "ind(d, k) :- indication(k, d, m), (d == d)\nans(k) :- ind('a', k)"
    )
    assert set(res.to_unnamed()) == {("w",), ("x",), ("y",), ("y2",)}


def test_head_constant_of_a_rule_with_a_wide_deterministic_atom():
    """
    `ind(d) :- succeeds(d, m), indication(c₁, …, c₁₀, d, m, c₁₁, …, c₂₀)`
    queried as `PROB[ind('a')]`: the 20 existential columns of the
    deterministic atom made pushing the existentials down take 2²⁰
    walks. The probability is that of the unbound query's row for 'a'
    and that of the possible worlds where ind('a') holds.
    """
    facts = [
        (0.5, "a", "m1"), (0.4, "a", "m2"), (0.2, "a", "m3"),
        (0.3, "b", "m1"),
    ]
    indications = [("a", "m1"), ("a", "m2"), ("a", "m2"), ("b", "m1"),
                   ("a", "m4")]
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(facts, name="succeeds")
    nl.add_tuple_set(
        [
            tuple(f"{i}c{j}" for j in range(10)) + (d, m) +
            tuple(f"{i}e{j}" for j in range(10))
            for i, (d, m) in enumerate(indications)
        ],
        name="indication",
    )
    columns = ", ".join(f"c{j}" for j in range(10))
    extra = ", ".join(f"e{j}" for j in range(10))
    rule = (
        f"ind(d) :- succeeds(d, m), indication({columns}, d, m, {extra})\n"
    )
    with nl.scope:
        bound = nl.execute_datalog_program(
            rule + "ans(p) :- PROB[ind('a')] = p"
        )
    unbound = nl.execute_datalog_program(
        rule + "ans(d, p) :- PROB[ind(d)] = p"
    )
    brute_force = 0.
    for world in itertools.product((True, False), repeat=len(facts)):
        weight = np.prod([
            p if true else 1 - p for true, (p, _, _) in zip(world, facts)
        ])
        if any(
            true and (d, m) in indications and d == "a"
            for true, (_, d, m) in zip(world, facts)
        ):
            brute_force += weight
    (p_bound,), = bound.to_unnamed()
    unbound_row = dict(unbound.to_unnamed())
    assert p_bound == pytest.approx(brute_force)
    assert unbound_row["a"] == pytest.approx(brute_force)
    assert unbound_row["b"] == pytest.approx(0.3)


def _chain_program(n, cpts):
    """A Bayesian chain x0 -> x1 -> ... of binary variables with one
    exclusive choice per row of each conditional probability table."""
    lines = []
    for i, ((p0,), rows) in enumerate(cpts):
        if i == 0:
            lines += [f"{p0} ^ c0('T')", f"{1 - p0} ^ c0('F')", "x0(v) :- c0(v)"]
            continue
        for parent, p in zip("FT", rows):
            lines += [
                f"{p} ^ c{i}{parent}('T')", f"{1 - p} ^ c{i}{parent}('F')",
                f"x{i}(v) :- x{i - 1}('{parent}'), c{i}{parent}(v)",
            ]
    return "\n".join(lines)


def test_chain_of_choices_marginal_is_exact():
    """x2 = T with x0 -> x1 -> x2 a chain of exclusive choices: the
    conjunction of its lifted clauses is too large for inclusion-exclusion,
    which used to run for hours; the lifted solver refuses it and weighted
    model counting answers it, as the enumeration of the joint does."""
    cpts = [((0.94,), None), ((0,), (0.59, 0.53)), ((0,), (0.85, 0.75))]
    p0, (y_f, y_t), (o_f, o_t) = 0.94, (0.59, 0.53), (0.85, 0.75)
    expected = sum(
        (p0 if g == "T" else 1 - p0)
        * ((y_t if g == "T" else y_f) if y == "T"
           else 1 - (y_t if g == "T" else y_f))
        * ((o_t if y == "T" else o_f) if o == "T"
           else 1 - (o_t if y == "T" else o_f))
        for g, y, o in itertools.product("TF", repeat=3) if o == "T"
    )
    program = _chain_program(3, cpts) + "\nans(p) :- PROB[x2('T')] = p"
    nl = NeurolangPDL()
    with nl.scope:
        result = nl.execute_datalog_program(program)
    assert [tuple(r) for r in result] == [pytest.approx((expected,))]


def _random_network(rng, n, max_parents=1):
    """A random Bayesian network of `n` binary variables, each with at most
    `max_parents` parents before it, with one exclusive choice per row of
    each probability table, as `_chain_program` writes them: its program
    and its joint distribution, a function from an assignment to a
    probability."""
    parents = [()] + [
        tuple(sorted(int(p) for p in rng.choice(
            i, size=min(i, int(rng.integers(max_parents + 1))), replace=False
        )))
        for i in range(1, n)
    ]
    tables = [
        {
            "".join(pv): round(float(rng.uniform(.05, .95)), 2)
            for pv in itertools.product("FT", repeat=len(ps))
        }
        for ps in parents
    ]
    lines = []
    for i, (ps, table) in enumerate(zip(parents, tables)):
        for pv, p in table.items():
            lines += [f"{p} ^ c{i}{pv}('T')", f"{round(1 - p, 2)} ^ c{i}{pv}('F')"]
            body = [f"x{q}('{v}')" for q, v in zip(ps, pv)] + [f"c{i}{pv}(v)"]
            lines.append(f"x{i}(v) :- {', '.join(body)}")

    def joint(world):
        probability = 1.
        for i, (ps, table) in enumerate(zip(parents, tables)):
            p = table["".join(world[q] for q in ps)]
            probability *= p if world[i] == "T" else round(1 - p, 2)
        return probability

    return "\n".join(lines), joint


def _lifted_network_query(seed, n, max_parents):
    """A random query P[event // evidence] on a random network, by the
    lifted solvers alone, None if they decline it, and its value by the
    enumeration of the joint."""
    rng = np.random.default_rng(seed)
    program, joint = _random_network(rng, n, max_parents)
    nodes = rng.permutation(n)[:1 + int(rng.integers(min(n, 3)))]
    values = {int(i): "T" if rng.random() < .5 else "F" for i in nodes}
    event = dict(list(values.items())[:1])
    evidence = dict(list(values.items())[1:])

    def probability(assignment):
        return sum(
            joint(world) for world in itertools.product("TF", repeat=n)
            if all(world[i] == v for i, v in assignment.items())
        )

    expected = probability({**event, **evidence}) / probability(evidence)
    atoms = lambda a: ", ".join(f"x{i}('{v}')" for i, v in a.items())
    condition = f" // {atoms(evidence)}" if evidence else ""
    nl = NeurolangPDL(
        probabilistic_solvers=(
            small_dichotomy_theorem_based_solver.solve_succ_query,
            dalvi_suciu_lift.solve_succ_query,
        ),
        probabilistic_marg_solvers=(
            small_dichotomy_theorem_based_solver.solve_marg_query,
            dalvi_suciu_lift.solve_marg_query,
        ),
    )
    try:
        with nl.scope:
            result = nl.execute_datalog_program(
                program + f"\nans(p) :- PROB[{atoms(event)}{condition}] = p"
            )
    except UnsupportedSolverError:
        return None, expected
    return [tuple(r) for r in result], expected


@pytest.mark.parametrize("seed", range(12))
def test_random_tree_networks_lifted_are_exact(seed):
    """A random query on a random tree network of two or three variables
    is answered by the lifted solvers, as the enumeration of the joint."""
    result, expected = _lifted_network_query(seed, 2 + seed % 2, 1)
    assert result == [pytest.approx((expected,))]


@pytest.mark.parametrize("seed", range(16))
def test_random_networks_lifted_are_exact_or_declined(seed):
    """A random query on a random network of two to five variables with up
    to two parents per variable is declined by the lifted solvers, or
    answered as the enumeration of the joint."""
    result, expected = _lifted_network_query(seed, 2 + seed % 4, 2)
    assert result is None or result == [pytest.approx((expected,))]


def test_chain_given_its_root_is_lifted():
    """P[x6 = T // x0 = T] on the chain x0 -> ... -> x6: the joint unfolds
    into 64 conjunctions, half of which select x0 = F, which the
    asserted x0 = T makes false before the budget of the normal forms."""
    rng = np.random.default_rng(0)
    cpts = [((0.6,), None)] + [
        ((0,), tuple(round(float(p), 2) for p in rng.uniform(.1, .9, 2)))
        for _ in range(6)
    ]

    def probability(world):
        p = cpts[0][0][0] if world[0] == "T" else 1 - cpts[0][0][0]
        for i in range(1, 7):
            p_t = cpts[i][1]["FT".index(world[i - 1])]
            p *= p_t if world[i] == "T" else 1 - p_t
        return p

    worlds = [w for w in itertools.product("TF", repeat=7) if w[0] == "T"]
    expected = sum(probability(w) for w in worlds if w[6] == "T") / sum(
        probability(w) for w in worlds
    )
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
    with nl.scope:
        result = nl.execute_datalog_program(
            _chain_program(7, cpts) + "\nans(p) :- PROB[x6('T') // x0('T')] = p"
        )
    assert [tuple(r) for r in result] == [pytest.approx((expected,))]


def test_chain_given_its_root_by_conditioning():
    """P[x7 = T // x0 = T] on a chain of 8 variables: the nodes between
    use the table of x0, and are no views; conditioned on x0 = T, x0 is
    the relation of T, and the parent of x7 is a view."""
    rng = np.random.default_rng(2)
    cpts = [((0.6,), None)] + [
        ((0,), tuple(round(float(p), 2) for p in rng.uniform(.1, .9, 2)))
        for _ in range(7)
    ]
    x = 0.6
    for i in range(1, 8):
        y_f, y_t = cpts[i][1]
        x = y_t if i == 1 else x * y_t + (1 - x) * y_f
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
    with nl.scope:
        result = nl.execute_datalog_program(
            _chain_program(8, cpts) + "\nans(p) :- PROB[x7('T') // x0('T')] = p"
        )
    assert [tuple(r) for r in result] == [pytest.approx((x,))]


def test_query_rejected_at_translation_leaves_no_rule_of_its_program():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,)], name="roll")
    with pytest.raises(ForbiddenExpressionError):
        nl.execute_datalog_program(
            "p(x) :- roll(x)\nans(e) :- ~EXPECT[x; roll(x)] = e"
        )
    assert "p" not in nl.symbols


class MaxProduct(Evaluate):
    """The probability of the most probable derivation."""

    @add_match(Fact)
    def fact(self, fact):
        return fact.probability

    @add_match(Conjunction)
    def times(self, conjunction):
        values = [self.walk(formula) for formula in conjunction.formulas]
        return None if None in values else math.prod(values)

    @add_match(Disjunction)
    def plus(self, disjunction):
        values = [self.walk(formula) for formula in disjunction.formulas]
        kept = [value for value in values if value is not None]
        return max(kept) if kept else None


def test_inference_semiring_of_recursive_query_is_pluggable():
    """The solver evaluates in the semiring given, not in the SDDs."""
    nl = NeurolangPDL(
        probabilistic_solvers=(partial(
            weighted_model_counting.solve_succ_query,
            semiring=MaxProduct
        ),),
        probabilistic_marg_solvers=(
            weighted_model_counting.solve_marg_query,
        ),
    )
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "a", "b"), (.6, "b", "c"), (.7, "a", "c")], name="edge"
    )
    result = nl.execute_datalog_program("""
        path(x, y) :- edge(x, y)
        path(x, y) :- edge(x, z), path(z, y)
        ans(x, y, PROB) :- path(x, y)
    """)
    assert {(x, y): p for x, y, p in result} == pytest.approx(
        {("a", "b"): .5, ("b", "c"): .6, ("a", "c"): .7}
    )


def test_recursive_query_alone_is_solved_by_weighted_model_counting():
    """The lifted solver declines the recursive query at once; the queries
    next to it are not sent to weighted model counting."""
    calls = []

    def traced(name, solver):
        def solve(query, *args, **kwargs):
            calls.append((name, query.consequent.functor.name))
            return solver(query, *args, **kwargs)
        return solve

    nl = NeurolangPDL(
        probabilistic_solvers=(
            traced("lifted", dalvi_suciu_lift.solve_succ_query),
            traced("wmc", weighted_model_counting.solve_succ_query),
        ),
        probabilistic_marg_solvers=(
            dalvi_suciu_lift.solve_marg_query,
            weighted_model_counting.solve_marg_query,
        ),
    )
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "a", "b"), (.6, "b", "c")], name="edge"
    )
    nl.add_probabilistic_facts_from_tuples([(.3, "a"), (.2, "b")], name="r")
    with nl.scope:
        nl.execute_datalog_program(
            "path(x, y) :- edge(x, y)\n"
            "path(x, y) :- edge(x, z), path(z, y)\n"
            "reach(x, y, PROB) :- path(x, y)\n"
            "easy(x, PROB) :- r(x)"
        )
        solved = nl.solve_all()
    assert ("wmc", "reach") in calls
    assert ("wmc", "easy") not in calls
    assert {(x, y): p for x, y, p in solved["reach"]} == pytest.approx(
        {("a", "b"): .5, ("b", "c"): .6, ("a", "c"): .3}
    )
    assert dict(solved["easy"].to_unnamed()) == pytest.approx(
        {"a": .3, "b": .2}
    )


def test_views_nested_deeper_than_the_recursion_limit_are_declined(
    recursion_limit
):
    """A non-recursive program that cannot be flattened is not a decline of
    the solver: the error reaches the user."""
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(.5, 1), (.5, 2)], name="p")
    depth = recursion_limit // 2
    views = "".join(f"v{i}(x) :- v{i - 1}(x)\n" for i in range(1, depth))
    with pytest.raises(UnsupportedProgramError, match="nested deeper"):
        nl.execute_datalog_program(
            f"v0(x) :- p(x)\n{views}ans(x, PROB) :- v{depth - 1}(x)"
        )


def test_solver_that_declines_a_query_does_not_solve_the_others_again():
    """
    A query a solver declines falls to the next solver, the queries it
    solved are not solved again: the solvers are tried by query.
    """
    calls = []

    def traced(name, solver):
        def solve(query, *args, **kwargs):
            calls.append((name, query.consequent.functor.name))
            return solver(query, *args, **kwargs)
        return solve

    nl = NeurolangPDL(
        probabilistic_solvers=(
            traced("lifted", dalvi_suciu_lift.solve_succ_query),
            traced("wmc", weighted_model_counting.solve_succ_query),
        ),
        probabilistic_marg_solvers=(
            dalvi_suciu_lift.solve_marg_query,
            weighted_model_counting.solve_marg_query,
        ),
    )
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.2, 2)], name="r")
    nl.add_probabilistic_facts_from_tuples([(0.3, 1, 2), (0.6, 2, 1)], name="s")
    nl.add_probabilistic_facts_from_tuples([(0.4, 1), (0.9, 2)], name="t")
    with nl.scope:
        nl.execute_datalog_program(
            "easy(x, PROB) :- r(x), s(x, y)\n"
            "hard(PROB) :- r(x), s(x, y), t(y)"
        )
        easy = nl.solve_all()["easy"]
    assert calls.count(("lifted", "easy")) == 1
    assert ("wmc", "easy") not in calls
    assert ("wmc", "hard") in calls
    assert dict(easy.to_unnamed()) == pytest.approx(
        {1: 0.5 * 0.3, 2: 0.2 * 0.6}
    )


def test_sdd_minimization_does_not_change_the_probabilities(monkeypatch):
    """Weighted model counting gives the same probabilities whether or not
    it minimises the decision diagram while compiling it."""
    from nl_expr.config import config

    rng = np.random.default_rng(0)
    facts = {
        "r": [(rng.uniform(), i) for i in range(10)],
        "s": [(rng.uniform(), i, j) for i, j in sorted(
            {(i, int(rng.integers(10))) for i in range(10)}
            | {(int(rng.integers(10)), i) for i in range(10)}
        )],
        "t": [(rng.uniform(), i) for i in range(10)],
    }
    created = []
    sdd_manager = weighted_model_counting.sdd.SddManager

    def recording_manager(**kwargs):
        created.append(kwargs["auto_gc_and_minimize"])
        return sdd_manager(**kwargs)

    monkeypatch.setattr(
        weighted_model_counting.sdd, "SddManager", recording_manager
    )
    previous = config.get("PROBABILISTIC_SOLVER", "sdd_minimization")
    probabilities = {}
    try:
        for minimize in ("False", "True"):
            config.set("PROBABILISTIC_SOLVER", "sdd_minimization", minimize)
            nl = NeurolangPDL(
                probabilistic_solvers=(
                    weighted_model_counting.solve_succ_query,
                ),
                probabilistic_marg_solvers=(
                    weighted_model_counting.solve_marg_query,
                ),
            )
            for name, rows in facts.items():
                nl.add_probabilistic_facts_from_tuples(rows, name=name)
            with nl.scope:
                result = nl.execute_datalog_program(
                    "ans(PROB) :- r(x), s(x, y), t(y)"
                )
            probabilities[minimize] = [tuple(row) for row in result]
    finally:
        config.set("PROBABILISTIC_SOLVER", "sdd_minimization", previous)
    assert created == [False, True]
    assert probabilities["True"] == [
        pytest.approx(row) for row in probabilities["False"]
    ]


def test_a_quantified_name_used_again_outside_its_quantifier():
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",)], name="u")
    nl.add_tuple_set([("b",)], name="w")

    res = nl.execute_datalog_program("ans(x) :- exists(x; w(x)), u(x)")

    assert set(res) == {("a",), ("b",)}


def test_a_quantified_name_in_a_quantifier_nested_in_another():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [("a", "b"), ("b", "a"), ("c", "c"), ("a", "a")], name="v"
    )
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="u")
    nl.add_tuple_set([("a",), ("d",)], name="t")

    res = nl.execute_datalog_program(
        "ans(x) :- exists(z; exists(x; v(x, 'b')), u(z)), t(x)"
    )

    assert set(res) == {("a",), ("d",)}


def test_negated_existential_of_a_non_empty_relation_gives_no_row():
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",)], name="u")
    nl.add_probabilistic_facts_from_tuples([(0.5, "a")], name="pr")
    res = nl.execute_datalog_program(
        "ans(x, PROB) :- pr(x), ~exists(w; u(w))"
    )
    assert len(res) == 0


def test_query_does_not_inspect_builtins_again():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.2, 2)], name="r")

    def query():
        with nl.scope:
            return nl.execute_datalog_program("ans(x, PROB) :- r(x), d(x)\n")

    query()
    NeurolangPDL()
    with mock.patch.object(
        type_system, "typing_callable_from_annotated_function",
        wraps=type_system.typing_callable_from_annotated_function,
    ) as inspected:
        assert len(query()) == 2
    inspected.assert_not_called()


_PR = "pr(x), "


@pytest.mark.parametrize("named_rule", [False, True])
@pytest.mark.parametrize(
    "bodies, expected",
    [
        ([_PR + "(x == 'a')", _PR + "(x == 'b')"], 0.65),
        ([_PR + "(x == 'a'), (x == 'b')"], None),
        ([_PR + "(x == 'a'), (x != 'b')"], 0.5),
        ([_PR + "(x == 'b'), (x > 'a')"], 0.3),
        ([_PR + "u(y), (x == 'a'), (y == 'b'), (x != y)"], 0.5),
        (
            [
                _PR + "(x == 'a'), (x == 'b')",
                _PR + "(x == 'a')",
            ],
            0.5,
        ),
        ([_PR + "(x == 'a'), (x == 'a')"], 0.5),
    ],
)
def test_equalities_to_constants(bodies, expected, named_rule):
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.3, "b")], name="pr"
    )
    nl.add_tuple_set([("a",), ("b",)], name="u")
    if named_rule:
        rules = [f"q(x) :- {body}" for body in bodies]
        rules.append("ans(PROB) :- q(x)")
    else:
        union = " | ".join(f"({body})" for body in bodies)
        rules = [f"ans(PROB) :- {union}"]

    result = nl.execute_datalog_program("\n".join(rules))

    rows = [tuple(row) for row in result]
    if expected is None:
        assert rows == []
    else:
        assert rows == [pytest.approx((expected,))]


_UNION = "((pr(x), (x == 'a')) | (pr(x), (x == 'b')))"
_Q = f"q(x) :- {_PR}(x == 'a')\nq(x) :- {_PR}(x == 'b')"
_R = "r(x) :- ps(x), pr('c')"


@pytest.mark.parametrize("named_rule", [False, True])
@pytest.mark.parametrize(
    "rules, head, body, expected",
    [
        (_Q, "PROB", "q(x), u(y)", [(0.65,)]),
        (_Q, "PROB", "(q(x)) // (q(x), u(x))", [(1.0,)]),
        (_Q, "PROB", "q(x), (x != 'c')", [(0.65,)]),
        (_Q, "x, PROB", "q(x), ps(x)", [("a", 0.2), ("b", 0.21)]),
        ("", "PROB", f"u(y), {_UNION}", [(0.65,)]),
        (
            "",
            "PROB",
            "u(x), ~pr(x), ((ps(x), (x == 'a')) | ch(x))",
            [(0.636,)],
        ),
        (
            _R,
            "PROB",
            "(ch(x), ~pr('b')) | ((x < 'b'), r(x), (x == 'c'))",
            [(0.7,)],
        ),
        ("", "x, PROB", "pr(x), (x == 'a'), (x == 'b')", []),
        (
            "",
            "PROB",
            "(pr(x), pt(x, y), ps(y)) "
            "| (pt(x, y), ch(x), (x == 'a'), (x != 'b'))",
            [(0.2134272,)],
        ),
        (
            "",
            "PROB",
            "ps(x), (x == y), ch(x), (y == 'b'), "
            "((ct(x, y), (x == 'a')) | (ps('b'), ch(y), (y == 'a')))",
            [],
        ),
    ],
)
def test_queries_over_equalities_to_constants(
    rules, head, body, expected, named_rule
):
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.3, "b"), (0.6, "c")], name="pr"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.4, "a"), (0.7, "b")], name="ps"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.2, "a", "a"), (0.4, "b", "a"), (0.6, "b", "b")], name="pt"
    )
    nl.add_probabilistic_choice_from_tuples(
        [(0.2, "a"), (0.5, "b"), (0.3, "c")], name="ch"
    )
    nl.add_probabilistic_choice_from_tuples(
        [(0.25, "a", "b"), (0.75, "b", "b")], name="ct"
    )
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="u")
    if named_rule:
        columns = head.replace("PROB", "p")
        program = (
            f"{rules}\nw({head}) :- {body}\nans({columns}) :- w({columns})"
        )
    else:
        program = f"{rules}\nans({head}) :- {body}"

    result = nl.execute_datalog_program(program)

    rows = sorted(tuple(row) for row in result)
    assert rows == [pytest.approx(row) for row in expected]


def test_session_symbol_in_aggregation_and_probabilistic_queries():
    nl = NeurolangPDL()
    nl.add_tuple_set([("a", 1), ("a", 2), ("b", 5)], name="e")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.3, "b")], name="pr"
    )
    nl.add_symbol("a", name="k")
    res = nl.execute_datalog_program("ans(x, sum(y)) :- e(x, y), (x == k)")
    assert set(res) == {("a", 3)}
    res = nl.execute_datalog_program("ans(PROB) :- pr(x), (x == k)")
    assert_almost_equal(res, {(0.5,)})
    assert len(res) == 1


@pytest.mark.parametrize(
    "name, query, expected",
    [
        ("x", "ans(x, PROB) :- pr(x)", {("a", 0.5)}),
        ("x", "ans(x, PROB) :- pr(x) // pr(x)", {("a", 1.0)}),
        ("x", "ans(x, sum(y)) :- e(x, y)", {("a", 3)}),
        ("y", "ans(x, sum(y)) :- e(x, y)", {("a", 3), ("b", 5)}),
        ("y", "ans(x, total(y)) :- e(x, y)", {("a", 3), ("b", 5)}),
        ("k", "ans(k, PROB) :- pr(x), (x == k)", {("a", 0.5)}),
        ("k", "h(k, PROB) :- pr(k)\nans(x, y) :- h(x, y)", {("a", 0.5)}),
        (
            "k",
            "h(k) :: max(y / 10) :- e(k, y)\nans(x, PROB) :- h(x)",
            {("a", 0.2)},
        ),
        ("k", "h(x) :: max(k) :- w(x, k)\nans(x, PROB) :- h(x)",
         {("a", 0.4), ("b", 0.5)}),
        ("k", "h(x) :: percentile(k, 50) :- w(x, k)\nans(x, PROB) :- h(x)",
         {("a", 0.3), ("b", 0.5)}),
    ],
)
def test_session_constant_in_a_head_that_computes_a_term(
    name, query, expected
):
    """It is its value, but for the variable that is aggregated."""
    nl = NeurolangPDL()
    nl.add_tuple_set([("a", 1), ("a", 2), ("b", 5)], name="e")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.3, "b")], name="pr"
    )
    nl.add_tuple_set([("a", .2), ("a", .4), ("b", .5)], name="w")
    nl.add_symbol(sum, name="total")
    nl.add_symbol("a", name=name)

    res = nl.execute_datalog_program(query)

    assert_almost_equal(res, expected)
    assert len(res) == len(expected)


@pytest.mark.parametrize("program", [
    "ans(x, u) :- PROB[p(x), (max(x) > 1)] = u",
    "ans(e) :- EXPECT[max(x); p(x)] = e",
    "ans(x, PROB) :- p(x) // (d(x), (max(x) > 1))",
    "(d(x), (max(x) > 1)) -: c(x)\nans(x) :- c(x)",
])
def test_aggregate_inside_an_event_refused(program):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.4, 2)], name="p")
    with pytest.raises(ForbiddenExpressionError, match="max is an aggregate"):
        nl.execute_datalog_program(program)


@pytest.mark.parametrize("as_rule", [False, True])
@pytest.mark.parametrize(
    "head, body, expected",
    [
        ("u, one", "PROB[pr(one)] = u", {(0.5, 1)}),
        ("u", "PROB[pr(one)] = u, d(x, one)", {(0.5,)}),
        ("m", "EXPECT[x * one; pr(x)] = m", {(1.1,)}),
        ("m", "EXPECT[COUNT(x; pe(x, one))] = m", {(1.1,)}),
        ("u", "PROB[COUNT(x; pr(x)) >= one] = u", {(0.65,)}),
        ("r", "REL_RISK[pr(one) // pe(one, one)] = r", {(1.0,)}),
        ("x, u", "PROB[pr(x), (x == one)] = u", {(1, 0.5)}),
    ],
)
def test_session_constant_in_the_probability_of_a_body(
    head, body, expected, as_rule
):
    """`one` in PROB, EXPECT or REL_RISK is its value and no variable, as
    in the rest of a rule."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 1), (2, 2)], name="d")
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.3, 2)], name="pr")
    nl.add_probabilistic_facts_from_tuples(
        [(0.7, 1, 1), (0.4, 2, 1), (0.5, 2, 2)], name="pe"
    )
    nl.add_symbol(1, name="one")
    program = f"ans({head}) :- {body}"
    if as_rule:
        columns = head.replace("one", "o")
        program = f"w({head}) :- {body}\nans({columns}) :- w({columns})"

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", "`one` is the constant 1")
        res = nl.execute_datalog_program(program)

    assert_almost_equal(res, expected)
    assert len(res) == len(expected)


def test_session_constant_in_two_probabilities_is_no_shared_variable():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.3, 2)], name="pr")
    nl.add_probabilistic_facts_from_tuples([(0.4, 1), (0.7, 2)], name="ps")
    nl.add_symbol(1, name="one")

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", "`one` is the constant 1")
        res = nl.execute_datalog_program(
            "ans[both](u, v) :- PROB[pr(one)] = u, PROB[ps(one)] = v\n"
            "ans[first](u, one) :- PROB[pr(one)] = u"
        )

    assert_almost_equal(res["both"], {(0.5, 0.4)})
    assert_almost_equal(res["first"], {(0.5, 1)})
    assert len(res["both"]) == len(res["first"]) == 1


def test_session_constant_in_a_query_of_one_atom():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, "a"), (2, "b")], name="d")
    nl.add_symbol(1, name="one")

    res = nl.execute_datalog_program("h(x, y) :- d(x, y)\nans(y) :- h(one, y)")

    assert set(res) == {("a",)}


@pytest.mark.parametrize("define", ["statement", "symbol"])
@pytest.mark.parametrize(
    "facts, expected",
    [
        ("w::r('a')", {("a", 0.3)}),
        ("w::r('a')\nw::r('b')", {("a", 0.3), ("b", 0.3)}),
        ("(w * 2)::r('a')\n(1 - w)::r('b')", {("a", 0.6), ("b", 0.7)}),
        ("w ^ r('a')\n(1 - w) ^ r('b')", {("a", 0.3), ("b", 0.7)}),
    ],
)
def test_session_constant_as_the_probability_of_a_fact(
    facts, expected, define
):
    nl = NeurolangPDL()
    if define == "symbol":
        nl.add_symbol(0.3, name="w")
    else:
        facts = f"w := 0.3\n{facts}"

    res = nl.execute_datalog_program(f"{facts}\nans(x, PROB) :- r(x)")

    assert_almost_equal(res, expected)
    assert len(res) == len(expected)


def test_a_statement_in_the_probability_of_a_body():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.3, 2)], name="pr")

    res = nl.execute_datalog_program(
        "w := 2\nans(u) :- PROB[COUNT(x; pr(x)) >= w] = u"
    )

    assert_almost_equal(res, {(0.15,)})
    assert len(res) == 1


@pytest.mark.parametrize("engine", [NeurolangDL, NeurolangPDL])
@pytest.mark.parametrize("as_rule", [False, True])
@pytest.mark.parametrize(
    "body, expected",
    [
        ("d(x), ~exists(y; e(x, y), (y > one))", {(1,), (3,)}),
        ("d(x), ~((x == one) | (x == 3))", {(2,)}),
        ("d(x), ~exists(one; e(x, one))", {(3,)}),
    ],
)
def test_session_constant_in_first_order_logic(
    body, expected, as_rule, engine
):
    nl = engine()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(1, 1), (2, 1), (2, 2)], name="e")
    nl.add_symbol(1, name="one")
    program = f"ans(x) :- {body}"
    if as_rule:
        program = f"w(x) :- {body}\nans(x) :- w(x)"

    assert set(nl.execute_datalog_program(program)) == expected


@pytest.mark.parametrize("program, expected", [
    ("ans(PROB) :- ~pn(1) // (2 > 1)", {(0.5,)}),
    ("ans(PROB) :- pn(1) // (2 > 1)", {(0.5,)}),
    ("ans(x, PROB) :- pn(x) // (2 > 1)", {(1, 0.5), (2, 0.4)}),
    ("ans(x, PROB) :- pn(x) // (2 < 1)", set()),
    ("ans(PROB) :- (2 > 1) // pn(1)", {(1.0,)}),
    ("ans(x, PROB) :- pn(x), ~(2 > 1)", set()),
    ("ans(x) :- d(x), ~(2 > 1)", set()),
    ("ans(x) :- d(x), ~(2 < 1)", {(1,), (2,), (3,)}),
    ("ans(x) :- d(x), ~(1 + 1 > 1)", set()),
    ("ans(PROB) :- ~pn(1) // (2 > 1 + 0)", {(0.5,)}),
    ("ans(x) :- d(x), (x == 1 + 1)", {(2,)}),
    ("ans(u) :- PROB[~pn(1) // (2 > 1)] = u", {(0.5,)}),
    ("h(x, PROB) :- pn(x) // (2 > 1)\nans(x, p) :- h(x, p)",
     {(1, 0.5), (2, 0.4)}),
    ("e(x) :- pn(x)\nans(u) :- PROB[e(1) // 1 == 1] = u", {(0.5,)}),
    ("ans(x, u) :- PROB[pn(x) // x == 1] = u", {(1, 0.5)}),
    ("ans(x, u) :- PROB[pn(x) // x == 3] = u", set()),
    ("ans(x, PROB) :- pn(x) // (x == 1)", {(1, 0.5)}),
    ("ans(x, u) :- PROB[~pn(x) // x == 2] = u", {(2, 0.6)}),
    ("ans(x, y, u) :- PROB[pn(x), pn(y) // y == 2] = u",
     {(1, 2, 0.2), (2, 2, 0.4)}),
    # the equality is all that is left of what is asked
    ("ans(x, u) :- PROB[x == 1] = u", {(1, 1.0)}),
    ("ans(x, u) :- PROB[pn(x) // x == 2, d(1)] = u", {(2, 0.4)}),
    ("ans(x, u) :- PROB[d(1) // x == 2] = u", {(2, 1.0)}),
    ("e(x) :- pn(x)\nans(u) :- PROB[1 == 1 // 2 == 2] = u, PROB[e(2)] = v",
     {(1.0,)}),
])
def test_a_comparison_with_a_constant_is_a_condition(program, expected):
    """In a query, as in a rule or in ``PROB[...]``: it was an error."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.4, 2)], name="pn")

    assert set(nl.execute_datalog_program(program)) == expected


def test_contradictory_equalities_have_no_row_without_model_counting():
    solver = small_dichotomy_theorem_based_solver
    nl = NeurolangPDL(
        probabilistic_solvers=(solver.solve_succ_query,),
        probabilistic_marg_solvers=(solver.solve_marg_query,),
    )
    assert not set(nl.execute_datalog_program(
        "ans(x, u) :- PROB[x == 1, x == 2] = u"
    ))


@pytest.mark.parametrize("program, expected", [
    ("ans(v, PROB) :- a(v), contains(roi, v)", {((0, 0, 1), 0.5)}),
    ("ans(v, u) :- PROB[a(v), contains(roi, v)] = u", {((0, 0, 1), 0.5)}),
    ("ans(count(v)) :- p(v), contains(roi, v)", {(1,)}),
])
def test_session_region_in_contains_with_a_probability_or_an_aggregate(
    program, expected
):
    """The region holds the first of the two points."""
    nl = NeurolangPDL()
    points = [(0, 0, 1), (1, 1, 1)]
    nl.add_tuple_set([(point,) for point in points], name="p")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, points[0]), (0.4, points[1])], name="a"
    )
    nl.add_symbol(ExplicitVBR(np.array([points[0]]), np.eye(4)), name="roi")

    assert {
        tuple(row) for row in nl.execute_datalog_program(program)
    } == expected


@pytest.mark.parametrize("query", [
    "ans(v) :- p(v), contains(roi, v)",
    "ans(v) :- p(v), contains(roi, v), (v == w | v != w), p(w)",
    "ans(v, u) :- PROB[a(v)] = u, contains(roi, v)",
    "ans(i, j, k) :- p((i, j, k)), contains(roi, (i, j, k))",
])
def test_session_region_in_contains(query):
    nl = NeurolangPDL()
    nl.add_tuple_set([((0, 0, 1),), ((1, 1, 1),)], name="p")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, (0, 0, 1)), (0.4, (1, 1, 1))], name="a"
    )
    nl.add_symbol(ExplicitVBR(np.array([[0, 0, 1]]), np.eye(4)), name="roi")

    assert len(nl.execute_datalog_program(query)) == 1


@pytest.mark.parametrize("rule, expected", [
    ("(d(one)) -: c(one, one)", {(1, 1)}),
    ("(d(x)) -: c(x, one)", {(1, 1), (2, 1)}),
    ("c(x, one) :- d(x), ((x == 2) | (x == 3))", {(2, 1)}),
])
def test_session_constant_in_the_head_alone(rule, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_symbol(1, name="one")

    res = nl.execute_datalog_program(f"{rule}\nans(x, y) :- c(x, y)")

    assert set(res) == expected


@pytest.mark.parametrize("query", [
    "ans(x, PROB) :- p(x) // (d(x), ~exists(y; e(x, y), (y > one)))",
    "ans(one, PROB) :- (p(one) | e(one, two)) // d(one)",
])
def test_session_constant_in_a_condition(query):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_tuple_set([(1, 1), (2, 2)], name="e")
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.4, 2)], name="p")
    nl.add_symbol(1, name="one")
    nl.add_symbol(2, name="two")

    res = nl.execute_datalog_program(query)

    expected = nl.execute_datalog_program(
        query.replace("one", "1").replace("two", "2")
    )
    assert len(expected) == 1
    assert set(res.to_unnamed()) == set(expected.to_unnamed())


@pytest.mark.parametrize("body", ["d(x), e(x, one)", "d(x), (x > one)"])
def test_session_constant_in_a_constraint(body):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(2, 1), (3, 1), (1, 2)], name="e")
    nl.add_symbol(1, name="one")

    res = nl.execute_datalog_program(f"({body}) -: c(x)\nans(x) :- c(x)")

    assert set(res) == {(2,), (3,)}


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(x, one) :- d(x), ~exists(y; d2(x, y), (y > one))", {(3, 1)}),
        ("ans(one) :- d2(x, one) | d2(x, two)", {(1,)}),
        ("ans(x, one) :- d(x)", {(1, 1), (2, 1), (3, 1)}),
        ("ans(x, max(y + one)) :- d2(x, y)", {(1, 3), (2, 3), (3, 2)}),
        ("ans(x, max(y + one)) :- d2(x, y), d2(x, one)", {(1, 3), (3, 2)}),
        ("ans(x, one + two) :- d(x)", {(1, 3), (2, 3), (3, 3)}),
        ("ans((one, x), count(y)) :- d2(x, y)",
         {((1, 1), 2), ((1, 2), 1), ((1, 3), 1)}),
        ("ans((one, x), two) :- d(x)",
         {((1, 1), 2), ((1, 2), 2), ((1, 3), 2)}),
    ],
)
def test_session_constant_named_in_the_head(program, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(1, 1), (2, 2), (1, 2), (3, 1)], name="d2")
    nl.add_symbol(1, name="one")
    nl.add_symbol(2, name="two")

    assert set(nl.execute_datalog_program(program)) == expected


def test_session_constant_named_in_the_head_and_in_a_probability():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.7, 1, 1), (0.4, 2, 1), (0.5, 2, 2)], name="q"
    )
    nl.add_symbol(1, name="one")
    nl.add_symbol(2, name="two")

    res = nl.execute_datalog_program(
        "ans(one, u) :- PROB[q(one, x)] = u, (x == one | x == two)"
    )

    assert_almost_equal(res, {(1, 0.7)})
    assert len(res) == 1


def test_session_constant_in_the_aggregate_of_a_probability():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.7, 1, 1), (0.4, 2, 1), (0.5, 2, 2)], name="q"
    )
    nl.add_symbol(1, name="one")

    res = nl.execute_datalog_program(
        "ans(x, max(u + one)) :- PROB[q(x, one)] = u"
    )

    assert_almost_equal(res, {(1, 1.7), (2, 1.4)})


def test_query_of_a_probabilistic_predicate_with_a_session_constant():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.7, 1, 1)], name="q")
    nl.add_symbol(1, name="one")

    with pytest.raises(UnsupportedQueryError, match="q is probabilistic"):
        nl.execute_datalog_program("ans(x) :- q(x, one)")


@pytest.mark.parametrize("constraint, derived", [
    ("(e(x, v)) -: w(x, v)", {(3, .1), (4, .2)}),
    ("(e(x, v)) -: w(x, 1)", {(3, 1), (4, 1)}),
    ("(w(x, v)) -: k(x, v)\n(e(x, v)) -: k(x, v)\n(k(x, v)) -: w(x, v)",
     {(3, .1), (4, .2)}),
])
def test_constraint_on_the_result_of_a_probability(constraint, derived):
    nl = NeurolangPDL()
    nl.add_tuple_set([(3, .1), (4, .2)], name="e")
    nl.add_probabilistic_facts_from_tuples([(.5, 1), (.4, 2)], name="p")
    nl.execute_datalog_program(
        f"w(x, PROB) :- p(x)\n{constraint}\ng(x, v) :- w(x, v)"
    )
    expected = {(1, .5), (2, .4)} | derived

    res = nl.execute_datalog_program("ans(x, v) :- w(x, v)")
    assert set(res.to_unnamed()) == expected
    res = nl.execute_datalog_program(
        "ans[a](x, v) :- w(x, v)\nans[b](x) :- e(x, v)"
    )
    assert set(res["a"].to_unnamed()) == expected
    solution = nl.solve_all()
    assert set(solution["w"].to_unnamed()) == expected
    assert set(solution["g"].to_unnamed()) == expected


@pytest.mark.parametrize("name", ["one", "big"])
def test_constraint_whose_head_is_no_predicate(name):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_symbol(1, name="one")
    nl.add_symbol(lambda x: x > 1, name="big")

    with pytest.raises(ForbiddenExpressionError, match=name):
        nl.execute_datalog_program(f"(d(x)) -: {name}(x)\nans(x) :- d(x)")


def test_probability_variable_named_like_a_session_function():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.3, 2)], name="pr")

    with pytest.raises(ForbiddenExpressionError, match="variable mean"):
        nl.execute_datalog_program("ans(mean, u) :- PROB[pr(mean)] = u")


def test_quantified_variable_named_like_a_session_constant():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.3, "b")], name="pr"
    )
    nl.add_symbol("a", name="k")

    res = nl.execute_datalog_program("ans(PROB) :- exists(k; pr(k))")

    assert_almost_equal(res, {(0.65,)})
    assert len(res) == 1


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(x) :- name(x, n), (lcase(n) == 'acme')", {("a",)}),
        ("ans(x) :- name(x, n), ('acme' == lcase(n))", {("a",)}),
        ("p(x) :- name(x, n), (lcase(n) == 'zed')\nans(x) :- p(x)", {("b",)}),
        ("ans(x) :- name(x, n), (lcase(n) == lcase(x))", {("c",)}),
        ("ans(x) :- (x == 'b'), (lcase('B') == 'c')", set()),
        (
            "p(x) :- name(x, n), ('acme' == lcase(n))\nans(x) :- p(x)",
            {("a",)},
        ),
    ],
)
def test_equalities_of_a_computed_value(program, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([("a", "Acme"), ("b", "zed"), ("c", "C")], name="name")
    nl.add_symbol(lambda s: str(s).lower(), name="lcase")
    assert set(nl.execute_datalog_program(program)) == expected


@pytest.mark.parametrize(
    "others",
    [[(0.5, "b")], [(0.5, "b"), (0.4, "A")]],
)
def test_probabilistic_equality_of_two_computed_values_is_not_dropped(others):
    facts = [(0.5, "a")]
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(facts, name="pr")
    nl.add_probabilistic_facts_from_tuples(others, name="pq")
    nl.add_symbol(lambda s: str(s).lower(), name="lcase")
    res = nl.execute_datalog_program(
        "ans(PROB) :- pr(x), pq(y), (lcase(x) == lcase(y))"
    )
    every = [("pr",) + f for f in facts] + [("pq",) + f for f in others]
    expected = 0
    for world in itertools.product([False, True], repeat=len(every)):
        weight = np.prod([
            p if chosen else 1 - p
            for chosen, (_, p, _) in zip(world, every)
        ])
        present = [f for chosen, f in zip(world, every) if chosen]
        if any(
            r == "pr" and s == "pq" and x.lower() == y.lower()
            for r, _, x in present
            for s, _, y in present
        ):
            expected += weight
    assert np.isclose(sum(row[0] for row in res.to_unnamed()), expected)


@pytest.mark.parametrize("program, expected", [
    ("ans(x, PROB) :- D(x)", []),
    ("ans(PROB) :- ~D('a')", [(1.0,)]),
    ("ans(x, PROB) :- P(x) // D(x)", []),
], ids=["empty", "negated-empty", "conditioned-on-empty"])
def test_weighted_model_counting_alone_on_an_empty_relation(program, expected):
    """A query over a relation without any tuple gives its answers (none, or
    probability 1 for a negation) when the only probabilistic solver is
    weighted model counting. It aborted the process in pysdd, so it is run in
    a subprocess."""
    code = textwrap.dedent("""
        import sys
        from nl_core.probabilistic import weighted_model_counting
        from neurolang.frontend.probabilistic_frontend import NeurolangPDL

        nl = NeurolangPDL(
            probabilistic_solvers=(weighted_model_counting.solve_succ_query,),
            probabilistic_marg_solvers=(
                weighted_model_counting.solve_marg_query,
            ),
        )
        nl.add_tuple_set([], name="D")
        nl.add_probabilistic_facts_from_tuples([(0.5, "a")], name="P")
        with nl.scope:
            result = nl.execute_datalog_program(sys.argv[1])
        print([tuple(row) for row in result])
    """)
    run = subprocess.run(
        [sys.executable, "-c", code, program], capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == str(expected)


@pytest.mark.parametrize(
    "solver", [None, weighted_model_counting],
    ids=["default", "model counting"],
)
def test_quantified_variables_of_a_false_disjunct(solver):
    solvers = {} if solver is None else dict(
        probabilistic_solvers=(solver.solve_succ_query,),
        probabilistic_marg_solvers=(solver.solve_marg_query,),
    )
    nl = NeurolangPDL(**solvers)
    nl.add_probabilistic_facts_from_tuples([(.5, 1), (.4, 2)], name="t")
    nl.add_probabilistic_facts_from_tuples([(.52, "a")], name="q")
    nl.add_tuple_set([("a",), ("b",)], name="ks")
    nl.add_tuple_set([("a", 1), ("b", 1), ("b", 2)], name="ksn")

    res = nl.execute_datalog_program(
        "h1(x) :- ksn(x, u), exists(n1; ~t(1), ksn(x, n1)).\n"
        "h1(y) :- exists(s3; ks(s3), q(s3)), ~exists(s2; ks(s2)), "
        "ksn(y, u).\n"
        "ans(u, PROB) :- ~h1('x'), t(u)."
    )

    assert_almost_equal(res, {(1, .5), (2, .4)})


def test_quantifier_left_without_its_variable():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(.5, 1), (.4, 2)], name="t")

    res = nl.execute_datalog_program(
        "h1() :- exists(n1; t(n1), (u != n1)), t(u).\n"
        "h1() :- t(u), ~t(u).\n"
        "ans(PROB) :- ~h1()."
    )

    assert_almost_equal(res, {(1 - .5 * .4,)})
    assert len(res) == 1


@pytest.mark.parametrize("probabilistic", [False, True])
def test_constant_before_a_repeated_variable(probabilistic):
    """The probabilistic query goes to model counting: the lifted solvers
    give the right rows without the fix."""
    nl = NeurolangPDL(
        probabilistic_solvers=(weighted_model_counting.solve_succ_query,),
        probabilistic_marg_solvers=(weighted_model_counting.solve_marg_query,),
    )
    rows = [("a", "b", "b"), ("a", "a", "b"), ("c", "c", "c")]
    if probabilistic:
        nl.add_probabilistic_facts_from_tuples(
            [(.5,) + row for row in rows], name="e"
        )
        program = "ans(x, PROB) :- e('a', x, x)"
        expected = [("b", .5)]
    else:
        nl.add_tuple_set(rows, name="e")
        program = "ans(x) :- e('a', x, x)"
        expected = [("b",)]

    res = nl.execute_datalog_program(program)

    assert [tuple(row) for row in res] == expected


def test_expression_inside_a_probabilistic_atom_is_lifted():
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, 1, 2), (0.4, 2, 4), (0.3, 3, 4)], name="r"
    )

    res = nl.execute_datalog_program("ans(x, PROB) :- r(x, x + 1)")

    assert_almost_equal(res, {(1, 0.5), (3, 0.3)})
    assert len(res) == 2


@pytest.mark.parametrize(
    "solver", [None, weighted_model_counting],
    ids=["default", "model counting"],
)
@pytest.mark.parametrize(
    "program",
    [
        # P[b] = 0 comes out as 5.6e-17 and as -8.9e-17
        "ans(x, p) :- PROB[r(x) // ~exists(y; c(y))] = p",
        "ans(p) :- PROB[r(x) // ~exists(x, v; d(x, v))] = p",
        "ans(x, p) :- PROB[r(x) // r('a'), ~r('a')] = p",
        "ans(x, PROB) :- r(x) // (r('a'), ~r('a'))",
    ],
)
def test_impossible_condition_gives_no_row(program, solver):
    solvers = {} if solver is None else dict(
        probabilistic_solvers=(solver.solve_succ_query,),
        probabilistic_marg_solvers=(solver.solve_marg_query,),
    )
    nl = NeurolangPDL(**solvers)
    nl.add_probabilistic_facts_from_tuples([(.5, "a")], name="r")
    nl.add_probabilistic_choice_from_tuples(
        [(.1, "a"), (.2, "b"), (.7, "x")], name="c"
    )
    nl.add_probabilistic_choice_from_tuples(
        [(.1, "a", 1), (.2, "a", 2), (.3, "b", 1), (.4, "b", 2)], name="d"
    )

    res = nl.execute_datalog_program(program)

    assert len(res) == 0


@pytest.mark.parametrize(
    "solver",
    [None, dalvi_suciu_lift, small_dichotomy_theorem_based_solver],
    ids=["default", "lifted", "dichotomy"],
)
@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(PROB) :- kn(1)", {(1.,)}),
        ("ans(PROB) :- kn(1) | r('a')", {(1.,)}),
        ("ans(x, PROB) :- r(x) // kn(1)", {("a", .5), ("b", .4)}),
        ("ans(x, p) :- PROB[r(x) // kn(1)] = p", {("a", .5), ("b", .4)}),
    ],
)
def test_query_that_is_true_in_every_world(program, expected, solver):
    solvers = {} if solver is None else dict(
        probabilistic_solvers=(solver.solve_succ_query,),
        probabilistic_marg_solvers=(solver.solve_marg_query,),
    )
    nl = NeurolangPDL(**solvers)
    nl.add_probabilistic_facts_from_tuples([(.5, "a"), (.4, "b")], name="r")
    nl.add_tuple_set([(1,)], name="kn")

    res = nl.execute_datalog_program(program)

    assert len(res) == len(expected)
    assert_almost_equal(res, expected)


@pytest.mark.parametrize(
    "program",
    [
        "ans(x, p) :- PROB[r(x) // f('a'), g('a'), k('a')] = p",
        "ans(x, PROB) :- r(x) // (f('a'), g('a'), k('a'))",
    ],
)
def test_condition_of_small_probability_keeps_its_rows(program):
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(.5, "a")], name="r")
    nl.add_probabilistic_facts_from_tuples([(1e-5, "a")], name="f")
    nl.add_probabilistic_facts_from_tuples([(1e-5, "a")], name="g")
    nl.add_probabilistic_facts_from_tuples([(1e-4, "a")], name="k")

    res = nl.execute_datalog_program(program)

    assert [tuple(row) for row in res] == [("a", pytest.approx(.5))]


@pytest.mark.parametrize(
    "program",
    [
        "ans(x, p) :- PROB[r(x) // f('a'), g('a'), ~r('b')] = p",
        "h(x) :- f(x), ~r('b').\n"
        "ans(x, p) :- PROB[r(x) // h('a'), g('a')] = p",
    ],
)
def test_negated_condition_within_the_tolerance_gives_no_row(program):
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(.5, "a"), (.5, "b")], name="r")
    nl.add_probabilistic_facts_from_tuples([(1e-7, "a")], name="f")
    nl.add_probabilistic_facts_from_tuples([(1e-7, "a")], name="g")

    res = nl.execute_datalog_program(program)

    assert len(res) == 0


@pytest.mark.parametrize(
    "program, expected",
    [
        # inv(0) is not computed: the negation drops the row first
        ("ans(x, z) :- i(x), ~bad(x), (z == inv(x))", {(1, 1.0)}),
        ("ans(x) :- ~bad(x), (x == 1)", {(1,)}),
        # a list cannot be in the rows a negation is subtracted from
        ("ans(x) :- i(x), ~bad(x), (z == lst(x))", {(1,)}),
        # nor those of the values the negation needs
        ("ans(x) :- i(x), (y == x), ~bad(y), (z == lst(x))", {(1,)}),
        (
            "ans(x, z) :- i(x), (z == inv(y)), ~bad(y), (y == 0 + x)",
            {(1, 1.0)},
        ),
        # the variable of the negation is an equality away
        ("ans(x) :- i(x), ~bad(z), (z == y), (y == 0 + x)", {(1,)}),
        # disjunctions, by De Morgan
        ("ans(x) :- i(x), ~(~i(x), ~bad(x))", {(0,), (1,)}),
        ("ans(x) :- ~(~bad(x), ~(x == 1))", {(0,), (1,)}),
        # groups that need no other atom: subtracted as they are
        (
            "ans(x, y) :- i(x), i(y), ~(bad(y), (x > y))",
            {(0, 0), (0, 1), (1, 1)},
        ),
        ("ans(x) :- i(x), ~(i(x), ~bad(x))", {(0,)}),
        ("ans(x) :- i(x), ~bad(1), ~bad(x)", {(1,)}),
        (
            "ans(x) :- i(x), i(y), ~(bad(x), ~bad(1)), ~(e(x, y), ~e(x, 0))",
            {(1,)},
        ),
        # inv(0) is not computed: no negation needs z
        (
            "ans(x, z) :- i(x), ~bad(x), (z == inv(x)), ~bad(y), (y == 0 + x)",
            {(1, 1.0)},
        ),
        # y, of a disjunct, is bound by an equality out of it
        (
            "ans(x, y) :- i(x), (y == 1 + x), ~(bad(x), ~(y == 1))",
            {(0, 1), (1, 2)},
        ),
        (
            "ans(x, y) :- i(x), (y == 1 + x), ~(bad(x), ~bad(y))",
            {(1, 2)},
        ),
        (
            "r(x) :- bad(x)\nr(y) :- r(x), i(y), ~(bad(y), i(y))\n"
            "ans(x) :- r(x)",
            {(0,), (1,)},
        ),
    ],
)
def test_negation_and_equalities(program, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([(0,), (1,)], name="i")
    nl.add_tuple_set([(0,)], name="bad")
    nl.add_tuple_set([(0, 1)], name="e")
    nl.add_symbol(lambda x: 1 / x, name="inv")
    nl.add_symbol(lambda x: [x], name="lst")

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == expected


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(x, PROB) :- ~pi(x), (x == 0)", {(0, 0.5)}),
        ("ans(x, PROB) :- ~i(x), (x == 1)", {(1, 1.0)}),
        ("ans(PROB) :- ~pi(x), (x == 0)", {(0.5,)}),
        (
            "ans(x, PROB) :- (~pi(x) & (x == 0)) | i(x)",
            {(0, 1.0)},
        ),
        (
            "ans(y, PROB) :- s(z), contains(z, y), ~pi(y)",
            {(0, 0.5), (1, 1.0)},
        ),
        ("ans(y, PROB) :- s(z), contains(z, y), pi(y)", {(0, 0.5)}),
        (
            "ans(x, y, PROB) :- pi(x), (y == 0 + x), ~(e(x, y), i(y))",
            {(0, 0, 0.5)},
        ),
        (
            "w(x) :- pi(x)\nw(y) :- w(x), e(x, y)\n"
            "ans(x, PROB) :- ~w(x), (x == 1)",
            {(1, 0.5)},
        ),
    ],
)
def test_negation_from_values_true_in_every_world(program, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([(0,)], name="i")
    nl.add_tuple_set([(0, 1)], name="e")
    nl.add_tuple_set([(frozenset({0, 1}),)], name="s")
    nl.add_probabilistic_facts_from_tuples([(0.5, 0)], name="pi")

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == expected


@pytest.mark.parametrize(
    "program",
    [
        "ans(x, PROB) :- i(x), ~pe(x, y)",
        "ans(PROB) :- i(x), ~pe(x, y)",
        "ans(x, p) :- PROB[i(x), ~pe(x, y)] = p",
        "ans(x, p) :- PROB[i(x) // i(x), ~pe(x, y)] = p",
        "m(x, PROB) :- i(x), ~pe(x, y)",
        "ans(x, PROB) :- i(y), ~pe(x, y)",
        "ans(x, p) :- PROB[~pe(x, x)] = p",
    ],
)
def test_probability_of_an_unsafe_negation_is_refused(program):
    nl = NeurolangPDL()
    nl.add_tuple_set([(0,), (1,)], name="i")
    nl.add_probabilistic_facts_from_tuples([(0.5, 0, 1)], name="pe")

    with pytest.raises(NegativeFormulaNotSafeRangeException, match="¬.pe"):
        nl.execute_datalog_program(program)


def _aggregates_engine():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    nl.add_probabilistic_facts_from_tuples([(.5, 1), (.4, 2)], name="p")
    nl.add_probabilistic_facts_from_tuples(
        [(.5, 1, 1), (.4, 1, 2), (.3, 2, 2)], name="q2"
    )
    return nl


@pytest.mark.parametrize("program", [
    "rr(x, count(y)) :- q2(x, y)\nans(x, PROB) :- rr(x, 1)",
    "rr(x, count(y)) :- q2(x, y)\nans(x, PROB) :- d(x), ~rr(x, 1)",
    "ff(sum(x)) :- p(x)\nans(n, PROB) :- ff(n)",
    "ans(m, n, PROB) :- AGGREGATE[m](p(m), d2(m, x) @ sum(x)) = n",
])
def test_probability_of_the_value_of_an_aggregate_is_refused(program):
    with pytest.raises(UnsupportedProgramError, match=r"PROB\[COUNT"):
        _aggregates_engine().execute_datalog_program(program)


@pytest.mark.parametrize("program, expected", [
    ("rr(x, count(y)) :- q2(x, y)\nans(x) :- d(x)", {(1,), (2,), (3,)}),
    (
        "rr(x, count(y)) :- d2(x, y)\nans(x, PROB) :- rr(x, n), p(x)",
        {(1, .5), (2, .4)},
    ),
    ("m(x, w) :- PROB[p(x)] = w\nans(max(w)) :- m(x, w)", {(.5,)}),
    ("h(x) :: max(w) :- d2(x, y), (w == 0.1 * y)\nans(x, PROB) :- h(x)",
     {(1, .2), (2, .3)}),
])
def test_an_aggregate_beside_a_probabilistic_relation_is_solved(
    program, expected
):
    """The aggregates that do not make the value of a probabilistic
    relation, and those over a probability, are not refused."""
    assert_almost_equal(
        _aggregates_engine().execute_datalog_program(program), expected
    )


def test_solve_all_with_a_rule_of_an_aggregate_over_a_probabilistic_relation():
    nl = _aggregates_engine()
    nl.execute_datalog_program("rr(x, count(y)) :- q2(x, y)\nk(x) :- d(x)")
    assert {tuple(row) for row in nl.solve_all()["k"]} == {(1,), (2,), (3,)}


def test_head_variable_of_a_probability_bound_by_its_caller():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.5, 0)], name="pi")

    res = nl.execute_datalog_program(
        "m(x, p) :- PROB[~pi(x)] = p\nans(p) :- m(0, p)"
    )

    assert {tuple(row) for row in res} == {(0.5,)}


def test_negated_group_beside_a_probability():
    nl = NeurolangPDL()
    nl.add_tuple_set([(0,), (1,)], name="i")
    nl.add_probabilistic_facts_from_tuples([(0.5, 0), (0.25, 1)], name="pi")

    res = nl.execute_datalog_program(
        "ans(x, PROB) :- i(x), ~(pi(x), ~(x == 1))"
    )

    assert {tuple(row) for row in res} == {(0, 0.5), (1, 1.0)}


@pytest.mark.parametrize(
    "condition", ["g == 'A' | g > 'B'", "g > 'B' | g == 'A'"]
)
def test_prob_over_an_equality_or_a_comparison(condition):
    """The disjunct ``g == 'A'`` has no atom: its tuple is certain, in the
    union with the rows of the other disjunct."""
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "A"), (.4, "B"), (.8, "C")], name="t"
    )

    per_row = nl.execute_datalog_program(
        f"ans(g, p) :- PROB[t(g), ({condition})] = p."
    )
    count = nl.execute_datalog_program(
        f"ans(p) :- PROB[COUNT(g; t(g), ({condition})) >= 2] = p."
    )

    assert sorted(g for g, _ in per_row) == ["A", "C"]
    assert_almost_equal(per_row, {("A", .5), ("C", .8)})
    assert_almost_equal(count, {(.4,)})


def test_recursive_prob_over_an_equality_or_a_comparison():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "a", "b"), (.5, "b", "c"), (.5, "c", "d")], name="edge"
    )

    res = nl.execute_datalog_program(
        "reach(x) :- edge('a', x).\n"
        "reach(y) :- reach(x), edge(x, y), (x == 'b' | x > 'b').\n"
        "ans(y, p) :- PROB[reach(y)] = p."
    )

    assert sorted(y for y, _ in res) == ["b", "c", "d"]
    assert_almost_equal(res, {("b", .5), ("c", .25), ("d", .125)})


def _reachable(start, edges):
    reached = set(start)
    while True:
        more = {x for x, y in edges if y in reached} - reached
        if not more:
            return reached
        reached |= more


@pytest.mark.parametrize("body, base, steps", [
    (
        "s(x), ~exists(z; s(z), p('a'))",
        lambda w: set() if ("a",) in w["p"] else {"a", "b"},
        lambda w: w["r"],
    ),
    (
        "s(x), ~exists(z; s(z), p('a')), ~exists(z; s(z), p('b'))",
        lambda w: set() if w["p"] else {"a", "b"},
        lambda w: w["r"],
    ),
    (
        "s(x), ~p(x)",
        lambda w: {"a", "b"} - {x for (x,) in w["p"]},
        lambda w: w["r"],
    ),
    (
        "s(x), ~nd(x)",
        lambda w: {"a"},
        lambda w: w["r"],
    ),
    (
        "s(x), (x == 'a')\nt(x) :- t(y), r(x, y), ~exists(z; s(z), p('a'))",
        lambda w: {"a"},
        lambda w: set() if ("a",) in w["p"] else w["r"],
    ),
])
def test_negated_probabilistic_atom_beside_a_recursive_rule(
    body, base, steps
):
    """A negated probabilistic atom bounds no recursion: the rows that
    hold in some world are those of the rule without it."""
    facts = {"p": [(.25, "a"), (.5, "b")], "r": [(.5, "a", "b"), (.5, "b", "a")]}
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",)], name="s")
    nl.add_tuple_set([("b",)], name="nd")
    for name, rows in facts.items():
        nl.add_probabilistic_facts_from_tuples(rows, name=name)
    result = nl.execute_datalog_program(
        f"t(x) :- {body}\n"
        + ("" if "t(y)" in body else "t(x) :- t(y), r(x, y)\n")
        + "ans(x, PROB) :- t(x)"
    )
    expected = {}
    for world, probability in _possible_worlds(facts):
        for x in _reachable(base(world), steps(world)):
            expected[(x,)] = expected.get((x,), 0) + probability
    got = {
        tuple(row[:-1]): row[-1]
        for row in result.as_pandas_dataframe().itertuples(index=False)
    }
    assert got == pytest.approx(expected)


def test_probability_falling_with_the_square_of_a_distance():
    nl = NeurolangPDL()
    nl.add_tuple_set([("v", 1.)], name="a")

    res = nl.execute_datalog_program(
        "h(x) :: exp(-d ** 2 / 2) :- a(x, d).\nans(x, PROB) :- h(x)."
    )

    assert len(res) == 1
    assert_almost_equal(res, {("v", np.exp(-.5))})


def _possible_and_impossible_facts(*solvers):
    """An engine, with only `solvers` if any are given, whose probabilistic
    relations have a row of probability 0, that of the value 0."""
    nl = NeurolangPDL(**(dict(
        probabilistic_solvers=tuple(s.solve_succ_query for s in solvers),
        probabilistic_marg_solvers=tuple(s.solve_marg_query for s in solvers),
    ) if solvers else {}))
    nl.add_tuple_set([(0,), (1,)], name="d")
    for name, rows in dict(
        p=[(0., 0), (.5, 1)],
        q=[(1., 0), (.4, 1)],
        s=[(0., 0, 0), (.5, 1, 1)],
        tiny=[(1e-300, 0)],
    ).items():
        nl.add_probabilistic_facts_from_tuples(rows, name=name)
    nl.add_probabilistic_choice_from_tuples(
        [(0., 0), (.4, 1), (.6, 2)], name="h"
    )
    return nl


def _assert_same_rows(result, expected):
    """The rows are the expected ones: none is missing or added, however
    small its probability."""
    assert sorted(map(tuple, result)) == [
        pytest.approx(row, rel=1e-9, abs=0.) for row in sorted(expected)
    ]


@pytest.mark.parametrize("solvers", [
    (dalvi_suciu_lift,), (weighted_model_counting,)
])
@pytest.mark.parametrize("program, expected", [
    ("ans(x, PROB) :- p(x)", {(1, .5)}),
    ("ans(x, PROB) :- h(x)", {(1, .4), (2, .6)}),
    ("ans(PROB) :- p(0)", set()),
    ("ans(x, PROB) :- d(x), ~q(x)", {(1, .6)}),
    ("ans(x, PROB) :- p(x) // q(x)", {(1, .5)}),
    ("ans(x, u) :- d(x), PROB[p(x)] = u", {(1, .5)}),
    ("ans(x) :- d(x), MARG[p(x)] = u, (u < 1)", {(1,)}),
    ("ans(x, u) :- d(x), PROB[COUNT(y; s(x, y)) < 1] = u", {(1, .5)}),
    ("ans(x, r) :- d(x), REL_RISK[q(x) // p(x)] = r", {(1, 1.)}),
    ("ans(x, m) :- d(x), EXPECT[1; p(x)] = m", {(1, .5)}),
    ("r(x, PROB) :- p(x)\nans(count(x)) :- r(x, u)", {(1,)}),
    # neither a small probability nor an expected value of 0 is left out
    ("ans(x, PROB) :- tiny(x)", {(0, 1e-300)}),
    ("ans(m) :- EXPECT[x * 0; q(x)] = m", {(0.,)}),
])
def test_no_row_of_probability_0(solvers, program, expected):
    """What has probability 0 is not in the answer, whichever solver
    answers, nor in what is computed from it."""
    result = _possible_and_impossible_facts(*solvers).execute_datalog_program(
        program
    )
    _assert_same_rows(result, expected)


@pytest.mark.parametrize("program, expected", [
    (
        "t(x) :- p(x)\nt(x) :- t(y), s(x, y)\nans(x, PROB) :- t(x)",
        {(1, .5)}
    ),
])
def test_no_row_of_probability_0_of_model_counting(program, expected):
    """Queries that the default solvers leave to model counting."""
    result = _possible_and_impossible_facts().execute_datalog_program(program)
    _assert_same_rows(result, expected)


@pytest.mark.parametrize("solver", [
    dalvi_suciu_lift, weighted_model_counting
])
@pytest.mark.parametrize("body, expected", [
    ("~q(1)", .6),
    ("~q(1), ~p(1)", .6 * .5),
    ("d(0), ~q(1)", .6),
    ("~p(0), ~p(1)", .5),
    ("~exists(x; p(x), q(x))", 1 - .5 * .4),
    ("~exists(x; q(x), (x > 0) | p(x))", .6 * .5),
    ("~exists(x; q(x), (x > 0), (x == 1))", .6),
    ("~(q(1), ~p(1))", 1 - .4 * .5),
    ("~q(1) | p(1)", 1 - .4 * .5),
    # h is a choice
    ("~exists(x; h(x), q(x))", 1 - .4 * .4),
    # a condition
    ("~q(1) // ~p(1)", .6),
    ("p(1) // ~q(1)", .5),
    # what is impossible or not in the relation, and what is certain
    ("~p(0)", 1.),
    ("~q(7)", 1.),
    ("~q(0)", None),
    ("~q(0), ~p(1)", None),
])
def test_closed_negations(solver, body, expected):
    """A body without a positive atom of a probabilistic relation."""
    result = _possible_and_impossible_facts(solver).execute_datalog_program(
        f"ans(PROB) :- {body}"
    )
    _assert_same_rows(result, set() if expected is None else {(expected,)})


@pytest.mark.parametrize("head, expected", [
    ("s(z, 1)", {(1, 1.), (2, .58)}), ("s(z, z)", {(1, 1.), (2, 1.)}),
])
def test_prob_over_an_equality_under_an_exists(head, expected):
    """The first rule gives ``exists(w; w == 1)``, which has no atom."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="b")
    nl.add_probabilistic_facts_from_tuples(
        [(.3, 1, 2), (.4, 2, 2), (.5, 3, 1)], name="q"
    )

    res = nl.execute_datalog_program(
        f"{head} :- b(z)\ns(x, y) :- q(x, y)\n"
        "ans(y, PROB) :- s(x, y), s(1, w)"
    )

    _assert_same_rows(res, expected)


def test_count_over_a_disjunction_guarded_by_another_variable():
    """The rule of the disjunction has a variable, ``u``, that its head
    does not have, renamed apart in each copy that COUNT makes."""
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "a", "u"), (.4, "b", "u"), (.8, "c", "v")], name="rs"
    )

    res = nl.execute_datalog_program(
        "ans(p) :- PROB[COUNT(y; rs(y, u), (y == 'a' | y > 'a')) >= 2] = p."
    )

    assert_almost_equal(res, {(.6,)})


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(PROB) :- (r('a') | ~r('a'))", {(1.,)}),
        ("ans(PROB) :- ~r('a') | r('b')", {(1 - .5 * .6,)}),
        ("ans(PROB) :- ~r('a') | ~r('b')", {(1 - .5 * .4,)}),
        ("ans(x, PROB) :- r(x), (~r('a') | r('b'))", {("a", .2), ("b", .4)}),
    ],
)
def test_disjunct_that_is_a_negation_alone(program, expected):
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(.5, "a"), (.4, "b")], name="r")

    res = nl.execute_datalog_program(program)

    assert len(res) == len(expected)
    assert_almost_equal(res, expected)


def test_negation_of_a_union_of_many_conjunctions_is_answered():
    """The negation of a union of n conjunctions of two atoms has a
    disjunctive normal form of 2 ** n disjuncts, on which the lifted solver
    did not finish."""
    n = 12
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.5, "x")], name="t")
    nl.add_probabilistic_facts_from_tuples(
        [(0.3, "x", i) for i in range(n)], name="a"
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.4, "x", i) for i in range(n)], name="b"
    )
    program = "\n".join(f"h(x) :- a(x, {i}), b(x, {i})" for i in range(n))

    res = nl.execute_datalog_program(
        program + "\nans(x, PROB) :- t(x), ~h(x)"
    )

    assert_almost_equal(res, {("x", 0.5 * (1 - 0.3 * 0.4) ** n)})
    assert len(res) == 1


def test_negation_of_a_union_of_many_projections_is_lifted():
    """The checks of the query need no disjunctive normal form, of 2 ** 8
    conjunctions here: the query is lifted, not declined."""
    n = 8
    nl = NeurolangPDL(
        probabilistic_solvers=(dalvi_suciu_lift.solve_succ_query,),
        probabilistic_marg_solvers=(dalvi_suciu_lift.solve_marg_query,),
    )
    nl.add_probabilistic_facts_from_tuples([(0.5, "x")], name="t")
    for name, p in (("a", 0.3), ("b", 0.4)):
        nl.add_probabilistic_facts_from_tuples(
            [(p, "x", "y", i) for i in range(n)], name=name
        )
    program = "\n".join(
        f"h(x) :- a(x, y, {i}), b(x, y, {i})." for i in range(n)
    )

    res = nl.execute_datalog_program(
        program + "\nans(x, PROB) :- t(x), ~h(x)"
    )

    assert_almost_equal(res, {("x", 0.5 * (1 - 0.3 * 0.4) ** n)})


def test_negation_of_a_union_is_declined_by_the_small_dichotomy_solver():
    """It declines on the size of the normal form, without building it: a
    union of 8 conjunctions of 2 atoms negates into 256 disjuncts."""
    nl = NeurolangPDL(
        probabilistic_solvers=(
            small_dichotomy_theorem_based_solver.solve_succ_query,
        ),
        probabilistic_marg_solvers=(
            small_dichotomy_theorem_based_solver.solve_marg_query,
        ),
    )
    nl.add_probabilistic_facts_from_tuples([(0.5, "x")], name="t")
    for name in ("a", "b"):
        nl.add_probabilistic_facts_from_tuples(
            [(0.3, "x", i) for i in range(8)], name=name
        )
    program = "\n".join(f"h(x) :- a(x, {i}), b(x, {i})" for i in range(8))

    with pytest.raises(NonLiftableException, match="more than 64"):
        nl.execute_datalog_program(
            program + "\nans(x, PROB) :- t(x), ~h(x)"
        )


@pytest.mark.parametrize("program, expected", [
    ("ans(x, PROB) :- q(x), (r(1, x + 1) | q(1))",
     {(1, 0.5), (2, 0.4 * 0.5)}),
    ("ans(x, PROB) :- (q(x), (r(1, x + 1) | q(1))) // q(x)",
     {(1, 1.0), (2, 0.5)}),
])
def test_expression_in_a_disjunct_of_a_probabilistic_query(program, expected):
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.4, 2)], name="q")
    nl.add_probabilistic_facts_from_tuples([(0.3, 1, 2)], name="r")

    res = nl.execute_datalog_program(program)

    assert_almost_equal(res, expected)
    assert len(res) == len(expected)


def test_tuple_pattern_beside_a_disjunction():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, (1, "b")), (2, (2, "c"))], name="t")
    nl.add_tuple_set([(1,), (2,)], name="s")

    res = nl.execute_datalog_program(
        "ans(y) :- t(x, (y, 'b')), (s(y) | s(9))"
    )

    assert_almost_equal(res, {(1,)})


def _nl_with_a_module(tmp_path):
    module = tmp_path / "m.dl"
    module.write_text("h(x) :- e(x)\n")
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_tuple_set([(3,)], name="e")
    return nl, module


def test_no_warning_of_rules_added_by_an_import_and_the_program(tmp_path):
    nl, module = _nl_with_a_module(tmp_path)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        nl.execute_datalog_program(
            f'.import("{module}")\nh(x) :- d(x), (x == 1)\nans(x) :- h(x)'
        )


def test_warning_of_rules_added_to_the_program_before_an_import(tmp_path):
    nl, module = _nl_with_a_module(tmp_path)
    nl.execute_datalog_program("h(x) :- d(x), (x == 1)\nans(x) :- h(x)")

    with pytest.warns(NeuroLangWarning, match="h already defined"):
        nl.execute_datalog_program(f'.import("{module}")\nans(x) :- h(x)')


@pytest.mark.parametrize("rule, expected", [
    ("h(x) :: 0.5 :- exists(g; d2(g, x))", {(1, .5), (2, .5), (3, .5)}),
    ("h(x) :: max(w) :- exists(g; d2(g, x), (w == 0.5))",
     {(1, .5), (2, .5), (3, .5)}),
    # the rule that has no `exists` is unchanged
    ("h(x) :: max(w) :- d2(x, y), (w == 0.1 * y)",
     {(1, .2), (2, .3)}),
])
def test_exists_in_the_body_of_a_rule_with_a_computed_probability(
    rule, expected
):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    res = nl.execute_datalog_program(rule + "\nans(x, PROB) :- h(x)")
    assert {(x, round(p, 6)) for x, p in res} == expected


def test_probability_computed_by_prob_as_that_of_a_rule_is_refused():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(.5, 1), (.4, 2)], name="pn")
    with pytest.raises(UnsupportedProgramError, match="dependency between"):
        nl.execute_datalog_program(
            "h(x) :: w :- PROB[pn(x)] = w\nans(x, PROB) :- h(x)"
        )


@pytest.mark.parametrize("query, e, expected", [
    # x has no value, whatever the condition: no row
    ("ans(PROB) :- (d(x), (x != 'b'), ~exists(z; d(z), e(x, z))) // "
     "(d(w), ~exists(y; d(y), p(y)))", [("a", "b"), ("b", "b")], set()),
    # guards: solved already
    ("ans(u) :- PROB[(d(x), (x != 'b'), ~exists(z; d(z), e(x, z))) // "
     "(d(w), ~exists(y; d(y), p(y)))] = u", [("a", "b"), ("b", "b")], set()),
    ("ans(PROB) :- (d(x), ~exists(z; d(z), e(x, z)), ~p(x)) // ~p('a')",
     [("a", "b")], {(.75,)}),
])
def test_a_formula_that_cannot_hold_given_another(query, e, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",)], name="d")
    nl.add_tuple_set(e, name="e")
    nl.add_probabilistic_facts_from_tuples([(.5, "a"), (.25, "b")], name="p")
    res = nl.execute_datalog_program(query)
    assert {tuple(round(v, 6) for v in row) for row in res} == expected


@pytest.mark.parametrize("n", [[(1, 3)], [(1, 3), (1, 1)]])
def test_a_relation_without_rows_in_a_union_of_a_query(n):
    """``u`` has no row, so neither side of ``|`` holds; with ``n(1, 1)``
    the query was already solved."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,)], name="d")
    nl.add_tuple_set(n, name="n")
    res = nl.execute_datalog_program(
        "u(x) :: 0.25 :- d(x), (x > 5)\n"
        "ans(x, w) :- PROB[d(c), (d(x), u(c) | u(x))] = w, n(x, x)"
    )
    assert set(res) == set()


@pytest.mark.parametrize("empty", [
    "v(x, y) :: 0.25 :- n(x, y), (x > 5)",
    "v(x, y) :- n(x, y), (x > 5)",
])
@pytest.mark.parametrize("event, expected", [
    ("v(x, y), v(y, x)", set()),
    ("(v(x, y), v(y, x) | p(x))", {(.5,)}),
])
def test_a_relation_without_rows_in_both_orders(empty, event, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 3)], name="n")
    nl.add_probabilistic_facts_from_tuples([(.5, 1)], name="p")
    res = nl.execute_datalog_program(f"{empty}\nans(w) :- PROB[{event}] = w")
    assert set(res) == expected


@pytest.mark.parametrize("add", [
    "add_probabilistic_facts_from_tuples",
    "add_probabilistic_choice_from_tuples",
])
@pytest.mark.parametrize("query, expected", [
    ("ans(x, PROB) :- em(x)", set()),
    ("ans(x, PROB) :- d(x), ~em(x)", {(1, 1.), (2, 1.)}),
    ("ans(x, PROB) :- d(x), (em(x) | d(x))", {(1, 1.), (2, 1.)}),
    ("ans(w) :- PROB[COUNT(x; d(x), (p(x) | em(x))) >= 2] = w", {(.25,)}),
])
def test_a_query_of_probabilistic_tuples_that_are_none(add, query, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_probabilistic_facts_from_tuples([(.5, 1), (.5, 2)], name="p")
    getattr(nl, add)([], name="em")
    assert set(nl.execute_datalog_program(query)) == expected


@pytest.mark.parametrize("tuples, expected", [
    ([[], [(.5, 1)]], {(1, .5), (2, 1.)}),
    ([[(.5, 1)], []], {(1, 1.), (2, 1.)}),
])
def test_probabilistic_facts_added_again(tuples, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    for facts in tuples:
        nl.add_probabilistic_facts_from_tuples(facts, name="em")
    res = nl.execute_datalog_program("ans(x, PROB) :- d(x), ~em(x)")
    assert set(res) == expected


@pytest.mark.parametrize("before", ["facts", "choice"])
def test_no_facts_replace_those_of_several_columns(before):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 2), (2, 2)], name="n")
    em = pd.DataFrame({"p": [1.], "a": [1], "b": [2]})
    getattr(nl, f"add_probabilistic_{before}_from_tuples")(em, name="em")
    nl.add_probabilistic_facts_from_tuples(em[em.p < .5], name="em")
    res = nl.execute_datalog_program("ans(x, y, PROB) :- n(x, y), ~em(x, y)")
    assert set(res) == {(1, 2, 1.), (2, 2, 1.)}


@pytest.mark.parametrize("rule, query, expected", [
    # no tuple is chosen: the negation is certain
    ("em(x) ^ 0.5 :- d(x), (x > 5)", "ans(x, w) :- PROB[d(x), ~em(x)] = w",
     {(1, 1.), (2, 1.)}),
    # guard: the columns of em are known
    ("em(x, y) ^ 0.5 :- d(x), d(y), (x > 5)",
     "ans(w) :- PROB[(d(x), em(x, x) | p(x), em(x, y))] = w", set()),
])
def test_a_choice_of_a_rule_without_rows(rule, query, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_probabilistic_facts_from_tuples([(.5, 1)], name="p")
    assert set(nl.execute_datalog_program(f"{rule}\n{query}")) == expected


def test_function_of_single_values_in_the_head_of_a_probabilistic_rule():
    nl = NeurolangPDL()
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.4, 2)], name="p")

    @nl.add_symbol
    def inc(x: int) -> int:
        return x + 1

    res = nl.execute_datalog_program(
        "h(x, inc(x)) :- p(x)\nans(x, y, PROB) :- h(x, y)"
    )

    assert_almost_equal(res, {(1, 2, 0.5), (2, 3, 0.4)})
    assert len(res) == 2


@pytest.mark.parametrize("op", ["::", "^", ":~:"])
def test_a_probabilistic_rule_cannot_read_a_probabilistic_predicate(op):
    nl = NeurolangPDL()
    nl.add_tuple_set([("a", "sun")], name="forecast")
    nl.add_probabilistic_facts_from_tuples([(0.5, "a")], name="rainy")

    with pytest.raises(UnsupportedProgramError, match="cannot depend"):
        nl.execute_datalog_program(f"""
            wet(c) {op} w :- forecast(c, w), rainy(c)
            ans(c, p) :- PROB[wet(c)] = p
        """)
