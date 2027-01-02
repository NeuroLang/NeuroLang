"""
What the solvers of ``PROB[COUNT(x; a) θ COUNT(y; b) // c]`` share.

Its query is ``p(g, PROB(g)) :- a'(g_a, x), b'(g_b, y), θ(x, y), d``,
``θ(x, y)`` a :class:`~.expressions.CountComparison` and ``d`` what else
must hold: ``c``, as in any conditional query, whose solution divides by
``P(c)``, and the atoms of magic sets. The atoms ``a'`` and ``b'`` are the
events counted, each row of theirs one, and ``θ`` compares the numbers of
those of ``a'`` and of ``b'`` that hold in a world. A solver gives the
distribution of the difference of these numbers, ``d`` holding, by
independent blocks of events, which :func:`comparison_result` convolves,
see "Comparing two counts" in ``doc/probabilistic_lifting.rst``.
"""

from collections import defaultdict
from typing import AbstractSet

import numpy as np
import pandas as pd

from nl_expr.exceptions import NeuroLangException
from nl_expr.expression_pattern_matching import add_match
from nl_expr.expression_walker import PatternWalker
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import Conjunction, Implication
from nl_expr.logic.expression_processing import (
    extract_conjuncts,
    extract_logic_free_variables,
)

from ..relational_algebra import str2columnstr_constant
from ..relational_algebra_provenance import ProvenanceAlgebraSet
from ..utils.relational_algebra_set import NamedRelationalAlgebraFrozenSet
from .expressions import count_comparison


def refuse_plan(run_relational_algebra_solver):
    """The comparison is not computed by a relational algebra plan."""
    if not run_relational_algebra_solver:
        raise NeuroLangException(
            "The comparison of two counts has no plan to show"
        )


class SplitCountComparison(PatternWalker):
    """
    The events of the query of a comparison of two counts as rules, those of
    the two counts in the order of the comparison and then, if there is any,
    that of what else must hold, and the sign of the events of each in the
    difference of the counts, None for the latter.
    """

    @add_match(
        Implication(..., Conjunction),
        lambda query: count_comparison(query) is not None,
    )
    def events(self, query):
        """
        ``p(g, PROB(g)) :- a'(g_a, x), b'(g_b, y), θ(x, y), d`` gives
        ``ea(g_a, x) :- a'(g_a, x)``, ``eb(g_b, y) :- b'(g_b, y)`` and
        ``r(g_d) :- d``. Each head holds in the same worlds as its body, so
        the query holds in a world, for a group, when θ compares the numbers
        of tuples of ``ea`` and of ``eb`` of the group, ``r`` holding.
        """
        comparison = count_comparison(query)
        rest = tuple(
            f for f in extract_conjuncts(query.antecedent) if f != comparison
        )
        counted = tuple(
            next(
                f for f in rest
                if isinstance(f, FunctionApplication)
                and f.args[-1:] == (value,)
            )
            for value in comparison.args
        )
        events = tuple(
            Implication(Symbol.fresh()(*atom.args), atom) for atom in counted
        )
        rest = tuple(f for f in rest if f not in counted)
        if not rest:
            return events, (1, -1)
        rest = Conjunction(rest)
        free = extract_logic_free_variables(rest)
        head = Symbol.fresh()(
            *(v for v in _group_variables(query) if v in free)
        )
        return events + (Implication(head, rest),), (1, -1, None)


def comparison_groups(query, events, rows):
    """
    The groups of *query*: pairs of the values of its group variables and,
    for each of the *events*, the items of its rows of that group. *rows*
    has, for each event, pairs of a row and an item.
    """
    group = _group_variables(query)
    variables = tuple(
        tuple(arg for arg in event.consequent.args if arg in group)
        for event in events
    )
    by_key = tuple(defaultdict(list) for _ in events)
    for names, keys, event_rows in zip(variables, by_key, rows):
        for row, item in event_rows:
            keys[_key(row, names)].append(item)
    for names, keys in zip(variables[:2], by_key):
        if not names:  # the one group of a count, also if it is empty
            keys[()]
    return [
        (
            tuple(values[v] for v in group),
            [
                keys.get(tuple(values[v] for v in names), [])
                for names, keys in zip(variables, by_key)
            ]
        )
        for values in _groups_of_events(variables, by_key)
    ]


def comparison_result(query, groups):
    """
    The provenance set of the probabilities of the comparison of *query*.

    *groups* has, for each group, its values and its independent blocks,
    each the pair of the lowest difference of the counts in it and of the
    masses of that difference and the following ones, those of the worlds
    where what else must hold does. Groups of probability 0 have no row.
    """
    holds = count_comparison(query).functor.value
    result = []
    for values, blocks in groups:
        distribution, lowest = np.ones(1), 0
        for first, masses in blocks:
            distribution = np.convolve(distribution, masses)
            lowest += first
        mass = sum(
            p for difference, p in enumerate(distribution, lowest)
            if holds(difference, 0)
        )
        if mass > 0:
            result.append(values + (min(mass, 1.),))

    column = Symbol.fresh().name
    columns = tuple(v.name for v in _group_variables(query)) + (column,)
    return ProvenanceAlgebraSet(
        Constant[AbstractSet](NamedRelationalAlgebraFrozenSet(
            columns=columns, iterable=result
        ), verify_type=False),
        str2columnstr_constant(column)
    )


def _group_variables(query):
    return tuple(
        arg for arg in query.consequent.args if isinstance(arg, Symbol)
    )


def _key(row, variables):
    """
    The values of `variables` in `row`, a missing value being `np.nan`
    itself: a NaN is not equal to itself, and keys are compared by identity
    first.
    """
    return tuple(
        np.nan if pd.api.types.is_scalar(value) and pd.isna(value) else value
        for value in (row[v.name] for v in variables)
    )


def _groups_of_events(variables, by_key):
    """
    The groups, as mappings of each group variable to its value, that the
    events with these `variables` and rows `by_key` give: those of the counts
    with the most variables, joined, then joined with those of what else
    must hold, the third. Events with fewer variables count the same in each
    group that agrees on theirs.
    """
    counts = list(zip(variables[:2], by_key[:2]))
    names = {frozenset(v) for v, _ in counts}
    sources = [
        [source for source in counts if frozenset(source[0]) == maximal]
        for maximal in names
        if not any(maximal < other for other in names)
    ]
    sources += [[known] for known in zip(variables[2:], by_key[2:])]
    groups, bound = [{}], ()
    for source in sources:
        names = source[0][0]
        keys = {
            frozenset(zip(event_variables, key))
            for event_variables, rows in source
            for key in rows
        }
        # a hash join on the variables already bound, whose tuples compare
        # by identity first, so that NaN matches itself
        shared = tuple(v for v in bound if v in names)
        matches = defaultdict(list)
        for key in map(dict, keys):
            matches[tuple(key[v] for v in shared)].append(key)
        groups = [
            {**group, **key}
            for group in groups
            for key in matches.get(tuple(group[v] for v in shared), ())
        ]
        bound += tuple(v for v in names if v not in bound)
    return groups
