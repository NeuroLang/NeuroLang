"""Exact probability of an event beyond 20 rows, without NeuroLang (Amendment 18).

``gold.py`` enumerates the 2^m possible worlds of a lineage and stops at 20
rows. This module adds, for the same event trees (``row``, ``any_``, ``all_``,
``not_``, ``at_least_two``) plus one new node, ``at_least(k, *events)`` (at
least k of the events hold; the tree is ``("at_least", [events], k)``):

* ``exact_bdd(unit, prob)``: builds the event as a reduced ordered BDD with the
  pure-Python ``dd`` package and sums it by Shannon expansion, P(f) = (1 - p_v)
  P(low) + p_v P(high), with complement edges handled as P(~f) = 1 - P(f). A
  conditional unit is P(event and given) / P(given).
* ``exact_enum(unit, prob)``: the 2^m enumeration, for lineages up to 20 rows,
  with its own evaluator (``gold.evaluate`` does not know ``at_least``).
* ``monte_carlo(unit, prob, rng, n)``: n sampled worlds in chunks, with the
  standard error of the estimate.

Nothing here imports NeuroLang, pySDD or ProvSQL. Variables are ordered by
first occurrence in the event, which keeps the rows of one gene or one
dataset together.
"""

import numpy as np
from dd import autoref

from gold import Unit, keys  # noqa: F401  (Unit re-exported)


def at_least(k, *events):
    """At least *k* of *events* hold (k = 1 is ``any_``, k = len is ``all_``)."""
    return ("at_least", [e for e in events if e is not None], k)


def lineage_of(unit):
    out = keys(unit.event)
    if unit.given is not None:
        keys(unit.given, out)
    return out


def _bdd(event, bdd):
    kind = event[0]
    if kind == "row":
        return bdd.var(event[1])
    if kind == "not":
        return ~_bdd(event[1], bdd)
    parts = [_bdd(e, bdd) for e in event[1]]
    if kind == "or":
        out = bdd.false
        for p in parts:
            out = out | p
        return out
    if kind == "and":
        out = bdd.true
        for p in parts:
            out = out & p
        return out
    k = 2 if kind == "at_least_two" else event[2]
    # T[j] after the first i events: at least j of them hold (j = 0..k).
    table = [bdd.true] + [bdd.false] * k
    for p in parts:
        table = [bdd.true] + [
            (p & table[j - 1]) | (~p & table[j]) for j in range(1, k + 1)
        ]
    return table[k]


def _sum(u, p, level_var, memo):
    """P(u) with complement edges: P(~g) = 1 - P(g)."""
    if u == u.bdd.true:
        return 1.0
    if u == u.bdd.false:
        return 0.0
    key = int(u)
    if key in memo:
        return memo[key]
    pos = ~u if u.negated else u
    pp = memo.get(int(pos))
    if pp is None:
        v = pos.var
        pp = ((1 - p[v]) * _sum(pos.low, p, level_var, memo)
              + p[v] * _sum(pos.high, p, level_var, memo))
        memo[int(pos)] = pp
    out = 1 - pp if u.negated else pp
    memo[key] = out
    return out


def exact_bdd(unit, prob):
    """P(event | given) from the BDD of the event, by Shannon expansion."""
    lineage = lineage_of(unit)
    if not lineage:
        return 0.0
    bdd = autoref.BDD()
    names = {k: f"v{i}" for i, k in enumerate(lineage)}
    bdd.declare(*names.values())
    p = {names[k]: prob[k] for k in lineage}

    def named(event):
        kind = event[0]
        if kind == "row":
            return ("row", names[event[1]])
        if kind == "not":
            return ("not", named(event[1]))
        return (kind, [named(e) for e in event[1]]) + tuple(event[2:])

    f = _bdd(named(unit.event), bdd)
    if unit.given is None:
        return _sum(f, p, None, {})
    g = _bdd(named(unit.given), bdd)
    pg = _sum(g, p, None, {})
    if pg == 0:
        return float("nan")
    return _sum(f & g, p, None, {}) / pg


def _eval(event, column, worlds):
    kind = event[0]
    if kind == "row":
        return worlds[:, column[event[1]]]
    if kind == "not":
        return ~_eval(event[1], column, worlds)
    parts = [_eval(e, column, worlds) for e in event[1]]
    if kind == "or":
        return np.any(parts, axis=0) if parts else np.zeros(len(worlds), bool)
    if kind == "and":
        return np.all(parts, axis=0) if parts else np.ones(len(worlds), bool)
    k = 2 if kind == "at_least_two" else event[2]
    total = sum(p.astype(np.int64) for p in parts) if parts else np.zeros(len(worlds), np.int64)
    return total >= k


def exact_enum(unit, prob, max_rows=20):
    lineage = lineage_of(unit)
    m = len(lineage)
    if m == 0:
        return 0.0
    assert m <= max_rows, m
    worlds = ((np.arange(2**m, dtype=np.int64)[:, None] >> np.arange(m)) & 1).astype(bool)
    weight = np.ones(2**m)
    for j, k in enumerate(lineage):
        weight *= np.where(worlds[:, j], prob[k], 1 - prob[k])
    column = {k: j for j, k in enumerate(lineage)}
    holds = _eval(unit.event, column, worlds)
    if unit.given is None:
        return float(weight[holds].sum())
    given = _eval(unit.given, column, worlds)
    if not given.any():
        return float("nan")
    return float(weight[holds & given].sum() / weight[given].sum())


def monte_carlo(unit, prob, rng, n=10**7, chunk=10**6):
    """(estimate, standard error) from n sampled worlds, in chunks."""
    lineage = lineage_of(unit)
    if not lineage:
        return 0.0, 0.0
    p = np.array([prob[k] for k in lineage])
    column = {k: j for j, k in enumerate(lineage)}
    hits = both = given_hits = 0
    for start in range(0, n, chunk):
        size = min(chunk, n - start)
        worlds = rng.random((size, len(lineage))) < p
        holds = _eval(unit.event, column, worlds)
        if unit.given is None:
            hits += int(holds.sum())
        else:
            given = _eval(unit.given, column, worlds)
            both += int((holds & given).sum())
            given_hits += int(given.sum())
    if unit.given is None:
        est = hits / n
        return est, float(np.sqrt(est * (1 - est) / n))
    est = both / given_hits
    return est, float(np.sqrt(est * (1 - est) / given_hits))
