"""Draft amendment 25: the question types. The eight of Amendment 23 (n3/programs_n3.py) and four new ones,
with their reference NeuroLang programs (on the engine whose only separator is //) and closed forms.

A study is chosen uniformly among the training studies; region r is active in study s with probability p(s, r),
independently given s. A, B, D are disjoint sets of regions; "A is active" means that at least one of its regions is.
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "n3")]
import programs_n3 as g  # noqa: E402
from amend23_replay import translate  # noqa: E402

NEW = ["either", "three", "giventwo", "twoconcepts"]
KINDS = g.KINDS + NEW


def event(kind, a, b, d, about, about2):
    """(condition holds, value) in one world: a, b, d active regions of A, B, D in the chosen study."""
    if kind in g.KINDS:
        return g.event(kind, a, b, about)
    if kind == "giventwo":
        return about and a > 0 and b > 0, float(d > 0)
    return (about and (about2 or kind != "twoconcepts")), float(
        {"either": a > 0 or b > 0, "three": a > 0 and b > 0 and d > 0, "twoconcepts": a > 0}[kind])


def closed_form(kind, facts, studies, con, c, A, B, D=(), c2=None):
    if kind in g.KINDS:
        return g.closed_form(kind, facts, studies, con, c, A, B)
    idx = {s: i for i, s in enumerate(studies)}

    def active(R):
        q = facts[facts.region.isin(list(R))]
        return 1 - q.assign(q=1 - q.prob).groupby("study").q.prod().reindex(studies).fillna(1.0).to_numpy()

    def on(name):
        v = np.zeros(len(studies))
        v[[idx[s] for s in con[con.concept == name].study if s in idx]] = 1
        return v
    a, b, d, w = active(A), active(B), active(D), on(c)
    if kind == "twoconcepts":
        w = w * on(c2)
    if kind == "giventwo":
        w = w * a * b
    v = {"either": 1 - (1 - a) * (1 - b), "three": a * b * d, "giventwo": d, "twoconcepts": a}[kind]
    return float((w * v).sum() / w.sum()) if w.sum() else float("nan")


def program(kind, c, A, B, D=(), c2=None):
    """The reference program: the event, the condition and the sets of regions, nothing else."""
    if kind in g.KINDS:
        return translate(g.program(kind, c, A, B))
    known = f"selected_study(s) & concept_of(s, '{c}')"
    sets = "".join(g.facts_of(n, R) for n, R in (("in_a", A), ("in_b", B), ("in_d", D)) if len(R))
    a, b, d = (f"region_active(s, r{i}) & in_{x}(r{i})" for i, x in enumerate("abd", 1))
    q = {"either": f"PROB[(({a}) | ({b})) // {known}]", "three": f"PROB[{a} & {b} & {d} // {known}]",
         "giventwo": f"PROB[{d} // {known} & {a} & {b}]", "twoconcepts": f"PROB[{a} // {known} & concept_of(s, '{c2}')]"}[kind]
    return sets + f"ans(p) :- {q} = p."


engine, answer = g.engine, g.answer
