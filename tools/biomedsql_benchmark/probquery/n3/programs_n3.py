"""Amendment 23: the question types, their reference NeuroLang programs and closed forms.

A study is chosen uniformly among the training studies; region r is active in study s with
probability p(s, r), independently given s. A and B are disjoint sets of regions; "A is active"
means that at least one of its regions is.
"""
import numpy as np
import pandas as pd

KINDS = ["one", "any", "both", "onlyfirst", "twoplus", "expected", "given", "reverse"]


def event(kind, a, b, about):
    """(condition holds, value) in one world: a, b active regions of A and B in the chosen study."""
    if kind == "given":
        return about and a > 0, float(b > 0)
    if kind == "reverse":
        return a > 0, float(about)
    return about, float({"one": a > 0, "any": a > 0, "both": a > 0 and b > 0,
                         "onlyfirst": a > 0 and b == 0, "twoplus": a >= 2, "expected": a}[kind])


def closed_form(kind, facts, studies, con, c, A, B):
    """From the study-wise distribution of the number of active regions of A and B."""
    idx = {s: i for i, s in enumerate(studies)}
    n = len(studies)
    none = {}
    for name, R in (("A", A), ("B", B)):
        f = facts[facts.region.isin(R)]
        none[name] = (f.assign(q=1 - f.prob).groupby("study").q.prod().reindex(studies).fillna(1.0).to_numpy())
    fa = facts[facts.region.isin(A)]
    pa, pb = 1 - none["A"], 1 - none["B"]
    about = np.zeros(n)
    about[[idx[s] for s in con[con.concept == c].study if s in idx]] = 1
    if kind == "given":
        return float((about * pa * pb).sum() / (about * pa).sum())
    if kind == "reverse":
        return float((about * pa).sum() / pa.sum())
    if kind in ("one", "any"):
        v = pa
    elif kind == "both":
        v = pa * pb
    elif kind == "onlyfirst":
        v = pa * (1 - pb)
    elif kind == "expected":
        v = fa.groupby("study").prob.sum().reindex(studies).fillna(0).to_numpy()
    else:                                   # twoplus: exact, by the polynomial of each study
        exactly1 = np.zeros(n)
        for s, p in fa.groupby("study").prob:
            p = p.to_numpy()
            exactly1[idx[s]] = sum(p[i] * np.prod(np.delete(1 - p, i)) for i in range(len(p)))
        v = 1 - none["A"] - exactly1
    return float((about * v).sum() / about.sum())


def facts_of(name, regions):
    return "".join(f"{name}({r}).\n" for r in regions)


def program(kind, c, A, B):
    """The reference program: the event, the condition and the area sets, nothing else."""
    sel, about = "selected_study(s)", f"concept_of(s, '{c}')"
    a = "region_active(s, r1) & in_a(r1)"
    b = "region_active(s, r2) & in_b(r2)"
    pre = facts_of("in_a", A) + (facts_of("in_b", B) if kind in ("both", "onlyfirst", "given") else "")
    about_rule = f"about() :- {sel} & {about}.\n"
    act = f"act(r1) :- {a} & {sel} & {about}.\n"
    rules, q = {
        "one": ("", f"PROB[{a} // {sel} & {about}]"),
        "any": ("", f"PROB[{a} // {sel} & {about}]"),
        "both": ("", f"PROB[{a} & {b} // {sel} & {about}]"),
        "onlyfirst": (f"b_active(s) :- {b} & {sel}.\n", f"PROB[{a} & ~b_active(s) // {sel} & {about}]"),
        "twoplus": (act + about_rule, "PROB[COUNT(r1) >= 2 | act(r1) // about()]"),
        "expected": (act + about_rule, "EXPECT[COUNT(r1) | act(r1) // about()]"),
        "given": ("", f"PROB[{b} // {sel} & {about} & {a}]"),
        "reverse": ("", f"PROB[{about} // {sel} & {a}]"),
    }[kind]
    return pre + rules + f"ans(p) :- {q} = p."


def engine(facts, studies, con, extra=()):
    """The two lifted solvers only, as in the earlier amendments."""
    from neurolang.frontend import NeurolangPDL
    from neurolang.probabilistic import dalvi_suciu_lift, small_dichotomy_theorem_based_solver as sd
    nl = NeurolangPDL(probabilistic_solvers=(sd.solve_succ_query, dalvi_suciu_lift.solve_succ_query),
                      probabilistic_marg_solvers=(sd.solve_marg_query, dalvi_suciu_lift.solve_marg_query))
    nl.add_probabilistic_facts_from_tuples(
        facts[["prob", "study", "region"]].itertuples(index=False, name=None), name="region_active")
    nl.add_uniform_probabilistic_choice_over_set([(s,) for s in studies], name="selected_study")
    nl.add_tuple_set(con[["study", "concept"]].itertuples(index=False, name=None), name="concept_of")
    for name, df in extra:
        nl.add_tuple_set(df.itertuples(index=False, name=None), name=name)
    return nl


def answer(nl, prog):
    with nl.scope:
        rows = [tuple(r) for r in nl.execute_datalog_program(prog)]
    assert len(rows) <= 1, rows[:3]
    return float(rows[0][-1]) if rows else 0.0      # an impossible event has no row
