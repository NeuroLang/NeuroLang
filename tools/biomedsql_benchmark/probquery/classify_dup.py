"""Duplicate-derivation errors of Amendment 16 (frozen before any scored call).

    uv run --no-sync --with networkx python classify_dup.py        # self-test

A heading that is reached from X by k > 1 distinct paths of parent edges is
counted k times by a hand-written noisy-or over a recursive walk of
``mesh_parent`` that does not remove duplicates (``UNION ALL`` or a join per
path). ``dup_value(question)`` is the answer such a query gives: each row's
event enters the noisy-or ``k`` times as independent copies, that is

    P_dup(some row under X holds) = 1 - prod_m (1 - p_m) ** k_m,

``k_m`` the number of paths from the row's heading m up to X (1 for X itself).
M1: that value; M3: the sum over the drugs; M2: that value for the approved
drugs that target the gene (one noisy-or over all their rows) times the
probability that the gene has evidence for AD in a reliable dataset, which has
no duplicates; M4: P_dup(A and B) / P_dup(B) with P_dup(A and B) = P_dup(A) +
P_dup(B) - P_dup(A or B), the rows under X or Y with ``max(k_X, k_Y)`` copies.

``is_duplicate_error(question, answer, gold)``: the answer is wrong (outside
the tolerance of ``score.py``: 1e-3 absolute, 1% relative for expected
numbers) **and** within that tolerance of ``dup_value``, **and** ``dup_value``
itself differs from gold by more than the tolerance (otherwise the question
cannot show the error). Nothing else is called a duplicate-derivation error.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

from gold_mesh import MeshDB, approved_in, drugs_in
import gold

HERE = Path(__file__).resolve().parent
TOL = 1e-3


@lru_cache(None)
def db():
    return MeshDB()


def _fail(d, rows, X, k=None):
    """prod (1 - p) ** k over the rows (x, m) of *rows* under X."""
    f = 1.0
    for x, m in rows:
        f *= (1 - d.prob[("I", x, m)]) ** (d.paths(m, X) if k is None else k(m))
    return f


def _rows(d, x, X):
    return [(x, m) for m in d.rows_under(x, X)]


def dup_value(q):
    d, p = db(), q["params"]
    t = q["template"]
    if t == "M1":
        return 1 - _fail(d, _rows(d, p["x"], p["X"]), p["X"])
    if t == "M3":
        return sum(1 - _fail(d, _rows(d, x, p["X"]), p["X"])
                   for x in drugs_in(d, p["X"]))
    if t == "M2":
        rows = [r for x in approved_in(d, p["X"], p["G"])
                for r in _rows(d, x, p["X"])]
        # exact for the evidence part (no duplicates), via gold's machinery
        ev = gold.exact(gold.Unit(gold.reliable_evidence(d, p["G"], "AD")), d)
        return (1 - _fail(d, rows, p["X"])) * ev
    x, X, Y = p["x"], p["X"], p["Y"]
    a = 1 - _fail(d, _rows(d, x, X), X)
    b = 1 - _fail(d, _rows(d, x, Y), Y)
    both = set(d.rows_under(x, X)) | set(d.rows_under(x, Y))
    ab = 1 - _fail(d, [(x, m) for m in both], None,
                   k=lambda m: max(d.paths(m, X) if m in d.under[X] else 0,
                                   d.paths(m, Y) if m in d.under[Y] else 0))
    return (a + b - ab) / b


def correct(question, answer, gold_value):
    if answer is None or (isinstance(answer, float) and math.isnan(answer)):
        return False
    if question["template"] == "M3":
        return abs(answer - gold_value) <= 0.01 * abs(gold_value)
    return abs(answer - gold_value) <= TOL


def is_duplicate_error(question, answer, gold_value):
    if answer is None or correct(question, answer, gold_value):
        return False
    dv = dup_value(question)
    if correct(question, dv, gold_value):
        return False
    return correct(question, answer, dv)


def main():
    Q = json.load(open(HERE / "questions_mesh.json"))
    G = json.load(open(HERE / "gold_mesh.json"))
    for t in ("M1", "M2", "M3", "M4"):
        qs = [q for q in Q if q["template"] == t]
        gap = [abs(dup_value(q) - G[q["id"]]["gold"]) for q in qs]
        able = sum(not correct(q, dup_value(q), G[q["id"]]["gold"]) for q in qs)
        print(f"{t}: {able} of {len(qs)} questions can show the error; "
              f"largest |dup - gold| {max(gap):.4f}")
    for q in Q[:1]:
        print(q["id"], dup_value(q), G[q["id"]]["gold"])
    # the classifier on a synthetic answer
    q = next(q for q in Q if q["template"] == "M1"
             and not correct(q, dup_value(q), G[q["id"]]["gold"]))
    g = G[q["id"]]["gold"]
    assert is_duplicate_error(q, dup_value(q), g)
    assert not is_duplicate_error(q, g, g)
    assert not is_duplicate_error(q, 0.5 * g, g)
    print("self-test ok")


if __name__ == "__main__":
    main()
