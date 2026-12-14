"""Gold of the hard templates H1..H20 (Amendment 18): units over the event algebra."""
from collections import defaultdict
from pathlib import Path

import pandas as pd

from gold import DB, DATA, row, any_, all_, not_, at_least_two, Unit
from hard_algebra import at_least


class HardDB(DB):
    """DB plus the MeSH hierarchy, read from mesh_parent only."""

    def __init__(self, data=DATA):
        super().__init__(data)
        self.children = defaultdict(list)    # parent heading -> child headings
        for c, p in pd.read_parquet(Path(data) / "mesh_parent.parquet").itertuples(index=False):
            self.children[p].append(c)
        self._sub = {}

    def subtree(self, h):
        """h and every heading below it, by following child links."""
        if h not in self._sub:
            seen, todo = {h}, [h]
            while todo:
                for c in self.children.get(todo.pop(), []):
                    if c not in seen:
                        seen.add(c)
                        todo.append(c)
            self._sub[h] = sorted(seen)
        return self._sub[h]

    def indications(self, x, h):
        """Headings in h's subtree that drug x has an uncertain indication row for."""
        return [m for m in self.subtree(h) if ("I", x, m) in self.prob]


# ------------------------------------------------------------ building blocks
def evidence(db, g, D, organ=None, reliable=True):
    """One event per QTL dataset (of the organ, if given): evidence for D on g
    (and the dataset reliable)."""
    out = []
    for d in db.E_by[(g, D)]:
        if organ is None or db.organ[d] == organ:
            e = row(("E", d, g, D))
            out.append(all_(e, row(("R", d))) if reliable else e)
    return out


def ev(db, g, D, **kw):
    return any_(*evidence(db, g, D, **kw))


def targets_ev(db, x, D, **kw):
    return [ev(db, g, D, **kw) for g in db.T[x]]


def success(db, x, h):
    return [row(("I", x, m)) for m in db.indications(x, h)]


def more(a, b):
    """count(a) > count(b) for two lists of events."""
    return any_(*[all_(at_least(k, *a), not_(at_least(k, *b))) for k in range(1, len(a) + 1)])


def causal(db, g, D):
    return any_(*[row(("C", s, g, D)) for s in db.C_by[(g, D)]])


# ------------------------------------------------------------------ templates
TEMPLATES = {
    "H1": lambda db, g1, g2, g3, D: [Unit(all_(*[ev(db, g, D) for g in (g1, g2, g3)]))],
    "H2": lambda db, g1, g2, g3, g4, D: [Unit(at_least(2, *[ev(db, g, D) for g in (g1, g2, g3, g4)]))],
    "H3": lambda db, x, y, D: [Unit(all_(any_(*targets_ev(db, x, D)), any_(*targets_ev(db, y, D))))],
    "H4": lambda db, g, D: [Unit(at_least(3, *[row(("C", s, g, D)) for s in db.C_by[(g, D)]]))],
    "H5": lambda db, g1, g2, g3, g4, g5, g6, D: [Unit(at_least(3, *[ev(db, g, D) for g in (g1, g2, g3, g4, g5, g6)]))],
    "H6": lambda db, x, H: [Unit(any_(*success(db, x, H)))],
    "H7": lambda db, x, A, B: [Unit(all_(any_(*success(db, x, A)), any_(*success(db, x, B))))],
    "H8": lambda db, x, H, C: [Unit(all_(any_(*success(db, x, H)), not_(any_(*success(db, x, C)))))],
    "H9": lambda db, g, D: [Unit(all_(at_least(2, *evidence(db, g, D, "brain", False)),
                                      not_(ev(db, g, D, organ="blood", reliable=False))))],
    "H10": lambda db, g, h, D: [Unit(all_(
        ev(db, g, D, organ="brain"), ev(db, h, D, organ="brain"),
        not_(any_(ev(db, g, D, organ="blood"), ev(db, h, D, organ="blood")))))],
    "H11": lambda db, g, h, D: [Unit(any_(*[
        all_(at_least(2, *evidence(db, x, D)), not_(ev(db, x, D, organ="blood"))) for x in (g, h)]))],
    "H12": lambda db, g1, g2, g3, D: [Unit(all_(*[ev(db, g, D) for g in (g1, g2, g3)]),
                                           any_(*[ev(db, g, D) for g in (g1, g2, g3)]))],
    "H13": lambda db, g, D: [Unit(at_least(2, *evidence(db, g, D)), ev(db, g, D))],
    "H14": lambda db, x, H, C: [Unit(at_least(2, *success(db, x, C)), any_(*success(db, x, H)))],
    "H15": lambda db, g, D1, D2: [Unit(ev(db, g, D1), ev(db, g, D2))],
    "H16": lambda db, x, y, H: [Unit(more(success(db, x, H), success(db, y, H)))],
    "H17": lambda db, x, y, D: [Unit(more(targets_ev(db, x, D), targets_ev(db, y, D)))],
    "H18": lambda db, g, D1, D2: [Unit(more(evidence(db, g, D1, "brain"), evidence(db, g, D2, "brain")))],
    "H19": lambda db, g1, g2, g3, D: [Unit(any_(*[all_(causal(db, g, D), ev(db, g, D)) for g in (g1, g2, g3)]))],
    "H20": lambda db, g, h, D: [Unit(any_(*[
        all_(row(("E", d, g, D)), row(("E", d, h, D)), row(("R", d)))
        for d in db.E_by[(g, D)] if d in db.E_by[(h, D)]]))],
}
