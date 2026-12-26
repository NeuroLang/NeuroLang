"""Shared by the scripts of the Amendment 28 draft: events as (weight, probability) per study, scores, resampling.
No model call. Reads the tables of Amendment 23 (~/claude/n3) and writes nothing.

A forecast p of an event is scored on the held-out studies. In study s the condition holds with weight w_s and the
event has probability q_s given it (same definition as the training tables). In expectation over q the Brier score is
p^2 - 2 p m + m and the log score -(m log p + (1 - m) log(1 - p)), with m = sum w q / sum w: only m is needed.
Hence Brier(p) = (p - m)^2 + m (1 - m), and two forecasts of the same questions differ by their calibration term alone.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path.home()
PQ = HOME / "Neurolang-neurosymbolic-probe/tools/biomedsql_benchmark/probquery"
T, AG = HOME / "claude/n3/schaefer400", HOME / "claude/n3/agent_tables"
MIN_COND = 3
CLIP = 0.001                 # log score and calibration slope only
OUT = Path(__file__).resolve().parent / "results"

st = pd.read_parquet(T / "studies.parquet").sort_values("study")
con = pd.read_parquet(T / "concept_of.parquet")
_t = pd.read_parquet(T / "tuples.parquet", columns=["study", "region", "half"])
CONCEPTS = sorted(con.concept.unique())


def _split(held):
    ids = {s: i for i, s in enumerate(st[st.held == held].study)}
    P = np.zeros((len(ids), 401))
    x = _t[_t.study.isin(ids)]
    P[x.study.map(ids).to_numpy(), x.region.astype(int).to_numpy()] = x.half.to_numpy()
    C = pd.DataFrame(False, index=range(len(ids)), columns=CONCEPTS)
    k = con[con.study.isin(ids)]
    M = np.zeros((len(ids), len(CONCEPTS)))
    M[k.study.map(ids).to_numpy(), k.concept.map({c: j for j, c in enumerate(CONCEPTS)}).to_numpy()] = 1
    return P, M


SPLIT = {"train": _split(False), "held": _split(True)}
N_HELD = len(SPLIT["held"][0])
lab, net = (pd.read_parquet(AG / f"region_{x}.parquet") for x in ("label", "network"))
AREAS = {k: sorted(map(int, v)) for k, v in lab.groupby("name").region if 2 <= len(v) <= 20}
NETS = {k: sorted(map(int, v)) for k, v in net.groupby("network").region}
_memo = {}


def active(split, R):
    k = (split, tuple(R))
    if k not in _memo:
        _memo[k] = 1 - np.prod(1 - SPLIT[split][0][:, list(R)], 1)
    return _memo[k]


def on(split, c):
    return SPLIT[split][1][:, CONCEPTS.index(c)]


def twoplus(split, R):
    P = SPLIT[split][0][:, list(R)]
    d0, d1 = np.ones(len(P)), np.zeros(len(P))
    for p in P.T:
        d1, d0 = d1 * (1 - p) + d0 * p, d0 * (1 - p)
    return 1 - d0 - d1


def wq(split, kind, c, A, B=(), D=(), c2=None, free=False):
    """(w, q) per study. free: the same event with the concept left out (for reverse: with the area left out)."""
    a = active(split, A)
    b = active(split, B) if len(B) else None
    d = active(split, D) if len(D) else None
    if kind == "reverse":
        return (np.ones_like(a) if free else a), on(split, c)
    w = np.ones_like(a) if free else on(split, c).copy()
    if c2 and not free:
        w = w * on(split, c2)
    if kind in ("given", "giventwo"):
        w = w * a * (b if kind == "giventwo" else 1)
        return w, (d if kind == "giventwo" else b)
    q = {"one": lambda: a, "any": lambda: a, "twoconcepts": lambda: a, "both": lambda: a * b, "either": lambda: 1 - (1 - a) * (1 - b),
         "onlyfirst": lambda: a * (1 - b), "three": lambda: a * b * d, "twoplus": lambda: twoplus(split, A)}[kind]()
    return w, q


def value(split, *a, **k):
    w, q = wq(split, *a, **k)
    return float(w @ q / w.sum()) if w.sum() > 0 else float("nan")


def brier(p, m):
    return p * p - 2 * p * m + m


def logloss(p, m):
    p = np.clip(p, CLIP, 1 - CLIP)
    return -(m * np.log(p) + (1 - m) * np.log(1 - p))


def slope(p, m, k):
    """Logistic calibration of soft outcomes m on logit p, weights k: (intercept at slope 1, slope), by Newton steps."""
    x = np.log(np.clip(p, CLIP, 1 - CLIP) / (1 - np.clip(p, CLIP, 1 - CLIP)))
    a = 0.0
    for _ in range(30):
        e = 1 / (1 + np.exp(-(a + x)))
        a += (k * (m - e)).sum() / (k * e * (1 - e)).sum()
    if np.ptp(x) == 0:
        return a, float("nan")
    X, b = np.stack([np.ones_like(x), x - x.mean()], 1), np.array([a + x.mean(), 1.0])
    nll = lambda b: (k * (np.logaddexp(0, X @ b) - m * (X @ b))).sum()
    for _ in range(100):                                       # Newton with halved steps
        e = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        step, t = np.linalg.solve((X.T * (k * e * (1 - e))) @ X + 1e-9 * np.eye(2), X.T @ (k * (m - e))), 1.0
        while nll(b + t * step) > nll(b) and t > 1e-8:
            t /= 2
        b = b + t * step
        if np.abs(t * step).max() < 1e-9:
            break
    return a, b[1]


def bins(p, m, k=5):
    """Equal-count bins of the stated probability: (n, mean stated, mean outcome)."""
    o = np.argsort(p, kind="stable")
    return [(len(i), p[i].mean(), m[i].mean()) for i in np.array_split(o, k)]


class Boot:
    """Crossed resampling: concepts with replacement, and held-out studies with replacement, one draw of studies for all
    questions, since a study can be about several concepts. Row 0 is the data."""

    def __init__(self, questions, draws=2000, seed=28, WQ=None):
        self.c = np.array([q["concept"] for q in questions])
        self.kind = np.array([q["kind"] for q in questions])
        rng = np.random.default_rng(seed)
        S = np.vstack([np.ones(N_HELD), rng.multinomial(N_HELD, np.ones(N_HELD) / N_HELD, draws)])
        if WQ is None:
            WQ = [wq("held", q["kind"], q["concept"], q["A"], q.get("B") or (), q.get("D") or (), q.get("concept2")) for q in questions]
        W = np.stack([x[0] for x in WQ])
        Q = np.stack([x[0] * x[1] for x in WQ])
        den = S @ W.T
        with np.errstate(invalid="ignore", divide="ignore"):
            self.m = np.where(den > 0, (S @ Q.T) / den, np.nan)       # draws x questions
        cs, inv = np.unique(self.c, return_inverse=True)
        K = np.vstack([np.ones(len(cs)), rng.multinomial(len(cs), np.ones(len(cs)) / len(cs), draws)])
        self.k = np.where(np.isfinite(self.m), K[:, inv], 0.0)
        self.m = np.nan_to_num(self.m)

    def mean(self, x):
        """x: questions, or draws x questions; the weighted mean of each draw"""
        return (self.k * x).sum(1) / self.k.sum(1)

    def diff(self, score, p1, p2):
        """score(p1) - score(p2); p: questions, or runs x questions (scores averaged over runs)"""
        s = lambda p: np.mean([score(r, self.m) for r in np.atleast_2d(p)], 0)
        return self.mean(s(p1) - s(p2))


def ci(x):
    return float(x[0]), *map(float, np.percentile(x[1:], [2.5, 97.5]))


def fmt(x, scale=1.0, d=2):
    a, lo, hi = (v * scale for v in ci(x))
    return f"{a:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


SETS = AREAS | {f"{k} network": v for k, v in NETS.items()}
SNAMES = sorted(SETS)
_joint = {}


def table(split):
    """Sums over studies, for every concept and pair of sets: n[c], a[c, x], ab[c, x, y]; index -1 = all studies."""
    if split not in _joint:
        P, M = SPLIT[split]
        A = np.stack([active(split, SETS[x]) for x in SNAMES], 1)
        M1 = np.hstack([M, np.ones((len(M), 1))])
        ab = np.stack([(A * m[:, None])[m > 0].T @ A[m > 0] for m in M1.T])
        _joint[split] = (M1.sum(0), M1.T @ A, ab)
    return _joint[split]


def quick(split, base, c, x, y=None, free=False):
    n, a, ab = table(split)
    i, x = (-1 if free else CONCEPTS.index(c)), SNAMES.index(x)
    if base == "reverse":
        return n[CONCEPTS.index(c)] / n[-1] if free else a[i, x] / a[-1, x]
    if base == "any":
        return a[i, x] / n[i]
    y = SNAMES.index(y)
    return {"both": ab[i, x, y] / n[i], "either": (a[i, x] + a[i, y] - ab[i, x, y]) / n[i],
            "onlyfirst": (a[i, x] - ab[i, x, y]) / n[i], "given": ab[i, x, y] / max(a[i, x], 1e-300)}[base]


def pool(n_train=100, n_held=10):
    n = {s: dict(zip(CONCEPTS, SPLIT[s][1].sum(0))) for s in SPLIT}
    return [c for c in CONCEPTS if n["train"][c] >= n_train and n["held"][c] >= n_held]


TYPES = ["any", "either", "onlyfirst", "given", "reverse", "any-net", "both-net", "given-net"]


def draw(rng, per_type, kinds=TYPES, lo=0.02, hi=0.98, cand=None, min_cond=MIN_COND, earlier=(), **k):
    """Questions of the design: concept, sets at random, reference (training studies only) inside [lo, hi]. A kind with
    "-net" takes its sets among the networks, the others among the areas. Every concept once before any comes twice.
    earlier: triples (base, concept, regions of the first set) not to ask again. No held-out activation is read here."""
    cand, out, used = cand or pool(**k), [], set()
    side, n_c = lambda x: x.split(" ", 1)[-1], dict(zip(CONCEPTS, SPLIT["held"][1].sum(0)))
    for kind in kinds:
        base, _, where = kind.partition("-")
        names = [x for x in SNAMES if x.endswith(" network") == bool(where)]
        got, cs = 0, []
        while got < per_type:
            cs = cs or list(rng.permutation(cand))
            c = str(cs.pop())
            for _ in range(200):                              # sets are drawn again until the reference is admissible
                x, y = (names[i] for i in rng.choice(len(names), 2, replace=False))
                if set(SETS[x]) & set(SETS[y]) or (not where and side(x) == side(y)) or (kind, c, x) in used or (base, c, tuple(SETS[x])) in earlier:
                    continue
                y = y if base in ("both", "either", "onlyfirst", "given") else None
                g = quick("train", base, c, x, y)
                if not lo <= g <= hi:
                    continue
                # a condition on a region leaves few held-out studies: ask for 3 expected, from the training share
                if base == "given" and n_c[c] * quick("train", "any", c, x) < min_cond:
                    continue
                used.add((kind, c, x))
                out.append(dict(type=kind, kind=base, concept=c, a=x, b=y, A=SETS[x], B=SETS[y] if y else [], gold=float(g),
                                free=float(quick("train", base, c, x, y, free=True))))
                got += 1
                break
    return out


def reuses(q):
    """In one rule, a name bound by exists(name; ...) that also stands outside of it."""
    for rule in re.split(r"(?m)^(?=\s*\w+\([^()]*\)\s*:-)", q or ""):
        for v in set(re.findall(r"exists\((\w+);", rule)):
            rest = rule
            while (i := rest.find(f"exists({v};")) >= 0:
                d = 0
                for j in range(i + 6, len(rest)):
                    d += {"(": 1, ")": -1}.get(rest[j], 0)
                    if d == 0:
                        break
                rest = rest[:i] + rest[j + 1:]
            if re.search(rf"\b{v}\b", rest):
                return True
    return False
