"""The pre-specified statistics: catch rate at equal false rejections, and its interval by resampling templates."""
import numpy as np

FPR = 0.10
BUDGETS = np.arange(1, 21) / 100       # the false-rejection rates of the primary statistic, 1% to 20%


def roc(right, wrong, w_right=None, w_wrong=None):
    """(false-rejection rates, catch rates) at every threshold. The scores are the mean p_wrong of the readings of an
    item, and the weights are bootstrap counts."""
    w_right = np.ones(len(right)) if w_right is None else w_right
    w_wrong = np.ones(len(wrong)) if w_wrong is None else w_wrong
    cuts = np.unique(np.concatenate([right, wrong]))[::-1]

    def above(s, w):
        order = np.argsort(-s)
        total = np.concatenate([[0], np.cumsum(w[order])])
        return np.concatenate([[0], total[np.searchsorted(-s[order], -cuts, side="right")] / total[-1]])
    return above(right, w_right), above(wrong, w_wrong)


def catch(right, wrong, w_right=None, w_wrong=None, at=FPR):
    """Share of the wrong programs flagged at the threshold that flags the share *at* of the right ones; its mean if
    *at* is an array. The curve is interpolated linearly between thresholds, so that tied scores count as a random
    choice among them."""
    x, y = roc(right, wrong, w_right, w_wrong)
    at = np.atleast_1d(at)
    k = np.minimum(np.searchsorted(x, at, side="right"), len(x) - 1)      # x[k - 1] <= at < x[k]
    step = np.where(x[k] > x[k - 1], x[k] - x[k - 1], 1)
    return float(np.mean(y[k - 1] + (y[k] - y[k - 1]) * np.clip((at - x[k - 1]) / step, 0, 1)))


def primary(right, wrong, w_right=None, w_wrong=None):
    """Mean catch rate over the false-rejection rates of BUDGETS: the partial area under the curve up to 20%."""
    return catch(right, wrong, w_right, w_wrong, BUDGETS)


def auc(right, wrong, w_right=None, w_wrong=None):
    w_right = np.ones(len(right)) if w_right is None else w_right
    w_wrong = np.ones(len(wrong)) if w_wrong is None else w_wrong
    d = wrong[:, None] - right[None]
    return float((w_wrong[:, None] * w_right[None] * ((d > 0) + 0.5 * (d == 0))).sum() / w_wrong.sum() / w_right.sum())


def gap(items, stat=primary, weight=None):
    """mean(NeuroLang, ProvSQL) - SQL, averaged over checkers. *items*: {(checker, lang): (score, wrong, template)},
    three arrays; *weight*: the count of each template."""
    v = {}
    for k, (s, w, t) in items.items():
        c = np.ones(len(s)) if weight is None else weight[t].astype(float)
        if c[w].sum() == 0 or c[~w].sum() == 0:
            return np.nan
        v[k] = stat(s[~w], s[w], c[~w], c[w])
    checkers = {c for c, _ in v}
    return np.mean([(v[c, "neurolang"] + v[c, "provsql"]) / 2 - v[c, "sql"] for c in checkers])


def interval(items, stat=primary, draws=2000, seed=0):
    """The 95% interval of the gap, by resampling the templates that occur in *items*."""
    rng = np.random.default_rng(seed)
    names = np.unique(np.concatenate([t for _, _, t in items.values()]))
    templates = len(names)
    items = {k: (s, w, np.searchsorted(names, t)) for k, (s, w, t) in items.items()}
    g = [gap(items, stat, np.bincount(rng.integers(templates, size=templates), minlength=templates))
         for _ in range(draws)]
    return np.nanpercentile(g, [2.5, 97.5])
