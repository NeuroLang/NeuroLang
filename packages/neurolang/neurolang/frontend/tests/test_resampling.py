"""Tests of the resampling of a probabilistic choice, ``RESAMPLE``."""
import numpy as np
import pytest

from nl_expr.exceptions import ForbiddenExpressionError
from neurolang.frontend import NeurolangPDL
from neurolang.frontend.resampling import resampling_ratios

STUDIES = [f"s{i:02d}" for i in range(12)]
RNG = np.random.default_rng(0)
ACTIVATES = [
    (s, r) for s in STUDIES for r in ("r1", "r2") if RNG.random() < .5
]
MENTIONS = [
    (s, t) for s in STUDIES for t in ("t1", "t2", "t3") if RNG.random() < .5
]
N = 7

PROGRAM = """
active_region(r) :- region(r), selected_study(s), activates(s, r).
mentioned_term(t) :- term(t), selected_study(s), mentions(s, t).
cooccurrence(r, t) :- region(r), term(t), selected_study(s), \
activates(s, r), mentions(s, t).
region_probability(r, p) :- PROB[active_region(r)] = p.
term_probability(t, p) :- PROB[mentioned_term(t)] = p.
joint_probability(r, t, p) :- PROB[cooccurrence(r, t)] = p.
bayes_factor(r, t, bf) :- joint_probability(r, t, p_rt), \
region_probability(r, p_r), term_probability(t, p_t), \
(bf == (p_rt / p_r) / ((p_t - p_rt) / (1.0 - p_r))).
given(r, t, p) :- PROB[activates(s, r) & selected_study(s) // \
mentions(s, t) & selected_study(s)] = p.
"""


def engine(choice):
    nl = NeurolangPDL()
    nl.add_tuple_set(ACTIVATES, name="activates")
    nl.add_tuple_set(MENTIONS, name="mentions")
    nl.add_tuple_set([("r1",), ("r2",)], name="region")
    nl.add_tuple_set([("t1",), ("t2",), ("t3",)], name="term")
    choice(nl)
    nl.execute_datalog_program(PROGRAM)
    return nl


def uniform(nl):
    nl.add_uniform_probabilistic_choice_over_set(
        [(s,) for s in STUDIES], name="selected_study"
    )


def rows(nl, query):
    return {
        row[:-1]: row[-1]
        for row in nl.execute_datalog_program(query)
        .as_pandas_dataframe().itertuples(index=False)
    }


@pytest.fixture(scope="module")
def resampled():
    nl = engine(uniform)
    nl.add_resampling("boot_studies", "selected_study", n=N)
    nl.execute_datalog_program("""
bf_rep(b, r, t, bf) :- RESAMPLE[boot_studies](bayes_factor(r, t, bf)) = b.
given_rep(b, r, t, p) :- RESAMPLE[boot_studies](given(r, t, p)) = b.
""")
    return nl


@pytest.mark.parametrize("measure", ["bayes_factor", "given"])
def test_replicates_are_the_program_on_reweighted_choices(resampled, measure):
    rep = "bf_rep" if measure == "bayes_factor" else "given_rep"
    got = rows(resampled, f"ans(b, r, t, x) :- {rep}(b, r, t, x).")
    ratios = resampling_ratios(np.full(len(STUDIES), 1 / len(STUDIES)), N)
    for b in range(N):
        replicate = engine(lambda nl: nl.add_probabilistic_choice_from_tuples(
            [(float(ratios[b, i]) / len(STUDIES), s)
             for i, s in enumerate(STUDIES)],
            name="selected_study",
        ))
        expected = rows(replicate, f"ans(r, t, x) :- {measure}(r, t, x).")
        for (r, t), x in expected.items():
            if np.isfinite(x):
                assert got[(b, r, t)] == pytest.approx(x)


def test_interval_of_the_replicates(resampled):
    ci = rows(resampled, """
ans(r, t, percentile(x, 2.5), percentile(x, 97.5)) :- bf_rep(b, r, t, x).
""")
    reps = rows(resampled, "ans(b, r, t, x) :- bf_rep(b, r, t, x).")
    for (r, t, lo), hi in ci.items():
        values = [x for (b, r_, t_), x in reps.items() if (r_, t_) == (r, t)]
        assert (lo, hi) == pytest.approx(
            tuple(np.nanpercentile(values, [2.5, 97.5]))
        )


def test_resamplings_share_their_replicates(resampled):
    joined = rows(resampled, """
ans(b, r, t, x, p) :- bf_rep(b, r, t, x), given_rep(b, r, t, p).
""")
    assert {b for b, *_ in joined} == set(range(N))


def test_a_second_resample_reuses_the_rules(resampled):
    before = set(resampled.program_ir.intensional_database())
    resampled.execute_datalog_program(
        "again(b, r, t, x) :- RESAMPLE[boot_studies](bayes_factor(r, t, x))"
        " = b."
    )
    added = set(resampled.program_ir.intensional_database()) - before
    assert {s.name for s in added} == {"again"}


def test_resampling_of_a_weighted_choice():
    probabilities = np.linspace(1, 2, len(STUDIES))
    probabilities /= probabilities.sum()

    def weighted(nl):
        nl.add_probabilistic_choice_from_tuples(
            list(zip(map(float, probabilities), STUDIES)),
            name="selected_study",
        )

    nl = engine(weighted)
    nl.add_resampling("boot", "selected_study", n=3, scheme="multinomial")
    got = rows(nl, """
rep(b, r, p) :- RESAMPLE[boot](region_probability(r, p)) = b.
ans(b, r, p) :- rep(b, r, p).
""")
    ratios = resampling_ratios(probabilities, 3, "multinomial")
    for b in range(3):
        replicate = engine(lambda nl: nl.add_probabilistic_choice_from_tuples(
            list(zip(map(float, probabilities * ratios[b]), STUDIES)),
            name="selected_study",
        ))
        for (r,), p in rows(
            replicate, "ans(r, p) :- region_probability(r, p)."
        ).items():
            assert got[(b, r)] == pytest.approx(p)


@pytest.mark.parametrize(
    "scheme, size",
    [("bayesian", None), ("multinomial", None), ("poisson", None),
     ("subsample", 4)],
)
def test_ratios_are_probabilities_of_the_replicates(scheme, size):
    probabilities = np.full(10, .1)
    ratios = resampling_ratios(probabilities, 2000, scheme, seed=1, size=size)
    assert ratios.shape == (2000, 10)
    assert (ratios >= 0).all()
    assert ratios @ probabilities == pytest.approx(np.ones(2000))
    if size is not None:
        assert ((ratios > 0).sum(axis=1) == size).all()
        assert (ratios > 0).mean(axis=0) == pytest.approx(
            np.full(10, size / 10), abs=.05
        )


def test_subsample_ratios_of_a_weighted_choice_are_equal_on_the_subset():
    probabilities = np.linspace(1, 2, 10)
    probabilities /= probabilities.sum()
    ratios = resampling_ratios(probabilities, 2000, "subsample", 1, size=4)
    assert (ratios > 0).mean(axis=0) == pytest.approx(np.full(10, .4), abs=.05)
    for row in ratios:
        assert row[row > 0] == pytest.approx(row[row > 0][0])


def test_unknown_scheme():
    with pytest.raises(ValueError, match="scheme"):
        resampling_ratios(np.full(2, .5), 3, "jackknife")


def test_a_predicate_without_probabilities_is_refused():
    nl = engine(uniform)
    nl.add_resampling("boot", "selected_study", n=2)
    with pytest.raises(ForbiddenExpressionError, match="nothing to resample"):
        nl.execute_datalog_program(
            "rep(b, r) :- RESAMPLE[boot](region(r)) = b."
        )


def test_resampling_needs_a_choice():
    nl = engine(uniform)
    with pytest.raises(ValueError, match="not a probabilistic choice"):
        nl.add_resampling("boot", "region")


def test_resample_after_the_rules_changed():
    nl = engine(uniform)
    nl.add_resampling("boot", "selected_study", n=5)
    query = """
rep(b, r, p) :- RESAMPLE[boot](region_probability(r, p)) = b.
ans(b, r, p) :- rep(b, r, p).
"""
    before = rows(nl, query)
    nl.execute_datalog_program(
        "active_region(r) :- region(r), selected_study(s), mentions(s, 't1')."
    )
    after = rows(nl, query.replace("rep", "rep2"))
    expected = rows(nl, "ans(r, p) :- region_probability(r, p).")
    assert after != before
    assert np.mean([after[(b, "r1")] for b in range(5)]) == pytest.approx(
        expected[("r1",)], abs=.2
    )
    # The same query again, under another name, sums in an order of its
    # own: the same values to the last bits.
    assert rows(nl, query.replace("rep", "rep3")) == pytest.approx(after)


def test_resample_in_a_query(resampled):
    res = rows(resampled, """
ans(b, x) :- RESAMPLE[boot_studies](bayes_factor('r1', 't1', x)) = b.
""")
    reps = rows(resampled, "ans(b, r, t, x) :- bf_rep(b, r, t, x).")
    assert res == pytest.approx({
        (b,): x for (b, r, t), x in reps.items() if (r, t) == ("r1", "t1")
    })


def test_resample_beside_an_exists_in_the_aggregate_of_a_query(resampled):
    body = "RESAMPLE[boot_studies](bayes_factor(r, 't1', x)) = b"
    expected = rows(resampled, f"ans(b, sum(x)) :- {body}.")
    assert rows(
        resampled, f"ans(b, sum(x)) :- {body}, exists(t; term(t))."
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "scheme, size",
    [("bayesian", None), ("multinomial", None), ("poisson", None),
     ("subsample", 4)],
)
def test_replicate_sums_are_the_weighted_sums_of_the_outcomes(scheme, size):
    nl = NeurolangPDL()
    nl.add_tuple_set(MENTIONS, name="mentions")
    nl.add_uniform_probabilistic_choice_over_set(
        ACTIVATES, name="selected_activation"
    )
    nl.add_resampling(
        "boot", "selected_activation", n=N, scheme=scheme, size=size
    )
    got = rows(nl, """
term_probability(t, PROB) :- selected_activation(s, r), mentions(s, t).
rep(b, t, p) :- RESAMPLE[boot](term_probability(t, p)) = b.
ans(b, t, p) :- rep(b, t, p).
""")
    expected = rows(nl, """
per_outcome(s, r, t, PROB) :- selected_activation(s, r), mentions(s, t).
weighted(b, s, r, t, x) :- boot(b, s, r, w), per_outcome(s, r, t, p), \
(x == w * p).
summed(b, t, sum(x)) :- weighted(b, s, r, t, x).
ans(b, t, p) :- summed(b, t, p).
""")
    assert {b for b, _ in got} == set(range(N))
    assert got == pytest.approx(expected)


def test_a_rule_over_a_choice_rule_with_a_repeated_head_variable():
    # mentioned(s, s) has its study twice in its head; the replicates of
    # the rule over it must keep the activation of its body.
    nl = engine(uniform)
    nl.add_tuple_set([(s,) for s, t in MENTIONS if t == "t1"], name="t1")
    nl.add_tuple_set([(s,) for s, r in ACTIVATES if r == "r1"], name="r1")
    nl.add_resampling("boot", "selected_study", n=N)
    nl.execute_datalog_program("""
mentioned(s, s) :- t1(s), selected_study(s).
nested(c, s) :- mentioned(c, s), r1(s).
flat(s) :- t1(s), r1(s), selected_study(s).
p_nested(PROB) :- nested(c, s).
p_flat(PROB) :- flat(s).
r_nested(b, p) :- RESAMPLE[boot](p_nested(p)) = b.
r_flat(b, p) :- RESAMPLE[boot](p_flat(p)) = b.
""")
    point = rows(nl, "ans(n, f) :- p_nested(n), p_flat(f).")
    assert [n for (n,), f in point.items()] == pytest.approx(
        list(point.values())
    )
    reps = rows(nl, "ans(b, n, f) :- r_nested(b, n), r_flat(b, f).")
    assert len(reps) == N
    for (b, n), f in reps.items():
        assert n == pytest.approx(f)


def test_replicates_a_program_keeps_give_the_same_intervals():
    """A program keeping its tables (``derived_tables``, an engine's build)
    takes the replicates it kept, rather than draw them again, and they
    give the same sums."""
    kept, calls = {}, []

    def derived_tables(kind, frames, parameters, compute):
        calls.append(kind)
        key = kind, parameters, tuple(map(len, frames))
        if key not in kept:
            # as read back from a file: a table of its own, columns named
            kept[key] = compute().copy()
        return kept[key]

    query = """
rep(b, t, p) :- RESAMPLE[boot](term_probability(t, p)) = b.
ans(b, t, p) :- rep(b, t, p).
"""
    answers = []
    for keeping in (False, True, True):
        nl = engine(uniform)
        if keeping:
            nl.program_ir.derived_tables = derived_tables
        nl.add_resampling("boot", "selected_study", n=N, seed=3)
        answers.append(rows(nl, query))
    assert calls == ["resampling", "resampling"] and len(kept) == 1
    assert answers[0] and answers[1] == answers[0] == answers[2]


def test_a_resampling_without_replicates_is_refused():
    nl = engine(uniform)
    with pytest.raises(ValueError, match="n=0"):
        nl.add_resampling("boot", "selected_study", n=0)


def test_subsample_replicates_are_the_means_over_the_subsample():
    size = 5
    nl = engine(uniform)
    nl.add_resampling(
        "perm", "selected_study", n=N, scheme="subsample", size=size
    )
    got = rows(nl, """
rep(b, r, p) :- RESAMPLE[perm](region_probability(r, p)) = b.
ans(b, r, p) :- rep(b, r, p).
""")
    perm = nl.execute_datalog_program("ans(b, s, w) :- perm(b, s, w).")
    perm = perm.as_pandas_dataframe()
    perm = perm[perm.iloc[:, 2] > 0]
    for b in range(N):
        studies = set(perm[perm.iloc[:, 0] == b].iloc[:, 1])
        assert len(studies) == size
        for r in ("r1", "r2"):
            hits = sum((s, r) in ACTIVATES for s in studies)
            assert got.get((b, r), 0.) == pytest.approx(hits / size)


def test_subsample_sizes_are_checked():
    probabilities = np.full(len(STUDIES), 1 / len(STUDIES))
    for size in (0, len(STUDIES) + 1):
        with pytest.raises(ValueError, match="size"):
            resampling_ratios(probabilities, 3, "subsample", size=size)
    nl = engine(uniform)
    with pytest.raises(ValueError, match="size"):
        nl.add_resampling(
            "perm", "selected_study", n=2, scheme="subsample",
            size=len(STUDIES) + 1,
        )
    with pytest.raises(ValueError, match="size"):
        nl.add_resampling("boot", "selected_study", n=2, size=3)


QUERY = "ans(b, r, p) :- RESAMPLE[perm{size}](region_probability(r, p)) = b."


def test_resample_size_is_the_eager_subsample():
    eager = engine(uniform)
    eager.add_resampling(
        "perm", "selected_study", n=N, scheme="subsample", size=5
    )
    template = engine(uniform)
    template.add_resampling("perm", "selected_study", n=N, scheme="subsample")
    assert "perm" not in template.resamplings
    assert rows(template, QUERY.format(size=", 5")) == pytest.approx(
        rows(eager, QUERY.format(size=""))
    )


def test_resample_sizes_are_kept_apart():
    nl = engine(uniform)
    nl.add_resampling("perm", "selected_study", n=N, scheme="subsample")
    first = rows(nl, QUERY.format(size=", 5"))
    assert rows(nl, QUERY.format(size=", 5")) == first
    assert rows(nl, QUERY.format(size=", 6")) != first


def test_resample_size_in_a_scope_is_drawn_again():
    nl = engine(uniform)
    nl.add_resampling("perm", "selected_study", n=N, scheme="subsample")
    results = []
    for _ in range(2):
        with nl.scope:
            results.append(rows(nl, QUERY.format(size=", 5")))
    assert results[0] and results[0] == pytest.approx(results[1])


def scoped_rows(nl, query):
    with nl.scope:
        return rows(nl, query)


def test_redeclaring_a_template_drops_its_sizes():
    nl = engine(uniform)
    nl.add_resampling("perm", "selected_study", n=N, scheme="subsample")
    first = scoped_rows(nl, QUERY.format(size=", 5"))
    nl.add_resampling(
        "perm", "selected_study", n=N, scheme="subsample", seed=1
    )
    fresh = engine(uniform)
    fresh.add_resampling(
        "perm", "selected_study", n=N, scheme="subsample", seed=1
    )
    again = scoped_rows(nl, QUERY.format(size=", 5"))
    assert again != first
    assert again == scoped_rows(fresh, QUERY.format(size=", 5"))


def test_redeclaring_as_an_eager_subsample_drops_the_sizes():
    nl = engine(uniform)
    nl.add_resampling("perm", "selected_study", n=N, scheme="subsample")
    first = scoped_rows(nl, QUERY.format(size=", 5"))
    options = dict(scheme="subsample", seed=1, size=3)
    nl.add_resampling("perm", "selected_study", n=N, **options)
    fresh = engine(uniform)
    fresh.add_resampling("perm", "selected_study", n=N, **options)
    again = scoped_rows(nl, QUERY.format(size=", 5"))
    assert again != first
    assert again == scoped_rows(fresh, QUERY.format(size=", 5"))


def test_resample_size_refusals():
    nl = engine(uniform)
    nl.add_resampling("perm", "selected_study", n=N, scheme="subsample")
    nl.add_resampling("boot", "selected_study", n=N)
    with pytest.raises(ValueError, match="needs a size"):
        nl.execute_datalog_program(QUERY.format(size=""))
    with pytest.raises(ValueError, match="subsample"):
        nl.execute_datalog_program(
            QUERY.format(size=", 5").replace("perm", "boot")
        )
    with pytest.raises(ValueError, match="not a resampling"):
        nl.execute_datalog_program(
            QUERY.format(size=", 5").replace("perm", "other")
        )
    for size in (0, -1):
        with pytest.raises(ValueError, match="size"):
            nl.execute_datalog_program(QUERY.format(size=f", {size}"))


def test_redeclaring_an_eager_resampling_draws_again():
    """Outside ``nl.scope``, a redeclaration with another seed does not
    reuse the replicates that the old one drew."""

    def draws(nl, head):
        nl.execute_datalog_program(
            f"{head}(b, r, p) :- RESAMPLE[boot](region_probability(r, p)) = b."
        )
        return nl.solve_all()[head].as_pandas_dataframe().to_dict("split")[
            "data"
        ]

    nl = engine(uniform)
    nl.add_resampling("boot", "selected_study", n=N, seed=0)
    first = draws(nl, "first")
    nl.add_resampling("boot", "selected_study", n=N, seed=1)
    fresh = engine(uniform)
    fresh.add_resampling("boot", "selected_study", n=N, seed=1)
    again = draws(nl, "again")
    assert sorted(again) == sorted(draws(fresh, "again"))
    assert sorted(again) != sorted(first)
