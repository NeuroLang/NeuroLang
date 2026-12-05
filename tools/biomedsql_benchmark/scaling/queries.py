"""The queries of PROTOCOL.md, each written in the three languages, with its
closed form (read-once shapes) and its possible-worlds semantics.

``QUERIES[id]`` has:

* ``tables``: the relations the query reads (every system loads exactly these);
* ``nl``: the NeuroLang program, its answer being the rows of ``ans``;
* ``problog``: the ProbLog rules and queries, over facts ``te(...)`` etc.
  (see ``RELATIONS``);
* ``scallop``: the Scallop rules; ``scallop_post``: how the answer is
  completed outside Scallop (``None``, ``'sum'`` or ``'ratio'``);
* ``provsql`` (amendment 3): the ProvSQL form, ``{"tokens": SQL, "eval":
  "each" | "ratio" | "expected", "expected": SQL}``.  ``tokens`` (one statement, or a list whose one-row results are
  concatenated) is the provenance phase: one
  row per answer, the answer's key columns and its provenance token(s), the
  columns named ``tok...`` (ProvSQL appends its own ``provsql`` column to the
  result of a query over a tracked table: ignored)
  (``provenance()`` over a ``GROUP BY`` / ``SELECT DISTINCT``, the
  disjunction of the answer's derivations); ``eval`` is the probability
  phase (see ``run_one.run_provsql``);
* ``answer_column``: (table, column) whose values are the candidate answers
  of a multi-answer query (the ProbLog option ``per_answer``; ``None`` for
  the queries with one answer);
* ``kind``: ``safe`` or ``unsafe`` (non-hierarchical, #P-hard);
* ``closed``: ``closed(tables) -> {answer key: probability}`` where one exists;
* ``worlds``: ``worlds(world) -> {answer key: 0/1 or count}``, the semantics on
  one possible world (a dict of sets of tuples), for the brute-force check.
"""

import numpy as np
import pandas as pd

# relation name -> (CSV columns, short name used in ProbLog / Scallop)
RELATIONS = {
    "test_evidence": (["dataset", "gene", "disease"], "te"),
    "dataset_reliable": (["dataset"], "reliab"),
    "snp_causal": (["snp", "gene", "disease"], "sc"),
    "snp_flag": (["snp"], "flag"),
    "gene_marker": (["gene"], "marker"),
    "drug_target": (["drug", "gene"], "target"),
    "dataset_organ": (["dataset", "organ"], "organ"),
}
UNCERTAIN = {"test_evidence", "dataset_reliable", "snp_causal", "snp_flag", "gene_marker"}
SUM = "ans(s) :- AGGREGATE[](p(u, q) @ sum(q)) = s"


def one_minus_prod(p):
    return 1.0 - float(np.prod(1.0 - np.asarray(p, float)))


def exists_by(df, by):
    """P(some row) per value of the column(s) ``by``."""
    return df.groupby(by).prob.apply(lambda p: one_minus_prod(p))


# ---------------------------------------------------------------- closed forms
def closed_s1(t):
    return {(k,): v for k, v in exists_by(t["test_evidence"], "disease").items()}


def closed_s2(t):
    te = t["test_evidence"]
    te = te[te.disease == "AD"]
    genes = set(t["drug_target"].gene)
    pg = exists_by(te[te.gene.isin(genes)], "gene")
    return {(): one_minus_prod(pg.values)}


def per_dataset(t, disease):
    te = t["test_evidence"]
    return exists_by(te[te.disease == disease], "dataset")


def closed_s3(t):
    rel = t["dataset_reliable"].set_index("dataset").prob
    ad, pd_ = per_dataset(t, "AD"), per_dataset(t, "PD")
    terms = [
        rel[d] * ad.get(d, 0.0) * pd_.get(d, 0.0) for d in rel.index
    ]
    return {(): one_minus_prod(terms)}


def closed_s4(t):
    rel = t["dataset_reliable"].set_index("dataset").prob
    brain = set(t["dataset_organ"].query("organ == 'brain'").dataset)
    e = per_dataset(t, "AD")
    terms = [
        (e[d] if d in brain else rel.get(d, 0.0) * e[d]) for d in e.index
    ]
    return {(): one_minus_prod(terms)}


def closed_s5(t):
    rel = t["dataset_reliable"].set_index("dataset").prob
    brain = set(t["dataset_organ"].query("organ == 'brain'").dataset)
    e = per_dataset(t, "AD")
    not_a = np.prod([1 - rel.get(d, 0.0) * e[d] for d in e.index])
    not_b = np.prod([1 - e[d] for d in e.index if d in brain])
    not_ab = np.prod([
        (1 - e[d]) if d in brain else 1 - rel.get(d, 0.0) * e[d]
        for d in e.index
    ])
    pb = 1 - not_b
    return {(): float((1 - not_a - not_b + not_ab) / pb)}


def closed_s6(t):
    rel = t["dataset_reliable"].set_index("dataset").prob
    te = t["test_evidence"]
    te = te[te.disease == "AD"].copy()
    te["q"] = te.prob * te.dataset.map(rel).fillna(0.0)
    return {(): float(te.groupby("gene").q.apply(one_minus_prod).sum())}


# ---------------------------------------------------------------- semantics
def w_s1(w):
    return {(s,): float(any(x[2] == s for x in w["te"])) for s in {x[2] for x in w["te"]}}


def w_s2(w):
    genes = {g for _, g in w["target"]}
    return {(): float(any(x[2] == "AD" and x[1] in genes for x in w["te"]))}


def w_s3(w):
    rel = {d for (d,) in w["reliab"]}
    return {(): float(any(
        a[0] == b[0] and a[0] in rel and a[2] == "AD" and b[2] == "PD"
        for a in w["te"] for b in w["te"]
    ))}


def _brain(w):
    return {d for d, o in w["organ"] if o == "brain"}


def w_s4(w):
    rel, brain = {d for (d,) in w["reliab"]}, _brain(w)
    return {(): float(any(
        x[2] == "AD" and (x[0] in brain or x[0] in rel) for x in w["te"]
    ))}


def w_s5(w):
    rel, brain = {d for (d,) in w["reliab"]}, _brain(w)
    a = any(x[2] == "AD" and x[0] in rel for x in w["te"])
    b = any(x[2] == "AD" and x[0] in brain for x in w["te"])
    return {"a_and_b": float(a and b), "b": float(b)}


def w_s6(w):
    rel = {d for (d,) in w["reliab"]}
    return {(): float(len({
        x[1] for x in w["te"] if x[2] == "AD" and x[0] in rel
    }))}


def w_u1(w):
    flags, markers = {s for (s,) in w["flag"]}, {g for (g,) in w["marker"]}
    return {(): float(any(
        x[0] in flags and x[2] == "AD" and x[1] in markers for x in w["sc"]
    ))}


def w_u2(w):
    rel = {d for (d,) in w["reliab"]}
    return {(): float(any(
        a[2] == "AD" and a[0] in rel and b[2] == "AD" and a[1] == b[1]
        for a in w["te"] for b in w["sc"]
    ))}


# ---------------------------------------------------------------- ProvSQL
def _exists(body):
    """The provenance token of the Boolean query ``EXISTS ... FROM body``: one
    row, the disjunction of the derivations (``SELECT DISTINCT``)."""
    return f"SELECT provenance() AS tok FROM (SELECT DISTINCT true AS b FROM {body}) q"


TE_AD_R = ("test_evidence e JOIN dataset_reliable r ON r.dataset = e.dataset "
           "WHERE e.disease = 'AD'")
TE_AD_O = ("test_evidence e JOIN dataset_organ o ON o.dataset = e.dataset "
           "WHERE e.disease = 'AD' AND o.organ = 'brain'")


QUERIES = {
    "S1": dict(
        title="existence over rows, by disease",
        kind="safe",
        tables=["test_evidence"],
        nl="ans(s, PROB) :- test_evidence(d, g, s)",
        problog='ans(S) :- te(D, G, S).\nquery(ans(_)).',
        scallop="ans(s) = te(d, g, s)",
        scallop_post=None, closed=closed_s1, worlds=w_s1,
        answer_column=("test_evidence", "disease"),
        provsql=dict(tokens="SELECT disease, provenance() AS tok FROM test_evidence "
                            "GROUP BY disease", eval="each"),
    ),
    "S2": dict(
        title="existence through a join with a deterministic table",
        kind="safe",
        tables=["test_evidence", "drug_target"],
        nl="ans(PROB) :- drug_target(x, g) & test_evidence(d, g, 'AD')",
        problog='ans :- target(X, G), te(D, G, "AD").\nquery(ans).',
        scallop='ans() = target(x, g), te(d, g, "AD")',
        scallop_post=None, closed=closed_s2, worlds=w_s2,
        provsql=dict(tokens=_exists(
            "drug_target t JOIN test_evidence e ON e.gene = t.gene "
            "WHERE e.disease = 'AD'"), eval="each"),
    ),
    "S3": dict(
        title="shared variable across two atoms of one table and a third table",
        kind="safe",
        tables=["test_evidence", "dataset_reliable"],
        nl="ans(PROB) :- dataset_reliable(d) & test_evidence(d, g1, 'AD') "
           "& test_evidence(d, g2, 'PD')",
        problog='ans :- reliab(D), te(D, G1, "AD"), te(D, G2, "PD").\nquery(ans).',
        scallop='ans() = reliab(d), te(d, g1, "AD"), te(d, g2, "PD")',
        scallop_post=None, closed=closed_s3, worlds=w_s3,
        provsql=dict(tokens=_exists(
            "dataset_reliable r JOIN test_evidence a ON a.dataset = r.dataset "
            "JOIN test_evidence b ON b.dataset = r.dataset "
            "WHERE a.disease = 'AD' AND b.disease = 'PD'"), eval="each"),
    ),
    "S4": dict(
        title="union of two conjunctive queries sharing tuples",
        kind="safe",
        tables=["test_evidence", "dataset_reliable", "dataset_organ"],
        nl="e() :- test_evidence(d, g, 'AD') & dataset_organ(d, 'brain')\n"
           "e() :- test_evidence(d, g, 'AD') & dataset_reliable(d)\n"
           "ans(PROB) :- e()",
        problog='ans :- te(D, G, "AD"), organ(D, "brain").\n'
                'ans :- te(D, G, "AD"), reliab(D).\nquery(ans).',
        scallop='ans() = te(d, g, "AD"), organ(d, "brain")\n'
                'ans() = te(d, g, "AD"), reliab(d)',
        scallop_post=None, closed=closed_s4, worlds=w_s4,
        provsql=dict(tokens="SELECT provenance() AS tok FROM ("
            "SELECT true AS b FROM " + TE_AD_O + " UNION "
            "SELECT true AS b FROM " + TE_AD_R + ") q", eval="each"),
    ),
    "S5": dict(
        title="conditional probability",
        kind="safe",
        tables=["test_evidence", "dataset_reliable", "dataset_organ"],
        nl="ans(PROB) :- (test_evidence(d, g, 'AD') & dataset_reliable(d)) // "
           "(test_evidence(d2, g2, 'AD') & dataset_organ(d2, 'brain'))",
        problog='a :- te(D, G, "AD"), reliab(D).\n'
                'b :- te(D, G, "AD"), organ(D, "brain").\n'
                'evidence(b, true).\nquery(a).',
        # no conditioning in Scallop: P(A and B) / P(B), two relations
        scallop='a() = te(d, g, "AD"), reliab(d)\n'
                'b() = te(d, g, "AD"), organ(d, "brain")\n'
                'a_and_b() = a(), b()',
        scallop_post="ratio", closed=closed_s5, worlds=w_s5,
        # P(A and B) / P(B): two probability_evaluate calls, one division;
        # the tokens of A and B and of B, two statements
        provsql=dict(tokens=[
            _exists(f"(SELECT DISTINCT true FROM {TE_AD_R}) a, "
                    f"(SELECT DISTINCT true FROM {TE_AD_O}) b"),
            _exists(TE_AD_O)], eval="ratio"),
    ),
    "S6": dict(
        title="expected count (sum of per-answer probabilities)",
        kind="safe",
        tables=["test_evidence", "dataset_reliable"],
        nl="p(u, PROB) :- test_evidence(d, u, 'AD') & dataset_reliable(d)\n" + SUM,
        problog='ans(G) :- te(D, G, "AD"), reliab(D).\nquery(ans(_)).',
        scallop='ans(g) = te(d, g, "AD"), reliab(d)',
        scallop_post="sum", closed=closed_s6, worlds=w_s6,
        answer_column=("test_evidence", "gene"),
        # ProvSQL's expected value of COUNT over the distinct genes: one
        # statement (its provenance and probability phases are not separable)
        provsql=dict(tokens=None, eval="expected",
                     expected="SELECT expected(COUNT(*)) AS tok FROM (SELECT "
                              "DISTINCT e.gene FROM " + TE_AD_R + ") g"),
    ),
    "U1": dict(
        title="R(x), S(x, y), T(y)",
        kind="unsafe",
        tables=["snp_flag", "snp_causal", "gene_marker"],
        nl="ans(PROB) :- snp_flag(s) & snp_causal(s, g, 'AD') & gene_marker(g)",
        problog='ans :- flag(S), sc(S, G, "AD"), marker(G).\nquery(ans).',
        scallop='ans() = flag(s), sc(s, g, "AD"), marker(g)',
        scallop_post=None, closed=None, worlds=w_u1,
        provsql=dict(tokens=_exists(
            "snp_flag f JOIN snp_causal c ON c.snp = f.snp "
            "JOIN gene_marker m ON m.gene = c.gene WHERE c.disease = 'AD'"),
            eval="each"),
    ),
    "U2": dict(
        title="dataset_reliable(d), test_evidence(d, g), snp_causal(s, g)",
        kind="unsafe",
        tables=["dataset_reliable", "test_evidence", "snp_causal"],
        nl="ans(PROB) :- dataset_reliable(d) & test_evidence(d, g, 'AD') "
           "& snp_causal(s, g, 'AD')",
        problog='ans :- reliab(D), te(D, G, "AD"), sc(S, G, "AD").\nquery(ans).',
        scallop='ans() = reliab(d), te(d, g, "AD"), sc(s, g, "AD")',
        scallop_post=None, closed=None, worlds=w_u2,
        provsql=dict(tokens=_exists(
            "dataset_reliable r JOIN test_evidence e ON e.dataset = r.dataset "
            "JOIN snp_causal c ON c.gene = e.gene "
            "WHERE e.disease = 'AD' AND c.disease = 'AD'"), eval="each"),
    ),
}


def load_tables(directory, names=None):
    import pathlib

    d = pathlib.Path(directory)
    return {n: pd.read_csv(d / f"{n}.csv") for n in names or RELATIONS}


def uncertain_rows(query, directory):
    """Number of uncertain tuples the query loads."""
    t = load_tables(directory, QUERIES[query]["tables"])
    return int(sum(len(v) for n, v in t.items() if n in UNCERTAIN))
