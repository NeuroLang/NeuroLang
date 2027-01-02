"""Post hoc, 2027-01-02: an independent recount of the right answers that come from wrong programs. No model call.

    python h2/recheck.py families DBS FAM      # FAM/<family>-<n>: the stored tables with one kind of alteration only
    python h2/recheck.py world DBS OUT         # a second gold: sampled worlds, from the wording of the questions
    python h2/recheck.py values OUT DIR...     # SQL programs and exact gold on each database directory
    python h2/recheck.py report OUT WORLD DBS FAM NEUROLANG...   # recheck.json

It reads the stored records themselves (results/*.jsonl), runs the SQL again and takes no label of faithful.json. A SQL
program is the last query whose result held the agent's answer, and its value is the cell that held it: label.py took the
last cell of the first row of the last query, which for some programs is a count or a check sum. NeuroLang and ProvSQL
print one value, so their stored labels serve. NEUROLANG are outputs of label.py on the databases FAM/probabilities-*.
"""
import collections
import gzip
import itertools
import json
import multiprocessing
import os
import re
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
P = H.parent
UNCERTAIN = {"test_evidence": ["dataset", "gene", "disease"], "dataset_reliable": ["dataset"],
             "indication_success": ["drug", "mesh_heading"], "snp_causal": ["snp", "gene", "disease"]}
RUNS = {"qwen": [f"qwen38-27b-ilaas-a18-s1e{s}/S1" for s in ("", "-rep2", "-rep3")],
        "sonnet": ["sonnet55-anthropic-a18-s1e/S1"]}
QUESTIONS = {q["id"]: q for q in json.load(open(P / "questions_hard.json")) if q["split"] == "scored"}
EASIER = {s: f"qwen38-27b-ilaas-a12-s1e-{s}/S1" for s in ("original", "fresh")}


def records(run, known=QUESTIONS):
    return [r for r in map(json.loads, open(P / "results" / f"{run}.jsonl")) if r["id"] in known]


def easier(s):
    """The scored questions of the original or the fresh set that candidates.json keeps."""
    return {o["id"][2:]: o for o in json.load(open(H / "candidates.json")) if o["set"] == s}


# ------------------------------------------------------------------ one kind of alteration at a time
FAMILIES = {"probabilities": None, "organs": ["dataset_organ"], "targets": ["drug_target", "drug_approved"],
            "rows": list(UNCERTAIN), "hierarchy": ["mesh_parent"]}


def families(dbs, out, n=10):
    dbs, out = Path(dbs), Path(out)
    for (f, tables), k in itertools.product(FAMILIES.items(), range(1, n + 1)):
        d = out / f"{f}-{k:02d}"
        shutil.copytree(dbs / "db00", d, dirs_exist_ok=True)
        if tables:
            for t in tables:
                shutil.copy(dbs / f"db{k:02d}" / f"{t}.parquet", d)
        else:
            rng = np.random.default_rng(k)
            for t in UNCERTAIN:
                x = pd.read_parquet(d / f"{t}.parquet")
                x.assign(prob=np.round(rng.uniform(.05, .95, len(x)), 4)).to_parquet(d / f"{t}.parquet", index=False)


# ------------------------------------------------------------------ gold by sampling, written from the wording
class Worlds:
    def __init__(self, db, n, seed):
        self.t = {t: pd.read_parquet(Path(db) / f"{t}.parquet") for t in [*UNCERTAIN, "drug_target", "dataset_organ", "mesh_parent"]}
        self.n, self.rng, self.seen = n, np.random.default_rng(seed), {}
        self.organ = dict(self.t["dataset_organ"][["dataset", "organ"]].values)
        self.rel = dict(self.t["dataset_reliable"][["dataset", "prob"]].values)

    def hold(self, key, p):
        if key not in self.seen:
            self.seen[key] = self.rng.random(self.n) < p
        return self.seen[key]

    def backed(self, g, D, organ=None, reliable=True):
        """One boolean vector per dataset with evidence for the gene."""
        e = self.t["test_evidence"]
        out = {}
        for d, p in e[(e.gene == g) & (e.disease == D)][["dataset", "prob"]].values:
            if organ and self.organ.get(d) != organ:
                continue
            v = self.hold((d, g, D), p)
            if reliable:
                v = v & self.hold(d, self.rel.get(d, 0))
            out[d] = v
        return out

    def count(self, vs):
        return sum((v.astype(int) for v in vs), np.zeros(self.n, int))

    def some(self, g, D, **k):
        return self.count(self.backed(g, D, **k).values()) > 0

    def genes(self, x):
        t = self.t["drug_target"]
        return sorted(set(t[t.drug == x].gene))

    def under(self, h):
        m, out = self.t["mesh_parent"], {h}
        while True:
            more = out | set(m[m.parent.isin(out)].child)
            if more == out:
                return out
            out = more

    def succeeds(self, x, h):
        i = self.t["indication_success"]
        i = i[(i.drug == x) & i.mesh_heading.isin(self.under(h))]
        return self.count(self.hold((x, m), p) for m, p in i[["mesh_heading", "prob"]].values)

    def causal(self, g, D):
        c = self.t["snp_causal"]
        c = c[(c.gene == g) & (c.disease == D)]
        return self.count(self.hold((s, g), p) for s, p in c[["snp", "prob"]].values)


def asked(w, t, p):
    """(event, given) of the question, as boolean vectors over the sampled worlds."""
    D, g, h, x, y = (p.get(k) for k in ("D", "g", "h", "x", "y"))
    gs = [p[k] for k in sorted(p) if k[0] == "g" and k[1:].isdigit()]
    n_genes = lambda: w.count(w.some(k, D) for k in gs)
    aimed = lambda d: w.count(w.some(k, D) for k in w.genes(d))
    rel = lambda k, D, **o: w.count(w.backed(k, D, **o).values())
    yes = np.ones(w.n, bool)
    return {
        "H1": lambda: (n_genes() == 3, yes), "H2": lambda: (n_genes() >= 2, yes), "H5": lambda: (n_genes() >= 3, yes),
        "H3": lambda: ((aimed(x) > 0) & (aimed(y) > 0), yes), "H4": lambda: (w.causal(g, D) >= 3, yes),
        "H6": lambda: (w.succeeds(x, p["H"]) > 0, yes),
        "H7": lambda: ((w.succeeds(x, p["A"]) > 0) & (w.succeeds(x, p["B"]) > 0), yes),
        "H8": lambda: ((w.succeeds(x, p["H"]) > 0) & (w.succeeds(x, p["C"]) == 0), yes),
        "H9": lambda: ((rel(g, D, organ="brain", reliable=False) >= 2) & (rel(g, D, organ="blood", reliable=False) == 0), yes),
        "H10": lambda: (w.some(g, D, organ="brain") & w.some(h, D, organ="brain")
                        & ~w.some(g, D, organ="blood") & ~w.some(h, D, organ="blood"), yes),
        "H11": lambda: (((rel(g, D) >= 2) & ~w.some(g, D, organ="blood")) | ((rel(h, D) >= 2) & ~w.some(h, D, organ="blood")), yes),
        "H12": lambda: (n_genes() == 3, n_genes() >= 1), "H13": lambda: (rel(g, D) >= 2, rel(g, D) >= 1),
        "H14": lambda: (w.succeeds(x, p["C"]) >= 2, w.succeeds(x, p["H"]) >= 1),
        "H15": lambda: (w.some(g, p["D1"]), w.some(g, p["D2"])),
        "H16": lambda: (w.succeeds(x, p["H"]) > w.succeeds(y, p["H"]), yes),
        "H17": lambda: (aimed(x) > aimed(y), yes),
        "H18": lambda: (rel(g, p["D1"], organ="brain") > rel(g, p["D2"], organ="brain"), yes),
        "H19": lambda: (w.count((w.causal(k, D) > 0) & w.some(k, D) for k in gs) > 0, yes),
        "H20": lambda: (w.count(a & w.backed(h, D)[d] for d, a in w.backed(g, D).items() if d in w.backed(h, D)) > 0, yes),
    }[t]()


def sampled(job):
    db, n = job
    out = []
    for k, q in enumerate(QUESTIONS.values()):
        e, c = asked(Worlds(db, n, [k, int(Path(db).name[2:])]), q["template"], q["params"])
        m = int(c.sum())
        out.append({"id": q["id"], "db": Path(db).name, "n": m, "p": float((e & c).sum() / m) if m else None})
    return out


def world(dbs, out, n=100_000):
    jobs = [(str(Path(dbs) / f"db{i:02d}"), n) for i in (0, 1, 2, 5, 8, 45, 50, 61, 66, 81, 90)]
    with multiprocessing.Pool(4) as pool, open(out, "w") as f:
        for rs in pool.imap(sampled, jobs):
            f.writelines(json.dumps(r) + "\n" for r in rs)


# ------------------------------------------------------------------ the programs
def cell(c):
    """A number as it is (NaN as null), anything else as text."""
    try:
        c = float(c)
        return None if c != c else c
    except (TypeError, ValueError):
        return None if c is None else str(c)[:60]


def values(job):
    import duckdb

    sys.path.insert(0, str(H))
    from label import gold_backend

    db, texts = job
    gold = gold_backend(db)
    con = duckdb.connect(config={"threads": 1})
    for f in Path(db).glob("*.parquet"):
        con.execute(f"CREATE TABLE {f.stem} AS FROM read_parquet('{f}')")
    con.execute("SET enable_external_access = false")
    out = [{"db": Path(db).name, "gold": {i: gold(q).get("gold") for i, q in QUESTIONS.items()}}]
    for t in texts:
        timer = threading.Timer(60, con.interrupt)
        timer.start()
        try:
            rows = con.execute(t).fetchall()
            out.append({"db": Path(db).name, "text": t, "rows": len(rows), "out": [[cell(c) for c in r] for r in rows[:300]]})
        except Exception as e:  # noqa: BLE001
            out.append({"db": Path(db).name, "text": t, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        finally:
            timer.cancel()
    return out


def queries(r):
    """Every query that the agent ran, the last one last."""
    return [s["arguments"]["query"] for s in r["log"] if s.get("tool") == "run_sql" and s["arguments"].get("query")]


def printed(c, a):
    """The number *c* is the answer *a*, at the precision of the answer."""
    digits = len(repr(a).split(".")[-1]) if "e" not in repr(a) else 12
    return isinstance(c, float) and abs(c - a) <= max(1e-9, .51 * 10.0 ** -min(digits, 12))


def program(r):
    """The last query whose result held the agent's answer: the final query or an earlier one; else None."""
    numbers = lambda t: [float(z) for z in re.findall(r"(?<![\w.])\d*\.\d+(?:e-?\d+)?|(?<![\w.])[01](?![\w.])", t)]
    for s in reversed(r["log"]):
        if s.get("tool") == "run_sql" and s["arguments"].get("query"):
            if r["answer"] is not None and any(printed(z, r["answer"]) for z in numbers(str(s["result"]))):
                return s["arguments"]["query"]


def run(out, *dirs):
    rs = [r for fs in RUNS.values() for f in fs for r in records(f)]
    rs += [r for s, f in EASIER.items() for r in records(f, easier(s))]
    texts = sorted({t for r in rs for t in (r["final_query"], program(r)) if t})
    jobs = [(str(d), texts) for top in dirs for d in sorted(Path(top).iterdir())]
    with multiprocessing.Pool(4, maxtasksperchild=4) as pool, open(out, "w") as f:
        for rs in pool.imap(values, jobs):
            f.writelines(json.dumps(r) + "\n" for r in rs)


# ------------------------------------------------------------------ the recount
TOL = 1e-3                                     # the tolerance of the benchmark, for answers and for programs
CONDITIONAL = {"H12": None, "H13": None, "H14": None, "H15": None, "P6a": "blood", "P6c": "brain"}   # organ of the condition
NO_PROGRAM, WIDE = "no query printed the answer", "reads tables that the copies lack"
REFUSED = ("timeout", "InterruptException", "NonLiftableException")
UNCERTAIN_NAMES = {"dataset name": ("dataset_reliable", "dataset"), "heading": ("indication_success", "mesh_heading"),
                   "gene name": ("test_evidence", "gene"), "SNP name": ("snp_causal", "snp")}


def near(v, g, tol=TOL):
    """An empty value is 0: no row supports the event."""
    v = 0.0 if v is None else v
    return isinstance(v, float) and abs(v - g) <= max(tol, tol * abs(g))


class Recount:
    def __init__(self, values, *tops):
        self.gold, self.val, self.top, self.sure = {}, collections.defaultdict(dict), tops, {}
        self.params = {q: o["params"] for q, o in QUESTIONS.items()} | {
            o["id"]: o["params"] for o in json.load(open(H / "candidates.json")) if o["set"] != "hard"}
        for r in map(json.loads, open(values)):
            if "gold" in r:
                self.gold[r["db"]] = r["gold"]
            else:
                self.val[r["text"]][r["db"]] = r
        for n in ("gold", "tangled"):          # the easier sets; the hard ones are computed again by ``values``
            for r in map(json.loads, gzip.open(H / "labels" / f"{n}.jsonl.gz", "rt")):
                if "values" in r and r["key"][:2] in ("o:", "f:"):
                    self.gold[r["db"]][r["key"]] = r["values"].get("gold")
        self.copies = sorted((d for d in self.gold if d.startswith("db")), key=lambda d: int(d[2:]))
        self.family = {f: [d for d in self.gold if d.startswith(f + "-")] for f in FAMILIES}

    def defined(self, d, q, t):
        """The question has a value: not when its condition is impossible, where gold is 0 or NaN."""
        g = self.gold[d].get(q)
        return g is not None and g == g and not (g == 0 and t in CONDITIONAL and not self.possible(d, q, t))

    def possible(self, d, q, t):
        """The condition of a question holds when every row of database *d* holds: each condition is "at least one"."""
        if (d, q) not in self.sure:
            if d not in self.sure:
                w = self.sure[d] = Worlds(next(Path(p) / d for p in self.top if (Path(p) / d).exists()), 1, 0)
                w.hold = lambda key, p: np.ones(1, bool)
            w, p = self.sure[d], self.params[q]
            self.sure[d, q] = bool((w.some(p.get("g0", p.get("g")), p["dis"], organ=CONDITIONAL[t], reliable=False)
                                    if CONDITIONAL[t] else asked(w, t, p)[1]).all())
        return self.sure[d, q]

    def places(self, text, a):
        return [(i, j) for i, row in enumerate(self.val[text]["db00"].get("out", [])) for j, c in enumerate(row) if printed(c, a)]

    def holds(self, text, d, g, places, tol=TOL):
        """A cell that held the answer on the stored tables holds the true value on database *d*."""
        x = self.val[text][d]
        if "error" in x:
            return False
        if not x["out"]:
            return near(None, g, tol)
        words = lambda row: [c for c in row if isinstance(c, str)]
        first = self.val[text]["db00"]["out"]
        return any(j < len(row) and (k == i or len(x["out"]) == 1 or words(row) and words(row) == words(first[i])) and near(row[j], g, tol)
                   for i, j in places for k, row in enumerate(x["out"]))

    def wrong(self, r, text, dbs, tol=TOL, key=None):
        q, places = key or r["id"], self.places(text, r["answer"])
        return [d for d in dbs if self.defined(d, q, r["template"]) and not self.holds(text, d, self.gold[d][q], places, tol)]

    def wide(self, text):
        return any("does not exist" in x.get("error", "") for x in self.val[text].values())

    def empty(self, text, d, places):
        x = self.val[text][d]
        return "error" in x or not x["out"] or all(j >= len(x["out"][0]) or x["out"][0][j] is None for _, j in places)


def copied(text, q, t):
    """What the program holds as a constant although the question does not give it: names and probabilities of the tables."""
    names = {k: set(t[a][b]) for k, (a, b) in UNCERTAIN_NAMES.items()}
    names["heading"] |= set(t["mesh_parent"].child) | set(t["mesh_parent"].parent)
    words = {w.replace("''", "'") for w in re.findall(r"'((?:[^']|'')*)'", text)} - {str(v) for v in QUESTIONS[q]["params"].values()}
    out = [k for k, v in names.items() if words & v]
    probs = {round(p, 6) for u in UNCERTAIN for p in t[u].prob}
    code = re.sub(r"'(?:[^']|'')*'", "", re.sub(r"--.*", "", text))
    return out + ["probability"] * any(round(float(z), 6) in probs for z in re.findall(r"(?<![\w.])0?\.\d+", code))


SIZE = re.compile(r"(?:range|generate_series)\((?:\s*0\s*,)?\s*(?:\d{2,}|1\s*<<\s*\d+|power\(2,\s*\d+\))", re.I)


def cause(c, r, text, bad, tables):
    """The first that applies; the order puts an error on the stored tables themselves first."""
    if c.wrong(r, text, ["db00"], 1e-6):
        return "off on the stored tables, within the tolerance"
    k = copied(text, r["id"], tables)
    if k:
        return "copies from the tables: " + "probability" * ("probability" in k) + "name" * ("probability" not in k)
    if all(c.empty(text, d, c.places(text, r["answer"])) for d in bad):
        return "fails only where a part has no row"
    return "number of rows typed" if SIZE.search(text) else "formula that holds only for the rows at hand"


def labels(files):
    out = collections.defaultdict(dict)
    for f in files:
        for r in map(json.loads, gzip.open(f, "rt") if str(f).endswith("gz") else open(f)):
            if "values" not in r:
                out[r["key"]][r["db"]] = r
    return out


def label(c, rec, q, t, dbs, strict=False, tol=TOL, one_for_zero=False):
    """True or False for a NeuroLang or ProvSQL program, None without a value; *strict* counts a refusal as wrong.

    ProvSQL prints 1 for a conditional probability whose event is impossible; *one_for_zero* leaves these databases out."""
    seen = [rec[d] for d in dbs if d in rec and c.defined(d, q, t)]
    if not strict:
        seen = [r for r in seen if not any(e in r.get("error", "") for e in REFUSED)]
    if one_for_zero:
        seen = [r for r in seen if not (c.gold[r["db"]][q] == 0 and r.get("value") == 1)]
    return all("value" in r and near(r["value"], c.gold[r["db"]][q], tol) for r in seen) if seen else None


def interval(D, model, a, b, col, unknown, repeats):
    """Difference of accuracy in points, bootstrap over the templates; *unknown*: programs without verdict are right.

    The questions are those with a record of arm *a*: two arms stopped before the end, and their other questions never ran."""
    asked_a = {x["id"] for f in D[(D.model == model) & (D.lang == a)].run.unique() for x in records(f)}
    D = D[D.question.isin(asked_a)]
    T = sorted({q.split("-")[0] for q in asked_a})
    size = np.array([sum(q.split("-")[0] == t for q in asked_a) for t in T])
    def per(l):
        x = D[(D.model == model) & (D.lang == l)]
        ok = x.right & (True if col is None else (x[col].isna() & unknown) | (x[col] == True))  # noqa: E712
        return ok.groupby(x.question.str.split("-").str[0]).sum().reindex(T).fillna(0).values / repeats[l]
    x, y, n = per(a), per(b), len(asked_a)
    w = np.random.default_rng(0).multinomial(len(T), [1 / len(T)] * len(T), 10_000)
    w = w @ (x - y) / (w @ size)
    return {"questions": n, a: round(x.sum() / n, 3), b: round(y.sum() / n, 3), "points": round(100 * (x - y).sum() / n, 1),
            "ci": [round(100 * v, 1) for v in np.percentile(w, [2.5, 97.5])]}


def verdicts(c, tables, probability_runs):
    """One row per record of the hard set with its verdict under each criterion."""
    gold = json.load(open(P / "gold_hard.json"))
    few = sorted({d for x in probability_runs.values() for d in x})
    dbs = {"all copies": c.copies, "first 81": c.copies[:81], "dense copies": c.copies[1:41]}
    found, later = json.load(open(H / "faithful.json")), json.load(open(H / "right_by_luck_posthoc.json"))["newly wrong"]
    first = lambda k: None if k not in found else found[k] == "faithful" and not any(k in v for v in later.values())
    programs = {o["id"][2:]: o["programs"]["sql"] for o in json.load(open(H / "candidates.json")) if o["set"] == "hard"}
    rows = []
    for m, runs in RUNS.items():
        for f in runs:
            for r in records(f):
                right, text = r["answer"] is not None and abs(r["answer"] - gold[r["id"]]["gold"]) <= TOL, None
                row = {"model": m, "lang": "sql", "question": r["id"], "run": f, "right": right}
                if right:
                    text = program(r)
                    if text is None or c.wide(text):
                        row["unknown"] = NO_PROGRAM if text is None else WIDE
                    else:
                        bad = c.wrong(r, text, c.copies)
                        n = sum(c.defined(d, r["id"], r["template"]) for d in c.copies)
                        row |= {k: not c.wrong(r, text, v) for k, v in dbs.items()}
                        row |= {"refusals wrong": not bad, "1 for 0 left out": not bad, "tolerance 1e-6": not c.wrong(r, text, c.copies, 1e-6),
                                "probabilities, 5": not c.wrong(r, text, few), "90% of copies": len(bad) <= .1 * n,
                                "half of copies": len(bad) <= .5 * n}
                        row |= {"only " + k: not c.wrong(r, text, v) for k, v in c.family.items()}
                        row["first labels"] = first(next((f"h:{r['id']}|sql|{j}" for j, p in enumerate(programs[r["id"]]) if p["run"] == f), None))
                        row["cause"] = cause(c, r, text, bad, tables) if bad else None
                rows.append(row)
    stored = labels([H / "labels/stored.jsonl.gz", H / "labels/stored_tangled.jsonl.gz"])
    for o in json.load(open(H / "candidates.json")):
        for lang in ("neurolang", "provsql") if o["set"] == "hard" else ():
            for j, p in enumerate(o["programs"][lang]):
                k, q, t = f"{o['id']}|{lang}|{j}", o["id"][2:], o["template"]
                v = {n: label(c, stored[k], q, t, d) for n, d in dbs.items()}
                v |= {"refusals wrong": label(c, stored[k], q, t, c.copies, True), "tolerance 1e-6": label(c, stored[k], q, t, c.copies, tol=1e-6)}
                if lang == "provsql":
                    v["1 for 0 left out"] = label(c, stored[k], q, t, c.copies, one_for_zero=True)
                else:
                    v["probabilities, 5"] = label(c, probability_runs[k], q, t, few)
                v["first labels"] = first(k)
                rows.append({"model": p["run"].split("-")[0].rstrip("0123456789"), "lang": lang, "question": q, "run": p["run"],
                             "right": p["right"], **(v if p["right"] else {})})
    return pd.DataFrame(rows), few


def count(x):
    return {"holds": int((x == True).sum()), "fails": int((x == False).sum()), "no verdict": int(x.isna().sum())}  # noqa: E712


def report(values, world, dbs, fam, *neurolang):
    c = Recount(values, dbs, fam)
    tables = {f.stem: pd.read_parquet(f) for f in (Path(dbs) / "db00").glob("*.parquet")}
    D, few = verdicts(c, tables, labels(neurolang))
    out = {"note": "Post hoc, 2027-01-02. No model call. Right: within 0.001 of the true value."}
    z = [(r["p"] - g) / (max(g * (1 - g), 1e-12) / r["n"]) ** .5 for r in map(json.loads, open(world))
         for g in [c.gold[r["db"]][r["id"]]] if r["n"] and g is not None and 1e-3 < g < 1 - 1e-3]
    out["true values against sampled worlds"] = {"compared": len(z), "largest |z|": round(max(map(abs, z)), 2), "sd of z": round(float(np.std(z)), 3)}
    R = D[D.right]
    criteria = ["all copies", "first 81", "dense copies", "refusals wrong", "tolerance 1e-6", "probabilities, 5", "1 for 0 left out"]
    alone = ["only " + f for f in FAMILIES] + ["90% of copies", "half of copies"]
    out["databases"] = {"all copies": len(c.copies), "one alteration only": len(next(iter(c.family.values()))), "probabilities, 5": few}
    out["right answers"] = {f"{m} {l}": {"right answers": len(x), **{k: count(x[k]) for k in criteria if x[k].notna().any()},
                                         **({k: count(x[k]) for k in alone} if l == "sql" else {})}
                            for (m, l), x in R.groupby(["model", "lang"])}
    both = R[R["first labels"].notna() & R["all copies"].notna()]
    out["same verdict as the first labels (faithful.json, recount.py)"] = {
        f"{m} {l}": {"programs": len(x), "same": int((x["first labels"] == x["all copies"]).sum()),
                     "failed before, holds now": int(((x["first labels"] == False) & (x["all copies"] == True)).sum())}  # noqa: E712
        for (m, l), x in both.groupby(["model", "lang"])}
    S = R[R.lang == "sql"]
    out["sql without verdict"] = {m: x.unknown.value_counts().to_dict() for m, x in S.groupby("model")}
    out["sql causes"] = {m: x.cause.value_counts().to_dict() for m, x in S.groupby("model")}
    out["gaps, points"] = {}
    for m, l in itertools.product(RUNS, ("neurolang", "provsql")):
        n = {"sql": len(RUNS[m]), "neurolang": len(RUNS[m]), "provsql": 1}
        out["gaps, points"][f"{m} {l} - sql"] = {"answers": interval(D, m, l, "sql", None, True, n)} | {
            f"{k}, no verdict = {u}": interval(D, m, l, "sql", k, u == "right", n)
            for k in criteria if l == "neurolang" or k != "probabilities, 5" if l == "provsql" or k != "1 for 0 left out" for u in ("right", "wrong")}
    out["easier sets, qwen sql"] = {}
    for s, f in EASIER.items():
        qs, n = easier(s), collections.Counter()
        gold = json.load(open(P / {"original": "gold.json", "fresh": "gold_fresh.json"}[s]))
        for r in records(f, qs):
            g = gold[r["id"]]["gold"]
            if r["answer"] is None or abs(r["answer"] - g) > (.01 * abs(g) if r["level"] == "P7" else TOL):
                continue
            t = program(r)
            n[NO_PROGRAM if t is None else WIDE if c.wide(t) else "fails" if c.wrong(r, t, c.copies, key=f"{s[0]}:{r['id']}") else "holds"] += 1
        out["easier sets, qwen sql"][s] = dict(n)
    json.dump(out, open(H / "recheck.json", "w"), indent=1)
    D[D.right].drop(columns="right").to_csv(H / "recheck_programs.csv", index=False)


if __name__ == "__main__":
    os.nice(10)
    {"families": families, "world": world, "values": run, "report": report}[sys.argv[1]](*sys.argv[2:])
