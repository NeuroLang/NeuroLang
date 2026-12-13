"""Transcript audit of the Amendment 18 run-1 records (pre-Amendment 19, no model call).

    uv run --no-sync --with duckdb --with numpy python audit_a18_run1.py
    # writes results/amend19_audit_run1.txt and results/amend19_audit_run1.json

Reads results/qwen38-27b-ilaas-a18-<arm>/ (run 1) and
results/sonnet55-anthropic-a18-<arm>/ and gold_hard.json. Right is
|answer - gold| <= 1e-3; no answer is wrong (as in amend18.py). Nothing is typed
here: every number is printed by this script.

Method classes of a CORRECT S1/S1E/S1X answer (first match wins):
  sampling      the final query uses random()/setseed/TABLESAMPLE/USING SAMPLE
  outside       no cell of the final query's output equals the answer (it was
                computed in the model's head from printed rows); split into
                "listing query" (no EXP/LN/POWER: the query only prints rows) and
                "computing query" (it computes something else than the answer)
  typed         it returns the answer but holds a non-integer numeric literal that
                is not in the question (probabilities copied from printed rows)
  enumeration   self-contained, enumerates worlds/subsets (generate_series, bit
                shifts, POWER(2, .), RECURSIVE, or >= 3 CROSS JOINs / UNION ALLs)
  closed form   self-contained, none of the above (product / 1-prod(1-p) /
                EXP(SUM(LN())) / inclusion-exclusion written out as a formula)
S3 answers are ProvSQL by construction (probability_evaluate on provenance()).
The regexes are a heuristic; the script also writes the file name and id of
every record of each class so a class can be read by hand.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES = HERE / "results"
GOLD = json.load(open(HERE / "gold_hard.json"))
QUESTIONS = {q["id"]: q for q in json.load(open(HERE / "questions_hard.json"))}
CELLS = [  # (label, folder, file)
    ("qwen s1", "qwen38-27b-ilaas-a18-s1", "S1.jsonl"),
    ("qwen s1e", "qwen38-27b-ilaas-a18-s1e", "S1.jsonl"),
    ("qwen s1x", "qwen38-27b-ilaas-a18-s1x", "S1X.jsonl"),
    ("qwen s3", "qwen38-27b-ilaas-a18-s3", "S3.jsonl"),
    ("qwen q0", "qwen38-27b-ilaas-a18-q0", "S2.jsonl"),
    ("qwen qg", "qwen38-27b-ilaas-a18-qg", "S2.jsonl"),
    ("sonnet s1e", "sonnet55-anthropic-a18-s1e", "S1.jsonl"),
    ("sonnet s3", "sonnet55-anthropic-a18-s3", "S3.jsonl"),
    ("sonnet qg", "sonnet55-anthropic-a18-qg", "S2.jsonl"),
]
SQL_CELLS = {"qwen s1", "qwen s1e", "qwen s1x", "sonnet s1e"}
BINS = [(1, 5), (6, 10), (11, 20), (21, 30), (31, 64)]
SAMPLING = re.compile(r"\b(random\s*\(|setseed|tablesample|using\s+sample|reservoir)", re.I)
ENUM = re.compile(r"(generate_series|<<|>>|power\s*\(\s*2|bit_count|\brecursive\b)", re.I)
NUMBER = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])")

out = []


def emit(s=""):
    out.append(s)
    print(s)


def gold(i):
    return GOLD[i]["gold"]


def lineage(i):
    return GOLD[i]["lineage"]


def tmpl(i):
    return i.split("-")[0]


def binof(n):
    for lo, hi in BINS:
        if lo <= n <= hi:
            return f"{lo}-{hi}"


def literals(sql):
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    sql = re.sub(r'"(?:[^"]|"")*"', '""', sql)
    return NUMBER.findall(sql)


def load(folder, fname):
    p = RES / folder / fname
    recs = {}
    if p.exists():
        for l in open(p):
            r = json.loads(l)
            if r.get("split", "scored") == "scored":
                recs[r["id"]] = r
    return recs


def right(r):
    a = r.get("answer")
    if a is None:
        return False
    return abs(float(a) - gold(r["id"])) <= 1e-3


def reproduces(db, query, answer):
    res = db.run(query)
    if res.startswith("Error:"):
        return False
    for line in res.splitlines()[2:]:
        for cell in line.split("\t"):
            try:
                v = float(cell)
            except ValueError:
                continue
            if abs(v - float(answer)) <= 1e-3:
                return True
    return False


def method(r, db):
    q = r.get("final_query") or ""
    if SAMPLING.search(q):
        return "sampling"
    if not q or not reproduces(db, q, r["answer"]):
        # the answer is not in the output of the final query
        if re.search(r"\b(exp|ln|log|power|pow)\s*\(", q, re.I):
            return "outside (computing query)"
        return "outside (listing query)"
    allowed = {float(x) for x in NUMBER.findall(QUESTIONS[r["id"]]["question"])} | {0.0, 1.0}
    typed = [x for x in literals(q) if float(x) not in allowed and not float(x).is_integer()]
    if typed:
        return "typed"
    n_cross = len(re.findall(r"cross\s+join|union\s+all", q, re.I))
    if ENUM.search(q) or n_cross >= 3:
        return "enumeration"
    return "closed form"


def pct(a, b):
    return f"{a}/{b} = {a / b:.3f}" if b else "0/0"


def main():
    from sql_agent import Database

    db = Database()
    data = {}
    for label, folder, fname in CELLS:
        data[label] = load(folder, fname)
    summary = {}

    emit("# Amendment 19 pre-step: transcript audit of the Amendment 18 run-1 records")
    emit("(from the result files; scored questions of all 20 templates; right = |answer-gold|<=1e-3)")
    emit()
    emit("## Records per cell")
    for label, recs in data.items():
        emit(f"  {label:11s} {len(recs)} records, {sum(right(r) for r in recs.values())} right")

    emit()
    emit("## Method of the correct SQL answers (S1, S1E, S1X, Sonnet S1E)")
    classes = ["closed form", "enumeration", "typed", "outside (listing query)", "outside (computing query)", "sampling"]
    emit(f"  {'cell':11s} {'right':>5s} " + " ".join(f"{c[:12]:>12s}" for c in classes))
    audit = {}
    for label in SQL_CELLS & set(data):
        for i, r in data[label].items():
            if right(r):
                audit[(label, i)] = method(r, db)
    for label in [l for l, _, _ in CELLS if l in SQL_CELLS]:
        n = sum(right(r) for r in data[label].values())
        cnt = Counter(m for (l, _), m in audit.items() if l == label)
        emit(f"  {label:11s} {n:5d} " + " ".join(f"{cnt[c]:12d}" for c in classes))
    emit("  S3 (qwen, sonnet): every correct answer is ProvSQL by construction.")

    emit()
    emit("## Correct SQL answers by method and lineage bin (all SQL cells pooled)")
    emit("  (the denominator is every question of the bin in the pooled SQL cells)")
    emit(f"  {'bin':6s} {'questions':>9s} {'right':>6s} " + " ".join(f"{c[:12]:>12s}" for c in classes))
    for lo, hi in BINS:
        b = f"{lo}-{hi}"
        n = sum(1 for l in SQL_CELLS for i in data[l] if binof(lineage(i)) == b)
        k = sum(1 for l in SQL_CELLS for i, r in data[l].items() if binof(lineage(i)) == b and right(r))
        cnt = Counter(m for (l, i), m in audit.items() if binof(lineage(i)) == b)
        emit(f"  {b:6s} {n:9d} {k:6d} " + " ".join(f"{cnt[c]:12d}" for c in classes))

    emit()
    emit("## Accuracy vs lineage size, per arm (right / questions with a record)")
    emit(f"  {'cell':11s} " + " ".join(f"{lo}-{hi}".rjust(14) for lo, hi in BINS))
    for label, _, _ in CELLS:
        row = []
        for lo, hi in BINS:
            ids = [i for i in data[label] if lo <= lineage(i) <= hi]
            row.append(pct(sum(right(data[label][i]) for i in ids), len(ids)).rjust(14))
        emit(f"  {label:11s} " + " ".join(row))
    emit("  bins hold " + ", ".join(
        f"{lo}-{hi}: {sum(1 for i in GOLD if lo <= lineage(i) <= hi)}" for lo, hi in BINS)
        + " of the 240 gold entries (scored split is 120 of them)")

    emit()
    emit("## Accuracy vs lineage size, per template and arm (right of the questions with a record)")
    tmpls = sorted({tmpl(i) for i in data["qwen s1e"]}, key=lambda t: int(t[1:]))
    cells = [l for l, _, _ in CELLS]
    emit(f"  {'T':4s} {'lin med':>7s} {'lin max':>7s} " + " ".join(f"{c:>11s}" for c in cells))
    for t in tmpls:
        ids = sorted(i for i in data["qwen s1e"] if tmpl(i) == t)
        lins = sorted(lineage(i) for i in ids)
        row = []
        for c in cells:
            rs = [data[c][i] for i in ids if i in data[c]]
            row.append(f"{sum(right(r) for r in rs)}/{len(rs)}".rjust(11))
        emit(f"  {t:4s} {lins[len(lins) // 2]:7d} {lins[-1]:7d} " + " ".join(row))

    emit()
    emit("## Within-template correlation of correctness with lineage (qwen S1E, run 1)")
    emit("  mean lineage of right vs wrong questions per template (templates with both)")
    for t in tmpls:
        ids = [i for i in data["qwen s1e"] if tmpl(i) == t]
        rr = [lineage(i) for i in ids if right(data["qwen s1e"][i])]
        ww = [lineage(i) for i in ids if not right(data["qwen s1e"][i])]
        if rr and ww:
            emit(f"  {t:4s} right n={len(rr):2d} mean lineage {sum(rr) / len(rr):5.1f}   "
                 f"wrong n={len(ww):2d} mean lineage {sum(ww) / len(ww):5.1f}")

    emit()
    emit("## Wrong answers of the SQL cells: kind (none / wrong value)")
    for label in [l for l, _, _ in CELLS if l in SQL_CELLS]:
        recs = data[label].values()
        none = sum(1 for r in recs if r.get("answer") is None)
        wrong = sum(1 for r in recs if r.get("answer") is not None and not right(r))
        emit(f"  {label:11s} no answer {none}, wrong value {wrong}")

    emit()
    emit("## No-answer reasons, S2 and S3 cells (error text, first 60 chars)")
    for label in ["qwen q0", "qwen qg", "qwen s3", "sonnet s3", "sonnet qg"]:
        c = Counter()
        for r in data[label].values():
            if r.get("answer") is None:
                e = (r.get("error") or ("out of steps" if str(r.get("out_of_steps")) == "True" else "no error text"))
                c[re.sub(r"\d+", "N", str(e))[:60]] += 1
        emit(f"  {label}: " + "; ".join(f"{k!r} x{v}" for k, v in c.most_common(6)))


    emit()
    emit("## No answer by step exhaustion (steps >= 25, the MAX_STEPS of arms.py) vs other")
    for label, _, _ in CELLS:
        na = [r for r in data[label].values() if r.get("answer") is None]
        ex = [r for r in na if int(r.get("steps") or 0) >= 25]
        emit(f"  {label:11s} no answer {len(na):3d} of {len(data[label])}, of which at the step cap {len(ex)}")

    emit()
    emit("## List-price cost per question, mean (USD, from the usage field of the records)")
    for label, _, _ in CELLS:
        cs = [r["usage"]["list_cost"] for r in data[label].values()
              if isinstance(r.get("usage"), dict) and "list_cost" in r["usage"]]
        if cs:
            emit(f"  {label:11s} mean {sum(cs) / len(cs):.4f} over {len(cs)} records, total {sum(cs):.2f}")

    emit()
    emit("## Ids per class (for hand checks)")
    by = defaultdict(list)
    for (l, i), m in sorted(audit.items()):
        by[(l, m)].append(i)
    for (l, m), ids in sorted(by.items()):
        emit(f"  {l} / {m} ({len(ids)}): " + ", ".join(ids[:40]) + (" ..." if len(ids) > 40 else ""))

    (RES / "amend19_audit_run1.txt").write_text("\n".join(out) + "\n")
    json.dump({f"{l}|{i}": m for (l, i), m in audit.items()},
              open(RES / "amend19_audit_run1.json", "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
