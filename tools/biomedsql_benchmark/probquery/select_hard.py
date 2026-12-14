"""The selection rule of PROTOCOL.md, Amendment 18a, as a script: which of the
templates H1-H20 are kept for the scored runs, from the dev answers only.

    python select_hard.py > results/amend18_selection.txt

Strata, fixed before any call from the capability checks (no answers):
A both engines answer (the lifted solvers answered at least one question),
B the lifted solvers refused every question of the template, C no reference
program on either engine (``no program``).

Rule. Per template, the 6 dev questions on the three contrast arms S1E, S3
and QG: 18 answers. An answer is right if |answer - gold| <= 1e-3, wrong
otherwise; no answer (out of steps, a refused or timed-out query) is wrong. An
infrastructure failure (network, server timeout, HTTP 5xx) was rerun once
(``-rerun`` folders). A template is KEPT iff 3 <= wrong <= 15 of the 18 (at
least 3 right and at least 3 wrong); else DROPPED (ceiling: fewer than 3
wrong; floor: fewer than 3 right). S1 and Q0 are run on dev and printed, never
selected on. The script stops (exit 1) if fewer than 8 templates are kept or
fewer than 3 in stratum A. It is run once, before any scored call, on the dev
files only; its output and the hash of this file are committed.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
T = "qwen38-27b-ilaas-a18-"
ARMS = {"S1": ("s1", "S1"), "S1E": ("s1e", "S1"), "S3": ("s3", "S3"),
        "Q0": ("q0", "S2"), "QG": ("qg", "S2")}
SELECT_ON = ("S1E", "S3", "QG")
TOL = 1e-3
KEEP_RANGE = (3, 15)        # wrong answers among the 18 pooled
MIN_KEPT, MIN_KEPT_A = 8, 3
TEMPLATES = [f"H{i}" for i in range(1, 21)]


def check_summary(name):
    out, on = {}, False
    for line in (RES / name).read_text().splitlines():
        on = on or line.startswith("SUMMARY")
        m = re.match(r"(H\d+): (\d+) / (\d+) / (\d+) / (\d+)", line)
        if on and m:
            out[m.group(1)] = tuple(int(x) for x in m.groups()[1:])
    return out


def strata():
    lifted = check_summary("amend18_check_lifted.txt")
    out = {}
    for t in TEMPLATES:
        ok, wrong, refused, n = lifted[t]
        out[t] = "C" if ok + wrong + refused == 0 else (
            "B" if refused == n else "A")
    return out


def load(arm):
    tag, fname = ARMS[arm]
    recs = {}
    for suffix in ("", "-rerun"):
        path = RES / f"{T}{tag}{suffix}" / "dev" / f"{fname}.jsonl"
        if path.exists():
            for line in open(path):
                r = json.loads(line)
                recs[r["id"]] = r
    return recs


def decide(wrong):
    """KEPT / DROPPED (ceiling) / DROPPED (floor) from the wrong count of 18."""
    if wrong < KEEP_RANGE[0]:
        return "DROPPED (ceiling)"
    if wrong > KEEP_RANGE[1]:
        return "DROPPED (floor)"
    return "KEPT"


def main():
    questions = json.load(open(HERE / "questions_hard.json"))
    gold = {k: v["gold"] for k, v in json.load(open(HERE / "gold_hard.json")).items()}
    dev = [q for q in questions if q["split"] == "dev"]
    stratum = strata()
    right = {}
    for arm in ARMS:
        recs = load(arm)
        missing = [q["id"] for q in dev if q["id"] not in recs]
        assert not missing, (arm, missing[:3])
        for q in dev:
            a = recs[q["id"]]["answer"]
            right[arm, q["id"]] = a is not None and abs(float(a) - gold[q["id"]]) <= TOL
    kept = []
    print("template stratum | right of 6 per arm: " + " ".join(ARMS)
          + " | wrong of 18 on " + "+".join(SELECT_ON) + " | decision")
    for t in TEMPLATES:
        ids = [q["id"] for q in dev if q["template"] == t]
        per = {arm: sum(right[arm, i] for i in ids) for arm in ARMS}
        wrong = sum(len(ids) - per[a] for a in SELECT_ON)
        d = decide(wrong)
        kept += [t] if d == "KEPT" else []
        print(f"{t:4s} {stratum[t]} | " + " ".join(f"{per[a]}" for a in ARMS)
              + f" | {wrong} | {d}")
    kept_a = [t for t in kept if stratum[t] == "A"]
    print(f"kept {len(kept)}: {', '.join(kept)}; in stratum A: {len(kept_a)}")
    if len(kept) < MIN_KEPT or len(kept_a) < MIN_KEPT_A:
        print("STOP: fewer than the minimum kept; report, do not loosen")
        sys.exit(1)


if __name__ == "__main__":
    main()
