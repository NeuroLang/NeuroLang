"""Amendment 29: analyse29.py on made-up records and made-up outcomes, for three cases with a known reading. No model call,
no held-out study read: the outcomes are drawn around the reference.

    uv run --no-project --with pandas --with pyarrow python test29.py SCRATCH_DIR
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve() / "MADE_UP_RECORDS_NOT_A_RESULT"
assert HERE not in root.parents, "made-up records stay out of this folder"
gold = json.load(open(HERE / "gold_n29.json"))
qs = [q for q in json.load(open(HERE / "questions_n29.json")) if q["split"] == "scored"]
ids = [q["id"] for q in qs]
g = np.array([gold[i]["gold"] for i in ids])
rng = np.random.default_rng(0)
noisy = lambda sd: 1 / (1 + np.exp(-(np.log(g / (1 - g)) + rng.normal(0, sd, (3, len(g))))))
exact = lambda: np.tile(g, (3, 1))
CASES = {"better": ({"nl": exact(), "alone": noisy(2), "alonebase": noisy(2), "sql": noisy(.5)}, "SUCCESS"),
         "worse": ({"nl": noisy(2), "alone": exact(), "alonebase": exact(), "sql": exact()}, "FAILURE"),
         "same": ({"nl": noisy(.5), "alone": noisy(.5), "alonebase": noisy(.5), "sql": noisy(.5)}, "NOT SETTLED")}
PROG = {"alone": "S0", "alonebase": "S0", "nl": "S2", "sql": "S1"}
for case, (arms, want) in CASES.items():
    d = root / case
    for arm, p in arms.items():
        for k in (1,):
            f = d / f"sonnet55-anthropic-a29-{arm}-r{k}" / f"{PROG[arm]}.jsonl"
            f.parent.mkdir(parents=True, exist_ok=True)
            v = [float(x) for x in p[k - 1]]
            if case == "better" and arm == "alone":
                v[0], v[1], v[2] = None, 7.0, 0.0                 # missing, outside of [0, 1], zero
            f.write_text("".join(json.dumps(dict(id=i, answer=x, made_up=True, usage={"cost": 0})) + "\n" for i, x in zip(ids, v)))
    w = (rng.random((len(ids), 1510)) < .05).astype(float)
    np.savez(d / "outcomes.npz", ids=np.array(ids), w=w, q=rng.beta(2 * g[:, None], 2 * (1 - g[:, None]), w.shape))
    cmd = [sys.executable, "analyse29.py", "--results", d, "--outcomes", d / "outcomes.npz", "--draws", "1000", "--made-up"]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    line = next(x for x in r.stdout.splitlines() if x.startswith("PRIMARY"))
    print(case, "| wanted", want, "|", line, "|", "ok" if want in line else "WRONG")
    if case == "better":
        print(r.stdout)
# an incomplete file must be refused
f = root / "same/sonnet55-anthropic-a29-nl-r1/S2.jsonl"
f.write_text("".join(f.read_text().splitlines(True)[:-1]))
r = subprocess.run([sys.executable, "analyse29.py", "--results", root / "same", "--outcomes", root / "same/outcomes.npz", "--made-up"], cwd=HERE, capture_output=True, text=True)
print("incomplete records refused:", r.returncode != 0 and "191 records of 192" in r.stderr)
