"""Check ``ex_score.score`` against the authors' own ``get_metrics``.

    uv run --no-project --with pandas --with numpy --with scipy --with sqlglot \
        --with matplotlib --with seaborn python check_scorer.py AUTHORS_REPO

AUTHORS_REPO is a clone of https://github.com/NIH-CARD/biomedsql at
cfd9e9c52fa19d2b263d495309339c49e852a08c. For every one of the 546
questions, five returned results are scored by both: the gold itself, the
gold without its first row, the gold with an extra row of another
question, the gold's rows without their UUID column, and an empty result;
and a failed query (ran false). Writes ``results/check_scorer.txt``.
"""

import ast
import subprocess
import sys
import warnings

from ex_score import score
from orig_common import RESULTS, gold_rows, load_questions

COMMIT = "cfd9e9c52fa19d2b263d495309339c49e852a08c"


def main(repo):
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    assert head == COMMIT, head
    sys.path.insert(0, repo)
    import pandas as pd

    warnings.simplefilter("ignore")
    from utils.analysis_utils import find_uuid_in_row, get_metrics

    questions = load_questions()
    other = next(gold_rows(q) for q in questions if gold_rows(q))
    cases = n = agree = ex_agree = 0
    bad = []
    for q in questions:
        gold = gold_rows(q)
        variants = {
            "gold": [tuple(r.values()) for r in gold],
            "minus first row": [tuple(r.values()) for r in gold[1:]],
            "plus a row": [tuple(r.values()) for r in gold]
            + [tuple(other[0].values())],
            "no UUID column": [tuple(v for k, v in r.items() if k != "UUID")
                               for r in gold],
            "empty": [],
        }
        for name, rows in list(variants.items()) + [("failed", None)]:
            ran = rows is not None
            rows = rows or []
            row = {"uuid": q["uuid"],
                   "gold_df": pd.DataFrame(ast.literal_eval(
                       q["execution_results"])),
                   "llm_df": pd.DataFrame(rows), "sql_ran": int(ran)}
            theirs = get_metrics(pd.Series(row), uuid_finder=find_uuid_in_row)
            ours = score(q["uuid"], gold, rows, ran)
            n += 1
            same = (int(theirs["ex"]) == ours["ex"]
                    and abs(float(theirs["jaccard"]) - ours["jaccard"]) < 1e-12)
            agree += same
            ex_agree += int(theirs["ex"]) == ours["ex"]
            cases += name == "gold" and ours["ex"] == 1
            if not same:
                bad.append(f"{q['uuid']} {name}: theirs ex={theirs['ex']} "
                           f"jac={theirs['jaccard']}, ours {ours}")
    lines = ["# ex_score.score against the authors' get_metrics "
             f"(uuid_finder=find_uuid_in_row), biomedsql {COMMIT}",
             f"cases: {n} (546 questions x 6 variants)",
             f"identical EX: {ex_agree}; identical EX and JAC: {agree}",
             f"gold scored against itself: EX 1 on {cases} of 546"]
    lines += bad[:50]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "check_scorer.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
