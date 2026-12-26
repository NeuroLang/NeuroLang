"""The 5 items of the unscored smoke test: development items of
``B/items.json`` (never among the authors' 546), one per template, drawn
with seed 0. Writes ``data/smoke_items.json`` (BiomedSQL rows: data, not
in git) and prints their ids.

    python make_smoke.py BiomedSQL.csv
"""

import json
import random
import sys

from orig_common import BENCH, DATA, load_questions

sys.path.insert(0, str(BENCH))
from common import load_biomedsql  # noqa: E402


def main(csv_path):
    sample = {q["uuid"] for q in load_questions()}
    dev = [i for i in json.load(open(BENCH / "items.json"))["items"]
           if i["split"] == "dev" and i["id"] not in sample]
    by_template = {}
    for i in dev:
        by_template.setdefault(i["template"], i["id"])
    picks = random.Random(0).sample(sorted(by_template.values()), 5)
    rows = {r["uuid"]: r for r in load_biomedsql(csv_path)
            if r["uuid"] in picks}
    out = [rows[i] for i in picks]
    DATA.mkdir(exist_ok=True)
    (DATA / "smoke_items.json").write_text(json.dumps(out, indent=1))
    print(picks)


if __name__ == "__main__":
    main(sys.argv[1])
