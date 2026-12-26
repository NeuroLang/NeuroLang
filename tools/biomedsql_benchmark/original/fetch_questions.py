"""Download the authors' 546 test questions and count them.

    python fetch_questions.py

Downloads ``dev_sample.csv`` at the pinned revision into ``data/`` (when it
is not there), checks its sha256, and writes ``questions.json`` (the ids of
the questions, their template and whether they are scored: not among the
items of ``B/items.json``) and ``results/questions.txt`` (counts per
template). Needs no key; the Mac needs SSL_CERT_FILE=/etc/ssl/cert.pem.
"""

import collections
import json
import re
import urllib.request

from orig_common import (
    BENCH, HERE, QUESTIONS_PATH, QUESTIONS_SHA256, QUESTIONS_URL, RESULTS, REVISION,
    SHORT, gold_rows, load_questions, probe_item_ids, sha256, template_key,
)


def main():
    if not QUESTIONS_PATH.exists():
        QUESTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(QUESTIONS_URL, QUESTIONS_PATH)
    digest = sha256(QUESTIONS_PATH)
    assert digest == QUESTIONS_SHA256, digest
    rows = load_questions()
    used = probe_item_ids()
    templates = {i["template"] for i in json.load(
        open(BENCH / "items.json"))["items"]}
    out = [{"id": q["uuid"], "template": q["template_uuid"],
            "scored": q["uuid"] not in used} for q in rows]
    (HERE / "questions.json").write_text(json.dumps(out, indent=1) + "\n")

    per = collections.Counter(q["template_uuid"] for q in rows)
    scored = collections.Counter(o["template"] for o in out if o["scored"])
    overlap = [(q["uuid"], used[q["uuid"]]) for q in rows if q["uuid"] in used]
    empty = sum(not gold_rows(q) for q in rows if q["uuid"] not in used)
    limit = collections.Counter()
    for q in rows:
        if q["uuid"] in used:
            continue
        sql = q["benchmark_query"].strip()
        m = re.search(r"LIMIT\s+(\d+)\s*$", sql, re.I)
        n = len(gold_rows(q))
        if m and int(m.group(1)) == 1:
            limit["LIMIT 1"] += 1
        elif m and n >= int(m.group(1)):
            limit["gold cut by its LIMIT (rows = LIMIT > 1)"] += 1
    tables = collections.Counter(
        "+".join(sorted({SHORT[t] for t in re.findall(
            r"\.(\w+)`", q["benchmark_query"])}))
        for q in rows if q["uuid"] not in used)
    lines = [
        "# The authors' test sample (fetch_questions.py)",
        f"source: {QUESTIONS_URL}",
        f"revision: {REVISION}",
        f"sha256: {digest}",
        f"questions: {len(rows)}; templates: {len(per)}",
        f"in B/items.json (removed): {len(overlap)} "
        + ", ".join(f"{i} ({s})" for i, s in overlap),
        f"scored: {sum(scored.values())} questions, {len(scored)} templates",
        f"scored with an empty gold result: {empty}",
        "scored, by LIMIT: " + ", ".join(f"{k}: {v}" for k, v in limit.items()),
        "scored, by table: " + ", ".join(
            f"{k}: {v}" for k, v in sorted(tables.items())),
        "templates of B/items.json (all 40 of BiomedSQL) absent from the "
        "sample: " + ", ".join(sorted(set(templates) - set(per),
                                     key=template_key)),
        "",
        "template  in sample  scored",
    ]
    for t in sorted(per, key=template_key):
        lines.append(f"{t:8s}  {per[t]:9d}  {scored[t]:6d}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "questions.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
