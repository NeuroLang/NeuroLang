"""Oracle of arm S: BiomedSQL's gold SQL, run in DuckDB on the views of
``tables.py`` (the tables the SQL agent queries), scored by EX.

    uv run --no-project --with duckdb --with sqlglot --with pyarrow \
        python oracle_sql.py [OUT_DIR]

The gold SQL is BigQuery's. It is translated mechanically: the table
``{project_id}.{dataset_name}.<BiomedSQL name>`` becomes the view of its
short name, sqlglot transpiles BigQuery to DuckDB (double-quoted strings
become single-quoted ones), and a boolean literal compared with a column
becomes the text 'True' or 'False', as the views store booleans. Nothing
else changes: ORDER BY and LIMIT are kept. Writes ``OUT_DIR/oracle_sql.jsonl``
(one record per question, with the DuckDB query) and
``OUT_DIR/oracle_sql.txt`` (default OUT_DIR: ``results/``).
"""

import collections
import json
import re
import sys
import time
from pathlib import Path

from ex_score import score
from orig_common import (
    RESULTS, SHORT, gold_rows, load_questions, probe_item_ids, template_key,
)
from tables import create_views

SQLGLOT = "30.41.0"


def to_duckdb(sql):
    """The DuckDB form of a gold BigQuery query."""
    import sqlglot
    from sqlglot import expressions as exp

    sql = re.sub(r"`\{project_id\}\.\{dataset_name\}\.(\w+)`",
                 lambda m: SHORT[m.group(1)], sql)
    tree = sqlglot.parse_one(sql, read="bigquery")

    def text_booleans(node):
        if isinstance(node, (exp.EQ, exp.NEQ)):
            for side in ("this", "expression"):
                value = node.args.get(side)
                if isinstance(value, exp.Boolean):
                    node.set(side, exp.Literal.string(
                        "True" if value.this else "False"))
        return node

    return tree.transform(text_booleans).sql(dialect="duckdb")


def main(out_dir=RESULTS):
    import duckdb
    import sqlglot

    assert sqlglot.__version__ == SQLGLOT, sqlglot.__version__
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    create_views(con)
    used = probe_item_ids()
    records = []
    for q in load_questions():
        rec = {"id": q["uuid"], "template": q["template_uuid"],
               "scored": q["uuid"] not in used}
        t0 = time.time()
        try:
            rec["duckdb"] = to_duckdb(q["benchmark_query"])
            cur = con.execute(rec["duckdb"])
            names = [d[0] for d in cur.description]
            rows = cur.fetchall()
            rec.update(score(q["uuid"], gold_rows(q), rows, True))
            rec["columns"] = names
        except Exception as e:  # noqa: BLE001
            rec.update(score(q["uuid"], gold_rows(q), [], False))
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rec["n_gold"] = len(gold_rows(q))
        rec["seconds"] = round(time.time() - t0, 2)
        records.append(rec)
        print(rec["id"], rec["ex"], rec.get("error", ""), flush=True)
    with open(out_dir / "oracle_sql.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary(records, out_dir / "oracle_sql.txt",
            f"gold SQL in DuckDB {duckdb.__version__}, sqlglot {SQLGLOT}")


def summary(records, path, what):
    """EX per template, on the 546 and on the scored 544."""
    lines = [f"# Oracle: {what} (EX of the authors, ex_score.py)"]
    for label, rs in (("all 546", records),
                      ("scored 544", [r for r in records if r["scored"]])):
        ex = sum(r["ex"] for r in rs)
        lines.append(f"{label}: EX {ex}/{len(rs)} = {100 * ex / len(rs):.1f}%"
                     f"; errors {sum('error' in r for r in rs)}")
    per = collections.defaultdict(list)
    for r in records:
        per[r["template"]].append(r)
    lines.append("")
    lines.append("template  EX/n   (all 546)")
    for t in sorted(per, key=template_key):
        rs = per[t]
        lines.append(f"{t:8s}  {sum(r['ex'] for r in rs)}/{len(rs)}")
    misses = [r for r in records if not r["ex"]]
    if misses:
        lines.append("")
        lines.append("questions with EX 0:")
        for r in misses:
            lines.append(f"  {r['id']}: gold {r['n_gold']} rows, returned "
                         f"{r['rows']}; jaccard {r['jaccard']:.3f} "
                         f"{r.get('error', '')}")
    Path(path).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    main(*sys.argv[1:])
