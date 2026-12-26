"""The 32 questions whose gold result is cut by its LIMIT: is the cut
determined by the query?

    uv run --no-project --with duckdb==2.0.1 --with sqlglot==30.41.0 \
        --with pyarrow --with pyyaml python ties.py

For each, the gold SQL is run in DuckDB without its LIMIT (``oracle_sql``'s
translation). Reported: the rows of the full result, the order value of the
gold's last row, how many rows come strictly before it and how many share
it, and whether the gold rows are the rows strictly before plus some of the
tied ones (then any engine returns a valid cut, and which tied rows are
kept is not fixed by the query). Without ORDER BY every subset of the size
of the LIMIT is valid. Writes ``results/ties.txt``.
"""

import re

from orig_common import RESULTS, gold_rows, load_questions, probe_item_ids
from oracle_sql import to_duckdb
from tables import create_views


def main():
    import duckdb

    con = duckdb.connect(":memory:")
    create_views(con)
    used = probe_item_ids()
    lines = ["# Gold results cut by their LIMIT (ties.py, DuckDB "
             f"{duckdb.__version__})",
             "id  scored  order  full-rows  before-cut  tied-at-cut  "
             "gold = before + some tied"]
    determined = 0
    total = 0
    for q in load_questions():
        sql = q["benchmark_query"].strip()
        m = re.search(r"LIMIT\s+(\d+)\s*$", sql, re.I)
        gold = gold_rows(q)
        if not m or int(m.group(1)) <= 1 or len(gold) < int(m.group(1)):
            continue
        total += 1
        order = re.search(r"ORDER BY (\w+)( DESC| ASC)?", sql, re.I)
        full_sql = to_duckdb(re.sub(r"\s*LIMIT\s+\d+\s*$", "", sql))
        cur = con.execute(full_sql)
        names = [d[0] for d in cur.description]
        rows = [dict(zip(names, r)) for r in cur.fetchall()]
        gold_ids = {r["UUID"] for r in gold}
        if not order:
            ok = gold_ids <= {r["UUID"] for r in rows}
            lines.append(f"{q['uuid']:10s} {q['uuid'] not in used!s:5s}  "
                         f"none  {len(rows):6d}  -  -  "
                         f"{'any subset; gold is one' if ok else 'NO'}")
            continue
        col, desc = order.group(1), (order.group(2) or "").strip().upper() \
            == "DESC"
        values = {r["UUID"]: r[col] for r in rows}
        cut = min(values[u] for u in gold_ids) if desc else max(
            values[u] for u in gold_ids)
        before = {u for u, v in values.items()
                  if (v > cut if desc else v < cut)}
        tied = {u for u, v in values.items() if v == cut}
        ok = before <= gold_ids <= before | tied
        determined += len(tied) == len(gold_ids - before)
        lines.append(f"{q['uuid']:10s} {q['uuid'] not in used!s:5s}  "
                     f"{col}{' DESC' if desc else ''}  {len(rows):6d}  "
                     f"{len(before):4d}  {len(tied):5d} (gold keeps "
                     f"{len(gold_ids - before)})  {'yes' if ok else 'NO'}")
    lines.insert(2, f"{total} questions; with ORDER BY, cut fixed by the "
                 f"query (no tie at the cut) in {determined}")
    (RESULTS / "ties.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
