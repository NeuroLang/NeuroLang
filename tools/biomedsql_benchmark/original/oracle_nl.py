"""Oracle of arm N: BiomedSQL's gold SQL translated to NeuroLang Datalog, one
translation rule per construct of the 38 templates, run on ``nl_engine``,
scored by EX.

    python oracle_nl.py [--translate-only] [OUT_DIR]

The rules (the parsing is ``../oracle.py``'s; unlike there, UUID is kept,
as the first column of ``ans``):

* ``SELECT [DISTINCT] exprs FROM t WHERE c1 AND c2 ...``: ``ans(uuid,
  ...) :- t(...), tests``; an equality with a constant is put in the atom;
  ``LOWER(c) LIKE '%s%'`` is ``str_contains(lcase(c), 's')``, ``c LIKE
  '%s%'`` is ``str_contains(c, 's')``, ``LOWER(c) = 's'`` binds ``lcase(c)``
  first; a parenthesised OR group is a helper relation of the row's UUID,
  one rule per alternative; ``1 - c AS a`` and ``'text' AS a`` are computed
  columns.
* ``UNION ALL`` of such selects: one rule per select, the same head.
* A program has one query (``ans``): where the rules above give ``ans``
  more than one rule, those rules define ``sel`` and ``ans`` is ``sel``.
* ``ORDER BY o [DESC] LIMIT 1``: the rows whose o is the min (max), as the
  syntax reference of the assistant writes the largest.
* ``ORDER BY o [DESC] LIMIT k``, k > 1: the rows with fewer than k rows
  strictly before them in that order, counted by an aggregation, as the
  syntax reference writes "the k largest" (a row before none is kept by a
  negation).
* ``LIMIT k`` without ORDER BY, and ORDER BY without LIMIT: no rule (SQL
  returns any k rows; the order of a set does not matter).

Writes ``OUT_DIR/oracle_nl.jsonl`` and ``OUT_DIR/oracle_nl.txt`` (default
``results/``); ``--translate-only`` writes the programs only (no engine).
"""

import json
import re
import signal
import sys
import time
from pathlib import Path

from orig_common import BENCH, RESULTS, gold_rows, load_questions, probe_item_ids

sys.path.insert(0, str(BENCH))
from oracle import (  # noqa: E402  (B/oracle.py: the parsing of the gold SQL)
    RELATIONS, Unsupported, constant, literal, parse_select, split_top,
    test_text,
)

TIMEOUT = 1800


def _block(p, columns, relation, tag):
    """Body atoms, output variables (UUID first) and helper rules of one
    parsed select."""
    var = {c: f"x_{c.lower()}" for c in columns}
    inline, tests, helpers, extra = {}, [], [], []
    for k, a in enumerate(p["conds"]):
        if a[0] == "or":
            name = f"{tag}_or{k}"
            for alt in a[1]:
                helpers.append(
                    f"{name}({var['UUID']}) :- "
                    f"{relation}({', '.join(var[c] for c in columns)}), "
                    f"{test_text(alt, var)}")
            extra.append(f"{name}({var['UUID']})")
        elif a[0] == "cmp" and a[2] == "=":
            inline[a[1]] = literal(a[3])
        else:
            if a[0] == "like" and "_" in a[2]:
                raise Unsupported("'_' (any character) in a LIKE pattern")
            tests.append(test_text(a, var))
    body = [f"{relation}({', '.join(inline.get(c, var[c]) for c in columns)})"]
    body += extra + tests
    out = []
    for e in p["select"]:
        m = re.match(r"^(.*?)\s+AS\s+(\w+)$", e, re.I)
        expr, alias = (m.group(1).strip(), m.group(2)) if m else (e, e)
        if expr in var:
            out.append(var[expr])
            if expr in inline:
                body.append(f"({var[expr]} == {inline[expr]})")
        elif re.fullmatch(r"(['\"]).*\1", expr):
            body.append(f"(x_{alias.lower()} == {literal(constant(expr))})")
            out.append(f"x_{alias.lower()}")
        elif re.fullmatch(r"1\s*-\s*\w+", expr):
            column = re.fullmatch(r"1\s*-\s*(\w+)", expr).group(1)
            body.append(f"(x_{alias.lower()} == 1 - {var[column]})")
            out.append(f"x_{alias.lower()}")
        else:
            raise Unsupported(expr)
    if var["UUID"] not in out:
        raise Unsupported("no UUID in the select")
    out.remove(var["UUID"])
    return body, [var["UUID"]] + out, var, helpers, inline


def translate(sql, columns_of):
    """The Datalog program of the gold *sql*, with one rule for ``ans``."""
    rules = _translate(sql, columns_of).split("\n")
    heads = [r for r in rules if r.startswith("ans(")]
    if len(heads) < 2:
        return "\n".join(rules)
    arity = heads[0][:heads[0].index(")")].count(",") + 1
    xs = ", ".join(f"y{k}" for k in range(arity))
    rules = ["sel(" + r[len("ans("):] if r.startswith("ans(") else r
             for r in rules]
    return "\n".join(rules + [f"ans({xs}) :- sel({xs})"])


def _translate(sql, columns_of):
    sql = re.sub(r"\s+", " ", sql).strip()
    sql = re.sub(r"`\{project_id\}\.\{dataset_name\}\.(\w+)`",
                 r"`x.\1`", sql)
    parts = split_top(sql, "UNION ALL")
    if len(parts) > 1:
        parts = [re.sub(r"\sLIMIT \d+$", "", part) for part in parts]
        rules = []
        for k, part in enumerate(parts):
            p = parse_select(part)
            relation = RELATIONS[p["table"]]
            body, out, _, helpers, _ = _block(
                p, columns_of[relation], relation, f"u{k}")
            rules += helpers + [f"ans({', '.join(out)}) :- {', '.join(body)}"]
        return "\n".join(rules)
    p = parse_select(sql)
    relation = RELATIONS[p["table"]]
    body, out, var, helpers, inline = _block(
        p, columns_of[relation], relation, "c")
    if p["group"]:
        raise Unsupported("GROUP BY")
    if not (p["order"] and p["limit"]):
        return "\n".join(helpers + [f"ans({', '.join(out)}) :- "
                                    f"{', '.join(body)}"])
    order = var[p["order"]]
    if p["order"] in inline:
        raise Unsupported("ORDER BY a column fixed by the WHERE")
    args = ", ".join(dict.fromkeys(out + [order]))
    rel = [f"rel({args}) :- {', '.join(body)}"]
    if p["limit"] == 1:
        function = "max" if p["desc"] else "min"
        return "\n".join(helpers + rel + [
            f"best(m) :- AGGREGATE[](rel({args}) @ {function}({order})) = m",
            f"ans({', '.join(out)}) :- rel({args}), best(m), ({order} == m)",
        ])
    # The k first in the order: fewer than k rows strictly before.
    uuid = out[0]
    other = ", ".join(f"{v}_2" for v in dict.fromkeys(out + [order]))
    before = ">" if p["desc"] else "<"
    return "\n".join(helpers + rel + [
        f"ahead({uuid}, {uuid}_2) :- rel({args}), rel({other}), "
        f"({order}_2 {before} {order})",
        f"n_ahead({uuid}, n) :- "
        f"AGGREGATE[{uuid}](ahead({uuid}, {uuid}_2) @ count({uuid}_2)) = n",
        f"has_ahead({uuid}) :- ahead({uuid}, {uuid}_2)",
        f"ans({', '.join(out)}) :- rel({args}), ~has_ahead({uuid})",
        f"ans({', '.join(out)}) :- rel({args}), n_ahead({uuid}, n), "
        f"(n < {p['limit']})",
    ])


def rows_of(result):
    """The rows of an execution result (all named answers together)."""
    if isinstance(result, bool):
        return []
    if isinstance(result, dict):
        return [r for v in result.values() for r in rows_of(v)]
    return [tuple(r) for r in result]


class Timeout(Exception):
    pass


def main(*args):
    from ex_score import score
    from nl_engine import columns
    from oracle_sql import summary

    translate_only = "--translate-only" in args
    args = [a for a in args if a != "--translate-only"]
    out_dir = Path(args[0]) if args else RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = columns()
    used = probe_item_ids()
    questions = load_questions()
    programs = {}
    for q in questions:
        try:
            programs[q["uuid"]] = translate(q["benchmark_query"], cols)
        except Unsupported as e:
            programs[q["uuid"]] = Unsupported(str(e))
    if translate_only:
        with open(out_dir / "oracle_nl_programs.jsonl", "w") as f:
            for q in questions:
                p = programs[q["uuid"]]
                f.write(json.dumps({"id": q["uuid"], "program": p if isinstance(
                    p, str) else None, "unsupported": None if isinstance(
                        p, str) else str(p)}) + "\n")
        return
    from nl_engine import build

    t0 = time.time()
    nl = build()
    print(f"engine built in {time.time() - t0:.0f} s", flush=True)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(Timeout()))
    records = []
    path = out_dir / "oracle_nl.jsonl"
    with open(path, "w") as f:
        for q in questions:
            rec = {"id": q["uuid"], "template": q["template_uuid"],
                   "scored": q["uuid"] not in used,
                   "n_gold": len(gold_rows(q))}
            program = programs[q["uuid"]]
            t1 = time.time()
            if isinstance(program, Unsupported):
                rec.update(score(q["uuid"], gold_rows(q), [], False))
                rec["error"] = f"not translated: {program}"
            else:
                rec["program"] = program
                try:
                    signal.alarm(TIMEOUT)
                    with nl.scope:
                        rows = rows_of(nl.execute_datalog_program(program))
                    rec.update(score(q["uuid"], gold_rows(q), rows, True))
                except Timeout:
                    rec.update(score(q["uuid"], gold_rows(q), [], False))
                    rec["error"] = f"timeout ({TIMEOUT} s)"
                except Exception as e:  # noqa: BLE001
                    rec.update(score(q["uuid"], gold_rows(q), [], False))
                    rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                finally:
                    signal.alarm(0)
            rec["seconds"] = round(time.time() - t1, 2)
            records.append(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["id"], rec["ex"], rec["seconds"], rec.get("error", ""),
                  flush=True)
    import neurolang

    summary(records, out_dir / "oracle_nl.txt",
            "gold SQL translated to Datalog (oracle_nl.py), NeuroLang "
            f"{getattr(neurolang, '__version__', '?')}")


if __name__ == "__main__":
    main(*sys.argv[1:])
