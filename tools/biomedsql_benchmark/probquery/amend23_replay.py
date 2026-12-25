"""Amendment 23, POST HOC: the stored final NeuroLang programs of the scored runs, run again on two engines. No model call.

    python amend23_replay.py run LABEL COMMIT     # inside an engine folder, PQ_* set as in amend23_runs.py (arm qg)
    python amend23_replay.py report               # writes results/amend23_replay.txt from results/amend23_replay_<label>.json

A program is run as it was stored and, on an engine whose only separator in PROB, EXPECT and MARG is //, once more after
``translate``: the same program, its separator | written // and a disjunction of the event in parentheses.
Evaluated by the arm's own function (datalog_agent.DatalogArm.evaluate). Right: score_lists.close, as in amend23.py.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from score_lists import close

H = Path(__file__).resolve().parent
RES = H / "results"
OPEN = re.compile(r"\b(PROB|MARG|SUCC|EXPECT|EXPECT_NORM|REL_RISK)\s*\[")


def split(text, sep):
    """*text* cut at each *sep* outside brackets and quotes."""
    parts, depth, quote, start, i = [], 0, None, 0, 0
    while i < len(text):
        c = text[i]
        if quote:
            quote = None if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif depth == 0 and text.startswith(sep, i):
            parts.append(text[start:i])
            i += len(sep)
            start = i
            continue
        i += 1
    return parts + [text[start:]]


def translate(q):
    out, pos = [], 0
    for m in OPEN.finditer(q):
        depth, j = 1, m.end()
        while j < len(q) and depth:
            depth += {"[": 1, "]": -1}.get(q[j], 0)
            j += 1
        body = q[m.end():j - 1]
        first = m[1].startswith("EXPECT") or re.match(r"\s*COUNT\b", body)
        cut = split(body, "|")
        if first and len(cut) > 1:
            body = cut[0] + "//" + "|".join(cut[1:])
        body = "//".join(f" ({s.strip()}) " if len(split(s, "|")) > 1 else s for s in split(body, "//"))
        out += [q[pos:m.end()], body]
        pos = j - 1
    return "".join(out) + q[pos:]


def records():
    for k in (1, 2, 3):
        for line in open(RES / f"qwen38-27b-ilaas-a23-qg-r{k}" / "S2.jsonl"):
            yield k, json.loads(line)


def run(label, commit):
    import n3_harness  # noqa: F401
    from datalog_agent import DatalogArm
    arm, rows = DatalogArm(), []
    for k, r in records():
        q = r["final_query"]
        row = {"run": k, "id": r["id"], "stored": r["answer"], "program": bool(q)}
        for name, text in (("as_written", q), ("translated", translate(q) if q else q)):
            if not q or (name == "translated" and text == q):
                row[name] = row.get("as_written")
                continue
            e = arm.evaluate(text)
            row[name] = {"answer": e.get("answer"), "error": e.get("error", "")}
        rows.append(row)
        print(row, flush=True)
    json.dump({"commit": commit, "rows": rows}, open(RES / f"amend23_replay_{label}.json", "w"), indent=1)


def report():
    gold = {i: k["gold"] for i, k in json.load(open(H / "gold_n3.json")).items()}
    out = ["# Amendment 23, POST HOC: stored final NeuroLang programs run again (amend23_replay.py; no model call)"]
    ok = lambda i, v: v is not None and bool(close(v, gold[i]))
    same = lambda a, b: a == b if a is None or b is None else abs(a - b) <= 1e-9 * max(1, abs(a))
    for label in ("frozen", "master"):
        d = json.load(open(RES / f"amend23_replay_{label}.json"))
        rows = d["rows"]
        was = sum(ok(r["id"], r["stored"]) for r in rows)
        out.append(f"## {label}, commit {d['commit']}: {len(rows)} runs of questions, {sum(r['program'] for r in rows)} with a program; "
                   f"right when scored {was}, not right {len(rows) - was}")
        for way in ("as_written", "translated")[:1 if label == "frozen" else 2]:   # the frozen engine reads the | separator
            v = [(r, (r[way] or {}).get("answer")) for r in rows]
            ch = [(r, a) for r, a in v if not same(r["stored"], a)]
            err = Counter((r[way] or {}).get("error", "").split(" at line")[0][:110] for r, a in ch if a is None)
            out.append(f"  {way}: right {sum(ok(r['id'], a) for r, a in v)}; answers changed {len(ch)}: "
                       f"wrong to right {sum(not ok(r['id'], r['stored']) and ok(r['id'], a) for r, a in ch)}, "
                       f"right to wrong {sum(ok(r['id'], r['stored']) and not ok(r['id'], a) for r, a in ch)}, "
                       f"of which now refused {sum(a is None for _, a in ch)}")
            out += [f"    {n} x {e!r}" for e, n in err.most_common()]
            if way == "translated" or label == "frozen":
                out += [f"    changed: {r['id']} run {r['run']}: {r['stored']} -> {a}, reference {gold[r['id']]:.6g}" for r, a in ch]
    (RES / "amend23_replay.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    run(*sys.argv[2:4]) if sys.argv[1] == "run" else report()
