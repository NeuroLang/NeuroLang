"""Amendment 17 on Margaret (PROTOCOL.md, the note of 2026-12-04): the checks,
the shards and the coverage of the sharded cells. Plain Python (json, hashlib,
subprocess), no model call, no key.

    python amend17_margaret.py manifest              # sha256 of the frozen files, here
    python amend17_margaret.py check CODE_DIR MANIFEST ENGINE_PYTHON
    python amend17_margaret.py ids SET SPLIT K N     # comma-separated ids of shard K of N
    python amend17_margaret.py coverage [dev]        # each id once per cell, over the shard folders

Shard 1 writes to results/<tag>, shards 2, 3, 4 to <tag>-r, -r2, -r3 (the
continuation folders amend8.load_cell merges); -rerun replaces failed records.
``check`` keeps the semantics of ``amend17_runs.py check``: the harness files
and the prompts of the build equal this folder's.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from amend17_runs import COMMIT, FROZEN

HERE = Path(__file__).resolve().parent
SUFFIX = ["", "-r", "-r2", "-r3"]
T = "sonnet55-anthropic-a17-"
FILES = FROZEN + ["results/prompts/q0_system_prompt.txt", "results/prompts/qg_system_prompt.txt",
                  "sql_agent.py", "classify_queries.py", "score.py", "amend8.py", "amend12.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def question_ids(st, split):
    f = "questions_fresh.json" if st == "fresh" else "questions.json"
    return sorted(q["id"] for q in json.load(open(HERE / f)) if q["split"] == split)


def shard(st, split, k, n):
    return question_ids(st, split)[k - 1::n]


def manifest():
    for f in sorted(set(FILES)):
        print(sha(HERE / f), f)


def check(code, man, py):
    code = Path(code)
    want = dict(l.split(" ", 1)[::-1] for l in Path(man).read_text().splitlines())
    bad = 0
    sha_file = (code.parents[2] / "SHA").read_text().strip() if (code.parents[2] / "SHA").exists() else ""
    print(f"NeuroLang SHA file: {sha_file[:12]!r}: " + ("ok" if sha_file.startswith(COMMIT) else "NOT " + COMMIT))
    bad += not sha_file.startswith(COMMIT)
    for f, h in sorted(want.items()):
        f = f.strip()
        same = sha(code / f) == h
        bad += not same
        print(f"{f}: {'identical' if same else 'DIFFERS'}")
    prog = """
import sys
from neurolang_apps.utils.llm import prompts; import datalog_agent
sys.stdout.write(prompts.system_prompt("datalog", "<the engine's predicates, as in both arms>", [], "react", False, datalog_agent.schema(datalog=True), datalog_agent.GUIDANCE) + "\\n")
"""
    import os
    for arm, extra in (("q0", {}), ("qg", {"PQ_GUIDANCE": "v3", "PQ_INSPECT": "1"})):
        env = {k: v for k, v in os.environ.items() if not k.startswith("PQ_")} | {"PYTHONPATH": "."} | extra
        got = subprocess.run([py, "-c", prog], cwd=code, env=env, capture_output=True, text=True, check=True).stdout
        same = got == (code / f"results/prompts/{arm}_system_prompt.txt").read_text()
        bad += not same
        print(f"{arm}: prompt {'identical to' if same else 'DIFFERS from'} results/prompts/{arm}_system_prompt.txt")
    sys.exit(bad)


def coverage(dev):
    bad = 0
    for arm in ("q0", "qg"):
        for st, name in (("fresh", "fresh"), ("orig", "original")):
            if dev and st == "orig":
                continue
            folder = f"{T}{arm}-{name}"
            want = question_ids("fresh" if st == "fresh" else "", "dev" if dev else "scored")
            got = []
            for s in SUFFIX:
                p = HERE / "results" / (folder + s) / ("dev" if dev else "") / "S2.jsonl"
                if p.exists():
                    got += [json.loads(l)["id"] for l in open(p)]
            dup = sorted({i for i in got if got.count(i) > 1})
            miss = sorted(set(want) - set(got))
            extra = sorted(set(got) - set(want))
            bad += bool(dup or miss or extra)
            print(f"{arm} {name}{' dev' if dev else ''}: {len(set(got))}/{len(want)} ids, "
                  f"duplicates {dup}, missing {len(miss)}, extra {extra}")
    sys.exit(bad)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "manifest":
        manifest()
    elif c == "check":
        check(*sys.argv[2:5])
    elif c == "ids":
        print(",".join(shard(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))))
    elif c == "coverage":
        coverage(len(sys.argv) > 2 and sys.argv[2] == "dev")
