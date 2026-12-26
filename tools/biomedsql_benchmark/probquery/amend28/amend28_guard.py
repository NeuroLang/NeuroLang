"""Amendment 28: what must hold before any model call, and the stop rule's guard (that of amend27_runs.py)."""
import builtins
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTCOMES = Path.home() / "claude/calibration-a28-outcomes"
STOP, CLEARED = HERE / "STOP", HERE / "CLEARED"


def outcomes_closed():
    assert not os.access(OUTCOMES, os.R_OK | os.X_OK), f"the outcomes can be read: chmod 000 {OUTCOMES}"


def allowed(model, engine):
    """The dated protocol, its approval, the frozen files and the pinned engine; for Sonnet also its own approval."""
    for f in ["PROTOCOL28.at", "APPROVED28"] + (["APPROVED28_SONNET"] if model == "sonnet" else []):
        assert (HERE / f).exists(), f"no model call before {f}"
    for line in (HERE / "FROZEN.sha256").read_text().splitlines():
        want, name = line.split(maxsplit=1)
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == want, f"{name} is not the frozen file"
    git = lambda *a: subprocess.run(["git", "-C", str(engine), *a], capture_output=True, text=True).stdout.split()
    assert git("rev-parse", "HEAD") == (HERE / "ENGINE").read_text().split()[:1], "not the engine of ENGINE"
    outcomes_closed()


def internal_error(r):
    """Whether NeuroLang met an internal error in record *r*: in a tool call, or on the final program."""
    name = re.match(r"(\w+):", r.get("error") or "")
    return any("Internal error" in str(s.get("result")) for s in r.get("log") or []) or bool(
        name and isinstance(getattr(builtins, name[1], None), type))


def alarms(results=HERE / "results", cleared=CLEARED):
    """The records of NeuroLang with an internal error that is not cleared as "<file> <id>"."""
    known = set(cleared.read_text().splitlines()) if cleared.exists() else set()
    for p in sorted(results.glob("*-a28-nl*/**/S2.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line) if line.endswith("}") else {}
            name = f"{p.relative_to(results)} {r.get('id')}"
            if internal_error(r) and name not in known:
                yield name
