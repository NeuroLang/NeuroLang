"""Amendment 27b: its text, with every number read from the files. No model call.
python amend27b_text.py    # prints the section, to append to PROTOCOL.md before any model call"""
from pathlib import Path

import amend27_runs as runs

H = Path(__file__).resolve().parent
commit = (H / "amend27/ENGINE").read_text().split()[0]
c = runs.CAPS
print(f"""
## Amendment 27b, before any model call of Amendment 27 (2026-12-26): when NeuroLang fails, a stop rule, a corrected error, and runs side by side

The user approved the runs of Amendment 27 on 2026-12-26 at 14:03 UTC, on one condition: when NeuroLang fails, we find out whether the language is at
fault, and if it is, the experiment stops and an issue is opened. This text says how, before any model call. The questions, arms, guidance and
readings of Amendment 27 are unchanged.

### The stop rule

A **failure** is a NeuroLang record with an internal error of the engine in any of its calls, with a wrong number, or without an answer.
The language is **at fault** in three cases:

1. the engine ends in an internal error, that is, in an exception that is not one of its own refusals;
2. it accepts a program and gives a number other than the one of its possible worlds, as the documentation defines them;
3. it refuses a program that the documentation says it answers.

The language is not at fault when the program asks another question than the one in words, when the engine refuses what its documentation refuses, such as a
query that its lifted solvers do not solve, when the service of the model fails, or when a query passes its time limit.

An internal error stops all cells of both models at once, found by the guard of `amend27_runs.py` as each record is written.
Calls in flight are lost and paid. The other failures are read while the runs go on: after the development questions and, in the scored runs, as they come.
For case 2, the program is computed again by enumeration on small tables. If the language is at fault, `amend27/STOP` ends all cells.
Each failure that is read has a line in `amend27/ALARMS.md`, with the case or the reason why the language is not at fault. If an internal error
turns out not to come from the language, the runs resume on the same files, and nothing that was answered is asked again.

**After a stop.** An issue with a minimal program is opened on the repository of NeuroLang, and the user is told. The records up to the stop are kept
and reported as such. They give no reading, and they are never pooled with later ones. The runs continue only with a new dated amendment that the user approves, on the
corrected engine, with both arms and both models from zero, on new questions, and with its own cost.

**What the rule can bias.** Only the answers of NeuroLang are read during the runs, and a correction can only help NeuroLang. Hence a continuation uses new questions, and
the report gives every stop, with the shares right at that point.

### The corrected error

The records of Amendment 26 have one internal error, in several calls. A probabilistic atom beside `PROB[a // b]`, as in
`ans(p) :- chosen(s), PROB[a(s) // b(s)] = p`, ended in *'Constant' object has no attribute 'is_fresh'* instead of the message that says how to write the
program. It is issue 1846, corrected by pull request 1847. The program is still refused. The engine is now commit {commit[:9]}, that of Amendment 27 with this
correction. The checks of Amendment 27, computed again on it, are in `results/amend27b_preflight.txt` and `results/amend27b_replay.txt`.

### Runs side by side

The two models run at the same time. Sonnet 5.5 has one client per file, that is, 6 in the scored runs, and qwen-3.8-27b has 4 clients in all. The scored runs start once every
failure of the development questions is read. The total for Sonnet 5.5 stays at {runs.STOP_USD:.0f} USD. The caps are now {c['scored']['s1ep']:.2f} USD for a scored file in SQL
and {c['scored']['qgs']:.2f} in NeuroLang, and {c['dev']['s1ep']:.2f} and {c['dev']['qgs']:.2f} for development. They add up to {runs.CAP:.2f} USD, which leaves {runs.MARGIN:.2f} USD for the questions in flight when a file reaches its cap.""")
