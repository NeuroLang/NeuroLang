"""Amendment 27: its text, with every number read from the files. No model call.
python amend27_text.py    # prints the section, to append to PROTOCOL.md before any model call"""
import json
import re
from pathlib import Path

import amend27_runs as runs

H = Path(__file__).resolve().parent
read = lambda f: (H / "results" / f).read_text()
find = lambda pattern, f: re.search(pattern, read(f)).groups()
qs, gold = json.load(open(H / "questions_n6.json")), json.load(open(H / "gold_n6.json"))
scored = [q["id"] for q in qs if q["split"] == "scored"]
earlier = {k.get(c) for f in ("gold_n3.json", "gold_n4.json", "gold_n5.json") for k in json.load(open(H / f)).values() for c in ("concept", "concept2")}
again = sum(gold[i]["concept"] in earlier for i in scored)
expected, most = find(r"development and 3 runs: (\S+) USD expected, (\S+) at most", "amend27_plan.txt")
single, = find(r"development and 1 run: (\S+) USD", "amend27_plan.txt")
hours, = find(r"development, (\S+) h with four", "amend27_plan.txt")
one, three = find(r"one run (\S+), three runs (\S+)", "amend27_plan.txt")
reuse_right, reuse_wrong = re.findall(r"used outside of it: (\d+) right, (\d+) wrong", read("amend26_posthoc.txt"))[1]
replay = lambda b, a: re.search(rf"{b} in Amendment 26, {a} now: (\d+)", read("amend27_replay.txt"))
refused_right, refused_wrong = replay("right", "refused")[1], replay("wrong", "refused")[1]
assert not replay("right", "wrong") and (refused_right, refused_wrong) == (reuse_right, reuse_wrong)
wrong, = re.findall(r"always given: (\d+) wrong", read("amend26_posthoc.txt"))
nl, = find(r"NeuroLang, // always given: right (\S+)", "amend26_analysis.txt")
sql, = find(r"SQL with the advice: right (\S+)", "amend26_analysis.txt")
nl2, = find(r"wrong, NeuroLang, // always given: right (\S+)", "amend26_posthoc.txt")
commit = (H / "amend27/ENGINE").read_text().split()[0]
c = runs.CAPS
print(f"""
## Amendment 27, before any model call of it (2026-12-26): the new syntax with Sonnet 5.5, on new questions

This amendment has paid runs. No model call of it, development included, starts before the user approves this text, recorded in `APPROVED27`.
No model has seen these questions.

### Question

To trust that agents answer probabilistic questions more accurately in NeuroLang than in SQL, the result must hold for more than one
model. In Amendment 26, qwen-3.8-27b answered {nl} of the questions right in NeuroLang and {sql} in SQL with the advice. However, that is
one model, and the language had an error that the run brought to light. Hence this amendment asks the same comparison of a second model,
Sonnet 5.5, and once again of qwen-3.8-27b, on new questions and with the corrected engine.

### What changes in NeuroLang, and why

Two of the three corrections, 1842 and 1843, come from reading the wrong answers of Amendment 26. They are post hoc for that amendment. Hence the questions are new.

In `PROB[exists(r; active(s, r)), listed(r) // chosen(s)]`, the `r` inside `exists` and the `r` outside of it are two variables, but
they read as one. Of the {wrong} wrong answers of the new syntax, {reuse_wrong} reuse a name in this way. Moreover, in one of these forms the engine took
the two variables for one, so {reuse_right} answers were right by accident. With these counted as wrong, the share right in Amendment 26 is {nl2} instead of {nl}.

| Pull request | Change |
|---|---|
| 1841 | A variable can have the name of a function, such as `count` |
| 1842 | The variable of an `exists` and one of its name outside of it are told apart |
| 1843 | A program that uses one name for both is refused, with the form to write |

The engine is commit {commit[:9]}: the master branch, which has the syntax of Amendment 26, with these three pull requests and with
1810, 1811, 1812, 1836 and 1837, which the engine of Amendment 26 already had. The solvers and the guidance are those of Amendment 26, the guidance word for word,
in `amend26/prompts_given.txt`. It does not say that the form is refused, so an agent learns of it only from the error message. We ran the
final programs of Amendment 26 on the new engine. It refuses the {refused_right} accidental answers and the {refused_wrong} wrong ones, and every other answer that was right stays right, in `results/amend27_replay.txt`.

### Questions

`questions_n6.json` has the 12 types of Amendment 26, each with 8 scored questions and 1 for development, that is, {len(scored)} and {len(qs) - len(scored)},
drawn with seed 27 by `n6/make_n6.py`. The wordings are new, two per type. Few concepts are left that no earlier question used, so {again} of
the {len(scored)} scored questions are on a concept of an earlier amendment. None has the type, the concept and the first area of a question of Amendments 25 and 26.
The reference answers are closed forms. They equal the reference programs on the full tables, and both equal the enumeration of the possible worlds on small
tables, in `results/amend27_preflight.txt`. The leak check is that of Amendment 26, in `results/amend27_leaks.txt`.

### Arms

| Arm | What the agent writes | Models |
|---|---|---|
| S1E+ | SQL, with the probability rules written in the query, and the advice | Sonnet 5.5, qwen-3.8-27b |
| QG// | NeuroLang, where `//` always means "given" | Sonnet 5.5, qwen-3.8-27b |

Tables, tolerance, limit of 25 replies and time limits are those of Amendment 26.

### Runs

1. The {len(qs) - len(scored)} development questions, each arm and model once. They check the files and are not a result.
2. The {len(scored)} scored questions, each arm and model three times.

No arm changes after the development questions, unless this text is amended and approved again. A file of Sonnet 5.5 that reaches its cap stops, and it goes on only with a
new approval. The readings need every file complete.

### Readings

An answer is right as in Amendment 26, and a missing answer is wrong. A program that the engine refuses and the agent does not correct is a missing answer.
Intervals are at 95 %, from 10,000 draws of questions within types, with the three runs of a question kept together.

- **Primary 1**, share right, QG// minus S1E+, Sonnet 5.5. An interval wholly above 0 reads higher, wholly below 0 lower, and with its lower
  end above -0.05 as accurate. Anything else is not settled.
- **Primary 2**, the same with qwen-3.8-27b. It tells whether the result of Amendment 26 holds with the corrected engine.
- **Secondary**: both differences on the two types that need a count or an expected value, and on the ten others; Sonnet 5.5 minus
  qwen-3.8-27b in each arm; the share of questions answered with a wrong number; causes of the wrong answers; programs refused for a reused name.

The readings are computed by `amend27.py`, frozen with this text. Both primary readings are reported whatever they are, and neither stands for the other.

### Limits

If Sonnet 5.5 is right on nearly all questions in both arms, the difference cannot be large, and the reading may be "as accurate" at best. The half-width of the
interval would be about {three} with three runs, and {one} with one, from the spread of Amendment 26. The questions are templated, on the tables of Amendment 23,
and come from the group that wrote the language. Questions written by others would be needed to confirm the result.

### Cost

Sonnet 5.5 is expected to cost {expected} USD for development and three runs of both arms, and {most} USD if it writes as much as qwen-3.8-27b does, at 2 USD per million
input tokens and 10 per million output tokens, in `results/amend27_plan.txt`. A single run would be expected to cost {single} USD. The runs stop at {runs.CAP:.0f} USD in all: each scored file at {c['scored']['s1ep']:.2f} USD in SQL and {c['scored']['qgs']:.2f} in
NeuroLang, and the development files at {c['dev']['s1ep']:.2f} and {c['dev']['qgs']:.2f}. A file can pass its cap by its last question. qwen-3.8-27b is billed 0 USD, and its runs take about {hours} hour with
four clients.""")
