"""Why the wrong NeuroLang answers of amendment 24 are wrong: a reading of
each run by hand (post hoc), counted here. Writes results/amend24_causes.txt.
"""
import re
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).parent / 'results'
CAUSES = {
    'refused': 'engine: a right program was refused, and the agent changed it',
    'no_study': 'language: the choice of one study is missing, no warning',
    'joint': 'language: the population is in the event and not after //, '
             'no warning',
    'tying': 'documented: the variables of EXPECT without a group',
}
# The refused programs: the count of the chosen study with the study also
# after // (fixed in PR 1836); an event and the absence of another one
# (NotUnateException).
READ = {
    'twoplus-3': 'refused', 'twoplus-5': 'refused', 'expected-1': 'refused',
    'expected-4': 'refused', 'expected-7': 'refused',
    'onlyfirst-0': 'no_study', 'onlyfirst-2': 'no_study',
    'expected-5': 'tying',
}
BY_CLASS = {'no study chosen': 'no_study', 'joint': 'joint'}

wrong = re.findall(
    r'^## (\S+) \(([^)]*)\)', (RESULTS / 'amend24_wrong.txt').read_text(),
    re.M)
causes = {q: READ.get(q) or BY_CLASS[c] for q, c in wrong}
lines = [f'# Amendment 24, written by amend24_causes.py: {len(wrong)} wrong '
         'or missing NeuroLang answers, causes read by hand, post hoc']
for cause, n in Counter(causes.values()).most_common():
    lines.append(f'{n:3d}  {CAUSES[cause]}')
    lines.append('     ' + ', '.join(q for q in causes if causes[q] == cause))
text = '\n'.join(lines) + '\n'
(RESULTS / 'amend24_causes.txt').write_text(text)
print(text)
