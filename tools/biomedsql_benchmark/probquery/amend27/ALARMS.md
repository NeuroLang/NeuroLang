# Amendment 27: each failure of NeuroLang that was read, and whose fault it is
- Development, both models: no failure. Every final NeuroLang program is right, and no call met an internal error. The refused calls were syntax that the documentation does not offer, such as two counts in one PROB.
- qwen r1 onlyfirst-n0, no answer: not the language. No program names the choice of the study, so the question asked is about any study, which the lifted solvers refuse as documented; the other refusals are unbalanced parentheses and two counts in one PROB.
- sonnet r1 onlyfirst-n6, wrong number: not the language. The first program gives the reference; the agent submits another one, a check with two probabilities.
- sonnet r2 and r3 expected-n3, wrong number: not the language. The agent submits a count of the studies, run as a check, instead of the program of its answer.
  The query without a choice, some study on the concept with A and without B, is refused by the lifted solvers, which run alone here; NeuroLang's own solver list answers it on small tables. It is a gap of lifting, to be recorded, and not a wrong answer.
- qwen r1 expected-n1, wrong number: not the language. The mean is over the studies on the concept with some activation in the area, so those without it, which have no row, are left out.
- qwen r2 expected-n1, wrong number: not the language. The study and its concept are in the event, with nothing given, so the number is that of both together.
- qwen r1 expected-n5, wrong number: not the language. The study is summed by EXPECT and is also in what is known, so each term is conditioned on its own study, as the documentation says; the engine warns of it.
- qwen r1 expected-n6, wrong number: not the language. The study and its concept are in the event, with nothing given, so the number is that of both together.
- qwen r1 reverse-n4, wrong number: not the language. No program names the choice of the study, so the number is about some study among all of them.
- qwen r1 twoconcepts-n1, wrong number: not the language. The activity of the area is in what is known, so the event is certain.
- qwen r3 expected-n1, wrong number: not the language. The program of r2 again, with nothing given.
- qwen r3 given-n6 and reverse-n4, wrong numbers: not the language. No study is chosen, so the numbers are about some study among all of them. Computed again from the tables, they agree.
- qwen r3 three-n6, wrong number: not the language. The study and its concept are in the event, with nothing given. Computed again from the tables, it agrees.
- qwen r3 twoconcepts-n0, wrong number: not the language. The parcels of the area are not tied to the counted ones, so the number is about any parcel. Computed again from the tables, it agrees.

Every failure of the scored runs was read, 15 records. No internal error of the engine came up, and none of the failures is the language's fault. The experiment was not stopped.
