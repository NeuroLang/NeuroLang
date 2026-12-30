# Amendment 28: every NeuroLang record without the reference answer, read as the runs came

No outcome was read. The numbers marked "computed again" come from the tables of the agents, without the engine, in `check28.py`.

- Development, both models: none.
- sonnet r1 given-net-0, wrong number: not the language. The program selects the concept "language" and the question asks for "language processing". Computed again for "language", it agrees.
- qwen r1 onlyfirst-13, wrong number: not the language. The absence of the second area is in what is known, and the question asks for both together. Computed again, it agrees.
- qwen r1 given-4, wrong number: not the language. No study is chosen, so the number is about some study among all on the concept. Computed again, it agrees.
- qwen r1 given-8, wrong number: not the language. Both areas are in the event, so the number is the joint probability. Computed again, it agrees.
- qwen reverse-4 (r1, r2, r3), reverse-9 (r3), reverse-12 (r3), reverse-13 (r1, r3), reverse-16 (r2), reverse-21 (r2), reverse-22 (r1, r3), given-4 (r3), given-14 (r2), given-22 (r3), wrong numbers: not the language. No study is chosen, so each number is about some study among all. Computed again, all agree.
- qwen r2 reverse-12, wrong number: not the language. The program reads "(chosen study and first parcel) or second parcel", as a comma binds tighter than a bar. Computed again, it agrees.
- qwen r2 given-21, wrong number: not the language. Both areas are in the event, so the number is the joint probability. Computed again, it agrees.
- qwen r2 onlyfirst-18, wrong number: not the language. The choice and the concept are in the event, with nothing given. Computed again, it agrees.
- qwen r2 onlyfirst-8, no answer after 25 steps: not the language. No program chooses a study, so each asks about some study, a question that the lifted solvers refuse with a stated reason; the other programs put two counts in one PROB, which the documentation does not offer. It is the gap of lifting already recorded for Amendment 27.

Every failure of the scored runs was read before the outcomes were opened: 1 record of Sonnet 5.5 and 21 of Qwen. No internal error came up, and none is the language's fault. The experiment was not stopped.
