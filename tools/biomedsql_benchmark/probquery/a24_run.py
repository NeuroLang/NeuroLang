"""Amendment 24: the frozen run.py on the N3 tables, for NeuroLang's master.

The arm QG of Amendment 23 with one change: the benchmark's guidance writes EXPECT[f // event] where it wrote
EXPECT[f | event], since // is the only separator of the engine under test (amend23_replay.translate). The syntax
reference and the error messages the agent reads are those of the engine under test."""
import n3_harness  # noqa: F401  (first: it replaces the tables, the schema and the engine)
import datalog_agent
import run
from amend23_replay import translate

datalog_agent.GUIDANCE = translate(datalog_agent.GUIDANCE)

if __name__ == "__main__":
    run.main()
