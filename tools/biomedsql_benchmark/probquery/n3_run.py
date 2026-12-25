"""Amendment 23: the frozen run.py on the N3 tables (see n3_harness.py)."""
import n3_harness  # noqa: F401  (first: it replaces the tables, the schema and the engine)
import run

run.main()
