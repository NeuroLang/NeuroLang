"""Amendment 23: the tables of n3/make_n3.py for the frozen arms, with no change to a frozen file.

As neuro_harness.py (amendment 21): importing this module first (n3_run.py does) replaces, in ``arms`` and
``engine``, the table files, the schema texts, the uncertainty paragraph and the engine. The arms' code, prompts,
answer forms and guidance rules are untouched.

Environment: PQ_N3_TABLES (the agent tables), PQ_SET=n3.
"""
import os
import sys
from pathlib import Path

import arms
import engine
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "n3"))
TABLES = Path(os.environ["PQ_N3_TABLES"])
COLUMNS = {"region_active": ["study", "region"], "selected_study": ["study"], "concept_of": ["study", "concept"],
           "region_label": ["region", "name"], "region_network": ["region", "network"]}

UNCERTAINTY = """\
One table is uncertain: each row of region_active(study, region, prob) is an independent random event that holds \
with the probability in its column prob (the region is active in the study), and a row that is not in the table \
never holds. The table selected_study(study) is a uniform random choice: exactly one of its studies is chosen, \
each with the same probability; a question about "a study" or "a study picked at random" is about that chosen \
study, so conditions on the study (its concepts, its active regions) are evaluated in the chosen study. The other \
tables are certain: concept_of(study, concept), the study is about the concept; region_label(region, name) and \
region_network(region, network) name the area and the network of the 400 regions (parcels, numbered 1 to 400): an \
area has several parcels. Concepts and areas are named in a question as in concept_of and region_label."""
UNCERTAINTY_DATALOG = (UNCERTAINTY
    .replace("One table is uncertain", "One relation is probabilistic")
    .replace("each row of region_active(study, region, prob) is", "each fact region_active(study, region) is")
    .replace("with the probability in its column prob (the region", "with its own probability (not a column; the region")
    .replace("The table selected_study(study)", "The relation selected_study(study)")
    .replace("and a row that is not in the table", "and a fact that is not in the relation")
    .replace("The other tables are certain", "The other relations are certain"))

arms.table_files = lambda: {n: TABLES / f"{n}.parquet" for n in COLUMNS}
arms.biomedsql_tables = lambda: {}
arms.UNCERTAINTY = UNCERTAINTY
arms.UNCERTAINTY_DATALOG = UNCERTAINTY_DATALOG
arms.schema = lambda datalog=False: (HERE / ("schema_datalog_n3.txt" if datalog else "schema_n3.txt")).read_text()


def build(with_biomedsql=True, mesh=None):
    import programs_n3
    t = {n: pd.read_parquet(TABLES / f"{n}.parquet") for n in COLUMNS}
    nl = programs_n3.engine(t["region_active"], list(t["selected_study"].study), t["concept_of"],
                            extra=[(n, t[n]) for n in ("region_label", "region_network")])
    from neurolang_apps.utils import engine_registry
    engine_registry._phase_builtins(nl, {"builtins": engine.BUILTINS})
    return nl


engine.columns = lambda with_biomedsql=True, mesh=None: dict(COLUMNS)
engine.build = build
