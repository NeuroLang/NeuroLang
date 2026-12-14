"""Build check, not part of any arm (Amendment 16): NeuroLang derives, from the
Turtle file alone, the closure that networkx computed (``data/mesh_ancestor``).

    uv run --no-sync python check_mesh_ontology.py
"""

import pandas as pd

from build_tables import DATA
from neurolang.frontend import NeurolangPDL

PROGRAM = """
anc(c, a) :- rdfs:subClassOf(c, a)
anc(c, a) :- rdfs:subClassOf(c, b), anc(b, a)
named(c, l) :- rdfs:label(c, l)
res(l1, l2) :- anc(c1, c2), named(c1, l1), named(c2, l2)
res(l1, l2) :- named(c1, l1), named(c1, l2)
"""


def main():
    nl = NeurolangPDL()
    nl.load_ontology(str(DATA / "mesh_ontology.ttl"), individuals=True,
                     names="prefixed")
    with nl.scope:
        nl.execute_datalog_program(PROGRAM)
        got = nl.solve_all()["res"].as_pandas_dataframe()
    got = set(map(tuple, got.itertuples(index=False)))
    want = set(map(tuple, pd.read_parquet(DATA / "mesh_ancestor.parquet")
                   .itertuples(index=False)))
    print(f"NeuroLang {len(got)} pairs, networkx {len(want)} pairs, "
          f"equal: {got == want}")
    assert got == want


if __name__ == "__main__":
    main()
