"""The NeuroLang engine of the N2 arms: the tables of build_n2.py as relations.

``region_in`` is tuple-independent (probability first, as ``add_probabilistic_facts_from_tuples``
wants), ``selected_analysis`` a uniform choice over the training analyses, everything else
deterministic. Lifted solvers only (small dichotomy theorem, then Dalvi-Suciu lifting), as
``../engine.py``. ``ontology`` (condition E) loads the Cognitive Atlas links of
``cogat.v2.owl`` as an ontology; the default adds none.
"""

import pandas as pd

DETERMINISTIC = {
    "concept_of": ["analysis", "concept"],
    "analysis_study": ["analysis", "study"],
    "region_network": ["region", "network"],
    "region_label": ["region", "name"],
    "concept_label": ["concept", "name"],
    "concept_isa": ["child", "parent"],
    "concept_partof": ["child", "parent"],
    "study_mesh": ["study", "descriptor"],
    "mesh_parent": ["child", "parent"],
    "mesh_label": ["descriptor", "name"],
}


def build(tables, only=None):
    from neurolang.frontend import NeurolangPDL
    from neurolang.probabilistic import (
        dalvi_suciu_lift, small_dichotomy_theorem_based_solver)
    nl = NeurolangPDL(
        probabilistic_solvers=(
            small_dichotomy_theorem_based_solver.solve_succ_query,
            dalvi_suciu_lift.solve_succ_query),
        probabilistic_marg_solvers=(
            small_dichotomy_theorem_based_solver.solve_marg_query,
            dalvi_suciu_lift.solve_marg_query))
    ri = pd.read_parquet(tables / "region_in.parquet")[["prob", "analysis", "region"]]
    nl.add_probabilistic_facts_from_tuples(
        ri.itertuples(index=False, name=None), name="region_in")
    sel = pd.read_parquet(tables / "selected_analysis.parquet")
    nl.add_uniform_probabilistic_choice_over_set(
        [(x,) for x in sel.analysis], name="selected_analysis")
    for name, cols in DETERMINISTIC.items():
        if only and name not in only:
            continue
        df = pd.read_parquet(tables / f"{name}.parquet")[cols]
        nl.add_tuple_set(df.itertuples(index=False, name=None), name=name)
    return nl
