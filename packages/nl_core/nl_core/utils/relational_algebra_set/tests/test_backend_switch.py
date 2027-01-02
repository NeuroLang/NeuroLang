"""Switching the backend of the relational algebra sets."""
import subprocess
import sys
import textwrap

import pytest
from nl_expr.config import config
from .. import pandas

try:
    from .. import polars
except ImportError:
    polars = None

@pytest.fixture
def clean_config_fixture():
    backend = config["RAS"]["backend"]
    sort_join_predicates = config["CHASE"]["sort_join_predicates"]
    try:
        yield
    finally:
        config.set_query_backend(backend)
        config["CHASE"]["sort_join_predicates"] = sort_join_predicates

def test_config_set_query_backend(clean_config_fixture):
    with pytest.raises(ValueError, match="Unknown query backend 'hello'"):
        config.set_query_backend("hello")

    config.set_query_backend("pandas")
    assert config["RAS"]["backend"] == "pandas"
    from .. import RelationalAlgebraFrozenSet
    assert RelationalAlgebraFrozenSet is pandas.RelationalAlgebraFrozenSet


@pytest.mark.skipif(polars is None, reason="polars is not installed")
def test_config_set_query_backend_polars(clean_config_fixture):
    config.set_query_backend("polars")
    assert config["RAS"]["backend"] == "polars"
    from .. import RelationalAlgebraFrozenSet
    assert RelationalAlgebraFrozenSet is polars.RelationalAlgebraFrozenSet


def test_config_set_query_backend_dask_removed(clean_config_fixture):
    backend = config["RAS"]["backend"]
    with pytest.raises(ValueError, match="no longer available") as excinfo:
        config.set_query_backend("dask")
    assert "'pandas'" in str(excinfo.value)
    assert "'polars'" in str(excinfo.value)
    assert config["RAS"]["backend"] == backend


def test_backend_dependent_modules_registered_for_reload():
    from ....probabilistic import weighted_model_counting  # noqa: F401
    modules = config._backend_dependent_modules
    assert modules.index("nl_core.utils.relational_algebra_set") < (
        modules.index("nl_core.probabilistic.weighted_model_counting")
    )


@pytest.mark.parametrize("backend", [pandas, polars])
def test_unique_values_without_deduplicating(backend):
    if backend is None:
        pytest.skip("polars is not installed")
    ras = backend.RelationalAlgebraFrozenSet(
        [("a", 1), ("b", 1), ("a", 1), ("a", 2)]
    )
    assert ras.might_have_duplicates
    assert sorted(ras.unique_values(0)) == ["a", "b"]
    assert sorted(ras.unique_values(1)) == [1, 2]
    assert ras.might_have_duplicates
    assert backend.RelationalAlgebraFrozenSet().unique_values(0) == []


@pytest.mark.skipif(polars is None, reason="polars is not installed")
def test_weighted_model_counting_with_polars():
    """In a new process: switching the backend does not reload the modules
    that already bound the set classes of the previous one."""
    pytest.importorskip("pysdd")
    code = """
        from nl_expr.config import config
        config.set_query_backend("polars")

        from nl_expr.expressions import Symbol
        from nl_expr.logic import Conjunction, Implication
        from nl_core.probabilistic.cplogic.program import CPLogicProgram
        from nl_core.probabilistic.weighted_model_counting import (
            solve_succ_query
        )
        from nl_core.utils.relational_algebra_set import polars

        P, Q, ans, x = (Symbol(name) for name in ("P", "Q", "ans", "x"))
        program = CPLogicProgram()
        program.add_probabilistic_facts_from_tuples(
            P, {(0.5, "a"), (0.2, "b")}
        )
        program.add_probabilistic_facts_from_tuples(
            Q, {(0.4, "a"), (0.9, "b")}
        )
        result = solve_succ_query(
            Implication(ans(x), Conjunction((P(x), Q(x)))), program
        )

        relation = result.relation.value
        assert isinstance(relation, polars.RelationalAlgebraFrozenSet)
        df = relation.as_pandas_dataframe()
        for row in zip(df["x"], df[result.provenance_column.value]):
            print(*row)
    """
    run = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    probabilities = {
        name: float(probability)
        for name, probability in map(str.split, run.stdout.splitlines())
    }
    assert probabilities == pytest.approx({"a": 0.2, "b": 0.18})
