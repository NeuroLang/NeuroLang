"""Tests for the neurolang-query CLI module."""

import json
import warnings

import pytest

from nl_expr.exceptions import NeuroLangException, SymbolNotFoundError
from nl_expr.expressions import Constant, Symbol
from nl_core.datalog.pretty_printer import DatalogPrettyPrinter
from neurolang.frontend.datalog.standard_syntax import parser
from nl_expr.logic import Conjunction, ExistentialPredicate
from neurolang.frontend.show_ra import ShowRAOptions
from neurolang_apps.utils.cli import (
    _build_parser,
    _execute_program,
    _format_result,
    main,
)

from neurolang.frontend.tests.test_probabilistic_frontend import (
    build_neurosynth_like_engine,
)
from neurolang.frontend.tests.test_show_ra import FORWARD_INFERENCE
from neurolang_apps.utils import engine_registry

# ---------------------------------------------------------------------------
# _build_parser
# ---------------------------------------------------------------------------


class TestBuildParser:
    def test_defaults(self):
        parser = _build_parser()
        args = parser.parse_args([])
        assert args.query is None
        assert args.file is None
        assert args.engine == "neurosynth"
        assert args.format == "table"
        assert args.data_dir == "neurolang_data"
        assert args.resolution is None
        assert args.list_predicates is False

    def test_positional_query(self):
        parser = _build_parser()
        args = parser.parse_args(["ans(x) :- R(x)"])
        assert args.query == "ans(x) :- R(x)"
        assert args.file is None

    def test_file_arg(self, tmp_path):
        parser = _build_parser()
        fp = tmp_path / "q.dl"
        args = parser.parse_args(["--file", str(fp)])
        assert args.file == str(fp)
        assert args.query is None

    def test_engine(self):
        parser = _build_parser()
        args = parser.parse_args(["--engine", "destrieux"])
        assert args.engine == "destrieux"

    def test_invalid_engine_in_main(self):
        """Validation now lives in main(), not the parser."""
        from neurolang_apps.utils.cli import main

        with pytest.raises(SystemExit):
            main(["--engine", "unknown", "ans(x) :- R(x)"])

    def test_format(self):
        parser = _build_parser()
        args = parser.parse_args(["--format", "csv"])
        assert args.format == "csv"

    def test_invalid_format(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--format", "xml"])

    def test_list_predicates(self):
        parser = _build_parser()
        args = parser.parse_args(["--list-predicates"])
        assert args.list_predicates is True

    def test_resolution(self):
        parser = _build_parser()
        args = parser.parse_args(["--resolution", "2.0"])
        assert args.resolution == 2.0

    def test_data_dir(self):
        parser = _build_parser()
        args = parser.parse_args(["--data-dir", "/custom/path"])
        assert args.data_dir == "/custom/path"

    def test_mutually_exclusive_query_and_file(self, tmp_path):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["ans(x) :- R(x)", "--file", str(tmp_path / "q.dl")])

    def test_short_flags(self, tmp_path):
        parser = _build_parser()
        fp = tmp_path / "q.dl"
        args = parser.parse_args(["-e", "destrieux", "-f", str(fp), "-l"])
        assert args.engine == "destrieux"
        assert args.file == str(fp)
        assert args.list_predicates is True

    def test_list_engines_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["--list-engines"])
        assert args.list_engines is True

    def test_engine_not_rejected_by_parser_anymore(self):
        """The parser no longer validates engine names; main() does."""
        parser = _build_parser()
        args = parser.parse_args(["--engine", "unknown"])
        assert args.engine == "unknown"

    def test_show_ra_defaults_to_false(self):
        parser = _build_parser()
        args = parser.parse_args([])
        assert args.show_ra is False

    def test_show_ra_flag_long(self):
        parser = _build_parser()
        args = parser.parse_args(["--show-ra", "ans(x) :- P(x)"])
        assert args.show_ra is True

    def test_show_ra_flag_short(self):
        parser = _build_parser()
        args = parser.parse_args(["-Q", "ans(x) :- P(x)"])
        assert args.show_ra is True

    def test_ra_verbose_and_analyze_default_to_false(self):
        args = _build_parser().parse_args([])
        assert args.ra_verbose is False
        assert args.ra_analyze is False

    def test_ra_verbose_and_analyze_flags(self):
        args = _build_parser().parse_args(
            ["--show-ra", "--ra-verbose", "--ra-analyze", "ans(x) :- P(x)"]
        )
        assert args.ra_verbose is True
        assert args.ra_analyze is True


# ---------------------------------------------------------------------------
# Engine registry
# ---------------------------------------------------------------------------


class TestEngineRegistry:
    def test_list_engine_names(self):
        names = engine_registry.list_engine_names()
        assert "neurosynth" in names
        assert "destrieux" in names

    def test_get_engine_config(self):
        cfg = engine_registry.get_engine_config("neurosynth")
        assert "python_init" in cfg
        assert cfg["requires_mni_mask"] is True
        assert "predicates" in cfg
        assert "peak_reported" in cfg["predicates"]

    def test_get_predicates(self):
        preds = engine_registry.get_predicates("destrieux")
        assert "destrieux" in preds
        assert preds["destrieux"]["arity"] == 2

    def test_unknown_engine_raises(self):
        with pytest.raises(ValueError, match="Unknown engine"):
            engine_registry.get_engine_config("nonexistent")

    @pytest.mark.parametrize(
        "name, text",
        [
            ("r.csv", "a,b\n1,x\n2,y\n"),
            ("r.TSV", "a\tb\n1\tx\n2\ty\n"),
            ("r.csv.gz", "a,b\n1,x\n2,y\n"),
            ("r.tsv.gz", "a\tb\n1\tx\n2\ty\n"),
        ],
    )
    def test_read_relation_file(self, tmp_path, name, text):
        import gzip

        path = tmp_path / name
        if name.endswith(".gz"):
            path.write_bytes(gzip.compress(text.encode()))
        else:
            path.write_text(text)
        df = engine_registry.read_relation_file(path)
        assert list(df.columns) == ["a", "b"]
        assert df.values.tolist() == [[1, "x"], [2, "y"]]

    def test_read_relation_file_parquet(self, tmp_path):
        import pandas as pd

        path = tmp_path / "r.parquet"
        pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [0.5, 1.5]}
                     ).astype({"c": "float32"}).to_parquet(path)
        df = engine_registry.read_relation_file(path)
        assert list(df.columns) == ["a", "b", "c"]
        assert df.values.tolist() == [[1, "x", 0.5], [2, "y", 1.5]]
        assert df["c"].dtype == "float32"
        # an uploaded file: the bytes, the path naming them
        df = engine_registry.read_relation_file(path, path.read_bytes())
        assert df["a"].tolist() == [1, 2]

    def test_parquet_has_no_separator_and_is_a_supported_format(self,
                                                                tmp_path):
        assert engine_registry.relation_file_separator("r.parquet") is None
        with pytest.raises(
            engine_registry.UnsupportedRelationFile,
            match=r"Supported: .*\.parquet",
        ):
            engine_registry.read_relation_file(tmp_path / "r.xlsx")

    def test_read_relation_file_expands_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "r.csv").write_text("a\n1\n")
        df = engine_registry.read_relation_file("~/r.csv")
        assert df["a"].tolist() == [1]

    def test_read_relation_file_unsupported(self, tmp_path):
        with pytest.raises(
            engine_registry.UnsupportedRelationFile,
            match="Unsupported relation file format: r.xlsx",
        ):
            engine_registry.read_relation_file(tmp_path / "r.xlsx")

    def test_phase_relations(self, tmp_path):
        from neurolang.frontend import NeurolangPDL

        (tmp_path / "r.tsv").write_text("a\tb\n1\tx\n")
        nl = NeurolangPDL()
        cfg = {"relations": {"rel": {"file": "r.tsv"}}}
        engine_registry._phase_relations(nl, cfg, "e", tmp_path, tmp_path)
        assert set(nl.symbols["rel"].value) == {(1, "x")}

    def test_phase_relations_parquet(self, tmp_path):
        import pandas as pd
        from neurolang.frontend import NeurolangPDL

        pd.DataFrame({"a": [1], "b": ["x"]}).to_parquet(tmp_path / "r.parquet")
        nl = NeurolangPDL()
        cfg = {"relations": {"rel": {"file": "r.parquet"}}}
        engine_registry._phase_relations(nl, cfg, "e", tmp_path, tmp_path)
        assert set(nl.symbols["rel"].value) == {(1, "x")}

    def test_phase_relations_unsupported(self, tmp_path):
        from neurolang.frontend import NeurolangPDL

        cfg = {"relations": {"rel": "r.txt"}}
        with pytest.raises(ValueError, match="Relation 'rel': Unsupported"):
            engine_registry._phase_relations(
                NeurolangPDL(), cfg, "e", tmp_path, tmp_path
            )

    def test_datalog_init_in_config(self):
        """Every engine of this package with python_init should have
        inline datalog_init; an engine of another package (tracts, of
        the engine tracts) brings its rules with its python_init."""
        for name in engine_registry.list_engine_names():
            cfg = engine_registry.get_engine_config(name)
            if any(
                module.startswith("neurolang_apps.")
                for module in cfg.get("python_init", [])
            ):
                code = cfg.get("datalog_init")
                assert code, (
                    f"Engine {name!r} has python_init but no datalog_init"
                )
                assert isinstance(code, str), (
                    f"datalog_init for engine {name!r} must be a string, "
                    f"got {type(code).__name__}"
                )
                assert len(code.strip()) > 0, (
                    f"datalog_init for engine {name!r} is empty"
                )

    def test_show_engines(self, capsys):
        """show_engines prints all engine names with descriptions."""
        engine_registry.show_engines()
        captured = capsys.readouterr()
        assert "neurosynth" in captured.out
        assert "destrieux" in captured.out
        assert "Available engines" in captured.out

    def test_get_engine_config_with_yaml_path(self, tmp_path):
        """get_engine_config accepts a custom YAML path."""
        custom_yaml = tmp_path / "engines.yaml"
        custom_yaml.write_text("""
engines:
  mini:
    description: "Mini test"
    builtins: []
""")
        cfg = engine_registry.get_engine_config("mini", yaml_path=custom_yaml)
        assert cfg["description"] == "Mini test"

    def test_get_predicates_with_yaml_path(self, tmp_path):
        """get_predicates works with a custom YAML file."""
        custom_yaml = tmp_path / "engines.yaml"
        custom_yaml.write_text("""
engines:
  mini:
    description: "Mini"
    builtins: []
    predicates:
      p:
        arity: 1
        columns: [x]
        description: "Test predicate"
""")
        preds = engine_registry.get_predicates("mini", yaml_path=custom_yaml)
        assert "p" in preds
        assert preds["p"]["arity"] == 1

    def test_edb_program_roundtrip(self):
        """In-memory EDB relations can be queried and formatted."""
        from neurolang.frontend import NeurolangPDL

        nl = NeurolangPDL()
        nl.add_tuple_set([(1, "a"), (2, "b"), (3, "c")], name="csv_rel")
        nl.add_tuple_set([(4, "d"), (5, "e")], name="tsv_rel")

        result = _execute_program(
            nl, "ans(x, y) :- csv_rel(x, y)"
        )
        assert result is not None
        output = _format_result(result)
        assert "a" in output
        assert "b" in output
        assert "c" in output

        # Query TSV relation
        result = _execute_program(
            nl, "ans(x, y) :- tsv_rel(x, y)"
        )
        assert result is not None
        output = _format_result(result)
        assert "d" in output
        assert "e" in output


# ---------------------------------------------------------------------------
# _format_result
# ---------------------------------------------------------------------------


class TestFormatResult:
    def test_none(self):
        assert _format_result(None) == ""

    def test_true(self):
        assert _format_result(True) == "true"

    def test_false(self):
        assert _format_result(False) == "false"

    def test_empty_unnamed_set(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            RelationalAlgebraSet,
        )

        ras = RelationalAlgebraSet()
        assert _format_result(ras) == "(empty)"

    def test_nonempty_unnamed_set(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            RelationalAlgebraSet,
        )

        ras = RelationalAlgebraSet()
        ras.add((1, "a"))
        ras.add((2, "b"))
        result = _format_result(ras)
        assert "1" in result
        assert "a" in result

    def test_named_set_preserves_columns(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            NamedRelationalAlgebraFrozenSet,
        )

        nras = NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(1, "a"), (2, "b")]
        )
        result = _format_result(nras)
        assert "x" in result
        assert "y" in result

    def test_constant_wrapping_wrapped_set(self):
        """The typical chase result: Constant[WrappedRelationalAlgebraSet]."""
        from nl_expr import expressions as ir
        from nl_core.datalog.wrapped_collections import (
            WrappedRelationalAlgebraSet,
        )
        from nl_core.utils.relational_algebra_set.pandas import (
            RelationalAlgebraSet,
        )

        inner = RelationalAlgebraSet()
        inner.add((42,))
        inner.add((99,))
        wrapped = WrappedRelationalAlgebraSet(inner)
        result = ir.Constant(wrapped)

        output = _format_result(result)
        assert "42" in output
        assert "99" in output

    def test_csv_format(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            RelationalAlgebraSet,
        )

        ras = RelationalAlgebraSet()
        ras.add((1, "a"))
        result = _format_result(ras, fmt="csv")
        assert "0,1" in result.split("\n")[0]
        assert "1,a" in result.split("\n")[1]

    def test_json_format(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            RelationalAlgebraSet,
        )

        ras = RelationalAlgebraSet()
        ras.add((1, "a"))
        result = _format_result(ras, fmt="json")
        assert '"0"' in result
        assert '"1"' in result
        assert '"a"' in result
        assert "1" in result  # numbers are unquoted in JSON

    # -- Sort tests --------------------------------------------------------

    def test_parse_sort_spec_empty(self):
        from neurolang_apps.utils.cli import _parse_sort_spec
        assert _parse_sort_spec([]) == []

    def test_parse_sort_spec_asc_default(self):
        from neurolang_apps.utils.cli import _parse_sort_spec
        assert _parse_sort_spec(["x"]) == [("x", True)]

    def test_parse_sort_spec_asc_explicit(self):
        from neurolang_apps.utils.cli import _parse_sort_spec
        assert _parse_sort_spec(["x:asc"]) == [("x", True)]

    def test_parse_sort_spec_desc(self):
        from neurolang_apps.utils.cli import _parse_sort_spec
        assert _parse_sort_spec(["x:desc"]) == [("x", False)]

    def test_parse_sort_spec_multiple(self):
        from neurolang_apps.utils.cli import _parse_sort_spec
        result = _parse_sort_spec(["a", "b:desc", "c:asc"])
        assert result == [("a", True), ("b", False), ("c", True)]

    def test_parse_sort_spec_invalid_direction(self, capsys):
        from neurolang_apps.utils.cli import _parse_sort_spec
        result = _parse_sort_spec(["x:sideways"])
        assert result == [("x", True)]
        captured = capsys.readouterr()
        assert "Warning" in captured.err

    def test_sort_named_set_ascending(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            NamedRelationalAlgebraFrozenSet,
        )
        nras = NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(2, "b"), (1, "a"), (3, "c")]
        )
        result = _format_result(nras, sort_by=[("x", True)])
        lines = result.strip().split("\n")
        assert len(lines) == 4
        # First data row should be (1, a) since x is sorted ascending
        assert "1" in lines[1] and "a" in lines[1]

    def test_sort_named_set_descending(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            NamedRelationalAlgebraFrozenSet,
        )
        nras = NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(1, "a"), (2, "b"), (3, "c")]
        )
        result = _format_result(nras, sort_by=[("x", False)])
        lines = result.strip().split("\n")
        assert len(lines) == 4
        # First data row should be (3, c) since x is sorted descending
        assert "3" in lines[1] and "c" in lines[1]

    def test_sort_named_set_two_keys(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            NamedRelationalAlgebraFrozenSet,
        )
        nras = NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"),
            iterable=[(1, "b"), (2, "a"), (1, "a")],
        )
        result = _format_result(
            nras, sort_by=[("x", True), ("y", True)]
        )
        lines = result.strip().split("\n")
        # Should be: (1,a), (1,b), (2,a)
        assert "1" in lines[1] and "a" in lines[1]
        assert "1" in lines[2] and "b" in lines[2]
        assert "2" in lines[3] and "a" in lines[3]

    def test_sort_unknown_column(self, capsys):
        from nl_core.utils.relational_algebra_set.pandas import (
            NamedRelationalAlgebraFrozenSet,
        )
        nras = NamedRelationalAlgebraFrozenSet(
            columns=("x",), iterable=[(2,), (1,)]
        )
        result = _format_result(nras, sort_by=[("nonexistent", True)])
        captured = capsys.readouterr()
        assert "Warning" in captured.err
        # Should still produce output, unsorted
        assert "x" in result

    def test_sort_with_csv_format(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            NamedRelationalAlgebraFrozenSet,
        )
        nras = NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(2, "b"), (1, "a")]
        )
        result = _format_result(
            nras, fmt="csv", sort_by=[("x", True)]
        )
        lines = result.strip().split("\n")
        assert lines[0] == "x,y"
        assert lines[1] == "1,a"
        assert lines[2] == "2,b"

    def test_sort_with_json_format(self):
        from nl_core.utils.relational_algebra_set.pandas import (
            NamedRelationalAlgebraFrozenSet,
        )
        nras = NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(2, "b"), (1, "a")]
        )
        result = _format_result(
            nras, fmt="json", sort_by=[("x", True)]
        )
        import json
        data = json.loads(result)
        assert data[0]["x"] == 1
        assert data[1]["x"] == 2


# ---------------------------------------------------------------------------
# _execute_program
# ---------------------------------------------------------------------------


class TestExecuteProgram:

    """Integration tests with a real NeurolangPDL engine and tiny data."""

    @pytest.fixture
    def nl(self):
        """Return a fresh NeurolangPDL with a small EDB loaded."""
        from neurolang.frontend import NeurolangPDL

        nl = NeurolangPDL()
        nl.add_tuple_set([(1, "a"), (2, "b"), (3, "c")], name="R")
        nl.add_tuple_set([(1, 10.0), (2, 20.0), (3, 30.0)], name="S")
        return nl

    def test_no_query(self, nl):
        # A fact-only program has no Query expression → returns None
        result = _execute_program(nl, "T(x) :- R(x, y)")
        assert result is None

    def test_simple_edb_query(self, nl):
        result = _execute_program(nl, "ans(x) :- R(x, y)")
        assert result is not None
        assert result.columns == ("x",)

    def test_query_with_conjunction(self, nl):
        result = _execute_program(
            nl, "ans(x, z) :- R(x, y) & S(x, z)"
        )
        assert result is not None
        assert result.columns == ("x", "z")

    def test_query_with_comparison(self, nl):
        result = _execute_program(
            nl, "ans(x) :- S(x, z) & (z > 15.0)"
        )
        assert result is not None
        assert result.columns == ("x",)

    def test_query_projection(self, nl):
        """Project only one of the variables."""
        result = _execute_program(
            nl, "ans(y) :- R(x, y) & S(x, z) & (z > 10.0)"
        )
        assert result is not None
        assert result.columns == ("y",)

    def test_query_no_matching_results(self, nl):
        result = _execute_program(nl, "ans(x) :- R(x, y) & (x > 100)")
        assert result is not None
        assert len(result) == 0

    def test_multiple_queries_raises(self, nl):
        with pytest.raises(NeuroLangException, match="more than one query"):
            _execute_program(nl, "ans(x) :- R(x, y)\nans(z) :- S(z, w)")

    def test_named_queries_give_a_result_each(self, nl):
        result = _execute_program(
            nl, "ans[x_of_r](x) :- R(x, y)\nans[z_of_s](z) :- S(z, w)"
        )
        assert list(result) == ["x_of_r", "z_of_s"]
        assert result["x_of_r"].columns == ("x",)
        assert result["z_of_s"].columns == ("z",)

    def test_result_column_names_preserved(self, nl):
        """column_names match the Datalog variable names in the query."""
        result = _execute_program(
            nl, "ans(the_x, the_y) :- R(the_x, the_y)"
        )
        assert result.columns == ("the_x", "the_y")

    def test_table_format_output_has_column_names(self, nl):
        """Full roundtrip: execute → format with column names."""
        result = _execute_program(
            nl, "ans(val) :- R(x, y) & S(x, val)"
        )
        output = _format_result(result)
        assert "val" in output
        assert "10.0" in output
        assert "20.0" in output
        assert "30.0" in output

    def test_csv_output_has_header(self, nl):
        result = _execute_program(nl, "ans(v) :- R(x, y) & S(x, v)")
        output = _format_result(result, fmt="csv")
        lines = output.strip().split("\n")
        assert lines[0] == "v"


# ---------------------------------------------------------------------------
# _execute_program — PROB queries
# ---------------------------------------------------------------------------


class TestExecuteProgramProb:

    """Tests for PROB queries through _execute_program."""

    @pytest.fixture
    def nl(self):
        from neurolang.frontend import NeurolangPDL

        nl = NeurolangPDL()
        nl.add_tuple_set([(1, "a"), (2, "a")], name="edb1")
        nl.add_uniform_probabilistic_choice_over_set(
            [("a",), ("b",)], name="pc1"
        )
        return nl

    def test_prob_query_returns_named_set(self, nl):
        result = _execute_program(
            nl,
            "derived(x, p) :- PROB[ edb1(x, s) // pc1(s) ] = p.\n"
            "ans(x, p) :- derived(x, p).",
        )
        assert result is not None
        assert hasattr(result, "columns")
        assert result.columns == ("x", "p")

    def test_prob_query_values(self, nl):
        result = _execute_program(
            nl,
            "derived(x, p) :- PROB[ edb1(x, s) // pc1(s) ] = p.\n"
            "ans(x, p) :- derived(x, p).",
        )
        rows = sorted(iter(result))
        assert len(rows) == 2
        assert rows[0] == (1, 0.5)
        assert rows[1] == (2, 0.5)

    def test_prob_query_format_table(self, nl):
        result = _execute_program(
            nl,
            "derived(x, p) :- PROB[ edb1(x, s) // pc1(s) ] = p.\n"
            "ans(x, p) :- derived(x, p).",
        )
        output = _format_result(result)
        assert "x" in output
        assert "p" in output
        assert "0.5" in output

    def test_prob_query_format_csv(self, nl):
        result = _execute_program(
            nl,
            "derived(x, p) :- PROB[ edb1(x, s) // pc1(s) ] = p.\n"
            "ans(x, p) :- derived(x, p).",
        )
        output = _format_result(result, fmt="csv")
        lines = output.strip().split("\n")
        assert lines[0] == "x,p"
        assert "1,0.5" in lines[1:]

    def test_prob_rule_without_query_returns_none(self, nl):
        """PROB rule with no query returns None."""
        result = _execute_program(
            nl, "derived(x, p) :- PROB[ edb1(x, s) // pc1(s) ] = p."
        )
        assert result is None

    def test_marg_conjunction(self, nl):
        """MARG with multi-formula conjunction branch."""
        result = _execute_program(
            nl,
            "derived(x, p) :- MARG[ edb1(x, s) & pc1(s) ] = p.\n"
            "ans(x, p) :- derived(x, p).",
        )
        assert result is not None
        rows = sorted(iter(result))
        assert len(rows) == 2
        assert rows[0] == (1, 0.5)
        assert rows[1] == (2, 0.5)

    def test_prob_conjunction(self, nl):
        """PROB with multi-formula conjunction branch."""
        result = _execute_program(
            nl,
            "derived(x, s, p) :- PROB[ edb1(x, s) & pc1(s) ] = p.\n"
            "ans(x, s, p) :- derived(x, s, p).",
        )
        assert result is not None
        rows = sorted(iter(result))
        assert len(rows) == 2
        assert rows[0] == (1, "a", 0.5)
        assert rows[1] == (2, "a", 0.5)

    def test_prob_without_conditional_regular_body(self, nl):
        """PROB single predicate with outside_connect filtering (plus body atoms)."""
        result = _execute_program(
            nl,
            "derived(x, p) :- edb1(x, s) & PROB[ pc1(s) ] = p.\n"
            "ans(x, p) :- derived(x, p).",
        )
        assert result is not None
        rows = sorted(iter(result))
        assert len(rows) == 2
        assert rows[0] == (1, 0.5)
        assert rows[1] == (2, 0.5)

    def test_prob_non_ans_head(self, nl):
        """PROB desugaring with non-ans rule head (line 552 in _build_prob_rule)."""
        result = _execute_program(
            nl,
            "p(x, prob) :- PROB[ edb1(x, s) // pc1(s) ] = prob.\n"
            "ans(x, prob) :- p(x, prob).",
        )
        assert result is not None
        rows = sorted(iter(result))
        assert len(rows) == 2
        assert rows[0] == (1, 0.5)
        assert rows[1] == (2, 0.5)


# ---------------------------------------------------------------------------
# _classify_prob_predicate — Negation and ExistentialPredicate branches
# ---------------------------------------------------------------------------


class TestClassifyProbPredicateBranches:

    """Tests for _classify_prob_predicate branches inside PROB/MARG."""

    @pytest.fixture
    def nl(self):
        from neurolang.frontend import NeurolangPDL
        nl = NeurolangPDL()
        nl.add_tuple_set([(1, "a")], name="r1")
        nl.add_tuple_set([(1, "a", True)], name="r_bool")
        nl.add_uniform_probabilistic_choice_over_set([("a",), ("b",)], name="pc1")
        return nl

    def test_prob_existential(self, nl):
        """ExistentialPredicate inside PROB — hits ExistentialPredicate branch."""
        result = _execute_program(
            nl,
            "derived(x, p) :- PROB[ exists(s st r1(x, s)) ] = p.\n"
            "ans(x, p) :- derived(x, p).",
        )
        assert result is not None
        rows = sorted(iter(result))
        assert len(rows) == 1
        assert rows[0] == (1, 1.0)


# ---------------------------------------------------------------------------
# Miscellaneous grammar construct tests
# ---------------------------------------------------------------------------


class TestMiscGrammar:

    """Tests for parser transformer methods not yet covered."""

    @pytest.fixture
    def nl(self):
        from neurolang.frontend import NeurolangPDL
        nl = NeurolangPDL()
        nl.add_tuple_set([(1, "a")], name="R")
        nl.add_tuple_set([(True,)], name="Rbool")
        return nl

    def test_negation_body(self, nl):
        """Negation in a rule body (~R(x, y))."""
        result = _execute_program(
            nl,
            "ans(x) :- R(x, y) & ~(x == 2).",
        )
        assert result is not None


# ---------------------------------------------------------------------------
# --show-rewritten flag
# ---------------------------------------------------------------------------


class TestShowRewrittenFlag:
    def test_show_rewritten_defaults_to_false(self):
        parser = _build_parser()
        args = parser.parse_args([])
        assert args.show_rewritten is False

    def test_show_rewritten_flag_long(self):
        parser = _build_parser()
        args = parser.parse_args(
            ["--show-rewritten", "ans(x) :- R(x)"]
        )
        assert args.show_rewritten is True

    def test_show_rewritten_flag_short(self):
        parser = _build_parser()
        args = parser.parse_args(
            ["-R", "ans(x) :- R(x)"]
        )
        assert args.show_rewritten is True

    def test_show_rewritten_prints_for_datalog(self, capsys):
        from neurolang.frontend import NeurolangDL
        from nl_expr import expressions as ir
        from nl_core import datalog
        from nl_expr import logic

        nl = NeurolangDL()
        nl.add_tuple_set([('a', 'b'), ('b', 'c'), ('c', 'd')], name='par')

        S_ = ir.Symbol
        x, y, z = S_('x'), S_('y'), S_('z')
        anc = S_('anc')
        par = S_('par')

        nl.program_ir.walk(datalog.Implication(anc(x, y), par(x, y)))
        nl.program_ir.walk(datalog.Implication(
            anc(x, y), logic.Conjunction((anc(x, z), par(z, y)))
        ))

        result = nl.execute_datalog_program(
            "ans(x) :- anc('a', x).", show_rewritten=True
        )
        captured = capsys.readouterr()
        assert "rewritten program" in captured.out
        assert "magic" in captured.out
        assert result is not None

    def test_show_rewritten_no_output_when_false(self, capsys):
        from neurolang.frontend import NeurolangDL
        from nl_expr import expressions as ir
        from nl_core import datalog
        from nl_expr import logic

        nl = NeurolangDL()
        nl.add_tuple_set([('a', 'b'), ('b', 'c'), ('c', 'd')], name='par')

        S_ = ir.Symbol
        x, y, z = S_('x'), S_('y'), S_('z')
        anc = S_('anc')
        par = S_('par')

        nl.program_ir.walk(datalog.Implication(anc(x, y), par(x, y)))
        nl.program_ir.walk(datalog.Implication(
            anc(x, y), logic.Conjunction((anc(x, z), par(z, y)))
        ))

        nl.execute_datalog_program(
            "ans(x) :- anc('a', x).", show_rewritten=False
        )
        captured = capsys.readouterr()
        assert "rewritten program" not in captured.out

    def test_show_rewritten_builds_engine_and_prints(self, monkeypatch, capsys):
        """--show-rewritten builds the requested engine and prints without solving."""
        from neurolang.frontend import NeurolangPDL
        from neurolang_apps.utils.cli import main

        nl = NeurolangPDL()
        nl.add_tuple_set([("alice",), ("bob",)], name="person")
        nl.add_tuple_set([("alice",)], name="plays")

        build_engine_calls = []

        def fake_build_engine(name, data_dir, resolution=None, use_cache=True):
            build_engine_calls.append((name, str(data_dir), resolution))
            return nl

        monkeypatch.setattr(
            engine_registry, "build_engine", fake_build_engine
        )

        main([
            "--engine", "neurosynth",
            "--show-rewritten",
            "ans(x) :- person(x), plays(x)",
        ])

        captured = capsys.readouterr()
        assert build_engine_calls == [
            ("neurosynth", "neurolang_data", None),
        ]
        assert "rewritten program" in captured.out
        assert "Query completed" not in captured.err

    @pytest.mark.parametrize("flags, use_cache", [
        ([], True), (["--no-engine-cache"], False),
    ])
    def test_engine_cache_flag(self, monkeypatch, capsys, flags, use_cache):
        """--no-engine-cache builds the engine without its kept tables."""
        from neurolang.frontend import NeurolangPDL
        from neurolang_apps.utils.cli import main

        nl = NeurolangPDL()
        nl.add_tuple_set([(1,)], name="R")
        calls = []

        def fake_build_engine(name, data_dir, resolution=None, use_cache=True):
            calls.append(use_cache)
            return nl

        monkeypatch.setattr(engine_registry, "build_engine", fake_build_engine)
        main(["--engine", "neurosynth", *flags, "ans(x) :- R(x)."])
        assert calls == [use_cache]

    def test_show_rewritten_datalog_builds_engine(self, monkeypatch, capsys):
        """--show-rewritten for classical Datalog also builds the engine."""
        from neurolang.frontend import NeurolangPDL
        from neurolang_apps.utils.cli import main

        nl = NeurolangPDL()
        nl.add_tuple_set([(1, "a"), (2, "b")], name="R")

        build_engine_calls = []

        def fake_build_engine(name, data_dir, resolution=None, use_cache=True):
            build_engine_calls.append((name, str(data_dir), resolution))
            return nl

        monkeypatch.setattr(
            engine_registry, "build_engine", fake_build_engine
        )

        main([
            "--engine", "neurosynth",
            "--show-rewritten",
            "ans(x) :- R(x, y).",
        ])

        captured = capsys.readouterr()
        assert build_engine_calls == [
            ("neurosynth", "neurolang_data", None),
        ]
        assert "rewritten program" in captured.out
        assert "Query completed" not in captured.err


# ---------------------------------------------------------------------------
# --show-ra flag
# ---------------------------------------------------------------------------


class TestShowRAFlag:

    @staticmethod
    def _use_engine(monkeypatch, nl):
        """Make the CLI use ``nl`` as the engine it builds."""
        def fake_build_engine(name, data_dir, resolution=None, use_cache=True):
            return nl

        monkeypatch.setattr(
            engine_registry, "build_engine", fake_build_engine
        )

    @pytest.fixture
    def engine_with_p(self, monkeypatch):
        """Make the CLI build an engine holding the relation ``P``."""
        from neurolang.frontend import NeurolangPDL

        nl = NeurolangPDL()
        nl.add_tuple_set([(1,), (2,)], name="P")
        self._use_engine(monkeypatch, nl)
        return nl

    def test_show_ra_dry_run_no_query_completed(self, engine_with_p, capsys):
        """
        Check that --show-ra prints the RA plan without running the query.

        --show-ra builds the engine, prints the RA plan, and exits
        without printing 'Query completed'.
        """
        main(["--show-ra", "ans(x) :- P(x)"])

        captured = capsys.readouterr()
        assert "── deterministic stratum ──" in captured.out
        assert "Query completed" not in captured.err

    def test_show_ra_does_not_print_rewritten_program(
        self, engine_with_p, capsys
    ):
        """Check that --show-ra alone prints no rewritten program."""
        main(["--show-ra", "ans(x) :- P(x)"])
        out = capsys.readouterr().out
        assert "── deterministic stratum ──" in out
        assert "rewritten program" not in out

    def test_show_ra_with_show_rewritten_prints_both(
        self, engine_with_p, capsys
    ):
        """Check that --show-ra --show-rewritten prints program and plans."""
        main(["--show-ra", "--show-rewritten", "ans(x) :- P(x)"])
        out = capsys.readouterr().out
        assert "── rewritten program ──" in out
        assert "── deterministic stratum ──" in out
        assert out.index("rewritten program") < out.index("deterministic")

    def test_ra_verbose_prints_full_plans(self, engine_with_p, capsys):
        main(["--show-ra", "ans(x) :- P(x)"])
        assert "P(x) ‹2 rows›" in capsys.readouterr().out
        main(["--show-ra", "--ra-verbose", "ans(x) :- P(x)"])
        out = capsys.readouterr().out
        assert "ρ[x]\n└─ π[#0]\n   └─ P ‹2 rows›" in out

    def test_ra_analyze_counts_rows(self, engine_with_p, capsys):
        main(["--show-ra", "--ra-analyze", "ans(x) :- P(x), (x > 1)"])
        out = capsys.readouterr().out
        assert "σ[x > 1] ‹1 row›" in out

    @pytest.mark.parametrize("flag", ["--ra-verbose", "--ra-analyze"])
    def test_ra_flags_require_show_ra(self, flag, engine_with_p, capsys):
        """Check that --ra-verbose and --ra-analyze need --show-ra."""
        with pytest.raises(SystemExit) as exc_info:
            main([flag, "ans(x) :- P(x)"])
        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert f"{flag} requires --show-ra" in captured.err
        assert "── deterministic stratum ──" not in captured.out

    @pytest.mark.parametrize(
        "flags,options",
        [
            ([], ShowRAOptions()),
            (["--ra-verbose"], ShowRAOptions(collapse=False)),
            (["--ra-analyze"], ShowRAOptions(analyze=True)),
            (
                ["--ra-verbose", "--ra-analyze"],
                ShowRAOptions(collapse=False, analyze=True),
            ),
        ],
    )
    def test_show_ra_flags_build_options(
        self, flags, options, engine_with_p, monkeypatch
    ):
        """Check that the CLI passes the ShowRAOptions of its flags."""
        calls = []

        def fake_execute_program(nl, program, **kwargs):
            calls.append(kwargs)

        monkeypatch.setattr(
            "neurolang_apps.utils.cli._execute_program", fake_execute_program
        )
        main(["--show-ra"] + flags + ["ans(x) :- P(x)"])
        assert calls[0]["show_ra"] == options

    def test_show_ra_neurosynth_prob_query(self, monkeypatch, capsys):
        """
        Check --show-ra on the Neurosynth conditional MARG query.

        --show-ra with the original Neurosynth conditional MARG
        query crashes with IndexError at
        relational_algebra_provenance.py:423 before the fix.
        """
        nl = build_neurosynth_like_engine()
        # datalog_init rules from engines.yaml for the neurosynth engine
        nl.execute_datalog_program(
            "study_with_peaks(S) :- peak_reported(I, J, K, S)."
        )
        nl.execute_datalog_program("schaefer_label(l) :- schaefer(l, r).")
        nl.execute_datalog_program(
            "labels(l, i, j, k) :- voxel(i, j, k), schaefer(l, r)."
        )
        nl.execute_datalog_program(
            "mentions(s, t) :- term_in_study_tfidf(s, t, v), (v > 0.03)."
        )
        nl.execute_datalog_program(
            "reports(s, i, j, k) :- peak_reported(i, j, k, s)."
        )

        self._use_engine(monkeypatch, nl)

        # Before the fix this raises IndexError; after the fix it prints the
        # RA plan and exits cleanly.
        main(["--show-ra", FORWARD_INFERENCE])
        captured = capsys.readouterr()
        assert "── probabilistic stratum ──" in captured.out


class TestFormatIR:
    def test_symbol_non_fresh(self):
        printer = DatalogPrettyPrinter()
        x = Symbol("x")
        assert printer.walk(x) == "x"

    def test_symbol_fresh_renamed(self):
        printer = DatalogPrettyPrinter()
        f0 = Symbol.fresh()
        f1 = Symbol.fresh()
        result = printer.walk((f0, f1))
        assert "s\u2080" in result
        assert "s\u2081" in result

    def test_constant_string(self):
        printer = DatalogPrettyPrinter()
        c = Constant("emotion")
        result = printer.walk(c)
        assert "'emotion'" in result

    def test_function_application(self):
        printer = DatalogPrettyPrinter()
        voxel = Symbol("voxel")
        x, y, z = Symbol("x"), Symbol("y"), Symbol("z")
        app = voxel(x, y, z)
        result = printer.walk(app)
        assert result == "voxel(x, y, z)"

    def test_conjunction_inline(self):
        printer = DatalogPrettyPrinter()
        a, b = Symbol("a"), Symbol("b")
        p = Symbol("p")
        q = Symbol("q")
        conj = Conjunction((p(a), q(b)))
        result = printer.walk(conj)
        assert "p(a) \u2227 q(b)" == result

    def test_existential_predicate(self):
        printer = DatalogPrettyPrinter()
        s = Symbol.fresh()
        study = Symbol("study")(s)
        body = Conjunction((study,))
        ex = ExistentialPredicate(s, body)
        result = printer.walk(ex)
        assert result.startswith("\u2203s\u2080")
        assert "study(s\u2080)" in result

    def test_query_body_breaks_conjunction_into_lines(self):
        parsed = parser("ans(x, y, z) :- voxel(x, y, z), study(s)")
        printer = DatalogPrettyPrinter()
        result = printer.walk(parsed.formulas[0])
        lines = result.split("\n")
        assert ":-" in lines[0]
        assert "voxel(x, y, z)" in lines[1].strip()

    def test_anonymous_variables_are_fresh_vars(self):
        parsed = parser(
            "ans(i, j, k) :- voxel(i, j, k), reported(_, i, j, k)"
        )
        printer = DatalogPrettyPrinter()
        result = printer.walk(parsed.formulas[0])
        assert "s\u2080" in result
        assert "voxel" in result
        assert "reported" in result


# ---------------------------------------------------------------------------
# Aggregations in the head of the query
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "aggregate, rows",
    [
        ("count", [["a", 2], ["b", 1]]),
        ("sum", [["a", 3], ["b", 5]]),
        ("max", [["a", 2], ["b", 5]]),
    ],
)
def test_query_with_aggregation_in_head(aggregate, rows, monkeypatch, capsys):
    from neurolang.frontend import NeurolangPDL

    nl = NeurolangPDL()
    nl.add_tuple_set([(1, "a"), (2, "a"), (5, "b")], name="hits")
    monkeypatch.setattr(
        engine_registry, "build_engine", lambda *args, **kwargs: nl
    )
    main([
        "--format", "json", "--sort", "t",
        f"ans(t, {aggregate}(s)) :- hits(s, t)",
    ])
    out = json.loads(capsys.readouterr().out)
    assert [[r["t"], r[aggregate]] for r in out] == rows


# ---------------------------------------------------------------------------
# Error reporting
# ---------------------------------------------------------------------------


class TestImportFromFile:
    """``.import`` in a program run with ``--file``."""

    @staticmethod
    def _engine(monkeypatch):
        from neurolang.frontend import NeurolangPDL

        nl = NeurolangPDL()
        monkeypatch.setattr(
            engine_registry, "build_engine", lambda *args, **kwargs: nl
        )
        return nl

    def test_modules_are_relative_to_the_file(
        self, monkeypatch, capsys, tmp_path
    ):
        from neurolang_apps.utils.cli import main

        self._engine(monkeypatch)
        (tmp_path / "lib").mkdir()
        (tmp_path / "lib" / "sides.dl").write_text(
            'side("left")\nside("right")\n'
        )
        main_dl = tmp_path / "main.dl"
        main_dl.write_text('.import("lib/sides.dl")\nans(x) :- side(x)\n')
        main(["--format", "csv", "--file", str(main_dl)])
        out = capsys.readouterr().out
        assert "left" in out and "right" in out

    def test_an_error_in_a_module_names_it(
        self, monkeypatch, capsys, tmp_path
    ):
        from neurolang_apps.utils.cli import main

        self._engine(monkeypatch)
        (tmp_path / "bad.dl").write_text("r(1)\nq(x) :- r(x\n")
        main_dl = tmp_path / "main.dl"
        main_dl.write_text('.import("bad.dl")\nans(x) :- q(x)\n')
        with pytest.raises(SystemExit):
            main(["--file", str(main_dl)])
        err = capsys.readouterr().err
        assert f"{tmp_path.resolve() / 'bad.dl'}, line 2" in err


class TestErrorReporting:
    """Errors are reported as formatted messages with exit status 1."""

    @pytest.fixture(autouse=True)
    def engine(self, monkeypatch):
        from neurolang.frontend import NeurolangPDL

        nl = NeurolangPDL()
        nl.add_tuple_set([("a",), ("b",)], name="item")
        nl.add_tuple_set([("a",)], name="plays")
        monkeypatch.setattr(
            engine_registry, "build_engine", lambda *args, **kwargs: nl
        )
        monkeypatch.delenv("NEUROLANG_DEBUG", raising=False)
        return nl

    @staticmethod
    def run_failing(capsys, *argv):
        with pytest.raises(SystemExit) as exc_info:
            main(list(argv))
        assert exc_info.value.code == 1
        return capsys.readouterr().err

    def test_datalog_parse_error(self, capsys):
        err = self.run_failing(capsys, "ans(x) <- item(x)")
        assert err.startswith("Datalog parse error — unexpected token")
        assert "Did you mean ':-' (or '←') instead of '<-'?" in err
        assert "Traceback" not in err

    def test_trailing_dot_is_valid(self, capsys):
        main(["ans(x) :- item(x)."])
        captured = capsys.readouterr()
        assert "a" in captured.out
        assert "error" not in captured.err.lower()

    def test_multiline_program_with_leading_blank_lines(self, capsys):
        program = (
            "\n\nA(x) :- item(x)\nB(x) :- A(x)\n"
            "ans(x) :- B(x), not plays(x)"
        )
        err = self.run_failing(capsys, program)
        lines = err.splitlines()
        error_line = lines.index("    5 | ans(x) :- B(x), not plays(x)")
        assert lines[error_line + 1] == "      |" + " " * 17 + "^~~~"
        assert "Location: line 5, column 17" in err
        assert "Use '~' for negation" in err

    def test_did_you_mean_uses_engine_symbols(self, capsys):
        err = self.run_failing(capsys, "A(x) :- itme(x)\nans(x) :- A(x)")
        assert err.startswith("Undefined symbol")
        assert "Did you mean: item" in err

    def test_arity_mismatch(self, capsys):
        err = self.run_failing(capsys, "ans(x) :- item(x, y)")
        assert err.startswith("Arity mismatch")

    def test_show_rewritten_reports_errors(self, capsys):
        err = self.run_failing(capsys, "--show-rewritten", "ans(x) <- item(x)")
        assert err.startswith("Datalog parse error")

    def test_debug_flag_prints_traceback(self, capsys):
        err = self.run_failing(capsys, "--debug", "ans(x) <- item(x)")
        assert err.startswith("Traceback (most recent call last)")
        assert "Datalog parse error" in err

    def test_debug_environment_variable(self, capsys, monkeypatch):
        monkeypatch.setenv("NEUROLANG_DEBUG", "1")
        err = self.run_failing(capsys, "ans(x) <- item(x)")
        assert err.startswith("Traceback (most recent call last)")

    def test_internal_error_suggests_debug(self, capsys, monkeypatch):
        def broken(*args, **kwargs):
            raise ValueError("boom")

        monkeypatch.setattr("neurolang_apps.utils.cli._execute_program", broken)
        err = self.run_failing(capsys, "ans(x) :- item(x)")
        assert err.startswith("Internal error — ValueError: boom")
        assert "--debug" in err
        assert "raised in test_cli.py:" in err
        assert "in broken: ValueError: boom" in err

    def test_internal_error_names_its_cause(self, capsys, monkeypatch):
        def broken(*args, **kwargs):
            try:
                raise KeyError("inner")
            except KeyError as error:
                raise RuntimeError("outer") from error

        monkeypatch.setattr("neurolang_apps.utils.cli._execute_program", broken)
        err = self.run_failing(capsys, "ans(x) :- item(x)")
        assert "caused by test_cli.py:" in err
        assert "KeyError: 'inner'" in err


# ---------------------------------------------------------------------------
# Result helpers shared with the interactive REPL
# ---------------------------------------------------------------------------


class TestResultToDataFrame:

    def test_wrapped_constant(self):
        from nl_expr import expressions as ir
        from nl_core.datalog import WrappedRelationalAlgebraSet
        from neurolang_apps.utils.cli import result_to_dataframe
        from nl_core.utils.relational_algebra_set.pandas import (
            RelationalAlgebraSet,
        )

        inner = RelationalAlgebraSet([(42,)])
        df = result_to_dataframe(ir.Constant(WrappedRelationalAlgebraSet(inner)))
        assert df.iloc[0, 0] == 42

    def test_named_set(self):
        from neurolang_apps.utils.cli import result_to_dataframe
        from nl_core.utils.relational_algebra_set.pandas import (
            NamedRelationalAlgebraFrozenSet,
        )

        nras = NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(1, "a")]
        )
        df = result_to_dataframe(nras)
        assert list(df.columns) == ["x", "y"]

    def test_sort_dataframe_warns_on_unknown_column(self, capsys):
        from neurolang_apps.utils.cli import sort_dataframe

        import pandas as pd

        df = pd.DataFrame({"x": [1, 3, 2]})
        out = sort_dataframe(df, [("y", True), ("x", False)])
        assert list(out["x"]) == [3, 2, 1]
        assert "sort column 'y' not found" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["prompt_toolkit", "rich"])
def test_interactive_without_tui_dependencies(missing, monkeypatch, capsys):
    """Check that -i without the tui extra exits with an install hint."""
    import sys

    import neurolang_apps.utils

    monkeypatch.setitem(sys.modules, missing, None)
    for name in list(sys.modules):
        if name.startswith(("neurolang_apps.utils.tui", "neurolang.utils.tui")):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.delattr(neurolang_apps.utils, "tui", raising=False)

    def fail_build(*args, **kwargs):
        raise AssertionError("the engine must not be built")

    monkeypatch.setattr(engine_registry, "build_engine", fail_build)
    with pytest.raises(SystemExit) as exc_info:
        main(["-i"])
    assert exc_info.value.code == 1
    assert 'pip install "neurolang[tui]"' in capsys.readouterr().err


class TestResultToDataFrameUsesBackendFrame:

    def test_named_set_not_iterated(self, monkeypatch):
        from neurolang_apps.utils.cli import result_to_dataframe
        from nl_core.utils.relational_algebra_set.pandas import (
            NamedRelationalAlgebraFrozenSet,
        )

        nras = NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(1, "a"), (2, "b")]
        )

        def no_iteration(self):
            raise AssertionError("rows must not be iterated")

        monkeypatch.setattr(
            NamedRelationalAlgebraFrozenSet, "__iter__", no_iteration
        )
        df = result_to_dataframe(nras)
        assert list(df.columns) == ["x", "y"]
        assert len(df) == 2

    def test_polars_empty_named_set_keeps_columns(self):
        pytest.importorskip("polars")
        from neurolang_apps.utils.cli import result_to_dataframe
        from nl_core.utils.relational_algebra_set.polars import (
            NamedRelationalAlgebraFrozenSet,
        )

        empty = NamedRelationalAlgebraFrozenSet(columns=("x", "y"))
        df = result_to_dataframe(empty)
        assert list(df.columns) == ["x", "y"]
        assert df.empty
        full = NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(1, "a")]
        )
        assert result_to_dataframe(full).values.tolist() == [[1, "a"]]


@pytest.mark.parametrize(
    "column, generated",
    [
        (0, True), ("c0", True), ("c12", True), ("fresh_00000001", True),
        ("3", True), ("count", False), ("cs", False), ("c", False),
    ],
)
def test_generated_columns(column, generated):
    """Check only positions and fresh names count as generated."""
    from neurolang_apps.utils.cli import _is_generated_column

    assert _is_generated_column(column) is generated


class PredicateArityError(NeuroLangException):
    """Stand-in of the frontend's error on a predicate's arity."""

    def __init__(self, predicate, arity, used):
        super().__init__(f"{predicate} has {arity} columns, not {used}")
        self.predicate = predicate
        self.arity = arity
        self.used = used


_VOXEL_NOTE = (
    "note: voxel is voxel(i, j, k), a 3-column entity: write voxel(i, j, k)"
)
_REPORTS_NOTE = (
    "note: reports relates study(study_id) to voxel(i, j, k): "
    "write reports(study_id, i, j, k)"
)


class TestSortHints:
    """Check the notes on the entities of several columns."""

    @pytest.mark.parametrize(
        "exc, program, notes",
        [
            (
                PredicateArityError(Symbol("voxel"), 3, 1),
                "ans(i) :- voxel(i)", [_VOXEL_NOTE],
            ),
            (
                PredicateArityError("reports", 4, 2),
                "ans(s) :- reports(s, i)", [_REPORTS_NOTE],
            ),
            (
                ValueError("Relations must have the same arity"),
                "ans(s) :- reports(s, i), voxel(i)",
                [_REPORTS_NOTE, _VOXEL_NOTE],
            ),
            (
                SymbolNotFoundError("Symbol not found voxels"),
                "ans(i) :- voxels(i, j, k)", [_VOXEL_NOTE],
            ),
            (
                SymbolNotFoundError("Symbol not found pain"),
                "ans(i) :- pain(i)", [],
            ),
            (
                ValueError("Relations must have the same arity"),
                "ans(s) :- mentions(s, 'pain')", [],
            ),
            (ValueError("bad value"), "ans(i) :- voxel(i)", []),
        ],
    )
    def test_notes(self, exc, program, notes):
        from neurolang_apps.utils.sort_hints import sort_notes

        assert sort_notes(exc, program, "neurosynth") == notes

    def test_datalog_notes_of_the_arity_error_of_the_chase(self):
        """The error of a Datalog rule names the predicate it is about."""
        from nl_core.datalog.range_restriction import check_predicate_arity
        from neurolang_apps.utils.sort_hints import sort_notes

        with pytest.raises(NeuroLangException) as error:
            check_predicate_arity("reports", 4, 2)
        notes = sort_notes(
            error.value, "ans(s) :- reports(s, i), voxel(i, j, k)",
            "neurosynth",
        )
        assert notes == [_REPORTS_NOTE]

    def test_no_notes_without_engine(self):
        from neurolang_apps.utils.sort_hints import sort_notes

        exc = PredicateArityError("voxel", 3, 1)
        assert sort_notes(exc, "ans(i) :- voxel(i)", "") == []

    def test_report_error_adds_the_notes(self):
        import io

        from neurolang_apps.utils.cli import report_error

        stream = io.StringIO()
        report_error(
            ValueError("Relations must have the same arity"),
            "ans(s) :- reports(s, i)",
            debug=False, file=stream, engine_name="neurosynth",
        )
        assert _REPORTS_NOTE in stream.getvalue()


class TestListDocumentedPredicates:
    """--list-predicates lists the predicates a program documents."""

    PROGRAM = (
        "%% uncinate(x: streamline, h)\n"
        "%% The uncinate fasciculus.\n"
        "%% Second line.\n"
        "uncinate(x, h) :- tract(x, h)\n"
        "ans(x) :- uncinate(x, 'left')\n"
    )

    def test_program_file(self, tmp_path, capsys, monkeypatch):
        from neurolang_apps.utils import cli

        monkeypatch.setattr(
            cli, "_list_predicates",
            lambda engine, program="": print(f"engine={engine}\n{program}"),
        )
        path = tmp_path / "q.dl"
        path.write_text(self.PROGRAM)
        cli.main(["--list-predicates", "-e", "neurosynth", "-f", str(path)])
        assert capsys.readouterr().out.startswith(
            "engine=neurosynth\n%% uncinate"
        )

    def test_listing_predicates_does_not_warn_of_the_rules(self, tmp_path):
        from neurolang_apps.utils import cli

        path = tmp_path / "q.dl"
        path.write_text("ans(y) :- r(y), d(x), exists(x; d(x))")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", "The variable of an exists")
            cli.main(
                ["--list-predicates", "-e", "neurosynth", "-f", str(path)]
            )

    def test_documented_predicates_are_listed(self, capsys):
        from neurolang_apps.utils.cli import _list_documented_predicates

        _list_documented_predicates(self.PROGRAM)
        assert capsys.readouterr().out == (
            "\nPredicates documented in the program:\n"
            "\n  uncinate(x: streamline, h)\n"
            "    The uncinate fasciculus.\n"
            "    Second line.\n"
        )

    def test_nothing_without_documentation(self, capsys):
        from neurolang_apps.utils.cli import _list_documented_predicates

        _list_documented_predicates("ans(x) :- p(x)")
        _list_documented_predicates("ans(x) :- p(x")
        _list_documented_predicates("")
        assert capsys.readouterr().out == ""
