"""Tests for saving and viewing results in the interactive REPL."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("prompt_toolkit")
pytest.importorskip("rich")

import nibabel as nib  # noqa: E402
from rich.console import Console  # noqa: E402

from neurolang.frontend import NeurolangPDL  # noqa: E402
from neurolang_apps.utils.engine_registry import Sort  # noqa: E402
from neurolang_apps.utils.tui import (  # noqa: E402
    InteractiveTuiApp,
    TuiSettings,
)
from neurolang_apps.utils.tui import nifti  # noqa: E402


def _output(app):
    return app.console.file.getvalue()


@pytest.fixture
def app():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 2, 3), (4, 5, 6)], name="voxel")
    console = Console(file=io.StringIO(), width=100)
    return InteractiveTuiApp(
        nl, TuiSettings(), console=console, err_console=console
    )


def test_save_needs_a_result(app, tmp_path):
    app._handle_dot_command(f".save {tmp_path / 'out.csv'}")
    assert "Nothing to save" in _output(app)


def test_save_csv(app, tmp_path):
    app._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
    app._handle_dot_command(f".save {tmp_path / 'sub' / 'out.csv'}")
    saved = pd.read_csv(tmp_path / "sub" / "out.csv")
    assert saved.values.tolist() == [[1, 2, 3], [4, 5, 6]]


def test_save_every_obtain_block(app, tmp_path):
    app._execute_and_display(
        "ans[first](i, j, k) :- voxel(i, j, k)\n"
        "ans[second](i, j, k) :- voxel(i, j, k)"
    )
    app._handle_dot_command(f".save {tmp_path / 'out.csv'}")
    assert (tmp_path / "out_first.csv").exists()
    assert (tmp_path / "out_second.csv").exists()


# A tiny engine: a 4×4×4 template grid of 2 mm voxels, its origin away
# from the grid's corner, and the sorts declaring the voxel indices and
# the millimetre coordinates on it.
TINY_AFFINE = np.array([
    [2.0, 0.0, 0.0, -3.0],
    [0.0, 2.0, 0.0, -5.0],
    [0.0, 0.0, 2.0, -7.0],
    [0.0, 0.0, 0.0, 1.0],
])

# The grid of the tiny engine's atlas, another than its template's:
# 3×5×2 voxels of 3 mm.
ATLAS_AFFINE = np.array([
    [3.0, 0.0, 0.0, -6.0],
    [0.0, 3.0, 0.0, -9.0],
    [0.0, 0.0, 3.0, -3.0],
    [0.0, 0.0, 0.0, 1.0],
])

TINY_ENGINE = """\
engines:
  tiny:
    atlases:
      schaefer: {predicate_name: schaefer}
    sorts:
      study: {columns: [study_id], type: int}
      tfidf: {columns: [tfidf], type: float}
      voxel: {columns: [i, j, k], type: int, space: voxel}
      mni: {columns: [x, y, z], type: float, space: mm}
      atlas_voxel:
        columns: [i, j, k]
        type: int
        space: voxel
        grid: schaefer
      label: {columns: [label], type: str}
      streamline: {columns: [streamline], type: int}
    predicates:
      voxel: {arguments: [voxel]}
      study: {arguments: [study]}
      reports: {arguments: [study, voxel]}
      weight: {arguments: [voxel, tfidf]}
      peak: {arguments: [mni, study]}
      mni: {arguments: [mni]}
      atlas_voxel: {arguments: [atlas_voxel]}
      labels: {arguments: [label, atlas_voxel]}
      tract: {arguments: [streamline]}
"""


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    """Return a REPL on the tiny engine, with its 4×4×4 template."""
    from neurolang_apps.utils import engine_registry

    path = tmp_path / "engines.yaml"
    path.write_text(TINY_ENGINE)
    monkeypatch.setattr(engine_registry, "_ENGINES_YAML", path)
    nl = NeurolangPDL()
    nl.template = nib.Nifti1Image(
        np.ones((4, 4, 4), dtype=np.uint8), TINY_AFFINE
    )
    nl.add_tuple_set([(1, 2, 3), (0, 0, 0)], name="voxel")
    nl.add_tuple_set([(10,), (11,), (12,)], name="study")
    nl.add_tuple_set(
        [(10, 1, 2, 3), (11, 1, 2, 3), (12, 0, 0, 0)], name="reports"
    )
    nl.add_tuple_set(
        [(1, 2, 3, 0.25), (1, 2, 3, 0.75), (0, 0, 0, 0.5)], name="weight"
    )
    nl.add_tuple_set(
        [(-1.0, -1.0, -1.0, 10), (-3.2, -4.9, -7.0, 11)], name="peak"
    )
    nl.add_tuple_set([(-1.0, -1.0, -1.0), (-3.2, -4.9, -7.0)], name="mni")
    nl.grids = {
        "schaefer": nib.Nifti1Image(
            np.zeros((3, 5, 2), dtype=np.int16), ATLAS_AFFINE
        ),
    }
    nl.add_tuple_set([(2, 4, 1), (0, 0, 0)], name="atlas_voxel")
    nl.add_tuple_set([("a", 2, 4, 1), ("b", 0, 0, 0)], name="labels")
    console = Console(file=io.StringIO(), width=200)
    return InteractiveTuiApp(
        nl, TuiSettings(engine_name="tiny"), console=console,
        err_console=console,
    )


class TestNiftiPaths:
    """Check the paths ending in .nii or .nii.gz are saved as NIfTI."""

    def test_the_image_is_in_mni_space(self, tiny, tmp_path):
        """Check a saved image says its grid is MNI, in millimetres."""
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(f".save {tmp_path / 'out.nii.gz'}")
        header = nifti.read_nifti(tmp_path / "out.nii.gz").header
        assert header.get_xyzt_units()[0] == nifti.SPACE["units"]
        code = nib.nifti1.xform_codes[nifti.SPACE["code"]]
        assert header["qform_code"] == header["sform_code"] == code

    @pytest.mark.parametrize("name", [
        "out.nii", "out.nii.gz", "OUT.NII.GZ", "Out.Nii",
    ])
    def test_nifti_suffixes(self, tiny, tmp_path, name):
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(f".save {tmp_path / name}")
        # the file has exactly the name asked for, whatever its case, so
        # that it is found on case-sensitive file systems too
        assert name in [p.name for p in tmp_path.iterdir()]
        with open(tmp_path / name, "rb") as f:
            compressed = f.read(2) == b"\x1f\x8b"
        assert compressed == name.lower().endswith(".gz")
        # nib.load would look for a lowercase suffix on Linux (Out.nii)
        img = nifti.read_nifti(tmp_path / name)
        assert isinstance(img, nib.Nifti1Image)
        assert "NIfTI" in _output(tiny) and "CSV" not in _output(tiny)

    @pytest.mark.parametrize("name", ["Out.Nii", "OUT.NII.GZ", "v.nii"])
    def test_view_reads_any_case_of_suffix(
        self, tiny, tmp_path, view_calls, monkeypatch, name
    ):
        """
        Check .view reads the image itself, not through nib.load.

        nib.load looks for a lowercase suffix on case-sensitive file
        systems, so it cannot open 'Out.Nii' on Linux.
        """
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(f".save {tmp_path / name}")

        def no_load(*args, **kwargs):
            raise AssertionError("nib.load cannot open every NIfTI name")

        # nilearn loads the MNI background with nib.load: keep it out of
        # the stub, which would fail it and, with some versions of
        # nilearn, the backgrounds of the tests after this one.
        monkeypatch.setattr(
            nifti.brain_viewer, "mni_background", lambda: None
        )
        monkeypatch.setattr(nifti.nib, "load", no_load)
        tiny._handle_dot_command(f".view {tmp_path / name}")
        assert len(view_calls) == 1
        out = _output(tiny)
        Path(out.split("viewer to: ")[1].split()[0]).unlink()

    def test_nii_gz_is_compressed(self, tiny, tmp_path):
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(f".save {tmp_path / 'out.nii.gz'}")
        with open(tmp_path / "out.nii.gz", "rb") as f:
            assert f.read(2) == b"\x1f\x8b"
        assert isinstance(nib.load(tmp_path / "out.nii.gz"), nib.Nifti1Image)

    def test_csv_gz_stays_csv(self, tiny, tmp_path):
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(f".save {tmp_path / 'out.csv.gz'}")
        saved = pd.read_csv(tmp_path / "out.csv.gz")
        assert list(saved.columns) == ["i", "j", "k"]
        assert "CSV (gzip)" in _output(tiny)

    def test_tsv_is_tab_separated(self, tiny, tmp_path):
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(f".save {tmp_path / 'out.tsv'}")
        saved = pd.read_csv(tmp_path / "out.tsv", sep="\t")
        assert list(saved.columns) == ["i", "j", "k"]
        assert "TSV" in _output(tiny)

    def test_message_tells_what_was_written(self, tiny, tmp_path):
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(f".save {tmp_path / 'out.csv'}")
        assert "Saved 2 rows as CSV to" in _output(tiny)

    def test_several_blocks_keep_the_nifti_suffix(self, tiny, tmp_path):
        tiny._execute_and_display(
            "ans[first](i, j, k) :- voxel(i, j, k)\n"
            "ans[second](i, j, k) :- voxel(i, j, k)"
        )
        tiny._handle_dot_command(f".save {tmp_path / 'out.nii.gz'}")
        for name in ("out_first.nii.gz", "out_second.nii.gz"):
            assert isinstance(nib.load(tmp_path / name), nib.Nifti1Image)


def _saved(app, tmp_path, query, options="", name="out.nii.gz"):
    """Run the Datalog *query*, save it in *name* and load the image."""
    app._execute_and_display(query)
    app._handle_dot_command(f".save {tmp_path / name} {options}".strip())
    return nib.load(tmp_path / name)


class TestSaveOnTheTemplate:
    """Check .save writes the result on the grid of the engine's template."""

    def test_shape_and_affine_of_the_template(self, tiny, tmp_path):
        img = _saved(tiny, tmp_path, "ans(i, j, k) :- voxel(i, j, k)")
        assert img.shape == (4, 4, 4)
        assert np.array_equal(img.affine, TINY_AFFINE)

    def test_voxel_indices_written_as_they_are(self, tiny, tmp_path):
        img = _saved(tiny, tmp_path, "ans(i, j, k) :- voxel(i, j, k)")
        data = np.asanyarray(img.dataobj)
        assert data[1, 2, 3] == 1 and data[0, 0, 0] == 1
        assert np.count_nonzero(data) == 2

    def test_mask_is_uint8(self, tiny, tmp_path):
        img = _saved(tiny, tmp_path, "ans(i, j, k) :- voxel(i, j, k)")
        assert img.get_data_dtype() == np.uint8
        assert "mask" in _output(tiny)

    def test_millimetres_converted_to_voxels(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(x, y, z, study_id) :- peak(x, y, z, study_id)"
        )
        data = np.asanyarray(img.dataobj)
        # (-1, -1, -1) mm is the centre of voxel (1, 2, 3);
        # (-3.2, -4.9, -7.0) mm the nearest to voxel (0, 0, 0).
        assert data[1, 2, 3] == 1 and data[0, 0, 0] == 1
        assert np.count_nonzero(data) == 2

    def test_the_value_column_and_the_max_of_duplicates(
        self, tiny, tmp_path
    ):
        img = _saved(
            tiny, tmp_path, "ans(i, j, k, w) :- weight(i, j, k, w)"
        )
        data = np.asanyarray(img.dataobj)
        assert img.get_data_dtype() == np.float32
        assert data[1, 2, 3] == 0.75 and data[0, 0, 0] == 0.5
        assert "w" in _output(tiny) and "max" in _output(tiny)

    def test_an_entity_column_is_not_a_value(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(i, j, k, study_id) :- "
            "reports(study_id, i, j, k)"
        )
        data = np.asanyarray(img.dataobj)
        assert img.get_data_dtype() == np.uint8
        assert data[1, 2, 3] == 1 and data[0, 0, 0] == 1

    def test_an_explicit_value_column(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(i, j, k, s) :- reports(s, i, j, k)",
            "--value s",
        )
        data = np.asanyarray(img.dataobj)
        assert img.get_data_dtype() == np.int32
        assert data[1, 2, 3] == 11 and data[0, 0, 0] == 12

    def test_explicit_voxel_columns(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(a, b, c) :- voxel(a, b, c)",
            "--voxel a b c",
        )
        assert np.count_nonzero(np.asanyarray(img.dataobj)) == 2

    def test_explicit_mm_columns(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path,
            "ans(a, b, c, study_id) :- peak(a, b, c, study_id)",
            "--mm a b c",
        )
        assert np.asanyarray(img.dataobj)[1, 2, 3] == 1

    def test_probability(self, tiny, tmp_path):
        tiny._nl.add_uniform_probabilistic_choice_over_set(
            [(10,), (11,), (12,)], name="selected_study"
        )
        img = _saved(
            tiny, tmp_path,
            "map(i, j, k, PROB) :- reports(s, i, j, k) & selected_study(s)\n"
            "ans(i, j, k, probability) :- map(i, j, k, probability)",
        )
        data = np.asanyarray(img.dataobj)
        assert data[1, 2, 3] == pytest.approx(2 / 3)
        assert data[0, 0, 0] == pytest.approx(1 / 3)
        assert "probability" in _output(tiny)


class TestSaveErrors:
    """Check .save tells why it cannot write a NIfTI image."""

    def _error(self, app, tmp_path, query, options=""):
        app._execute_and_display(query)
        app._handle_dot_command(f".save {tmp_path / 'out.nii'} {options}")
        assert not (tmp_path / "out.nii").exists()
        return _output(app)

    def test_no_template(self, tiny, tmp_path):
        tiny._nl.template = None
        out = self._error(tiny, tmp_path, "ans(i, j, k) :- voxel(i, j, k)")
        assert "no template" in out

    def test_no_voxel_columns(self, tiny, tmp_path):
        tiny._nl.add_tuple_set([(10, 1, 2, 3)], name="seen")
        out = self._error(
            tiny, tmp_path, "ans(s, a, b, c) :- seen(s, a, b, c)"
        )
        assert "no voxel columns" in out
        assert "i, j, k" in out and "x, y, z" in out
        assert "--voxel" in out

    def test_unknown_value_column(self, tiny, tmp_path):
        out = self._error(
            tiny, tmp_path, "ans(i, j, k) :- voxel(i, j, k)", "--value p"
        )
        assert "no column 'p'" in out

    def test_unknown_option(self, tiny, tmp_path):
        out = self._error(
            tiny, tmp_path, "ans(i, j, k) :- voxel(i, j, k)", "--colour red"
        )
        assert "--colour" in out

    def test_option_missing_its_columns(self, tiny, tmp_path):
        out = self._error(
            tiny, tmp_path, "ans(a, b, c) :- voxel(a, b, c)", "--voxel a b"
        )
        assert "--voxel takes 3 columns" in out

    def test_options_of_a_table(self, tiny, tmp_path):
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(f".save {tmp_path / 'out.csv'} --value i")
        assert "NIfTI" in _output(tiny)
        assert not (tmp_path / "out.csv").exists()

    def test_non_integer_voxel_indices(self, tiny, tmp_path):
        out = self._error(
            tiny, tmp_path, "ans(a, b, c, s) :- peak(a, b, c, s)",
            "--voxel a b c",
        )
        assert "not integers" in out and "--mm" in out

    def test_voxels_outside_the_grid_are_counted(self, tiny, tmp_path):
        tiny._nl.add_tuple_set([(9, 9, 9), (1, 1, 1)], name="far")
        img = _saved(tiny, tmp_path, "ans(i, j, k) :- far(i, j, k)")
        assert np.count_nonzero(np.asanyarray(img.dataobj)) == 1
        # the console wraps after the path, whose length is the temporary
        # directory's (longer under pytest-xdist)
        assert "1 row outside the template grid" in " ".join(
            _output(tiny).split()
        )


class TestUnits:
    """Check the parts of the conversion on their own."""

    SORTS = {
        "voxel": Sort("voxel", ("i", "j", "k"), "int", "", "voxel"),
        "mni": Sort("mni", ("x", "y", "z"), "float", "", "mm"),
        "study": Sort("study", ("study_id",), "int"),
        "tfidf": Sort("tfidf", ("tfidf",), "float"),
    }

    def test_voxel_columns_from_the_sorts(self):
        df = pd.DataFrame(columns=["k", "s", "i", "j"])
        assert nifti.point_columns(df, self.SORTS) == nifti.PointColumns(
            ("i", "j", "k"), "voxel"
        )

    def test_mm_columns_from_the_sorts(self):
        df = pd.DataFrame(columns=["x", "y", "z"])
        assert nifti.point_columns(df, self.SORTS).space == "mm"

    def test_voxel_columns_preferred_to_mm(self):
        df = pd.DataFrame(columns=["x", "y", "z", "i", "j", "k"])
        assert nifti.point_columns(df, self.SORTS).space == "voxel"

    def test_mm_to_voxel_indices(self):
        df = pd.DataFrame({"x": [-1.0, 0.9], "y": [-1.0, 1.0],
                           "z": [-1.0, 2.6]})
        points = nifti.PointColumns(("x", "y", "z"), "mm")
        indices = nifti.voxel_indices(df, points, TINY_AFFINE)
        assert indices.tolist() == [[1, 2, 3], [2, 3, 5]]

    @pytest.mark.parametrize("columns, expected", [
        (["i", "j", "k", "probability", "tfidf"], "probability"),
        (["i", "j", "k", "PROB"], "PROB"),
        (["i", "j", "k", "tfidf"], "tfidf"),
        (["i", "j", "k", "count"], "count"),
        (["i", "j", "k", "study_id"], None),
        (["i", "j", "k", "study_id", "tfidf"], "tfidf"),
        (["i", "j", "k", "tfidf", "count"], None),
        (["i", "j", "k", "term"], None),
        (["i", "j", "k"], None),
    ])
    def test_value_column_rule(self, columns, expected):
        values = {
            "term": ["pain"], "study_id": [1], "count": [3],
            "tfidf": [0.5], "probability": [0.5], "PROB": [0.5],
        }
        df = pd.DataFrame({
            c: values.get(c, [0]) for c in columns
        })
        points = nifti.PointColumns(("i", "j", "k"), "voxel")
        assert nifti.value_column(df, points, self.SORTS) == expected

    def test_parse_save_arguments(self):
        request = nifti.parse_save_args(
            "out.nii.gz --value tfidf --mm a b c"
        )
        assert request == nifti.SaveRequest(
            Path("out.nii.gz"), "tfidf",
            nifti.PointColumns(("a", "b", "c"), "mm"),
        )
        assert nifti.parse_save_args("'my out.csv'").path == Path(
            "my out.csv"
        )


def test_help_save_tells_the_convention(tiny):
    """Check ``.help save`` documents the voxels and their value."""
    tiny._handle_dot_command(".help save")
    out = _output(tiny)
    assert "space: voxel" in out and "space: mm" in out
    assert "--value COLUMN" in out and "maximum" in out
    assert "mask" in out
    # the voxels follow from the last query, and a sort names its grid
    assert "ans(x, y, z) :- voxel(x, y, z)" in out
    assert "grid: schaefer" in out


def test_help_lists_the_save_options(tiny):
    tiny._handle_dot_command(".help")
    assert ".save PATH [--value COLUMN]" in _output(tiny)
    assert ".help save" in _output(tiny)


@pytest.fixture
def tiny_image(tiny, tmp_path):
    """Save the voxels of the tiny engine in a NIfTI image, its path."""
    _saved(tiny, tmp_path, "ans(i, j, k) :- voxel(i, j, k)", name="v.nii")
    return tmp_path / "v.nii"


def _terminal_app(app):
    """Return a REPL on the engine of *app* whose console is a terminal."""
    console = Console(file=io.StringIO(), width=200, force_terminal=True)
    return InteractiveTuiApp(
        app._nl, app.settings, console=console, err_console=console
    )


class TestView:
    """Check .view shows an image in the interactive brain viewer."""

    def test_missing_file(self, tiny, tmp_path):
        tiny._handle_dot_command(f".view {tmp_path / 'missing.nii'}")
        assert "File not found" in _output(tiny)

    def test_opens_the_viewer_in_a_browser(
        self, tiny, tiny_image, monkeypatch
    ):
        pytest.importorskip("nilearn.plotting")
        opened = []
        monkeypatch.setattr(
            nifti.webbrowser, "open", lambda url: opened.append(url) or True
        )
        app = _terminal_app(tiny)
        app._handle_dot_command(f".view {tiny_image}")
        assert len(opened) == 1 and opened[0].startswith("file://")
        html = Path(opened[0][len("file://"):])
        assert html.suffix == ".html" and html.stat().st_size > 0
        assert str(html) in _output(app)
        html.unlink()

    def test_prints_the_path_without_a_terminal(
        self, tiny, tiny_image, monkeypatch
    ):
        pytest.importorskip("nilearn.plotting")
        opened = []
        monkeypatch.setattr(nifti.webbrowser, "open", opened.append)
        tiny._handle_dot_command(f".view {tiny_image}")
        assert opened == []
        out = _output(tiny)
        path = out.split("viewer to: ")[1].split()[0]
        assert path.endswith(".html") and Path(path).exists()
        page = Path(path).read_text()
        assert 'id="threshold"' in page and 'id="cmap"' in page
        Path(path).unlink()

    def test_the_background_is_the_mni_t1(
        self, tiny, tiny_image, monkeypatch
    ):
        calls = []

        def viewer_html(img, background, **kwargs):
            calls.append((img, background, kwargs))
            return "<html></html>"

        monkeypatch.setattr(nifti.brain_viewer, "viewer_html", viewer_html)
        tiny._handle_dot_command(f".view {tiny_image}")
        img, background, kwargs = calls[0]
        assert img.shape == (4, 4, 4)
        assert np.array_equal(img.affine, TINY_AFFINE)
        assert background.shape == (197, 233, 189)
        assert kwargs["title"] == "v.nii" and "threshold" in kwargs
        path = _output(tiny).split("viewer to: ")[1].split()[0]
        Path(path).unlink()


@pytest.fixture
def view_calls(monkeypatch):
    """Record the options of the viewer page, which is left empty."""
    calls = []

    def viewer_html(img, background, **kwargs):
        calls.append(kwargs)
        return "<html></html>"

    monkeypatch.setattr(nifti.brain_viewer, "viewer_html", viewer_html)
    return calls


@pytest.fixture
def signed_image(tmp_path):
    """Return the path of a NIfTI image with negative and positive values."""
    data = np.zeros((4, 4, 4), dtype=np.float32)
    data[1, 2, 3], data[0, 0, 0] = -2.0, 3.0
    path = tmp_path / "signed.nii"
    nib.save(nib.Nifti1Image(data, TINY_AFFINE), path)
    return path


class TestViewOptions:
    """Check the threshold and colormap options of .view."""

    def _view(self, app, line, calls):
        app._handle_dot_command(line)
        out = _output(app)
        if "viewer to: " in out:
            Path(out.split("viewer to: ")[1].split()[0]).unlink()
        return (calls[-1] if calls else None), out

    def test_positive_image_gets_a_one_sided_colormap(
        self, tiny, tiny_image, view_calls
    ):
        kwargs, out = self._view(tiny, f".view {tiny_image}", view_calls)
        assert kwargs["symmetric"] is False
        assert "one-sided" in out and "--symmetric" in out

    def test_signed_image_gets_a_symmetric_colormap(
        self, tiny, signed_image, view_calls
    ):
        kwargs, out = self._view(tiny, f".view {signed_image}", view_calls)
        assert kwargs["symmetric"] is True
        assert "symmetric" in out and "--one-sided" in out

    @pytest.mark.parametrize(
        "flag, symmetric", [("--symmetric", True), ("--one-sided", False)]
    )
    def test_symmetry_can_be_chosen(
        self, tiny, signed_image, view_calls, flag, symmetric
    ):
        kwargs, _ = self._view(
            tiny, f".view {signed_image} {flag}", view_calls
        )
        assert kwargs["symmetric"] is symmetric

    @pytest.mark.parametrize(
        "value, threshold", [("0.5", 0.5), ("2", 2.0), ("95%", "95%")]
    )
    def test_threshold(self, tiny, tiny_image, view_calls, value, threshold):
        kwargs, _ = self._view(
            tiny, f".view {tiny_image} --threshold {value}", view_calls
        )
        assert kwargs["threshold"] == threshold

    def test_colormap(self, tiny, tiny_image, view_calls):
        kwargs, _ = self._view(
            tiny, f".view {tiny_image} --cmap viridis", view_calls
        )
        assert kwargs["cmap"] == "viridis"

    @pytest.mark.parametrize(
        "options, message",
        [
            ("--cmap no_such_map", "Unknown colormap"),
            ("--threshold -1", "--threshold"),
            ("--threshold abc", "--threshold"),
            ("--threshold 101%", "--threshold"),
            ("--symmetric --one-sided", "not both"),
            ("--zoom 2", "Unknown option"),
        ],
    )
    def test_bad_options(
        self, tiny, tiny_image, view_calls, options, message
    ):
        kwargs, out = self._view(
            tiny, f".view {tiny_image} {options}", view_calls
        )
        assert kwargs is None
        assert message in out and "File not found" not in out

    def test_help_lists_the_view_options(self, tiny):
        tiny._handle_dot_command(".help")
        out = _output(tiny)
        assert "--threshold" in out and "--cmap" in out
        assert "--symmetric" in out
        assert "nilearn" not in out.split(".view")[1].splitlines()[0]


class TestViewLastResult:
    """Check .view without a path shows the last result as an image."""

    def test_shows_the_last_result(self, tiny, view_calls):
        import tempfile

        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(".view")
        assert len(view_calls) == 1
        assert view_calls[0]["title"] == "Last result"
        out = _output(tiny)
        image = Path(out.split("image to: ")[1].split()[0])
        assert image.parent == Path(tempfile.gettempdir())
        assert image.name.endswith(".nii.gz")
        img = nib.load(image)
        assert np.array_equal(img.affine, TINY_AFFINE)
        assert img.get_fdata()[1, 2, 3] == 1 and img.get_fdata().sum() == 2
        image.unlink()
        Path(out.split("viewer to: ")[1].split()[0]).unlink()

    def test_takes_the_save_and_view_options(self, tiny, view_calls):
        tiny._execute_and_display(
            "ans(i, j, k, n) :- reports(s, i, j, k), study(s), (n == 2.5)"
        )
        tiny._handle_dot_command(".view --value n --threshold 1 --cmap hot")
        kwargs = view_calls[-1]
        assert kwargs["threshold"] == 1.0 and kwargs["cmap"] == "hot"
        out = _output(tiny)
        image = Path(out.split("image to: ")[1].split()[0])
        assert nib.load(image).get_fdata().max() == 2.5
        image.unlink()
        Path(out.split("viewer to: ")[1].split()[0]).unlink()

    def test_without_a_result(self, tiny, view_calls):
        tiny._handle_dot_command(".view")
        assert view_calls == []
        assert "run a query" in _output(tiny)

    def test_result_without_voxels(self, tiny, view_calls):
        tiny._execute_and_display("ans(s) :- study(s)")
        tiny._handle_dot_command(".view")
        assert view_calls == []
        assert "voxel" in _output(tiny)

    def test_save_options_need_the_last_result(
        self, tiny, tiny_image, view_calls
    ):
        tiny._handle_dot_command(f".view {tiny_image} --value n")
        assert view_calls == []
        out = _output(tiny)
        assert "--value" in out and "File not found" not in out


@pytest.fixture
def view_layers(monkeypatch):
    """Record the images of the viewer page, which is left empty."""
    calls = []

    def viewer_html(img, background, **kwargs):
        calls.append((img, kwargs))
        return "<html></html>"

    monkeypatch.setattr(nifti.brain_viewer, "viewer_html", viewer_html)
    return calls


def _remove_view_files(out):
    """Remove the images and the page .view wrote, as *out* tells."""
    for line in out.split("image to: ")[1:]:
        Path(line.split()[0]).unlink()
    Path(out.split("viewer to: ")[1].split()[0]).unlink()


class TestViewColumns:
    """Check each value column of the last result is an overlay."""

    QUERY = "ans(i, j, k, a, b) :- voxel(i, j, k), (a == i + 1.5), (b == j - 0.5)"

    def test_one_overlay_per_value_column(self, tiny, view_layers):
        tiny._execute_and_display(self.QUERY)
        tiny._handle_dot_command(".view")
        layers, kwargs = view_layers[-1]
        assert [name for name, _ in layers] == ["a", "b"]
        a, b = (img.get_fdata() for _, img in layers)
        assert a[1, 2, 3] == 2.5 and a[0, 0, 0] == 1.5
        assert b[1, 2, 3] == 1.5 and b[0, 0, 0] == -0.5
        assert a[3, 3, 3] == 0 and b[3, 3, 3] == 0
        assert kwargs["symmetric"] == [False, True]
        out = _output(tiny)
        assert "'a'" in out and "'b'" in out
        _remove_view_files(out)

    def test_missing_values_take_the_fill(self, tiny, view_layers):
        tiny._execute_and_display(self.QUERY)
        tiny._handle_dot_command(".view --fill 1")
        layers, _ = view_layers[-1]
        a, b = (img.get_fdata() for _, img in layers)
        assert a[3, 3, 3] == 1 and b[3, 3, 3] == 1
        assert a[1, 2, 3] == 2.5
        _remove_view_files(_output(tiny))

    def test_value_picks_one_column(self, tiny, view_layers):
        tiny._execute_and_display(self.QUERY)
        tiny._handle_dot_command(".view --value b")
        img, _ = view_layers[-1]
        assert isinstance(img, nib.Nifti1Image)
        assert img.get_fdata()[1, 2, 3] == 1.5
        _remove_view_files(_output(tiny))

    def test_bad_fill(self, tiny, view_layers):
        tiny._execute_and_display(self.QUERY)
        tiny._handle_dot_command(".view --fill abc")
        assert view_layers == []
        assert "--fill" in _output(tiny)

    def test_help_tells_the_overlays_and_the_fill(self, tiny):
        tiny._handle_dot_command(".help view")
        out = _output(tiny)
        assert "--fill" in out and "overlay" in out


def test_nan_values_take_the_fill():
    frame = pd.DataFrame({
        "i": [0, 1], "j": [0, 0], "k": [0, 0], "v": [np.nan, 2.0],
    })
    sorts = {"voxel": Sort("voxel", ("i", "j", "k"), "int", space="voxel")}
    template = nib.Nifti1Image(np.ones((2, 2, 2), np.uint8), np.eye(4))
    saved = nifti.result_to_nifti(
        frame, template, sorts, nifti.SaveRequest(Path(), value="v", fill=-1.0)
    )
    data = saved.image.get_fdata()
    assert data[0, 0, 0] == -1 and data[1, 0, 0] == 2 and data[1, 1, 1] == -1

def test_view_keeps_nilearn_warnings_quiet(tiny, tiny_image):
    """Check the warnings of nilearn's viewer do not reach the prompt."""
    import warnings

    pytest.importorskip("nilearn.plotting")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tiny._handle_dot_command(f".view {tiny_image}")
    out = _output(tiny)
    assert "Saved the viewer to" in out
    Path(out.split("viewer to: ")[1].split()[0]).unlink()


class TestPathsWithSpaces:
    """Check .save and .view take a path with spaces, quoted or not."""

    def test_save_unquoted_nifti_path(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(i, j, k) :- voxel(i, j, k)",
            name="my brain map.nii.gz",
        )
        assert np.asanyarray(img.dataobj)[1, 2, 3] == 1

    def test_save_unquoted_path_and_options(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(i, j, k, w) :- weight(i, j, k, w)",
            "--value w", name="my map.nii",
        )
        assert np.asanyarray(img.dataobj)[1, 2, 3] == 0.75

    def test_save_unquoted_table_path(self, tiny, tmp_path):
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        path = tmp_path / "my sub dir" / "a b.csv"
        tiny._handle_dot_command(f".save {path}")
        saved = pd.read_csv(path)
        assert len(saved) == 2

    def test_save_quoted_path(self, tiny, tmp_path):
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(f".save '{tmp_path / 'a  b.csv'}'")
        assert (tmp_path / "a  b.csv").exists()

    def test_save_needs_a_path(self, tiny, tmp_path):
        tiny._execute_and_display("ans(i, j, k) :- voxel(i, j, k)")
        tiny._handle_dot_command(".save --value i")
        assert "Usage: .save PATH" in _output(tiny)
        tiny._handle_dot_command(".save")
        assert _output(tiny).count("Usage: .save PATH") == 2

    @pytest.mark.parametrize("arg, path", [
        ("my out.nii --value w", "my out.nii"),
        ("'my  out.nii' --value w", "my  out.nii"),
        ("a b c.csv", "a b c.csv"),
    ])
    def test_parse_save_path_with_spaces(self, arg, path):
        assert nifti.parse_save_args(arg).path == Path(path)

    def test_view_unquoted_path(self, tiny, tmp_path, view_calls):
        _saved(
            tiny, tmp_path, "ans(i, j, k) :- voxel(i, j, k)",
            name="my image.nii",
        )
        tiny._handle_dot_command(
            f".view {tmp_path / 'my image.nii'} --cmap hot"
        )
        out = _output(tiny)
        assert "File not found" not in out
        assert view_calls[-1]["cmap"] == "hot"
        assert view_calls[-1]["title"] == "my image.nii"
        Path(out.split("viewer to: ")[1].split()[0]).unlink()

    def test_parse_view_path_with_spaces(self):
        request = nifti.parse_view_args("my image.nii.gz --threshold 2")
        assert request.path == Path("my image.nii.gz")
        assert request.threshold == 2.0

    def test_view_default_threshold_is_the_top_5_percent(self):
        request = nifti.parse_view_args("my image.nii.gz")
        assert request.threshold == "95%"
        assert request.cmap is None


def _data(img):
    return np.asanyarray(img.dataobj)


class TestProvenance:
    """
    Check the voxels of a result follow from the query giving it.

    A column holds the values of the argument of a declared predicate
    its variable is in, whatever its name: indices of the template's
    grid, of an atlas's grid, or millimetres.
    """

    def test_voxels_named_as_millimetres(self, tiny, tmp_path):
        img = _saved(tiny, tmp_path, "ans(x, y, z) :- voxel(x, y, z)")
        assert _data(img)[1, 2, 3] == 1 and _data(img)[0, 0, 0] == 1
        assert np.count_nonzero(_data(img)) == 2

    def test_reordered_voxel_columns(self, tiny, tmp_path):
        img = _saved(tiny, tmp_path, "ans(k, j, i) :- voxel(i, j, k)")
        assert _data(img)[1, 2, 3] == 1 and _data(img)[0, 0, 0] == 1

    def test_voxels_of_a_relation_of_entities(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(s, a, b, c) :- reports(s, a, b, c)"
        )
        assert _data(img)[1, 2, 3] == 1 and _data(img)[0, 0, 0] == 1

    def test_millimetres(self, tiny, tmp_path):
        img = _saved(tiny, tmp_path, "ans(x, y, z) :- mni(x, y, z)")
        assert _data(img)[1, 2, 3] == 1 and _data(img)[0, 0, 0] == 1
        assert np.count_nonzero(_data(img)) == 2

    def test_millimetres_named_as_voxels(self, tiny, tmp_path):
        img = _saved(tiny, tmp_path, "ans(i, j, k) :- mni(i, j, k)")
        assert _data(img)[1, 2, 3] == 1 and _data(img)[0, 0, 0] == 1
        assert "outside" not in _output(tiny)

    def test_through_a_rule_of_the_program(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path,
            "near(x, y, z) :- voxel(x, y, z)\nans(x, y, z) :- near(x, y, z)",
        )
        assert _data(img)[1, 2, 3] == 1 and _data(img)[0, 0, 0] == 1

    def test_through_a_rule_defined_before(self, tiny, tmp_path):
        tiny._execute_and_display("near(x, y, z) :- voxel(x, y, z)")
        img = _saved(tiny, tmp_path, "ans(a, b, c) :- near(a, b, c)")
        assert _data(img)[1, 2, 3] == 1 and _data(img)[0, 0, 0] == 1

    def test_atlas_grid(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(l, i, j, k) :- labels(l, i, j, k)"
        )
        assert img.shape == (3, 5, 2)
        assert np.array_equal(img.affine, ATLAS_AFFINE)
        assert _data(img)[2, 4, 1] == 1 and _data(img)[0, 0, 0] == 1
        assert "3×5×2 schaefer grid" in _output(tiny)

    def test_atlas_grid_outside(self, tiny, tmp_path):
        tiny._nl.add_tuple_set([("c", 3, 4, 3)], name="labels")
        _saved(tiny, tmp_path, "ans(l, i, j, k) :- labels(l, i, j, k)")
        assert "outside the schaefer grid" in _output(tiny)

    def test_explicit_voxels_are_on_the_template(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(l, i, j, k) :- labels(l, i, j, k)",
            "--voxel i j k",
        )
        assert img.shape == (4, 4, 4)
        assert np.array_equal(img.affine, TINY_AFFINE)

    def test_voxels_of_an_atlas(self, tiny, tmp_path):
        img = _saved(tiny, tmp_path, "ans(i, j, k) :- atlas_voxel(i, j, k)")
        assert img.shape == (3, 5, 2)
        assert _data(img)[2, 4, 1] == 1 and _data(img)[0, 0, 0] == 1

    def test_tuple_named_as_millimetres(self, tiny, tmp_path):
        img = _saved(
            tiny, tmp_path, "ans(x, y, z) :- reports(s, x, y, z)",
        )
        assert img.shape == (4, 4, 4)
        assert _data(img)[1, 2, 3] == 1 and _data(img)[0, 0, 0] == 1

    def test_whole_relation(self, tiny, tmp_path):
        img = _saved(tiny, tmp_path, "ans(l, i, j, k) :- labels(l, i, j, k)")
        assert img.shape == (3, 5, 2)

    def test_blocks_have_their_own_grid(self, tiny, tmp_path):
        tiny._execute_and_display(
            "ans[first](i, j, k) :- atlas_voxel(i, j, k)\n"
            "ans[second](i, j, k) :- voxel(i, j, k)"
        )
        tiny._handle_dot_command(f".save {tmp_path / 'out.nii'}")
        assert nib.load(tmp_path / "out_first.nii").shape == (3, 5, 2)
        assert nib.load(tmp_path / "out_second.nii").shape == (4, 4, 4)

    def test_unknown_provenance_falls_back_on_names(self, tiny, tmp_path):
        tiny._nl.add_tuple_set([(-1.0, -1.0, -1.0)], name="spots")
        img = _saved(tiny, tmp_path, "ans(x, y, z) :- spots(x, y, z)")
        assert img.shape == (4, 4, 4)
        assert _data(img)[1, 2, 3] == 1

    def test_engine_without_the_grid(self, tiny, tmp_path):
        tiny._nl.grids = {}
        tiny._execute_and_display("ans(l, i, j, k) :- labels(l, i, j, k)")
        tiny._handle_dot_command(f".save {tmp_path / 'out.nii'}")
        assert not (tmp_path / "out.nii").exists()
        assert "no grid 'schaefer'" in _output(tiny)

    def test_view_on_the_atlas_grid(self, tiny, view_calls):
        tiny._execute_and_display("ans(l, i, j, k) :- labels(l, i, j, k)")
        tiny._handle_dot_command(".view")
        out = _output(tiny)
        image = Path(out.split("image to: ")[1].split()[0])
        assert nib.load(image).shape == (3, 5, 2)
        assert "schaefer grid" in out
        image.unlink()
        Path(out.split("viewer to: ")[1].split()[0]).unlink()


class TestProvenanceUnits:
    """Check the sorts of the columns of a query and their voxels."""

    @staticmethod
    def _sorts():
        """Return the sorts of :class:`TestUnits` and of the atlas."""
        atlas = Sort(
            "atlas_voxel", ("i", "j", "k"), "int", "", "voxel", "schaefer"
        )
        return {**TestUnits.SORTS, "atlas_voxel": atlas}

    def test_column_sorts_of_a_datalog_query(self, tiny):
        from neurolang_apps.utils.tui.provenance import (
            ColumnSort,
            column_sorts,
        )

        sorts = column_sorts(
            tiny._nl, "tiny", "ans(s, x, y, z) :- reports(s, x, y, z)",
        )
        assert list(sorts.values()) == [(
            ColumnSort("study", 0), ColumnSort("voxel", 0),
            ColumnSort("voxel", 1), ColumnSort("voxel", 2),
        )]

    def test_column_sorts_through_a_resampling(self, tiny):
        from neurolang_apps.utils.tui.provenance import (
            ColumnSort,
            column_sorts,
        )

        sorts = column_sorts(
            tiny._nl, "tiny",
            "measure(x, y, z, p) :- reports(s, x, y, z) & (p == 1)\n"
            "rep(b, x, y, z, p) :- "
            "RESAMPLE[boot](measure(x, y, z, p)) = b\n"
            "ans(x, y, z, mean(p)) :- rep(b, x, y, z, p)",
        )
        assert list(sorts.values()) == [(
            ColumnSort("voxel", 0), ColumnSort("voxel", 1),
            ColumnSort("voxel", 2), None,
        )]

    @pytest.mark.parametrize("statistic", [
        "PROB[reports(s, x, y, z)] = v",
        "PROB[reports(s, x, y, z) // reports(s2, x, y, z)] = v",
        "EXPECT[1 | reports(s, x, y, z)] = v",
        "REL_RISK[reports(s, x, y, z) // reports(s2, x, y, z)] = v",
    ])
    def test_column_sorts_through_a_statistic_of_a_rule(
        self, tiny, statistic
    ):
        from neurolang_apps.utils.tui.provenance import (
            ColumnSort,
            column_sorts,
        )

        sorts = column_sorts(
            tiny._nl, "tiny",
            f"stat(x, y, z, v) :- {statistic}\n"
            "ans(x, y, z, v) :- stat(x, y, z, v)",
        )
        assert list(sorts.values())[0][:3] == (
            ColumnSort("voxel", 0), ColumnSort("voxel", 1),
            ColumnSort("voxel", 2),
        )

    def test_unknown_column_sorts(self, tiny):
        from neurolang_apps.utils.tui.provenance import (
            COMPUTED,
            ColumnSort,
            column_sorts,
        )

        sorts = column_sorts(
            tiny._nl, "tiny", "ans(a, n) :- far(a), (n == 2)",
        )
        assert list(sorts.values()) == [(None, ColumnSort(COMPUTED, 0))]

    def test_a_computed_column_is_the_value_whatever_its_name(self, tiny):
        from neurolang_apps.utils.tui.provenance import column_sorts

        sorts = column_sorts(
            tiny._nl, "tiny",
            "ans(i, j, k, study_id) :- weight(i, j, k, w) & "
            "(study_id == w * 2)",
        )
        provenance = next(iter(sorts.values()))
        df = pd.DataFrame(
            {"i": [1], "j": [2], "k": [3], "study_id": [0.5]}
        )
        points = nifti.point_columns(df, self._sorts(), provenance)
        assert nifti.value_column(
            df, points, self._sorts(), provenance=provenance
        ) == "study_id"
        # without the query, the name says it is a study: a mask
        assert nifti.value_column(df, points, self._sorts()) is None

    def test_points_from_the_column_sorts(self):
        from neurolang_apps.utils.tui.provenance import ColumnSort

        df = pd.DataFrame(columns=["l", "x", "y", "z"])
        provenance = (
            None, ColumnSort("atlas_voxel", 0), ColumnSort("atlas_voxel", 1),
            ColumnSort("atlas_voxel", 2),
        )
        assert nifti.point_columns(
            df, self._sorts(), provenance
        ) == nifti.PointColumns(("x", "y", "z"), "voxel", "schaefer")

    def test_names_only_of_columns_of_unknown_sort(self):
        from neurolang_apps.utils.tui.provenance import ColumnSort

        df = pd.DataFrame(columns=["i", "j", "k"])
        provenance = (ColumnSort("study", 0), None, None)
        with pytest.raises(nifti.SaveError, match="no voxel columns"):
            nifti.point_columns(df, self._sorts(), provenance)


# Streamlines on the tiny template, in millimetres: id s runs along x,
# at y = -5 + 2 (s % 4).
def _streamline(s):
    return np.array([
        [-3.0 + 2 * n, -5.0 + 2 * (s % 4), -7.0] for n in range(4)
    ])


@pytest.fixture
def tracts(tiny):
    """Give the tiny engine streamlines, ``uncinate(s, side)`` of them
    and the ``tract(s)`` of the sort streamline; record the ids asked."""
    nl = tiny._nl
    nl.add_tuple_set(
        [(1, "left"), (2, "left"), (3, "right")], name="uncinate"
    )
    nl.add_tuple_set([(1,), (3,)], name="tract")
    nl.asked = []

    def streamline_points(ids):
        nl.asked.append(list(ids))
        return [_streamline(s) for s in ids]

    nl.streamline_points = streamline_points
    nl.streamline_background = lambda: nl.template
    return tiny


class TestViewThresholdedQuery:
    """
    Check .view shows all the voxels of a result whose query thresholds
    its value, ``(w > 0.3)``, rather than their top 5%.
    """

    def _threshold(self, app, query, calls):
        app._execute_and_display(query)
        app._handle_dot_command(".view")
        out = _output(app)
        if "viewer to: " in out:
            Path(out.split("viewer to: ")[-1].split()[0]).unlink()
        return calls[-1]["threshold"]

    @pytest.mark.parametrize("query", [
        "ans(i, j, k, w) :- weight(i, j, k, w), (w > 0.3)",
        "ans(i, j, k, w) :- weight(i, j, k, w), (0.3 <= w)",
    ])
    def test_a_thresholded_value_is_shown_whole(
        self, tiny, view_calls, query
    ):
        assert self._threshold(tiny, query, view_calls) == 0.0

    @pytest.mark.parametrize("query", [
        "ans(i, j, k, w) :- weight(i, j, k, w)",
        "ans(i, j, k, w) :- weight(i, j, k, w), (k > 0)",
    ])
    def test_otherwise_its_top_5_percent(self, tiny, view_calls, query):
        assert self._threshold(tiny, query, view_calls) == "95%"

    def test_thresholded_columns(self, tiny):
        from neurolang_apps.utils.tui.provenance import thresholded_columns

        assert thresholded_columns(
            tiny._nl,
            "ans(i, j, k, w) :- weight(i, j, k, w), (w > 0.3), (k > 0)",
        ) == {"": {2, 3}}
        assert thresholded_columns(
            tiny._nl, "ans(i, j, k, w) :- weight(i, j, k, w)"
        ) == {"": set()}


def _decode_array(text):
    """Return the uint16 values of an array the page decodes."""
    import base64
    import zlib

    return np.frombuffer(
        zlib.decompress(base64.b64decode(text)), np.uint16).tolist()


class TestViewStreamlines:
    """Check .view draws a result of streamline ids as streamlines."""

    def _view(self, app, query, calls):
        app._execute_and_display(query)
        app._handle_dot_command(".view")
        out = _output(app)
        for prefix in ("image to: ", "viewer to: "):
            if prefix in out:
                Path(out.split(prefix)[-1].split()[0]).unlink()
        return (calls[-1] if calls else None), out

    def test_ids_of_a_rule_are_streamlines(self, tracts, view_calls):
        tracts._execute_and_display(
            'left_uncinate(s) :- uncinate(s, "left")'
        )
        kwargs, out = self._view(
            tracts, "ans(x) :- left_uncinate(x)", view_calls
        )
        assert tracts.results[-1].sorts in (None, (None,))
        assert tracts._nl.asked == [[1, 2]]
        state = kwargs["streamlines"]
        assert state["shown"] == 2 and state["total"] == 2
        assert kwargs["threshold"] == 0.0
        assert "Streamlines of the column 'x': 2 of 2 shown" in out
        assert "subsampled" not in out

    def test_a_column_of_the_sort_streamline(self, tracts, view_calls):
        kwargs, _ = self._view(tracts, "ans(s) :- tract(s)", view_calls)
        assert tracts.results[-1].sorts[0].sort == nifti.STREAMLINE_SORT
        assert tracts._nl.asked == [[1, 3]]
        assert kwargs["streamlines"]["total"] == 2

    def test_a_column_documented_of_the_sort_streamline(
        self, tracts, view_calls
    ):
        tracts._nl.document_predicate(
            "uncinate", "The uncinate fasciculus.",
            [("x", "streamline"), ("h", "hemisphere")],
        )
        self._view(tracts, 'ans(x) :- uncinate(x, "left")', view_calls)
        assert tracts.results[-1].sorts[0].sort == nifti.STREAMLINE_SORT
        assert tracts._nl.asked == [[1, 2]]

    def test_a_rule_documented_of_the_sort_streamline(
        self, tracts, view_calls
    ):
        tracts._execute_and_display(
            "%% unc(s: streamline, side)\n"
            "%% Renamed.\n"
            "unc(s, side) :- uncinate(s, side)"
        )
        self._view(tracts, "ans(a, b) :- unc(a, b)", view_calls)
        assert tracts.results[-1].sorts[0].sort == nifti.STREAMLINE_SORT
        assert tracts._nl.asked == [[1, 2, 3]]

    @pytest.mark.parametrize("query", [
        "ans(x, y, z) :- mni(x, y, z)",
        "ans(i, j, k) :- voxel(i, j, k)",
    ])
    def test_voxels_stay_voxels(self, tracts, view_calls, query):
        kwargs, _ = self._view(tracts, query, view_calls)
        assert "streamlines" not in kwargs and tracts._nl.asked == []
        assert kwargs["threshold"] == "95%"

    def test_pairs_of_points_stay_a_network(self, tracts):
        tracts._execute_and_display(
            "ans(x, y, z, x2, y2, z2) :- mni(x, y, z), mni(x2, y2, z2)"
        )
        assert nifti._result_kind(
            tracts, tracts.results[-1], nifti.SaveRequest(Path("x.nii"))
        ) == "network"

    def test_streamlines_between_pairs_stay_streamlines(
        self, tracts, view_calls
    ):
        """The streamlines joining two regions, ans(s, l1, l2), are drawn,
        not the network of their ends."""
        kwargs, out = self._view(
            tracts,
            "ans(s, x, y, z, x2, y2, z2) :- tract(s), mni(x, y, z), "
            "mni(x2, y2, z2)",
            view_calls,
        )
        assert tracts.results[-1].sorts[0].sort == nifti.STREAMLINE_SORT
        assert "connectome" not in kwargs
        assert kwargs["streamlines"]["total"] == 2
        assert "Streamlines of the column 's': 2 of 2 shown" in out

    def test_several_integer_columns_are_not_streamlines(self, tracts):
        tracts._nl.add_tuple_set([(1, 7), (2, 8)], name="pairs")
        tracts._execute_and_display("ans(a, b) :- pairs(a, b)")
        assert nifti._result_kind(
            tracts, tracts.results[-1], nifti.SaveRequest(Path("x.nii"))
        ) == "voxels"

    def test_the_overlay_counts_the_streamlines_per_voxel(
        self, tracts, view_calls, monkeypatch
    ):
        images = []
        monkeypatch.setattr(
            nifti, "_view_image_file",
            lambda app, image: images.append(image) or Path("x.nii.gz"),
        )
        self._view(tracts, 'ans(x) :- uncinate(x, "left")', view_calls)
        counts = np.asarray(images[0].image.dataobj)
        assert np.array_equal(images[0].image.affine, TINY_AFFINE)
        # ids 1 and 2 at y = -3 and -1 mm: voxel j = 1 and 2, all along i
        assert counts[:, 1, 0].tolist() == [1, 1, 1, 1]
        assert counts[:, 2, 0].tolist() == [1, 1, 1, 1]
        assert counts.sum() == 8

    def test_the_streamlines_are_capped(
        self, tracts, view_calls, monkeypatch
    ):
        monkeypatch.setattr(nifti.brain_viewer, "MAX_STREAMLINES", 2)
        kwargs, out = self._view(
            tracts, "ans(x) :- uncinate(x, s)", view_calls
        )
        assert tracts._nl.asked == [[1, 3]]
        assert kwargs["streamlines"]["shown"] == 2
        assert kwargs["streamlines"]["total"] == 3
        assert "2 of 3 shown, evenly subsampled to 2 at most" in out

    def test_a_column_beside_the_ids_names_their_bundles(
        self, tracts, view_calls
    ):
        kwargs, out = self._view(
            tracts, "ans(x, side) :- uncinate(x, side)", view_calls
        )
        bundles = kwargs["streamlines"]["bundles"]
        assert bundles["names"] == ["left", "right"]
        # tab20's dark blue and dark orange, not blue and light blue
        assert bundles["colours"] == ["#1f77b4", "#ff7f0e"]
        assert _decode_array(bundles["of"]) == [0, 0, 1]
        assert "coloured by the 2 bundles of the column 'side'" in out

    def test_ids_alone_have_no_bundles(self, tracts, view_calls):
        kwargs, out = self._view(tracts, "ans(s) :- tract(s)", view_calls)
        assert "bundles" not in kwargs["streamlines"]
        assert "coloured by" not in out

    def test_a_streamline_of_two_bundles_is_of_the_first(self, tracts):
        frame = pd.DataFrame({"x": [1, 1, 2], "b": ["UF", "AF", "UF"]})
        names, colours, of = nifti.streamline_bundles(frame, "x", [1, 2])
        assert names == ["AF", "UF"] and of == [0, 1]
        assert len(colours) == 2

    def test_too_many_or_several_columns_are_no_bundles(self, monkeypatch):
        frame = pd.DataFrame({"x": [1, 2, 3], "b": ["a", "b", "c"]})
        assert nifti.streamline_bundles(frame, "x", [1, 2, 3]) is not None
        monkeypatch.setattr(nifti.brain_viewer, "MAX_BUNDLES", 2)
        assert nifti.streamline_bundles(frame, "x", [1, 2, 3]) is None
        frame["c"] = frame["b"]
        monkeypatch.setattr(nifti.brain_viewer, "MAX_BUNDLES", 20)
        assert nifti.streamline_bundles(frame, "x", [1, 2, 3]) is None

    def test_the_engine_background(self, tracts, monkeypatch):
        calls = []
        monkeypatch.setattr(
            nifti.brain_viewer, "viewer_html",
            lambda img, background, **kw: calls.append((background, kw))
            or "",
        )
        _, out = self._view(tracts, "ans(s) :- tract(s)", [])
        assert calls[0][0] is tracts._nl.template
        # their space, not MNI's: the cursor's mm are named so
        assert calls[0][1]["space"] == "RAS"
        assert "MNI152" not in out

    def test_the_mni_background_otherwise(self, tracts, monkeypatch):
        pytest.importorskip("nilearn")
        calls = []
        monkeypatch.setattr(
            nifti.brain_viewer, "viewer_html",
            lambda img, background, **kw: calls.append((background, kw))
            or "",
        )
        del tracts._nl.streamline_background
        _, out = self._view(tracts, "ans(s) :- tract(s)", [])
        assert calls[0][0].shape == (197, 233, 189)
        assert calls[0][1].get("space", "MNI") == "MNI"
        # streamlines of a subject would be misplaced on it: say so
        assert "drawn on the MNI152 T1" in out

    def test_streamlines_in_mni_space_are_on_the_mni_t1(
        self, tracts, monkeypatch
    ):
        """An engine whose streamlines are in MNI space gives no background
        of its own (None): they are drawn on the MNI152 T1, not on the
        labels of its atlas, and that is not warned about."""
        pytest.importorskip("nilearn")
        calls = []
        monkeypatch.setattr(
            nifti.brain_viewer, "viewer_html",
            lambda img, background, **kw: calls.append((background, kw))
            or "",
        )
        tracts._nl.streamline_background = lambda: None
        _, out = self._view(tracts, "ans(s) :- tract(s)", [])
        assert calls[0][0].shape == (197, 233, 189)
        assert calls[0][1].get("space", "MNI") == "MNI"
        assert "drawn on the MNI152 T1" not in out

    def test_a_sort_streamline_without_the_hook(self, tracts, view_calls):
        del tracts._nl.streamline_points
        kwargs, out = self._view(tracts, "ans(s) :- tract(s)", view_calls)
        assert kwargs is None
        assert "engine has no streamlines" in out
        assert "streamline_points" in out

    def test_integers_without_the_hook_are_not_streamlines(
        self, tracts, view_calls
    ):
        del tracts._nl.streamline_points
        kwargs, out = self._view(
            tracts, 'ans(x) :- uncinate(x, "left")', view_calls
        )
        assert kwargs is None and "no voxel columns" in out

    def test_help_tells_the_hook(self, tiny):
        tiny._handle_dot_command(".help view")
        out = _output(tiny)
        assert "streamline_points" in out
        assert "streamline_background" in out


SEVERAL_QUERIES = """\
ans[seen](i, j, k) :- voxel(i, j, k)
ans[weighted](i, j, k, w) :- weight(i, j, k, w)
"""


class TestViewSeveralQueries:
    """Check .view draws the results of all the queries of a program."""

    @pytest.fixture
    def viewed(self, monkeypatch):
        """Record the images and the options of the viewer page."""
        calls = []

        def viewer_html(img, background, **kwargs):
            calls.append((img, kwargs))
            return "<html></html>"

        monkeypatch.setattr(nifti.brain_viewer, "viewer_html", viewer_html)
        return calls

    def _view(self, app, program):
        app._execute_and_display(program)
        app._handle_dot_command(".view")
        out = _output(app)
        rest = out
        for prefix in ("image to: ", "viewer to: "):
            while prefix in rest:
                _, _, rest = rest.partition(prefix)
                Path(rest.split()[0]).unlink(missing_ok=True)
        return out

    def test_a_result_block_per_query(self, tiny):
        tiny._execute_and_display(SEVERAL_QUERIES)
        assert [block.title for block in tiny.results] == [
            "seen", "weighted"
        ]
        assert [block.sorts[0].sort for block in tiny.results] == [
            "voxel", "voxel"
        ]

    def test_the_layers_of_all_the_queries_in_one_viewer(
        self, tiny, viewed
    ):
        self._view(tiny, SEVERAL_QUERIES)
        (images, kwargs), = viewed
        assert [name for name, _ in images] == [
            "seen: mask", "weighted: w"
        ]
        assert "Last results: seen, weighted" in kwargs["title"]

    def test_a_network_and_streamlines_beside_images(
        self, tracts, viewed
    ):
        self._view(tracts, SEVERAL_QUERIES + (
            "ans[tracts](s) :- tract(s)\n"
            "ans[pairs](x, y, z, x2, y2, z2, w) :- mni(x, y, z), "
            "mni(x2, y2, z2), weight(1, 2, 3, w)\n"
        ))
        (images, kwargs), = viewed
        names = [name for name, _ in images]
        assert names[:2] == ["seen: mask", "weighted: w"]
        assert "tracts: streamlines" in names
        assert "pairs: node strength" in names
        assert kwargs["streamlines"]["total"] == 2
        assert kwargs["connectome"]["nodes"]

    def test_regions_beside_streamlines_of_a_finer_grid(
        self, tracts, monkeypatch
    ):
        """
        The voxels of an atlas, on its grid (3 mm), beside streamlines
        counted on the grid of the background (1 mm): the viewer failed,
        "The overlay 'tract: streamlines' is not on the grid of the first
        one"; it draws both, on the finer grid.
        """
        monkeypatch.setattr(nifti.webbrowser, "open", lambda *a, **k: None)
        fine = TINY_AFFINE.copy()
        fine[:3, :3] /= 2
        tracts._nl.streamline_background = lambda: nib.Nifti1Image(
            np.ones((8, 8, 8), dtype=np.uint8), fine
        )
        out = " ".join(self._view(tracts, (
            "ans[end_regions](i, j, k) :- atlas_voxel(i, j, k)\n"
            "ans[tract](s) :- tract(s)\n"
        )).split())
        assert "failed" not in out
        assert "Saved the viewer to" in out

    def test_one_set_of_streamlines_is_drawn(self, tracts, viewed):
        out = self._view(tracts, (
            "ans[a](s) :- tract(s)\nans[b](s) :- tract(s)\n"
        ))
        (images, kwargs), = viewed
        assert "streamlines" in kwargs
        assert isinstance(images, nib.Nifti1Image)  # a single layer
        assert "Only one streamlines is drawn: that of b" in out

    def test_a_result_that_cannot_be_drawn_is_left_out(self, tiny, viewed):
        """A query without voxels, regions or streamlines, as the terms of
        a Bayes factor beside the regions of the same program, is told and
        left out: the others are drawn."""
        out = self._view(
            tiny, SEVERAL_QUERIES + "ans[studies](s) :- study(s)\n"
        )
        (images, kwargs), = viewed
        assert [name for name, _ in images] == [
            "seen: mask", "weighted: w"
        ]
        assert "studies is not drawn:" in out
        assert "View failed" not in out
        assert "Last results: seen, weighted" in kwargs["title"]

    def test_the_view_fails_when_no_result_can_be_drawn(self, tiny, viewed):
        out = self._view(
            tiny, "ans[a](s) :- study(s)\nans[b](s) :- study(s)\n"
        )
        assert viewed == []
        assert "a is not drawn:" in out and "b is not drawn:" in out
        assert "View failed: none of the results can be drawn" in out

    def test_the_threshold_is_the_default_with_voxels(self, tiny, viewed):
        self._view(tiny, SEVERAL_QUERIES)
        assert viewed[0][1]["threshold"] == "95%"


class TestImage:
    """Check .image loads a NIfTI image of activations, a mask or a z-map,
    as a relation of the session, and the query decoding it."""

    @pytest.fixture
    def zmap(self, tmp_path):
        data = np.zeros((4, 4, 4), dtype=np.float32)
        data[1, 2, 3], data[0, 0, 0], data[3, 3, 3] = 5.0, 3.0, -2.0
        path = tmp_path / "z.nii.gz"
        nib.save(nib.Nifti1Image(data, TINY_AFFINE), path)
        return path

    @staticmethod
    def _mask(tmp_path, voxels, name="mask.nii"):
        data = np.zeros((4, 4, 4), dtype=np.uint8)
        for voxel in voxels:
            data[voxel] = 1
        path = tmp_path / name
        nib.save(nib.Nifti1Image(data, TINY_AFFINE), path)
        return path

    def test_loads_the_voxels_and_their_values(self, tiny, zmap):
        tiny._handle_dot_command(f".image {zmap} --name image")
        out = " ".join(_output(tiny).split())
        assert "loaded image(i, j, k, value): 3 voxels" in out
        assert "a map of values" in out
        assert {tuple(row) for row in tiny._nl.symbols["image"].value} == {
            (1, 2, 3, 5.0), (0, 0, 0, 3.0), (3, 3, 3, -2.0)
        }

    def test_the_assistant_is_told_what_the_image_is(
        self, tiny, zmap, tmp_path
    ):
        """
        The query assistant finds the image among the relations of its
        schema, and with describe_predicate: the file it comes from, a mask
        or a map of values, its voxels and values; loaded again from another
        file, the description is the new file's only.
        """
        from neurolang_apps.utils.llm.context import EngineContext

        def line():
            schema = EngineContext(
                tiny._nl, "tiny", tiny.loaded_relations
            ).schema_summary()
            return next(row for row in schema.splitlines()
                        if row.startswith("- image(i, j, k, value)"))

        tiny._handle_dot_command(f".image {zmap} --name image")
        first = line()
        assert "brain image" in first and "z.nii.gz" in first
        assert "a map of values of 3 voxels, from -2 to 5" in first
        assert "examples decoding an image" in first
        assert "--zscore" in first  # how its probabilities are had
        tiny._handle_dot_command(
            f".image {self._mask(tmp_path, [(1, 2, 3), (0, 0, 0)])} "
            "--name image"
        )
        second = line()
        assert "mask.nii" in second and "a binary mask of 2 voxels" in second
        assert "z.nii.gz" not in second and second.count("brain image") == 1
        context = EngineContext(tiny._nl, "tiny", tiny.loaded_relations)
        assert "a binary mask of 2 voxels" in context.describe("image")

    def test_the_name(self, tiny, zmap):
        tiny._handle_dot_command(f".image {zmap} --name z")
        assert "loaded z(i, j, k, value)" in _output(tiny)

    def test_loading_again_replaces_it_when_named(self, tiny, zmap):
        """The image is named after its file, z.nii.gz z, as .load names a
        table; loaded again, it replaces the relation of that name only
        when given."""
        tiny._handle_dot_command(f".image {zmap}")
        tiny._handle_dot_command(f".image {zmap}")
        assert "already loaded" in " ".join(_output(tiny).split())
        tiny._handle_dot_command(f".image {zmap} --name z")
        assert _output(tiny).count("loaded z(i, j, k, value)") == 2

    def test_errors(self, tiny, zmap, tmp_path):
        tiny._handle_dot_command(f".image {tmp_path / 'none.nii'}")
        tiny._handle_dot_command(".image")
        tiny._handle_dot_command(
            f".image {self._mask(tmp_path, [])} --name image"
        )
        out = " ".join(_output(tiny).split())
        assert "Cannot load" in out
        assert "Usage: .image PATH" in out
        assert "has no value other than 0 in the brain" in out

    def test_an_image_too_large_uncompressed_is_refused(
        self, tiny, zmap, monkeypatch
    ):
        monkeypatch.setitem(nifti.IMAGE_DEFAULTS, "max_mb", 0)
        tiny._handle_dot_command(f".image {zmap} --name image")
        assert "more than 0 MB uncompressed" in _output(tiny)
        assert "image" not in tiny.loaded_relations

    def test_a_mask_on_another_grid_stays_a_mask(self, tiny, tmp_path):
        """Resampled to the nearest voxel: a mask of 2 mm voxels resampled
        from 1 mm ones is no fraction of a voxel."""
        data = np.zeros((8, 8, 8), dtype=np.float32)
        data[2:6, 2:6, 2:6] = 4.0
        affine = TINY_AFFINE.copy()
        affine[:3, :3] *= 0.5
        path = tmp_path / "fine.nii.gz"
        nib.save(nib.Nifti1Image(data, affine), path)
        tiny._handle_dot_command(f".image {path} --name image")
        assert "a mask" in _output(tiny)
        values = {row[-1] for row in tiny._nl.symbols["image"].value}
        assert values == {4.0}

    def test_an_uploaded_image_on_a_server(
        self, tiny, zmap, tmp_path, monkeypatch
    ):
        """On a server (neurolang.confine), .image reads the images the
        page uploaded, by their name, not its files."""
        from neurolang.confine import CONFINE_ENV

        monkeypatch.setenv(CONFINE_ENV, str(tmp_path / "data"))
        tiny.uploads["my z.nii.gz"] = zmap.read_bytes()
        tiny._handle_dot_command(f".image {zmap} --name image")
        assert "No image" in _output(tiny) and "was uploaded" in _output(tiny)
        tiny._handle_dot_command(".image 'my z.nii.gz'")
        assert "loaded my_z(i, j, k, value): 3 voxels from my z.nii.gz" in \
            " ".join(_output(tiny).split())
        assert tiny.uploads.listing()[0]["loaded"] == ["my_z"]

    @pytest.fixture
    def decoding(self, tiny, monkeypatch):
        """The tiny engine with what the query of the meta-analysis
        engines decodes an image with: studies 10 and 11, of pain, activate
        the voxel (1, 2, 3), and 12, of vision, (0, 0, 0); a voxel of the
        brain, of three, is chosen at random; (1, 2, 3) is in the cortex."""
        import yaml

        from neurolang_apps.utils import engine_registry

        engines = Path(engine_registry.__file__).parent / "engines"
        meta_analysis = yaml.safe_load(
            (engines / "engines.yaml").read_text()
        )["engines"]["coordinate_meta_analysis"]
        decoding = {key: meta_analysis[key] for key in (
            "image_decoding_query", "image_decoding_voxels"
        )}
        config = engine_registry.get_engine_config
        monkeypatch.setattr(
            engine_registry, "get_engine_config",
            lambda name, *a: {**config(name, *a), **decoding},
        )
        nl = tiny._nl
        nl.add_tuple_set(
            [(1, 2, 3, 10), (1, 2, 3, 11), (0, 0, 0, 12)], name="activated"
        )
        nl.add_tuple_set(
            [(10, "pain"), (11, "pain"), (12, "vision")], name="term_in_study"
        )
        nl.add_tuple_set([("pain", 2), ("vision", 1)], name="term_studies")
        nl.add_uniform_probabilistic_choice_over_set(
            [(10,), (11,), (12,)], name="selected_study"
        )
        nl.add_uniform_probabilistic_choice_over_set(
            [(0, 0, 0), (1, 2, 3), (4, 5, 6)], name="selected_voxel"
        )
        nl.add_tuple_set([(1, 2, 3)], name="cortical_mask")
        nl.add_tuple_set([("c1", "pain"), ("c2", "vision")], name="cogat_term")
        return tiny

    @staticmethod
    def _lifts(app, name="image", voxels="brain"):
        """The lifts of the query decoding *name*, a voxel chosen among the
        *voxels*, without its keeping the terms of 30 studies or more,
        which the tiny engine has not."""
        query, missing = nifti.decoding_query(app, name, voxels)
        assert not missing
        rules = [rule for rule in query.splitlines()
                 if not rule.startswith("ans(")]
        app._execute_and_display("\n".join(rules) + "\n" + (
            f"ans(term, lift) :- p_{name}_given_term(term, a), p_{name}(b), "
            "(lift == a / b)"
        ))
        frame = app.results[-1].frame
        return {row[0]: round(row[1], 6)
                for row in frame.itertuples(index=False, name=None)}

    def _probabilities(self, app, name="image_probability"):
        return {tuple(row[:3]): row[3]
                for row in app._nl.symbols[name].value}

    def test_each_line_of_the_query_is_explained(self, decoding):
        """The decoding query, which the page offers to put in the box, has
        a comment (%, not the %% documenting a rule) before each rule."""
        query, missing = nifti.decoding_query(decoding, "image")
        assert not missing
        lines = query.splitlines()
        rules = [n for n, line in enumerate(lines)
                 if not line.startswith("%")]
        assert len(rules) == 5
        for n in rules:
            assert n > 0 and lines[n - 1].startswith("% "), lines[n]
        assert not any(line.startswith("%%") for line in lines)
        assert "image_probability(i, j, k, p)" in query

    def test_the_query_decodes_a_mask(self, decoding, tmp_path):
        """A mask's voxels are active for sure: its probabilities are 1."""
        mask = self._mask(tmp_path, [(1, 2, 3)])
        decoding._handle_dot_command(f".image {mask} --name image")
        out = " ".join(_output(decoding).split())
        assert "loaded image_probability(i, j, k, p): 1 voxels" in out
        assert "Decode it with this query: % " in out
        assert "image_active(i, j, k) :: p :- " \
            "image_probability(i, j, k, p)" in out
        assert self._probabilities(decoding) == {(1, 2, 3): 1.0}
        # P(hit | pain) = 1 over P(hit) = 2/3; vision, of probability 0, is
        # no answer
        assert self._lifts(decoding) == {"pain": 1.5}

    def test_the_cortex_of_an_image_is_decoded_alone(self, decoding, tmp_path):
        """--cortex chooses the voxel in the cortex: of the mask of (1, 2,
        3) and (0, 0, 0), only (1, 2, 3), that the studies of pain activate,
        is decoded; in the brain, each study activates a voxel of it."""
        mask = self._mask(tmp_path, [(1, 2, 3), (0, 0, 0)])
        decoding._handle_dot_command(f".image {mask} --cortex --name image")
        out = " ".join(_output(decoding).split())
        assert "image_hit(s) :- selected_voxel(i, j, k), " \
            "cortical_mask(i, j, k), image_active(i, j, k)" in out
        assert self._lifts(decoding) == {"pain": 1.0, "vision": 1.0}
        # P(hit | pain) = 1/3 over P(hit) = 2/9
        assert self._lifts(decoding, voxels="cortex") == {"pain": 1.5}

    @staticmethod
    def _tractogram(tmp_path, lines, name="tracts.tck"):
        """Save the streamlines *lines*, in mm, in the tractogram *name*
        (.tck or .trk, whose voxel grid is the tiny one)."""
        tractogram = nib.streamlines.Tractogram(
            [np.array(line, dtype=np.float32) for line in lines],
            affine_to_rasmm=np.eye(4),
        )
        path = tmp_path / name
        if name.endswith(".trk"):
            header = {"voxel_to_rasmm": TINY_AFFINE,
                      "voxel_sizes": (2.0, 2.0, 2.0),
                      "dimensions": (4, 4, 4)}
            nib.streamlines.TrkFile(tractogram, header).save(str(path))
        else:
            nib.streamlines.save(tractogram, str(path))
        return path

    @pytest.mark.parametrize("name", ["tracts.tck", "tracts.trk"])
    def test_a_tractogram_is_the_voxels_near_the_ends_of_its_streamlines(
        self, decoding, tmp_path, name
    ):
        """
        The centre of voxel (1, 2, 3) of the tiny grid (2 mm, from (-3, -5,
        -7)) is (-1, -1, -1): the ends of the first streamline are 0.5 and
        0.2 mm from it, the first of the second 0.2 mm, the other ends are
        out of the brain. Within 1 mm, it is the only voxel, of 3 ends, and
        decoded as a mask: p = 1.
        """
        path = self._tractogram(tmp_path, [
            [(-0.5, -1, -1), (2, 2, 2), (-1, -1, -1.2)],
            [(-1.2, -1, -1), (20, 20, 20)],
        ], name)
        decoding._handle_dot_command(f".image {path} --radius 1")
        out = " ".join(_output(decoding).split())
        assert "loaded tracts(i, j, k, value): 1 voxels from" in out
        assert "within 1 mm of the ends of its 2 streamlines" in out
        assert "1 for each voxel within 1 mm of an end" in out
        assert "Decode it with this query: % " in out
        assert "Only " not in out  # 3 ends of 4 are in the brain
        assert {tuple(row) for row in decoding._nl.symbols["tracts"].value} \
            == {(1, 2, 3, 3)}
        assert self._probabilities(decoding, "tracts_probability") == {
            (1, 2, 3): 1.0}
        assert self._lifts(decoding, "tracts") == {"pain": 1.5}

    def test_the_default_radius_of_a_tractogram(self, tiny, tmp_path):
        """By default the voxels within endpoint_radius (3) mm of an end:
        those of the tiny grid whose centre is, measured here."""
        ends = np.array([(-0.5, -1, -1), (1.4, 2.6, -6.1)])
        path = self._tractogram(tmp_path, [ends])
        tiny._handle_dot_command(f".image {path}")
        voxels = np.argwhere(np.ones((4, 4, 4)))
        centres = nib.affines.apply_affine(TINY_AFFINE, voxels)
        distances = np.linalg.norm(centres[:, None] - ends[None], axis=2)
        near = (distances <= 3).sum(axis=1)
        expected = {(*map(int, v), int(n))
                    for v, n in zip(voxels, near) if n}
        assert nifti.IMAGE_DEFAULTS["endpoint_radius"] == 3
        assert {tuple(row) for row in tiny._nl.symbols["tracts"].value} \
            == expected
        assert len(expected) > 2 and max(n for *_, n in expected) == 1

    def test_the_streamlines_of_a_tractogram_are_shown(
        self, tiny, tmp_path, monkeypatch
    ):
        """The viewer draws its streamlines, in MNI mm, over the voxels
        near their ends: at most MAX_STREAMLINES, evenly subsampled."""
        calls = []

        def viewer_html(img, background, **kwargs):
            calls.append(kwargs)
            return "<html></html>"

        monkeypatch.setattr(nifti.brain_viewer, "viewer_html", viewer_html)
        monkeypatch.setattr(nifti.brain_viewer, "MAX_STREAMLINES", 2)
        path = self._tractogram(tmp_path, [
            [(-1, -1, -1), (-3, -5, -7)], [(-1, -1, -1), (1, -1, -1)],
            [(-3, -5, -7), (-3, -3, -7)],
        ])
        tiny._handle_dot_command(f".image {path}")
        (kwargs,) = calls
        assert kwargs["space"] == "MNI"
        assert kwargs["streamlines"]["shown"] == 2
        assert kwargs["streamlines"]["total"] == 3

    def test_an_uploaded_tractogram_is_indexed_in_place_of_the_engines(
        self, tmp_path
    ):
        """
        On an engine of tractography, an uploaded tractogram has the
        statements indexing it (tractogram_index) by the engine's atlas, in
        its MNI space, as its file's name, a number added to the name of the
        engine's tractogram; run, they replace it, with a note, and the file
        is the one indexed. Another indexed in its place gives it back its
        statements.
        """
        from neurolang_apps.utils.engines.tracts.tests.engine import (
            tracts_engine,
        )
        from neurolang_apps.utils.engines.tracts.tests.conftest import (
            AFFINES, synthetic_volume,
        )

        labels = tmp_path / "labels.nii.gz"
        nib.save(nib.Nifti1Image(synthetic_volume(), AFFINES["aligned"]),
                 labels)
        lut = tmp_path / "lut.txt"
        lut.write_text("0 Unknown 0 0 0 0\n1 Left-Putamen 1 1 1 0\n"
                       "2 Right-Thalamus 1 1 1 0\n3 Brain-Stem 1 1 1 0\n"
                       "4 ctx-lh-precuneus 1 1 1 0\n")
        path = self._tractogram(tmp_path, [
            [(-4, -14, -26), (-3, -13, -25)], [(-5, -15, -27), (40, 40, 40)],
        ], "mine.tck")
        nl = tracts_engine()
        nl.execute_datalog_program(  # the engine's own, of the same name
            f'.load_atlas("fs", "{labels}", "{lut}", kind="freesurfer", '
            'space="MNI152")\n'
            f'.load_tractogram("mine", "{path}", space="MNI152")\n'
            '.index_tracts("mine", "fs")\n')
        console = Console(file=io.StringIO(), width=200)
        app = InteractiveTuiApp(nl, TuiSettings(), console=console,
                                err_console=console)
        app.uploads["mine.tck"] = path.read_bytes()
        app.uploads["other.tck"] = path.read_bytes()
        status = nifti.tractogram_index(app, "mine.tck")
        assert status == {"indexed": "", "index": (
            '.load_tractogram("mine_2", "mine.tck", space="MNI152")\n'
            '.index_tracts("mine_2", "fs", replace=1)')}
        app._execute_and_display(status["index"])
        out = " ".join(_output(app).split())
        assert "'mine_2' replaces 'mine': one tractogram is indexed at a " \
            "time" in out
        app._execute_and_display("ans(t) :- tractogram(t)")
        assert list(app.results[-1].frame.iloc[:, 0]) == ["mine_2"]
        app._execute_and_display(
            'ans(s) :- streamline(x, t, s), streamline_label("fs", x, l)')
        assert set(app.results[-1].frame.iloc[:, 0]) == {0, 1}
        assert nifti.tractogram_index(app, "mine.tck") == {
            "index": "", "indexed": "mine_2"}
        app._execute_and_display(
            nifti.tractogram_index(app, "other.tck")["index"])
        assert "'other' replaces 'mine_2'" in " ".join(_output(app).split())
        # replaced, it stays loaded: indexed again by .index_tracts alone
        assert nifti.tractogram_index(app, "mine.tck")["index"] == \
            '.index_tracts("mine_2", "fs", replace=1)'
        # the engine's own, listed by the page, is indexed again so too
        assert app.engine_tractograms == ["mine"]
        engine = nifti.tractogram_index(app, "", "mine")
        assert engine == {"indexed": "",
                          "index": '.index_tracts("mine", "fs", replace=1)'}
        app._execute_and_display(engine["index"])
        assert "'mine' replaces 'other'" in " ".join(_output(app).split())
        assert nifti.tractogram_index(app, "", "mine") == {
            "index": "", "indexed": "mine"}

    def test_no_index_without_tractography_or_in_another_space(self, tiny):
        from types import SimpleNamespace

        none = {"index": "", "indexed": ""}
        assert nifti.tractogram_index(tiny, "t.tck") == none
        subject = SimpleNamespace(_nl=SimpleNamespace(
            program_ir=SimpleNamespace(_tracts=SimpleNamespace(
                atlases={"fs": SimpleNamespace(space="subject")},
                tractograms={}, in_store=set()))))
        assert nifti.tractogram_index(subject, "t.tck") == none

    def test_a_tractogram_out_of_the_brain(self, tiny, tmp_path):
        """Ends out of the brain but near it are loaded with a warning
        (5.5 mm is 2.5 from the centre of voxel 3); none near, an error."""
        near = self._tractogram(tmp_path, [[(5.5, -1, -1), (5.5, -1, 30)]],
                                "near.tck")
        tiny._handle_dot_command(f".image {near}")
        out = " ".join(_output(tiny).split())
        assert "Only 0% of the ends of the streamlines of" in out
        assert "loaded near(i, j, k, value)" in out
        far = self._tractogram(tmp_path, [[(50, 50, 50), (60, 60, 60)]],
                               "far.tck")
        tiny._handle_dot_command(f".image {far}")
        assert "No end of the streamlines of" in " ".join(
            _output(tiny).split())
        assert "far" not in tiny.loaded_relations

    def test_the_options_of_a_tractogram(self, tiny, zmap, tmp_path):
        path = self._tractogram(tmp_path, [[(-1, -1, -1), (-3, -5, -7)]])
        tiny._handle_dot_command(f".image {path} --zscore")
        tiny._handle_dot_command(f".image {path} --radius 0")
        tiny._handle_dot_command(f".image {zmap} --radius 2")
        out = " ".join(_output(tiny).split())
        assert "is a tractogram: it has no z-scores" in out
        assert "--radius is a distance in mm, more than 0, not 0" in out
        assert "--radius is for a tractogram" in out
        assert not tiny.loaded_relations

    def test_a_zscore_map_is_decoded_by_the_probabilities_of_its_voxels(
        self, decoding, tmp_path
    ):
        """--zscore: each voxel weighs its probability of being active
        (1 - its local false discovery rate); a voxel of twice the
        probability is chosen twice as often."""
        rng = np.random.default_rng(0)
        data = rng.normal(0, 1, (4, 4, 4)).astype(np.float32)
        data[1, 2, 3], data[0, 0, 0] = 8.0, -1.0
        path = tmp_path / "zscores.nii.gz"
        nib.save(nib.Nifti1Image(data, TINY_AFFINE), path)
        decoding._handle_dot_command(f".image {path} --zscore --name image")
        out = " ".join(_output(decoding).split())
        assert "loaded image_probability(i, j, k, p)" in out
        assert "1 - its local false discovery rate" in out
        probabilities = self._probabilities(decoding)
        assert probabilities[(1, 2, 3)] > 0.99
        assert (0, 0, 0) not in probabilities  # deactivated: never active
        assert self._lifts(decoding) == {"pain": 1.5}
        decoding._nl.add_tuple_set(
            [(1, 2, 3, 0.4), (0, 0, 0, 0.8)], name="mine_probability"
        )
        # P(hit) = (0.4/1.2 + 0.4/1.2 + 0.8/1.2) / 3 = 4/9
        assert self._lifts(decoding, name="mine") == {
            "pain": round((1 / 3) / (4 / 9), 6),
            "vision": round((2 / 3) / (4 / 9), 6),
        }

    def test_a_map_of_values_is_decoded_once_said_how(
        self, decoding, zmap
    ):
        """A map of values but no mask: decoded once said of z-scores
        (--zscore) or taken as a mask (--mask)."""
        decoding._handle_dot_command(f".image {zmap} --name image")
        out = " ".join(_output(decoding).split())
        assert "--zscore" in out and "--mask" in out
        assert "Decode it" not in out
        assert "image_probability" not in decoding._nl.symbols

    def test_a_map_taken_as_a_mask_from_its_threshold(self, decoding, zmap):
        """--mask: the voxels of a map from image.threshold, equally; the
        map of 5, 3 and -2 keeps the voxel of 5."""
        decoding._handle_dot_command(f".image {zmap} --mask --name image")
        out = " ".join(_output(decoding).split())
        threshold = nifti.IMAGE_DEFAULTS["threshold"]
        assert f"a map taken as a mask from {threshold}" in out
        assert self._probabilities(decoding) == {(1, 2, 3): 1.0}
        assert self._lifts(decoding) == {"pain": 1.5}

    def test_the_kinds_of_decoding_are_one_of_them(
        self, decoding, zmap, tmp_path
    ):
        """--mask and --zscore exclude each other, and a binary mask has
        no z-scores."""
        decoding._handle_dot_command(
            f".image {zmap} --mask --zscore --name image"
        )
        decoding._handle_dot_command(
            f".image {self._mask(tmp_path, [(1, 2, 3)])} --zscore "
            "--name image")
        out = " ".join(_output(decoding).split())
        assert "--mask or --zscore, not both" in out
        assert "a binary mask has no z-scores" in out
        assert "image" not in decoding.loaded_relations

    def test_another_image_is_decoded_in_its_place(self, decoding, tmp_path):
        first = self._mask(tmp_path, [(1, 2, 3)], "first.nii")
        second = self._mask(tmp_path, [(0, 0, 0)], "second.nii")
        decoding._handle_dot_command(f".image {first} --name image")
        assert self._lifts(decoding) == {"pain": 1.5}
        decoding._handle_dot_command(f".image {second} --name image")
        assert self._lifts(decoding) == {"vision": 3.0}

    def test_two_images_are_decoded_each_by_its_name(
        self, decoding, tmp_path
    ):
        """Each image is a relation named after its file, and its decoding
        query names its rules after it: decoding one leaves the other's
        as they are."""
        first = self._mask(tmp_path, [(1, 2, 3)], "first.nii")
        second = self._mask(tmp_path, [(0, 0, 0)], "second.nii")
        decoding._handle_dot_command(f".image {first}")
        decoding._handle_dot_command(f".image {second}")
        out = " ".join(_output(decoding).split())
        assert "loaded first(i, j, k, value)" in out
        assert "loaded second_probability(i, j, k, p)" in out
        query, _ = nifti.decoding_query(decoding, "second")
        assert "second_hit(s) :- selected_voxel(i, j, k), " \
            "second_active(i, j, k)" in query
        assert self._lifts(decoding, "first") == {"pain": 1.5}
        assert self._lifts(decoding, "second") == {"vision": 3.0}
        assert self._lifts(decoding, "first") == {"pain": 1.5}

    def test_an_uploaded_image_is_named_after_its_file(self, decoding):
        """An upload is named after its file; the same file uploaded again
        replaces its relation, another of the same name has another."""
        assert nifti.image_relation_name(decoding, "motor map.nii.gz") == \
            "motor_map"
        decoding._nl.add_tuple_set([(1, 2, 3, 1.0)], name="motor_map")
        assert nifti.image_relation_name(decoding, "motor map.nii.gz") == \
            "motor_map_2"
        assert nifti.image_relation_name(
            decoding, "motor map.nii.gz", ["motor_map"]
        ) == "motor_map"

    def test_a_map_loaded_after_a_mask_drops_its_probabilities(
        self, decoding, tmp_path, zmap
    ):
        """Without probabilities of its own, an image loaded in place of
        another leaves none of the other's, which would decode it."""
        decoding._handle_dot_command(
            f".image {self._mask(tmp_path, [(1, 2, 3)])} --name image")
        decoding._handle_dot_command(f".image {zmap} --name image")
        assert "image_probability" not in decoding._nl.symbols

    def test_an_engine_without_peaks_does_not_decode(
        self, decoding, tmp_path
    ):
        del decoding._nl.program_ir.symbol_table[
            nifti.Symbol("activated")]
        decoding._handle_dot_command(
            f".image {self._mask(tmp_path, [(1, 2, 3)])} --name image"
        )
        out = " ".join(_output(decoding).split())
        assert "cannot decode the image: it has no activated" in out
        assert "Decode it" not in out

    def test_the_help_quotes_the_defaults(self, tiny):
        help_text = " ".join(nifti.IMAGE_HELP.split())
        assert "--zscore" in help_text and "--mask" in help_text
        assert f"{nifti.IMAGE_DEFAULTS['min_probability']}" in help_text
        tiny._handle_dot_command(".help image")
        assert "--name" in _output(tiny)


def test_the_probability_of_activation_of_z_scores():
    """1 - the local false discovery rate of each z-score (Efron), its
    null the normal of the median and the MAD of the map: the activations
    are active, the null voxels and the deactivations are not."""
    rng = np.random.default_rng(0)
    z = np.concatenate([rng.normal(0, 1, 20000), np.full(500, 6.0), [-6.0]])
    p, (delta0, sigma0) = nifti.activation_probability(z)
    assert p[20000:20500].min() > 0.99
    assert np.median(p[:20000]) < 0.01 and p[-1] == 0
    assert abs(delta0) < 0.1 and abs(sigma0 - 1) < 0.1
    assert ((0 <= p) & (p <= 1)).all()


def test_an_unknown_option_of_image_lists_its_options(tiny, tmp_path):
    """An unknown option of .image tells the options there are (a
    KeyError on --name, which had no form, before)."""
    tiny._handle_dot_command(f".image {tmp_path / 'z.nii.gz'} --zoom 2")
    out = _output(tiny)
    assert "Unknown option --zoom" in out and "--name NAME" in out


def test_a_glass_brain_from_0_does_not_draw_the_voxels_of_0():
    """The glass brain of a map thresholded at 0, as a map of
    probabilities is, draws its voxels of 0 in no colour, not the box of
    the image in the lowest colour of its colormap."""
    import matplotlib
    from matplotlib.image import imread

    data = np.zeros((40, 48, 40))
    data[15:25, 20:28, 15:25] = 0.5
    image = nib.Nifti1Image(data, np.diag([4.0, 4, 4, 1]) + np.array(
        [[0, 0, 0, -80], [0, 0, 0, -110], [0, 0, 0, -70], [0, 0, 0, 0]]
    ))
    pixels = imread(io.BytesIO(nifti.render_png(image, threshold=0)))[..., :3]
    lowest = np.array(matplotlib.colormaps["plasma"](0.0)[:3])
    near = np.abs(pixels - lowest).max(axis=-1) < 0.05
    assert near.mean() < 0.01
