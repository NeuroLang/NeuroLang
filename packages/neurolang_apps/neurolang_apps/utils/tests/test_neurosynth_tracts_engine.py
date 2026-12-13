"""The engine ``neurosynth_tracts`` of engines.yaml: neurosynth and tracts,
on fake data (no download), and its example, uncinate_cogat.dl of
the engine tracts."""

import shutil
import warnings
from pathlib import Path
from unittest.mock import ANY, patch

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from neurolang.atlases import label_name
from neurolang.frontend.neurosynth_utils import StudyID
from neurolang_apps.utils import engine_registry

from .test_engines import _COGNITIVE_ATLAS_TASKS, FAKE_METADATA
from .test_tracts_engine import FAKE_LABELS

NS_INIT = "neurolang_apps.utils.engines.neurosynth.init"
TRACTS = "neurolang_apps.utils.engines.tracts.frontend"
EXAMPLE = (Path(__file__).parents[1] / "engines" / "tracts" / "examples"
           / "uncinate_cogat.dl")


def test_the_engine_is_neurosynth_and_tracts():
    cfg = engine_registry.get_engine_config("neurosynth_tracts")
    # both inits, neurosynth's first, given the options of neurosynth
    assert cfg["python_init"] == [NS_INIT, TRACTS]
    assert cfg["python_init_options"] == engine_registry.get_engine_config(
        "neurosynth")["python_init_options"]
    assert cfg["solver_mixins"] == [f"{TRACTS}:TractsCommandsMixin"]
    # the atlases keep the studies activating them and get their points
    schaefer = cfg["atlases"]["schaefer"]
    assert schaefer["activated"]["predicate_name"] == "schaefer_activated"
    assert schaefer["points"]["predicate_name"] == "schaefer_points"
    # mni_atlases, a base of both, is merged once
    assert cfg["datalog_init"].count(
        "schaefer_label(l) :- schaefer(l, r)") == 1
    assert cfg["requires_mni_mask"]
    assert "study_abstracts" in cfg["text_embeddings"]
    predicates = engine_registry.get_predicates("neurosynth_tracts")
    assert {"peak_reported", "term_in_study_tfidf", "schaefer_activated",
            "schaefer_points"} <= set(predicates)


def test_the_streamlines_joining_regions_are_streamlines():
    """The streamlines between two parcels, ans(s, l1, l2), are of the sort
    streamline, which .view draws as streamlines, not as a network."""
    from neurolang.frontend import NeurolangPDL
    from neurolang_apps.utils.tui import nifti
    from neurolang_apps.utils.tui.provenance import column_sorts

    program = (
        "end_near(s, e, l) :- endpoint_point(s, e, x, y, z), "
        "schaefer_points(a, b, c, l), (euclidean(x, y, z, a, b, c) <= 2)\n"
        "connects(s, l1, l2) :- end_near(s, 0, l1), end_near(s, 1, l2), "
        "(l1 != l2)\n"
        "ans(s, l1, l2) :- connects(s, l1, l2)"
    )
    (sorts,) = column_sorts(
        NeurolangPDL(), "neurosynth_tracts", program
    ).values()
    assert [sort.sort for sort in sorts] == [
        nifti.STREAMLINE_SORT, "label", "label"
    ]
    frame = pd.DataFrame({"s": [1], "l1": ["a"], "l2": ["b"]})
    assert nifti.streamline_column(frame, sorts, integers=False) == "s"


# The frontal end of one more left uncinate, the only one near a parcel
# of its own (3 of FAKE_LABELS), and the voxel of that parcel.
LONE_END = (-20.0, 48.0, -4.0)
LONE_VOXEL = (20, 74, 18)


@pytest.fixture
def files(tmp_path):
    """The atlas and colour LUT of the uncinate's tests of the engine, and
    their streamlines with 21 more left uncinates (positions 16 to 36): 20
    copies of the designed one, shifted by less than 1 mm, and one whose
    frontal end is LONE_END."""
    pytest.importorskip("neurolang_apps.utils.engines.tracts")
    from neurolang_apps.utils.engines.tracts.tests import uncinate_files

    uncinate_files.write_files(tmp_path)
    temporal, insula, frontal = uncinate_files.DESIGNED["uncinate"][0]
    extra = [
        [temporal, insula, (frontal[0] + 0.04 * k,) + frontal[1:]]
        for k in range(20)
    ] + [[temporal, insula, LONE_END]]
    tractogram = nib.streamlines.Tractogram(
        uncinate_files.streamlines()
        + [uncinate_files.polyline(w) for w in extra],
        affine_to_rasmm=np.eye(4),
    )
    nib.streamlines.save(tractogram, str(tmp_path / "tracts.trk"))
    nib.streamlines.save(tractogram, str(tmp_path / "tracts.tck"))
    return uncinate_files


def expected(files, side):
    """The uncinates of a side, the designed ones and the extra ones."""
    return files.expected(side) | (
        set(range(16, 37)) if side == "left" else set())


@pytest.fixture
def engine_name():
    return "neurosynth_tracts"


@pytest.fixture
def engine(tmp_path, files, monkeypatch, engine_name):
    """The engine on three studies, 1001 with a peak in front of the left
    uncinate, 1002 of the right one and 1003 at LONE_END, and atlases of the
    space of the uncinate's files whose regions are its hemispheres, 1 the
    left one, but for the voxel of region 3, 6 mm away from region 1."""
    volume = np.zeros(files.SHAPE, dtype=np.int16)
    volume[:files.SHAPE[0] // 2] = 1
    volume[files.SHAPE[0] // 2 + 1:] = 2
    i, j, k = LONE_VOXEL
    volume[i - 3:i + 4, j - 3:j + 4, k - 3:k + 4] = 0
    volume[LONE_VOXEL] = 3
    path = tmp_path / "hemispheres.nii.gz"
    nib.save(nib.Nifti1Image(volume, files.AFFINE), path)
    for name, labels in FAKE_LABELS.items():
        monkeypatch.setitem(
            engine_registry._ATLAS_REGISTRY[name], "fetch",
            lambda labels=labels, **kwargs: {
                "maps": str(path), "labels": list(labels[:4])},
        )
    peaks = pd.DataFrame({
        "id": [1001, 1002, 1003], "x": [-20.0, 20.0, LONE_END[0]],
        "y": [40.0, 40.0, LONE_END[1]], "z": [-5.0, -5.0, LONE_END[2]],
        "space": ["MNI", "MNI", "MNI"],
    })
    terms = pd.DataFrame({
        "id": [StudyID(1001), StudyID(1002)],
        "term": ["memory", "language"], "tfidf": [0.5, 0.3],
    })
    mask = nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.uint8), np.eye(4))
    if engine_name == "neurosynth_iit":
        # where the engine finds the whole-brain tractogram: no download
        target = tmp_path / "data" / "tracts" / "iit"
        target.mkdir(parents=True)
        shutil.copy(tmp_path / "tracts.tck", target / "IIT3mean.tck")
        # the atlas the engine downloads, and its colour LUT, read from the
        # data directory
        fs = tmp_path / "data" / "tracts" / "fs"
        fs.mkdir()
        shutil.copy(tmp_path / "labels.nii.gz",
                    fs / "IIT3mean_desikan_2009.nii.gz")
        shutil.copy(tmp_path / "lut.txt", fs / "FreeSurferColorLUT.txt")
        monkeypatch.chdir(tmp_path / "data")
    with patch(f"{NS_INIT}.fetch_neurosynth_peak_data", return_value=peaks), \
            patch(f"{NS_INIT}.get_ns_term_study_associations",
                  return_value=terms), \
            patch(f"{NS_INIT}.fetch_cortical_atlas",
                  return_value=nib.Nifti1Image(
                      np.zeros((4, 4, 4), dtype=np.int16), np.eye(4))
                  ) as fetch_cortical_atlas, \
            patch(f"{NS_INIT}.fetch_cognitive_atlas_tasks",
                  return_value=_COGNITIVE_ATLAS_TASKS), \
            patch(f"{NS_INIT}.fetch_study_metadata",
                  return_value=FAKE_METADATA), \
            patch.object(engine_registry, "_resolve_mask",
                         return_value=mask):
        built = engine_registry.build_engine(engine_name, tmp_path / "data")
        # the atlas of the engine's options is the one fetched
        fetch_cortical_atlas.assert_called_once_with(
            ANY, engine_registry.get_engine_config(
                engine_name)["python_init_options"]["cortical_atlas"])
        yield built


def rows(result):
    frame = result.as_pandas_dataframe()
    return set(frame.itertuples(index=False, name=None))


def test_the_engine_has_both(engine):
    from ..engines.tracts import vocabulary_predicates as predicates
    from ..engines.tracts.frontend import TractsCommandsMixin

    assert isinstance(engine.program_ir, TractsCommandsMixin)
    symbols = set(engine.symbols)
    # neurosynth's relations and rules, the atlases' studies and points,
    # and the vocabulary of tractography
    assert {"peak_reported", "term_in_study", "similar_study",
            "schaefer_activated", "schaefer_points", "cogat_term"} <= symbols
    assert set(predicates()) <= symbols


def example(directory, side="left"):
    """uncinate_cogat.dl, reading the files of *directory*, for *side*."""
    if not EXAMPLE.exists():
        pytest.skip(f"{EXAMPLE} not found (an installed package)")
    text = EXAMPLE.read_text()
    for name, path in (
        ('"wmparc.mgz"', directory / "labels.nii.gz"),
        ('"FreeSurferColorLUT.txt"', directory / "lut.txt"),
        ('"whole_brain_MNI.trk"', directory / "tracts.trk"),
    ):
        assert name in text
        text = text.replace(name, f'"{path}"')
    return text.replace('uncinate(x, "left")', f'uncinate(x, "{side}")')


@pytest.mark.parametrize("side, study", [("left", 1001), ("right", 1002)])
def test_the_example_runs_to_the_studies(engine, files, tmp_path, side,
                                         study):
    """The example, its texts compared by a fake similarity (SPECTER2 is
    not there). Indexed by the Schaefer atlas too, which has no terms, the
    uncinate is that of uncinate.dl; its ends are in the parcel of its
    hemisphere, which the study of that side activates. On the left, the
    parcel 3 near 1 of the 46 ends, fewer than 5 %, is not one of the
    uncinate's, nor is 1003, which activates it only."""
    def query_similarity(q: str, s: int) -> float:
        return 1.
    engine.add_symbol(query_similarity, name="query_similarity")
    program = example(tmp_path, side)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # magic sets bind the definitions of similar_study, though the
        # vocabulary of the uncinate is not rewritten whole
        result = engine.execute_datalog_program(program)
    assert result.columns == ("t", "p")
    # the pairs of points within 3 mm are computed with a tree
    assert not [w for w in caught if "euclidean" in str(w.message)]
    assert {x for x, in rows(engine.execute_datalog_program(
        f'ans(x) :- uncinate(x, "{side}")'))} == expected(files, side)
    names = [label_name(n) for n in FAKE_LABELS["schaefer"]]
    parcel = names[1 if side == "left" else 2]
    ends = rows(engine.execute_datalog_program(
        "ans(n, c) :- uf_parcel_ends(n, c)"))
    assert ends == ({(parcel, 45), (names[3], 1)} if side == "left" else
                    {(parcel, 4)})
    assert rows(engine.execute_datalog_program(
        "ans(n) :- uf_parcel(n)")) == {(parcel,)}
    assert rows(engine.execute_datalog_program(
        "ans(s) :- uf_parcel(n), schaefer_activated(n, s)")) == {(study,)}


def test_the_example_parses():
    from neurolang.frontend.datalog.standard_syntax import parser

    if not EXAMPLE.exists():
        pytest.skip(f"{EXAMPLE} not found (an installed package)")
    program = parser(EXAMPLE.read_text())
    heads = {
        f.consequent.functor.name for f in program.formulas
        if hasattr(f, "consequent")
    }
    assert {"uncinate", "uf_parcel", "uf_study", "cogat_concept",
            "concept_definition", "about", "p_concept_given_uf"} <= heads


def test_the_example_is_a_question_of_the_assistant():
    from neurolang.frontend.datalog.standard_syntax import parser
    from neurolang_apps.utils.llm.examples import load_examples

    bank = load_examples("neurosynth_tracts")
    assert bank[:-1] == load_examples("neurosynth")
    question = bank[-1]
    assert "uncinate" in question.question
    parser(question.queries["datalog"])


def test_the_engine_of_the_page_loads_the_tractogram_and_the_bundles():
    cfg = engine_registry.get_engine_config("neurosynth_iit")
    # neurosynth_tracts, then the commands that load the tractogram and the
    # wmparc, index the one by the other and import the bundles
    assert cfg["python_init"] == [NS_INIT, TRACTS]
    assert cfg["datalog_init"].rstrip().splitlines()[-4:] == [
        '.load_tractogram("iit", "tracts/iit/IIT3mean.tck", '
        'space="MNI152")',
        '.load_atlas("fs", "tracts/fs/IIT3mean_desikan_2009.nii.gz", '
        '"tracts/fs/FreeSurferColorLUT.txt", kind="freesurfer", '
        'space="MNI152")',
        '.index_tracts("iit", "fs")',
        '.import("bundles/freesurfer_queries.dl")',
    ]
    # the tractogram and the atlas are downloaded, with the checksum of each
    # file, into tracts/iit and tracts/fs
    assert [(d["name"] if "name" in d else d["url"].rsplit("/", 1)[-1],
             d["dest"]) for d in cfg["downloads"]] == [
        ("IIT3mean.tck", "tracts/iit"),
        ("IIT3mean_desikan_2009.nii.gz", "tracts/fs"),
        ("FreeSurferColorLUT.txt", "tracts/fs")]
    assert all(len(d["md5"]) == 32 for d in cfg["downloads"])
    assert cfg["tractogram"] == {
        "path": "tracts/iit/IIT3mean.tck", "subsample": 15000, "step": 3,
        "seed": 0}
    assert cfg["downloads"][0]["md5"] == "6e9703e4e331cfb26f3eb2e29526e225"
    # the same studies as neurosynth: the same embeddings' cache key
    assert cfg["text_embeddings"] == engine_registry.get_engine_config(
        "neurosynth")["text_embeddings"]


@pytest.mark.parametrize("engine_name", ["neurosynth_iit"])
def test_the_engine_of_the_page_has_the_bundles_over_the_wmparc(
    engine, files
):
    """The tractogram is loaded and indexed by the wmparc (a designed one
    here, as the engine downloads it) and the uncinate of tract_querier
    answers at the prompt, as in uncinate.dl."""
    atlases = rows(engine.execute_datalog_program("ans(a) :- atlas(a)"))
    assert atlases == {("fs",)}
    assert {"uf", "af", "cst", "ilf", "ioff"} <= set(engine.symbols)
    for side in ("left", "right"):
        assert {x for x, in rows(engine.execute_datalog_program(
            f'ans(x) :- uf(x, "{side}")'))} == expected(files, side)
    # and the studies of Neurosynth are there
    assert rows(engine.execute_datalog_program(
        "ans(s) :- peak_reported(i, j, k, s)")) >= {(1001,), (1002,)}


def test_the_engine_of_the_page_has_its_own_questions():
    from neurolang_apps.utils.llm.examples import load_examples

    bank = load_examples("neurosynth_iit")
    assert bank[:-3] == load_examples("neurosynth_tracts")
    assert "uncinate" in bank[-3].question
    assert bank[-3].queries["datalog"] == \
        'ans(streamline) :- uf(streamline, "left")'
    # The regions at both ends of the bundle are an answer of their own.
    assert "ans[uf_end_regions]" in bank[-1].queries["datalog"]


def test_a_download_has_a_name_and_a_checksum(monkeypatch, tmp_path):
    """The URL of the IIT atlas has no file name: ``name`` gives it, and
    ``md5`` is the checksum nilearn's fetcher checks (the file is
    moved to its name)."""
    fetched = []
    monkeypatch.setattr(
        engine_registry, "_fetch_files",
        lambda directory, files, **kw: fetched.append((directory, files)))
    engine_registry._phase_downloads(
        {"downloads": [
            {"url": "https://osf.io/download/abc/", "name": "a.nii.gz",
             "md5": "0" * 32, "dest": "tracts/fs"},
            {"url": "https://x.org/b.txt", "dest": "tracts/fs"}]},
        tmp_path, "e")
    assert fetched == [
        (str(tmp_path / "tracts/fs"),
         [("a.nii.gz", "https://osf.io/download/abc/",
           {"md5sum": "0" * 32, "move": "a.nii.gz"})]),
        (str(tmp_path / "tracts/fs"), [("b.txt", "https://x.org/b.txt", {})]),
    ]
