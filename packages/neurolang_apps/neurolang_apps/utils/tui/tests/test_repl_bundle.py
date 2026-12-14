"""Tests for the engines, their credits and the words of the REPL page, which
``doc/make_repl_bundle.py`` gives ``serve_repl``."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[6] / "doc" / "make_repl_bundle.py"


@pytest.fixture
def bundle():
    spec = importlib.util.spec_from_file_location("make_repl_bundle", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_words_the_page_highlights_are_those_of_the_terminal(
    bundle, tmp_path
):
    import json

    from neurolang_apps.utils import query_highlight

    bundle.write_highlight_words(tmp_path)
    words = json.loads((tmp_path / "highlight.json").read_text())
    assert set(words["datalog_keywords"]) == query_highlight.DATALOG_KEYWORDS
    assert set(words["datalog_operators"]) == query_highlight.DATALOG_OPERATORS
    assert "PROB" in words["datalog_keywords"]


def test_the_credits_name_each_source_of_an_engine(bundle):
    """The page's credits list what an engine has of the engines it
    extends: NeuroStore + tracts names NeuroStore, the atlases and the
    tractogram, each once."""
    texts = bundle.acknowledgements("neurostore_iit")
    assert len(texts) == len(set(texts))
    for source in ("NeuroStore", "Schaefer 2018", "Cognitive Atlas",
                   "SPECTER2", "MNI152 template", "IIT Human Brain Atlas",
                   "tract_querier"):
        assert any(source in text for text in texts), source


def test_the_engines_of_the_page_are_those_of_engines_yaml_with_a_label(
    bundle
):
    """engines.yaml names the engines of the page and their labels, an
    engine's own: neurosynth_tracts, which extends neurosynth, has none."""
    import yaml

    engines = yaml.safe_load(bundle.ENGINES_YAML.read_text())["engines"]
    assert bundle.ENGINES == tuple(
        name for name, entry in engines.items() if "label" in (entry or {}))
    assert bundle.LABELS["neurosynth_disconnectome7t"] == (
        "Neurosynth + 7 T tracts")
    assert "neurosynth_tracts" not in bundle.ENGINES
