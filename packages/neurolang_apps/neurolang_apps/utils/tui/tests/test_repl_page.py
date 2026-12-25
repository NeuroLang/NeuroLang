"""Run the tests of the model of the REPL page in the browser with Node."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from neurolang_apps.utils import query_highlight, sparql_endpoint

JS_TESTS = sorted((Path(__file__).parent / "js").glob("*.test.mjs"))

# Lines of queries whose fragments the page's highlighting must give as the
# terminal's does.
HIGHLIGHTED = [
    "ans(s, p) :- PROB[a(s)] = p, (p > 0.5), ~b(s, 'x')",
    "% the studies (all) of 'pain'",
    "a(s, '50%') % note",
    "`a%b`(s), <http://a.org/b%20c>(s, <http://a.org/d%20e>), (s < 3) % note",
    "a(s), `b % c",
    "q(x) \u2190 r(x) \u2227 \u00acs(x)",
    "naïve(é) :- x == 1.5e-3, 'open",
    "p(x) :- AGGREGATE[x](q(x, y) @ count(y)) = n // r(n)",
    "",
]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_the_table_and_history_models_of_the_page_pass_their_tests(tmp_path):
    fixtures = tmp_path / "highlight.json"
    fixtures.write_text(json.dumps({
        "words": query_highlight.word_sets(),
        "lines": [
            {"line": line,
             "tokens": [list(t) for t in query_highlight.tokens(line)]}
            for line in HIGHLIGHTED
        ],
    }))
    result = subprocess.run(
        ["node", "--test", *map(str, JS_TESTS)], capture_output=True, text=True,
        env={**os.environ, "HIGHLIGHT_FIXTURES": str(fixtures)},
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr


ROOT = Path(__file__).resolve().parents[6]


def test_the_links_of_the_page_point_at_headings_of_the_tutorial():
    """
    The page links its keywords to the sections of the Datalog tutorial; the
    anchors are the ids docutils makes of the headings, so a renamed heading
    shows here rather than in a link that goes nowhere.
    """
    nodes = pytest.importorskip("docutils.nodes")
    lines = (ROOT / "doc" / "tutorial_datalog.rst").read_text().splitlines()
    headings = [
        above for above, line in zip(lines, lines[1:])
        if above.strip() and line and set(line) <= set("=-~^\"'`#*+")
        and len(line) >= len(above.rstrip())
    ]
    ids = {nodes.make_id(heading) for heading in headings}
    docs = (ROOT / "doc" / "_static" / "repl" / "docs.js").read_text()
    anchors = re.findall(r"\$\{DATALOG\}#([\w-]+)", docs)
    assert len(anchors) >= 8
    assert set(anchors) <= ids, sorted(set(anchors) - ids)


def test_the_file_picker_of_upload_data_offers_gzipped_images():
    """
    Safari's and macOS's pickers (some GTK ones too) match the last
    extension of a file only: ``.nii.gz`` alone in ``accept`` greys out
    ``mask.nii.gz``, so the plain ``.gz`` stays (the server refuses a
    ``.gz`` that is neither a table nor an image, saying so).
    """
    page = (ROOT / "doc" / "_static" / "repl" / "index.html").read_text()
    picker = re.search(r'<input id="upload-file"[^>]*accept="([^"]*)"', page)
    accepted = set(picker.group(1).split(","))
    assert {".csv", ".tsv", ".gz", ".nii", ".nii.gz"} <= accepted, accepted


def _js_list(text, name):
    """The strings of the array *name* of a JavaScript object literal."""
    array = re.search(rf"{name}: \[(.*?)\]", text, re.S).group(1)
    return set(re.findall(r'"((?:[^"\\]|\\.)*)"', array))


def test_the_default_words_of_the_page_are_those_of_the_grammar():
    """highlight.js keeps the words of the grammar until highlight.json is
    loaded: they are those query_highlight derives from the grammar."""
    script = (ROOT / "doc" / "_static" / "repl" / "highlight.js").read_text()
    defaults = script.split("export const DATALOG_DEFAULTS", 1)[1]
    words = query_highlight.word_sets()
    assert _js_list(defaults, "datalog_keywords") == set(
        words["datalog_keywords"]
    )
    assert _js_list(defaults, "datalog_operators") == set(
        words["datalog_operators"]
    )


# The words of the grammar that are no construct to document: values and
# the separators of other constructs.
NOT_CONSTRUCTS = {"True", "False", "lambda", "st"}


def test_every_construct_of_the_grammar_has_a_topic():
    """The page explains each keyword of the grammar that is a construct,
    and no topic is about a word the grammar does not have."""
    docs = (ROOT / "doc" / "_static" / "repl" / "docs.js").read_text()
    topics = docs.split("export const TOPICS = {", 1)[1].split("\n};", 1)[0]
    words = set(re.findall(r'^  "?([^":]+|:-)"?: \[', topics, re.M))
    keywords = query_highlight.DATALOG_KEYWORDS
    assert keywords - NOT_CONSTRUCTS <= words, sorted(
        keywords - NOT_CONSTRUCTS - words
    )
    assert words <= keywords | query_highlight.DATALOG_OPERATORS, sorted(
        words - keywords - query_highlight.DATALOG_OPERATORS
    )


def test_no_form_of_the_page_is_inside_another():
    """A browser drops a form tag inside a form: its fields would join the
    outer form, and a script looking for it by id finds nothing."""
    from html.parser import HTMLParser

    class Forms(HTMLParser):
        def __init__(self):
            super().__init__()
            self.depth = 0
            self.nested = []

        def handle_starttag(self, tag, attrs):
            if tag == "form":
                if self.depth:
                    self.nested.append(dict(attrs).get("id"))
                self.depth += 1

        def handle_endtag(self, tag):
            if tag == "form":
                self.depth -= 1

    forms = Forms()
    forms.feed((ROOT / "doc" / "_static" / "repl" / "index.html").read_text())
    assert forms.nested == []


def test_the_sparql_settings_of_the_page_are_those_of_the_server():
    """The page asks an endpoint as the server does: the same formats, in
    order of weight, and the same time to answer."""
    settings = yaml.safe_load(
        (ROOT / "doc" / "_static" / "repl" / "settings.yaml").read_text()
    )["sparql"]
    assert settings["formats"] == sparql_endpoint.EXTENSIONS
    assert settings["timeout_s"] == sparql_endpoint.DEFAULTS["timeout"]


def test_the_presets_of_the_endpoint_form_have_what_it_fills_in():
    """Each preset gives the form's fields, and a description the assistant
    reads whole (it keeps ``ontology.description_chars`` characters)."""
    from neurolang_apps.utils.llm.config import DEFAULTS

    presets = yaml.safe_load(
        (ROOT / "doc" / "_static" / "repl" / "settings.yaml").read_text()
    )["sparql"]["presets"]
    assert presets
    for preset in presets.values():
        assert set(preset) - {"templates"} == {
            "label", "url", "query", "description", "live"
        }
        assert preset["url"].startswith("https://")
        assert preset["query"].lstrip().startswith(("PREFIX", "CONSTRUCT"))
        assert isinstance(preset["live"], bool)
        assert 0 < len(preset["description"]) <= DEFAULTS["ontology"]["description_chars"]
        sparql_endpoint.template_relations(
            {"templates": preset.get("templates", {})}
        )  # the templates a preset trusts are valid


def test_the_presets_are_bgee_uberon_mesh_wikidata_and_the_page_reads_the_servers():
    """The page offers the presets of settings.yaml, unless the server's
    ``bundle.json`` (the admin console's list) gives its own."""
    page = ROOT / "doc" / "_static" / "repl"
    presets = yaml.safe_load((page / "settings.yaml").read_text())[
        "sparql"]["presets"]
    assert {p["url"] for p in presets.values()} == {
        "https://www.bgee.org/sparql/",
        "https://ubergraph.apps.renci.org/sparql",
        "https://id.nlm.nih.gov/mesh/sparql",
        "https://query.wikidata.org/sparql",
    } and all(p["live"] for p in presets.values())
    script = (page / "repl.js").read_text()
    assert "bundle.presets ?? Object.values(SETTINGS.sparql.presets)" in script
