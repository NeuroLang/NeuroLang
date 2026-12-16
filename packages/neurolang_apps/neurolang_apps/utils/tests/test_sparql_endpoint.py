"""Ontologies from a SPARQL endpoint (sparql_endpoint), with the endpoint
answered here: the tests reach no address."""
import email.message
import io
import re
import textwrap
from urllib.error import HTTPError
from pathlib import Path
from urllib.parse import parse_qs

import pytest
import rdflib
import yaml

from neurolang.frontend import NeurolangPDL
from neurolang_apps.utils import engine_registry, sparql_endpoint
from neurolang_apps.utils.sparql_endpoint import (
    DEFAULTS, DEFAULTS_FILE, EndpointError, QueryRefused, construct_query,
    fetch_triples, reply,
)

ENDPOINT = "https://example.org/sparql"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
EX = "http://example.org/"
TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
CLASS = "http://www.w3.org/2002/07/owl#Class"
# What classes_under gives: the classes, typed, and their superclasses.
TRIPLES = "".join(
    f"<{EX}{c}> <{TYPE}> <{CLASS}> .\n"
    for c in ("Employee", "Manager", "Intern")
).encode() + (
    f"<{EX}Manager> <{RDFS}subClassOf> <{EX}Employee> .\n"
    f"<{EX}Intern> <{RDFS}subClassOf> <{EX}Employee> .\n"
).encode()


class Reply(io.BytesIO):
    def __init__(self, data, kind):
        super().__init__(data)
        self.headers = email.message.Message()
        self.headers["Content-Type"] = kind


@pytest.fixture
def endpoint(monkeypatch):
    """The endpoint: it answers each request with ``answer["data"]``, of
    the type ``answer["kind"]``, and keeps the requests."""
    answer = {"data": TRIPLES, "kind": "application/n-triples",
              "requests": []}

    def urlopen(request, timeout):
        answer["requests"].append((request, timeout))
        return Reply(answer["data"], answer["kind"])

    monkeypatch.setattr(sparql_endpoint, "urlopen", urlopen)
    return answer


def _query(request):
    return parse_qs(request.data.decode())["query"][0]


@pytest.mark.parametrize("entry, expected", [
    ({"query": "CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o } LIMIT 5"},
     "CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o } LIMIT 5"),
    ({"graph": f"{EX}g"}, f"GRAPH <{EX}g>"),
    ({"classes_under": f"{EX}Employee"}, f"rdfs:subClassOf* <{EX}Employee>"),
])
def test_the_query_of_an_entry(entry, expected):
    assert expected in construct_query({"endpoint": ENDPOINT, **entry})


def test_classes_under_gives_the_properties_of_the_classes(tmp_path):
    """The query, run on a graph as Ubergraph's: the classes under the root
    and the properties they have, labelled, no other property."""
    obo = "http://purl.obolibrary.org/obo/"
    part_of, other = f"{obo}BFO_0000050", f"{obo}RO_0002202"
    graph = rdflib.Graph()
    for subject, predicate, value in [
        (f"{obo}UBERON_1", f"{RDFS}subClassOf", f"{obo}UBERON_2"),
        (f"{obo}UBERON_1", part_of, f"{obo}UBERON_3"),
        (f"{obo}UBERON_4", other, f"{obo}UBERON_3"),  # not under the root
        (part_of, TYPE, "http://www.w3.org/2002/07/owl#ObjectProperty"),
        (other, TYPE, "http://www.w3.org/2002/07/owl#ObjectProperty"),
    ]:
        graph.add((rdflib.URIRef(subject), rdflib.URIRef(predicate),
                   rdflib.URIRef(value)))
    graph.add((rdflib.URIRef(part_of), rdflib.RDFS.label,
               rdflib.Literal("part of")))
    graph.add((rdflib.URIRef(obo + "UBERON_1"), rdflib.RDFS.label,
               rdflib.Literal("brain")))
    entry = {"endpoint": ENDPOINT, "classes_under": f"{obo}UBERON_2"}
    triples = graph.query(construct_query(entry)).graph
    path = tmp_path / "triples.nt"
    triples.serialize(path, format="nt")
    nl = NeurolangPDL()
    nl.load_ontology(path, names="label")
    assert set(nl.ontology_names[1].values()) == {"bfo_part_of"}


@pytest.mark.parametrize("entry", [{}, {"graph": "g", "query": "q"}])
def test_an_endpoint_is_never_read_whole(entry):
    with pytest.raises(EndpointError, match="never read whole"):
        construct_query({"endpoint": ENDPOINT, **entry})


def test_the_triples_are_fetched_once(endpoint, tmp_path):
    entry = {"endpoint": ENDPOINT, "graph": f"{EX}g"}
    path = fetch_triples(entry, tmp_path)
    assert path.suffix == ".nt" and path.read_bytes() == TRIPLES
    (request, timeout), = endpoint["requests"]
    assert request.full_url == ENDPOINT and request.get_method() == "POST"
    assert f"GRAPH <{EX}g>" in _query(request)
    assert "application/n-triples" in request.get_header("Accept")
    assert timeout == DEFAULTS["timeout"]
    assert fetch_triples(entry, tmp_path) == path  # from the cache
    assert len(endpoint["requests"]) == 1
    fetch_triples({**entry, "graph": f"{EX}h"}, tmp_path)  # another query
    assert len(endpoint["requests"]) == 2


def test_a_turtle_reply_is_counted_by_rdflib(endpoint, tmp_path):
    endpoint["data"] = (
        f"@prefix ex: <{EX}> . @prefix rdfs: <{RDFS}> .\n"
        "ex:A rdfs:subClassOf ex:B . ex:C rdfs:subClassOf ex:B .\n"
    ).encode()
    endpoint["kind"] = "text/turtle"
    entry = {"endpoint": ENDPOINT, "graph": "g", "max_triples": 1}
    with pytest.raises(EndpointError, match="gives 2 triples"):
        fetch_triples(entry, tmp_path)
    assert fetch_triples({**entry, "max_triples": 2}, tmp_path).suffix == (
        ".ttl"
    )


def test_rdf_xml_called_plain_text_is_read_as_rdf_xml(endpoint, tmp_path):
    """The MeSH endpoint of the NLM answers RDF/XML as text/plain."""
    endpoint["data"] = (
        f'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description rdf:about="{EX}A">'
        f'<rdf:type rdf:resource="{EX}B"/></rdf:Description></rdf:RDF>'
    ).encode()
    endpoint["kind"] = "text/plain"
    entry = {"endpoint": ENDPOINT, "graph": "g", "max_triples": 1}
    assert fetch_triples(entry, tmp_path).suffix == ".rdf"
    endpoint["data"] = TRIPLES  # N-Triples are still N-Triples
    assert fetch_triples({"endpoint": ENDPOINT, "graph": "h"},
                         tmp_path).suffix == ".nt"
    endpoint["data"] = b"\xef\xbb\xbf \n" + (
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/>'
    ).encode()
    assert fetch_triples({"endpoint": ENDPOINT, "graph": "i"},
                         tmp_path).suffix == ".rdf"  # after a BOM


@pytest.mark.parametrize("starts", ["<?xml", [1]])
def test_xml_starts_is_a_list_of_strings(endpoint, tmp_path, starts):
    endpoint["kind"] = "text/plain"
    entry = {"endpoint": ENDPOINT, "graph": "g", "xml_starts": starts}
    with pytest.raises(EndpointError, match="xml_starts is a list"):
        fetch_triples(entry, tmp_path)


@pytest.mark.parametrize("limits, kind, message", [
    ({"max_triples": 1}, "application/n-triples",
     "over the 1 of max_triples"),
    ({"max_megabytes": 1e-5}, "application/n-triples", "max_megabytes"),
    ({}, "text/html", "answered text/html, not RDF triples"),
])
def test_a_reply_is_refused(endpoint, tmp_path, limits, kind, message):
    endpoint["kind"] = kind
    entry = {"endpoint": ENDPOINT, "graph": "g", **limits}
    with pytest.raises(EndpointError, match=re.escape(message)):
        fetch_triples(entry, tmp_path)
    assert list(tmp_path.iterdir()) == []  # nothing kept


def test_an_engine_loads_the_triples_of_an_endpoint(endpoint, tmp_path):
    nl = NeurolangPDL()
    nl.add_tuple_set([(f"{EX}m1",)], name="Manager")
    entry = {"endpoint": ENDPOINT, "classes_under": f"{EX}Employee"}
    engine_registry.load_ontology_entry(nl, entry, tmp_path, "my_engine")
    assert set(nl.execute_datalog_program("ans(x) :- Employee(x)")) == {
        (f"{EX}m1",)
    }
    assert list((tmp_path / "my_engine" / "sparql").iterdir())
    assert engine_registry.ontology_sources([entry]) == [
        f"{ENDPOINT} (classes_under: {EX}Employee)"
    ]


def test_the_docs_quote_the_defaults():
    docs = Path(__file__).parents[5] / "doc" / "engine_configuration.rst"
    if not docs.exists():  # not a checkout
        return
    block = docs.read_text().split("\n   max_triples:", 1)[1]
    block = "   max_triples:" + block.split("\n\n", 1)[0]
    quoted = yaml.safe_load(textwrap.dedent(block))
    assert quoted == DEFAULTS == yaml.safe_load(DEFAULTS_FILE.read_text())


def test_the_environment_sets_the_rows_of_a_live_relation(monkeypatch):
    """The admin console of a REPL server sets max_rows in its sessions;
    an entry's own still holds."""
    from neurolang_apps.utils.sparql_endpoint import MAX_ROWS_ENV, limits_of

    monkeypatch.delenv(MAX_ROWS_ENV, raising=False)
    assert limits_of({})["max_rows"] == DEFAULTS["max_rows"]
    monkeypatch.setenv(MAX_ROWS_ENV, "7")
    assert limits_of({})["max_rows"] == 7
    assert limits_of({"max_rows": 3})["max_rows"] == 3
    monkeypatch.setenv(MAX_ROWS_ENV, "many")
    with pytest.raises(sparql_endpoint.EndpointError, match=MAX_ROWS_ENV):
        limits_of({})


ASKED = {"endpoint": ENDPOINT, "graph": f"{EX}g"}


def test_the_user_agent_is_sent_and_an_entry_changes_it(endpoint):
    reply(ASKED, "q", "text/plain")
    reply({**ASKED, "user_agent": "lab-bot/1"}, "q", "text/plain")
    first, second = (r for r, _ in endpoint["requests"])
    assert first.get_header("User-agent") == DEFAULTS["user_agent"]
    assert second.get_header("User-agent") == "lab-bot/1"


def busy(monkeypatch, endpoint, statuses, retry_after="7"):
    """The endpoint answers each of *statuses* (HTTP errors) before its
    reply; the sleeps are kept, not waited."""
    slept = []
    monkeypatch.setattr(sparql_endpoint, "sleep", slept.append)
    ok = sparql_endpoint.urlopen
    codes = list(statuses)

    def urlopen(request, timeout):
        if codes:
            headers = email.message.Message()
            if retry_after is not None:
                headers["Retry-After"] = retry_after
            raise HTTPError(ENDPOINT, codes.pop(0), "Busy", headers, None)
        return ok(request, timeout)

    monkeypatch.setattr(sparql_endpoint, "urlopen", urlopen)
    return slept


@pytest.mark.parametrize("status", [429, 503])
def test_a_busy_endpoint_is_asked_again_after_its_retry_after(
    endpoint, monkeypatch, status
):
    slept = busy(monkeypatch, endpoint, [status, status])
    kind, data, headers = reply(ASKED, "q", "application/n-triples")
    assert data == TRIPLES and slept == [7.0, 7.0]


def test_the_retry_after_is_capped_and_the_retries_are_limited(
    endpoint, monkeypatch
):
    slept = busy(monkeypatch, endpoint, [429] * 3, retry_after="3600")
    with pytest.raises(EndpointError, match="HTTP 429.*after 3 requests"):
        reply(ASKED, "q", "application/n-triples")
    assert slept == [DEFAULTS["retry_after_max"]] * DEFAULTS["retries"]


def test_a_busy_endpoint_that_gives_no_retry_after_is_not_asked_again(
    endpoint, monkeypatch
):
    slept = busy(monkeypatch, endpoint, [503], retry_after=None)
    with pytest.raises(HTTPError):
        reply(ASKED, "q", "application/n-triples")
    assert slept == []


@pytest.mark.parametrize("status, error", [
    (400, QueryRefused), (413, QueryRefused), (414, QueryRefused),
    (422, QueryRefused), (500, QueryRefused), (404, HTTPError),
    (502, HTTPError),
])
def test_only_a_refused_query_is_a_query_refused(
    endpoint, monkeypatch, status, error
):
    busy(monkeypatch, endpoint, [status])
    with pytest.raises(error) as raised:
        reply(ASKED, "q", "application/n-triples")
    assert isinstance(raised.value, QueryRefused) == (error is QueryRefused)


@pytest.mark.parametrize("retry_after", ["nan", "inf", "-5", "x"])
def test_a_retry_after_that_is_no_wait_is_not_asked_again(
    endpoint, monkeypatch, retry_after
):
    slept = busy(monkeypatch, endpoint, [429], retry_after=retry_after)
    with pytest.raises(HTTPError):
        reply(ASKED, "q", "application/n-triples")
    assert slept == []


@pytest.mark.parametrize("limits", [
    {"retries": -1}, {"retries": 1.5}, {"retry_after_max": -1},
    {"retry_after_max": "x"}, {"retry_statuses": 429},
    {"retry_statuses": ["429"]}, {"refused_statuses": "400"},
    {"row_cap_header": 3}, {"user_agent": None},
])
def test_the_limits_of_the_etiquette_are_checked(limits):
    entry = {"endpoint": ENDPOINT, **limits}
    with pytest.raises(EndpointError, match=next(iter(limits))):
        sparql_endpoint.check_live(entry, {})


def test_the_headers_of_the_reply_are_given(endpoint):
    endpoint["kind"] = "application/n-triples"
    kind, data, headers = reply(ASKED, "q", "application/n-triples")
    assert headers.get_content_type() == kind
