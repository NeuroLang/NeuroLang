"""Live relations of a SPARQL endpoint (sparql_endpoint): the classes and
properties of its ontology are asked for at each query, from an endpoint
served here, which counts the requests."""
import json
import logging
import operator
import os
import threading
import time
from typing import AbstractSet, Tuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
import rdflib

from nl_expr.expressions import Constant, Symbol
from nl_expr.type_system import Unknown
from neurolang.confine import CONFINE_ENV, ConfinedError
from nl_expr.exceptions import NeuroLangException
from neurolang.frontend import NeurolangPDL
from neurolang_apps.utils import engine_registry, sparql_endpoint
from neurolang_apps.utils.sparql_endpoint import (
    DEFAULTS, EndpointError, EndpointFailure, LiveRelation, LiveSet,
    live_relations, live_endpoint_of, of_other_endpoint, prefixed, unite,
    union_members,
)
from neurolang_apps.utils.tui.session import open_session_scope

EX = "http://example.org/"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
OWL = "http://www.w3.org/2002/07/owl#"
XSD = "http://www.w3.org/2001/XMLSchema#"
# The ontology (CONSTRUCT) the endpoint gives: Manager is an Employee.
TBOX = (
    f"<{EX}Employee> <{RDF}type> <{OWL}Class> .\n"
    f"<{EX}Manager> <{RDF}type> <{OWL}Class> .\n"
    f"<{EX}Manager> <{RDFS}subClassOf> <{EX}Employee> .\n"
    f"<{EX}worksFor> <{RDF}type> <{OWL}ObjectProperty> .\n"
    f"<{EX}age> <{RDF}type> <{OWL}DatatypeProperty> .\n"
    f"<{EX}name> <{RDF}type> <{OWL}DatatypeProperty> .\n"
).encode()
# What the endpoint holds: a graph, which answers the SELECT queries (its
# VALUES too), with a language-tagged literal and an xsd:int.
DATA = rdflib.Graph()
for _cls, _members in {"Employee": ("e1", "e2"), "Manager": ("m1",)}.items():
    for _member in _members:
        DATA.add((rdflib.URIRef(EX + _member), rdflib.RDF.type,
                  rdflib.URIRef(EX + _cls)))
for _s, _p, _o in [
    ("e1", "worksFor", rdflib.URIRef(EX + "acme")),
    ("e2", "worksFor", rdflib.URIRef(EX + "globex")),
    ("m1", "worksFor", rdflib.URIRef(EX + "acme")),
    ("e1", "age", rdflib.Literal(31)),
    ("e1", "age", rdflib.Literal(32)),
    ("e2", "age", rdflib.Literal(52, datatype=rdflib.XSD.int)),
    ("e1", "name", rdflib.Literal("acme", lang="en")),
    ("e2", "name", rdflib.Literal("acme")),
]:
    DATA.add((rdflib.URIRef(EX + _s), rdflib.URIRef(EX + _p), _o))


def rdf11(graph):
    """*graph* as an RDF 1.1 store has it: a plain literal is an
    ``xsd:string`` (rdflib keeps them two terms)."""
    store = rdflib.Graph()
    for s, p, o in graph:
        if isinstance(o, rdflib.Literal) and o.language is None and (
            o.datatype is None
        ):
            o = rdflib.Literal(str(o), datatype=rdflib.XSD.string)
        store.add((s, p, o))
    return store


DATA11 = rdf11(DATA)


class Endpoint(BaseHTTPRequestHandler):
    """Answers a CONSTRUCT with the ontology and a SELECT from DATA, with
    rdflib, as an RDF 1.1 endpoint does. It keeps the SELECT queries."""

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        posted = parse_qs(self.rfile.read(length).decode())
        query = posted["query"][0]
        self.server.posts.append(posted)
        if getattr(self.server, "post_status", None):
            self.send_response(self.server.post_status)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", self.server.moved_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if query.lstrip().startswith(("CONSTRUCT", "PREFIX")):
            kind = "application/n-triples"
            body = getattr(self.server, "tbox", TBOX)
        elif "DISTINCT" in query and getattr(self.server, "rejects", False):
            self.server.rejected.append(query)
            self.send_response(self.server.rejects)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        elif "DISTINCT" in query and getattr(self.server, "drops", False):
            self.close_connection = True  # no answer at all
            return
        elif "DISTINCT" in query and getattr(self.server, "slow", False):
            time.sleep(self.server.slow)
            return
        elif getattr(self.server, "broken", False):
            self.send_error(500)  # every SELECT
            return
        elif getattr(self.server, "busy", False):
            self.send_response(self.server.busy)  # every SELECT, to retry
            self.send_header("Retry-After", "2")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        elif getattr(self.server, "stalls", False):
            time.sleep(self.server.stalls)  # every SELECT, no answer
            return
        elif getattr(self.server, "fail", False) and "label" in query:
            self.send_error(500)
            return
        elif getattr(self.server, "reply_json", None):
            self.server.selects.append(query)
            kind = "application/sparql-results+json"
            body = self.server.reply_json
        elif getattr(self.server, "canned", None) and "SERVICE" in query:
            self.server.selects.append(query)  # rdflib has no such service
            kind = "application/sparql-results+json"
            body = self.server.canned(query)
        else:
            asked = "labels" if f"<{RDFS}label>" in query else "selects"
            getattr(self.server, asked).append(query)
            kind = "application/sparql-results+json"
            data = getattr(self.server, "data", None)
            body = (DATA11 if data is None else rdf11(data)).query(
                query
            ).serialize(format="json")
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        if getattr(self.server, "row_cap", None):
            self.send_header("X-SPARQL-MaxRows", str(self.server.row_cap))
        for name, value in getattr(self.server, "extra_headers", {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # where a redirection of the POST leads
        self.server.gets.append(parse_qs(urlparse(self.path).query))
        body = b'{"results": {"bindings": []}}'
        self.send_response(200)
        self.send_header("Content-Type", "application/sparql-results+json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    server.selects = []
    server.labels = []
    server.rejected = []
    server.posts = []
    server.gets = []
    server.moved_to = None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.url = f"http://127.0.0.1:{server.server_port}/sparql"
    yield server
    server.shutdown()
    server.server_close()


endpoint = pytest.fixture(serve, name="endpoint")
other_endpoint = pytest.fixture(serve, name="other_endpoint")
third_endpoint = pytest.fixture(serve, name="third_endpoint")


@pytest.fixture
def nl(endpoint, tmp_path):
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}, tmp_path, "engine",
    )
    return nl


def test_a_class_gives_the_instances_of_the_endpoint(nl, endpoint):
    assert set(nl.execute_datalog_program("ans(x) :- Manager(x)")) == {
        (f"{EX}m1",)
    }
    assert endpoint.selects == [
        f"SELECT ?v0 WHERE {{ ?v0 a <{EX}Manager> . }} "
        f"LIMIT {DEFAULTS['max_rows'] + 1}"
    ]


def test_an_iri_is_bound_in_the_query(nl, endpoint):
    answer = nl.execute_datalog_program(f'ans(x) :- worksFor(x, "{EX}acme")')
    assert set(answer) == {(f"{EX}e1",), (f"{EX}m1",)}
    (query,) = endpoint.selects
    assert f"VALUES ?v1 {{ <{EX}acme> }}" in query
    assert "VALUES ?v0" not in query


def test_a_text_is_bound_as_its_literals_a_number_filtered_here(
    nl, endpoint
):
    """VALUES matches RDF terms exactly: a text is bound as an xsd:string
    and one of each of ``text_languages`` ("acme"^^xsd:string and
    "acme"@en), a number is filtered here (52 is "52"^^xsd:int)."""
    answer = nl.execute_datalog_program('ans(x) :- name(x, "acme")')
    assert set(answer) == {(f"{EX}e1",), (f"{EX}e2",)}
    assert '"acme"@en' in endpoint.selects[-1]
    assert '"acme" ' not in endpoint.selects[-1]
    assert set(nl.execute_datalog_program("ans(x) :- age(x, 52)")) == {
        (f"{EX}e2",)
    }
    assert "VALUES" not in endpoint.selects[-1]


def load_other(nl, other_endpoint, tmp_path):
    """Load *other_endpoint*, of the host ``localhost`` (the one of
    *endpoint* is ``127.0.0.1``), which has a ``worksFor`` of its own."""
    other = rdflib.Graph()
    other.add((rdflib.URIRef(EX + "z1"), rdflib.URIRef(EX + "worksFor"),
               rdflib.URIRef(EX + "initech")))
    other_endpoint.data = other
    other_endpoint.url = other_endpoint.url.replace("127.0.0.1", "localhost")
    engine_registry.load_ontology_entry(
        nl, {"endpoint": other_endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}, tmp_path, "engine",
    )


def test_a_relation_of_two_endpoints_answers_from_both(
    nl, endpoint, other_endpoint, tmp_path
):
    """The two endpoints have the property ``worksFor``: the name is the
    union of the relations that each has under a name with its host, which
    still answer alone; the one moved to its name keeps its documentation there."""
    nl.document_predicate("worksFor", "works for")
    labels = len(endpoint.labels)
    load_other(nl, other_endpoint, tmp_path)
    assert len(endpoint.labels) == labels  # its documentation is reused
    first = {(f"{EX}e1", f"{EX}acme"), (f"{EX}e2", f"{EX}globex"),
             (f"{EX}m1", f"{EX}acme")}
    second = {(f"{EX}z1", f"{EX}initech")}
    assert set(nl.execute_datalog_program(
        "ans(x, c) :- endpoint_worksFor(x, c)"
    )) == first
    assert set(nl.execute_datalog_program(
        "ans(x, c) :- localhost_worksFor(x, c)"
    )) == second
    asked = len(endpoint.selects), len(other_endpoint.selects)
    assert set(nl.execute_datalog_program(
        "ans(x, c) :- worksFor(x, c)"
    )) == first | second
    # each endpoint was asked as by a query of its own relation alone
    assert (len(endpoint.selects), len(other_endpoint.selects)) == (
        2 * asked[0], 2 * asked[1]
    )
    assert f"<{EX}worksFor>" in endpoint.selects[-1]
    assert f"<{EX}worksFor>" in other_endpoint.selects[-1]
    assert union_members(nl.program_ir.symbol_table, "worksFor") == [
        "endpoint_worksFor", "localhost_worksFor"
    ]
    assert nl.predicate_documentation()["endpoint_worksFor"].description == (
        "works for"
    )


def test_a_relation_loaded_again_is_not_united_twice(
    nl, endpoint, other_endpoint, tmp_path
):
    load_other(nl, other_endpoint, tmp_path)
    load_other(nl, other_endpoint, tmp_path)
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}, tmp_path, "engine",
    )
    assert union_members(nl.program_ir.symbol_table, "worksFor") == [
        "endpoint_worksFor", "localhost_worksFor"
    ]
    assert len(nl.execute_datalog_program("ans(x, c) :- worksFor(x, c)")) == 4


def test_a_relation_loaded_in_a_scope_shadows_the_one_of_the_scope_before(
    nl, endpoint, other_endpoint, tmp_path
):
    """As the REPL does: an endpoint loaded in the base scope, the second
    in the session's; the scope cleared, the second loaded again."""
    ask = "ans(x, c) :- worksFor(x, c)"
    open_session_scope(nl)
    load_other(nl, other_endpoint, tmp_path)
    assert len(nl.execute_datalog_program(ask)) == 4
    nl.program_ir.pop_scope()
    assert len(nl.execute_datalog_program(ask)) == 3  # the first's alone
    open_session_scope(nl)
    load_other(nl, other_endpoint, tmp_path)
    assert len(nl.execute_datalog_program(ask)) == 4


def test_a_rule_of_the_user_on_a_shared_name_does_not_stop_the_union(
    nl, endpoint, other_endpoint, third_endpoint, tmp_path
):
    """The rules that read no live relation are the user's: skipped, kept;
    a third endpoint and the load again of a member are united still."""
    load_other(nl, other_endpoint, tmp_path)
    nl.add_tuple_set([("u", "v")], name="mine")
    nl.execute_datalog_program("worksFor(x, c) :- mine(x, c)")
    third = rdflib.Graph()
    third.add((rdflib.URIRef(EX + "t1"), rdflib.URIRef(EX + "worksFor"),
               rdflib.URIRef(EX + "umbrella")))
    third_endpoint.data = third
    for server in (third_endpoint, other_endpoint):
        engine_registry.load_ontology_entry(
            nl, {"endpoint": server.url, "classes_under": f"{EX}Employee",
                 "live": True}, tmp_path, "engine",
        )
    members = union_members(nl.program_ir.symbol_table, "worksFor")
    assert len(members) == 3 and "localhost_worksFor" in members
    answer = set(nl.execute_datalog_program("ans(x, c) :- worksFor(x, c)"))
    assert len(answer) == 3 + 1 + 1 + 1  # three endpoints' rows, the user's
    assert ("u", "v") in answer and (f"{EX}t1", f"{EX}umbrella") in answer


def test_endpoints_of_one_host_are_named_by_their_whole_address(
    endpoint, other_endpoint, tmp_path
):
    """Two ports of one host have the one second-level domain: each is
    named by its host and port."""
    nl = NeurolangPDL()
    for server in (endpoint, other_endpoint):
        server.url = server.url.replace("127.0.0.1", "localhost")
        engine_registry.load_ontology_entry(
            nl, {"endpoint": server.url, "classes_under": f"{EX}Employee",
                 "live": True}, tmp_path, "engine",
        )
    assert union_members(nl.program_ir.symbol_table, "worksFor") == [
        f"localhost_{server.server_port}_worksFor"
        for server in (endpoint, other_endpoint)
    ]
    assert len(nl.execute_datalog_program("ans(x, c) :- worksFor(x, c)")) == 3


class Stub(dict):
    """A symbol table of live relations by name: name -> endpoint."""

    def get(self, symbol):
        endpoint = dict.get(self, symbol.name)
        return endpoint and Constant[AbstractSet[Tuple[Unknown]]](
            LiveSet(relation=LiveRelation(endpoint, "", 1)),
            auto_infer_type=False, verify_type=False,
        )


def test_a_moved_name_that_is_another_endpoints_is_refused(nl, endpoint):
    """The first relation would move to ``endpoint_worksFor``, which a
    relation of a third endpoint has: nothing is changed."""
    table = nl.program_ir.symbol_table
    for name, url in (("endpoint_worksFor", "http://127.0.0.1:1/sparql"),
                      ("localhost_worksFor", "http://localhost:2/sparql")):
        table[Symbol(name)] = Stub({name: url}).get(Symbol(name))
    with pytest.raises(EndpointError, match="another"):
        unite(nl, "worksFor", "localhost_worksFor", 2)
    assert union_members(table, "worksFor") == []
    assert live_endpoint_of(table, "worksFor") == endpoint.url


def test_the_prefix_is_the_second_level_domain_of_the_host():
    table = Stub(rdfs_label="https://ubergraph.org/sparql",
                 endpoint_worksFor="http://127.0.0.1:1/sparql",
                 worksFor="http://a.org/sparql")
    mesh = {"endpoint": "https://id.nlm.nih.gov/mesh/sparql"}
    assert of_other_endpoint(table, "rdfs_label", mesh) == "nih_rdfs_label"
    with pytest.raises(EndpointError, match="another"):
        of_other_endpoint(table, "worksFor",
                          {"endpoint": "http://127.0.0.1:2/sparql"})
    # a name held under the prefix of another endpoint's is refused
    with pytest.raises(EndpointError, match="another"):
        of_other_endpoint(Stub(rdfs_label="https://a.nih.gov/sparql",
                               b_nih_gov_rdfs_label="https://x.org/"),
                          "rdfs_label", {"endpoint": "https://b.nih.gov/s"})


def test_endpoints_of_one_second_level_domain_have_longer_prefixes():
    drugbank = "https://drugbank.bio2rdf.org/sparql"
    mesh = "https://mesh.bio2rdf.org/sparql"
    assert prefixed(mesh, "label", [mesh]) == "bio2rdf_label"
    assert prefixed(mesh, "label", [drugbank]) == "mesh_bio2rdf_org_label"
    for ports in (("http://127.0.0.1:1/s", "http://127.0.0.1:2/s"),
                  ("http://h.ac.uk/s", "http://i.ac.uk/s")):
        assert prefixed(ports[0], "n", ports[1:]) != prefixed(
            ports[1], "n", ports[:1]
        )
    assert prefixed("http://127.0.0.1:1/s", "n", ["http://h.org/s"]) == (
        "endpoint_n"
    )


def test_each_query_asks_the_endpoint(nl, endpoint):
    for _ in range(2):
        nl.execute_datalog_program("ans(x) :- Manager(x)")
    assert len(endpoint.selects) == 2


def test_the_subclasses_of_the_ontology_apply(nl, endpoint):
    assert set(nl.execute_datalog_program("ans(x) :- Employee(x)")) == {
        (f"{EX}e1",), (f"{EX}e2",), (f"{EX}m1",)
    }
    assert len(endpoint.selects) == 1  # Employee and Manager, together


def test_the_relations_rules_read_are_asked_together(nl, endpoint):
    """Rules reading live relations without constants ask them in one
    query, the IRIs of each arity in ``VALUES``, not one query each."""
    answer = nl.execute_datalog_program(
        "p(x) :- worksFor(x, c)\np(x) :- name(x, n)\nans(x) :- p(x)"
    )
    assert set(answer) == {(f"{EX}e1",), (f"{EX}e2",), (f"{EX}m1",)}
    (query,) = endpoint.selects
    assert f"VALUES ?c {{ <{EX}name> <{EX}worksFor> }}" in query


@pytest.mark.parametrize("from_query", [True, False])
def test_a_live_query_reads_the_graphs_of_the_load(
    endpoint, tmp_path, from_query
):
    """The ``FROM`` of the query of the load (MeSH's current release is a
    graph of its own, the others are one per year), or ``graphs``, is that
    of the live queries."""
    graph = f"{EX}current"
    entry = {"endpoint": endpoint.url, "live": True}
    if from_query:
        entry["query"] = (
            f"CONSTRUCT {{ <{EX}worksFor> a <{OWL}ObjectProperty> }} "
            f"FROM <{graph}> WHERE {{}}"
        )
    else:
        entry.update(classes_under=f"{EX}Employee", graphs=[graph])
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(nl, entry, tmp_path, "engine")
    nl.execute_datalog_program("ans(x, c) :- worksFor(x, c)")
    assert f"FROM <{graph}> WHERE" in endpoint.selects[-1]
    assert f"FROM <{graph}>" in endpoint.labels[-1]  # the labels of the load


@pytest.mark.parametrize("graphs", ["http://g", ["a b"]])
def test_graphs_must_be_a_list_of_web_addresses(endpoint, tmp_path, graphs):
    entry = {"endpoint": endpoint.url, "live": True, "graphs": graphs}
    with pytest.raises(EndpointError, match="graphs"):
        engine_registry.load_ontology_entry(
            NeurolangPDL(), entry, tmp_path, "engine"
        )


def test_too_many_rows_are_refused(endpoint, tmp_path):
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(nl, {
        "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
        "live": True, "max_rows": 1,
    }, tmp_path, "engine")
    with pytest.raises(EndpointError, match="bind a column"):
        nl.execute_datalog_program("ans(x) :- worksFor(x, y)")


def test_a_confined_session_asks_no_endpoint(endpoint, tmp_path, monkeypatch):
    monkeypatch.setenv(CONFINE_ENV, str(tmp_path))
    nl = NeurolangPDL()  # loaded by a session: it is confined
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}, tmp_path, "engine",
    )
    with pytest.raises(ConfinedError):
        nl.execute_datalog_program("ans(x) :- Manager(x)")
    assert endpoint.selects == []


def test_a_confined_join_is_refused_not_asked_atom_by_atom(
    endpoint, tmp_path, monkeypatch, caplog
):
    """A refusal of the session is not one of the endpoint: the join does
    not fall back to its atoms."""
    caplog.set_level("INFO", logger="neurolang_apps.utils.sparql_endpoint")
    monkeypatch.setenv(CONFINE_ENV, str(tmp_path))
    nl = _live(endpoint, tmp_path, [])
    with pytest.raises(ConfinedError):
        nl.execute_datalog_program("ans(x, c) :- Manager(x), worksFor(x, c)")
    assert endpoint.selects == []
    assert "falls back" not in caplog.text


def test_a_probabilistic_rule_cannot_read_a_live_relation(nl, endpoint):
    with pytest.raises(NeuroLangException, match="read on demand"):
        nl.execute_datalog_program("ans(x, PROB(x)) :- Manager(x)")
    assert endpoint.selects == []
    # a deterministic rule derives it, and a probabilistic one reads that
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, f"{EX}m1"), (0.5, f"{EX}e1")], name="Present"
    )
    nl.execute_datalog_program("Boss(x) :- Manager(x)")
    answer = nl.execute_datalog_program(
        "ans(x, PROB(x)) :- Present(x), Boss(x)"
    )
    assert set(answer) == {(f"{EX}m1", 0.5)}


def test_facts_added_to_a_live_class_replace_it(nl, endpoint):
    """The facts take the place of the relation of the endpoint: the same
    answer under any hash seed (the index of the symbol table by type kept
    the empty relation of the endpoint too)."""
    nl.add_tuple_set([(f"{EX}own",)], name="Manager")
    assert set(nl.execute_datalog_program("ans(x) :- Manager(x)")) == {
        (f"{EX}own",)
    }
    assert endpoint.selects == []


def test_a_derived_predicate_joins_a_live_relation(nl, endpoint):
    """The symbol-table entry of a derived predicate is a union, not a
    relation read on demand."""
    answer = nl.execute_datalog_program(
        "Boss(x) :- Manager(x)\n"
        "ans(x, c) :- Boss(x), worksFor(x, c)"
    )
    assert set(answer) == {(f"{EX}m1", f"{EX}acme")}


def test_a_query_asks_the_endpoint_once_for_all_its_strata(nl, endpoint):
    nl.execute_datalog_program(
        "Boss(x) :- Manager(x)\n"
        "Plain(x) :- Employee(x), ~Boss(x)\n"
        "ans(x) :- Plain(x)"
    )
    selects = [q for q in endpoint.selects if f"<{EX}Manager>" in q]
    assert len(selects) == 1


def test_live_relations_registered_twice_still_work(nl, endpoint, tmp_path):
    entry = {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}
    engine_registry.load_ontology_entry(nl, entry, tmp_path, "engine")
    assert set(nl.execute_datalog_program("ans(x) :- Manager(x)")) == {
        (f"{EX}m1",)
    }
    assert type(nl.chase_class) is type(NeurolangPDL().chase_class)


def test_a_live_set_copies_and_unites():
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    live = LiveSet()
    assert len(live.copy()) == 0
    assert len(live | live) == 0


def test_a_name_bound_to_facts_is_not_made_live(endpoint, tmp_path):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,)], name="Manager")
    with pytest.raises(EndpointError, match="Manager is bound"):
        engine_registry.load_ontology_entry(nl, {
            "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
            "live": True,
        }, tmp_path, "engine")


def test_an_ontology_loads_after_a_live_one(nl, tmp_path):
    path = tmp_path / "more.nt"
    path.write_bytes(TBOX)
    nl.load_ontology(str(path), format="nt")


def test_live_asks_an_endpoint_and_no_individuals(endpoint, tmp_path):
    with pytest.raises(EndpointError, match="needs an endpoint"):
        engine_registry.load_ontology_entry(
            NeurolangPDL(), {"url": "x.owl", "live": True}, tmp_path, "e")
    with pytest.raises(EndpointError, match="exclude each other"):
        engine_registry.load_ontology_entry(NeurolangPDL(), {
            "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
            "live": True, "individuals": True,
        }, tmp_path, "e")


def test_an_engines_own_endpoint_is_asked_by_a_confined_session(
    endpoint, tmp_path, monkeypatch
):
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(nl, {
        "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
        "live": True,
    }, tmp_path, "engine")  # built by the server: not confined
    monkeypatch.setenv(CONFINE_ENV, str(tmp_path))
    assert set(nl.execute_datalog_program("ans(x) :- Manager(x)")) == {
        (f"{EX}m1",)
    }


def test_a_redirection_is_refused_with_its_address(
    nl, endpoint, monkeypatch, tmp_path
):
    from neurolang_apps.utils.sparql_endpoint import (
        LiveRelation, fetch_rows,
    )

    moved = f"http://127.0.0.1:{endpoint.server_port}/sparql"
    endpoint.moved_to = moved
    relation = LiveRelation(moved.replace("/sparql", "/moved"),
                            f"{EX}Manager", 1)
    with pytest.raises(EndpointError, match="redirects to " + moved):
        fetch_rows(relation, (None,))
    assert endpoint.selects == []


def test_a_curie_literal_is_bound_as_a_literal(
    endpoint, tmp_path, monkeypatch
):
    """"MESH:D001234" has a scheme as a CURIE has, and is no IRI."""
    monkeypatch.setitem(globals(), "TBOX", TBOX + (
        f"<{EX}xref> <{RDF}type> <{OWL}AnnotationProperty> .\n"
    ).encode())
    endpoint.data = rdflib.Graph()
    endpoint.data += DATA
    endpoint.data.add((rdflib.URIRef(EX + "e1"), rdflib.URIRef(EX + "xref"),
                       rdflib.Literal("MESH:D001234")))
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(nl, {
        "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
        "live": True}, tmp_path, "engine")
    answer = nl.execute_datalog_program('ans(x) :- xref(x, "MESH:D001234")')
    assert set(answer) == {(f"{EX}e1",)}
    assert all("<MESH:D001234>" not in query for query in endpoint.selects)


def test_the_rules_of_a_user_are_not_made_live(endpoint, tmp_path):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,)], name="B")
    nl.execute_datalog_program("Manager(x) :- B(x)")
    with pytest.raises(EndpointError, match="Manager is bound"):
        engine_registry.load_ontology_entry(nl, {
            "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
            "live": True,
        }, tmp_path, "engine")
    assert set(nl.execute_datalog_program("ans(x) :- Manager(x)")) == {(1,)}


def test_a_deterministic_rule_after_a_probabilistic_one_reads_it(
    nl, endpoint
):
    nl.add_probabilistic_facts_from_tuples([(0.5, 1)], name="Present")
    nl.execute_datalog_program("Boss(x) :- Manager(x)")
    answer = nl.execute_datalog_program(
        "P(x, PROB(x)) :- Present(x)\n"
        "ans(y) :- P(x, p), Manager(y)"
    )
    assert set(answer) == {(f"{EX}m1",)}


def test_a_join_of_live_relations_is_asked_in_one_query(nl, endpoint):
    """The atoms of one endpoint are asked together: the join, its IRIs
    and its shared variables are the endpoint's; a constant that is not an
    IRI filters the rows afterwards. The answers are those of asking each
    atom, which a local copy of the triples gives too."""
    query = f"ans(x, n) :- worksFor(x, '{EX}acme'), name(x, n)"
    assert set(nl.execute_datalog_program(query)) == {(f"{EX}e1", "acme")}
    (select,) = endpoint.selects
    assert select.startswith("SELECT DISTINCT ")
    assert "VALUES ?" in select and f"<{EX}acme>" in select
    assert select.count(" .") == 2
    endpoint.selects.clear()
    assert set(nl.execute_datalog_program(
        "ans(x) :- name(x, 'acme'), worksFor(x, y)"
    )) == {(f"{EX}e1",), (f"{EX}e2",)}
    assert len(endpoint.selects) == 1
    # a class the ontology rewrites (Manager is an Employee) is a rule:
    # its atoms are asked on their own, the others together
    endpoint.selects.clear()
    assert set(nl.execute_datalog_program(
        f"ans(x) :- Employee(x), worksFor(x, '{EX}acme'), name(x, n)"
    )) == {(f"{EX}e1",)}
    assert sum("DISTINCT" in s for s in endpoint.selects) == 1


def test_a_join_with_a_condition_sparql_is_not_asked_falls_back(
    nl, endpoint
):
    """A condition of a function is not asked of the endpoint: each atom
    is."""
    assert set(nl.execute_datalog_program(
        "ans(x) :- worksFor(x, c), age(x, a), (a + 1 > 40)"
    )) == {(f"{EX}e2",)}
    assert len(endpoint.selects) >= 1
    assert not any("DISTINCT" in s for s in endpoint.selects)


CLAUSES = ("VALUES", "FILTER", "MINUS")


@pytest.mark.parametrize("query, pushed", [
    # None: not asked at once; "": the join alone is; else the clause that
    # is pushed with it (of CLAUSES)
    ("ans(x, c) :- worksFor(x, c), name(x, n)", ""),
    # worksFor is an owl:ObjectProperty: its objects are IRIs
    ("ans(x) :- worksFor(x, c), worksFor(y, c), name(y, 'acme')", "VALUES"),
    (f"ans(x, a) :- worksFor(x, '{EX}acme'), age(x, a)", "VALUES"),
    ("ans(x, y) :- worksFor(x, c), worksFor(y, c)", ""),
    ("ans(x) :- Manager(x), worksFor(x, c), name(x, n)", ""),
    (f"ans(x) :- Employee(x), worksFor('{EX}e1', '{EX}acme'), "
     f"worksFor('{EX}m1', '{EX}acme')", None),
    ("ans(x, y) :- name(x, n), name(y, n)", None),
    ("ans(x) :- worksFor(x, c), worksFor(y, c), age(x, a), name(y, n)", ""),
    # a chain: the shared variable is an object of an owl:ObjectProperty
    ("ans(x, n) :- worksFor(x, c), name(c, n)", ""),
    ("ans(x) :- worksFor(x, c), Manager(c)", ""),
    # of another property, which may be a literal
    ("ans(x, y) :- name(x, n), worksFor(n, y)", None),
    # a cross product is not asked at once
    ("ans(x, y) :- worksFor(x, c), worksFor(y, d)", None),
    ("ans(x, a) :- Manager(x), age(y, a)", None),
    # a selection of a column against a column
    ("ans(x) :- worksFor(x, x), name(x, n)", ""),
    ("ans(x, y) :- worksFor(x, c), name(y, n), (y == x)", ""),
    # a comparison: a FILTER for an integer or for the equality of a text,
    # compared here too; the order of a text, and a float, only here
    ("ans(x) :- worksFor(x, c), age(x, a), (a > 40)", "FILTER"),
    ("ans(x, a) :- worksFor(x, c), age(x, a), (a >= 52)", "FILTER"),
    ("ans(x, a) :- worksFor(x, c), age(x, a), (a <= 31.5)", ""),
    ("ans(x, n) :- worksFor(x, c), name(x, n), (n != 'acme')", "FILTER"),
    ("ans(x, n) :- worksFor(x, c), name(x, n), (n < 'b')", ""),
    # of two columns: of integers, a FILTER too
    ("ans(x) :- worksFor(x, c), age(x, a), (a < b), age(x, b)", "FILTER"),
    # a negation: a MINUS of the join of the body and its atom
    ("ans(x) :- worksFor(x, c), ~Manager(x)", "MINUS"),
    ("ans(x, n) :- name(x, n), ~worksFor(x, 'http://example.org/acme')",
     "MINUS"),
    # a negation joined on a variable that is never a subject: the join only
    ("ans(x) :- worksFor(x, c), ~age(c, a), age(x, a)", ""),
    ("ans(x) :- worksFor(x, c), ~worksFor(c, x)", "MINUS"),
    # a body comparison of a text is by value, not bound in VALUES
    ("ans(x, n) :- worksFor(x, c), name(x, n), (n == 'acme')", "FILTER"),
    ("ans(x, n) :- worksFor(x, c), name(x, n), (n == 'Zed')", "FILTER"),
    ("ans(x, n) :- worksFor(x, c), name(x, n), "
     f"(n == '{EX}acme')", "FILTER"),
    ("ans(x) :- name(x, 'acme'), worksFor(x, c)", "VALUES"),
])
def test_a_join_asked_at_once_answers_as_its_atoms_do(
    nl, endpoint, monkeypatch, query, pushed
):
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    together = set(nl.execute_datalog_program(query))
    asked = [s for s in endpoint.selects if "DISTINCT" in s]
    assert bool(asked) == (pushed is not None)
    if pushed:
        assert any(pushed in s for s in asked)
    else:  # the join alone: none of the clauses
        assert not any(c in s for c in CLAUSES for s in asked)
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert set(nl.execute_datalog_program(query)) == together


@pytest.mark.parametrize("query", [
    "ans(x) :- worksFor(x, c), name(x, n), (n > 40)",
    # an IRI: not asked, even if the join has no rows
    "ans(c) :- name(y, c), Manager(c), (y >= 7)",
])
def test_a_comparison_of_a_text_with_a_number_is_asked_atom_by_atom(
    nl, endpoint, query
):
    """Python does not compare them: the atoms give their own error."""
    with pytest.raises(TypeError):
        nl.execute_datalog_program(query)
    assert not endpoint.selects[-1].startswith("SELECT DISTINCT")


def test_a_negation_is_a_minus_of_the_join_of_the_body(nl, endpoint):
    """``MINUS`` compares terms: a row taken away is one of the body's,
    joined with the negated atom on the terms of their subjects."""
    assert set(nl.execute_datalog_program(
        "ans(x, c) :- worksFor(x, c), ~Manager(x)"
    )) == {(f"{EX}e1", f"{EX}acme"), (f"{EX}e2", f"{EX}globex")}
    (select,) = endpoint.selects
    assert " MINUS { " in select and select.count(" .") == 3


def _live(endpoint, tmp_path, triples, nl=None, **entry):
    """A session whose live relations are those of an endpoint holding
    *triples* (subject, property or ``a``, object) of example.org names,
    with the limits *entry* changes."""
    data = rdflib.Graph()
    for s, p, o in triples:
        data.add((s if isinstance(s, rdflib.BNode) else rdflib.URIRef(
            EX + s
        ), p if isinstance(p, rdflib.URIRef) else (
            rdflib.RDF.type if p == "a" else rdflib.URIRef(EX + p)
        ), o))
    endpoint.data = data
    nl = nl or NeurolangPDL()
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True, **entry}, tmp_path, "engine",
    )
    return nl


BLANK = rdflib.BNode("b1")
#: Adversarial rows: a blank-node subject, a literal whose text is an IRI
#: (plain and language-tagged), an "040" xsd:integer.
TRICKY = [
    ("m1", "a", rdflib.URIRef(EX + "Manager")),
    (BLANK, "a", rdflib.URIRef(EX + "Manager")),
    ("m2", "a", rdflib.URIRef(EX + "Manager")),
    ("m1", "worksFor", rdflib.URIRef(EX + "acme")),
    ("m1", "name", rdflib.Literal(EX + "acme")),
    ("m2", "worksFor", rdflib.URIRef(EX + "globex")),
    ("m2", "worksFor", rdflib.URIRef(EX + "m2")),
    ("m2", "name", rdflib.Literal(EX + "globex", lang="en")),
    (BLANK, "worksFor", rdflib.Literal(
        "040", datatype=rdflib.XSD.integer, normalize=False
    )),
]


@pytest.mark.parametrize("query, minus, wanted", [
    # the negated atom alone, of the columns of the body: a MINUS of it
    (f"ans(x) :- Manager(x), ~worksFor(x, '{EX}acme')", True,
     {(EX + "m2",), ("_:b1",)}),
    ("ans(x) :- Manager(x), ~worksFor(x, x)", True,
     {(EX + "m1",), ("_:b1",)}),
    ("ans(x) :- Manager(x), ~Manager(x)", True, set()),
    # on a column that is not an IRI: an IRI and a literal of its text
    # are one value, two terms
    ("ans(x, c) :- worksFor(x, c), ~name(x, c)", False,
     {(EX + "m2", EX + "m2"), ("_:b1", "40")}),  # a column of texts
])
def test_a_negated_atom_of_the_columns_of_the_body_is_a_minus(
    endpoint, tmp_path, monkeypatch, query, minus, wanted
):
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    nl = _live(endpoint, tmp_path, TRICKY)
    assert set(nl.execute_datalog_program(query)) == wanted
    assert any(" MINUS " in s for s in endpoint.selects) == minus
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert set(nl.execute_datalog_program(query)) == wanted


def test_a_join_the_endpoint_rejects_is_asked_atom_by_atom(
    nl, endpoint, monkeypatch
):
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    query = "ans(x, n) :- worksFor(x, c), name(x, n)"
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    wanted = set(nl.execute_datalog_program(query))
    monkeypatch.undo()
    endpoint.rejects = 400  # HTTP 400 to the SELECT DISTINCT
    assert set(nl.execute_datalog_program(query)) == wanted
    assert wanted


def test_a_join_asked_at_once_is_asked_once_by_all_the_strata(nl, endpoint):
    nl.execute_datalog_program(
        "p(x, n) :- worksFor(x, c), name(x, n)\n"
        "ans(x, n) :- p(x, n), ~Manager(x)\n"
        "q(x, n) :- worksFor(x, c), name(x, n), ~Manager(x)"
    )
    assert sum("DISTINCT" in s for s in endpoint.selects) == 1


def test_a_join_over_the_row_cap_is_asked_atom_by_atom(
    nl, endpoint, monkeypatch
):
    from neurolang_apps.utils.sparql_endpoint import MAX_ROWS_ENV

    query = "ans(x, a, b) :- age(x, a), age(x, b)"
    wanted = set(nl.execute_datalog_program(query))
    monkeypatch.setenv(MAX_ROWS_ENV, "3")
    endpoint.selects.clear()
    assert set(nl.execute_datalog_program(query)) == wanted
    assert any("DISTINCT" in select for select in endpoint.selects)


def test_a_wrong_arity_is_refused_before_the_endpoint_is_asked(nl, endpoint):
    endpoint.selects.clear()
    with pytest.raises(NeuroLangException):
        nl.execute_datalog_program("ans(x) :- worksFor(x), name(x, n)")
    assert not endpoint.selects


def test_show_ra_analyze_shows_the_pushed_plan_with_its_rows(
    nl, endpoint, capsys
):
    from neurolang.frontend.show_ra import ShowRAOptions

    nl.execute_datalog_program(
        f"ans(x, n) :- worksFor(x, '{EX}acme'), name(x, n)",
        show_ra=ShowRAOptions(analyze=True),
    )
    assert any("DISTINCT" in s for s in endpoint.selects)
    assert "‹1 row›" in capsys.readouterr().out


def test_show_ra_logs_a_body_not_asked_in_one_query_as_the_query_does(
    nl, endpoint, caplog
):
    """The plan shown and the query run share their pushed rows: the
    reasons are logged once, not once for each."""
    from neurolang.frontend.show_ra import ShowRAOptions

    caplog.set_level(logging.INFO)
    nl.execute_datalog_program(
        "ans(x, y) :- name(x, n), name(y, n)", show_ra=ShowRAOptions(),
    )
    assert sum("not asked in one query" in m for m in caplog.messages) == 2


def test_a_text_with_a_tab_is_compared_in_a_filter(endpoint, tmp_path):
    data = rdflib.Graph()
    for name in ("a\tb", "a b"):
        for relation, value in (("name", rdflib.Literal(name)),
                                ("worksFor", rdflib.URIRef(EX + "acme"))):
            data.add((rdflib.URIRef(EX + name[1:]), rdflib.URIRef(
                EX + relation), value))
    endpoint.data = data
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}, tmp_path, "engine",
    )
    result = nl.execute_datalog_program(
        "ans(x, n) :- name(x, n), worksFor(x, c), (n == 'a\tb')"
    )
    assert set(result) == {(f"{EX}\tb", "a\tb")}
    assert any("DISTINCT" in q for q in endpoint.selects)


def test_an_existential_axiom_gives_the_certain_answers(endpoint, tmp_path):
    """Manager is a subclass of what works for a Company: a Manager that
    the endpoint gives no worksFor triple for works for someone."""
    endpoint.tbox = TBOX + (
        f"_:r <{RDF}type> <{OWL}Restriction> .\n"
        f"_:r <{OWL}onProperty> <{EX}worksFor> .\n"
        f"_:r <{OWL}someValuesFrom> <{EX}Company> .\n"
        f"<{EX}Company> <{RDF}type> <{OWL}Class> .\n"
        f"<{EX}Manager> <{RDFS}subClassOf> _:r .\n"
    ).encode()
    data = rdflib.Graph()
    data.add((rdflib.URIRef(EX + "m9"), rdflib.RDF.type,
              rdflib.URIRef(EX + "Manager")))
    data.add((rdflib.URIRef(EX + "m9"), rdflib.URIRef(EX + "age"),
              rdflib.Literal(40)))
    endpoint.data = data
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}, tmp_path, "engine",
    )
    assert set(nl.execute_datalog_program("ans(x) :- worksFor(x, y)")) == {
        (f"{EX}m9",)
    }
    assert set(nl.execute_datalog_program(
        "ans(x) :- worksFor(x, y), age(x, a)"
    )) == {(f"{EX}m9",)}
    assert any("DISTINCT" in q for q in endpoint.selects)


def test_the_log_of_a_repl_query_has_its_sparql_queries(endpoint, tmp_path):
    """The log of a query in the REPL page (its reply's output, under its
    last line) has each SPARQL query it asked: its endpoint, rows, time and
    text; a join the endpoint rejects says so, and falls back to its
    atoms."""
    from neurolang_apps.utils.tui.web import WebRepl

    # no subclass: the REPL shows the rows of a class with no rule
    endpoint.tbox = b"".join(
        line + b"\n" for line in TBOX.splitlines()
        if b"subClassOf" not in line
    )
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}, tmp_path, "engine",
    )
    repl = WebRepl(nl, html=False)

    def log(query):
        return " ".join(repl.submit(query).html.split())  # unwrapped

    said = log("ans(x) :- Manager(x)")
    (select,) = endpoint.selects
    assert f"SPARQL {endpoint.url}: 1 rows in " in said
    assert said.index(select) < said.index("Query completed")
    endpoint.rejects = 400  # HTTP 400 to the SELECT DISTINCT
    said = log("ans(x, n) :- worksFor(x, c), name(x, n)")
    assert f"SPARQL {endpoint.url}: refused in " in said
    assert "the join falls back to its atoms" in said
    assert "SELECT ?c ?v0 ?v1 WHERE" in said and "Query completed" in said
    assert log("ans(x) :- Manager(x)").count("SPARQL ") == 1  # its own
    endpoint.rejects = 0
    said = log("ans(x, c) :- worksFor(x, c), name(x, n)")  # pushed
    assert "not asked in one query" not in said and "DISTINCT" in said
    endpoint.selects.clear()
    said = log("ans(x, y) :- name(x, n), name(y, n)")  # a literal joined
    assert f"SPARQL {endpoint.url}: not asked in one query (" in said
    assert "a column that may hold a literal)" in said
    # once for each part of the plan tried: its projection, then its join
    assert said.count("not asked in one query") == 2
    assert len(endpoint.selects) == 1 and "DISTINCT" not in said  # its atom


def test_the_repl_shows_a_live_class_with_a_subclass(endpoint, tmp_path):
    """A class with a subclass is no rule of the session: its key in the
    symbol table is the live relation's, not that of the ontology's
    constraints (it was "'Constant' object has no attribute 'formulas'")."""
    from neurolang_apps.utils.tui.web import WebRepl

    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}, tmp_path, "engine",
    )
    said = WebRepl(nl, html=False).submit("ans(x) :- Employee(x)").html
    assert "Internal error" not in said and "3 rows" in said


def test_a_class_with_a_label_is_made_live(endpoint, tmp_path, monkeypatch):
    """The load makes a rule of a class with a label (its individuals named
    by it), which the live relation replaces: it was "Manager is bound
    already" for every labelled class, as Uberon's."""
    monkeypatch.setitem(globals(), "TBOX", TBOX + (
        f'<{EX}Manager> <{RDFS}label> "manager" .\n'
    ).encode())
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(nl, {
        "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
        "live": True}, tmp_path, "engine")
    assert set(nl.execute_datalog_program("ans(x) :- Manager(x)")) == {
        (f"{EX}m1",)
    }


@pytest.mark.parametrize("languages", [["de"], []])
def test_text_languages_in_an_entry_make_live_queries(
    endpoint, tmp_path, languages
):
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(nl, {
        "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
        "live": True, "text_languages": languages,
    }, tmp_path, "engine")
    nl.execute_datalog_program("ans(x) :- worksFor(x, c), name(x, 'acme')")
    assert ('"acme"@de' in endpoint.selects[-1]) == bool(languages)
    assert '"acme"@en' not in endpoint.selects[-1]


@pytest.mark.parametrize("entry, named", [
    ({"text_languages": "de"}, "list"),
    ({"log_level": "nonsense"}, "log_level"),
    ({"text_languages": ["en", "en_GB"]}, "'en_GB'"),
    ({"text_languages": [5]}, "5"),
])
def test_a_bad_limit_of_an_entry_is_refused(endpoint, tmp_path, entry, named):
    with pytest.raises(EndpointError, match=named):
        engine_registry.load_ontology_entry(NeurolangPDL(), {
            "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
            "live": True, **entry,
        }, tmp_path, "engine")


def test_a_log_level_is_named_in_any_case(endpoint, tmp_path):
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(nl, {
        "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
        "live": True, "log_level": "info",
    }, tmp_path, "engine")
    assert set(nl.execute_datalog_program("ans(x) :- Manager(x)"))


def test_a_plan_the_chase_does_not_make_is_not_pushed():
    """Odd plans are refused (NotPushed), never an error of the walk."""
    import operator
    from typing import AbstractSet as Set

    from nl_core.relational_algebra import (
        Difference, NameColumns, NaturalJoin, Product, Projection,
        RenameColumn, Selection, Union, int2columnint_constant as ci,
        str2columnstr_constant as cs,
    )
    from nl_core.utils.relational_algebra_set import (
        NamedRelationalAlgebraFrozenSet,
    )
    from nl_expr.expressions import Constant, FunctionApplication, Symbol
    from neurolang_apps.utils.sparql_endpoint import LiveRelation
    from neurolang_apps.utils.sparql_pushdown import NotPushed, SparqlPattern

    def named(name, columns, names):
        return NameColumns(Projection(Symbol(name), tuple(map(ci, columns))),
                           tuple(map(cs, names)))

    w, m = named("w", (0, 1), "xc"), named("m", (0,), "x")
    plans = [
        RenameColumn(w, cs("x"), cs("y")), Union(w, w), Product((w, m)),
        NaturalJoin(w, named("other", (0,), "x")),
        NaturalJoin(Symbol("w"), Symbol("m")),
        NameColumns(Projection(Symbol("w"), (ci(0), ci(1))), (cs("x"),)),
        NameColumns(Symbol("w"), (cs("x"), cs("x"))),
        NameColumns(w, (cs("a"), cs("b"))),
        Projection(w, (cs("x"), cs("x"))), Projection(w, (cs("z"),)),
        Selection(w, FunctionApplication(Constant(operator.lt),
                                         (cs("z"), Constant(3)))),
        Difference(m, NaturalJoin(m, w)),
        Difference(w, NaturalJoin(w, named("other", (0,), "x"))),
        NaturalJoin(w, Constant[Set](
            NamedRelationalAlgebraFrozenSet(("x",), [(1,)])
        )),
    ]
    relations = {
        Symbol("w"): LiveRelation("http://e", EX + "w", 2),
        Symbol("m"): LiveRelation("http://e", EX + "m", 1),
    }
    for plan in plans:
        with pytest.raises(NotPushed):
            SparqlPattern(relations).walk(plan)


def test_a_join_on_the_iri_values_of_a_property_is_pushed():
    """The object of an ``owl:ObjectProperty`` is an IRI, so a join of it
    with the subject of a class is walked to one pattern."""
    from nl_core.relational_algebra import (
        NameColumns, NaturalJoin, Projection, int2columnint_constant as ci,
        str2columnstr_constant as cs,
    )
    from nl_expr.expressions import Symbol
    from neurolang_apps.utils.sparql_endpoint import LiveRelation
    from neurolang_apps.utils.sparql_pushdown import Pattern, SparqlPattern

    def named(name, columns, names):
        return NameColumns(Projection(Symbol(name), tuple(map(ci, columns))),
                           tuple(map(cs, names)))

    relations = {
        Symbol("w"): LiveRelation(
            "http://e", EX + "worksFor", 2, iri_values=True
        ),
        Symbol("m"): LiveRelation("http://e", EX + "m", 1),
    }
    pattern = SparqlPattern(relations).walk(
        NaturalJoin(named("w", (0, 1), "xy"), named("m", (0,), "y"))
    )
    assert isinstance(pattern, Pattern)
    assert dict(pattern.columns)["y"] in pattern.merged


@pytest.mark.parametrize("comparison, wanted", [
    ("!=", {(EX + "m1",), (EX + "m2",)}), ("==", set()),
])
def test_an_ill_typed_integer_is_compared_here(
    endpoint, tmp_path, monkeypatch, comparison, wanted
):
    """SPARQL errs comparing ``"abc"^^xsd:integer``: the row is kept for
    the comparison here, as the atoms asked one by one compare its text.
    (An order, ``<`` or ``>=``, of it raises a TypeError either way.)"""
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m2", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "age", rdflib.Literal("abc", datatype=rdflib.XSD.integer)),
        ("m2", "age", rdflib.Literal("x", lang="en")),
    ])
    query = f"ans(x) :- Manager(x), age(x, a), (a {comparison} 40)"
    assert set(nl.execute_datalog_program(query)) == wanted
    assert any("DISTINCT" in s and "FILTER" in s for s in endpoint.selects)
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert set(nl.execute_datalog_program(query)) == wanted


@pytest.mark.parametrize("query", [
    "ans(x) :- age(x, 'a\\u0041')",
    "ans(x) :- Manager(x), age(x, 'a\\u0041')",
    "ans(x) :- Manager(x), age(x, a), (a == 'a\\u0041')",
    "ans(x) :- Manager(x), age(x, a), (a != 'a\\u0041')",
])
def test_a_text_with_a_backslash_before_u_is_compared_here(
    endpoint, tmp_path, monkeypatch, query
):
    """SPARQL reads ``\\u0041`` as ``A`` before the strings: such a text is
    neither in VALUES nor in a FILTER, the rows are compared here."""
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m2", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "age", rdflib.Literal("a\\u0041")),
        ("m2", "age", rdflib.Literal("aA")),
    ])
    together = set(nl.execute_datalog_program(query))
    assert together == {(EX + ("m2" if "!=" in query else "m1"),)}
    assert all("u0041" not in s for s in endpoint.selects)
    assert any("DISTINCT" in s for s in endpoint.selects) == (
        "Manager" in query
    )
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert set(nl.execute_datalog_program(query)) == together


def test_a_filter_on_a_column_mixing_types_is_pinned(
    endpoint, tmp_path, monkeypatch
):
    """A divergence the docs state: the atoms asked one by one make a
    column of an integer and a text texts ("52" != 52), the FILTER compares
    the integer as one."""
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m2", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "age", rdflib.Literal(52)),
        ("m2", "age", rdflib.Literal("x")),
    ])
    query = "ans(x) :- Manager(x), age(x, a), (a != 52)"
    assert set(nl.execute_datalog_program(query)) == {(EX + "m2",)}
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert set(nl.execute_datalog_program(query)) == {
        (EX + "m1",), (EX + "m2",)
    }


def test_a_text_with_a_backslash_and_no_code_point_is_bound(
    endpoint, tmp_path
):
    nl = _live(endpoint, tmp_path, [
        ("m1", "age", rdflib.Literal("C:\\users\\Ubu")),
        ("m2", "age", rdflib.Literal("C:")),
    ])
    assert set(nl.execute_datalog_program(
        "ans(x) :- age(x, 'C:\\users\\Ubu')"
    )) == {(EX + "m1",)}
    (select,) = endpoint.selects
    assert "VALUES" in select


def test_a_join_on_a_literal_of_the_text_of_an_iri_is_not_asked_at_once(
    endpoint, tmp_path, monkeypatch
):
    """A join on a variable that is not an IRI on both sides (the object of
    a property not declared owl:ObjectProperty) compares
    values here (the literal "…/acme" is the IRI <…/acme>), as the atoms
    asked one by one do."""
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("acme", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "name", rdflib.Literal(EX + "acme")),
    ])
    query = "ans(x, c) :- name(x, c), Manager(x), ~Manager(c)"
    assert set(nl.execute_datalog_program(query)) == set()
    assert not any(" MINUS " in s for s in endpoint.selects)
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert set(nl.execute_datalog_program(query)) == set()


#: A literal whose text is an IRI, a language-tagged text: terms a constant
#: matches by value, not by term.
BOUND = [
    ("m1", "a", rdflib.URIRef(EX + "Manager")),
    ("m2", "a", rdflib.URIRef(EX + "Manager")),
    ("m3", "a", rdflib.URIRef(EX + "Manager")),
    ("m1", "name", rdflib.Literal("bob", lang="fr")),
    ("m1", "worksFor", rdflib.Literal(EX + "acme")),
    ("m2", "name", rdflib.Literal("acme")),
    ("m2", "worksFor", rdflib.URIRef(EX + "globex")),
    ("m3", "name", rdflib.Literal("zed")),
    ("m3", "worksFor", rdflib.URIRef(EX + "globex")),
    ("m1", "age", rdflib.Literal(EX + "acme")),
]


@pytest.mark.parametrize("query, wanted, alone, minus", [
    # the constant of an atom is bound in VALUES: an IRI, or a text as the
    # literals it may be (text_languages), and for a column that may be a
    # literal an IRI as the literals of its text too; the atoms asked one
    # by one, when another atom of the relation has no constant there, read
    # it whole and compare by value ("bob"@fr is 'bob', "…/acme" is
    # <…/acme>); worksFor, an owl:ObjectProperty, has a literal for m1: the
    # join is evaluated here, atom by atom, with a warning
    (f"ans(x, c) :- worksFor(x, c), Manager(x), ~worksFor(x, '{EX}acme')",
     {(EX + "m2", EX + "globex"), (EX + "m3", EX + "globex")}, None, True),
    (f"ans(x) :- Manager(x), ~worksFor(x, '{EX}globex')", {(EX + "m1",)},
     None, True),
    # a text in a negation is compared by value, not bound
    ("ans(x, n) :- name(x, n), Manager(x), ~name(x, 'bob')",
     {(EX + "m2", "acme"), (EX + "m3", "zed")}, None, False),
    ("ans(x) :- name(x, 'bob'), Manager(x), name(y, n), Manager(y)", set(),
     {(EX + "m1",)}, False),
    # a column all of whose atoms bind it: the same either way
    ("ans(x) :- name(x, 'acme'), Manager(x)", {(EX + "m2",)}, None, False),
    # an IRI for a column that may be a literal also matches the literals of
    # its text (an atom asked alone binds the IRI only)
    (f"ans(x) :- age(x, '{EX}acme'), Manager(x)", {(EX + "m1",)}, set(),
     False),
])
def test_the_constant_of_an_atom_is_bound_in_values(
    endpoint, tmp_path, monkeypatch, query, wanted, alone, minus
):
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    nl = _live(endpoint, tmp_path, BOUND)
    assert set(nl.execute_datalog_program(query)) == wanted
    pushed = [s for s in endpoint.selects if "DISTINCT" in s]
    assert any(" MINUS " in s for s in pushed) == minus
    assert not minus or any("VALUES" in s for s in pushed)
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert set(nl.execute_datalog_program(query)) == (
        wanted if alone is None else alone
    )


@pytest.mark.parametrize("fault, entry", [
    ("drops", {}), ("slow", {"timeout": 0.3}),
])
def test_a_join_the_endpoint_does_not_answer_is_not_asked_again(
    endpoint, tmp_path, monkeypatch, fault, entry
):
    """A dropped connection or a time limit on the join is not a refusal
    of the query: the error is the user's, and the atoms are not asked,
    which would spend the budget of the endpoint again."""
    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "worksFor", rdflib.URIRef(EX + "acme")),
    ], **entry)
    query = "ans(x, c) :- Manager(x), worksFor(x, c)"
    endpoint.selects.clear()
    setattr(endpoint, fault, {"slow": 0.6}.get(fault, True))
    with pytest.raises((OSError, EndpointError)):
        nl.execute_datalog_program(query)
    assert not endpoint.selects


def test_a_join_the_endpoint_rejects_with_a_500_falls_back_to_its_atoms(
    endpoint, tmp_path
):
    """Virtuoso and Blazegraph answer a heavy query with HTTP 500."""
    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "worksFor", rdflib.URIRef(EX + "acme")),
    ])
    endpoint.selects.clear()
    endpoint.rejects = 500
    answer = set(nl.execute_datalog_program(
        "ans(x, c) :- Manager(x), worksFor(x, c)"
    ))
    assert answer == {(EX + "m1", EX + "acme")}
    assert endpoint.rejected and endpoint.selects  # DISTINCT sent, rejected


def test_a_malformed_row_cap_header_is_no_cap(endpoint, tmp_path):
    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
    ])
    endpoint.row_cap = "many"
    assert len(set(nl.execute_datalog_program("ans(x) :- Manager(x)"))) == 1


def test_a_row_cap_of_the_endpoint_makes_an_answer_that_may_be_cut_an_error(
    endpoint, tmp_path
):
    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m2", "a", rdflib.URIRef(EX + "Manager")),
    ])
    endpoint.row_cap = 5  # more than the rows: the answer is whole
    assert len(set(nl.execute_datalog_program("ans(x) :- Manager(x)"))) == 2
    endpoint.row_cap = 2  # the rows it gave: it may have cut them
    with pytest.raises(EndpointError, match="caps its answers at 2 rows"):
        nl.execute_datalog_program("ans(x) :- Manager(x)")


@pytest.mark.parametrize("cap", ["0", "-1"])
def test_a_row_cap_of_zero_or_less_is_no_cap(endpoint, tmp_path, cap):
    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
    ])
    endpoint.row_cap = cap
    assert len(set(nl.execute_datalog_program("ans(x) :- Manager(x)"))) == 1


def test_a_row_cap_reached_by_a_batch_asks_each_relation_alone(
    endpoint, tmp_path
):
    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("e1", "a", rdflib.URIRef(EX + "Employee")),
    ])
    endpoint.row_cap = 2  # the two relations together reach it
    endpoint.selects.clear()
    answer = set(nl.execute_datalog_program("ans(x) :- Employee(x)"))
    assert answer == {(f"{EX}e1",), (f"{EX}m1",)}
    assert len(endpoint.selects) == 3  # the batch, then each alone
    assert "VALUES ?c" in endpoint.selects[0]


@pytest.mark.parametrize("comparison", ["!=", "=="])
def test_a_text_with_a_line_break_is_compared_here(
    endpoint, tmp_path, comparison
):
    """rdflib writes a text with a line break as a long string, which a
    backslash and a quote at its end escape out of: the text, given by the
    Python API, is neither in a FILTER nor in VALUES, the rows are compared
    here. (The atoms asked one by one raise for it, in pandas.)"""
    text = 'x\n\\"'
    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m2", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "name", rdflib.Literal("safe")),
        ("m2", "name", rdflib.Literal(text)),
    ])
    with nl.scope as e:
        e.ans[e.x] = e.Manager(e.x) & e.name(e.x, e.n) & (
            e.n != text if comparison == "!=" else e.n == text
        )
        answer = set(nl.solve_all()["ans"].as_pandas_dataframe()
                     .itertuples(index=False))
    assert answer == {(EX + ("m1" if comparison == "!=" else "m2"),)}
    pushed = [s for s in endpoint.selects if "DISTINCT" in s]
    assert pushed and not any("FILTER" in s or "VALUES" in s for s in pushed)


@pytest.mark.parametrize("query, filtered", [
    ("ans(x, n) :- Manager(x), name(x, n), (n < 'b')", False),
    ("ans(x, n) :- Manager(x), name(x, n), (n >= 'b')", False),
    ("ans(x, n) :- Manager(x), name(x, n), (n != 'b')", True),
    ("ans(x, n) :- Manager(x), name(x, n), (n == 'b')", True),
    ("ans(x, a) :- Manager(x), age(x, a), (a > 40)", True),
])
def test_an_order_of_texts_is_compared_here_not_filtered(
    endpoint, tmp_path, monkeypatch, query, filtered
):
    """Endpoints order texts by code points or, Java ones, by UTF-16 code
    units: only the equality of a text is a FILTER; a number's order is."""
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    nl = _live(endpoint, tmp_path, [
        (m, "a", rdflib.URIRef(EX + "Manager")) for m in ("m1", "m2", "m3")
    ] + [
        ("m1", "name", rdflib.Literal("a")),
        ("m2", "name", rdflib.Literal("b")),
        ("m3", "name", rdflib.Literal("\U0001f600")),  # above U+FFFF
        ("m1", "age", rdflib.Literal(31)),
        ("m2", "age", rdflib.Literal(52)),
    ])
    together = set(nl.execute_datalog_program(query))
    assert together
    pushed = [s for s in endpoint.selects if "DISTINCT" in s]
    assert pushed and any("FILTER" in s for s in pushed) == filtered
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert set(nl.execute_datalog_program(query)) == together


def test_the_assistant_sees_a_live_relation_with_its_arity(nl, endpoint):
    """Its relation is empty in the engine: the assistant is told its
    columns and that a query gives its rows, and finds a value by asking
    the endpoint for it, not by reading it whole."""
    from neurolang_apps.utils.llm.context import EngineContext

    context = EngineContext(nl)
    assert "- worksFor(c0, c1) [live]" in context.schema_summary()
    assert "a query must give some of its arguments" in context.describe(
        "worksFor"
    )
    found = context.search_values(f"{EX}acme", "worksFor")
    assert f"worksFor(<{EX}e1>, <{EX}acme>)" in found
    assert f"worksFor(<{EX}m1>, <{EX}acme>)" in found
    assert all("VALUES" in s for s in endpoint.selects)
    assert "No fact of worksFor" in context.search_values("acme", "worksFor")


def test_a_live_class_is_searched_by_an_iri(nl):
    from neurolang_apps.utils.llm.context import EngineContext

    context = EngineContext(nl)
    assert f"Manager(<{EX}m1>)" in context.search_values(
        f"{EX}m1", "Manager"
    )
    assert f"Manager(<{EX}m1>)" in context.search_values(
        f"<{EX}m1>", "Manager"
    )
    assert "No fact of Manager" in context.search_values(
        f"{EX}e1", "Manager"
    )


def test_the_column_of_a_live_relation_is_searched(nl, endpoint):
    from neurolang_apps.utils.llm.context import EngineContext

    context = EngineContext(nl)
    endpoint.selects.clear()
    assert "No fact of worksFor" in context.search_values(
        f"{EX}acme", "worksFor", column=0
    )
    found = context.search_values(f"{EX}acme", "worksFor", column="c1")
    assert f"worksFor(<{EX}e1>, <{EX}acme>)" in found
    assert "no column" in context.search_values(
        f"{EX}acme", "worksFor", column=5
    )


def test_a_text_with_a_quote_and_a_backslash_is_found_exactly(
    endpoint, tmp_path
):
    from neurolang_apps.utils.llm.context import EngineContext

    label = "O'Brien \\ x"
    nl = _live(endpoint, tmp_path, [
        ("e1", "name", rdflib.Literal(label)),
        ("e1", "a", rdflib.URIRef(EX + "Employee")),
    ])
    found = EngineContext(nl).search_values(label, "name")
    assert f"name(<{EX}e1>, " in found


def test_a_column_with_too_many_facts_is_told_why(endpoint, tmp_path):
    from neurolang_apps.utils.llm.context import EngineContext

    nl = _live(endpoint, tmp_path, [
        ("e1", "worksFor", rdflib.URIRef(EX + "acme")),
        ("e2", "worksFor", rdflib.URIRef(EX + "acme")),
        ("e1", "a", rdflib.URIRef(EX + "Employee")),
    ], max_rows=1)
    found = EngineContext(nl).search_values(f"{EX}acme", "worksFor")
    assert "column 1: " in found and "more than 1 rows" in found


def test_a_search_without_predicate_tells_of_the_live_ones(nl):
    from neurolang_apps.utils.llm.context import EngineContext

    context = EngineContext(nl)
    found = context.search_values("zzz")
    assert found.startswith("No stored value contains 'zzz'.")
    assert "worksFor" in found and "not searched" in found
    assert "search_values" in context.describe("worksFor")


def test_an_iri_of_a_live_labelled_entity_gets_a_note(endpoint, tmp_path):
    """A query naming an entity by its IRI is told its label, asked of
    the endpoint for that IRI only."""
    from neurolang_apps.utils.tui.constant_notes import identifier_notes

    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "name", rdflib.Literal("Bob")),
        ("m2", "name", rdflib.Literal("Zed")),
        ("m3", "a", rdflib.URIRef(EX + "Manager")),
    ])
    program = (
        f"ans(x) :- name(x, n), (x == '{EX}m1'), (x == '{EX}m2'), "
        f"(x == '{EX}m3')"
    )
    del endpoint.selects[:]
    notes = identifier_notes(nl, program, ["name"])
    assert [n.split(" is an")[0] for n in notes] == [
        f"'{EX}m1'", f"'{EX}m2'"
    ]
    assert notes[0].endswith(
        "labelled 'Bob' in name: name it by its label, e.g. "
        "name(x, 'Bob'), so the query can be checked by reading it."
    )
    assert len(endpoint.selects) == 1 and "VALUES" in endpoint.selects[0]


def _labelled(endpoint, tmp_path):
    """A session over an endpoint whose ``worksFor`` is labelled."""
    return _live(endpoint, tmp_path, [
        ("e1", "worksFor", rdflib.URIRef(EX + "acme")),
        ("e2", "worksFor", rdflib.URIRef(EX + "globex")),
        ("e1", "a", rdflib.URIRef(EX + "Employee")),
        ("worksFor", rdflib.RDFS.label, rdflib.Literal("works for")),
        ("worksFor", rdflib.RDFS.label,
         rdflib.Literal("travaille", lang="fr")),
        ("Manager", rdflib.RDFS.label, rdflib.Literal("boss", lang="en")),
    ])


def test_a_live_relation_is_documented_with_its_label(endpoint, tmp_path):
    from neurolang_apps.utils.llm.context import EngineContext

    nl = _labelled(endpoint, tmp_path)
    documentation = nl.predicate_documentation()
    assert documentation["worksFor"].description == f"works for ({EX}worksFor)"
    assert documentation["Manager"].description == f"boss ({EX}Manager)"
    assert "age" not in documentation
    assert f"works for ({EX}worksFor)" in EngineContext(nl).schema_summary()
    assert len(endpoint.labels) == 1 and "VALUES" in endpoint.labels[0]


def test_a_failed_label_fetch_leaves_the_relations_undocumented(
    endpoint, tmp_path
):
    endpoint.fail = True
    nl = _labelled(endpoint, tmp_path)
    assert not nl.predicate_documentation()


def test_a_query_over_a_documented_relation_asks_no_label(endpoint, tmp_path):
    nl = _labelled(endpoint, tmp_path)
    del endpoint.labels[:]
    answer = nl.execute_datalog_program("ans(x) :- worksFor(x, y)")
    assert set(answer) == {(f"{EX}e1",), (f"{EX}e2",)}
    assert not endpoint.labels


def test_a_query_reading_a_documented_relation_gets_its_note(
    endpoint, tmp_path
):
    from neurolang_apps.utils.tui.constant_notes import identifier_notes

    nl = _labelled(endpoint, tmp_path)
    notes = identifier_notes(nl, "ans(x) :- worksFor(x, y)", [])
    assert notes == [
        f"worksFor is works for ({EX}worksFor): write its label in a "
        "comment on the line of the atom, e.g. worksFor(x0, x1)  "
        f"% works for ({EX}worksFor)"
    ]
    commented = identifier_notes(
        nl, f"ans(x) :- worksFor(x, y)  % works for ({EX}worksFor)", [],
    )
    assert commented == []  # said once: the note is not repeated


def test_labels_over_max_rows_are_left_out(endpoint, tmp_path, caplog):
    nl = _labelled(endpoint, tmp_path)
    assert nl.predicate_documentation()
    nl = _live(endpoint, tmp_path, [
        ("worksFor", rdflib.RDFS.label, rdflib.Literal("works for")),
        ("Manager", rdflib.RDFS.label, rdflib.Literal("boss")),
    ], max_rows=1)
    assert not nl.predicate_documentation()
    assert "max_rows" in caplog.text


def test_the_label_follows_the_order_of_the_text_languages(
    endpoint, tmp_path
):
    triples = [
        ("Manager", rdflib.RDFS.label, rdflib.Literal("chef", lang="fr")),
        ("Manager", rdflib.RDFS.label, rdflib.Literal("boss", lang="en")),
        ("Manager", rdflib.RDFS.label, rdflib.Literal("jefe", lang="es")),
    ]
    nl = _live(endpoint, tmp_path, triples, text_languages=["fr", "en"])
    assert nl.predicate_documentation()["Manager"].description == (
        f"chef ({EX}Manager)"
    )
    nl = _live(endpoint, tmp_path, triples, text_languages=["en", "fr"])
    assert nl.predicate_documentation()["Manager"].description == (
        f"boss ({EX}Manager)"
    )


def test_a_documentation_of_the_user_is_kept(endpoint, tmp_path):
    nl = NeurolangPDL()
    nl.document_predicate("Manager", "mine")
    _live(endpoint, tmp_path, [
        ("Manager", rdflib.RDFS.label, rdflib.Literal("boss")),
    ], nl=nl)
    description = nl.predicate_documentation()["Manager"].description
    assert "mine" in description and "boss" in description


def test_a_label_that_is_the_name_is_not_documented(endpoint, tmp_path):
    from neurolang_apps.utils.tui.constant_notes import identifier_notes

    nl = _live(endpoint, tmp_path, [
        ("Employee", rdflib.RDFS.label, rdflib.Literal("employee")),
        ("worksFor", rdflib.RDFS.label, rdflib.Literal("Works For")),
    ])
    assert "Employee" not in nl.predicate_documentation()
    assert "worksFor" in nl.predicate_documentation()
    assert not identifier_notes(nl, "ans(x) :- Employee(x)", [])


def test_a_confined_session_logs_the_labels_and_loads(
    endpoint, tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv(CONFINE_ENV, str(tmp_path))
    nl = _live(endpoint, tmp_path, [
        ("Manager", rdflib.RDFS.label, rdflib.Literal("boss")),
    ])
    assert not nl.predicate_documentation() and not endpoint.labels
    assert "were not fetched" in caplog.text


def test_names_label_names_a_live_relation_by_the_label_of_the_endpoint(
    endpoint, tmp_path
):
    obo = "http://purl.obolibrary.org/obo/"
    endpoint.tbox = "".join(
        f"<{obo}{name}> <{RDF}type> <{OWL}{kind}> .\n"
        for name, kind in [
            ("UBERON_1", "Class"), ("UBERON_2", "Class"),
            ("BFO_0000050", "ObjectProperty"),
        ]
    ).encode()
    endpoint.data = rdflib.Graph()
    for name, label in [
        ("UBERON_1", "temporal lobe"), ("UBERON_2", "brain"),
        ("BFO_0000050", "part of"),
    ]:
        endpoint.data.add((rdflib.URIRef(obo + name), rdflib.RDFS.label,
                           rdflib.Literal(label)))
    for subject, kind in [("a", "UBERON_1"), ("b", "UBERON_2")]:
        endpoint.data.add((rdflib.URIRef(EX + subject), rdflib.RDF.type,
                           rdflib.URIRef(obo + kind)))
    endpoint.data.add((rdflib.URIRef(EX + "a"),
                       rdflib.URIRef(obo + "BFO_0000050"),
                       rdflib.URIRef(EX + "b")))
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{obo}UBERON_2",
             "live": True}, tmp_path, "engine",
    )  # a live ontology is named by its labels by default
    assert {"uberon_temporal_lobe", "uberon_brain", "bfo_part_of"} <= (
        live_relations(nl)
    )
    assert len(endpoint.labels) == 1 and "VALUES" in endpoint.labels[0]
    answer = nl.execute_datalog_program(
        "ans(x) :- uberon_temporal_lobe(x) & bfo_part_of(x, y) "
        "& uberon_brain(y)"
    )
    assert set(answer) == {(f"{EX}a",)}
    assert len(endpoint.labels) == 1  # the documentation reused them
    assert nl.predicate_documentation()["bfo_part_of"].description == (
        f"part of ({obo}BFO_0000050)"
    )


def test_names_local_gives_the_names_of_the_iris_of_a_live_ontology(
    endpoint, tmp_path
):
    nl = _live(endpoint, tmp_path, [
        ("Manager", rdflib.RDFS.label, rdflib.Literal("boss")),
    ], names="local")
    assert "Manager" in live_relations(nl)
    assert not any(name.endswith("_boss") for name in live_relations(nl))


def test_a_failed_label_fetch_in_label_mode_warns_of_the_local_names(
    endpoint, tmp_path, caplog
):
    endpoint.fail = True
    nl = _live(endpoint, tmp_path, [
        ("Manager", rdflib.RDFS.label, rdflib.Literal("boss")),
    ], names="label")
    assert "fell back to local names" in caplog.text
    assert "Manager" in live_relations(nl)


def test_a_live_relation_is_asked_for_the_values_a_disjunction_binds(
    nl, endpoint
):
    """A bind join: the endpoint is asked for the IRIs the ``|`` lists,
    not for every row of worksFor (nor taken, holding none, for empty)."""
    answer = nl.execute_datalog_program(
        f"ans(x, c) :- worksFor(x, c), (c == '{EX}acme' | c == '{EX}other')"
    )
    assert set(answer) == {(f"{EX}e1", f"{EX}acme"), (f"{EX}m1", f"{EX}acme")}
    (query,) = endpoint.selects
    assert f"<{EX}acme>" in query and f"<{EX}other>" in query


def test_a_live_atom_with_a_constant_binds_the_values_of_another(
    nl, endpoint
):
    """A bind join by a live atom: the join is not asked at once (a
    condition of a function), the atom with a constant is asked first and
    the other only for the IRIs it gives, not for every row of age."""
    answer = nl.execute_datalog_program(
        f"ans(x, a) :- worksFor(x, '{EX}globex'), age(x, a), (a + 1 > 40)"
    )
    assert set(answer) == {(f"{EX}e2", 52)}
    ages = [q for q in endpoint.selects if f"<{EX}age>" in q]
    assert len(ages) == 1 and f"<{EX}e2>" in ages[0]
    assert f"<{EX}e1>" not in ages[0]


@pytest.mark.parametrize("query, clause, answer", [
    ("ans(x) :- worksFor(x, c), name(x, n), str_contains(n, 'cm')",
     "CONTAINS(STR(", {"e1", "e2"}),
    ("ans(x) :- worksFor(x, c), name(x, n), str_contains(n, 'zz')",
     "CONTAINS(STR(", set()),
    ("ans(x) :- worksFor(x, c), name(x, n), strstarts(n, 'ac')",
     "STRSTARTS(STR(", {"e1", "e2"}),
    ("ans(x) :- worksFor(x, c), name(x, n), strends(n, 'me')",
     "STRENDS(STR(", {"e1", "e2"}),
    # the text of an IRI
    ("ans(x) :- worksFor(x, c), name(x, n), str_contains(x, 'e1')",
     "CONTAINS(STR(", {"e1"}),
    ("ans(x) :- worksFor(x, c), name(x, n), (strlen(n) > 3)",
     "STRLEN(STR(", {"e1", "e2"}),
    ("ans(x) :- worksFor(x, c), name(x, n), (strlen(n) >= 5)",
     "STRLEN(STR(", set()),
    ("ans(x) :- worksFor(x, c), name(x, n), (ucase(n) != 'ZED')",
     "UCASE(STR(", {"e1", "e2"}),
    # the case functions are pre-filters (loose_text_functions)
    ("ans(x) :- worksFor(x, c), name(x, n), (lcase(n) != 'zed')",
     "LCASE(STR(", {"e1", "e2"}),
    ("ans(x) :- worksFor(x, c), name(x, n), (strlen(n) < 5)", None,
     {"e1", "e2"}),
    # the order of texts is made here
    ("ans(x) :- worksFor(x, c), name(x, n), (lcase(n) > 'a')", None,
     {"e1", "e2"}),
    # a regular expression of the subset the endpoints read as Python
    ("ans(x) :- worksFor(x, c), name(x, n), regex(n, '^a(c|x)m+e?$')",
     None, {"e1", "e2"}),
    ("ans(x) :- worksFor(x, c), name(x, n), regex(n, '^a(c|x)m+e?')",
     "REGEX(STR(", {"e1", "e2"}),
    # a function of a function
    ("ans(x) :- worksFor(x, c), name(x, n), "
     "str_contains(ucase(lcase(n)), 'ACM')", "UCASE(LCASE(STR(",
     {"e1", "e2"}),
    # a class inside a class is read differently by the endpoints
    ("ans(x) :- worksFor(x, c), name(x, n), regex(n, '^a[a-c[x]]')", None,
     set()),
    ("ans(x) :- worksFor(x, c), name(x, n), regex(n, '^a[a-c]me')",
     "REGEX(STR(", {"e1", "e2"}),
    ("ans(x) :- worksFor(x, c), name(x, n), regex(n, '(?i)ACME')", None,
     {"e1", "e2"}),
    # a number is not a text: its value is not its lexical form
    ("ans(x) :- worksFor(x, c), age(x, a), str_contains(a, '5')",
     "CONTAINS(STR(", {"e2"}),
])
def test_a_text_function_is_filtered_by_the_endpoint_as_here(
    nl, endpoint, monkeypatch, query, clause, answer
):
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    for name in ("str_contains", "strstarts", "strends", "lcase", "ucase",
                 "strlen", "regex"):
        nl.add_symbol(engine_registry.BUILTIN_SYMBOLS[name], name=name)
    together = {x for (x, *_) in nl.execute_datalog_program(query)}
    assert together == {EX + e for e in answer}
    (asked,) = [s for s in endpoint.selects if "DISTINCT" in s]
    assert (clause is None) or clause in asked
    assert clause or "FILTER" not in asked
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert {
        x for (x, *_) in nl.execute_datalog_program(query)
    } == together


def test_a_text_condition_on_one_atom_is_asked_of_the_endpoint(nl, endpoint):
    """An atom alone, whose rows a condition of its text keeps, is asked
    with it, not for every row (the cap of its rows is the endpoint's
    answer's)."""
    nl.add_symbol(
        engine_registry.BUILTIN_SYMBOLS["str_contains"], name="str_contains"
    )
    answer = nl.execute_datalog_program(
        "ans(x, n) :- name(x, n), str_contains(n, 'cm')"
    )
    assert set(answer) == {(f"{EX}e1", "acme"), (f"{EX}e2", "acme")}
    (query,) = endpoint.selects
    assert "CONTAINS(STR(" in query


@pytest.mark.parametrize("query, wanted, grouped", [
    ("ans(c, count(x)) :- worksFor(x, c)",
     {("acme", 2), ("globex", 1)}, True),
    ("ans(c, count(x)) :- worksFor(x, c), age(x, a)",
     {("acme", 1), ("globex", 1)}, True),
    ("ans(x, count(n)) :- name(x, n)", {("e1", 1), ("e2", 1)}, True),
    ("ans(count(x)) :- worksFor(x, c)", {(3,)}, True),
    ("ans(c, count(x)) :- worksFor(x, c), name(x, 'acme')",
     {("acme", 1), ("globex", 1)}, True),
    # integers are not counted by their text: asked again, counted here
    ("ans(x, count(a)) :- age(x, a)", {("e1", 2), ("e2", 1)}, True),
    ("ans(c, max(a)) :- worksFor(x, c), age(x, a)",
     {("acme", 32), ("globex", 52)}, False),
])
def test_a_count_is_a_group_by_of_the_endpoint(
    nl, endpoint, query, wanted, grouped
):
    """A count of rows of live relations is asked grouped by the endpoint
    where it counts as here (IRIs and texts); else the rows are asked."""
    answer = nl.execute_datalog_program(query)
    assert {tuple(v[len(EX):] if isinstance(v, str) else v for v in row)
            for row in answer} == wanted
    asked = [s for s in endpoint.selects if "GROUP BY" in s or (
        "COUNT(DISTINCT" in s
    )]
    assert bool(asked) == grouped
    assert len(endpoint.selects) == 1 + ("count(a)" in query)


def test_a_count_filtered_here_asks_the_rows(nl, endpoint):
    """A condition of a text or of two columns is judged here, so the rows
    are asked and counted here."""
    nl.add_symbol(
        engine_registry.BUILTIN_SYMBOLS["str_contains"], name="str_contains"
    )
    for body in ("name(x, n), str_contains(n, 'cm')",
                 "age(x, a), age(x, b), (a < b)"):
        endpoint.selects.clear()
        answer = nl.execute_datalog_program(
            f"ans(c, count(x)) :- worksFor(x, c), {body}"
        )
        assert {(c[len(EX):], n) for c, n in answer} <= {
            ("acme", 1), ("globex", 1)
        } and answer.is_empty() is False
        assert not any("GROUP BY" in s for s in endpoint.selects)


def test_a_count_with_a_negation_is_asked_with_its_minus(nl, endpoint):
    answer = nl.execute_datalog_program(
        "ans(c, count(x)) :- worksFor(x, c), ~Manager(x)"
    )
    assert {(c[len(EX):], n) for c, n in answer} == {
        ("acme", 1), ("globex", 1)
    }
    (query,) = endpoint.selects
    assert "GROUP BY" in query and " MINUS { " in query


def test_a_column_of_different_types_is_asked_atom_by_atom(
    endpoint, tmp_path, monkeypatch
):
    """A column of an integer and of a text is typed from the rows of each
    atom: the pushed join falls back, and answers as the atoms do."""
    from neurolang_apps.utils.sparql_endpoint import LiveSet

    nl = _live(endpoint, tmp_path, [
        ("e1", "worksFor", rdflib.URIRef(EX + "acme")),
        ("e2", "worksFor", rdflib.URIRef(EX + "acme")),
        ("e1", "name", rdflib.Literal(5)),
        ("e2", "name", rdflib.Literal("abc")),
    ])
    query = "ans(x) :- worksFor(x, c), name(x, n), (n == 5)"
    together = set(nl.execute_datalog_program(query))
    assert len([s for s in endpoint.selects if "DISTINCT" in s]) == 1
    monkeypatch.setattr(LiveSet, "source", None)  # each atom on its own
    assert set(nl.execute_datalog_program(query)) == together


@pytest.mark.parametrize("loose, pushed", [
    (["lcase", "ucase"], True), ([], False),
])
def test_a_case_function_is_a_pre_filter_if_the_entry_allows_it(
    endpoint, tmp_path, loose, pushed
):
    """``loose_text_functions`` lists the case functions asked of the
    endpoint, the rows checked here too."""
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True, "loose_text_functions": loose},
        tmp_path, "engine",
    )
    for name in ("str_contains", "lcase"):
        nl.add_symbol(engine_registry.BUILTIN_SYMBOLS[name], name=name)
    answer = nl.execute_datalog_program(
        "ans(x, n) :- worksFor(x, c), name(x, n), "
        "str_contains(lcase(n), 'acm')"
    )
    assert {n for _, n in answer} == {"acme"}
    (select,) = [s for s in endpoint.selects if "DISTINCT" in s]
    assert ("LCASE(STR(" in select) == pushed


def test_a_live_load_adds_the_text_functions_it_does_not_replace(
    endpoint, tmp_path
):
    """The ``live_builtins`` are in the engine after a live load, but a
    name the program has bound already is left alone."""
    nl = NeurolangPDL()
    nl.add_symbol(lambda text: "mine", name="lcase")
    engine_registry.load_ontology_entry(
        nl, {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True}, tmp_path, "engine",
    )
    answer = nl.execute_datalog_program(
        "ans(x, n) :- worksFor(x, c), name(x, n), "
        "str_contains(ucase(n), 'ACM')"
    )
    assert {n for _, n in answer} == {"acme"}
    assert nl.symbol_table["lcase"].value("Z") == "mine"


@pytest.mark.parametrize("builtins", ["lcase", ["no_such_function"]])
def test_live_builtins_are_names_of_builtins(endpoint, tmp_path, builtins):
    with pytest.raises(EndpointError, match="live_builtins"):
        engine_registry.load_ontology_entry(
            NeurolangPDL(),
            {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
             "live": True, "live_builtins": builtins}, tmp_path, "engine",
        )


def test_the_label_of_an_iri_is_asked_once(endpoint, tmp_path):
    """An IRI of a query is not asked again by the next one, with its
    label or without."""
    from neurolang_apps.utils.tui.constant_notes import identifier_notes

    nl = _labelled(endpoint, tmp_path)
    program = f"ans(x) :- worksFor(x, '{EX}nowhere'), name(x, '{EX}e1')"
    first = identifier_notes(nl, program, ["rdfs_label"])
    asked = len(endpoint.labels)
    assert identifier_notes(nl, program, ["rdfs_label"]) == first
    assert len(endpoint.labels) == asked


def test_the_note_of_a_class_has_an_atom_of_one_variable(endpoint, tmp_path):
    from neurolang_apps.utils.tui.constant_notes import identifier_notes

    nl = _labelled(endpoint, tmp_path)
    (note,) = identifier_notes(nl, "ans(x) :- Manager(x)", [])
    assert "e.g. Manager(x0)  % " in note


def test_a_comment_in_a_string_does_not_say_the_note(endpoint, tmp_path):
    from neurolang_apps.utils.tui.constant_notes import identifier_notes

    nl = _labelled(endpoint, tmp_path)
    program = f"ans(x) :- worksFor(x, y), (x == 'a%works for ({EX}worksFor)')"
    assert identifier_notes(nl, program, [])


def _failing(endpoint, tmp_path, **entry):
    """A session of live relations of *endpoint* (a manager working for
    acme), asked on a query only after it is set to fail."""
    return _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "worksFor", rdflib.URIRef(EX + "acme")),
    ], **entry)


def test_a_refused_request_is_told_to_the_agent_in_words(endpoint, tmp_path):
    from urllib.error import HTTPError

    from neurolang_apps.utils.llm.validation import error_message

    nl = _failing(endpoint, tmp_path)
    endpoint.broken = True
    query = f'ans(x) :- worksFor(x, "{EX}acme")'
    with pytest.raises(EndpointFailure) as raised:
        nl.execute_datalog_program(query)
    assert isinstance(raised.value.__cause__, HTTPError)
    message = error_message(nl, raised.value, query, "datalog")
    assert "the live relation worksFor from 127.0.0.1" in message
    assert "HTTP 500" in message and "after " in message
    assert message.endswith(DEFAULTS["agent_advice"]["refused"])
    assert "SELECT" not in message and "VALUES" not in message


@pytest.mark.parametrize("status, kind", [(503, "failed"), (400, "refused")])
def test_retries_used_up_are_told_to_the_agent_in_words(
    endpoint, tmp_path, monkeypatch, status, kind
):
    from neurolang_apps.utils import sparql_endpoint
    from neurolang_apps.utils.llm.validation import error_message

    slept = []
    monkeypatch.setattr(sparql_endpoint, "sleep", slept.append)
    nl = _failing(endpoint, tmp_path, retry_statuses=[status])
    endpoint.busy = status
    query = f'ans(x) :- worksFor(x, "{EX}acme")'
    with pytest.raises(EndpointFailure) as raised:
        nl.execute_datalog_program(query)
    assert raised.value.kind == kind and slept == [2.0] * len(slept) != []
    message = error_message(nl, raised.value, query, "datalog")
    assert "the live relation worksFor from 127.0.0.1" in message
    assert f"HTTP {status}" in message
    assert message.endswith(DEFAULTS["agent_advice"][kind])
    assert "/sparql" not in message and "SELECT" not in message


def test_a_closure_is_named_without_its_path_notation_in_a_failure():
    from neurolang_apps.utils.sparql_endpoint import failure_of

    relation = LiveRelation(
        endpoint="http://h.org/sparql", iri=EX + "partOf", arity=2,
        path="+",
    )
    for name, named in (("partOf", "partOf"), ("", EX + "partOf")):
        text = str(failure_of(relation._replace(name=name), OSError("x"), 1))
        assert text.startswith(
            f"Reading the transitive closure of {named} from h.org failed"
        )


def test_an_endpoint_that_does_not_answer_is_told_as_a_timeout(
    endpoint, tmp_path
):
    from neurolang_apps.utils.llm.validation import error_message

    nl = _failing(endpoint, tmp_path, timeout=0.2)
    endpoint.stalls = 0.6
    with pytest.raises(EndpointFailure) as raised:
        nl.execute_datalog_program("ans(x) :- Manager(x)")
    message = error_message(nl, raised.value, "", "datalog")
    assert "the live relation Manager from 127.0.0.1" in message
    assert "no answer within 0.2 s (timeout)" in message
    assert message.endswith(DEFAULTS["agent_advice"]["timeout"])


def test_a_too_big_relation_keeps_its_own_advice(endpoint, tmp_path):
    from neurolang_apps.utils.llm.validation import error_message

    nl = _failing(endpoint, tmp_path, max_rows=0)
    with pytest.raises(EndpointError) as raised:
        nl.execute_datalog_program("ans(x) :- Manager(x)")
    assert error_message(nl, raised.value, "", "datalog") == str(raised.value)


def test_a_query_stopped_for_its_time_names_the_live_relations_it_reads(
    endpoint, tmp_path
):
    from neurolang_apps.utils.llm.validation import run_preview

    nl = _failing(endpoint, tmp_path)
    endpoint.stalls = 4
    host = endpoint.url.split("/")[2]
    preview = run_preview(
        nl, f'ans(x) :- worksFor(x, "{EX}acme"), Manager(x)', "datalog",
        timeout=1,
    )
    assert not preview.ok
    assert preview.text.startswith("The query ran for more than 1 s")
    assert (
        f"It reads the live relations worksFor ({host}, with a constant) and "
        f"Manager ({host}, no constant: fetched whole). "
        + DEFAULTS["agent_advice"]["timeout"]
    ) in preview.text
    assert "SELECT" not in preview.text


def test_a_batch_or_labels_the_endpoint_refuses_are_left_out(
    endpoint, tmp_path, caplog
):
    from neurolang_apps.utils.sparql_endpoint import fetch_batch, fetch_labels

    nl = _failing(endpoint, tmp_path)
    table = nl.program_ir.symbol_table
    relations = {
        Symbol(name): table[Symbol(name)].value.relation
        for name in ("Manager", "Employee")
    }
    endpoint.broken = True
    assert fetch_batch(relations) == {}
    assert fetch_labels(relations[Symbol("Manager")], [EX + "m1"]) == {}
    assert "were not fetched" in caplog.text


def test_a_relation_united_names_its_prefixed_predicate_in_a_failure(
    nl, endpoint, other_endpoint, tmp_path
):
    """The first endpoint's relation moved to its prefixed name is read as
    that name: a failure and the relations a query reads name it so."""
    from neurolang_apps.utils.llm.validation import error_message, live_reads

    load_other(nl, other_endpoint, tmp_path)
    table = nl.program_ir.symbol_table
    moved = table[Symbol("endpoint_worksFor")]
    assert moved.value.relation.name == "endpoint_worksFor"
    assert isinstance(moved.value, LiveSet)
    assert table[Symbol("localhost_worksFor")].value.relation.name == (
        "localhost_worksFor"
    )
    endpoint.broken = True
    query = f'ans(x) :- endpoint_worksFor(x, "{EX}acme")'
    with pytest.raises(EndpointFailure) as raised:
        nl.execute_datalog_program(query)
    message = error_message(nl, raised.value, query, "datalog")
    assert "the live relation endpoint_worksFor from 127.0.0.1" in message
    # the name the endpoints share is read as each of its members
    assert live_reads(nl, f'ans(x) :- worksFor(x, "{EX}acme")').startswith(
        "It reads the live relations endpoint_worksFor (127.0.0.1:"
    )
    reads = live_reads(nl, "ans(x) :- worksFor(x, c)")
    assert "endpoint_worksFor (127.0.0.1:" in reads
    assert "localhost_worksFor (localhost:" in reads
    assert reads.count("no constant: fetched whole") == 2
    assert live_reads(nl, f'ans(x) :- worksFor(x, "{EX}acme")').count(
        "with a constant"
    ) == 2
    assert live_reads(nl, "ans(x) :- worksFor(x, 3)").count(
        "no constant"
    ) == 2  # a number is not asked in VALUES
    assert live_reads(nl, "ans(x :-") == ""


def test_a_reply_that_is_not_results_fails_but_a_bad_limit_does_not(
    endpoint, tmp_path, monkeypatch
):
    from neurolang_apps.utils import sparql_endpoint

    relation = LiveRelation(endpoint.url, EX + "worksFor", 2)
    monkeypatch.setattr(
        sparql_endpoint, "reply",
        lambda *args: ("application/sparql-results+json", b"[]", {}),
    )
    with pytest.raises(EndpointFailure, match="not SPARQL results"):
        sparql_endpoint.run_select(relation, lambda limit: "")

    def misconfigured(*args):
        raise KeyError("timeout")

    monkeypatch.setattr(sparql_endpoint, "reply", misconfigured)
    with pytest.raises(KeyError):
        sparql_endpoint.run_select(relation, lambda limit: "")


# The transitive closure of a live property, asked as a property path.
PART_OF = f"<{EX}partOf>"
TBOX_PATHS = TBOX + (
    f"{PART_OF} <{RDF}type> <{OWL}ObjectProperty> .\n"
    f"<{EX}label> <{RDF}type> <{OWL}DatatypeProperty> .\n"
).encode()
CLOSURE = "tc(x, y) :- partOf(x, y)\ntc(x, z) :- partOf(x, y), tc(y, z)\n"
#: A chain a>b>c>d, a diamond e>f,g>h and a cycle i>j>k>i, partOf edges.
EDGES = [
    ("a", "b"), ("b", "c"), ("c", "d"), ("e", "f"), ("e", "g"), ("f", "h"),
    ("g", "h"), ("i", "j"), ("j", "k"), ("k", "i"),
]


def _graph(edges):
    return [(s, "partOf", rdflib.URIRef(EX + o)) for s, o in edges] + [
        (s, "label", rdflib.Literal(f"the {s}")) for s, _ in edges
    ]


def _paths_session(endpoint, tmp_path, edges=EDGES, **entry):
    endpoint.tbox = TBOX_PATHS
    return _live(endpoint, tmp_path, _graph(edges), **entry)


def _closed(edges):
    """The naive least fixpoint of the two rules."""
    closed = {(EX + s, EX + o) for s, o in edges}
    while True:
        new = {(a, d) for a, b in closed for c, d in closed if b == c}
        if new <= closed:
            return closed
        closed |= new


@pytest.mark.parametrize("right", [True, False])
def test_a_closure_is_asked_as_a_property_path_in_one_request(
    endpoint, tmp_path, right
):
    nl = _paths_session(endpoint, tmp_path)
    step = "partOf(x, y), tc(y, z)" if right else "tc(x, y), partOf(y, z)"
    answer = nl.execute_datalog_program(
        f"tc(x, y) :- partOf(x, y)\ntc(x, z) :- {step}\n"
        f"ans(d) :- tc(\"{EX}a\", d)"
    )
    assert set(answer) == {(EX + "b",), (EX + "c",), (EX + "d",)}
    (query,) = endpoint.selects
    assert f"{PART_OF}+" in query and "VALUES" in query


@pytest.mark.parametrize("start", ["a", "e", "i"])
def test_a_closure_answers_as_the_chase_of_its_rules(
    endpoint, tmp_path, start
):
    """The chain, the diamond and the cycle: the rows of the closure are
    those of the least fixpoint of the rules, from either end."""
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    closed = _closed(EDGES)
    down = nl.execute_datalog_program(f'ans(d) :- tc("{EX}{start}", d)')
    assert set(down) == {(d,) for s, d in closed if s == EX + start}
    up = nl.execute_datalog_program(f'ans(s) :- tc(s, "{EX}{start}")')
    assert set(up) == {(s,) for s, d in closed if d == EX + start}
    assert all(f"{PART_OF}+" in q for q in endpoint.selects)
    assert len(endpoint.selects) == 2


def test_an_unbound_closure_is_refused_with_its_advice(endpoint, tmp_path):
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    with pytest.raises(EndpointError, match="bind a column"):
        nl.execute_datalog_program("ans(x, y) :- tc(x, y)")
    assert endpoint.selects == []


def test_an_unbound_closure_is_asked_if_the_entry_allows_it(
    endpoint, tmp_path
):
    nl = _paths_session(endpoint, tmp_path, path_unbound="allow")
    nl.execute_datalog_program(CLOSURE)
    answer = nl.execute_datalog_program("ans(x, y) :- tc(x, y)")
    assert set(answer) == _closed(EDGES)
    (query,) = endpoint.selects
    assert f"{PART_OF}+" in query


def test_a_closure_joined_with_a_live_atom_is_one_select(endpoint, tmp_path):
    """The label of the ancestor: neither end of the closure is a constant,
    the one is bound by the other atom and, by it, the other end."""
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    answer = nl.execute_datalog_program(
        f'ans(l) :- tc("{EX}a", d), label(d, l)'
    )
    assert set(answer) == {("the b",), ("the c",)}
    (query,) = endpoint.selects
    assert f"{PART_OF}+" in query and f"<{EX}label>" in query
    answer = nl.execute_datalog_program(
        'ans(d) :- label(s, "the a"), tc(s, d)'
    )  # the closure is bound by the label, from its other end
    assert set(answer) == {(EX + "b",), (EX + "c",), (EX + "d",)}
    assert endpoint.selects[-1].count("SELECT") == 1
    assert f"{PART_OF}+" in endpoint.selects[-1]


def test_a_closure_joined_with_an_unselective_atom_is_refused(
    endpoint, tmp_path
):
    """A join with an atom that binds nothing is the whole closure."""
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    with pytest.raises(EndpointError, match="bind a column"):
        nl.execute_datalog_program("ans(s, l) :- label(s, l), tc(s, d)")
    assert not any("+" in query for query in endpoint.selects)


def test_two_joined_closures_with_nothing_bound_are_refused(
    endpoint, tmp_path
):
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    with pytest.raises(EndpointError, match="bind a column"):
        nl.execute_datalog_program("ans(x, z) :- tc(x, y), tc(y, z)")
    assert endpoint.selects == []


def test_a_closure_chained_from_a_constant_is_one_select(endpoint, tmp_path):
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    answer = nl.execute_datalog_program(
        f'ans(z) :- tc("{EX}a", y), tc(y, z)'
    )
    assert set(answer) == {(EX + "c",), (EX + "d",)}
    (query,) = endpoint.selects
    assert query.count(f"{PART_OF}+") == 2


def test_an_equality_with_a_constant_binds_a_closure(endpoint, tmp_path):
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    answer = nl.execute_datalog_program(f'ans(d) :- tc(x, d), (x == "{EX}a")')
    assert set(answer) == {(EX + "b",), (EX + "c",), (EX + "d",)}


def test_a_negated_closure_is_evaluated_by_its_rules(endpoint, tmp_path):
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    answer = nl.execute_datalog_program("ans(x) :- partOf(x, y), ~tc(y, x)")
    assert set(answer) == {(EX + s,) for s in "abcefg"}
    assert not any("+" in query for query in endpoint.selects)


def test_several_queries_of_a_program_each_ask_the_closure(
    endpoint, tmp_path
):
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    for start in "ae":
        nl.execute_datalog_program(f'ans(d) :- tc("{EX}{start}", d)')
    assert len(endpoint.selects) == 2
    assert all(f"{PART_OF}+" in query for query in endpoint.selects)


def test_the_rows_of_a_closure_over_max_rows_are_refused(endpoint, tmp_path):
    nl = _paths_session(endpoint, tmp_path, max_rows=1)
    nl.execute_datalog_program(CLOSURE)
    with pytest.raises(EndpointError, match=r"partOf>\+ has more than 1"):
        nl.execute_datalog_program(f'ans(d) :- tc("{EX}a", d)')


def test_solve_all_keeps_the_closure_predicate(endpoint, tmp_path):
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(CLOSURE)
    solution = nl.solve_all()
    assert set(solution["tc"].as_pandas_dataframe().itertuples(
        index=False, name=None
    )) == _closed(EDGES)


@pytest.mark.parametrize("rules", [
    "tc(x, y) :- partOf(x, y)\ntc(x, z) :- partOf(x, y), partOf(y, z)\n",
    CLOSURE + "tc(x, y) :- label(x, y)\n",
    CLOSURE + "tc(x, y) :- partOf(y, x)\n",
    "tc(x, y) :- partOf(x, y)\ntc(x, z) :- partOf(x, y), tc(z, y)\n",
])
def test_other_rules_are_not_a_closure(endpoint, tmp_path, rules):
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(rules)
    nl.execute_datalog_program(f'ans(d) :- tc("{EX}a", d)')
    assert not any("+" in query for query in endpoint.selects)


def test_other_rules_evaluate_as_before(endpoint, tmp_path):
    """Two steps, which is no closure, are two joins of the property."""
    nl = _paths_session(endpoint, tmp_path)
    answer = nl.execute_datalog_program(
        "tc(x, y) :- partOf(x, y)\n"
        "tc(x, z) :- partOf(x, y), partOf(y, z)\n"
        f'ans(d) :- tc("{EX}a", d)'
    )
    assert set(answer) == {(EX + "b",), (EX + "c",)}


def test_paths_false_leaves_the_rules_alone(endpoint, tmp_path):
    nl = _paths_session(endpoint, tmp_path, paths=False)
    nl.execute_datalog_program(CLOSURE)
    answer = nl.execute_datalog_program(f'ans(d) :- tc("{EX}a", d)')
    assert set(answer) == {(EX + "b",), (EX + "c",), (EX + "d",)}
    assert not any("+" in query for query in endpoint.selects)
    assert len(endpoint.selects) > 1  # round by round


def test_a_closure_of_a_property_of_literals_is_not_asked(
    endpoint, tmp_path
):
    nl = _paths_session(endpoint, tmp_path)
    nl.execute_datalog_program(
        "tc(x, y) :- age(x, y)\ntc(x, z) :- age(x, y), tc(y, z)\n"
    )
    nl.execute_datalog_program("ans(d) :- tc(x, d)")
    assert not any("+" in query for query in endpoint.selects)


def test_path_unbound_is_refused_if_it_is_not_known(endpoint, tmp_path):
    with pytest.raises(EndpointError, match="path_unbound"):
        _paths_session(endpoint, tmp_path, path_unbound="sometimes")


@pytest.mark.parametrize("paths", ["false", 0, None])
def test_paths_is_refused_if_it_is_not_a_boolean(endpoint, tmp_path, paths):
    with pytest.raises(EndpointError, match="paths is true or false"):
        _paths_session(endpoint, tmp_path, paths=paths)


LIVE = "NEUROLANG_LIVE_WIKIDATA"
WIKIDATA = "https://query.wikidata.org/sparql"
P279 = "http://www.wikidata.org/prop/direct/P279"
WD = "http://www.wikidata.org/entity/"


@pytest.mark.skipif(not os.environ.get(LIVE), reason=f"set {LIVE} to ask "
                    "query.wikidata.org")
@pytest.mark.parametrize("query, minimum", [
    (f'ans(c) :- sub("{WD}Q11081", c)', 200),
    (f'ans(d) :- sub(d, "{WD}Q41112")', 100),
])
def test_wikidata_subclasses_are_one_request(query, minimum, tmp_path, caplog):
    caplog.set_level("INFO", logger="neurolang_apps.utils.sparql_endpoint")
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(nl, {
        "endpoint": WIKIDATA, "live": True, "names": "local",
        "query": f"CONSTRUCT {{ <{P279}> a <{OWL}ObjectProperty> }} WHERE {{}}",
    }, tmp_path, "engine")
    assert live_relations(nl) == {"P279"}
    caplog.clear()  # the load asked the label of the property
    answer = nl.execute_datalog_program(
        "sub(x, y) :- P279(x, y)\nsub(x, z) :- P279(x, y), sub(y, z)\n"
        + query
    )
    assert len(answer) >= minimum
    queries = [r.getMessage() for r in caplog.records if "SPARQL" in
               r.getMessage() and "rows in" in r.getMessage()]
    assert len(queries) == 1 and f"<{P279}>+" in queries[0]


# A relation an entry defines with a template of triple patterns.
EMPLOYER = (
    f"?v0 <{EX}worksFor> ?c . ?c <{EX}label> ?v1 ."
)
TEMPLATES = {"employer": {
    "sparql": EMPLOYER, "doc": "employer(e, text): the label of the "
    "organisation e works for", "required": [1], "iris": [0],
}}
TEMPLATE_GRAPH = [
    ("e1", "worksFor", rdflib.URIRef(EX + "acme")),
    ("e2", "worksFor", rdflib.URIRef(EX + "globex")),
    ("e1", "a", rdflib.URIRef(EX + "Employee")),
    ("e2", "a", rdflib.URIRef(EX + "Employee")),
    ("acme", "label", rdflib.Literal("Acme")),
    ("globex", "label", rdflib.Literal("Globex")),
]


def _templates(endpoint, tmp_path, **entry):
    endpoint.tbox = TBOX_PATHS
    return _live(endpoint, tmp_path, TEMPLATE_GRAPH, **entry)


def test_a_template_is_a_relation_asked_with_its_constants(
    endpoint, tmp_path
):
    nl = _templates(endpoint, tmp_path, templates=TEMPLATES)
    assert "employer" in live_relations(nl)
    answer = nl.execute_datalog_program('ans(e) :- employer(e, "Acme")')
    assert set(answer) == {(EX + "e1",)}
    (query,) = endpoint.selects
    assert EMPLOYER in query and 'VALUES ?v1 { "Acme"' in query
    assert query.count("SELECT") == 1


def test_a_template_is_documented_for_the_assistant(endpoint, tmp_path):
    nl = _templates(endpoint, tmp_path, templates=TEMPLATES)
    documented = nl.predicate_documentation()["employer"]
    assert "the label of the organisation" in documented.description


def test_a_template_with_a_required_column_refuses_it_unbound(
    endpoint, tmp_path
):
    nl = _templates(endpoint, tmp_path, templates=TEMPLATES)
    with pytest.raises(EndpointError, match="columns 1 bound"):
        nl.execute_datalog_program("ans(e, t) :- employer(e, t)")
    assert endpoint.selects == []


@pytest.mark.parametrize("value", ["5", -1, 2.5, True, None])
def test_max_template_inputs_is_a_whole_number_of_at_least_0(
    endpoint, tmp_path, value
):
    with pytest.raises(EndpointError, match="max_template_inputs is a"):
        _templates(
            endpoint, tmp_path, templates=TEMPLATES, max_template_inputs=value
        )


def test_a_template_without_required_columns_is_asked_unbound(
    endpoint, tmp_path
):
    templates = {"employer": {"sparql": EMPLOYER}}
    nl = _templates(endpoint, tmp_path, templates=templates)
    answer = nl.execute_datalog_program("ans(e, t) :- employer(e, t)")
    assert set(answer) == {(EX + "e1", "Acme"), (EX + "e2", "Globex")}


def test_a_template_is_joined_with_a_live_atom_in_one_select(
    endpoint, tmp_path
):
    """The template is a group of the SELECT, its own variables renamed
    for each atom, joined with the triples of the other atoms."""
    nl = _templates(endpoint, tmp_path, templates=TEMPLATES)
    answer = nl.execute_datalog_program(
        'ans(e, c) :- employer(e, "Acme"), worksFor(e, c)'
    )
    assert set(answer) == {(EX + "e1", EX + "acme")}
    (query,) = endpoint.selects
    assert query.startswith("SELECT DISTINCT") and query.count("SELECT") == 1
    assert query.index("VALUES") < query.index("{ ?v") and (
        f"<{EX}label>" in query
    )


def test_two_atoms_of_a_template_have_each_their_own_variables(
    endpoint, tmp_path
):
    nl = _templates(endpoint, tmp_path, templates=TEMPLATES)
    nl.execute_datalog_program(
        'ans(a, b) :- employer(a, "Acme"), employer(b, "Globex"), '
        "worksFor(a, c), worksFor(b, c)"
    )
    (query,) = endpoint.selects
    assert len({v for v in query.split() if v.startswith("?t")}) == 2


def test_a_template_without_iris_is_not_joined_at_the_endpoint(
    endpoint, tmp_path
):
    """A column that may hold a literal is not joined by the endpoint:
    the atoms are asked one by one, with the constants they have."""
    templates = {"employer": {**TEMPLATES["employer"], "iris": []}}
    nl = _templates(endpoint, tmp_path, templates=templates)
    answer = nl.execute_datalog_program(
        'ans(e) :- employer(e, "Acme"), worksFor(e, c)'
    )
    assert set(answer) == {(EX + "e1",)}
    assert len(endpoint.selects) == 2


SEARCH = {"search": {
    "sparql": f"SERVICE <{EX}service> {{ ?v1 <{EX}name> ?v0 }}",
    "doc": "The entities named by a text.", "required": [0], "iris": [1],
}}


def _search(endpoint, tmp_path, rows=()):
    nl = _templates(endpoint, tmp_path, templates=SEARCH)
    endpoint.canned = lambda query: json_results(
        ["v0", "v1"], [{"v0": literal(t), "v1": uri(i)} for t, i in rows]
    )
    return nl


def json_results(variables, rows):
    return json.dumps({"head": {"vars": variables},
                       "results": {"bindings": rows}}).encode()


def literal(text):
    return {"type": "literal", "value": text}


def uri(iri):
    return {"type": "uri", "value": iri}


def test_a_template_with_a_service_asks_with_its_text_bound(
    endpoint, tmp_path
):
    nl = _search(endpoint, tmp_path, [("acme", EX + "e1")])
    answer = nl.execute_datalog_program("ans(e) :- search('acme', e)")
    assert set(answer) == {(EX + "e1",)}
    (query,) = endpoint.selects  # the text is bound outside the SERVICE
    assert query.index("VALUES ?v0") < query.index(f"SERVICE <{EX}service>")
    assert "FILTER" not in query
    endpoint.selects.clear()
    endpoint.canned = lambda query: json_results([], [])
    nl.execute_datalog_program("ans(e) :- search('acme', e), Manager(e)")
    (query,) = endpoint.selects  # joined: the service group, then the triple
    assert query.index("VALUES") < query.index("SERVICE") < query.index(
        f"a <{EX}Manager>"
    )


def test_a_template_with_a_service_is_not_asked_without_its_text(
    endpoint, tmp_path
):
    """A join in which a required column is not bound is refused as the
    atom alone is, with what to bind."""
    nl = _search(endpoint, tmp_path)
    for program in ("ans(t, e) :- search(t, e)",
                    "ans(e) :- search(t, e), Manager(e)"):
        with pytest.raises(EndpointError, match="columns 0 bound"):
            nl.execute_datalog_program(program)
    assert not any("SERVICE" in q for q in endpoint.selects)  # not asked


def test_a_search_of_several_constants_is_refused(endpoint, tmp_path):
    """A text is a search of the service: two constants of a required
    column, in a join or by the chase, are not asked."""
    nl = _search(endpoint, tmp_path, [("acme", EX + "e1")])
    with pytest.raises(
        EndpointError, match=r"columns 0 are bound to more than 5 values "
        r"\(max_template_inputs\).*at most 5 constants"
    ):
        nl.execute_datalog_program(
            "".join(f"w('{c}').\n" for c in "abcdef")
            + "ans(e) :- w(t), search(t, e)"
        )
    assert not any("SERVICE" in q for q in endpoint.selects)


def test_an_aggregation_filtered_on_a_search_text_is_not_pushed():
    """The filter of a text a template searches is not written, and the
    counts cannot be filtered again here: the aggregation is made here."""
    from neurolang_apps.utils.sparql_pushdown import (
        NotPushed, OfText, Pattern, fetch_pattern,
    )

    pattern = Pattern(
        (("n", "?v1"),), (), values=(("?v0", "'a'"),),
        filters=(("?v0", OfText((), operator.contains), "a"),),
        blocks=("SERVICE <s> { ?v1 <n> ?v0 }",), inputs=("?v0",),
        group=((), (("n", "?v1"),)), named=True,
    )
    with pytest.raises(NotPushed, match="aggregation filtered"):
        fetch_pattern(None, pattern)
    with pytest.raises(NotPushed, match="more than one constant"):
        fetch_pattern(None, pattern._replace(
            values=pattern.values + (("?v0", "'b'"),), group=()
        ))


def test_a_template_is_not_pushed_in_a_negation_or_batched(
    endpoint, tmp_path
):
    nl = _search(endpoint, tmp_path, [("acme", EX + "e1")])
    answer = nl.execute_datalog_program(
        "ans(e) :- Employee(e), ~search('acme', e)"
    )
    assert set(answer) == {(EX + "e2",)}
    assert all("Employee" not in q for q in endpoint.selects
               if "SERVICE" in q)  # asked alone, not in the negation


def test_the_closure_of_a_property_is_asked_from_a_searched_entity():
    """The variables of a search of a constant are bound, as a constant is:
    a closure from them is asked."""
    from neurolang_apps.utils.sparql_pushdown import Pattern

    pattern = Pattern(
        ("?v1", "?v2"), (("?v1", "<p>+", "?v2"),), paths=("<p>+",),
        blocks=("SERVICE <s> { ?v1 <n> ?v0 }",), inputs=("?v0",),
    )
    assert pattern.unbound_paths() == ["<p>+"]
    assert pattern._replace(values=(("?v0", "'a'"),)).unbound_paths() == []


@pytest.mark.parametrize("templates, message", [
    ({"employer": {"sparql": f"?v0 <{EX}p> ?v2 ."}}, "no gap"),
    ({"employer": {"sparql": f"?x <{EX}p> ?y ."}}, "no gap"),
    ({"employer": {"sparql": "?v0 <"}}, "not a SPARQL graph pattern"),
    ({"employer": {"sparql": EMPLOYER, "required": [3]}}, "requires"),
    ({"employer": {"sparql": EMPLOYER, "iris": [3]}}, "requires or gives"),
    ({"employer": {"sparql": EMPLOYER + " # more"}}, "# comment"),
    ({"employer": {"sparql": "?v0 <p:a> ?v1 } VALUES ?z { 1"}},
     "unbalanced"),
    ({"employer": {"sparql": "?v0 <p:a> ?v1 . { ?v0 <p:b> ?o"}},
     "unbalanced"),
    ({"employer": {"sparql": "?v0 <p:a> ?v01 ."}}, "leading zeros"),
    ({"employer": {"sparql": '?v0 <p:a> ?v1 . FILTER(?v1 != """a # b""") '
                   "} VALUES ?z { 1"}}, "unbalanced"),
    ({"employer": {"sparql": EMPLOYER, "other": 1}}, "mapping of sparql"),
    ({"employer": EMPLOYER}, "mapping of sparql"),
    ({"not a name": {"sparql": EMPLOYER}}, "not a name"),
    (["employer"], "mapping from a name"),
])
def test_a_template_that_is_not_one_is_refused(
    endpoint, tmp_path, templates, message
):
    with pytest.raises(EndpointError, match=message):
        _templates(endpoint, tmp_path, templates=templates)


@pytest.mark.parametrize("sparql", [
    '?v0 <p:a> ?v1 . FILTER(?v1 != """x # y } z""")',
    "?v0 <p:a> ?v1 . FILTER(?v1 != \'\'\'x # y } z\'\'\')",
    '?v0 <p:a> $v1 . FILTER(?v1 != "a")',
])
def test_a_long_string_and_a_dollar_variable_are_read_as_such(
    endpoint, tmp_path, sparql
):
    nl = _templates(endpoint, tmp_path, templates={"t": {"sparql": sparql}})
    assert "t" in live_relations(nl)


def test_a_comment_mark_in_an_iri_or_a_string_is_no_comment(
    endpoint, tmp_path
):
    nl = _templates(endpoint, tmp_path, templates={"hash": {
        "sparql": f'?v0 <{EX}worksFor#> ?o . FILTER(?o != "x # y")',
    }})
    assert "hash" in live_relations(nl)


def test_the_prefix_of_an_endpoint_needs_no_declaration(endpoint, tmp_path):
    nl = _templates(endpoint, tmp_path, templates={"search": {
        "sparql": 'SERVICE wikibase:mwapi { bd:serviceParam wikibase:api '
        '"EntitySearch" ; mwapi:search ?v0 . ?v1 wikibase:apiOutputItem '
        "mwapi:item . }",
    }})
    assert "search" in live_relations(nl)


def test_the_assistant_searches_through_a_template_relation(
    endpoint, tmp_path
):
    from neurolang_apps.utils.llm.context import EngineContext

    nl = _search(endpoint, tmp_path, [("acme", EX + "e1")])
    context = EngineContext(nl)
    described = context.describe("search")
    assert "The entities named by a text." in described
    assert "the text to search, a value of column 0" in described
    found = context.search_values("acme", "search")
    assert f"{EX}e1" in found
    (query,) = endpoint.selects  # the text column only, not the entity one
    assert "VALUES ?v0" in query
    refused = context.search_values(f"{EX}e1", "search", column=1)
    assert "column 1: " in refused and "columns 0 bound" in refused


def test_the_labels_of_the_triples_of_the_entry_document_its_relations(
    tmp_path
):
    from neurolang_apps.utils.sparql_endpoint import file_labels

    path = tmp_path / "labels.nt"
    path.write_text(
        f'<{EX}p> <{RDFS}label> "instance of"@en .\n'
        f'<{EX}p> <{RDFS}label> "instance de"@fr .\n'
        f'<{EX}q> <{RDFS}label> "plain" .\n'
        f'<{EX}r> <{RDFS}label> "autre"@fr .\n'
    )
    assert file_labels([path], ["en"]) == {
        f"{EX}p": "instance of", f"{EX}q": "plain"
    }


def test_a_template_cannot_take_the_name_of_a_bound_predicate(
    endpoint, tmp_path
):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,)], name="employer")
    with pytest.raises(EndpointError, match="bound already"):
        _templates(endpoint, tmp_path, nl=nl, templates=TEMPLATES)


def test_a_template_is_no_limit_of_the_endpoint():
    from neurolang_apps.utils.sparql_endpoint import endpoint_relation

    relation = endpoint_relation({"endpoint": "http://e/", "live": True,
                                  "templates": TEMPLATES})
    assert all(name != "templates" for name, _ in relation.limits)


@pytest.mark.skipif(not os.environ.get(LIVE), reason=f"set {LIVE} to ask "
                    "query.wikidata.org")
def test_wikidata_entity_search_is_one_request(tmp_path, caplog):
    caplog.set_level("INFO", logger="neurolang_apps.utils.sparql_endpoint")
    search = (
        '?v0 <http://wikiba.se/ontology#apiOutputItem> '
        '<https://www.mediawiki.org/ontology#API/item> .'
    )
    service = (
        "SERVICE <http://wikiba.se/ontology#mwapi> { "
        '<http://www.bigdata.com/rdf#serviceParam> '
        '<http://wikiba.se/ontology#endpoint> "www.wikidata.org" ; '
        '<http://wikiba.se/ontology#api> "EntitySearch" ; '
        "<https://www.mediawiki.org/ontology#API/search> ?v1 ; "
        '<https://www.mediawiki.org/ontology#API/language> "en" . '
        + search + " }"
    )
    nl = NeurolangPDL()
    engine_registry.load_ontology_entry(nl, {
        "endpoint": WIKIDATA, "live": True, "names": "local",
        "query": f"CONSTRUCT {{ <{P279}> a <{OWL}ObjectProperty> }} WHERE {{}}",
        "templates": {"search": {"sparql": service, "required": [1]}},
    }, tmp_path, "engine")
    caplog.clear()
    answer = nl.execute_datalog_program('ans(q) :- search(q, "hippocampus")')
    assert WD + "Q74363" in {row[0] for row in answer}
    queries = [r.getMessage() for r in caplog.records if "rows in" in
               r.getMessage()]
    assert len(queries) == 1 and "mwapi" in queries[0]


# Live SPARQL fails loudly: what an endpoint says in its headers, its
# replies' syntax, and what the data is against its declarations.

ONE_ROW = json.dumps({"results": {"bindings": [
    {"v0": {"type": "uri", "value": EX + "m1"}}
]}}).encode()
MANAGER = [("m1", "a", rdflib.URIRef(EX + "Manager"))]


def construct_entry(endpoint, **entry):
    return {"endpoint": endpoint.url, "classes_under": f"{EX}Employee",
            **entry}


def test_a_construct_reply_with_as_many_triples_as_the_row_cap_is_an_error(
    endpoint, tmp_path
):
    triples = len(TBOX.splitlines())
    endpoint.row_cap = triples
    with pytest.raises(EndpointError, match="row cap"):
        sparql_endpoint.fetch_triples(construct_entry(endpoint), tmp_path)
    assert not list(tmp_path.glob("*"))
    endpoint.row_cap = triples + 1
    assert sparql_endpoint.fetch_triples(construct_entry(endpoint), tmp_path)


def test_a_construct_reply_of_no_triple_warns_and_is_not_cached(
    endpoint, tmp_path
):
    endpoint.tbox = b""
    entry = construct_entry(endpoint)
    with pytest.warns(UserWarning, match="gives no triples"):
        path = sparql_endpoint.fetch_triples(entry, tmp_path)
    assert path.read_bytes() == b""
    endpoint.tbox = TBOX
    path = sparql_endpoint.fetch_triples(entry, tmp_path)  # asked again
    assert path.read_bytes() == TBOX


@pytest.mark.parametrize("line", [
    b'<http://e/s> <http://e/p> "a"@en--ltr .\n',
    b"<http://e/s> <http://e/p> <<( <http://e/a> <http://e/b> "
    b"<http://e/c> )>> .\n",
])
def test_rdf_12_syntax_in_a_construct_reply_is_an_error_in_words(
    endpoint, tmp_path, line
):
    endpoint.tbox = line
    with pytest.raises(EndpointError, match="RDF 1.2"):
        sparql_endpoint.fetch_triples(construct_entry(endpoint), tmp_path)


def test_a_partial_answer_of_virtuoso_is_refused(endpoint, tmp_path):
    nl = _live(endpoint, tmp_path, MANAGER)
    endpoint.extra_headers = {
        DEFAULTS["partial_header"]: DEFAULTS["partial_value"]
    }
    with pytest.raises(EndpointError, match="partial result"):
        nl.execute_datalog_program("ans(x) :- Manager(x)")
    endpoint.extra_headers = {DEFAULTS["partial_header"]: "OK"}
    assert len(set(nl.execute_datalog_program("ans(x) :- Manager(x)"))) == 1


def test_a_column_of_mixed_types_warns_naming_relation_and_column(
    endpoint, tmp_path
):
    nl = _live(endpoint, tmp_path, [
        ("m1", "age", rdflib.Literal(3)),
        ("m2", "age", rdflib.Literal("old")),
    ])
    with pytest.warns(UserWarning, match=r"column 1 of age.*as str"):
        nl.execute_datalog_program("ans(x, a) :- age(x, a)")
    nl = _live(endpoint, tmp_path / "d", [
        ("m3", "age", rdflib.Literal("2.5", datatype=rdflib.XSD.decimal)),
    ])
    with pytest.warns(UserWarning, match=r"columns \[1\] of age.*floats"):
        nl.execute_datalog_program("ans(x, a) :- age(x, a)")


def test_a_text_constant_with_no_row_names_the_languages_searched(
    endpoint, tmp_path
):
    nl = _live(endpoint, tmp_path, [
        ("m1", "name", rdflib.Literal("globex", lang="en-GB")),
    ])
    with pytest.warns(UserWarning, match=r"\['en'\] \(text_languages\)"):
        assert not set(nl.execute_datalog_program(
            'ans(x) :- name(x, "globex")'
        ))


def test_a_literal_where_an_iri_was_declared_is_joined_here_with_a_warning(
    endpoint, tmp_path
):
    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "worksFor", rdflib.Literal("acme")),
    ])
    endpoint.selects.clear()
    with pytest.warns(UserWarning, match="declared to be an IRI"):
        answer = set(nl.execute_datalog_program(
            "ans(x, c) :- Manager(x), worksFor(x, c)"
        ))
    assert answer == {(EX + "m1", "acme")}
    assert any("DISTINCT" in select for select in endpoint.selects)


def test_the_graphs_of_a_query_rdflib_does_not_parse_are_found_by_text():
    entry = {"endpoint": "http://e/sparql", "query": (
        "VERSION '1.2' CONSTRUCT { ?s ?p ?o } FROM <http://e/g1> "
        "FROM NAMED <http://e/g2> WHERE { ?s ?p <<( ?s ?p ?o )>> }"
    )}
    with pytest.warns(UserWarning, match="not parsed here"):
        assert sparql_endpoint.query_graphs(entry) == ("http://e/g1",)


def test_malformed_templates_of_the_server_warn(monkeypatch):
    monkeypatch.setenv(sparql_endpoint.TEMPLATES_ENV, "{not json")
    with pytest.warns(UserWarning, match="no template is trusted"):
        assert sparql_endpoint.trusted_templates("http://e/sparql") == {}


def test_a_triple_term_of_a_result_is_written_in_n_triples():
    triple = {"type": "triple", "value": {
        "subject": {"type": "uri", "value": EX + "s"},
        "predicate": {"type": "uri", "value": EX + "p"},
        "object": {"type": "triple", "value": {
            "subject": {"type": "bnode", "value": "b"},
            "predicate": {"type": "uri", "value": EX + "q"},
            "object": {"type": "literal", "value": "x", "xml:lang": "en"},
        }},
    }}
    text = sparql_endpoint.term_value(sparql_endpoint.term_of(triple))
    assert text == (
        f"<<( <{EX}s> <{EX}p> <<( _:b <{EX}q> \"x\"@en )>> )>>"
    )


def test_the_test_of_a_term_that_is_not_its_text_is_sparql_1_1():
    """The test of a term whose text is not its value is SPARQL 1.1, and
    true of a triple term (STR of which is an error)."""
    from neurolang_apps.utils.sparql_pushdown import (
        NOT_ITS_TEXT, TEXT_DATATYPES,
    )

    test = NOT_ITS_TEXT.format(v="?x")
    assert test.startswith("!(isIRI(?x) || isLiteral(?x) && datatype(?x) IN")
    assert "dirLangString" in TEXT_DATATYPES
    query = f"ASK {{ BIND(<{EX}a> AS ?x) FILTER({test}) }}"
    assert not rdflib.Graph().query(query).askAnswer
    query = f'ASK {{ BIND("a"@en AS ?x) FILTER({test}) }}'
    assert not rdflib.Graph().query(query).askAnswer
    query = f"ASK {{ BIND(1 AS ?x) FILTER({test}) }}"
    assert rdflib.Graph().query(query).askAnswer
    query = f"ASK {{ BIND(BNODE() AS ?x) FILTER({test}) }}"
    assert rdflib.Graph().query(query).askAnswer


def test_a_request_sends_its_graphs_as_default_graph_uri(endpoint, tmp_path):
    nl = _live(endpoint, tmp_path, MANAGER, graphs=[EX + "g"])
    endpoint.posts.clear()
    nl.execute_datalog_program("ans(x) :- Manager(x)")
    (posted,) = endpoint.posts
    assert posted["default-graph-uri"] == [EX + "g"]
    assert f"FROM <{EX}g>" in posted["query"][0]


def test_a_post_that_is_not_allowed_is_asked_again_once_as_a_get(
    endpoint, tmp_path
):
    nl = _live(endpoint, tmp_path, MANAGER, graphs=[EX + "g"])
    for status in DEFAULTS["get_statuses"]:
        endpoint.post_status = status
        endpoint.posts.clear()
        endpoint.gets.clear()
        nl.execute_datalog_program("ans(x) :- Manager(x)")
        assert len(endpoint.posts) == 1
        (got,) = endpoint.gets
        assert got["default-graph-uri"] == [EX + "g"]
        assert got["query"][0].startswith("SELECT")
    endpoint.post_status = 404  # another status is not asked again
    endpoint.gets.clear()
    with pytest.raises(EndpointError):
        nl.execute_datalog_program("ans(x) :- Manager(x)")
    assert not endpoint.gets
