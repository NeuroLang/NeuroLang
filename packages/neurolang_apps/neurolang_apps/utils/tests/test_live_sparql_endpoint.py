"""Live relations of a SPARQL endpoint (sparql_endpoint): the classes and
properties of its ontology are asked for at each query, from an endpoint
served here, which counts the requests."""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

import pytest
import rdflib

from neurolang.confine import CONFINE_ENV, ConfinedError
from nl_expr.exceptions import NeuroLangException
from neurolang.frontend import NeurolangPDL
from neurolang_apps.utils import engine_registry
from neurolang_apps.utils.sparql_endpoint import DEFAULTS, EndpointError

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
    ("e2", "age", rdflib.Literal(52, datatype=rdflib.XSD.int)),
    ("e1", "name", rdflib.Literal("acme", lang="en")),
    ("e2", "name", rdflib.Literal("acme")),
]:
    DATA.add((rdflib.URIRef(EX + _s), rdflib.URIRef(EX + _p), _o))


class Endpoint(BaseHTTPRequestHandler):
    """Answers a CONSTRUCT with the ontology and a SELECT from DATA, with
    rdflib, as an endpoint does. It keeps the SELECT queries."""

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        query = parse_qs(self.rfile.read(length).decode())["query"][0]
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", self.server.moved_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if query.lstrip().startswith(("CONSTRUCT", "PREFIX")):
            kind, body = "application/n-triples", TBOX
        else:
            self.server.selects.append(query)
            kind = "application/sparql-results+json"
            body = DATA.query(query).serialize(format="json")
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # where a redirection of the POST leads
        body = b'{"results": {"bindings": []}}'
        self.send_response(200)
        self.send_header("Content-Type", "application/sparql-results+json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def endpoint():
    server = HTTPServer(("127.0.0.1", 0), Endpoint)
    server.selects = []
    server.moved_to = None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.url = f"http://127.0.0.1:{server.server_port}/sparql"
    yield server
    server.shutdown()
    server.server_close()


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


def test_a_literal_is_filtered_here_not_bound(nl, endpoint):
    """VALUES matches RDF terms exactly: "acme" would miss "acme"@en, and
    52 "52"^^xsd:int."""
    answer = nl.execute_datalog_program('ans(x) :- name(x, "acme")')
    assert set(answer) == {(f"{EX}e1",), (f"{EX}e2",)}
    assert set(nl.execute_datalog_program("ans(x) :- age(x, 52)")) == {
        (f"{EX}e2",)
    }
    assert all("VALUES" not in query for query in endpoint.selects)


def test_each_query_asks_the_endpoint(nl, endpoint):
    for _ in range(2):
        nl.execute_datalog_program("ans(x) :- Manager(x)")
    assert len(endpoint.selects) == 2


def test_the_subclasses_of_the_ontology_apply(nl, endpoint):
    assert set(nl.execute_datalog_program("ans(x) :- Employee(x)")) == {
        (f"{EX}e1",), (f"{EX}e2",), (f"{EX}m1",)
    }
    assert len(endpoint.selects) == 2  # Employee and Manager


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


def test_a_curie_literal_is_filtered_here_not_bound(
    endpoint, tmp_path, monkeypatch
):
    """"MESH:D001234" has a scheme as a CURIE has, and is no IRI."""
    monkeypatch.setitem(globals(), "TBOX", TBOX + (
        f"<{EX}xref> <{RDF}type> <{OWL}AnnotationProperty> .\n"
    ).encode())
    DATA.add((rdflib.URIRef(EX + "e1"), rdflib.URIRef(EX + "xref"),
              rdflib.Literal("MESH:D001234")))
    nl = NeurolangPDL()
    try:
        engine_registry.load_ontology_entry(nl, {
            "endpoint": endpoint.url, "classes_under": f"{EX}Employee",
            "live": True}, tmp_path, "engine")
        answer = nl.execute_datalog_program(
            'ans(x) :- xref(x, "MESH:D001234")')
    finally:
        DATA.remove((None, rdflib.URIRef(EX + "xref"), None))
    assert set(answer) == {(f"{EX}e1",)}
    assert all("VALUES" not in query for query in endpoint.selects)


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
