"""Live relations of a SPARQL endpoint (sparql_endpoint): the classes and
properties of its ontology are asked for at each query, from an endpoint
served here, which counts the requests."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

import pytest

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
).encode()
# What the endpoint holds, by class or property.
ROWS = {
    f"{EX}Employee": [(f"{EX}e1",), (f"{EX}e2",)],
    f"{EX}Manager": [(f"{EX}m1",)],
    f"{EX}worksFor": [
        (f"{EX}e1", f"{EX}acme"), (f"{EX}e2", f"{EX}globex"),
        (f"{EX}m1", f"{EX}acme"),
    ],
    f"{EX}age": [(f"{EX}e1", 31), (f"{EX}e2", 52)],
}


def _binding(value):
    if isinstance(value, int):
        return {"type": "literal", "value": str(value),
                "datatype": f"{XSD}integer"}
    return {"type": "uri", "value": value}


class Endpoint(BaseHTTPRequestHandler):
    """Answers a CONSTRUCT with the ontology and a SELECT with the rows of
    the class or property it asks, all of them: the filtering is the
    engine's. It keeps the SELECT queries."""

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        query = parse_qs(self.rfile.read(length).decode())["query"][0]
        if query.lstrip().startswith(("CONSTRUCT", "PREFIX")):
            kind, body = "application/n-triples", TBOX
        else:
            self.server.selects.append(query)
            iri = re.search(r"<([^>]+)> \?v1|a <([^>]+)>", query)
            rows = ROWS[iri.group(1) or iri.group(2)]
            kind, body = "application/sparql-results+json", json.dumps({
                "results": {"bindings": [
                    {f"v{i}": _binding(v) for i, v in enumerate(row)}
                    for row in rows
                ]},
            }).encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def endpoint():
    server = HTTPServer(("127.0.0.1", 0), Endpoint)
    server.selects = []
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


def test_a_constant_is_bound_in_the_query(nl, endpoint):
    answer = nl.execute_datalog_program(f'ans(x) :- worksFor(x, "{EX}acme")')
    assert set(answer) == {(f"{EX}e1",), (f"{EX}m1",)}  # filtered here
    (query,) = endpoint.selects
    assert f"VALUES ?v1 {{ <{EX}acme> \"{EX}acme\" }}" in query
    assert "VALUES ?v0" not in query


def test_a_number_is_a_number(nl, endpoint):
    assert set(nl.execute_datalog_program("ans(x) :- age(x, 52)")) == {
        (f"{EX}e2",)
    }
    assert f'VALUES ?v1 {{ "52"^^<{XSD}integer> }}' in endpoint.selects[0]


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


def test_a_confined_server_asks_no_endpoint(nl, endpoint, tmp_path, monkeypatch):
    monkeypatch.setenv(CONFINE_ENV, str(tmp_path))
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
