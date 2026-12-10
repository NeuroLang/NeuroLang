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
from neurolang_apps.utils.sparql_endpoint import (
    DEFAULTS, EndpointError, live_relations,
)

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
            kind = "application/n-triples"
            body = getattr(self.server, "tbox", TBOX)
        elif getattr(self.server, "fail", False) and "label" in query:
            self.send_error(500)
            return
        else:
            asked = "labels" if f"<{RDFS}label>" in query else "selects"
            getattr(self.server, asked).append(query)
            kind = "application/sparql-results+json"
            body = getattr(self.server, "data", DATA).query(query).serialize(
                format="json"
            )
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
    server.labels = []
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


def test_a_text_is_bound_as_its_literals_a_number_filtered_here(
    nl, endpoint
):
    """VALUES matches RDF terms exactly: a text is bound as a plain
    literal, an xsd:string and one of each of ``text_languages`` ("acme"
    and "acme"@en), a number is filtered here (52 is "52"^^xsd:int)."""
    answer = nl.execute_datalog_program('ans(x) :- name(x, "acme")')
    assert set(answer) == {(f"{EX}e1",), (f"{EX}e2",)}
    assert '"acme"@en' in endpoint.selects[-1]
    assert set(nl.execute_datalog_program("ans(x) :- age(x, 52)")) == {
        (f"{EX}e2",)
    }
    assert "VALUES" not in endpoint.selects[-1]


def test_each_query_asks_the_endpoint(nl, endpoint):
    for _ in range(2):
        nl.execute_datalog_program("ans(x) :- Manager(x)")
    assert len(endpoint.selects) == 2


def test_the_subclasses_of_the_ontology_apply(nl, endpoint):
    assert set(nl.execute_datalog_program("ans(x) :- Employee(x)")) == {
        (f"{EX}e1",), (f"{EX}e2",), (f"{EX}m1",)
    }
    assert len(endpoint.selects) == 2  # Employee and Manager


def test_the_relations_rules_read_are_asked_together(nl, endpoint):
    """Rules reading live relations without constants ask them in one
    query, the IRIs of each arity in ``VALUES``, not one query each."""
    answer = nl.execute_datalog_program(
        "p(x) :- worksFor(x, c)\np(x) :- name(x, n)\nans(x) :- p(x)"
    )
    assert set(answer) == {(f"{EX}e1",), (f"{EX}e2",), (f"{EX}m1",)}
    (query,) = endpoint.selects
    assert f"VALUES ?c {{ <{EX}name> <{EX}worksFor> }}" in query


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


def test_a_curie_literal_is_bound_as_a_literal(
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


def test_a_wrong_arity_is_refused_before_the_endpoint_is_asked(nl, endpoint):
    endpoint.selects.clear()
    with pytest.raises(NeuroLangException):
        nl.execute_datalog_program("ans(x) :- worksFor(x), name(x, n)")
    assert not endpoint.selects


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


def test_the_log_of_a_repl_query_has_its_sparql_queries(endpoint, tmp_path):
    """The log of a query in the REPL page (its reply's output, under its
    last line) has each SPARQL query it asked: its endpoint, rows, time and
    text."""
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
    assert log("ans(x) :- Manager(x)").count("SPARQL ") == 1  # its own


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
    asked = " ".join(endpoint.selects)
    assert ('"acme"@de' in asked) == bool(languages)
    assert '"acme"@en' not in asked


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


@pytest.mark.parametrize("query", [
    "ans(x) :- age(x, 'a\\u0041')",
    "ans(x) :- Manager(x), age(x, 'a\\u0041')",
    "ans(x) :- Manager(x), age(x, a), (a == 'a\\u0041')",
    "ans(x) :- Manager(x), age(x, a), (a != 'a\\u0041')",
])
def test_a_text_with_a_backslash_before_u_is_compared_here(
    endpoint, tmp_path, query
):
    """SPARQL reads ``\\u0041`` as ``A`` before the strings: such a text is
    neither in VALUES nor in a FILTER, the rows are compared here."""
    nl = _live(endpoint, tmp_path, [
        ("m1", "a", rdflib.URIRef(EX + "Manager")),
        ("m2", "a", rdflib.URIRef(EX + "Manager")),
        ("m1", "age", rdflib.Literal("a\\u0041")),
        ("m2", "age", rdflib.Literal("aA")),
    ])
    together = set(nl.execute_datalog_program(query))
    assert together == {(EX + ("m2" if "!=" in query else "m1"),)}
    assert all("u0041" not in s for s in endpoint.selects)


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


def test_a_column_with_too_many_facts_is_told(endpoint, tmp_path):
    from neurolang_apps.utils.llm.context import EngineContext

    nl = _live(endpoint, tmp_path, [
        ("e1", "worksFor", rdflib.URIRef(EX + "acme")),
        ("e2", "worksFor", rdflib.URIRef(EX + "acme")),
        ("e1", "a", rdflib.URIRef(EX + "Employee")),
    ], max_rows=1)
    found = EngineContext(nl).search_values(f"{EX}acme", "worksFor")
    assert "column 1: more than max_rows facts" in found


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
        "comment after the atom."
    ]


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
