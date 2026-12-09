"""
Ontologies from a SPARQL endpoint: the triples a ``CONSTRUCT`` query of the
endpoint gives, kept in a file loaded as the files of an engine's
``ontologies`` are (:func:`~neurolang_apps.utils.engine_registry.
load_ontology_entry`).

An entry with ``endpoint`` (its address) says which triples with one of:

* ``query``: a ``CONSTRUCT`` query;
* ``graph``: the IRI of a named graph, all of its triples;
* ``classes_under``: the IRI of a class, it and its subclasses, at any
  depth, with their ``rdfs:subClassOf`` and labels.

An endpoint is never read whole. A reply of more than ``max_triples``
triples, or ``max_megabytes`` megabytes, is refused, and the endpoint has
``timeout`` seconds to answer: the defaults are those of
``sparql_endpoint.yaml``, which an entry may change. A reply is kept in
the cache directory, named by the endpoint and its query, and read from
there afterwards; deleting it fetches it again.

With ``live: true`` the entry's triples are only the ontology, whose classes
and properties are *live relations*: a rule body reading one asks the
endpoint (``SELECT``, the IRIs of the body in ``VALUES``, at most
``max_rows`` rows) when the chase evaluates it, and nothing is kept after
the query (:func:`register_live_relations`, :class:`LiveSet`).
"""
import hashlib
import json
import os
from pathlib import Path
from typing import AbstractSet, Any, Dict, NamedTuple, Tuple
from urllib.parse import urlencode
from urllib.request import (
    HTTPRedirectHandler, Request, build_opener,
)

import rdflib
import yaml
from neurolang.confine import check_read, confined_roots, is_web_address
from neurolang.frontend.probabilistic_frontend import only_constraints
from nl_core.datalog.ontologies_parser import term_value, uniform_columns
from nl_core.datalog.wrapped_collections import (
    OnDemandRelationalAlgebraSet, WrappedRelationalAlgebraSet,
)
from nl_expr.expressions import Constant, Symbol
from nl_expr.type_system import Unknown

DEFAULTS_FILE = Path(__file__).with_name("sparql_endpoint.yaml")
DEFAULTS = yaml.safe_load(DEFAULTS_FILE.read_text(encoding="utf-8"))

#: The variable giving the rows a live relation asks at most, over the
#: defaults: set in its sessions by the admin console of a REPL server.
MAX_ROWS_ENV = "NEUROLANG_SPARQL_MAX_ROWS"

#: The keys of an entry saying which triples of the endpoint.
SELECTORS = ("query", "graph", "classes_under")

# The formats asked for, N-Triples first (its triples are its lines), and
# the extension of the file of each, from which rdflib guesses it.
ACCEPT = (
    "application/n-triples, text/turtle;q=0.9, application/rdf+xml;q=0.8"
)
EXTENSIONS = {
    "application/n-triples": ".nt",
    "text/plain": ".nt",
    "text/turtle": ".ttl",
    "application/x-turtle": ".ttl",
    "application/rdf+xml": ".rdf",
}

CLASSES_UNDER = """\
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
CONSTRUCT {{
  ?c a owl:Class ; rdfs:subClassOf ?d ; rdfs:label ?label .
}} WHERE {{
  ?c rdfs:subClassOf* <{iri}> .
  OPTIONAL {{ ?c rdfs:subClassOf ?d . FILTER(isIRI(?d)) }}
  OPTIONAL {{ ?c rdfs:label ?label }}
}}"""


class EndpointError(ValueError):
    """The triples of an endpoint could not be read."""


class CheckedRedirects(HTTPRedirectHandler):
    """Refuses a redirection: urllib turns a redirected POST into a GET
    without its query, which would give an empty answer."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise EndpointError(
            f"{req.full_url} redirects to {newurl}: a redirection is not "
            "followed (the query would be lost); use that address as the "
            "endpoint"
        )


def urlopen(request, timeout):
    """Open *request*, whose redirections the confinement checks."""
    return build_opener(CheckedRedirects).open(request, timeout=timeout)


def construct_query(entry: Dict[str, Any]) -> str:
    """Return the ``CONSTRUCT`` query of the entry *entry*."""
    given = [key for key in SELECTORS if entry.get(key)]
    if len(given) != 1:
        raise EndpointError(
            f"the ontology of the endpoint {entry.get('endpoint')} needs one "
            f"of {', '.join(SELECTORS)}, not {', '.join(given) or 'none'}: "
            "an endpoint is never read whole"
        )
    if given[0] == "query":
        return entry["query"]
    if given[0] == "graph":
        return (
            "CONSTRUCT { ?s ?p ?o } WHERE { GRAPH <%s> { ?s ?p ?o } }"
            % entry["graph"]
        )
    return CLASSES_UNDER.format(iri=entry["classes_under"])


def describe(entry: Dict[str, Any]) -> str:
    """Return how the ontology of the entry *entry* is named, to the
    user: its endpoint and what it reads of it."""
    key = next((key for key in SELECTORS if entry.get(key)), None)
    return f"{entry['endpoint']} ({key}: {entry[key]})" if key else \
        entry["endpoint"]


def limits_of(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Return the limits of the entry *entry*: its own, else the
    ``max_rows`` of the environment (:data:`MAX_ROWS_ENV`, which the
    admin console of a REPL server sets), else the defaults."""
    defaults = dict(DEFAULTS)
    if os.environ.get(MAX_ROWS_ENV):
        try:
            defaults["max_rows"] = int(os.environ[MAX_ROWS_ENV])
        except ValueError:
            raise EndpointError(
                f"{MAX_ROWS_ENV} is not a whole number: "
                f"{os.environ[MAX_ROWS_ENV]!r}"
            ) from None
    return {name: entry.get(name, value) for name, value in defaults.items()}


def ask(entry: Dict[str, Any], query: str, accept: str):
    """
    Return the content type and the bytes of the reply of the endpoint of
    the entry *entry* to *query*, accepting the formats *accept*, within
    its limits.
    """
    limits = limits_of(entry)
    request = Request(
        entry["endpoint"],
        data=urlencode({"query": query}).encode("utf-8"),
        headers={
            "Accept": accept,
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "NeuroLang",
        },
    )
    most_bytes = int(float(limits["max_megabytes"]) * (1 << 20))
    with urlopen(request, timeout=float(limits["timeout"])) as reply:
        kind = reply.headers.get_content_type()
        data = reply.read(most_bytes + 1)
    if len(data) > most_bytes:
        raise EndpointError(
            f"the reply of {describe(entry)} is over "
            f"{limits['max_megabytes']} MB (max_megabytes)"
        )
    return kind, data


def fetch_triples(entry: Dict[str, Any], cache_dir: Path) -> Path:
    """
    Return the file of the triples of the entry *entry*, an endpoint and
    which of its triples, fetched into *cache_dir* unless it holds them.
    """
    query = construct_query(entry)
    key = hashlib.sha256(
        f"{entry['endpoint']}\n{query}".encode("utf-8")
    ).hexdigest()[:20]
    cache_dir = Path(cache_dir)
    for cached in sorted(cache_dir.glob(f"{key}.*")):
        return cached
    kind, data = ask(entry, query, ACCEPT)
    extension = EXTENSIONS.get(kind)
    if extension is None:
        raise EndpointError(
            f"{entry['endpoint']} answered {kind}, not RDF triples"
        )
    triples = _count_triples(data, extension)
    most = limits_of(entry)["max_triples"]
    if triples > int(most):
        raise EndpointError(
            f"{describe(entry)} gives {triples} triples, over the "
            f"{most} of max_triples: ask for fewer, or raise max_triples"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}{extension}"
    path.write_bytes(data)
    return path


def _count_triples(data: bytes, extension: str) -> int:
    """The number of triples of the reply *data* of the format of the
    files of *extension*: the lines of N-Triples, else those rdflib
    reads."""
    if extension == ".nt":
        return sum(
            1 for line in data.splitlines()
            if line.strip() and not line.lstrip().startswith(b"#")
        )
    import rdflib

    graph = rdflib.Graph()
    graph.parse(data=data, format="turtle" if extension == ".ttl" else "xml")
    return len(graph)


# Live relations: the classes and properties of an endpoint, asked for at
# every query rather than kept (an entry with ``live: true``).

ACCEPT_JSON = "application/sparql-results+json"

#: What an atom of a live relation asks: its columns ``?v0``, ``?v1``…, the
#: IRIs of the body in ``VALUES``, and the triples of the relation.
LIVE_QUERY = "SELECT {columns} WHERE {{ {values}{triples} }} LIMIT {limit}"
LIVE_TRIPLES = {
    1: "?v0 a {iri} .",
    2: "?v0 {iri} ?v1 .",
}


class LiveRelation(NamedTuple):
    """A relation read from an endpoint at query time: the class or
    property *iri* of *endpoint*, seen as a predicate of *arity* columns,
    with the *limits* the entry changes, as pairs; *unconfined* if it was
    registered by the server (an engine's own), which a confinement of the
    session does not bind."""

    endpoint: str
    iri: str
    arity: int
    limits: tuple = ()
    unconfined: bool = False


class LiveSet(OnDemandRelationalAlgebraSet):
    """The relation in the symbol table of a live relation: empty, as the
    instance of the chase drops it, and a relation of the program, which
    ``relation`` tells where to read (:meth:`rows`)."""

    def __init__(self, iterable=None, relation=None, **kwargs):
        super().__init__(iterable, **kwargs)
        self.relation = relation

    def rows(self, atoms):
        """The relation for the *atoms* of a body that read it, as a
        constant: the constants of the atoms are asked in the query, the
        other conditions filter the rows afterwards."""
        arguments = [atom.args for atom in atoms]
        bound = tuple(
            frozenset(args[column].value for args in arguments) if all(
                isinstance(args[column], Constant) for args in arguments
            ) else None
            for column in range(self.relation.arity)
        )
        return Constant[AbstractSet](
            WrappedRelationalAlgebraSet(fetch_rows(self.relation, bound)),
            verify_type=False,
        )


def live_values(bound) -> str:
    """The ``VALUES`` clauses binding the columns of *bound*, the constants
    of each (None for a column the body does not bind): only a column all
    of whose constants are web addresses, since ``VALUES`` matches RDF terms exactly
    and the other constants (a string, a number) may be a literal of any
    language or datatype, which the rows are filtered by afterwards."""
    clauses = []
    for column, constants in enumerate(bound):
        terms = [_iri_n3(constant) for constant in sorted(
            constants or (), key=str
        )]
        if terms and all(terms):
            clauses.append(f"VALUES ?v{column} {{ {' '.join(terms)} }} ")
    return "".join(clauses)


def _iri_n3(constant):
    """The N3 of the IRI *constant* is, or None if it is not one."""
    if not (isinstance(constant, str) and is_web_address(constant)):
        return None
    try:
        return rdflib.URIRef(constant).n3()
    except Exception:  # rdflib raises a bare Exception for an invalid IRI
        return None


def fetch_rows(relation: LiveRelation, bound) -> set:
    """
    Return the rows the endpoint gives for the live relation *relation*,
    with the constants *bound* of its columns, as tuples of the values
    :func:`~nl_core.datalog.ontologies_parser.term_value` gives.
    """
    entry = {"endpoint": relation.endpoint, **dict(relation.limits)}
    if not relation.unconfined:
        check_read(relation.endpoint, "endpoint")
    limits = limits_of(entry)
    most = int(limits["max_rows"])
    query = LIVE_QUERY.format(
        columns=" ".join(f"?v{i}" for i in range(relation.arity)),
        values=live_values(bound),
        triples=LIVE_TRIPLES[relation.arity].format(
            iri=rdflib.URIRef(relation.iri).n3()
        ),
        limit=most + 1,
    )
    kind, data = ask(entry, query, ACCEPT_JSON)
    if kind != ACCEPT_JSON:
        raise EndpointError(f"{entry['endpoint']} answered {kind}, not "
                            "SPARQL results")
    bindings = json.loads(data)["results"]["bindings"]
    if len(bindings) > most:
        raise EndpointError(
            f"<{relation.iri}> has more than {most} rows at "
            f"{entry['endpoint']} (max_rows): bind a column to a constant "
            "in the query, or raise max_rows"
        )
    return uniform_columns({
        tuple(
            term_value(_term_of(row[f"v{i}"])) for i in range(relation.arity)
        ) for row in bindings
    })


def _term_of(binding):
    """The RDF term of a *binding* of a SPARQL JSON result."""
    if binding["type"] == "uri":
        return rdflib.URIRef(binding["value"])
    if binding["type"] == "bnode":
        return rdflib.BNode(binding["value"])
    return rdflib.Literal(
        binding["value"], lang=binding.get("xml:lang"),
        datatype=binding.get("datatype"),
    )


def live_relations(nl) -> set:
    """The names of the live relations of the program of *nl*."""
    return {
        symbol.name
        for symbol, relation in nl.program_ir.extensional_database().items()
        if isinstance(relation.value, LiveSet)
    }


def check_live(entry, options):
    """Raise EndpointError if the ontology entry *entry*, loaded with the
    *options* of ``load_ontology``, cannot be live."""
    if not entry.get("endpoint"):
        raise EndpointError("live: true asks a SPARQL endpoint: the entry "
                            "needs an endpoint")
    if options.get("individuals"):
        raise EndpointError("live: true and individuals: true exclude each "
                            "other: the individuals are the endpoint's rows")


def register_live_relations(nl, entry, before):
    """
    Make every class and property that the ontology just loaded into *nl*
    added to *before* (``nl.ontology_names`` as it was) a live relation of
    the endpoint of the entry *entry*, named as the ontology names it: the
    engine asks the endpoint for its rows when a query reads it. A name
    that the program binds to something else than the constraints of the
    ontology is refused.
    """
    limits = tuple(sorted(
        (name, entry[name]) for name in DEFAULTS if name in entry
    ))
    unconfined = confined_roots() is None
    symbol_table = nl.program_ir.symbol_table
    live = []
    for arity, names, known in zip((1, 2), nl.ontology_names, before):
        for iri, name in names.items():
            if known.get(iri) == name:
                continue
            symbol = Symbol(name)
            bound = symbol_table.get(symbol)
            if bound is not None and not only_constraints(bound) and not (
                isinstance(bound, Constant)
                and isinstance(bound.value, LiveSet)
            ):
                raise EndpointError(
                    f"{name} is bound already: it cannot be a live relation"
                )
            live.append((arity, iri, symbol))
    for arity, iri, symbol in live:
        marker = Constant[AbstractSet[Tuple[(Unknown,) * arity]]](
            LiveSet(relation=LiveRelation(
                entry["endpoint"], iri, arity, limits, unconfined
            )), auto_infer_type=False, verify_type=False,
        )
        symbol_table[symbol.cast(marker.type)] = marker
