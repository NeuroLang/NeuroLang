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
endpoint (``SELECT``, the constants of the body in ``VALUES``, at most
``max_rows`` rows) when the chase evaluates it, and nothing is kept after
the query (:func:`register_live_relations`, :class:`LiveEndpointMixin`).
"""
import functools
import hashlib
import json
from pathlib import Path
from typing import AbstractSet, Any, Dict, NamedTuple, Tuple
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import rdflib
import yaml
from neurolang.confine import check_read
from nl_core.datalog.chase import (
    Chase, ChaseAggregationN, ChaseAggregationNR, ChaseAggregationSN,
)
from nl_core.datalog.chase.relational_algebra import (
    ChaseNamedRelationalAlgebraMixin,
)
from nl_core.datalog.ontologies_parser import (
    OntologyParser, term_value, uniform_columns,
)
from nl_core.datalog.wrapped_collections import (
    OnDemandRelationalAlgebraSet, WrappedRelationalAlgebraSet,
)
from nl_expr.expressions import Constant, Symbol
from nl_expr.type_system import Unknown

DEFAULTS_FILE = Path(__file__).with_name("sparql_endpoint.yaml")
DEFAULTS = yaml.safe_load(DEFAULTS_FILE.read_text(encoding="utf-8"))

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
    """Return the limits of the entry *entry*: its own, else the defaults."""
    return {name: entry.get(name, value) for name, value in DEFAULTS.items()}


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
#: constants of the body in ``VALUES``, and the triples of the relation.
LIVE_QUERY = "SELECT {columns} WHERE {{ {values}{triples} }} LIMIT {limit}"
LIVE_TRIPLES = {
    1: "?v0 a <{iri}> .",
    2: "?v0 <{iri}> ?v1 .",
}


class LiveRelation(NamedTuple):
    """A relation read from an endpoint at query time: the class or
    property *iri* of *endpoint*, seen as a predicate of *arity* columns,
    with the *limits* the entry changes, as pairs."""

    endpoint: str
    iri: str
    arity: int
    limits: tuple = ()


class LiveSet(OnDemandRelationalAlgebraSet):
    """The relation in the symbol table of a live relation: empty, as the
    instance of the chase drops it, and a relation of the program, which
    ``relation`` tells where to read."""

    def __init__(self, relation: LiveRelation):
        super().__init__()
        self.relation = relation


class LiveEndpointMixin:
    """
    A chase that binds the live relations of its program (see
    :func:`register_live_relations`) to the rows their endpoint gives,
    each time a rule body that reads one is evaluated: the constants of
    the body are asked in the query, the other conditions filter the rows
    afterwards. The rows are kept by the chase, no longer: another query
    asks the endpoint again.
    """

    def ra_symbol_table(self, predicates, instance, restriction_instance):
        symbol_table = super().ra_symbol_table(
            predicates, instance, restriction_instance
        )
        atoms = self._relational_atoms(predicates)
        for functor in {atom.functor for atom in atoms}:
            live = self.datalog_program.symbol_table.get(functor)
            if live is not None and isinstance(live.value, LiveSet):
                symbol_table[functor] = self._live_rows(
                    live.value.relation,
                    [atom.args for atom in atoms if atom.functor == functor],
                )
        return symbol_table

    def _live_rows(self, relation, arguments):
        """The relation *relation* as a constant, for the *arguments* of the
        atoms of the body that read it."""
        bound = tuple(
            frozenset(
                arguments_[column].value for arguments_ in arguments
            ) if all(
                isinstance(arguments_[column], Constant)
                for arguments_ in arguments
            ) else None
            for column in range(relation.arity)
        )
        cache = self.__dict__.setdefault("_live_relations", {})
        if (relation, bound) not in cache:
            cache[relation, bound] = Constant[AbstractSet](
                WrappedRelationalAlgebraSet(fetch_rows(relation, bound)),
                verify_type=False,
            )
        return cache[relation, bound]


def live_values(bound) -> str:
    """The ``VALUES`` clauses binding the columns of *bound*, the constants
    of each (None for a column the body does not bind): an IRI and a
    literal for a string, which may be either."""
    clauses = []
    for column, constants in enumerate(bound):
        terms = [
            term.n3() for constant in sorted(constants, key=str)
            for term in _terms_of(constant)
        ] if constants else []
        if terms:
            clauses.append(f"VALUES ?v{column} {{ {' '.join(terms)} }} ")
    return "".join(clauses)


def _terms_of(constant):
    """The RDF terms a constant of a rule may be: a string an IRI, if it
    is one, or a literal; a number, a boolean, a literal."""
    if not isinstance(constant, str):
        return [rdflib.Literal(constant)] if isinstance(
            constant, (bool, int, float)
        ) else []
    terms = [rdflib.Literal(constant)]
    if urlsplit(constant).scheme:
        iri = rdflib.URIRef(constant)
        try:
            iri.n3()
            terms.insert(0, iri)
        except Exception:  # not an IRI: only a literal
            pass
    return terms


def fetch_rows(relation: LiveRelation, bound) -> set:
    """
    Return the rows the endpoint gives for the live relation *relation*,
    with the constants *bound* of its columns, as tuples of the values
    :func:`~nl_core.datalog.ontologies_parser.term_value` gives.
    """
    entry = {"endpoint": relation.endpoint, **dict(relation.limits)}
    check_read(relation.endpoint, "endpoint")
    limits = limits_of(entry)
    most = int(limits["max_rows"])
    query = LIVE_QUERY.format(
        columns=" ".join(f"?v{i}" for i in range(relation.arity)),
        values=live_values(bound),
        triples=LIVE_TRIPLES[relation.arity].format(iri=relation.iri),
        limit=most + 1,
    )
    kind, data = ask(entry, query, ACCEPT_JSON)
    if kind != "application/sparql-results+json":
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


@functools.lru_cache(maxsize=None)
def live_stratum_class(chase_class):
    """The chase class *chase_class* of a stratum, binding live relations."""
    return type(
        f"Live{chase_class.__name__}", (LiveEndpointMixin, chase_class), {}
    )


@functools.lru_cache(maxsize=None)
def live_chase_class(chase_class):
    """The stratified chase class *chase_class*, whose strata bind the live
    relations of the program."""

    class LiveChase(chase_class):
        def __init__(self, datalog_program, rules=None):
            super().__init__(datalog_program, rules=rules)
            self.chase_classes = tuple(
                live_stratum_class(stratum) for stratum in self.chase_classes
            )

    LiveChase.__name__ = f"Live{chase_class.__name__}"
    return LiveChase


def live_relations(nl) -> set:
    """The names of the live relations of the program of *nl*."""
    return {
        symbol.name
        for symbol, relation in nl.program_ir.extensional_database().items()
        if isinstance(relation.value, LiveSet)
    }


def register_live_relations(nl, entry, paths, **options):
    """
    Make every class and property of the ontology in the files *paths* (its
    TBox, which *nl* has loaded with the *options* of
    :meth:`~neurolang.frontend.NeurolangPDL.load_ontology`) a live relation
    of the endpoint of the entry *entry*, named as the ontology names it:
    the engine asks the endpoint for its rows when a query reads it.
    """
    parser = OntologyParser(
        paths, load_format=options.get("format"),
        names=options.get("names", "local"), prefixes=options.get("prefixes"),
    )
    limits = tuple(sorted(
        (name, entry[name]) for name in DEFAULTS if name in entry
    ))
    symbol_table = nl.program_ir.symbol_table
    for arity, names in ((1, parser.class_names()), (2, parser.property_names())):
        for iri, name in names.items():
            marker = Constant[AbstractSet[Tuple[(Unknown,) * arity]]](
                LiveSet(LiveRelation(entry["endpoint"], iri, arity, limits)),
                auto_infer_type=False, verify_type=False,
            )
            symbol_table[Symbol(name).cast(marker.type)] = marker
    nl.chase_class = live_chase_class(nl.chase_class)
