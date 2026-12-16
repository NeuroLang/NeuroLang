"""
Ontologies from a SPARQL endpoint: the triples a ``CONSTRUCT`` query of the
endpoint gives, kept in a file loaded as the files of an engine's
``ontologies`` are (:func:`~neurolang_apps.utils.engine_registry.
load_ontology_entry`).

An entry with ``endpoint`` (its address) says which triples with one of:

* ``query``: a ``CONSTRUCT`` query;
* ``graph``: the IRI of a named graph, all of its triples;
* ``classes_under``: the IRI of a class, it and its subclasses, at any
  depth, with their ``rdfs:subClassOf`` and labels, and the object
  properties (``part of``) that they are the subject of, with their labels.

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
the query (:func:`register_live_relations`, :class:`LiveSet`). Each
``SELECT`` is logged (:data:`LOG`, at ``log_level``): its endpoint, rows or
refusal, time and text, at most ``log_characters`` of it; the REPL shows
these in the log of the query that ran it.
"""
import codecs
import hashlib
import json
import logging
import math
import os
import re
import textwrap
import time
import warnings
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from typing import AbstractSet, Any, Dict, NamedTuple, Tuple
from urllib.error import HTTPError
from urllib.parse import urlencode, urlparse
from urllib.request import (
    HTTPRedirectHandler, Request, build_opener,
)

import rdflib
import yaml
from rdflib.util import guess_format
from rdflib.plugins.sparql import prepareQuery
from neurolang.confine import (
    ConfinedError, check_read, confined_roots, is_web_address,
)
from neurolang.frontend.probabilistic_frontend import only_constraints
from nl_core.datalog.basic_representation import UnionOfConjunctiveQueries
from nl_core.datalog.expressions import Union
from nl_core.datalog.ontologies_parser import term_value, uniform_columns
from nl_core.datalog.wrapped_collections import (
    OnDemandRelationalAlgebraSet, WrappedRelationalAlgebraSet,
)
from nl_expr.expressions import (
    Constant, Symbol,
)
from nl_expr.logic import Implication
from nl_expr.type_system import Unknown

DEFAULTS_FILE = Path(__file__).with_name("sparql_endpoint.yaml")
DEFAULTS = yaml.safe_load(DEFAULTS_FILE.read_text(encoding="utf-8"))

#: The log of the queries live relations ask (:func:`run_select`).
LOG = logging.getLogger(__name__)

@contextmanager
def log_written(logger: logging.Logger, level: int, file):
    """
    Write to *file* the records of *logger* of *level* and above logged in
    the ``with`` block: the SPARQL queries of live relations a query asks
    (:mod:`~neurolang_apps.utils.sparql_endpoint`), in its log.

    The logger is process-global, like ``warnings.catch_warnings``: each
    ``serve_repl`` session runs in its own process.
    """
    handler = logging.StreamHandler(file)
    handler.setLevel(level)
    before = logger.level
    logger.addHandler(handler)
    if not before or before > level:
        logger.setLevel(level)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(before)


#: The variable giving the rows a live relation asks at most, over the
#: defaults: set in its sessions by the admin console of a REPL server.
MAX_ROWS_ENV = "NEUROLANG_SPARQL_MAX_ROWS"

#: The keys of an entry saying which triples of the endpoint.
SELECTORS = ("query", "graph", "classes_under")

# The formats asked for, N-Triples first (its triples are its lines), and
# the extension of the file of each, from which rdflib guesses it; no
# Turtle, which some endpoints (Bgee) answer with an error when it is asked.
ACCEPT = "application/n-triples, application/rdf+xml;q=0.8"
EXTENSIONS = {
    "application/n-triples": ".nt",
    "text/plain": ".nt",
    "text/turtle": ".ttl",
    "application/x-turtle": ".ttl",
    "application/rdf+xml": ".rdf",
}
#: The rdflib format of the file of each extension of :data:`EXTENSIONS`.
FORMATS = {".nt": "nt", ".ttl": "turtle", ".rdf": "xml"}
#: What a reply of no triples is kept as, which the cache does not find.
EMPTY_SUFFIX = "-empty"

CLASSES_UNDER = """\
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
CONSTRUCT {{
  ?c a owl:Class ; rdfs:subClassOf ?d ; rdfs:label ?label .
  ?p a owl:ObjectProperty ; rdfs:label ?plabel .
}} WHERE {{
  {{
    ?c rdfs:subClassOf* <{iri}> .
    OPTIONAL {{ ?c rdfs:subClassOf ?d . FILTER(isIRI(?d)) }}
    OPTIONAL {{ ?c rdfs:label ?label }}
  }} UNION {{
    {{ SELECT DISTINCT ?p WHERE {{
      ?c rdfs:subClassOf* <{iri}> . ?c ?p ?o . ?p a owl:ObjectProperty
    }} }}
    OPTIONAL {{ ?p rdfs:label ?plabel }}
  }}
}}"""


class EndpointError(ValueError):
    """The triples of an endpoint could not be read."""


class EndpointFailure(EndpointError):
    """A request to an endpoint that failed, of *kind* ``timeout``,
    ``refused`` (an HTTP status) or ``failed``: the message tells in plain
    words which endpoint and relation, after how long, and why."""

    def __init__(self, message, kind):
        super().__init__(message, kind)
        self.kind = kind

    def __str__(self):
        return self.args[0]


class QueryRefused(EndpointError):
    """The query is too big for the endpoint, which refused it (an HTTP
    status of ``refused_statuses``), or answered more rows than
    ``max_rows`` or the row cap of the endpoint, or answers a column of values of different types, or
    a term that Python does not compare: asking the atoms one by one may
    succeed.  A time limit, a dropped connection or a rate limit is a plain
    :class:`EndpointError` or OSError."""


class RefusedFailure(EndpointFailure, QueryRefused):
    """The request that the endpoint refused with an HTTP status of
    ``refused_statuses``: a :class:`QueryRefused`, which a join asked at
    once falls back from to its atoms, told in words if it is the atoms'
    too."""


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


def log_level_of(level) -> int:
    """The number of the logging level named *level* (``info`` or
    ``INFO``); raise EndpointError for a name that is none."""
    number = logging.getLevelName(str(level).upper())
    if not isinstance(number, int):
        raise EndpointError(f"log_level is not a logging level: {level!r}")
    return number


sleep = time.sleep  # a reference tests replace, so that they do not wait


def retry_wait(error: HTTPError, limits: Dict[str, Any]):
    """The seconds to wait before asking again after *error*, the
    ``Retry-After`` of a 429 or 503 (at most ``retry_after_max``), or
    None if the request is not to be asked again."""
    if error.code not in limits["retry_statuses"]:
        return None
    try:
        wait = float((error.headers or {}).get("Retry-After"))
    except (TypeError, ValueError):  # no wait given, or a date
        return None
    if not math.isfinite(wait) or wait < 0:
        return None
    return min(wait, float(limits["retry_after_max"]))


def reply(entry: Dict[str, Any], query: str, accept: str):
    """
    Return the content type, the bytes and the headers of the reply of the
    endpoint of the entry *entry* to *query*, accepting the formats
    *accept*, within its limits, with the ``graphs`` of the entry as
    ``default-graph-uri``. A 429 or 503 that gives a ``Retry-After``
    is asked again after it, ``retries`` times at most; a status of
    ``get_statuses`` (405, 415) is asked again once as a GET.
    """
    limits = limits_of(entry)
    fields = [("query", query)] + [
        ("default-graph-uri", graph) for graph in limits["graphs"]
    ]
    sent = {"Accept": accept, "User-Agent": limits["user_agent"]}
    request = Request(
        entry["endpoint"], data=urlencode(fields).encode("utf-8"),
        headers={
            **sent, "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    most_bytes = int(float(limits["max_megabytes"]) * (1 << 20))
    attempt = 0
    while True:
        try:
            with urlopen(request, timeout=float(limits["timeout"])) as answer:
                kind = answer.headers.get_content_type()
                data = answer.read(most_bytes + 1)
                headers = answer.headers
            break
        except HTTPError as error:
            if error.code in limits["get_statuses"] and request.data:
                request = Request(  # the protocol's other way to ask
                    f"{entry['endpoint']}?{urlencode(fields)}",
                    headers=sent,
                )
                continue
            wait = retry_wait(error, limits)
            if wait is not None and attempt < int(limits["retries"]):
                attempt += 1
                sleep(wait)
                continue
            message = (f"{entry['endpoint']} answered HTTP {error.code} "
                       f"{error.reason}")
            if wait is not None:
                raise EndpointError(
                    f"{message} after {attempt + 1} requests (retries)"
                ) from error
            if error.code in limits["refused_statuses"]:
                raise QueryRefused(message) from error
            raise
    if len(data) > most_bytes:
        raise EndpointError(
            f"the reply of {describe(entry)} is over "
            f"{limits['max_megabytes']} MB (max_megabytes)"
        )
    return kind, data, headers


def ask(entry: Dict[str, Any], query: str, accept: str):
    """
    Return the content type and the bytes of the reply of the endpoint of
    the entry *entry* to *query*, accepting the formats *accept*, within
    its limits (:func:`reply`).
    """
    return reply(entry, query, accept)[:2]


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
    kind, data, headers = reply(entry, query, ACCEPT)
    extension = EXTENSIONS.get(kind)
    if extension is None:
        raise EndpointError(
            f"{entry['endpoint']} answered {kind}, not RDF triples"
        )
    # "text/plain" is the type of N-Triples (EXTENSIONS) and of the MeSH
    # endpoint's RDF/XML, told apart by what the reply starts with
    if kind == "text/plain" and _is_xml(data, limits_of(entry)):
        extension = EXTENSIONS["application/rdf+xml"]  # as MeSH's does
    triples = _count_triples(data, extension, describe(entry))
    limits = limits_of(entry)
    most = limits["max_triples"]
    if triples and triples == row_cap(headers, limits):
        raise EndpointError(
            f"{describe(entry)} gives {triples} triples, which is the row "
            f"cap of the endpoint ({limits['row_cap_header']}): the reply "
            "is cut; ask for fewer triples"
        )
    if triples > int(most):
        raise EndpointError(
            f"{describe(entry)} gives {triples} triples, over the "
            f"{most} of max_triples: ask for fewer, or raise max_triples"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not triples:  # not kept: the next load asks the endpoint again
        warnings.warn(
            f"{describe(entry)} gives no triples: nothing is cached; check "
            "the query or the graph"
        )
        path = cache_dir / f"{key}{EMPTY_SUFFIX}{extension}"
    else:
        path = cache_dir / f"{key}{extension}"
    path.write_bytes(data)
    return path


def _is_xml(data: bytes, limits: Dict[str, Any]) -> bool:
    """Whether the reply *data* starts, after a UTF-8 byte order mark and
    blanks, with one of the ``xml_starts`` of the limits *limits*; only its
    first ``xml_head_bytes`` are looked at."""
    starts = limits["xml_starts"]
    if isinstance(starts, str) or not all(isinstance(s, str) for s in starts):
        raise EndpointError("xml_starts is a list of strings, not "
                            f"{starts!r}")
    head = data[:int(limits["xml_head_bytes"])]
    head = head.removeprefix(codecs.BOM_UTF8).lstrip()
    return head.startswith(tuple(start.encode() for start in starts))


def _count_triples(data: bytes, extension: str, shown: str = "") -> int:
    """The number of triples of the reply *data* of the format of the
    files of *extension*, as rdflib reads them; EndpointError, naming
    *shown*, if it cannot (RDF 1.2 syntax, such as a triple term
    ``<<( )>>`` or ``@en--ltr``, which rdflib does not read)."""
    graph = rdflib.Graph()
    try:
        graph.parse(data=data, format=FORMATS[extension])
    except Exception as error:  # rdflib's parsers raise many kinds
        raise EndpointError(
            f"the triples of {shown} cannot be read ({error}): the reply "
            "may use RDF 1.2 syntax, which is not read"
        ) from error
    return len(graph)


# Live relations: the classes and properties of an endpoint, asked for at
# every query rather than kept (an entry with ``live: true``).

ACCEPT_JSON = "application/sparql-results+json"

#: What an atom of a live relation asks: its columns ``?v0``, ``?v1``…, the
#: IRIs of the body in ``VALUES``, and the triples of the relation.
LIVE_QUERY = (
    "SELECT {columns} {dataset}WHERE {{ {values}{triples} }} LIMIT {limit}"
)
LIVE_TRIPLES = {
    1: "?v0 a {iri} .",
    2: "?v0 {iri} ?v1 .",
}
#: The operator of the property path of a transitive closure (``+``, never
#: ``*``: a path of no step matches terms the rules do not derive), and what
#: the closure of an unbound relation is told to do (``path_unbound``).
CLOSURE_PATH = "+"
PATH_UNBOUND_REFUSED = "refuse"
PATH_UNBOUND = (PATH_UNBOUND_REFUSED, "allow")
PATH_REFUSED = (
    "the transitive closure of <{iri}>+ is asked of {endpoint} only with one end "
    "bound: bind a column to a constant in the query (a join with an atom "
    "that binds nothing does not count), or set path_unbound: allow"
)
#: The keys of an entry that are no limits: how its predicates are named,
#: the functions a live load adds, the relations it defines, what the query
#: assistant is told after a failed request.
TEMPLATE_KEYS = ("names", "live_builtins", "templates", "agent_advice")
#: What the text of a template is read by (:func:`map_variables`): the IRIs
#: and strings, which are left as they are, the variables, and the ``#``
#: outside them, which starts a comment that one line would swallow.
TEMPLATE_TOKENS = re.compile(
    r"<[^<>\s]*>"
    r"|\"\"\"(?:[^\"\\]|\\.|\"{1,2}(?!\"))*\"\"\""
    r"|\'\'\'(?:[^'\\]|\\.|'{1,2}(?!'))*\'\'\'"
    r"|\"(?:[^\"\\\n]|\\.)*\"|'(?:[^'\\\n]|\\.)*'|[?$](\w+)|(#)"
)
TEMPLATE_COLUMN = re.compile(r"v(\d+)")  # the variable of a column
COLUMN_VARIABLE = "v{index}"  # how a column of a template is written
TEMPLATE_UNBOUND = (
    "{name} is asked of {endpoint} only with the columns {columns} bound to "
    "a constant: bind them in the query (a join with an atom that binds "
    "nothing does not count)"
)
TEMPLATE_CROWDED = (
    "{name} is a search: its columns {columns} are bound to more than "
    "{most} values (max_template_inputs), and every value is a search of "
    "the endpoint's service: bind each of them to at most {most} constants "
    "in the query, or raise max_template_inputs"
)
#: The environment variable of the templates of the endpoints a server
#: trusts (:func:`trusted_templates`): a JSON mapping from addresses to
#: the ``templates`` of an entry.
TEMPLATES_ENV = "NEUROLANG_SPARQL_TEMPLATES"


class LiveRelation(NamedTuple):
    """A relation read from an endpoint at query time: the class or
    property *iri* of *endpoint*, seen as a predicate of *arity* columns,
    with the *limits* the entry changes, as pairs; *unconfined* if it was
    registered by the server (an engine's own), which a confinement of the
    session does not bind; *iri_values* if it is a property declared
    ``owl:ObjectProperty``, whose values are IRIs; *name*, the predicate
    the relation is read as (the one the user knows); *path*, the operator of
    the property path the relation is made of (``+``: the transitive
    closure of the property, :meth:`LiveSet.closure`), none for the
    property itself; *template*, the triple patterns of a relation an entry
    defines (``templates``), whose *iri* is its name, *required*, the
    columns of it that a query must bind to a constant (the text of a
    search), and *iris*, those whose values are IRIs."""

    endpoint: str
    iri: str
    arity: int
    limits: tuple = ()
    unconfined: bool = False
    iri_values: bool = False
    name: str = ""
    path: str = ""
    template: str = ""
    required: tuple = ()
    iris: tuple = ()

    @property
    def shown(self) -> str:
        """The relation as the errors name it: ``<iri>`` and its path, or
        the name of a template."""
        return self.iri if self.template else f"<{self.iri}>{self.path}"


class LiveSet(OnDemandRelationalAlgebraSet):
    """The relation in the symbol table of a live relation: empty, as the
    instance of the chase drops it, and a relation of the program, which
    ``relation`` tells where to read (:meth:`rows`)."""

    def __init__(self, iterable=None, relation=None, **kwargs):
        super().__init__(iterable, **kwargs)
        self.relation = relation

    def bound(self, atoms):
        """The constants of each column of the *atoms* of a body that read
        this relation, none for a column some atom leaves to a variable."""
        arguments = [atom.args for atom in atoms]
        return tuple(
            frozenset(args[column].value for args in arguments) if all(
                isinstance(args[column], Constant) for args in arguments
            ) else None
            for column in range(self.relation.arity)
        )

    def binds(self, values):
        """Whether the *values* of a column can be asked in ``VALUES``
        (:func:`column_terms`): else the relation is asked whole."""
        return column_terms(
            values, _limits(self.relation)["text_languages"]
        ) is not None

    def closure(self):
        """The live relation of the transitive closure of this property,
        asked of its endpoint as the property path ``+``, if it is one of
        IRIs and the entry has not set ``paths: false``."""
        relation = self.relation
        if (
            relation.arity == 2 and relation.iri_values
            and not relation.path and _limits(relation)["paths"]
        ):
            return LiveSet(relation=relation._replace(path=CLOSURE_PATH))
        return None

    def rows(self, atoms):
        """The relation for the *atoms* of a body that read it, as a
        constant: the constants of the atoms are asked in the query, the
        other conditions filter the rows afterwards."""
        return Constant[AbstractSet](
            WrappedRelationalAlgebraSet(
                fetch_rows(self.relation, self.bound(atoms))
            ), verify_type=False,
        )

    def rows_of_source(self, relations):
        """The rows of the live *relations* (LiveSets, by symbol) of this
        endpoint, read without constants: the IRIs of those of each arity
        asked together, ``batch_iris`` at a time (:func:`fetch_batch`)."""
        rows = {}
        for arity in LIVE_TRIPLES:
            of_arity = {
                s: r.relation for s, r in relations.items()
                if r.relation.arity == arity
                and not (r.relation.path or r.relation.template)
            }  # a closure or a template is no property: not batched
            rows.update(fetch_batch(of_arity))
        return {
            s: Constant[AbstractSet](
                WrappedRelationalAlgebraSet(r), verify_type=False
            ) for s, r in rows.items()
        }

    @property
    def source(self):
        """The endpoint and its limits: the live relations asked together
        in a query of their join (:meth:`rows_of_plan`)."""
        relation = self.relation
        return relation.endpoint, relation.limits, relation.unconfined

    def rows_of_plan(self, plan, relations, atoms):
        """The rows of the *plan* of the live *relations* (LiveSets, by
        symbol), asked of their endpoint in one ``SELECT``
        (:class:`SparqlPattern`), the constant of each atom bound in
        ``VALUES``; *plan* itself if the endpoint
        refuses it, or None if it is not asked (:class:`NotPushed`)."""
        from .sparql_pushdown import (
            NotPushed, OfText, SparqlPattern, fetch_pattern,
        )

        try:
            limits = _limits(self.relation)
            pattern = SparqlPattern(
                {s: r.relation for s, r in relations.items()},
                limits["text_languages"], limits["loose_text_functions"],
            ).walk(plan)
            if len(pattern.triples) + len(pattern.blocks) < 2 and not (
                pattern.minus
            ) and not (
                pattern.group or pattern.paths and pattern.named
            ) and not any(
                isinstance(f, OfText) for _, f, _ in pattern.filters
            ):  # an atom alone is asked with its constants, not as a plan
                raise NotPushed("an atom with no condition on its text")
            rows = fetch_pattern(  # of several relations: it names none
                self.relation._replace(name=""), pattern
            )
        except NotPushed as error:
            _log(self.relation, "SPARQL %s: not asked in one query (%s)",
                 self.relation.endpoint, error)
            return None
        except ConfinedError:
            raise  # an OSError the session is refused, not one of the asking
        except (QueryRefused, TypeError) as error:
            # too big, or refused by the endpoint, or of values Python does
            # not compare (a text and a number): each atom is asked alone,
            # and gives its own error, if any.  A time limit, a rate limit
            # or a failure of the endpoint is not: asking again would spend
            # its budget again, and the error is the user's
            _log(self.relation, "SPARQL %s: the join falls back to its atoms "
                 "(%s)", self.relation.endpoint, error)
            return plan
        return Constant[AbstractSet[Tuple[(Unknown,) * rows.arity]]](
            rows, auto_infer_type=False, verify_type=False,
        )


def column_terms(constants, languages):
    """The N3 of the terms of the *constants* of a column (None for a
    column the body does not bind), if *all* are web addresses or texts
    (:func:`terms_n3`), else None: ``VALUES`` matches RDF terms exactly and
    the other constants (a number) may be a literal of any datatype, which
    the rows are filtered by afterwards."""
    terms = [terms_n3(constant, languages) for constant in sorted(
        constants or (), key=str
    )]
    return terms if terms and all(terms) else None


def live_values(bound, languages) -> str:
    """The ``VALUES`` clauses binding the columns of *bound*, the constants
    of each (None for a column the body does not bind), that have terms
    (:func:`column_terms`)."""
    clauses = []
    for column, constants in enumerate(bound):
        terms = column_terms(constants, languages)
        if terms is not None:
            clauses.append(f"VALUES ?v{column} {{ {' '.join(terms)} }} ")
    return "".join(clauses)


def terms_n3(constant, languages):
    """The N3 of the RDF terms *constant* is at an endpoint: an IRI, or a
    text as an ``xsd:string`` (the plain literal of RDF 1.1, which a
    ``VALUES`` of both makes an endpoint such as the NLM's MeSH read as
    twice one term and time out on) and a literal of each of the
    language tags *languages* (``text_languages`` of the limits), which
    ``VALUES`` finds by index where a ``FILTER`` reads every literal; None
    for another constant, or a text a query cannot write
    (:func:`literal_n3`)."""
    iri = iri_n3(constant)
    if iri is not None or not isinstance(constant, str):
        return iri
    return literals_n3(constant, languages)


def literals_n3(text, languages):
    """The N3 of the literals the *text* is at an endpoint (see
    :func:`terms_n3`), or None for a text a query cannot write
    (:func:`literal_n3`)."""
    if literal_n3(rdflib.Literal(text)) is None:
        return None
    return " ".join(map(literal_n3, (
        rdflib.Literal(text, datatype=rdflib.XSD.string),
        *(rdflib.Literal(text, lang=tag) for tag in languages),
    )))


#: What a query cannot write in a text: a code point escape, as SPARQL reads
#: ``\uXXXX`` (or ``\U``) as a code point before it reads the strings of a
#: query, and a line break, with which rdflib writes a long string whose
#: closing quotes a backslash and a quote at its end may escape.
UNWRITABLE = re.compile(r"\\[uU][0-9A-Fa-f]{4}|[\n\r]")


def literal_n3(literal):
    """The N3 of *literal* in a query, its tabs escaped (a parser may expand
    them to spaces), or None if its text has what a query cannot write
    (:data:`UNWRITABLE`)."""
    if UNWRITABLE.search(literal):
        return None
    return literal.n3().replace("\t", "\\t")


def iri_n3(constant):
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
    values = live_values(bound, _limits(relation)["text_languages"])
    if relation.path and not values:
        refuse_unbound_path(relation)
    unbound = [
        column for column in relation.required
        if column_terms(bound[column], _limits(relation)["text_languages"])
        is None
    ]
    crowded = [
        column for column in relation.required
        if len(bound[column] or ()) > _limits(relation)["max_template_inputs"]
    ]
    if crowded:
        raise EndpointError(TEMPLATE_CROWDED.format(
            name=relation.shown, columns=", ".join(map(str, crowded)),
            most=_limits(relation)["max_template_inputs"],
        ))
    if unbound:
        raise EndpointError(TEMPLATE_UNBOUND.format(
            name=relation.shown, endpoint=relation.endpoint,
            columns=", ".join(map(str, unbound)),
        ))
    bindings, most = run_select(relation, lambda limit: LIVE_QUERY.format(
        columns=" ".join(f"?v{i}" for i in range(relation.arity)),
        dataset=dataset_clause(relation), values=values,
        triples=relation.template or LIVE_TRIPLES[relation.arity].format(
            iri=rdflib.URIRef(relation.iri).n3() + relation.path
        ),
        limit=limit,
    ))
    if len(bindings) > most:
        raise EndpointError(
            f"{relation.shown} has more than {most} rows at "
            f"{relation.endpoint} (max_rows): bind a column to a constant "
            "in the query, or raise max_rows"
        )
    decimals = [
        i for i in range(relation.arity) if any(
            row[f"v{i}"].get("datatype") == str(rdflib.XSD.decimal)
            for row in bindings
        )
    ]
    if decimals:  # term_value reads them as floats, which may round them
        warnings.warn(
            f"the columns {decimals} of {relation.name or relation.shown} "
            "have xsd:decimal values: they are read as floats"
        )
    if not bindings:
        warn_no_text(relation, [
            term for terms in (
                column_terms(constants, _limits(relation)["text_languages"])
                for constants in bound
            ) for term in terms or ()
        ])
    return uniform_columns({
        tuple(
            term_value(term_of(row[f"v{i}"])) for i in range(relation.arity)
        ) for row in bindings
    }, relation.name or relation.shown)


def refuse_unbound_path(relation: LiveRelation) -> None:
    """Raise EndpointError, telling to bind an end, if the entry of the
    closure *relation* refuses it unbound (``path_unbound``)."""
    if _limits(relation)["path_unbound"] == PATH_UNBOUND_REFUSED:
        raise EndpointError(PATH_REFUSED.format(
            iri=relation.iri, endpoint=relation.endpoint
        ))


def fetch_batch(relations) -> Dict[Symbol, set]:
    """
    Return the rows of the live *relations* (by symbol) of one endpoint and
    arity, without constants, as :func:`fetch_rows` does, asking their IRIs
    ``batch_iris`` at a time: a batch whose rows are over ``max_rows``, or
    that the endpoint refuses, is left out, as is a relation alone.
    """
    if len(relations) < 2:
        return {}
    first = next(iter(relations.values()))
    size = int(_limits(first)["batch_iris"])
    by_iri = {}
    for symbol, relation in relations.items():
        by_iri.setdefault(relation.iri, []).append(symbol)
    iris = sorted(by_iri)
    rows = {}
    for start in range(0, len(iris), size):
        batch = iris[start:start + size]
        try:
            bindings, most = run_select(first, lambda limit: LIVE_QUERY.format(
                columns=" ".join(
                    ["?c"] + [f"?v{i}" for i in range(first.arity)]
                ),
                dataset=dataset_clause(first),
                values="VALUES ?c { " + " ".join(
                    rdflib.URIRef(iri).n3() for iri in batch
                ) + " } ",
                triples=LIVE_TRIPLES[first.arity].format(iri="?c"),
                limit=limit,
            ))
        except ConfinedError:
            raise
        except QueryRefused:
            continue  # each relation asks alone, and gives its own error
        if len(bindings) > most:
            continue
        found = {iri: set() for iri in batch}
        for row in bindings:
            found[row["c"]["value"]].add(tuple(
                term_value(term_of(row[f"v{i}"]))
                for i in range(first.arity)
            ))
        for iri, values in found.items():
            for symbol in by_iri[iri]:
                rows[symbol] = uniform_columns(values)
    return rows


def dataset_clause(relation: LiveRelation) -> str:
    """The ``FROM`` clauses of a query of *relation*: the ``graphs`` of its
    limits, none if they are empty (the endpoint's default graph)."""
    return "".join(
        f"FROM {iri_n3(graph)} "
        for graph in _limits(relation)["graphs"]
    )


#: A ``FROM <iri>`` of a query, as the default graph (not ``FROM NAMED``).
FROM_GRAPH = re.compile(r"\bFROM\s+<([^<>\s]*)>", re.IGNORECASE)


def query_graphs(entry: Dict[str, Any]) -> Tuple[str, ...]:
    """The graphs of the ``FROM`` clauses of the ``query`` of the entry
    *entry*, found by their text, with a warning, in a query rdflib does not
    parse (SPARQL 1.2); none for an entry without one. ``FROM NAMED`` is
    ignored on purpose: it names graphs a ``GRAPH`` pattern reads, not the
    default graph the live queries read."""
    if not entry.get("query"):
        return ()
    try:
        clauses = prepareQuery(entry["query"]).algebra.get("datasetClause")
    except Exception as error:  # a parse error, rdflib's bare Exception
        warnings.warn(  # SPARQL 1.2 syntax, which rdflib does not parse
            f"the query of {entry.get('endpoint')} is not parsed here "
            f"({error}): its FROM graphs are found by their text"
        )
        return tuple(FROM_GRAPH.findall(entry["query"]))
    return tuple(
        str(clause["default"]) for clause in clauses or ()
        if "default" in clause
    )


def run_select(relation: LiveRelation, query):
    """The bindings the endpoint of *relation* gives for the ``SELECT``
    *query*, a function of its limit, one row over its ``max_rows``, and
    that ``max_rows``."""
    entry = {"endpoint": relation.endpoint, **dict(relation.limits)}
    if not relation.unconfined:
        check_read(relation.endpoint, "endpoint")
    limits = _limits(relation)
    most = int(limits["max_rows"])
    text = query(most + 1)
    shown = textwrap.shorten(text, int(limits["log_characters"]))
    start = time.perf_counter()
    try:
        try:
            kind, data, headers = reply(entry, text, ACCEPT_JSON)
        except EndpointError as error:
            if isinstance(error.__cause__, HTTPError):  # a refused status,
                raise failure_of(  # or retries used up after a Retry-After
                    relation, error.__cause__, time.perf_counter() - start
                ) from error.__cause__
            raise  # the row cap, a redirection: not a request that failed
        except (OSError, HTTPException) as error:
            raise failure_of(
                relation, error, time.perf_counter() - start
            ) from error
        try:
            if kind != ACCEPT_JSON:
                raise ValueError(f"answered {kind}")
            bindings = json.loads(data)["results"]["bindings"]
        except (ValueError, LookupError, TypeError) as error:
            raise failure_of(
                relation, error, time.perf_counter() - start
            ) from error
        if headers.get(limits["partial_header"]) == limits["partial_value"]:
            raise QueryRefused(
                f"{entry['endpoint']} answered a partial result "
                f"({limits['partial_header']}: {limits['partial_value']}, "
                "its time limit): ask for fewer rows; bind a column to a "
                "constant in the query"
            )
        capped = row_cap(headers, limits)
        if capped is not None and len(bindings) >= capped:
            raise QueryRefused(
                f"{entry['endpoint']} caps its answers at {capped} rows "
                f"({limits['row_cap_header']}): this answer may be cut; "
                "bind a column to a constant in the query"
            )
    except EndpointError as error:
        _log(relation, "SPARQL %s: refused in %.2f s (%s): %s",
             relation.endpoint, time.perf_counter() - start, error, shown)
        raise
    _log(relation, "SPARQL %s: %d rows in %.2f s: %s", relation.endpoint,
         len(bindings), time.perf_counter() - start, shown)
    return bindings, most


def row_cap(headers, limits):
    """The most rows the endpoint says it answers, in the header
    ``row_cap_header`` of its reply *headers*; None if it gives none, or
    one that is no number or not above 0."""
    try:
        capped = int(headers.get(limits["row_cap_header"]))
    except (TypeError, ValueError):  # no cap given, or not a number
        return None
    return capped if capped > 0 else None


def warn_no_text(relation: LiveRelation, terms) -> None:
    """Warn, for a read of *relation* with no rows, that the *terms* asked
    in ``VALUES`` that are texts match only the ``text_languages`` of the
    endpoint's limits (and plain texts)."""
    if any(term.startswith('"') for term in terms):
        warnings.warn(
            f"{relation.name or relation.shown} gave no row for a text "
            f"constant, asked as a plain text and in the languages "
            f"{_limits(relation)['text_languages']} (text_languages): a "
            "text in another language tag is not found, add it to "
            "text_languages"
        )


def host_of(endpoint: str) -> str:
    """The host (and port) of the web address *endpoint*."""
    return urlparse(endpoint).netloc.rpartition("@")[2]


def failure_of(relation: LiveRelation, error, seconds: float):
    """The :class:`EndpointFailure` of the *error* of a request for
    *relation*, after *seconds*: in words, without the query."""
    reason = getattr(error, "reason", None)
    failure = EndpointFailure
    if isinstance(error, HTTPError):
        why = f"HTTP {error.code} {error.reason}"
        if error.code in _limits(relation)["refused_statuses"]:
            kind, failure = "refused", RefusedFailure
        else:
            kind = "failed"
    elif isinstance(error, TimeoutError) or isinstance(reason, TimeoutError):
        kind = "timeout"
        why = f"no answer within {_limits(relation)['timeout']} s (timeout)"
    elif isinstance(error, (OSError, HTTPException)):
        kind, why = "failed", str(reason or error) or type(error).__name__
    else:
        kind, why = "failed", "its reply was not SPARQL results"
    named = relation.name or (relation.shown if relation.iri else "")
    if relation.path:  # asked as its closure, named without the notation
        named = f"the transitive closure of {relation.name or relation.iri}"
    elif named:
        named = f"the live relation {named}"
    return failure(
        f"Reading {f'{named} from ' if named else ''}"
        f"{host_of(relation.endpoint)} failed after {seconds:.1f} s: {why}.",
        kind,
    )


def _log(relation: LiveRelation, message: str, *args) -> None:
    """Log *message* with *args* at the ``log_level`` of *relation*."""
    LOG.log(log_level_of(_limits(relation)["log_level"]),
            message, *args)


def _limits(relation: LiveRelation) -> Dict[str, Any]:
    """The limits of the endpoint of *relation* (:func:`limits_of`)."""
    return limits_of({"endpoint": relation.endpoint, **dict(relation.limits)})


def triple_n3(binding) -> str:
    """The N-Triples text ``<<( s p o )>>`` of the triple term *binding*
    of a SPARQL JSON result, its terms written as N-Triples are."""
    terms = [
        triple_n3(part) if part["type"] == "triple"
        else term_of(part).n3()
        for part in map(binding["value"].get, ("subject", "predicate",
                                               "object"))
    ]
    return f"<<( {' '.join(terms)} )>>"


def term_of(binding):
    """The RDF term of a *binding* of a SPARQL JSON result."""
    if binding["type"] == "uri":
        return rdflib.URIRef(binding["value"])
    if binding["type"] == "bnode":
        return rdflib.BNode(binding["value"])
    if binding["type"] == "triple":  # a triple term (SPARQL 1.2 results)
        return rdflib.Literal(triple_n3(binding))
    return rdflib.Literal(
        binding["value"], lang=binding.get("xml:lang"),
        datatype=binding.get("datatype"),
    )


def live_relation(nl, name):
    """The live relation named *name* of the program of *nl*, none if it
    is not one."""
    value = getattr(
        nl.program_ir.symbol_table.get(Symbol(name)), "value", None
    )
    return value.relation if isinstance(value, LiveSet) else None


def live_relations(nl) -> set:
    """The names of the live relations of the program of *nl*."""
    return {
        symbol.name
        for symbol, relation in nl.program_ir.extensional_database().items()
        if isinstance(relation.value, LiveSet)
    }


def check_etiquette(limits):
    """Raise EndpointError if the ``retries``, ``retry_after_max``,
    ``max_template_inputs``,
    ``retry_statuses``, ``refused_statuses``, ``row_cap_header`` or
    ``user_agent`` among the *limits* are not of their kind."""
    def number(name, whole):
        value = limits[name]
        if isinstance(value, bool) or not isinstance(
            value, int if whole else (int, float)
        ) or not value >= 0:
            raise EndpointError(f"{name} is a "
                                f"{'whole number' if whole else 'number'}"
                                f" of at least 0: {value!r}")
    number("retries", True)
    number("retry_after_max", False)
    number("max_template_inputs", True)
    for name in ("retry_statuses", "refused_statuses"):
        value = limits[name]
        if not isinstance(value, list) or not all(
            isinstance(status, int) and not isinstance(status, bool)
            for status in value
        ):
            raise EndpointError(f"{name} is a list of HTTP statuses: "
                                f"{value!r}")
    value = limits["get_statuses"]
    if not isinstance(value, list) or not all(
        isinstance(status, int) and not isinstance(status, bool)
        for status in value
    ):
        raise EndpointError(f"get_statuses is a list of HTTP statuses: "
                            f"{value!r}")
    for name in ("row_cap_header", "user_agent", "partial_header",
                 "partial_value"):
        if not isinstance(limits[name], str):
            raise EndpointError(f"{name} is a text: {limits[name]!r}")


def check_live(entry, options):
    """Raise EndpointError if the ontology entry *entry*, loaded with the
    *options* of ``load_ontology``, cannot be live."""
    if not entry.get("endpoint"):
        raise EndpointError("live: true asks a SPARQL endpoint: the entry "
                            "needs an endpoint")
    limits = limits_of(entry)
    log_level_of(limits["log_level"])
    check_etiquette(limits)
    if isinstance(entry.get("text_languages"), str):
        raise EndpointError("text_languages is a list of language tags, "
                            "not a string")
    if not isinstance(limits["paths"], bool):
        raise EndpointError(f"paths is true or false: {limits['paths']!r}")
    if limits["path_unbound"] not in PATH_UNBOUND:
        raise EndpointError(
            f"path_unbound is one of {', '.join(PATH_UNBOUND)}"
        )
    graphs = entry.get("graphs")
    if graphs is not None and not isinstance(graphs, list):
        raise EndpointError("graphs is a list of web addresses")
    for graph in graphs or ():
        if iri_n3(graph) is None:
            raise EndpointError(
                f"graphs has {graph!r}, which is not a web address"
            )
    for tag in entry.get("text_languages") or ():
        try:
            rdflib.Literal("", lang=tag)
        except (TypeError, ValueError):
            raise EndpointError(
                f"text_languages has {tag!r}, which is not a language tag"
            ) from None
    from .engine_registry import BUILTIN_SYMBOLS

    builtins = entry.get("live_builtins", ())
    if isinstance(builtins, str) or not set(builtins) <= set(
        BUILTIN_SYMBOLS
    ):
        raise EndpointError(
            "live_builtins is a list of builtins of the engines "
            f"({', '.join(sorted(BUILTIN_SYMBOLS))})"
        )
    template_relations(entry)
    if options.get("individuals"):
        raise EndpointError("live: true and individuals: true exclude each "
                            "other: the individuals are the endpoint's rows")


def map_variables(text, rename) -> str:
    """The graph pattern *text* with each of its variables ``?name``
    written ``?`` and ``rename(name)``, those of the IRIs and strings
    left alone."""
    return TEMPLATE_TOKENS.sub(
        lambda found: found.group(0) if found.group(1) is None
        else "?" + rename(found.group(1)), text
    )


def template_variables(text) -> set:
    """The names of the variables of the graph pattern *text*."""
    return {found.group(1) for found in TEMPLATE_TOKENS.finditer(text)
            if found.group(1)}


def template_relations(entry) -> Dict[str, Tuple[int, str, str, tuple, tuple]]:
    """The relations the entry *entry* defines with ``templates``, by name,
    as ``(arity, triples, documentation, required, iris)``: *triples* is a
    SPARQL graph pattern of the variables ``?v0``, ``?v1``… (the columns,
    which the constants of a query bind in ``VALUES``), *required* the
    columns a query must bind and *iris* those whose values are IRIs (as
    the subjects of triples are). A prefix of the endpoint (``wikibase:``)
    needs no declaration. Raise EndpointError for a template that is not
    one."""
    templates = entry.get("templates") or {}
    if not isinstance(templates, dict):
        raise EndpointError("templates is a mapping from a name to its "
                            "sparql, doc, required and iris")
    relations = {}
    for name, spec in templates.items():
        where = f"the template {name!r}"
        if not (isinstance(name, str) and name.isidentifier()):
            raise EndpointError(f"{where} is not a name of a predicate")
        if not isinstance(spec, dict) or not isinstance(
            spec.get("sparql"), str
        ) or set(spec) - {"sparql", "doc", "required", "iris"}:
            raise EndpointError(f"{where} is a mapping of sparql (a graph "
                                "pattern), doc, required and iris")
        text = spec["sparql"]
        if any(token.group(2) for token in TEMPLATE_TOKENS.finditer(text)):
            raise EndpointError(f"{where} has a # comment, which would "
                                "swallow what follows it: remove it")
        shown = [found for found in map(
            TEMPLATE_COLUMN.fullmatch, template_variables(text)
        ) if found]
        if any(found.group(0) != COLUMN_VARIABLE.format(
            index=int(found.group(1))
        ) for found in shown):
            raise EndpointError(f"{where} writes a column with leading "
                                "zeros: ?v0, ?v1, ... are written plainly")
        columns = sorted({int(found.group(1)) for found in shown})
        if columns != list(range(len(columns))) or not columns:
            raise EndpointError(
                f"{where} has the variables ?v0, ?v1, ... for its columns "
                "and no gap: it has " + (
                    ", ".join(f"?v{i}" for i in columns) or "none"
                )
            )
        lists = {key: tuple(spec.get(key) or ()) for key in ("required",
                                                             "iris")}
        if not all(set(found) <= set(columns) for found in lists.values()):
            raise EndpointError(
                f"{where} requires or gives IRIs to columns it does not have"
            )
        prefixes = {
            found for found in re.findall(
                r"(?<![\w:<])([A-Za-z][\w-]*):",
                TEMPLATE_TOKENS.sub("", text),
            )
        }
        declared = "".join(f"PREFIX {p}: <urn:prefix:{p}/> " for p in prefixes)
        depth = 0
        for brace in re.findall(r"[{}]", TEMPLATE_TOKENS.sub("", text)):
            depth += 1 if brace == "{" else -1
            if depth < 0:
                break
        if depth:
            raise EndpointError(f"{where} has unbalanced braces: it is "
                                "sent inside a group of its own")
        try:
            prepareQuery(f"{declared}SELECT * WHERE {{ {{ {text} }} }}")
        except Exception as error:  # rdflib's parse errors have no base
            raise EndpointError(f"{where} is not a SPARQL graph pattern: "
                                f"{error}") from None
        relations[name] = (
            len(columns), text, spec.get("doc") or "", lists["required"],
            lists["iris"],
        )
    return relations


def trusted_templates(address) -> dict:
    """The ``templates`` that the server trusts for the endpoint at
    *address*: those of its admin's preset for the address
    (:data:`TEMPLATES_ENV`, set by the server in the sessions it starts),
    none for another. The statements of a session cannot give them."""
    try:
        return json.loads(os.environ.get(TEMPLATES_ENV) or "{}").get(
            address, {}
        )
    except (ValueError, AttributeError) as error:
        warnings.warn(f"{TEMPLATES_ENV} is not a JSON mapping from addresses "
                      f"to templates ({error}): no template is trusted")
        return {}


def endpoint_relation(entry):
    """The live relation of the endpoint of the entry *entry*, with its
    limits, from which the other relations of the endpoint are made."""
    given = {"graphs": query_graphs(entry), **entry}  # entry's graphs first
    limits = tuple(sorted(
        (name, tuple(given[name]) if isinstance(given[name], list)
         else given[name]) for name in DEFAULTS
        if name in given and name not in TEMPLATE_KEYS
        # how it is named, what a load adds, what it defines, what the
        # assistant is told: not limits
    ))
    return LiveRelation(
        entry["endpoint"], "", 1, limits, confined_roots() is None
    )


def live_endpoint_of(symbol_table, name):
    """The endpoint of the live relation bound to *name*, None if it is
    none."""
    bound = symbol_table.get(Symbol(name))
    if isinstance(bound, Constant) and isinstance(bound.value, LiveSet):
        return bound.value.relation.endpoint
    return None


def prefixed(endpoint, name, others=()):
    """*name* prefixed by the second-level domain of the host of
    *endpoint*, or by its whole address (host and port) when that of one
    of the other endpoints among *others* is the same."""
    def prefix(address, whole):
        parts = urlparse(address)
        text = re.sub(r"\W+", "_", parts.netloc.rpartition("@")[2] if whole
                      else (parts.hostname or "").split(".")[-2:][0])
        text = text.strip("_")
        if text.isidentifier():
            return text
        return f"endpoint_{text}" if whole else "endpoint"

    clash = any(
        other != endpoint and prefix(other, False) == prefix(endpoint, False)
        for other in others
    )
    return f"{prefix(endpoint, clash)}_{name}"


def union_members(symbol_table, name):
    """The names of the live relations that the rules of *name* read, in
    ``name(x, y) :- member(x, y)``: the union that :func:`unite` makes of
    them; the rules that read none (the user's) are skipped; empty if
    *name* has none."""
    rules = symbol_table.get(Symbol(name))
    members = []
    for rule in getattr(rules, "formulas", ()):
        reads = getattr(rule.antecedent, "functor", None)
        if isinstance(reads, Symbol) and (
            live_endpoint_of(symbol_table, reads.name) is not None
        ):
            members.append(reads.name)
    return members


def of_other_endpoint(symbol_table, name, entry):
    """The name, :func:`prefixed`, of the relation *name* of the endpoint
    of the entry *entry* when another endpoint's live relation has the
    name, or it is a union of the live relations of endpoints
    (:func:`union_members`); None otherwise; EndpointError if that name is
    another endpoint's."""
    endpoint = entry["endpoint"]
    held = live_endpoint_of(symbol_table, name)
    members = union_members(symbol_table, name)
    for member in members:  # the endpoint's own, if it was loaded already
        if live_endpoint_of(symbol_table, member) == endpoint:
            return member
    if not members and held in (None, endpoint):
        return None
    shared = prefixed(endpoint, name, [
        live_endpoint_of(symbol_table, member) for member in members
    ] or [held])
    if live_endpoint_of(symbol_table, shared) not in (None, endpoint):
        raise EndpointError(
            f"{name} is a relation of several endpoints and {shared}, the "
            "name of the one of this endpoint, is another's"
        )
    return shared


def unite(nl, name, member, arity):
    """
    Make *name* the union of the relations of the endpoints that share
    it, one rule ``name(x, y) :- member(x, y)`` of *arity* variables per
    relation *member* (not twice): the live relation that *name* is bound
    to is moved to its own :func:`prefixed` name on the first clash, with
    its documentation. They are bound in the current scope, which the
    rules of *name* shadow the ones of the scopes enclosing it with, and
    nothing is changed before all are made.
    """
    symbol_table = nl.program_ir.symbol_table
    members = union_members(symbol_table, name)
    rules = list(getattr(symbol_table.get(Symbol(name)), "formulas", ()))
    new = [(member, arity)]
    moved = None
    if not members:
        bound = symbol_table[Symbol(name)]
        relation = bound.value.relation
        moved = Symbol(prefixed(
            relation.endpoint, name, [live_endpoint_of(symbol_table, member)]
        ))
        if live_endpoint_of(symbol_table, moved.name) not in (
            None, relation.endpoint
        ):
            raise EndpointError(
                f"{name} is a relation of several endpoints and "
                f"{moved.name}, the name of the one of the endpoint that "
                "had it, is another's"
            )
        new.insert(0, (moved.name, relation.arity))
    for reads, width in new:
        if reads not in members:
            variables = tuple(Symbol.fresh() for _ in range(width))
            rules.append(Implication(
                Symbol(name)(*variables), Symbol(reads)(*variables)
            ))
    if moved is not None:
        documented = nl.predicate_documentation().get(name)
        bind_live(  # the name it is read as, in what a failure says
            nl, moved, relation._replace(name=moved.name)
        )
        if documented is not None:
            nl.document_predicate(
                moved.name, documented.description, documented.arguments
            )
    try:  # the key keeps the type it was bound with
        del symbol_table[Symbol(name)]
    except KeyError:  # bound in a scope enclosing this one: shadowed
        pass
    symbol_table[Symbol(name).cast(UnionOfConjunctiveQueries)] = Union(
        tuple(rules)
    )


def register_live_relations(
    nl, entry, before, bound_before=(), labels=None, files=()
):
    """
    Make every class and property that the ontology just loaded into *nl*
    added to *before* (``nl.ontology_names`` as it was) a live relation of
    the endpoint of the entry *entry*, named as the ontology names it: the
    engine asks the endpoint for its rows when a query reads it. A name
    that the program bound, among *bound_before*, to something else than
    the constraints of the ontology is refused; the rules the load itself
    made of a class (one per label, of the ontology's individuals) are
    replaced, as the individuals are the endpoint's. The relations are
    documented with their *labels*, a function from IRIs to a dictionary
    from IRI to label (:func:`label_fetcher`), :func:`fetch_labels` of
    the endpoint when None, for those that the triples of the *files* of
    the entry, paths, do not label (:func:`file_labels`).
    """
    symbol_table = nl.program_ir.symbol_table
    live, united = [], []
    for arity, names, known in zip((1, 2), nl.ontology_names, before):
        for iri, name in names.items():
            if known.get(iri) == name:
                shared = of_other_endpoint(symbol_table, name, entry)
                if shared is None:
                    continue
                united.append((name, shared, arity))
                name = shared
            symbol = Symbol(name)
            check_free(symbol, symbol_table, bound_before, "a live relation")
            live.append((arity, iri, symbol))
    # the relation of each IRI, and the endpoint's (its IRI is not read)
    endpoint = endpoint_relation(entry)
    for arity, iri, symbol in live:
        bind_live(nl, symbol, endpoint._replace(
            iri=iri, arity=arity,
            iri_values=arity == 2 and iri in nl.ontology_object_properties,
            name=symbol.name,
        ))
    for name, shared, arity in united:
        unite(nl, name, shared, arity)
    document_live(nl, [(symbol.name, iri) for _, iri, symbol in live],
                  endpoint, labels, file_labels(
                      files, _limits(endpoint)["text_languages"]))
    for name, (arity, triples, doc, required, iris) in template_relations(
        entry
    ).items():
        symbol = Symbol(name)
        check_free(symbol, symbol_table, bound_before, "a template")
        bind_live(nl, symbol, endpoint._replace(
            iri=name, arity=arity, template=triples, required=required,
            iris=iris, name=name,
        ))
        if doc:
            nl.document_predicate(name, doc)


def check_free(symbol, symbol_table, bound_before, what: str) -> None:
    """Raise EndpointError if *symbol*, bound before the load (among
    *bound_before*) to something else than the constraints of an ontology
    or a live relation, cannot be *what*."""
    bound = symbol_table.get(symbol)
    if symbol in bound_before and not only_constraints(bound) and not (
        isinstance(bound, Constant) and isinstance(bound.value, LiveSet)
    ):
        raise EndpointError(
            f"{symbol.name} is bound already: it cannot be {what}"
        )


def bind_live(nl, symbol, relation: LiveRelation) -> None:
    """Make *symbol* the live relation *relation* in the program of *nl*."""
    symbol_table = nl.program_ir.symbol_table
    marker = Constant[AbstractSet[Tuple[(Unknown,) * relation.arity]]](
        LiveSet(relation=relation), auto_infer_type=False, verify_type=False,
    )
    try:  # the key of the ontology's constraints is typed as rules
        del symbol_table[symbol]
    except KeyError:
        pass
    symbol_table[symbol.cast(marker.type)] = marker


def _primary(tag: str) -> str:
    """The primary subtag of the language tag *tag*, in lower case."""
    return tag.lower().split("-")[0]


def label_fetcher(entry):
    """A function from IRIs to a dictionary of their labels (see
    :func:`fetch_labels`) from the endpoint of the entry *entry*, which
    asks it for an IRI once."""
    relation = endpoint_relation(entry)
    asked, found = set(), {}

    def labels(iris):
        new = [iri for iri in iris if iri not in asked]
        asked.update(new)
        found.update(fetch_labels(
            relation, new, "their names fell back to local names"
        ))
        return {iri: found[iri] for iri in iris if iri in found}

    return labels


def fetch_labels(
    relation: LiveRelation, iris, consequence="they stay undocumented"
) -> Dict[str, str]:
    """
    Return a label of each of the *iris* that has one, by IRI, asked of
    the endpoint of *relation* ``batch_iris`` at a time: the untagged
    label, else that of the first language of ``text_languages``. The
    first request that fails ends the search; a batch with more rows than
    ``max_rows`` is left out, as :func:`fetch_batch` does. A failure warns
    that *consequence*.
    """
    languages = _limits(relation)["text_languages"]
    order = [_primary(tag) for tag in languages]
    size = int(_limits(relation)["batch_iris"])
    ranked = {}
    for start in range(0, len(iris), size):
        batch = iris[start:start + size]
        try:
            bindings, most = run_select(relation, lambda limit:
                                        LIVE_QUERY.format(
                columns="?v0 ?v1",
                dataset=dataset_clause(relation),
                values="VALUES ?v0 { " + " ".join(
                    rdflib.URIRef(iri).n3() for iri in batch
                ) + " } ",
                triples=LIVE_TRIPLES[2].format(
                    iri=rdflib.RDFS.label.n3()
                ) + ' FILTER(lang(?v1) = "" || lang(?v1) IN ('
                + ", ".join(rdflib.Literal(tag).n3() for tag in languages)
                + "))",
                limit=limit,
            ))
        except (EndpointError, OSError, ValueError, ConfinedError):
            LOG.warning("The labels of %d IRIs of %s were not fetched: %s",
                        len(batch), relation.endpoint, consequence,
                        exc_info=True)
            break
        if len(bindings) > most:
            LOG.warning("The labels of %d IRIs of %s are over %d rows "
                        "(max_rows): left out", len(batch),
                        relation.endpoint, most)
            continue
        for row in bindings:
            tag = row["v1"].get("xml:lang")
            if tag is None or _primary(tag) in order:
                rank = 0 if tag is None else 1 + order.index(_primary(tag))
                ranked.setdefault(row["v0"]["value"], []).append(
                    (rank, row["v1"]["value"])
                )
    return {iri: min(found)[1] for iri, found in ranked.items()}


def file_labels(files, languages) -> Dict[str, str]:
    """The ``rdfs:label`` of each IRI that has one in the RDF *files*, a
    list of paths: the untagged label, else that of the first of the
    *languages* (tags) that has one."""
    order = [_primary(tag) for tag in languages]
    ranked = {}
    for path in files:
        graph = rdflib.Graph()
        graph.parse(str(path), format=guess_format(str(path)))
        for iri, label in graph.subject_objects(rdflib.RDFS.label):
            tag = label.language
            if isinstance(iri, rdflib.URIRef) and (
                tag is None or _primary(tag) in order
            ):
                rank = 0 if tag is None else 1 + order.index(_primary(tag))
                ranked.setdefault(str(iri), []).append((rank, str(label)))
    return {iri: min(found)[1] for iri, found in ranked.items()}


def document_live(
    nl, names, relation: LiveRelation, labels=None, known=None
) -> None:
    """
    Document the live relations *names*, ``(name, iri)`` pairs of the
    endpoint of *relation*, with ``label (iri)``, as ``.document`` does
    (the documentation of the user is kept): the labels of their IRIs are
    those *labels*, a function from IRIs to a dictionary from IRI to
    label, gives, else :func:`fetch_labels`. A
    relation without a label, or with a label that is its name (as an
    identifier, in any case), stays undocumented; the labels of *known*, a
    dictionary from IRI to label, are not asked.
    """
    known = known or {}
    iris = [iri for _, iri in names if iri not in known]
    labels = {**(
        (labels(iris) if labels else fetch_labels(relation, iris))
        if iris else {}
    ), **known}
    for name, iri in names:
        if iri in labels and (
            re.sub(r"\W", "_", labels[iri]).lower() != name.lower()
        ):
            nl.document_predicate(name, f"{labels[iri]} ({iri})")
