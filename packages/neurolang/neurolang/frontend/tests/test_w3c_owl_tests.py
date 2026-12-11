"""The W3C OWL test cases in the fragment NeuroLang reads: see
``w3c_owl_tests/README.rst``."""

import io
import os
from pathlib import Path

import pytest
import rdflib
from rdflib import OWL, RDF, RDFS, BNode, Literal, URIRef

from nl_core.datalog.ontologies_parser import OntologyParser
from ...frontend import NeurolangPDL

DATA = Path(__file__).parent / "w3c_owl_tests"
BASE = "http://www.w3.org/2002/03owlt/"
OTEST = rdflib.Namespace("http://www.w3.org/2002/03owlt/testOntology#")
RTEST = rdflib.Namespace(
    "http://www.w3.org/2000/10/rdf-tests/rdfcore/testSchema#"
)
ENTAILMENT = ("PositiveEntailmentTest", "NegativeEntailmentTest")
READ_PREDICATES = {
    RDF.type, RDFS.subClassOf, OWL.onProperty, OWL.someValuesFrom,
    OWL.allValuesFrom, OWL.hasValue, OWL.intersectionOf, RDF.first,
    RDF.rest, RDFS.label, RDFS.comment, RDFS.subPropertyOf, RDFS.domain,
    RDFS.range, OWL.inverseOf, OWL.equivalentProperty, OWL.disjointWith,
    OWL.equivalentClass, OWL.propertyChainAxiom, OWL.complementOf,
}
READ_TYPES = {
    OWL.Class, OWL.Restriction, OWL.ObjectProperty, OWL.DatatypeProperty,
    OWL.Thing, OWL.Ontology, OWL.SymmetricProperty, OWL.TransitiveProperty,
}
PROPERTY_AXIOMS = (
    RDFS.subPropertyOf, RDFS.domain, RDFS.range, OWL.inverseOf,
    OWL.equivalentProperty, OWL.propertyChainAxiom,
)


def _vocabulary(term):
    return isinstance(term, URIRef) and str(term).startswith(
        (str(RDF), str(RDFS), str(OWL))
    )


def _parse(suite, iri):
    graph = rdflib.Graph()
    graph.parse(_path(suite, iri), format="xml", publicID=iri)
    return graph


def _path(suite, iri):
    return str(DATA / suite / (iri[len(BASE):] + ".rdf"))


def read_test(suite, manifest):
    """The type, premises and conclusions of the test of ``manifest``."""
    name = os.path.relpath(manifest, DATA / suite)[:-len(".rdf")]
    graph = rdflib.Graph()
    graph.parse(manifest, format="xml", publicID=BASE + name)
    test, kind = next(
        (test, kind) for kind in ENTAILMENT
        for test in graph.subjects(RDF.type, OTEST[kind])
    )
    return dict(
        id=f"{suite}/{name}", suite=suite, kind=kind,
        premises=[str(d) for d in graph.objects(test, RTEST.premiseDocument)],
        conclusions=[
            str(d) for d in graph.objects(test, RTEST.conclusionDocument)
        ],
    )


def _eli(graph, node):
    """Whether ``node`` is an ELI class expression, which the parser reads
    on the left of ``rdfs:subClassOf``: a named class, an
    ``owl:intersectionOf`` of ELI expressions, ``owl:someValuesFrom`` an
    ELI expression, ``owl:hasValue`` of a named individual, on a named
    property."""
    if not isinstance(node, BNode):
        return True
    for members in graph.objects(node, OWL.intersectionOf):
        return all(_eli(graph, m) for m in graph.items(members))
    prop = graph.value(node, OWL.onProperty)
    if prop is None or isinstance(prop, BNode):
        return False
    return any(
        _eli(graph, f) for f in graph.objects(node, OWL.someValuesFrom)
    ) or any(
        not isinstance(v, BNode) for v in graph.objects(node, OWL.hasValue)
    )


def _read_intersection(graph, expression):
    """Whether the intersection ``expression`` (a blank node) is read: as a
    side of ``rdfs:subClassOf`` or ``owl:equivalentClass`` or as the filler
    of a restriction."""
    return any(
        (None, p, expression) in graph for p in (
            RDFS.subClassOf, OWL.equivalentClass, OWL.someValuesFrom,
            OWL.allValuesFrom,
        )
    ) or any(
        (expression, p, None) in graph
        for p in (RDFS.subClassOf, OWL.equivalentClass)
    )


def classify(graph):
    """Why the premises ``graph`` are out of the fragment, or None: the
    first construct, the vocabulary before the shape of the class
    expressions, that the parser does not read."""
    name = graph.namespace_manager.qname
    triples = sorted(graph)
    for s, p, o in triples:
        if _vocabulary(p) and p not in READ_PREDICATES:
            return f"premises use {name(p)}"
        if p == RDF.type and _vocabulary(o) and o not in READ_TYPES:
            return f"premises use {name(o)}"
    for s, p, o in triples:
        if p in PROPERTY_AXIOMS and p != OWL.propertyChainAxiom and (
            isinstance(o, BNode)
        ):
            return f"{name(p)} with a class expression"
        if p == OWL.propertyChainAxiom and not all(
            isinstance(q, URIRef) for q in graph.items(o)
        ):
            return "propertyChainAxiom with an anonymous property"
        if p == RDF.type and isinstance(o, BNode):
            return "an individual is typed by a class expression"
        if p == OWL.complementOf and (
            isinstance(o, BNode) or not isinstance(s, BNode)
            or (None, RDFS.subClassOf, s) not in graph
        ):
            return "complementOf other than of a named class as a superclass"
        if p == OWL.intersectionOf and not isinstance(s, BNode):
            return "intersectionOf as the definition of a named class"
        if p == OWL.intersectionOf and not _read_intersection(graph, s):
            return "intersectionOf other than in an axiom or a filler"
        if p == RDFS.subClassOf and isinstance(s, BNode) and not _eli(
            graph, s
        ):
            return "a class expression that is not ELI as a subclass"
        if p == OWL.equivalentClass and (
            (isinstance(s, BNode) and isinstance(o, BNode))
            or not _eli(graph, s) or not _eli(graph, o)
        ):
            return "equivalentClass with a class expression that is not ELI"
    return None


def conclusion_atoms(graph):
    """The conclusion ``graph`` as atoms ``(predicate IRI, arguments)``,
    a blank node being a variable, ``owl:differentFrom`` included; None if
    it is not a set of facts."""
    variables = {}

    def term(t):
        if isinstance(t, BNode):
            return variables.setdefault(t, f"v{len(variables)}")
        if isinstance(t, Literal) and not isinstance(t.toPython(), str):
            return repr(t.toPython())
        return f"'{t}'"

    atoms = []
    for s, p, o in graph:
        if p == RDF.type and o in (OWL.Thing, OWL.Ontology):
            continue
        if (_vocabulary(p) and p not in (RDF.type, OWL.differentFrom)) or (
            p == RDF.type and (_vocabulary(o) or isinstance(o, BNode))
        ):
            return None
        if p == RDF.type:
            atoms.append((o, (term(s),)))
        else:
            atoms.append((p, (term(s), term(o))))
    return atoms or None


TESTS = sorted(
    (
        read_test(suite, manifest)
        for suite in ("approved", "proposed")
        for manifest in (DATA / suite).glob("*/Manifest*.rdf")
    ),
    key=lambda test: test["id"],
)
SKIPPED = [
    line.split("\t")
    for line in (DATA / "skipped.tsv").read_text().splitlines()
    if not line.startswith("#")
]


def _different(nl, a, b):
    """Whether ``a owl:differentFrom b`` is entailed, which the negation
    of an ontology loaded with ``negation="open"`` reduces to: ``a`` is an
    instance of a class ``C`` and ``~C(b)``, ``C`` being one of the
    classes declared disjoint with another, or the converse."""
    classes = {
        name for arity, names in nl.program_ir.disjointness
        if arity == 1 for name in names
    }
    return any(
        nl.execute_datalog_program(
            f"ans() :- `{c}`({s}), ~`{c}`({t})"
        )
        for c in classes for s, t in ((a, b), (b, a))
    )


@pytest.mark.parametrize("test", TESTS, ids=[t["id"] for t in TESTS])
def test_w3c_owl_entailment(test):
    """The conclusion is entailed exactly when the test says so."""
    for premises in test["premises"]:
        assert classify(_parse(test["suite"], premises)) is None
    paths = [_path(test["suite"], p) for p in test["premises"]]
    nl = NeurolangPDL()
    nl.load_ontology(
        paths, format="xml", individuals=True, names="prefixed",
        negation="open",
    )
    names = OntologyParser(paths, load_format="xml", names="prefixed")
    entailed = True
    for conclusion in test["conclusions"]:
        atoms = conclusion_atoms(_parse(test["suite"], conclusion))
        assert atoms is not None
        different = [args for p, args in atoms if p == OWL.differentFrom]
        atoms = [(p, args) for p, args in atoms if p != OWL.differentFrom]
        entailed &= all(_different(nl, *args) for args in different)
        if not atoms:
            continue
        known = nl.ontology_predicates
        body = [
            f"`{names._parse_name(p)}`({', '.join(args)})"
            for p, args in atoms
        ]
        # A predicate the premises never name has no values.
        entailed &= all(
            names._parse_name(p) in known for p, _ in atoms
        ) and bool(nl.execute_datalog_program(
            f"ans() :- {', '.join(body)}"
        ))
    assert entailed == (test["kind"] == "PositiveEntailmentTest")


@pytest.mark.parametrize(
    "test, kind, reason", SKIPPED, ids=[s[0] for s in SKIPPED]
)
def test_w3c_owl_out_of_the_fragment(test, kind, reason):
    pytest.skip(f"{kind}: {reason}")


PREFIXES = (
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
    "@prefix : <http://ex.org/> .\n"
)


@pytest.mark.parametrize("turtle, read", [
    (":C owl:equivalentClass :D .", True),
    (":C owl:equivalentClass [ owl:intersectionOf (:A "
     "[ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :B ]) ] .",
     True),
    (":C owl:equivalentClass [ a owl:Restriction ; owl:onProperty :p ; "
     "owl:allValuesFrom :B ] .", False),
    ("[ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :A ] "
     "rdfs:subClassOf :B .", True),
    ("[ owl:intersectionOf (:A [ a owl:Restriction ; owl:onProperty :p ; "
     "owl:hasValue :a ]) ] rdfs:subClassOf :B .", True),
    ("[ a owl:Restriction ; owl:onProperty :p ; owl:allValuesFrom :A ] "
     "rdfs:subClassOf :B .", False),
    (":B rdfs:subClassOf [ owl:intersectionOf (:A "
     "[ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :C ] "
     ":D) ] .", True),
    (":B owl:intersectionOf (:A :C) .", False),
    (":B rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :p ; "
     "owl:someValuesFrom [ owl:unionOf (:A :C) ] ] .", False),
    (":q owl:propertyChainAxiom (:p :r) .", True),
    (":q owl:propertyChainAxiom ([ owl:inverseOf :p ] :r) .", False),
    (":A rdfs:subClassOf [ owl:complementOf :B ] .", True),
    (":A owl:complementOf :B .", False),
])
def test_classify_reads_the_class_expressions_of_the_parser(turtle, read):
    graph = rdflib.Graph()
    graph.parse(data=PREFIXES + turtle, format="turtle")
    assert (classify(graph) is None) is read


def test_no_disjointness_no_different_individuals():
    """The converse of the disjointWith tests: two individuals of two
    classes that no axiom makes disjoint are not entailed different, an
    open-world negation entails nothing of them; with the axiom it does."""
    for axiom, entailed in (("", False), (":A owl:disjointWith :B .", True)):
        nl = NeurolangPDL()
        nl.load_ontology(io.StringIO(
            "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
            "@prefix : <http://ex.org/> .\n"
            ":A a owl:Class . :B a owl:Class . :a a :A . :b a :B .\n"
            + axiom
        ), format="turtle", individuals=True, negation="open")
        assert _different(nl, "'http://ex.org/a'", "'http://ex.org/b'") is (
            entailed
        )
        assert bool(nl.execute_datalog_program(
            "ans() :- A('http://ex.org/a'), ~A('http://ex.org/b')"
        )) is entailed
