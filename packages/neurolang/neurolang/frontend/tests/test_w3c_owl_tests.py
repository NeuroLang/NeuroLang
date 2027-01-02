"""The W3C OWL test cases in the fragment NeuroLang reads: see
``w3c_owl_tests/README.rst``."""

import io
import os
import urllib.request
from pathlib import Path
from xml.sax import SAXParseException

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
    OWL.members, OWL.propertyDisjointWith, OWL.complementOf,
}
READ_TYPES = {
    OWL.Class, OWL.Restriction, OWL.ObjectProperty, OWL.DatatypeProperty,
    OWL.Thing, OWL.Ontology, OWL.SymmetricProperty, OWL.TransitiveProperty,
    OWL.NamedIndividual, OWL.AllDisjointClasses, OWL.AllDisjointProperties,
}
OWL2_URL = "https://www.w3.org/2009/11/owl-test/all.rdf"
OWL2_ENV = "NEUROLANG_OWL2_TESTS"
OWL2_TIMEOUT = 60
OTEST2 = rdflib.Namespace("http://www.w3.org/2007/OWL/testOntology#")
UNDECLARED = "RDF-based test: an undeclared class or restriction is not read"
OWL2_XFAIL = {
    "New-Feature-DisjointObjectProperties-001": (
        "owl:differentFrom from owl:propertyDisjointWith is not derived"
    ),
    "rdfbased-sem-rdfs-subclass-cond": UNDECLARED,
    "rdfbased-sem-restrict-allvalues-inst-obj": UNDECLARED,
    "rdfbased-sem-restrict-hasvalue-inst-obj": UNDECLARED,
    "rdfbased-sem-restrict-hasvalue-inst-subj": UNDECLARED,
    "rdfbased-sem-restrict-somevalues-inst-subj": UNDECLARED,
}
PROPERTY_AXIOMS = (
    RDFS.subPropertyOf, RDFS.domain, RDFS.range, OWL.inverseOf,
    OWL.equivalentProperty,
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


def classify(graph):
    """Why the premises ``graph`` are out of the fragment, or None."""
    name = graph.namespace_manager.qname
    for s, p, o in graph:
        if _vocabulary(p) and p not in READ_PREDICATES:
            return f"premises use {name(p)}"
        if p == RDF.type and _vocabulary(o) and o not in READ_TYPES:
            return f"premises use {name(o)}"
        if p in PROPERTY_AXIOMS and isinstance(o, BNode):
            return f"{name(p)} with a class expression"
        if p == RDF.type and isinstance(o, BNode):
            return "an individual is typed by a class expression"
        if p == OWL.intersectionOf and (None, RDFS.subClassOf, s) not in graph:
            return "intersectionOf other than as a superclass"
        if p == OWL.complementOf and not isinstance(o, URIRef):
            return "complementOf of a class expression"
        if p == RDFS.subClassOf and isinstance(s, BNode):
            return "a class expression as a subclass"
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


def entails(paths, conclusions):
    """Whether the ontologies of ``paths`` entail all the conclusions, the
    graphs ``conclusions``, each a boolean query on individuals."""
    nl = NeurolangPDL()
    nl.load_ontology(
        paths, format="xml", individuals=True, names="prefixed",
        negation="open",
    )
    names = OntologyParser(paths, load_format="xml", names="prefixed")
    entailed = True
    for conclusion in conclusions:
        atoms = conclusion_atoms(conclusion)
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
    return entailed


@pytest.mark.parametrize("test", TESTS, ids=[t["id"] for t in TESTS])
def test_w3c_owl_entailment(test):
    """The conclusion is entailed exactly when the test says so."""
    for premises in test["premises"]:
        assert classify(_parse(test["suite"], premises)) is None
    paths = [_path(test["suite"], p) for p in test["premises"]]
    conclusions = [
        _parse(test["suite"], c) for c in test["conclusions"]
    ]
    assert entails(paths, conclusions) == (
        test["kind"] == "PositiveEntailmentTest"
    )


def owl2_source(config):
    """The text of the OWL 2 test cases: the file of ``$NEUROLANG_OWL2_TESTS``
    or the W3C one, downloaded into pytest's cache; None if neither."""
    path = os.environ.get(OWL2_ENV)
    if path:
        return Path(path).read_text(encoding="utf-8")
    if getattr(config, "cache", None) is None:
        return None
    cached = Path(config.cache.mkdir("owl2")) / "all.rdf"
    if not cached.exists():
        try:
            with urllib.request.urlopen(OWL2_URL, timeout=OWL2_TIMEOUT) as r:
                # Each xdist worker downloads; a rename is atomic, so no
                # worker reads another's partial file.
                partial = cached.with_suffix(f".{os.getpid()}")
                partial.write_bytes(r.read())
                partial.replace(cached)
        except OSError:
            return None
    return cached.read_text(encoding="utf-8")


def owl2_cases(source):
    """The OWL 2 entailment tests of ``source`` whose premises ``classify``
    accepts and whose conclusion is a set of facts: ``(identifier, kind,
    premise, conclusion)`` with the two ontologies as RDF/XML text."""
    graph = rdflib.Graph()
    graph.parse(data=source, format="xml")
    cases = []
    for kind in ENTAILMENT:
        for test in graph.subjects(RDF.type, OTEST2[kind]):
            texts = [
                graph.value(test, OTEST2[p]) for p in (
                    "rdfXmlPremiseOntology", "rdfXmlConclusionOntology"
                )
            ]
            if None in texts:
                continue
            try:
                premise, conclusion = (
                    rdflib.Graph().parse(data=str(t), format="xml")
                    for t in texts
                )
            except SAXParseException:
                continue
            if classify(premise) is None and conclusion_atoms(
                conclusion
            ) is not None:
                cases.append((
                    str(graph.value(test, OTEST2.identifier)), kind,
                    str(texts[0]), str(texts[1]),
                ))
    return sorted(cases)


def pytest_generate_tests(metafunc):
    if "owl2" not in metafunc.fixturenames:
        return
    source = owl2_source(metafunc.config)
    cases = owl2_cases(source) if source else []
    metafunc.parametrize("owl2", [
        pytest.param(case, id=case[0], marks=[pytest.mark.xfail(
            strict=True, reason=OWL2_XFAIL[case[0]]
        )] if case[0] in OWL2_XFAIL else [])
        for case in cases
    ])


def test_w3c_owl2_entailment(owl2, tmp_path):
    """An OWL 2 test case, read at test time: see the README."""
    _, kind, premise, conclusion = owl2
    path = tmp_path / "premise.rdf"
    path.write_text(premise, encoding="utf-8")
    assert entails(
        [path], [rdflib.Graph().parse(data=conclusion, format="xml")]
    ) == (kind == "PositiveEntailmentTest")


@pytest.mark.parametrize(
    "test, kind, reason", SKIPPED, ids=[s[0] for s in SKIPPED]
)
def test_w3c_owl_out_of_the_fragment(test, kind, reason):
    pytest.skip(f"{kind}: {reason}")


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
