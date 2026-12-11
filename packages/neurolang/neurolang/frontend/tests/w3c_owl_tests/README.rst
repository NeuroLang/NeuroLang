W3C OWL test cases
==================

These are test cases of the W3C *OWL Web Ontology Language Test Cases*
(https://www.w3.org/TR/owl-test/), from the archives
https://www.w3.org/2002/03owlt/approved.zip (``approved/``) and
https://www.w3.org/2002/03owlt/proposed.zip (``proposed/``), downloaded on
2026-11-14 and copied without modification.  They are distributed under the
W3C Software Notice and License, reproduced in ``NOTICE``; each file keeps its
copyright notice.  The OWL 2 test repository that the OWL 2 conformance
document points to (owl.semanticweb.org) no longer resolves.

``test_w3c_owl_tests.py`` runs them.  Of the 84 tests of the two archives
(entailment, non-entailment, consistency, inconsistency, imports and
not-OWL-feature tests), the ones kept here are the entailment and
non-entailment tests whose premises use only what NeuroLang reads
(``rdfs:subClassOf``; ``owl:someValuesFrom``, ``owl:allValuesFrom`` and
``owl:hasValue`` restrictions; ``owl:intersectionOf`` (any number of members in any order, as a superclass,
as a side of ``owl:equivalentClass``, as the filler of a restriction, or as
an ELI class expression on the left of ``rdfs:subClassOf``);
``owl:equivalentClass`` and ``rdfs:subClassOf`` with an ELI class expression
(named classes, intersections, ``owl:someValuesFrom`` and ``owl:hasValue``)
on the left; ``owl:complementOf`` of a named class as a superclass;
``owl:propertyChainAxiom`` of named properties; ``rdfs:subPropertyOf``,
``rdfs:domain``, ``rdfs:range``, ``owl:inverseOf``, ``owl:equivalentProperty``, ``owl:SymmetricProperty`` and
``owl:TransitiveProperty``, ``owl:disjointWith``, on named classes and
properties; ``rdf:type`` of a named class; labels and comments) and whose
conclusion is a set of facts on individuals, read as a boolean query whose
blank nodes are existential variables, ``owl:differentFrom`` being read
with the open-world negation of the classes.  A positive entailment test
passes if the query is true (its atoms are certain answers), a negative one
if it is false.

None of the 84 tests uses the constructs read since ``owl:equivalentClass``,
``owl:propertyChainAxiom`` and the ELI class expressions in a form NeuroLang
reads, so none was added when ``classify`` was extended to them: OWL 1 writes
an equivalence ``owl:sameClassAs`` (not read, not the name of
``owl:equivalentClass``) or ``owl:intersectionOf`` directly on a named class
(not read), the one test with a class expression as a subclass has an
anonymous ``owl:Thing``, and ``classify`` rejects what the parser does not
read (a union, a complement of an expression, a cardinality, an
``owl:oneOf``) in any test.  The parser drops, with a warning, an ``owl:cardinality``
restriction used as a superclass (``approved/sameClassAs/Manifest005``, the
only negative test left out for its premises, and two positive ones).  What
``classify`` accepts and rejects is checked on small ontologies by
``test_classify_reads_the_class_expressions_of_the_parser``.

The other disjointness axioms NeuroLang reads, ``owl:AllDisjointClasses``,
``owl:propertyDisjointWith`` and ``owl:AllDisjointProperties`` (OWL 2) and
``owl:complementOf`` of a named class, are not verified against W3C test
cases: the two archives have no entailment test on them with a conclusion
on individuals, and the OWL 2 test cases are not available.  The unit tests
of the parser and of the open-world negation cover them.

``skipped.tsv`` lists every other test of the two archives with the reason it
is left out: its type, or a construct that the test module's
``classify`` (premises) or ``conclusion_atoms`` (conclusion) rejects, applied
to the full archives.  In short: NeuroLang does not
check consistency; it does not read ``owl:imports``, cardinalities,
functional and inverse functional properties, ``owl:samePropertyAs``,
equality of individuals or classes, ``unionOf``, ``complementOf`` of a
class expression or ``oneOf``; and a conclusion that is an axiom on classes
or properties is not a query on individuals.
