W3C OWL test cases
==================

These are test cases of the W3C *OWL Web Ontology Language Test Cases*
(https://www.w3.org/TR/owl-test/), from the archives
https://www.w3.org/2002/03owlt/approved.zip (``approved/``) and
https://www.w3.org/2002/03owlt/proposed.zip (``proposed/``), downloaded on
2026-11-14 and copied without modification.  They are distributed under the
W3C Software Notice and License, reproduced in ``NOTICE``; each file keeps its
copyright notice.  The OWL 2 test repository that the OWL 2 conformance
document points to (owl.semanticweb.org) no longer resolves; W3C keeps an
archive of it, read as described under "OWL 2 test cases" below.

``test_w3c_owl_tests.py`` runs them.  Of the 84 tests of the two archives
(entailment, non-entailment, consistency, inconsistency, imports and
not-OWL-feature tests), the ones kept here are the entailment and
non-entailment tests whose premises use only what NeuroLang reads
(``rdfs:subClassOf`` with a named class as subclass;
``owl:someValuesFrom``, ``owl:allValuesFrom`` and ``owl:hasValue``
restrictions; ``owl:intersectionOf`` as a superclass;
``rdfs:subPropertyOf``, ``rdfs:domain``, ``rdfs:range``, ``owl:inverseOf``,
``owl:equivalentProperty``, ``owl:SymmetricProperty`` and
``owl:TransitiveProperty``, ``owl:disjointWith``, on named classes and
properties; ``rdf:type`` of a named class; labels and comments) and whose
conclusion is a set of facts on individuals, read as a boolean query whose
blank nodes are existential variables, ``owl:differentFrom`` being read
with the open-world negation of the classes.  A positive entailment test
passes if the query is true (its atoms are certain answers), a negative one
if it is false.

The other disjointness axioms NeuroLang reads, ``owl:AllDisjointClasses``,
``owl:propertyDisjointWith`` and ``owl:AllDisjointProperties`` (OWL 2) and
``owl:complementOf`` of a named class, are not verified against W3C test
cases in the two OWL 1 archives, which have no entailment test on them
with a conclusion on individuals; among the OWL 2 test cases below,
``owl:propertyDisjointWith`` has one.  The unit tests of the parser and of
the open-world negation cover them.

``skipped.tsv`` lists every other test of the two archives with the reason it
is left out: its type, or the first construct that the test module's
``classify`` (premises) or ``conclusion_atoms`` (conclusion) rejects, applied
to the full archives.  In short: NeuroLang does not
check consistency; it does not read ``owl:imports``, cardinalities,
functional and inverse functional properties, ``owl:samePropertyAs``,
equality of individuals or classes, ``unionOf``, ``complementOf`` of a
class expression or ``oneOf``; and a conclusion that is an axiom on classes
or properties is not a query on individuals.

OWL 2 test cases
----------------

The OWL 2 test cases (https://www.w3.org/2009/11/owl-test/all.rdf) are
online at that URL but carry no license, so they are not copied here and
not redistributed: ``test_w3c_owl_tests.py`` reads them at test time, from
the file whose path is in the environment variable ``NEUROLANG_OWL2_TESTS``
or, failing that, downloaded from that URL into pytest's cache; with
neither, these tests are skipped.  Of the 229 entailment tests (206 positive,
23 negative), those kept are the ones whose premises
``classify`` accepts (it also reads ``owl:AllDisjointClasses``,
``owl:AllDisjointProperties``, ``owl:propertyDisjointWith``,
``owl:NamedIndividual`` and ``owl:complementOf`` of a named class) and whose
conclusion is a set of facts: 20.  The others are left out, most for a
conclusion that is an axiom (64) or for a construct NeuroLang does not read
(``owl:equivalentClass``, ``owl:oneOf``, cardinalities, functional
properties, ``owl:sameAs``, ``owl:unionOf``, property chains).  A kept test
that fails is marked ``xfail(strict=True)`` with its reason in
``OWL2_XFAIL``.
