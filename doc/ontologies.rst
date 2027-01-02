.. _ontologies:

Ontologies
==========

Which answers does a query owe when the data are incomplete and an ontology
says what must exist beyond them?  The classical answer, a rewriting of the
query into a union of conjunctive queries, is finite only for restricted
ontology languages and can be exponential even there.  NeuroLang chases the
axioms that create no value as Datalog rules, and rewrites the query with
the others by XRewrite [Gottlob2014]_ (the *query rewriting* of the
ontology: a conjunctive query :math:`q` and constraints :math:`\Sigma` give a
union of conjunctive queries :math:`q'` with :math:`\Sigma, D \models q`
iff :math:`D \models q'` for every set of facts :math:`D`).

This page states what that procedure computes, why it is split in two, for
which ontologies its answers are complete, and what negation, aggregation
and probabilities mean over the predicates of an ontology.  The approach,
and its use on neuroscience ontologies, is described in [Zanitti2023]_.

.. contents::
   :local:
   :depth: 1

Three instances
---------------

Three ontologies are used throughout this page.

(I) *Deans and units*.  Every dean heads a department, and every
department is a unit:

.. code-block:: turtle

   @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
   @prefix owl: <http://www.w3.org/2002/07/owl#> .
   @prefix : <http://ex.org/> .
   :Dean a owl:Class ; rdfs:subClassOf [
       a owl:Restriction ; owl:onProperty :headOf ; owl:someValuesFrom :Dept
   ] .
   :Dept a owl:Class ; rdfs:subClassOf :Unit .
   :Unit a owl:Class .

with the facts ``Dean('Juan')``, ``headOf('Ana', 'Physics')`` and
``Dept('Physics')``.  Nothing names the department Juan heads.

(II) *A class closed under a property*.  ``A ⊑ ∀p.A``, where ``A`` is a
class and ``p`` a property: whatever an ``A`` reaches through ``p`` is an
``A``.  On the facts ``A(a0)`` and ``p(a0, a1)``, …, ``p(an-1, an)``, with
``a0`` to ``an`` named values, every ``ai`` is an ``A``.

(III) *The Cognitive Atlas*.  The ``neurosynth`` and ``neurostore`` engines
load ``cogat.v2.owl`` (see :doc:`tutorial_cognitive_atlas`).  It gives
10,405 constraints: three for each of its 2,724 ``someValuesFrom``
restrictions, one for each of its 1,797 subclass axioms, 430
``allValuesFrom`` restrictions and 6 ``domain`` and ``range`` axioms.  The 430
``allValuesFrom`` constraints lie in one recursive component of 3,364
predicates.  The engine has no instance of any class.  We add one, of the
class ``CAO_01600``, to measure what happens when data meets the hierarchy.
The restrictions themselves are facts on class names; the 323
``someValuesFrom`` restrictions on ``ro:has_part`` are:

.. nl-repl::

   ans(c, d) :- rdfs:subClassOf(c, r),
       owl:onProperty(r, <http://www.obofoundry.org/ro/ro.owl#has_part>),
       owl:someValuesFrom(r, d)

These instances cover what the procedure must handle: a value no fact names
in (I), a recursion in (II), and the size of a real ontology in (III).  A
fourth, (IV), puts (III) to work on the studies of Neurosynth, in
:ref:`ontologies-open-closed`.

.. _ontologies-loading:

Loading an ontology
-------------------

:meth:`~neurolang.frontend.NeurolangPDL.load_ontology` reads OWL or RDF
files with rdflib and splits them in two.  The *TBox*, the axioms on classes,
becomes constraints, ``body → head`` implications kept apart from the rules
of the program.  The *ABox*, the facts on individuals, becomes relations: the
data added with ``add_tuple_set``, or, with ``individuals=True``, every triple
``s p o`` as the fact ``p(s, o)``, an ``s rdf:type C`` making ``s`` an
instance of ``C``, ``C(s)``, as do the types a program states
(:ref:`ontologies-types`).  Either way, the ontologies the files declare
with an IRI, ``<iri> a owl:Ontology``, are the facts of
``owl:Ontology(iri)``; blank nodes are listed only when the individuals
are loaded.  On (I), with the Turtle
above in ``deans.ttl`` and loaded from Python as in :ref:`python-ontology`:

.. code-block:: python

   from neurolang.frontend import NeurolangPDL

   nl = NeurolangPDL()
   nl.load_ontology("deans.ttl")
   nl.add_tuple_set([("Juan",)], name="Dean")
   nl.add_tuple_set([("Ana", "Physics")], name="headOf")
   nl.add_tuple_set([("Physics",)], name="Dept")

:class:`~neurolang.datalog.ontologies_parser.OntologyParser` reads the
axioms of each class ``C`` and each property ``p`` as follows, where ``x``,
``y`` and ``z`` are variables, ``q`` a property, ``D`` and ``B`` classes,
``v`` a value and ``aux`` a fresh predicate:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - OWL axiom
     - constraints
   * - ``C rdfs:subClassOf D``
     - ``C(x) → D(x)``
   * - ``C ⊑ ∃p.D`` (``someValuesFrom``)
     - ``C(x) → ∃y aux(x, y)``, ``aux(x, y) → p(x, y)``,
       ``aux(x, y) → D(y)``
   * - ``C ⊑ ∀p.D`` (``allValuesFrom``)
     - ``C(x) ∧ p(x, y) → D(y)``
   * - ``C ⊑ ∃p.{v}`` (``hasValue``)
     - ``C(x) → p(x, v)``, ``v`` named as the individuals are (their full
       IRI with ``individuals=True``) and a literal as its Python value
   * - ``C ⊑ B ⊓ ∃p.D ⊓ …`` (``intersectionOf`` of any number of classes
       and restrictions, in any order)
     - ``C(x) → B(x)`` for each class, and the constraints of each
       restriction, each with its own ``aux``
   * - ``C ≡ E`` (``equivalentClass``), E a named class
     - ``C(x) → E(x)``, ``E(x) → C(x)``
   * - ``C ≡ E``, E an ELI expression (below)
     - the constraints of ``C ⊑ E``, and ``body(E)(x) → C(x)``, as
       ``B(x) ∧ p(x, y) ∧ D(y) → C(x)`` for ``E = B ⊓ ∃p.D``
   * - ``E ⊑ C``, E an ELI expression (a blank node)
     - ``body(E)(x) → C(x)``
   * - annotation ``C p v``, an annotation property of OWL 2 (as
       ``rdfs:label``) or a property outside rdf, rdfs and owl that is not
       declared an object or datatype property
     - ``C(x) → p(x, v)``; ``rdfs:domain`` and ``rdfs:range`` of an
       annotation property give no constraint
   * - ``p rdfs:subPropertyOf q``
     - ``p(x, y) → q(x, y)``
   * - ``p owl:equivalentProperty q``
     - ``p(x, y) → q(x, y)``, ``q(x, y) → p(x, y)``
   * - ``p owl:inverseOf q``
     - ``p(x, y) → q(y, x)``, ``q(y, x) → p(x, y)``
   * - ``p rdfs:domain D``
     - ``p(x, y) → D(x)``
   * - ``p rdfs:range D``
     - ``p(x, y) → D(y)``
   * - ``p a owl:SymmetricProperty``
     - ``p(x, y) → p(y, x)``
   * - ``p a owl:TransitiveProperty``
     - ``p(x, y) ∧ p(y, z) → p(x, z)``
   * - ``q owl:propertyChainAxiom (p1 … pn)``
     - ``p1(x, y1) ∧ … ∧ pn(y(n-1), z) → q(x, z)``; ``q ⊑ p1`` for
       ``n = 1``
   * - ``C owl:disjointWith D``, ``C ⊑ ¬D`` (``complementOf``), each
       pair of an ``owl:AllDisjointClasses``
     - ``C(x) ∧ D(x) → ⊥``, read for :ref:`ontologies-open-negation`
       only
   * - ``p owl:propertyDisjointWith q``, each pair of an
       ``owl:AllDisjointProperties``
     - ``p(x, y) ∧ q(x, y) → ⊥``, likewise

An *ELI class expression* is a named class, an ``intersectionOf`` of ELI
expressions, ``∃p.E`` or ``∃p.{v}`` (after DaRLing, arXiv:2008.02232); its
``body(E)(x)`` is the atoms that hold of its instances, as ``Person(x) ∧
hasChild(x, y) ∧ Person(y)`` for ``Person ⊓ ∃hasChild.Person``.

A triple ``C p v`` of a class with ``p`` declared an object or datatype
property (or one of a type that makes it so, as ``owl:FunctionalProperty``)
is an assertion on the individual ``C`` (punning), not on the
instances of ``C``: it gives a fact about ``C`` (``neurolang:p('C', 'v')``,
or with ``individuals=True`` ``p('<IRI of C>', '<IRI of v>')``), and no
constraint.  With ``names="local"`` or ``"label"``, the classes and
properties of the files, or of an ontology loaded before, with the same local
name are named by their full IRI, with a warning.  An IRI keeps the name an
earlier load gave it, also if the later load has another ``names``: after a load
with ``names="prefixed"``, ``ex:Professor`` is still ``ex:Professor``.
In a program, the full IRI and the name with the prefix of the files stand for
that name, whatever ``names`` is, unless the program has a predicate of their
own: ``<http://ex.org/Professor>(x)``, ``ex:Professor(x)`` and
``rdf:type(x, 'ex:Professor')`` are read as ``Professor(x)``, and a relation
``rdf:type`` added from Python has the types, by any of its names.  The local name
and
the name by label are read only with their own ``names``, as two IRIs can have
the same.
The name of a class is never an instance of it: the facts of the connector
symbol ``connector('C', 'label')`` are the labels of the classes, and the
rule ``C(x) :- connector(x, 'label'), ¬neurolang:class_label(x, 'label')``
excludes the classes of that label, in any load.  An entity of your own
whose identifier is the name of a class of that label is excluded as well.

Furthermore, the structure of the TBox is kept as facts on class names,
``neurolang:subClassOf('C', 'D')`` and ``neurolang:label('C', 'v')``, so a
query can walk the hierarchy itself; so is every other triple of a class
whose property is of rdf, rdfs or owl (``neurolang:disjointWith('C', 'D')``),
which gives no constraint on the instances of ``C``.  ``unionOf``,
``complementOf`` of a class expression, disjointness of a class expression,
enumerated classes, ``owl:hasKey`` and cardinality restrictions are read
with a warning and dropped, as is ``E ⊑ C`` of ``C ≡ E`` with ``E`` not
ELI, as is a subclass axiom whose left side is not ELI or whose two sides
are class expressions, as is a property axiom on a class expression, such
as the range ``A ⊔ B`` or the anonymous inverse ``[ owl:inverseOf p ]``.
The filler of a restriction is a named class or an
``intersectionOf`` (one constraint per named member); a ``unionOf`` filler is
read as no class.  A datatype range, as ``xsd:integer``, gives no
constraint, and a datatype filler of ``someValuesFrom`` is read, with a
warning, as no filler (``C ⊑ ∃d`` for ``C ⊑ ∃d.xsd:integer``), and
functional and reflexive properties are not read; a property chain with an
anonymous property is dropped with a warning.  Equal individuals,
``owl:sameAs``, are not applied, with a warning: with ``individuals=True``
the triples stay a relation to join with, in the one direction of the files.
Dropping
an axiom removes answers, never adds one.  Hence the constraints NeuroLang
uses are a subset of the ontology's, and every answer is entailed by the
ontology.

.. _ontologies-certain-answers:

Open world and certain answers
------------------------------

A relation of a Datalog program is closed: what is not derived is false.
An ontology is read under the open-world assumption: the facts are a part of
the world, and the constraints say what else the world must contain.  The
answers a query owes are its *certain answers*, the tuples of named values
true in every world that contains the facts and satisfies the constraints.
A predicate of the ontology's signature of which no tuple is entailed, as
one only in the bodies of constraints and without facts or rules, has the
empty relation as its certain answers.

The *chase* computes them [Fagin2005]_.  It applies each constraint whose
body holds and whose head does not, and stands an unnamed value, a labelled
null, for each ``∃y``.  Its result, the universal model, maps into every
world of the ontology.  Hence a query's certain answers are its answers on
the universal model with no unnamed value [Cali2013]_.

On (I), the chase adds ``aux('Juan', n1)``, ``headOf('Juan', n1)``,
``Dept(n1)`` and ``Unit(n1)``, with ``n1`` unnamed, and ``Unit('Physics')``.
The query

.. code-block:: neurolang

   ans(x) :- headOf(x, y), Unit(y)

has the certain answers ``Ana`` and ``Juan``; ``ans(x, y) :- headOf(x, y),
Unit(y)`` has only ``('Ana', 'Physics')``, as Juan's department has no name.
A constraint ``C ⊑ ∃p.C`` makes the chase infinite, so it is not run as such.
NeuroLang runs the part of it that ends, and rewrites the query for the
rest.

.. _ontologies-two-mechanisms:

Two mechanisms
--------------

A constraint is *full* if every variable of its head is in its body; it is
*existential* otherwise.  Subclass, ``allValuesFrom``, ``hasValue``,
annotation, property, property chain, ELI rules and ``aux(x, y) → p(x, y)``
constraints are full;
``C(x) → ∃y aux(x, y)`` is existential.

**The chase of full constraints.**  A full constraint is a Datalog rule:
``Dept(x) → Unit(x)`` is ``Unit(x) :- Dept(x)``.  Its chase creates no value
and ends, and its result is the least model of the rules.  NeuroLang adds to
the program of a query the full constraints its predicates depend on, among
those whose body can hold from the predicates with facts or rules.  A
predicate with facts that such a rule derives is replaced, in the rules of
the query, by a copy holding its facts and what the rules derive, as Datalog
does not let a rule derive into a relation of facts.

**The rewriting of existential constraints.**  XRewrite [Gottlob2011]_
[Gottlob2014]_ replaces a query atom by the body of a constraint whose head
unifies with it.  An existential constraint applies only if the variable in
its ``∃`` position is a variable of the query that occurs nowhere else than
in the positions of the same existential, as ``y`` of ``t(x, y, y)`` for
``d(x) → t(x, z, z)``, and is not in the head.  Each atom is tested alone:
``r(v, 8)`` in ``r(x, y), r(v, 8)`` does not prevent the step on the other
one, except with a constraint whose rewritings never end.  A *factorisation*
step first unifies atoms that share that variable.  A step whose query is
contained in one found before, and so is left out, goes on with the same
constraint, without which answers can be lost [Konig2013]_: ``a(x) → m(x)``
rewrites one atom of ``m(x), m(u)``, then the other.  Each query ``p`` found
takes as many steps in a row as it has atoms of the predicate of the
constraint's head, which is enough.  Let ``q`` be left out, as ``p`` contains
it: a step on an atom of ``q`` that is the image of atoms of ``p`` gives a query
contained in that of a step on each of these, and a step on another atom of
``q`` gives one still contained in ``p``.  Hence these steps end also if the
body of the constraint has an atom of that predicate.  On (I), the rewriting of
the query is the union of eight rules, among which

.. code-block:: neurolang

   ans(x) :- headOf(x, y), Unit(y)
   ans(x) :- headOf(x, y), Dept(y)
   ans(x) :- aux(x, y), Dept(y)
   ans(x) :- aux(x, y), aux(z, y)
   ans(x) :- aux(x, y)
   ans(x) :- Dean(x)

``Unit(y)`` becomes ``Dept(y)``, then ``aux(z, y)`` by the
full constraint ``aux(z, y) → Dept(y)``; the two ``aux`` atoms are factorised
into ``aux(x, y)``, where ``y`` occurs once; finally, the existential
constraint rewrites ``aux(x, y)`` into ``Dean(x)``.  The rules over
``aux``, which has no values, are dropped before evaluation.

**Contained rewritings.**  A rewriting can contain one found before it, and a
factorisation is contained in the query it comes from.  If a homomorphism maps
the body of a rule ``p``, a negated atom or a comparison to the same one, to
atoms of the body of ``q``, and the head of ``p`` to that of ``q``, each row of
``q`` is one of ``p`` [Chandra1977]_, in every possible world too: without ``q``
no answer and no probability changes.  When a rule of the program reads a
probabilistic predicate, the rewritings that another rule contains are dropped,
and one of each group of equivalent ones is kept: the time of a probability can
grow fast with the rules of its event.  The rules of the program stay, so that
their errors are still raised.

**Dead rewritings.**  Some rewritings are dropped as soon as they appear,
with all those they would give.  Let ``P`` be a predicate without facts or
rules whose constraints are all existential in a position ``i``, as
``aux``, and ``P(…)`` an atom of a rewriting with the term ``t`` in position
``i``.  ``P(…)`` can only be rewritten once ``t`` is a variable that occurs
nowhere else.  A constant, a variable of the head and an occurrence in a
negated atom stay so in every rewriting.  A rewriting step on another atom
keeps ``t``, at the positions of the constraint's variable it unifies with,
since a full constraint has all its head's variables in its body and an
existential one applies to ``t`` in its existential position only if ``t``
occurs once.  Hence ``t`` leaves the other atoms only by becoming the term
in position ``i`` of an atom over ``P`` that is factorised with this one.
NeuroLang follows, for each occurrence of ``t``, the predicates and
positions the rewriting steps that keep it can move it to, a position of the
same existential in a constraint counting as position ``i``; if one
occurrence cannot reach position ``i`` of ``P``, every rewriting of the
query has an atom over ``P``, which has no values, and none is evaluated.
On (III) these are the rewritings ``aux_i(s, c), aux_j(z, c)`` of
``measures(s, c), CAO_00587(c)`` with ``i ≠ j``: ``c`` is shared, in the
existential position of both, and neither atom can become the other.  The
rewritings evaluated are the same with and without this step.

The test needs only the atoms a step adds, so it is made before the step
builds its query.  NeuroLang puts the terms of the rewritten atom in place
of the variables of the constraint's head in its body, gives the body's
other variables names no query has, and tests the query that results.  It
is the query the step would build, up to the names renaming gives those
variables, and the test looks only at which terms are equal, constant or
in the head.  A step whose query is dead is not built.  When the head of
the constraint has a constant or a repeated variable, its unifier binds
terms of the query: that step is built and tested as before.  The
rewritings are the same, their variable names included.

A step into a position with no values is also left for later.  When a step
moves the term ``t`` of an atom into position ``i`` of an atom over ``P``,
each other occurrence of ``t`` must, in every rewriting that is evaluated,
reach that position and be factorised with it.  Steps on distinct atoms
commute: a step depends on the rest of the query only through the terms
it shares and those of the head, and it keeps every term it shares, so a
step left for later changes neither for the others.  NeuroLang therefore
takes the step only once each other occurrence of ``t`` is one step from
position ``i`` of ``P``, by the constraints deriving its atom's predicate.
The step is then the last, in some order, of every rewriting with values
it leads to, and the rewritings evaluated are the same; those left out
have an atom over ``P``, which has no values.  On (III), rewriting
``measures(s, c)`` of ``measures(s, c), CAO_00587(c)`` into ``aux_i(s,
c)`` waits until ``CAO_00587(c)`` is rewritten into an atom one step from
``aux_i``; on (IV), ``ans(s) :- inhibition_study(s)`` takes 3.8 s instead
of 31.9 s.

The rules of the program that define a predicate in the body of a
constraint are solved with the query, even when the query names only what
the constraint derives: the code a query needs is followed through the
constraints.  With ``Dean(x) :- professor(x), chairs(x)`` in place of the
facts of ``Dean``, ``ans(x) :- headOf(x, y)`` is rewritten into ``ans(x)
:- Dean(x)``, and the rule of ``Dean`` is part of the program that answers
it.

**The split.**  Full constraints are in the rewriting too: (I) needs
``Dept ⊑ Unit`` applied to Juan's unnamed department, which the chase never
creates.  However, they rewrite only an atom with a variable out of the
rule's head, the only kind of atom that can stand for an unnamed value.  An
atom whose variables are all in the head, as ``Dean(x)`` above, stands for
named values only, on which the chase has already applied every full
constraint.  In the same way, a full constraint rewrites nothing if none of
the predicates of its body can hold of an unnamed value: none is in the head
of a constraint with an existential variable, or depends on one that is.
The rewritings left are evaluated, with the chased rules, by
NeuroLang's Datalog engine.  Hence each full constraint reaches the named
values through the chase, and the unnamed ones only through the atoms that
can stand for them.

Two kinds of full constraints depart from this rule.  Firstly, a constraint
whose body is one atom with a variable out of its head, as the domain
``p(x, y) → D(x)``, derives a fact on named values from an atom with an
unnamed one.  On (I), with ``headOf rdfs:domain Manager``,
``Manager('Juan')`` holds through Juan's unnamed department, which the chase
never creates.  NeuroLang rewrites such a constraint as the rule
``Manager(x) :- headOf(x, y)``, whose atom ``headOf(x, y)`` has a variable
out of the head, and adds its rewritings, among which ``Manager(x) :-
Dean(x)``, to the chased rules.  Hence ``Manager('Juan')`` is a named fact
of the chase, and every full constraint applies to it.  Secondly,
a constraint whose body has several atoms, one of its head's predicate with
a variable out of the head, is applied by the chase only, as transitivity,
``p(x, y) ∧ p(y, z) → p(x, z)``, or ``A(x) ∧ p(x, y) → A(y)`` of (II).  A
rewriting step with it renews such an atom: with transitivity it replaces
``p(x, y)`` by ``p(x, w) ∧ p(w, y)``, whose two atoms it rewrites again,
without end.  With a body of one atom, as ``p(x, y) → ∃z p(y, z)``, a step
replaces an atom by one, so that the queries, up to the names of their
variables, are finitely many: these constraints are linear, for which
XRewrite ends [Gottlob2014]_.

A constraint written with ``-:`` whose body has several atoms and a variable
out of the head, ``φ(x, y) → c(x)``, is split as ``b(x) → c(x)``, with ``b``
a new predicate, which both derives: the rule ``b(x) :- φ(x, y)`` for the
named ``x``, whose ``y`` may be unnamed, and the constraint ``φ(x, y) →
b(x)`` for the unnamed ones.  The two say the same as the constraint, so the
certain answers are those of the program as it is written.

Where an atom of ``φ`` with a variable out of the head depends on ``b`` in
turn, as ``c(y)`` in ``p(x, y) ∧ c(y) → c(x)``, the steps with ``φ(x, y) →
b(x)`` renew that atom without end, as above; there the constraint is left to
the chase, which has the rule, and an answer that needs an unnamed ``y`` can be
missed.  Only the variables of the atoms of ``φ`` can be unnamed: with a
negation, a comparison or an existential in ``φ`` the constraint is applied to
the named values alone.

Why split
---------

A union of conjunctive queries is a first-order query.  Hence a finite
rewriting exists only if the certain answers are first-order definable, and
XRewrite ends only when one exists.  Linear and sticky constraints
[Cali2012]_ [Cali2012b]_, among which the DL-Lite family behind OWL 2 QL
[Calvanese2007]_, have that property.  ``allValuesFrom`` does not.  On (II),
``A(ai)`` holds exactly when ``ai`` is reachable from an ``A`` through ``p``.
Reachability is not first-order definable, so no union of conjunctive
queries gives the certain answers of ``ans(x) :- A(x)``; XRewrite produces
``A(x)``, ``A(z) ∧ p(z, x)``, ``A(z) ∧ p(z, w) ∧ p(w, x)``, … without end.
The chase computes it as the transitive closure it is.

Moreover, where the rewriting is finite it can be exponential in the
query: each atom is replaced by any of the classes below its own, and the
alternatives multiply across atoms [Calvanese2007]_.

(III) shows both effects.  The query ``ans(x) :- ro:has_part(x, y)`` is
rewritten with the constraints whose body can hold: none without an
instance, so it runs in 0.7 s.  One instance of ``CAO_01600`` makes 8,566 of
the 10,405 constraints hold.  Rewriting with all of them, as NeuroLang did
before the split, did not end within 120 s.  With the split, the full
constraints run in the chase, the rewriting holds 333 conjunctive queries,
built in 0.8 s, and the query returns the instance in 1.7 s.  rdflib gives
the same answer: a superclass of ``CAO_01600`` has a ``someValuesFrom``
restriction on ``ro:has_part``.

.. list-table:: Time of a query, with one instance of ``CAO_01600``
   :header-rows: 1
   :widths: 70 15 15

   * - query
     - before
     - after
   * - ``ans(x) :- ro:has_part(x, y)``
     - > 120 s
     - 1.7 s
   * - ``ans(x) :- ro:part_of(x, y)``
     - > 120 s
     - 2.3 s
   * - ``ans(x, y) :- ro:part_of(x, y)``
     - 3.0–4.5 s
     - 1.3 s
   * - ``ans(n) :- AGGREGATE[](skos:Concept(c) @ count(c)) = n``
     - > 120 s
     - 1.8 s
   * - ``ans(t) :- cogat_term(c, 'language comprehension'),
       ro:has_part(c, x), cogat_term(x, t)``
     - 13–19 s
     - 2.4 s

The machine ran other work during every run, and times vary by up to a
factor of 2 between runs: "before" gives the range of two runs, "after" the
faster of two, the slower one under 4.3 s for each query.  Without the
instance, the five queries keep their answers and their times, under 2 s.
The chase takes the recursion and the hierarchy; the rewriting is left with
the values the existential constraints create.

.. _ontologies-complete:

When the answers are complete
-----------------------------

The answers are always sound: a chased rule and a rewriting step each derive
only what the ontology entails, and dropping a step, or cutting the rewriting
(below), only loses answers.
They are the certain answers under three assumptions.

Firstly, the constraints are Horn: one atom in each head, no disjunction.
With ``unionOf`` on the right of a subclass axiom, query answering is
coNP-hard in the data [Calvanese2013]_, and, unless PTime = coNP, no
Datalog program computes it.
NeuroLang drops these axioms, so its answers are then incomplete.

Secondly, no full constraint with two or more atoms in its body derives an
atom over named values only from an atom with an unnamed value.  A
constraint with one such atom is chased with its rewritings, as above.
Under this assumption the named facts of the universal model are those of
the chase of full constraints and of these rewritings.  A query atom that
the rewriting must replace then stands for an atom with an unnamed value,
so it has a variable out of the head: the rewritings left out are those
that only re-derive named facts, and XRewrite's completeness argument
[Gottlob2014]_ goes through with the remaining steps.  An
``intersectionOf``, once read as ``aux(x, y) → B(x)``, is now read as
``C(x) → B(x)``.  The constraints of the parser satisfy the assumption,
with three exceptions.  The first is an
``allValuesFrom`` on a property that leads from an unnamed value to a named
one: a property to which a ``hasValue`` restriction or an annotation gives
a constant, the inverse of a property in a ``someValuesFrom``, or a
symmetric one.  There, an unnamed ``x`` with ``C(x)`` and ``p(x, v)``
makes ``D(v)`` hold for the named ``v``, and NeuroLang does not find it.
On (I), with ``headedBy`` the inverse of ``headOf`` and ``Dept ⊑
∀headedBy.Boss``, Juan is a ``Boss``, and is not returned.  The second is
transitivity, which the rewriting never applies.  With a symmetric and
transitive ``headOf``, ``headOf('Juan', n1)`` and ``headOf(n1, 'Juan')``
give ``headOf('Juan', 'Juan')``, which NeuroLang does not find.  The third
is the rule of an ELI expression, as ``Adult(x) ∧ hasChild(x, y) ∧ Child(y)
→ Parent(x)``, a subclass axiom as ``∃S.T ⊑ U``, or of a property chain:
with ``Dean ≡ Adult ⊓ ∃hasChild.Child``, a Dean is a Parent through the
unnamed child it has, and is not returned.  Moreover,
a chain through unnamed values is lost too: with ``A ⊑ ∃p.B``, ``B ⊑
∃p.C`` and a transitive ``p``, ``ans(x) :- p(x, y), C(y)`` misses the
instances of ``A``.  In general, a transitive property makes a certain
answer a question of reachability, which no union of conjunctive queries
expresses, as (II) shows; OWL 2 QL, the profile designed for such
rewritings, has no transitive properties.  A full constraint whose body
has several atoms, one of its head's predicate with a variable out of the
head, as
``A ⊑ ∀p.A``, ``hasParent ∘ hasAncestor ⊑ hasAncestor`` or ``∃S.U ⊑ U``,
is only chased, on named values.  With ``A ⊑ ∀p.A`` and ``A ⊑ ∃p.B``,
``ans(x) :- p(x, y), B(y), A(y)`` misses the instances of A.

Finally, the rewriting ends.  It does on (I) and on (III), with 333
rewritings for ``ro:has_part`` and 615 for ``ro:part_of``.  The rewritings
of the domain and range constraints, computed once for the predicates with
values, are part of the program of every query: if one of them does not
end, no query does.  On random
ontologies of 4 classes whose full constraints are not recursive, the
answers of 1,080 random queries of 1 to 3 atoms match those of a chase with
unnamed values bounded at depth 6; 120 of them are the test
``test_certain_answers_on_random_horn_ontologies``.  With four checks
running at once, three of the 1,080 took between 5 and 11 s, and one more
than 5 minutes, alone: its two atoms over variables out of the head,
``C3(y)`` and ``C2(x)``, are rewritten independently and their
alternatives multiply.  The rewriting need not end at all when recursive
``allValuesFrom`` constraints apply to a variable out of the head, as
``C1 ⊑ ∀p.C2``, ``C2 ⊑ C1`` and ``C1 ⊑ ∃p.C3`` with the query
``ans(y) :- C3(z), p(z, y)``.  A rewriting is cut after ``[ONTOLOGIES]
max_rewritings`` queries (5000, 0 for no limit), with a warning, at every
query that reads a predicate the constraints derive, that the answers are
sound for queries without negation, aggregation or probabilities, but may be
incomplete: a count or a probability over a cut rewriting is not exact.  A
query that negates, under the closed world, a predicate that depends on a
cut rewriting raises an ``UnsupportedQueryError``.  With ``negation="open"`` the negations
are rewritten beforehand and stay sound.

The same multiplication sets the time on (III).  With one instance of the
contrast ``cogat:CAO_01210`` (N-back 2-back, which measures some working
memory), ``ans(s) :- cogat:measures(s, c)`` takes 7 s, and ``ans(s) :-
cogat:measures(s, c), cogat:CAO_00587(c)`` 60 s without the dropping of
dead rewritings: the 522 ``someValuesFrom`` restrictions on ``measures``
give as many ``aux_i(s, c)`` for the first atom, the subclasses of working
memory and the restrictions to them as many atoms for the second, and
XRewrite explores their 26,600 pairs.  Dropping the dead ones leaves 224 to
explore; testing each step for them before building it, as above, the
query takes 2.0 s, and ``ans(s) :- cogat:measures(s, c)`` 6.5 s.  A query
of three such atoms, ``ans(s) :- cogpo:has_contrast(s, x),
cogat:measures(x, c), cogat:CAO_00487(c)`` (the tasks with a contrast
that measures some response inhibition), did not end within 16 minutes
when its dead rewritings were built and then dropped, 146,000 of them in
its first 210 s; with the tests, (IV) asks it of the Stroop studies in
3.8 s.

Outside these assumptions the answers stay sound.  On 480 more random
queries, of up to 4 atoms, over ontologies with ``hasValue`` and, for half
of them, recursive full constraints, none returned an answer that is not
certain.  One missed an answer, through the ``hasValue`` exception above,
and 7, all over recursive constraints, did not end within 10 s.

The property axioms were checked the same way.  On 720 more random
queries, of 1 to 3 atoms, over the ontologies of the first check with 1 to
3 property axioms added, drawn from all seven kinds for half of the
queries and without transitivity for the others, the bounded chase was run
at depths 3 and 5, and the two agreed.  For 15 queries it did not end
within 30 s; of the 705 others, 699 got the certain answers and none an
answer that is not certain.  Three missed an answer, all through an
``allValuesFrom`` reached back from an unnamed value by a symmetric or
inverse property.  Three did not end within 10 s, all with an
``allValuesFrom`` on a property that an inverse or a domain and a
sub-property axiom also constrain.  The test
``test_certain_answers_with_property_axioms`` runs 48 more.

One more limit concerns rules.  XRewrite rewrites each rule of the program
on its own, so an unnamed value does not pass from one rule to another:
with ``heads(x, y) :- headOf(x, y)``, ``ans(x) :- heads(x, y)`` returns Ana
and not Juan, as ``y`` is in the head of ``heads``.  ``heads(x) :- headOf(x,
y)`` returns both.  These assumptions
delimit the guarantee: complete answers for Horn ontologies in which
``allValuesFrom`` reaches no named value from an unnamed one and no
existential value meets a transitive property, for queries whose rewriting
ends.

Negation and aggregation
------------------------

Negation and aggregation are evaluated on the relations NeuroLang derives:
the chase of the full constraints and the rewritten rules.  They are closed
world over those derived facts, not over the worlds of the ontology.  On
(I), with a relation ``person`` holding Juan, Ana and Eva,

.. code-block:: neurolang

   leads(x) :- headOf(x, y), Unit(y)
   ans(x) :- person(x), ~leads(x)

returns Eva: she is not known to lead a unit, which does not mean the
ontology excludes it.  ``~Unit(y)`` likewise holds of every value not
derived to be a unit.

An aggregate counts the named values of its argument, over the union of the
rewritings of its body.  ``ans(count(x)) :- headOf(x, y)`` gives 2, Ana and
Juan.  ``ans(x, count(y)) :- headOf(x, y)`` gives ``('Ana', 1)`` and no row
for Juan, whose department is unnamed: a count over an ontology predicate
is a lower bound on the count in any world of the ontology.

``sum(x)`` reads a value once per binding of the body, as in a rule.  The
rewritings hold the other variables of the body in their head, but the
steps treat them as variables out of it, so the same steps apply.  A
rewriting that a constant of a constraint enters has it in their place.  One
that an existential constraint made has no value for its variable, which is
then left out of all the rewritings: the bindings that differ by it only are
one.  ``max``, ``min`` and ``count`` ignore repeated values: their rewritings
hold the variables of the head only.

.. _ontologies-open-negation:

Open-world negation
~~~~~~~~~~~~~~~~~~~

An ontology loaded with ``--negation open`` (``negation="open"`` from
Python, ``negation: open`` in an engine's ``ontologies``) changes what
``~`` means for its classes and properties, those it declares and those
its axioms name, and for them only: ``~C(x)`` holds when the ontology and
the facts *entail* that ``x`` is not a ``C``, not when ``C(x)`` is merely
missing.  The default, ``closed``, keeps the negation as failure above, so
that existing programs do not change.  NeuroLang reads only the
disjointness axioms for this, those that entail a negative fact on a named
class.  For each axiom ``D ⊓ E ⊑ ⊥``,
NeuroLang rewrites the query ``q(x) :- D(x)`` with the constraints whose
body is one atom; each atom ``C(x)`` of a rewriting entails ``D(x)``, so
that ``E(x)`` and ``C(x)`` cannot hold together.  ``~C(x)`` is then the
disjunction of these atoms ``E(x)``, the classes disjoint with ``C``, with
one of its superclasses, or with the domain of a property that ``C``
makes its members have (``C ⊑ ∃p.B``), and likewise for a property
through its superproperties, inverses, domains and ranges.  Each ``E(x)``
is answered with the ontology as any atom, so the subclasses of ``E``
count.  Every answer is certain, if the ontology is consistent: a world of
the ontology in which ``x`` is an ``E`` cannot make it a ``C``.  An
inconsistent ontology entails everything, which NeuroLang does not check.  The answers are all the certain ones when
the constraints have a body of one atom, as in DL-Lite, and ``C`` is
satisfiable: if the facts make ``x`` no such ``E``, a world adds ``C(x)``
without contradiction.  An exclusion reached through a constraint whose
body has several atoms, as ``allValuesFrom`` (``C ⊑ ∀p.B``, with ``B``
disjoint with ``E`` and ``p(x, y) ∧ E(y)`` known) or a transitive
property, is not used, which loses answers, never adds one.  So is the
emptiness of an unsatisfiable class, as one disjoint with itself or with
``owl:Thing``: its negation holds of what the facts make its disjoint
classes, not of everything.

Written out, with :math:`\mathcal{T}` the constraints of the ontology: the
disjointness axiom is the negative inclusion :math:`D \sqcap E \sqsubseteq
\bot`, that is, :math:`D \sqsubseteq \neg E`, as in DL-Lite
[Calvanese2007]_ [Artale2009]_.  For a class :math:`C`, let
:math:`\mathrm{rew}_{\mathcal{T}}(D(x))` be the union of conjunctive queries
that XRewrite [Gottlob2014]_ makes of :math:`D(x)` (the atoms that entail it);
then

.. math::

   \neg C(x) \;\Leftarrow\; \bigvee_{D \sqcap E \sqsubseteq \bot \,\in\, \mathcal{T}}
   \bigl[\, C(x) \in \mathrm{rew}_{\mathcal{T}}(D(x)) \,\bigr]\; E(x)

with the symmetric reading of each axiom, and :math:`E(x)` answered with the
ontology as any atom.  The definition is written for classes: the
disjointness of properties is not covered by this equation.  The rewriting
makes it *sound*: each answer is a certain one, :math:`\neg C(x)` entailed
by the ontology and the facts; it is *complete* in the DL-Lite-like case
above, constraints with a body of one atom and :math:`C` satisfiable, and
not an equivalence with entailment in general (the exclusions reached
through a constraint of several atoms are lost).  This is a *strong*
(classical) negation of an atomic concept, as in the queries with negated
atoms, :math:`\mathrm{UCQ}^{\neg}`, rewritten under existential rules in
[MatosAlfonso2023]_.  It differs from the negation as failure ``~`` of the
default ``closed`` mode, where :math:`\mathord{\sim}C(x)` holds when
:math:`C(x)` is not derived: for a consistent ontology and facts,
:math:`\neg C(x)` implies :math:`\mathord{\sim}C(x)`, not the converse.
In ``open`` mode ``~C(x)`` of a rule, or of the body of a constraint, is
answered by this :math:`\neg C(x)`.

The rewriting is done before the program is stratified: a rule with
``~C(x)`` reads the disjoint atoms as any rule.  With one disjoint atom the
rule reads it in place of the negation; with several, its head reads an
auxiliary predicate with a rule for each, so that an aggregation, or a
probability, of the head is over their union.  With ``staff.ttl`` stating
``:Staff owl:disjointWith :Student``, ``:Professor rdfs:subClassOf
:Staff``, ``:Staff`` and ``:Student`` subclasses of ``:Person``, and the
individuals ``:ann a :Staff``, ``:bob a :Professor``, ``:cid a :Student``
and ``:dan a :Person``:

.. nl-repl::
    :norun:

    .ontology staff.ttl --individuals --negation open
    ans(x) :- Person(x), ~Student(x)

returns ``http://ex.org/ann`` and ``http://ex.org/bob``, those the facts
make Staff, and not ``http://ex.org/dan``, whom the facts say nothing of
and ``closed`` would return.  In the same body, the negation of a stored
relation, of a rule, even one reading the ontology, or of a class of an
ontology loaded ``closed`` stays negation as failure; the disjointness
axioms of every ontology loaded are read.  As any negation, every variable
of ``~C(x)`` must occur in a positive atom of the body.  It negates an
atom, of the arity of ``C``: the negation of a formula, such as
``~p(x, _)`` with its anonymous variable, is refused.

A class or property with no disjointness axiom on it, or on what it
entails, gives *no row*: in an open world nothing entails that ``x`` is
not a ``C``.  Most real ontologies state few disjointness axioms (the
Cognitive Atlas states none), so ``open`` mostly answers nothing; it is
meant for ontologies that state what their classes exclude.  For data
that list every member of a class, a closed world, keep ``closed``.

Ontologies and probabilities
----------------------------

The constraints apply to the rules of a program, probabilistic ones also.  On
(I), with the probabilistic fact ``funded`` holding Juan with probability 0.5
and Ana with 0.2,

.. code-block:: neurolang

   ans(x, PROB(x)) :- funded(x), headOf(x, y), Unit(y)

gives Juan 0.5 and Ana 0.2.  The ontology thus acts as certain knowledge: it
defines deterministic relations, and the probabilistic layer of
[Zanitti2023]_ reasons on top of them.

A constraint, of an ontology or written with ``-:``, only has deterministic
predicates: with probabilistic facts or a choice for one of them, or a rule
that depends on these, every query is refused.  The result of ``PROB`` is
deterministic.  Write a rule instead, ``c(x) :- p(x)`` for ``(p(x)) -: c(x)``,
or give the probabilistic facts another name than that of the class and join
both in the query, as above.

.. _ontologies-open-closed:

Open and closed worlds on the Cognitive Atlas
---------------------------------------------

Which studies used a task that, according to the Cognitive Atlas, measures
response inhibition?  And which form of response inhibition did each one
measure?

The data record particular facts, while an ontology records general ones.
The curators of the Cognitive Atlas state each general fact once and leave
the particulars out.  Read in an open world, these general facts answer
questions about particular studies; read in a closed world, they answer
none.

**Two readings.**  In the *closed world*, what is not recorded is false.  In
the *open world*, what is not recorded is unknown, and the ontology can
imply it.  The Atlas says that every Stroop task has an incongruent −
congruent contrast, that this contrast measures some response inhibition,
and that motor inhibition is a kind of response inhibition.  It names no
study, no contrast of a particular study and no particular instance of a
concept; nor does it decide which form of response inhibition the contrast
measures.  Under the closed world, the curators would have to enter every
study, its contrasts and what each measures before a query found anything.
Under the open world, what they left out stays unknown, and the general
facts still yield answers.

NeuroLang reads the predicates an ontology constrains in the open world.
It returns their *certain answers*, those true in every completion of the
data that agrees with the ontology (:ref:`ontologies-certain-answers`).
Each axiom is a *constraint*, an implication ``body → head`` kept apart
from the rules of the program (:ref:`ontologies-loading`).  A constraint
is *existential* when its head states that some value exists without
naming it; such a value is an *unnamed value*.  The constraints are applied
in two ways (:ref:`ontologies-two-mechanisms`): the *chase* adds, as rules
would, the facts that the constraints without existentials imply, and the
*rewriting* turns the query into a union of queries over the data that
also finds the answers holding through unnamed values.

(IV) *Experiments and studies in the Cognitive Atlas*.  The ``neurosynth``
engine holds 14,371 studies and loads the Atlas, ``cogat.v2.owl``, as in
(III).  The Atlas has no instance of any task: it is about tasks,
contrasts and concepts, not about experiments.  Our data say which task
each experiment used, by its name, and ``rdf:type`` links them: in RDF,
which OWL builds on, ``x rdf:type C`` means that ``x`` is an instance of
the class ``C``, and NeuroLang reads it so, for the types a rule states as
for those of a file (:ref:`ontologies-types`).

.. code-block:: neurolang

   % Our data: experiments we ran, and the task of each, by its name.
   our_experiment('e1', 'stroop task')
   our_experiment('e2', 'stop signal task')
   our_experiment('e3', 'go-no-go task')

   % Linked to the Cognitive Atlas: each is an instance of the task of that name.
   rdf:type(e, t) :- our_experiment(e, n), cogat_term(t, n)

   % Does each experiment have a contrast?
   ans(e) :- exists(x; cogpo:has_contrast(e, x))

   % ... one that measures response inhibition?
   ans(e) :- exists(x, c, k; cogpo:has_contrast(e, x), cogat:measures(x, c),
       rdf:type(c, k), cogat_term(k, 'response inhibition'))

   % Which contrast does each have?
   ans(e, x) :- cogpo:has_contrast(e, x)

No class is named by its identifier: the tasks and the concept are found
by their labels, through ``cogat_term``.  The questions rest on axioms of
the Atlas such as these, where ``A ⊑ B`` reads "every ``A`` is a ``B``"
and ``∃p.D`` "related by the property ``p`` to some ``D``":

.. list-table:: Axioms of the Atlas behind (IV)
   :header-rows: 1
   :widths: 50 50

   * - In plain English
     - Formally
   * - Every Stroop task has an incongruent − congruent contrast.
     - ``cogat:CAO_00872 ⊑ ∃cogpo:has_contrast.cogat:CAO_01515``
   * - Every incongruent − congruent contrast of the Stroop task measures
       some response inhibition.
     - ``cogat:CAO_01515 ⊑ ∃cogat:measures.cogat:CAO_00487``
   * - Motor inhibition is a kind of response inhibition.
     - ``cogat:CAO_00407 ⊑ cogat:CAO_00487``

``cogat:CAO_00872`` is the Stroop task, ``cogat:CAO_01515`` its contrast
``Stroop_task-incongruent_minus_congruent``, ``cogat:CAO_00487`` response
inhibition and ``cogat:CAO_00407`` motor inhibition; ``cogat:`` is the
namespace ``http://www.cognitiveatlas.org/ontology/cogat.owl#``, and
``cogpo:`` that of the Cognitive Paradigm Ontology, from which the Atlas
takes ``has_contrast``.  The go/no-go task (``cogat:CAO_00827``) has a
contrast that measures some response inhibition too.  The stop signal
task (``cogat:CAO_00871``) has six contrasts, and none has a ``measures``
axiom.  Every identifier, axiom and count on the Atlas in this section was
checked with rdflib on the engine's copy of the file.

The closed world is computed on the same engine with the constraints
removed and ``cogpo:has_contrast`` and ``cogat:measures`` as empty
relations: the plain Datalog reading of the same program.  The results
were computed on 16 November 2026 with NeuroLang ``92e797c4``, master
with the one-step test of the rewriting (:ref:`ontologies-two-mechanisms`),
one query at a time, each stopped after 120 s: the queries of the tables
and the open-world map in one process, the others, on the data and the
Atlas's triples alone, in another.  Each time includes the compilation of
the query.

.. list-table:: Our experiments, in the closed and the open world
   :header-rows: 1
   :widths: 34 22 22 22

   * - Question
     - Closed world
     - Open world
     - Why
   * - Which task is each? ``rdf:type(e, t)``
     - e1 Stroop, e2 stop signal, e3 go/no-go; 0.6 s
     - the same, and ``COGPO_00049``, the class above the three; 8.1 s
     - our data, and every one of these tasks is a behavioural one
   * - Has a contrast?
     - none; 0.4 s
     - e1, e2, e3; 3.0 s
     - every one of these tasks has some contrast
   * - … one that measures response inhibition?
     - none; 0.8 s
     - e1, e3; 3.9 s
     - the Stroop and go/no-go contrasts measure some response inhibition
   * - Which contrast?
     - none; 0.3 s
     - none; 2.2 s
     - the Atlas says that one exists, not which

Nobody recorded a contrast for these experiments, so the closed world
answers none.  The open world answers from what the Atlas says of every
task of each kind.  It does not give e2 for response inhibition: the
Atlas never says what the stop signal contrasts measure, and the open
world completes what the curators stated, never what they left out.  Nor
does it say which contrast: it adds answers, never values.  The answers
are as complete as the ontology.

**Which studies measure response inhibition?**  The studies of Neurosynth
are linked the same way, through the Stroop task, by the term of its name,
and the condition is kept in a rule of its own:

.. code-block:: neurolang

   rdf:type(s, t) :- mentions(s, 'stroop task'), cogat_term(t, 'stroop task')
   inhibition_study(s) :- exists(x, c, k; cogpo:has_contrast(s, x),
       cogat:measures(x, c), rdf:type(c, k), cogat_term(k, 'response inhibition'))
   ans(s) :- inhibition_study(s)

.. list-table:: The Stroop studies of Neurosynth
   :header-rows: 1
   :widths: 40 20 20 20

   * - Query, after the rule of ``rdf:type``
     - Closed world
     - Open world
     - Why
   * - ``ans(s) :- exists(x; cogpo:has_contrast(s, x))``
     - none; 0.3 s
     - 139 studies; 8.7 s
     - every Stroop task has some contrast
   * - … ``rdf:type(x, k), cogat_term(k, 'stroop_task-incongruent_minus_congruent')``
     - none; 0.8 s
     - 139 studies; 3.2 s
     - that contrast is an incongruent − congruent one
   * - ``ans(s) :- inhibition_study(s)``
     - none; 1.0 s
     - 139 studies; 3.8 s
     - and it measures some response inhibition
   * - ``ans(s, c)``, the response inhibition each measured
     - none; 0.8 s
     - none; 3.0 s
     - it is an unnamed value

The curators stated one axiom; they did not enter 139 contrasts.  The same
139 studies mention the Stroop task, ``mentions(s, 'stroop task')``, in
1.6 s.  The question, however, is about a concept, and the
ontology decides which tasks count: a curator who gives another task a
contrast that measures response inhibition changes the answer without
changing the query.  Of the tasks of the Atlas with a contrast that
measures response inhibition, only ``'stroop task'`` is a term of
Neurosynth; the vocabulary of the ``neurostore`` engine has five of them.

**Five tasks on NeuroStore.**  On the ``neurostore`` engine, one rule types
the studies that mention any of the five, each by the name the Atlas gives
its task, and the question is the same:

.. code-block:: neurolang

   % each task: its name in the Atlas, and its term in NeuroStore
   task_term('stroop task', 'stroop task')
   task_term('color-word stroop task', 'color word stroop')
   task_term('simon task', 'simon task')
   task_term('go-no-go task', 'nogo task')
   task_term('choice reaction time task', 'choice reaction time')
   rdf:type(s, t) :- task_term(n, m), mentions(s, m), cogat_term(t, n)
   inhibition_study(s) :- exists(x, c, k; cogpo:has_contrast(s, x),
       cogat:measures(x, c), rdf:type(c, k), cogat_term(k, 'response inhibition'))
   ans(s) :- inhibition_study(s)

The names are those of ``cogat:CAO_00872`` (Stroop task),
``cogat:CAO_00707`` (colour-word Stroop task), ``cogat:CAO_00864`` (Simon
task), ``cogat:CAO_00827`` (go/no-go task) and ``cogat:CAO_00810`` (choice
reaction time task); each has, in the Atlas, a contrast that measures
response inhibition.

.. list-table:: NeuroStore: one question on a concept against the mentions of each task
   :header-rows: 1
   :widths: 50 25 25

   * - Query
     - Studies
     - Time
   * - ``mentions(s, 'stroop task')``
     - 444
     - 5.1 s
   * - ``mentions(s, 'color word stroop')``
     - 57
     - 5.1 s
   * - ``mentions(s, 'simon task')``
     - 62
     - 4.8 s
   * - ``mentions(s, 'nogo task')``
     - 196
     - 5.0 s
   * - ``mentions(s, 'choice reaction time')``
     - 41
     - 4.9 s
   * - the union of the five, ``task_term(n, m), mentions(s, m)``
     - 742
     - 4.8 s
   * - open world, ``ans(s) :- inhibition_study(s)``
     - 742
     - 29.5 s

The open-world query returns, as a set, the union of the five mentions:
298 studies more than ``'stroop task'`` alone.  Nothing in the question
names a task; the Atlas chose the five.  Its time includes the
preparation of the constraints, as it was the first query on the ontology
of its session; asked again, it takes 22.2 s.  These results were
computed on 16 November 2026 with NeuroLang ``92e797c4``, one query at a
time, in one process.

**The Atlas, twice.**  Once loaded, the Atlas is in the engine in two
forms.  Its axioms are constraints over one predicate per class and per
property (:ref:`ontologies-loading`): the open world above.  Its triples
are also facts on the names of its classes: ``rdfs:subClassOf``,
``owl:onProperty``, ``owl:someValuesFrom`` and ``rdfs:label`` relate a
class to its restrictions and to its label, and the engine's
``cogat_measures``, ``cogat_subclass_of`` and ``cogat_term`` join them.
Read as facts, the axioms say which tasks have a contrast that measures
response inhibition, or one of its subclasses:

.. code-block:: neurolang

   has_contrast_class(t, k) :- rdfs:subClassOf(t, r), owl:onProperty(r, <http://www.cogpo.org/ontologies/working/CogPOver2011.owl#has_contrast>), owl:someValuesFrom(r, k)
   inhibition(c) :- cogat_term(c, 'response inhibition')
   inhibition(c) :- cogat_subclass_of(c, d), cogat_term(d, 'response inhibition')
   inhibition_task(t, c) :- has_contrast_class(t, k), cogat_measures(k, c), inhibition(c)
   ans(t, n, m) :- inhibition_task(t, c), cogat_term(t, n), cogat_term(c, m)

It returns 7 tasks in 4.4 s: the colour-word Stroop, the
conditional stop signal, the choice reaction time, the go/no-go, the
Simon and the Stroop tasks, and the Hayling sentence completion test, each
with response inhibition.  With the same first four rules, ``ans(s, n) :-
inhibition_task(t, c), cogat_term(t, n), mentions(s, n)`` returns the 139
studies in 5.1 s.  This
reading needs no instance, but it finds only what the axioms say of the
classes as written: it reaches a study through the name of its task, and
never through a contrast of the study itself.

**Where in the brain?**  The open-world condition of a probabilistic query:

.. code-block:: neurolang

   rdf:type(s, t) :- mentions(s, 'stroop task'), cogat_term(t, 'stroop task')
   inhibition_study(s) :- exists(x, c, k; cogpo:has_contrast(s, x),
       cogat:measures(x, c), rdf:type(c, k), cogat_term(k, 'response inhibition'))
   p_active_given_inhibition(i, j, k, PROB) :- (activated(i, j, k, s) & selected_study(s)) // (inhibition_study(s) & selected_study(s))
   ans(i, j, k, p) :- p_active_given_inhibition(i, j, k, p)

Here ``p`` is the probability that a study, among those that measure
response inhibition, reports a peak within 6 mm of the voxel
``(i, j, k)``.  In the closed world the condition holds of no study, and
the query returns none, in 1.6 s.  In the open world it returns
1,296,985 voxels with ``p > 0`` in 19.0 s, with the highest ``p`` 0.180:
the map conditioned on the 139 Stroop studies, as
``p_active_given_stroop(i, j, k, PROB) :- (activated(i, j, k, s) &
selected_study(s)) // (mentions(s, 'stroop task') & selected_study(s))``
gives in 12.9 s.  The highest ``p`` of that map in each region of the
Destrieux atlas, with the MNI coordinates of the voxel that reaches it,
are:

.. list-table:: The six Destrieux regions with the highest ``p``
   :header-rows: 1

   * - Destrieux region
     - MNI (mm)
     - ``p``
   * - L S precentral inf part
     - (−43, 5, 31)
     - 0.180
   * - L G front sup
     - (−4, 11, 49)
     - 0.173
   * - L S front inf
     - (−42, 20, 28)
     - 0.151
   * - R G front sup
     - (3, 19, 43)
     - 0.151
   * - R G and S cingul Mid Ant
     - (5, 22, 37)
     - 0.151
   * - L G and S cingul Mid Ant
     - (−6, 12, 48)
     - 0.137

The highest, 0.180, is 25 of the 139 studies.

**What the curators did not state.**  The studies that mention the stop
signal, linked to its task, ``rdf:type(s, t) :- mentions(s, 'stop
signal'), cogat_term(t, 'stop signal task')``: 99 of them mention it, in
1.5 s, and none is an ``inhibition_study(s)``, in 3.0 s.
No constraint gives a contrast of the stop signal task a ``measures``, so
every rewriting through ``cogat:measures`` is dead, and the rewriting drops
it before building it (:ref:`ontologies-complete`).

.. _ontologies-types:

Types
~~~~~

``rdf:type(x, C)`` makes ``x`` an instance of ``C``, whether a file states
it, ``ex:our_experiment a cogat:CAO_00872``, or a rule of the program,
``rdf:type(e, t) :- our_experiment(e, n), cogat_term(t, n)``, or a relation
``rdf:type`` added from Python, also for an ontology loaded without
``individuals=True``.  ``C`` is a class that the files declare, or only name in
an axiom, as ``:Dept rdfs:subClassOf :C``.  The facts
of ``rdf:type`` the files state are kept in a relation of their own, which
a rule of ``rdf:type`` reads, so that the rules of a program can add
types; so are those of a relation added from Python after them.
At each query, NeuroLang finds the classes of which ``rdf:type``
gives an instance and makes their instances, ``C(x)``, from the data that
type them; the other classes keep no instance, and the rewriting drops the
rewritings over them (:ref:`ontologies-complete`).  The types of a program
must come from its data: a rule of ``rdf:type`` that depends on a
predicate the ontology constrains is refused, as its types would depend on
the instances they make.

In a question, ``rdf:type(c, k)``, with ``k`` fixed by atoms without ``c``
and with no other variable, as ``cogat_term(k, 'response inhibition')``,
is the atom of the class they name, ``cogat:CAO_00487(c)``, which the
constraints apply to an unnamed ``c`` too, and so is ``rdf:type(c, C)``
with the IRI of the class.  NeuroLang finds the class before rewriting, in
the queries and the rules of the program, wherever the atom and those that
fix ``k`` stand side by side: within ``exists``, ``|``, ``~`` and brackets
too.  A label of several classes gives a case for each, and a label of none
gives no answer.  With ``k`` fixed, the instances of the class include those
of its subclasses.

Beside ``rdf:type(x, k)``, ``rdfs:label(k, l)`` of the same ``k`` reads the labels
of the classes in the files, and those that rules of ``rdfs:label`` add, also of
an ontology loaded without ``individuals=True``, whose ``rdfs:label`` is else that
of the instances, or live: the endpoint is then asked for the instances of the
class alone.  The two atoms are in the same part of the rule: both in the body,
or both in the same ``exists`` or ``PROB[...]``.  A label read in another rule,
``named(k) :- rdfs:label(k, 'dean')``, needs ``individuals=True``.

``rdf:type(e, t)`` with ``t`` free gives the types stated, those of the files and
of the rules, and the named classes above them, for an ontology loaded with
``individuals=True``.  ``rdfs:subClassOf(a, c)`` and ``rdfs:subPropertyOf(p, q)``
are transitive, as RDF says (`RDF 1.1 Semantics
<https://www.w3.org/TR/rdf11-mt/#rdfs-interpretations>`_, *rdfs5*, *rdfs9* and
*rdfs11*): they give the pairs of the files and those that they imply, computed
once, when the files are loaded.  They are SPARQL's ``rdfs:subClassOf+``
(`SPARQL 1.1, section 9 <https://www.w3.org/TR/sparql11-query/#propertypaths>`_):

- A class is not listed above itself, unless the files have a cycle, ``a ⊑ b``
  and ``b ⊑ a``.  W3C's relation is reflexive, SPARQL's ``*``, which is
  ``(rdfs:subClassOf(a, c) | (c == a))`` for an ``a`` that another atom gives.
- ``owl:Thing``, which is above each class, is listed only where the files state
  it.

``rdf:type(x, owl:Thing)``, with the IRI of ``owl:Thing``, and ``owl:Thing(x)``
give the individuals with a type: an instance of a named class, in the files or
by a rule of ``rdf:type``, or an ``owl:NamedIndividual``.  In OWL every
individual is a thing; those with no type of their own, as a ``b`` known only
from ``p(a, b)``, or an instance that only a constraint gives to a class, are not
listed.

The class nearest to an individual is the one with no other below it::

   ans(e, t) :- rdf:type(e, t),
       ~exists(s; rdf:type(e, s), rdfs:subClassOf(s, t))

``neurolang:subClassOf('C', 'D')``, on the names of the classes, has only the
pairs of the files.

Writing such queries
~~~~~~~~~~~~~~~~~~~~

Keep a chain through unnamed values inside one rule.  The rewriting treats
each rule on its own (:ref:`ontologies-complete`), so
``inhibition_study(s)`` holds the whole chain and projects it onto ``s``; a
rule with ``x`` or ``c`` in its head loses the answers reached through the
unnamed contrast.  Type the instances with a deterministic rule, as with
``mentions`` above, and bring ``PROB`` in afterwards, as the brain map
does.

In short, the open world lets the curators of an ontology be
non-exhaustive.  On (IV), one axiom stated once gave our experiments and
139 studies a contrast that no one entered; on NeuroStore, the same
question over five tasks returned 742 studies.  Only what was never stated
stayed out of reach.

What would confirm and what limits this
---------------------------------------

The completeness claim rests on an argument and on 2,265 random queries,
not on a mechanised proof.  The W3C OWL test cases [OWLTest2004]_ check
the reading of OWL itself: of the 84 tests of the approved and proposed
archives, the 10 entailment and non-entailment tests whose premises are in
the fragment NeuroLang reads and whose conclusion is a set of facts on
individuals (on ``allValuesFrom``, ``someValuesFrom``, ``inverseOf``,
``SymmetricProperty``, ``TransitiveProperty``, an unread ``owl:imports``,
and ``disjointWith``, whose ``owl:differentFrom`` conclusion is checked
with the open-world negation) pass, as ``test_w3c_owl_tests.py``.  The 74
others are skipped, each with its reason in
``frontend/tests/w3c_owl_tests/skipped.tsv``: 13 consistency and
inconsistency tests (NeuroLang does not check consistency), 7 on
``owl:imports``, 5 not about an OWL feature, 41 whose premises use what
NeuroLang does not read (functional and inverse functional properties,
``owl:samePropertyAs``, cardinalities, equality of individuals and
classes, ``unionOf``, ``oneOf``, ``intersectionOf`` other than as a
superclass, a class expression as a subclass) and 8 whose conclusion is
an axiom on classes or properties rather than a query.  The OWL 2 test
repository no longer resolves: ``AllDisjointClasses``,
``propertyDisjointWith``, ``AllDisjointProperties`` and the
``complementOf`` of a named class, which no test of the two archives
concludes on individuals from, are checked by NeuroLang's own tests only,
as is that two classes without a disjointness axiom entail no negation.
A cross-check against an OWL reasoner, such as
HermiT or Konclude, on ontologies with instances of the Cognitive Atlas,
would test it at scale.  The termination of the rewriting on recursive
``allValuesFrom`` is not guaranteed.  A Datalog rewriting of the anonymous
part, as in the combined approach [Lutz2009]_ [Kontchakov2011]_, which
materialises one unnamed value per existential constraint and filters the
spurious answers, would remove that limit, at the cost of a filtration step
for each query.  Until then, the guarantee holds for Horn ontologies in
which ``allValuesFrom`` reaches no named value from an unnamed one and no
existential value meets a transitive property, on queries whose rewriting
ends.

.. rubric:: References

.. [Cali2012] A. Calì, G. Gottlob and T. Lukasiewicz. *A general
   Datalog-based framework for tractable query answering over ontologies*.
   Journal of Web Semantics, 14, 57–83, 2012.
   doi:10.1016/j.websem.2012.03.001

.. [Cali2012b] A. Calì, G. Gottlob and A. Pieris. *Towards more expressive
   ontology languages: The query answering problem*. Artificial
   Intelligence, 193, 87–128, 2012. doi:10.1016/j.artint.2012.08.002

.. [Cali2013] A. Calì, G. Gottlob and M. Kifer. *Taming the infinite
   chase: Query answering under expressive relational constraints*.
   Journal of Artificial Intelligence Research, 48, 115–174, 2013.
   doi:10.1613/jair.3873

.. [Calvanese2007] D. Calvanese, G. De Giacomo, D. Lembo, M. Lenzerini and
   R. Rosati. *Tractable reasoning and efficient query answering in
   description logics: The DL-Lite family*. Journal of Automated Reasoning,
   39(3), 385–429, 2007. doi:10.1007/s10817-007-9078-x

.. [Calvanese2013] D. Calvanese, G. De Giacomo, D. Lembo, M. Lenzerini and
   R. Rosati. *Data complexity of query answering in description logics*.
   Artificial Intelligence, 195, 335–360, 2013.
   doi:10.1016/j.artint.2012.10.003

.. [Chandra1977] A. K. Chandra and P. M. Merlin. *Optimal implementation of
   conjunctive queries in relational data bases*. STOC, 77–90, 1977.
   doi:10.1145/800105.803397

.. [Fagin2005] R. Fagin, P. G. Kolaitis, R. J. Miller and L. Popa. *Data
   exchange: semantics and query answering*. Theoretical Computer Science,
   336(1), 89–124, 2005. doi:10.1016/j.tcs.2004.10.033

.. [Artale2009] A. Artale, D. Calvanese, R. Kontchakov and
   M. Zakharyaschev. *The DL-Lite family and relations*. Journal of
   Artificial Intelligence Research, 36, 1–69, 2009.
   doi:10.1613/jair.2820 (role and concept disjointness, negative
   inclusions)

.. [MatosAlfonso2023] E. Matos Alfonso and G. Stamou. *Connected components
   and disjunctive existential rules*, 2023 (query rewriting of
   :math:`\mathrm{UCQ}^{\neg}` with universally quantified negation, under
   existential and disjunctive existential rules).
   https://arxiv.org/abs/2310.12884 (https://www.alphaxiv.org/abs/2310.12884)

.. [Gottlob2011] G. Gottlob, G. Orsi and A. Pieris. *Ontological queries:
   Rewriting and optimization*. In Proceedings of the 27th IEEE
   International Conference on Data Engineering (ICDE), 2–13, 2011.
   doi:10.1109/ICDE.2011.5767965
   https://arxiv.org/abs/1112.0343 (https://www.alphaxiv.org/abs/1112.0343)

.. [Gottlob2014] G. Gottlob, G. Orsi and A. Pieris. *Query rewriting and
   optimization for ontological databases*. ACM Transactions on Database
   Systems, 39(3), 1–46, 2014. doi:10.1145/2638546
   https://arxiv.org/abs/1405.2848 (https://www.alphaxiv.org/abs/1405.2848)

.. [Konig2013] M. König, M. Leclère, M.-L. Mugnier and M. Thomazo. *Sound,
   complete and minimal UCQ-rewriting for existential rules*. 2013.
   https://arxiv.org/abs/1311.3198

.. [Kontchakov2011] R. Kontchakov, C. Lutz, D. Toman, F. Wolter and
   M. Zakharyaschev. *The combined approach to ontology-based data access*.
   In Proceedings of the 22nd International Joint Conference on Artificial
   Intelligence (IJCAI), 2656–2660, 2011.
   doi:10.5591/978-1-57735-516-8/IJCAI11-442

.. [OWLTest2004] J. J. Carroll and J. De Roo (eds.). *OWL Web Ontology
   Language Test Cases*. W3C Recommendation, 10 February 2004.
   https://www.w3.org/TR/owl-test/

.. [Lutz2009] C. Lutz, D. Toman and F. Wolter. *Conjunctive query answering
   in the description logic EL using a relational database system*. In
   Proceedings of the 21st International Joint Conference on Artificial
   Intelligence (IJCAI), 2070–2074, 2009.

.. [Zanitti2023] G. E. Zanitti, Y. Soto, V. Iovene, M. V. Martinez,
   R. O. Rodriguez, G. I. Simari, D. Wassermann. *Scalable Query Answering
   Under Uncertainty to Neuroscientific Ontological Knowledge: The
   NeuroLang Approach*. Neuroinformatics, 21(2), 407-425, 2023.
