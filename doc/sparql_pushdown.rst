.. _sparql-pushdown:

Live SPARQL: how a rule body becomes a query
============================================

A *live* ontology (see :ref:`ontologies-from-an-endpoint`) makes each class
and property of a SPARQL endpoint a relation that is read when a query asks
it.  This page describes how the plan of a rule body over such relations is
translated to SPARQL.  Its answers are those NeuroLang gives when it reads
every relation atom by atom and joins them itself; only the work moves.

Where it sits
-------------

1. The chase translates the body of a rule into a relational algebra plan,
   as for any other relation (``translate_conjunction_to_named_ra``).  A
   rule with ``count(x)`` in its head also has the plan wrapped in a
   ``GroupByAggregation`` (``aggregation_plan``, ``nl_core.datalog.aggregation``).
2. ``PushToSources`` (``nl_core.datalog.chase.relational_algebra``) walks
   the plan.  For the operands of a join it takes the groups of live
   relations of *one* endpoint (same address and limits) that share columns;
   a cross product is never one group.  A ``Difference`` or a
   ``GroupByAggregation`` is offered whole first.
3. ``LiveSet.rows_of_plan`` (``utils/sparql_endpoint.py``) has the
   ``SparqlPattern`` walker (``utils/sparql_pushdown.py``) translate the
   subtree to a ``Pattern``, and ``fetch_pattern`` sends it as one
   ``SELECT DISTINCT`` (or one ``GROUP BY`` query).
4. The rows are a constant relation that replaces the subtree in the plan;
   the rest of the plan runs in NeuroLang.  Rows are cached for the query.

If the walker raises ``NotPushed`` (the reason is logged: *not asked in one
query (...)*), the part is not asked as a whole and its atoms are asked one
by one, by ``LiveSet.rows``, with their constants in ``VALUES``.  The same
happens if the endpoint refuses the query (an HTTP status of ``refused_statuses``: 400, 413,
414, 422, and 500, with which Virtuoso and Blazegraph reject a heavy query), answers more than
``max_rows`` rows, or answers a column of values of different types; the log then says
*the join falls back to its atoms*.  A timeout, a dropped connection, a rate limit (429, 503) or another
failure of the endpoint does not: it is the error of the query, for asking the atoms
would spend the time of the endpoint again.  An atom alone is not a plan: it is
asked with its constants unless it has a text condition, a negation or an
aggregation.

The translation
---------------

A live relation is a triple pattern: a class ``C`` is ``?s a <C>``, a
property ``p`` is ``?s <p> ?o``, each column a fresh variable.  A join of
atoms is the conjunctive query

.. math::

   q(\bar x) \leftarrow R_1(\bar y_1) \wedge \dots \wedge R_n(\bar y_n),
   \qquad R_i = \{(s, o) : \texttt{?s <}p_i\texttt{> ?o}\},

and SPARQL evaluates it, the endpoint joining on the shared variables.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Relational algebra
     - SPARQL
   * - live relation (leaf)
     - one triple pattern, the predicate being an IRI; a column is a variable.
   * - ``NaturalJoin``
     - the shared columns are the same variable, only if each is an IRI on
       both sides: a subject, or the value of a property declared
       ``owl:ObjectProperty`` (``LiveRelation.iri_values``).  Else (a join on
       a column that may hold a literal, by position, a cross product, an
       aggregation) ``NotPushed``.
   * - ``Selection`` ``col == const``
     - ``VALUES ?v { ... }``: an IRI; a text as an
       ``xsd:string`` and a literal of each of ``text_languages``.  The
       endpoint finds them by index.  Another constant (a number, a
       ``urn:`` address, a text with a line break) is not in ``VALUES``: a
       filter of the rows, made here.  A text in a negation is
       ``NotPushed``: it is compared by value there.
   * - ``col < <= > >= != ==`` a constant
     - an integer: ``FILTER`` of ``xsd:integer`` literals; a text, ``=`` and
       ``!=`` only (endpoints order texts differently).  Others pass.
       Python re-checks all of them.  An IRI against a number is
       ``NotPushed``.
   * - ``str_contains``, ``strstarts``, ``strends``, ``regex``,
       ``strlen(col) > n`` or ``>=``, ``lcase`` / ``ucase`` (inside a
       comparison or a predicate)
     - a pre-filter on ``STR(?v)``, e.g. ``CONTAINS(STR(?v), "gyr")``,
       guarded by ``datatype`` for a column that may hold a literal.
       ``regex`` only for characters, flat classes, groups, ``|``,
       repetitions and ``^`` (no ``.``, ``$``, flags, ``(?``).  ``lcase`` and
       ``ucase`` only if in ``loose_text_functions``.  ``strlen`` only ``>``
       and ``>=``, as an endpoint's length is never less than Python's.
   * - ``col1 < col2``
     - ``FILTER`` for two ``xsd:integer`` (other datatypes pass).
   * - ``Difference`` (a negated atom)
     - ``MINUS { ... }`` of the join of the body with the atom, or of the atom
       alone if each shared column is an IRI on both sides; not if the
       negation has a condition made only here.
   * - ``GroupByAggregation`` ``count``
     - ``GROUP BY (STR(?g) AS ?g0)`` with ``COUNT(DISTINCT STR(?v))``, if every
       filter of the body is a ``VALUES`` constant.  Another aggregation
       or an aggregation joined with something: ``NotPushed``.
   * - a recursive pair of rules over a live property of IRIs
       (:ref:`closure <pushdown-closure>`)
     - one triple pattern ``?s <p>+ ?o``: the predicate of the pair is a
       live relation carrying ``path="+"``.
   * - ``Projection``
     - the variables of ``SELECT DISTINCT``, plus those a filter reads.
   * - ``Union``, anything else
     - ``NotPushed``.

A **bind join** (``_bound_by_others`` in the chase) helps a live atom without constants: if another positive atom of the body
reads a relation that is not live, with at most ``[CHASE] bind_rows`` rows
(1000), its values for a shared variable become constants of the atom, so
that the atom is asked in ``VALUES`` for those only (the fewest are taken,
if the column can be written, ``LiveSet.binds``).  Atoms with constants are
asked first, so their rows are the values.

Exactness
---------

A pre-filter never removes a row that Python keeps.  ``FILTER`` is wrapped in
``COALESCE(..., true)``: a row SPARQL cannot judge (an error, as an ill-typed
``"abc"^^xsd:integer`` compared as an integer) is kept.  The text of a
literal is its value only for ``xsd:string``, ``rdf:langString`` and
``rdf:dirLangString``; others pass.  Then ``fetch_pattern`` applies every
filter again to the rows, as Python does, and compares typed values.
``VALUES`` gives only a superset of the matching terms (the literals of the
text); the rows are the same after the local check.

``SELECT DISTINCT`` and the join on terms are exact only where terms are
the values, i.e. for IRIs.  A literal could equal an IRI of its text, or
another literal, by value; so a join is pushed only on subjects and on the
values of properties declared ``owl:ObjectProperty``, which are IRIs by
the ontology.  An aggregation counts by the text of terms
(``COUNT(DISTINCT STR(?v))``), which equals counting the values for IRIs and
texts; a flag ``?odd``, the negation of a positive test (the term is an IRI,
or a literal of datatype ``xsd:string``, ``rdf:langString`` or
``rdf:dirLangString``: ``MAX(IF(!(isIRI(..) || isLiteral(..) && datatype(..)
IN (..)), 1, 0))``, true of a blank node or of a triple term, which was
counted wrongly, ``STR`` of it being an error) says that some term is neither, and then
the rows are asked and counted here.

The declaration is checked against the answer: a variable declared an IRI
(``owl:ObjectProperty``, a template's ``iris``) that the endpoint answers
with a literal gives a warning, and the join is evaluated here, atom by atom.

.. _pushdown-closure:

Transitive closures
-------------------

The pair of rules ``T(x, y) :- p(x, y)`` and ``T(x, z) :- p(x, y), T(y, z)``
(or, left-linear, ``T(x, z) :- T(x, y), p(y, z)``), where ``p`` is a live
property declared ``owl:ObjectProperty`` and ``T`` has no other rule, is
recognised before the query is rewritten by magic sets and solved
(``nl_core/datalog/transitive_closure.py``, ``TransitiveClosureRules``, a
``PatternWalker`` over the rules of a predicate).  In the scope of the query
``T`` is then a live relation of the same endpoint with ``path="+"``
(``LiveSet.closure``); the rules are not evaluated.  The leaf stays a live
relation, so ``PushToSources`` is unchanged: ``SparqlPattern`` writes it
``?s <p>+ ?o``, and an atom alone (``LiveSet.rows``) asks the same with its
constants in ``VALUES``.  ``wd:Q11081 wdt:P279+ ?c`` is one request, where
the rules read the relation whole (5 M triples) or round by round.

*Exactness.*  A SPARQL ``p+`` path matches the pairs of nodes joined by one
step or more, as a set: the least fixpoint of the two rules, cycles
included (``a`` is its own ancestor on a cycle, here and there).  ``+`` is
used, never ``*``, whose zero-length paths match terms the rules do not
derive.  The columns are IRIs, the property being declared
``owl:ObjectProperty``; a property of literals is not rewritten, nor is a
predicate with a third rule or a second rule of another shape.

*Refusal.*  Unbound at both ends, a closure is the whole of it: Wikidata
answers ``P31/P279*`` unanchored in about 51 s, near its limit of 60 s.  It
is asked only if one of its ends is *bound*.  A variable is bound if it is
a ``VALUES`` variable (a constant of an atom), is equal to a constant
(``x == "..."`` binds), or is an end of a triple whose other end is bound:
the binding is propagated along the triples of the pattern, closures
included, from the constants, to a fixpoint.  So ``tc("a", y), tc(y, z)`` is
one request, while ``tc(x, y), tc(y, z)``, or ``label(s, l), tc(s, d)``,
where no variable is tied to a constant, is not: the closure is then
``NotPushed``, asked alone, and raises an error that says to bind a column
to a constant (set ``path_unbound: allow`` to ask it anyway).  A predicate
negated in a rule of the program, or in the query, is not rewritten: its
own rules are evaluated, as without the closure.  ``paths: false`` leaves
all the rules alone.  ``show_rewritten`` shows the predicate of a closure as
a constant, the relation it is made of.

Worked examples
---------------

On Ubergraph (IRIs abbreviated; the query sends them whole),
:code:`` `rdf-schema:label`(t, "temporal lobe") & BFO_0000050(c, t) & `rdf-schema:label`(c, part) ``
(the parts of the temporal lobe with their labels) is one query, with
the constant in ``VALUES`` for the index, and ``t`` and ``c`` joined as IRIs
(they are subjects):

.. code-block:: sparql

   SELECT DISTINCT ?v1 ?v6 ?v4 WHERE {
     VALUES ?v4 { "temporal lobe" "temporal lobe"^^xsd:string "temporal lobe"@en }
     ?v1 obo:BFO_0000050 ?v2 .
     ?v2 rdfs:label ?v4 .
     ?v1 rdfs:label ?v6 .
     FILTER(COALESCE(!(datatype(?v4) = xsd:string) || ?v4 = "temporal lobe", true))
   } LIMIT 100001

(``?v2`` is ``t``, ``?v1`` is ``c``, ``?v6`` is ``part``.)
``LIMIT`` is ``max_rows + 1``: one row over is an error that asks for a
constant, never a truncated answer.  The ``FILTER`` is the pre-filter of the
selection; Python checks it again.

A count of the same kind, ``ans(t, count(c)) :- BFO_0000050(c, t) &
`rdf-schema:label`(t, "temporal lobe")``, groups on the endpoint (the
``?odd`` flag shortened here):

.. code-block:: sparql

   SELECT ?g0 (COUNT(DISTINCT STR(?v1)) AS ?c0) (MAX(IF(<odd of ?v1, ?v2>, 1, 0)) AS ?odd) WHERE {
     VALUES ?v4 { "temporal lobe" "temporal lobe"^^xsd:string "temporal lobe"@en }
     ?v1 obo:BFO_0000050 ?v2 .
     ?v2 rdfs:label ?v4 .
   } GROUP BY (STR(?v2) AS ?g0) LIMIT 100001

(On Bgee, counting the genes of each anatomical class named by its label has
this shape.)  A negated atom ``~UBERON_2(c)`` in a body adds
``MINUS { <the triples of the body> ?v1 a obo:UBERON_2 . }``.

.. _pushdown-templates:

Templates
---------

A relation an ``ontologies`` entry defines with ``templates`` (see
:ref:`ontologies-from-an-endpoint`) is the set

.. math::

   R = \{(\bar v) : \mathit{pattern}(\bar v)\}

of the solutions of its graph pattern, one column for each variable ``?v0``,
``?v1``...  Asked with constants :math:`c_i` for some columns, it is
:math:`\sigma_{\bar v_i = c_i}(R)` computed at the endpoint, the constants in
``VALUES``: a ``VALUES`` joined to a pattern keeps the solutions whose variable
is one of its terms, which is that selection (a text is its literals of
``text_languages`` and the rows are compared by value again, as for any live
relation).  The pattern is a group ``{ pattern }`` of the ``SELECT``, with its other
variables renamed for each atom (``?t3_o``), so that two atoms of one template
do not share them and its triples cannot capture a variable of another atom;
its columns are joined with the others as those of a triple are, by a shared
variable.  A column is an IRI only if the template says so (``iris``): a join
on a column that may hold a literal is not pushed.  A template is never a
property: no closure ``p+`` is made of it, ``batch_iris`` does not batch it,
and in a negation it is ``NotPushed``.  A template alone is asked by
``LiveSet.rows`` with its constants in ``VALUES``.

A template with ``required`` columns (a ``SERVICE`` that searches a text) is
asked only with each one in ``VALUES``, a constant of an atom, which precedes
its group in the query; the other triples follow.  A required column that is
unbound is ``NotPushed``: the atom is asked alone, which raises the error that
says to bind a column to a constant.  The pre-filter of the text (``FILTER``
of :class:`~neurolang_apps.utils.sparql_pushdown.Pattern`) is not written for
such a column, Wikidata's ``mwapi`` service failing on it, and the rows are
filtered here, as always.  The variables of a template with its required
columns bound count as bound for a closure (``tc(e, c)`` after
``wikidata_search('hippocampus', e)`` is one request).

Required inputs are meant for constants: each constant of a required column
is a search of the endpoint's service (and a text is three literals of
``VALUES``).  A column bound to more than one constant in a join is
``NotPushed``, and one bound by the chase to more than ``max_template_inputs``
values (the bind join of ``bind_rows``), or by an atom alone to as many
constants, is refused.  A template must also be written as it is sent: a
graph pattern of balanced braces, the columns ``?v0``, ``?v1``... written
plainly (no ``?v01``), its ``$x`` variables read as ``?x``.  An aggregation
whose pattern has a template and a text filter on one of its required
columns is ``NotPushed`` (the filter is not written for it, and an aggregate
cannot be filtered again here): it is evaluated here.

.. code-block:: sparql

   SELECT DISTINCT ?v2 ?v5 WHERE {
     VALUES ?v1 { "hippocampus"^^xsd:string "hippocampus"@en }
     { SERVICE wikibase:mwapi { bd:serviceParam wikibase:endpoint "www.wikidata.org" ;
         wikibase:api "EntitySearch" ; mwapi:search ?v1 ; mwapi:language "en" .
         ?v2 wikibase:apiOutputItem mwapi:item . } }
     ?v2 <http://www.wikidata.org/prop/direct/P31> ?v5 .
   } LIMIT 100001

(``wikidata_search('hippocampus', e), P31(e, c)`` on Wikidata.)

Configuration
-------------

``paths`` and ``path_unbound`` (:ref:`pushdown-closure`), ``templates``
(:ref:`pushdown-templates`),
``text_languages``, ``loose_text_functions``, ``live_builtins`` (the text
functions a live load adds to the engine), ``max_rows``, ``max_template_inputs``, ``batch_iris``,
``timeout``, ``graphs`` (the ``FROM`` of every pushed ``SELECT``),
``log_level`` and ``log_characters`` of the ``ontologies`` entry,
or of ``sparql_endpoint.yaml``, are described, with their defaults, in
:ref:`ontologies-from-an-endpoint`; ``[CHASE] bind_rows`` is a setting of the
chase.  ``log_level`` shows each query asked and each refusal, in the REPL
too.
