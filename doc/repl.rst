.. _neurolang-repl:

Using the REPL
==============

NeuroLang is used by typing queries into a REPL: a prompt that runs each
statement as it is entered and shows its result. The same REPL runs in two
places:

* **in the browser**, at `the REPL of the public server <https://neurolang.inria.fr>`_,
  with nothing to install;
* **in a terminal**, as ``neurolang-query -i``, with all the engines and
  their precomputed analyses, files on your disk, and scripts.

Both take the same statements and the same dot-commands, so every example of
this documentation runs in either. Under each one, *Run in the browser REPL*
opens the public server's page with the example in its box (after *Continue as
a guest*); press **Run**, or type it in a terminal.

.. contents:: On this page
   :local:
   :depth: 1


Starting it
-----------

.. tab-set::

   .. tab-item:: In the browser

      Open `the REPL of the public server <https://neurolang.inria.fr>`_ and
      press *Continue as a guest* (:doc:`online`). The selector at the top of
      the page chooses the engine; the address can name it too, as
      ``?engine=neurosynth``.

   .. tab-item:: In a terminal

      Install the applications (see :doc:`install`), then start the REPL
      on an engine:

      .. code-block:: bash

         pip install "neurolang[apps]"
         neurolang-query -i --engine neurosynth

      The first start downloads the engine's data into ``neurolang_data``
      (``--data-dir`` puts it elsewhere) and takes a few minutes; later
      starts build the engine from it, in well under a minute. ``neurolang-query --list-engines`` lists the
      engines; ``--resolution 2`` builds the voxel relations at 2 mm.

The REPL greets you with the engine's relations and an example to try:

.. nl-repl::

   ans(s) :- mentions(s, "pain")

.. code-block:: text

   ╭──────────╮
   │ s        │
   ├──────────┤
   │  9862924 │
   │ 10601675 │
   │ …        │
   ╰──────────╯
   516 rows · showing 1–20 · .more for next
   Query completed in 1.30 s

The answer is a table: here the PubMed ids of the 516 studies of Neurosynth
that mention pain. In the browser, the table can be sorted, filtered,
plotted and downloaded.


Statements
----------

A statement is a rule, a fact, a query or a dot-command. A rule defines a
relation; a query, whose head is ``ans``, asks for one:

.. nl-repl::

   pain_study(s) :- mentions(s, "pain")
   ans(s) :- pain_study(s) & mentions(s, "memory")

A ``%`` starts a comment, to the end of the line. :doc:`tutorial` introduces
the rules, and :doc:`tutorial_datalog` the whole language.

.. tab-set::

   .. tab-item:: In the browser

      The box takes as many statements as you like, on as many lines; **Run**
      (or Ctrl+Enter) runs them in order.

   .. tab-item:: In a terminal

      Enter runs a statement. One left unfinished (an open bracket, a
      trailing ``,`` or ``:-``) continues on the next line, and an empty
      line runs it; Alt+Enter inserts a newline. Tab completes commands,
      relations and their columns; the arrows and Ctrl+R go through the
      history.


The session
-----------

The rules you define stay for the rest of the session, so that a query can
use the rules of earlier statements. One exception: rules that come in the
same submission as a query (in the browser, in the same box; in a terminal,
in the same file) belong to that query and are discarded after it, so that
the next query can define rules of the same names. ``.scope off`` keeps them
too.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Command
     - What it does
   * - ``.idb [PREDICATE]``
     - lists the relations defined in the session, or the numbered rules of
       one
   * - ``.drop PREDICATE [N]``
     - removes rule ``N`` of a relation, all its rules, or a loaded relation
   * - ``.rename OLD NEW``
     - renames a relation loaded with ``.load`` or ``.image``, which the
       query assistant and ``.uploads`` then know by its new name
   * - ``.clear [PREDICATE]``
     - clears what the session defined, or one relation
   * - ``.scope [on|off]``
     - keeps the rules of a query local to it (on, the default), or in the
       session

In the browser, **Save session** writes the session's rules to a file and
**Open session** defines them again; facts typed in the session are not in
it.


The engine's data
-----------------

An engine is a set of relations built from a dataset: the studies of
Neurosynth with the terms they mention and the peaks they report, brain
atlases, an ontology. ``.predicates`` lists them with their columns, and
``.sets`` the stored ones; in the browser, *Examples and relations* lists
them too, each with its documentation. :doc:`engine_configuration` describes
the engines and how to make one.

Your own data
.............

Facts are typed as statements without a body:

.. nl-repl::

   liked("pain")
   liked("memory")
   ans(t) :- liked(t)

In a terminal, ``.load PATH [NAME]`` reads a CSV or TSV file (optionally
gzipped) into a relation whose columns are the file's header:

.. code-block:: text

   nl(neurosynth)> .load my_terms.csv my_terms
   loaded my_terms(term, group): 2 rows from my_terms.csv

On the page, **Upload data** sends a CSV or TSV file of yours (at most
50 MB) to the session and loads it, with ``.load NAME``; ``.load NAME``
loads it again later, under another relation name if given.  The server
(``neurolang-repl-serve``) keeps it in the memory of the session, or, with
``--uploads-dir``, in a folder of the session, removed when the session
ends, stopped or unused for a while (its limits and its folder are its
options, see :doc:`repl_server`).  The page sends the file
again when it gives the session's rules back (after **Stop**, or when a
saved session is opened), and forgets it on **Restart**.  A server loads
the files you upload, and no path of its own.  ``.uploads`` lists the files
of the session, what each was loaded as, and the room left; the page lists
them under its toolbar, with a *Download*, a *Rename* of each relation loaded
from it (``.rename``) and a *Remove* for each but the file loaded as an
ontology, which ``.clear`` unloads: *Remove*
(``.uploads remove NAME``) deletes one from the session, and from what the
page uploads again, leaving the output as it was; its *Undo* (``.uploads
restore NAME``) brings it back, until another file is uploaded or removed.
The relations loaded from a removed file stay until ``.drop`` or
**Restart**.

The query assistant reads, with the relations and their columns, their
descriptions: describe yours, so that it finds them and knows what they
hold.  ``.document`` describes a relation loaded or defined in the
session, a ``%%`` line right before a rule describes it (see
:doc:`tutorial_datalog`), and ``.image`` describes the image it loads
(its file, a mask or a map of values)::

   .load 'my scores.csv' scores
   .document(scores, "The scores of the studies of my lab: study is a PubMed id, score from 0 to 1.")
   %% The studies of my lab with a high score.
   high(s) :- scores(s, x), (x > 0.4)

The page keeps the descriptions with the rules of the session, after
**Stop** or in a saved session.

**Upload data** also takes a NIfTI image of activations (``.nii`` or
``.nii.gz``), a binary mask or a z-map, and a tractogram (``.trk`` or
``.tck``), decoded where its streamlines end: the page loads it with
``.image``, shows it, and asks whether the query decoding it towards the
terms of the studies, a comment explaining each line, goes in the box and
runs (:doc:`tutorial_decoding`).

Ontologies
..........

``.ontology`` loads an OWL or RDF ontology into the session, as the
``ontologies`` of an engine are (:doc:`engine_configuration`): its classes
and properties are predicates, and its axioms constraints that the
queries are answered under (:doc:`concepts`).  In a terminal it reads a
file, or downloads an address into the engines' data directory:

.. code-block:: text

   nl(neurosynth:DL)> .ontology staff.ttl
   loaded the ontology staff.ttl: 2 predicates (Employee, neurolang:subClassOf)

``--individuals`` also loads every triple as a fact, ``--names prefixed``
names the predicates by the prefixes of the file (``pv:Employee``) rather
than by their local name, ``--names label`` by their prefix and label
(``bfo_part_of`` for BFO_0000050 labelled "part of"; ``rdfs_label`` for
``rdfs:label``; when ``--live`` endpoints share a name, it answers from
all of them, and each is also named by the second-level domain of its
address, ``nih_rdfs_label``), and ``--format``
gives the format of the file
(``turtle``, ``xml``...) when its extension does not.  ``--negation
open`` makes ``~`` of the ontology's classes and properties hold of what
its disjointness axioms entail rather than of what is not derived
(:ref:`ontologies-open-negation`).  With ``--query
CONSTRUCT``, ``--graph IRI`` or ``--classes-under IRI``, the address is a
SPARQL endpoint, of which only these triples are read
(:ref:`ontologies-from-an-endpoint`)::

   .ontology https://ubergraph.apps.renci.org/sparql --classes-under http://purl.obolibrary.org/obo/UBERON_0002616

With ``--live``, only the ontology is read, and the default naming is
``label`` (``--names local`` for the names of the IRIs): its classes and properties are
asked of the endpoint when a query reads them, and nothing is kept.  A
live predicate is documented with its ``rdfs:label`` and its IRI, asked
once for all of them when the ontology is loaded (``part of
(http://purl.obolibrary.org/obo/BFO_0000050)`` for ``BFO_0000050``), so
that the assistant and a reader of a query see what an opaque name stands
for; a failed request leaves them undocumented.

When a live request fails, the query assistant is told in words (no SPARQL)
which relation and host, after how long and why, and what to do instead
of running the same query again (``agent_advice`` of
``sparql_endpoint.yaml``): after a timeout or a refusal (an HTTP status),
to name the entity by a constant label or ask for fewer rows, and when the
endpoint cannot be read, to answer from the relations that can.  A query
it ran that was stopped for its time names the live relations it reads,
their host, and whether each has a constant or is fetched whole.

``--description 'TEXT'`` (any source, quoted) tells the query assistant what the
ontology is about and what its classes and properties mean: the text, put
on one line and cut at 500 characters (``ontology.description_chars`` of
the assistant's ``defaults.yaml``), ends the line of the ontology in the
schema the assistant reads, until ``.clear``.

On the page,
**Upload data** takes an ontology (``.owl``, ``.rdf``, ``.ttl``, ``.nt``,
``.n3``, ``.jsonld``) and loads it with ``.ontology NAME``: a server loads
the ontologies you upload, and no address or path of its own.  An
ontology is loaded once, the engine's included; ``.clear`` removes the
ontologies of the session with its other predicates, and its predicates
cannot be dropped one by one.
The page's Guide lists the predicates of each ontology, the engine's
included, under one item, ``ontology NAME``, that a click opens; it counts
as one of the Guide's 200 items, and has a filter box of its own.
**SPARQL endpoint**, next to Upload data, asks an
endpoint from the browser (the endpoint must allow the page, CORS): the
triples of a ``CONSTRUCT`` query, or, without one, the object properties and
the class hierarchy of the endpoint, in this order (``sparql.default_query`` of
``settings.yaml``; the records asked may cut the last ones), are uploaded
as an ontology file named after the host and the query, which
``.ontology NAME`` loads.  *Records* is the most solutions asked (the
query's ``LIMIT``, unless it has its own): ``sparql.records`` by default,
``sparql.max_records`` at most, which the admin console of a server may
change.  *Cancel* stops the question, which also ends
after ``sparql.timeout_s`` seconds.  With *Live* checked, the page runs
``.ontology ENDPOINT --query '…' --live`` instead, the query on one line:
on a server, the session, not the browser, asks the endpoint (one its
admins allow), for the classes and properties, then for their rows at each
query.  A live load needs its query and has no *Records*: the server's
``max_rows`` caps the rows of each live relation.
*Description for the assistant* is optional: the form adds it to the
statement as ``--description``, so that the query assistant knows what the
ontology is about (see above).
The endpoints loaded without error are kept in your browser (the last
``history.endpoints`` of ``settings.yaml``): the form's *Recent endpoints*
menu refills all its fields from one, for *Load* to load it again (a file
still uploaded in the same session is a duplicate: remove it first), and
*Forget* removes the chosen one.
The *Preset* menu fills the form the same way from the ``sparql.presets`` of
``settings.yaml``: each has a label, the endpoint's ``url``, its ``query``, its
``description`` for the assistant and ``live``.  Those given are *Bgee* (gene
expression), *Uberon (Ubergraph)* (the anatomy ontology and the BFO
relations) and *MeSH* (the NLM's medical subject headings), all live: choose
one, then *Load*.  A server (:doc:`repl_server`) offers the list of its admin
console instead, which its admins edit.


Results
-------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Command
     - What it does
   * - ``.sort [COL[:asc|desc] ...|none]``
     - sorts the results, e.g. ``.sort n:desc``
   * - ``.head [N]``, ``.more``, ``.all``
     - sets the page size, shows the next page, or every row
   * - ``.format [table|csv|json]``
     - prints the results as a table, CSV or JSON
   * - ``.save PATH``
     - saves the last result as CSV or TSV, or as a NIfTI image for a
       ``.nii`` or ``.nii.gz`` path (``.help save``)
   * - ``.view``
     - shows the last result, or a NIfTI file, in a brain viewer
       (``.help view``)
   * - ``.graph``
     - shows where the answer of the last query comes from: its data, rules
       and probabilities, as a graph
   * - ``.plan``
     - the graph with how the last query was evaluated: the plan of each
       rule, as ``.ra`` prints it, in blocks that fold, and the SPARQL
       queries sent to the endpoints of live relations; it runs the query
       again, as ``.ra`` does (the *Explain how it was evaluated* button of
       the graph tab in the browser)

In the browser the graph, the plans and the code are linked: a node of the
graph (or the plan of its rule) selects its rule in the query box, and the
caret in a rule of the box selects its node and plans.
Under an answer of the assistant, *In plain words* lists the rules of the
query in words (the comment line above each, else how the graph says the rule
combines its atoms); selecting one selects its rule in the box and its node in
the graph, and selecting those marks it.
The *Describe* button (``.describe``) does the same for any query, one the
assistant did not write: it asks the assistant for the query in English and
for a comment line on each rule, which it puts in the query box. Its summary
is the query in English, which is why it has no *Reads back as* line.
*Describe* describes what is in the query box, without running it
(``.describe QUERY``), keeps the comment lines you wrote, and writes them
only for the other rules; each sentence of the summary is a button that
selects the rules it talks about in the box, the list and the graph.
*In plain words* says it is written by the assistant, and can be wrong; if
``.describe`` fails, the previous result stays where it was. In a script,
``.describe`` takes the lines under it, up to the next dot-command, as its query.

In the browser, the result is a table to sort, filter and download (CSV,
TSV, or NIfTI for voxels), with tabs for the brain viewer and the graph.
Its *Plot* button draws the rows the filter keeps: bars of a column (a
probability by region, the most probable in red) or of how many rows each
value has, a histogram of a numeric column, or two numeric columns as
points or a line; the values of a mark show under the pointer.
An answer whose rows are edges, two columns of the same sort and a
weight (``ans(concept_1, concept_2, correlation)``), also shows in the
*Network* tab: its nodes and edges, the stronger an edge the thicker
(dashed if negative), from the weight its slider sets; it starts with
the strongest edges, two per node. Its controls size and shade the nodes
by their links, their rows in each column (the children of a parent, in
``ans(concept, parent)``) or, of a hierarchy, the nodes under each, and
shade the edges by their weight; a hierarchy (an edge per node, and a
root) can be drawn as a radial tree, as it is at first if small.

The network zooms with Ctrl or ⌘ and the wheel, a pinch or its buttons
(*Fit* shows it whole) and moves with a drag; the farther, the fewer
names, those of the most linked nodes. A node found by name in the box
above it, or clicked, is focused: it and its neighbours stand out, the
others fade, and a panel lists its measures and its neighbours, the
strongest first, each a button to go to it; Escape, or a click beside
the nodes, ends the focus.

.. image:: _static/network/network-ontology-focus.png
   :alt: The Network tab: the concepts of the Cognitive Atlas under their
         root, Concept, with memory focused: its 18 neighbours stand out
         and the panel on the right lists them.

.. image:: _static/network/network-coactivation-focus.png
   :alt: The Network tab, dark: the kinds of memory linked by the
         correlation of their activations, visual memory focused, its
         neighbours listed with their correlations, the strongest first.


The query assistant
-------------------

``.ask QUESTION`` writes a query answering a question in English with a
large language model, ``.explain`` reads the last query in English, and
``.describe`` also writes a comment line on each of its rules; see
:doc:`query_assistant`. In a terminal, ``.ask`` needs the ``llm`` extra and
the key of a provider, which :ref:`install-llm` sets up and ``.llm`` checks.
In the browser, the box above the code takes the
question, with your own API key; *Past questions*, under it, keeps each
question with the query it gave, to put that query back in the box or ask
the question again.


Scripts and transcripts
-----------------------

A terminal session can start from a file of statements, or be one:

.. code-block:: bash

   neurolang-query -i --engine neurosynth --file rules.dl   # then the prompt
   neurolang-query -i --engine neurosynth < session.dl      # runs it and exits

The second form runs the file statement by statement, as if typed, and exits
with status 1 if one failed. ``.transcript PATH`` writes the session as
Markdown, or, with ``--inputs``, as such a file. A single query can also run
without the REPL: see :ref:`appendix-b-datalog`.


Every command
-------------

``.help`` lists them in the REPL, and ``.help TOPIC`` tells more about
``save``, ``view`` and ``feedback``.

.. list-table::
   :header-rows: 1
   :widths: 30 55 15

   * - Command
     - What it does
     - Where
   * - ``.help [TOPIC]``
     - this help, or help on a topic
     - both
   * - ``.mode vi|emacs``
     - the editing keys of the terminal
     - both
   * - ``.sort``, ``.more``, ``.head``, ``.all``, ``.format``
     - how the results are shown (see `Results`_)
     - both
   * - ``.save PATH``
     - the last result in a file (see `Results`_)
     - terminal; the browser has its download menu
   * - ``.view``, ``.graph``, ``.plan``
     - the last result in the brain viewer, as a graph, or with its plans (see `Results`_)
     - both
   * - ``.idb``, ``.drop``, ``.rename``, ``.clear``, ``.scope``
     - the session's rules (see `The session`_)
     - both
   * - ``.load PATH|UPLOADED [NAME]``
     - a CSV or TSV file as a relation: a path in a terminal, a file
       uploaded (**Upload data**) on the page
     - both
   * - ``.image PATH|UPLOADED [--mask | --zscore] [--cortex] [--radius MM]``
     - a NIfTI image of activations, shown and decoded as a mask
       (``--mask``) or from z-scores (``--zscore``), in the brain or in
       the cortex only (``--cortex``); a tractogram (``.trk``, ``.tck``),
       as the voxels within 3 mm (``--radius``) of the ends of its
       streamlines (see :doc:`tutorial_decoding`)
     - both
   * - ``.ontology URL|PATH|UPLOADED [--individuals] [--names local|prefixed|label] [--format FORMAT] [--negation closed|open] [--description TEXT]``
     - an OWL or RDF ontology, its classes and properties as predicates
       and its axioms as constraints, or the triples of a SPARQL endpoint
       (``--query``, ``--graph``, ``--classes-under``; see `Ontologies`_);
       under ``--live`` the default naming is ``label``
     - both
   * - ``.uploads [remove NAME | restore NAME]``
     - the files the page uploaded in the session: their kind, size, age,
       the relations or ontologies loaded from them, and the room left;
       ``remove NAME`` deletes one (the relations loaded from it stay, until
       ``.drop``; not the ontology loaded, which ``.clear`` unloads),
       ``restore NAME`` brings back the one removed last
     - both
   * - ``.sets``, ``.predicates``, ``.engines``
     - the engine's relations, and the engines
     - both
   * - ``.credits``
     - the sources of the engine's data, and how to acknowledge them; on
       the page, **Credits** lists them for each of its engines
     - both
   * - ``.datalog [PREDICATE]``
     - the Datalog of the last query, or the rules of a relation
     - both
   * - ``.rewritten [on|off]``, ``.ra [on|off]``
     - the program as rewritten for the solver, and its relational algebra
       plans (see :ref:`appendix-b-datalog`)
     - both
   * - ``.ask``, ``.explain``, ``.describe``, ``.llm``, ``.rate``, ``.refine``
     - the query assistant (see :doc:`query_assistant`)
     - both
   * - ``.transcript PATH``
     - the session as Markdown or as a script
     - terminal
   * - ``.import("m.dl")``
     - a Datalog module, once
     - both
   * - ``.name(...)``
     - any other: a command of the engine, as ``.load_csv(name, "url")``
     - both
   * - ``.quit``, ``.exit``
     - leaves the REPL (also Ctrl+D)
     - terminal
