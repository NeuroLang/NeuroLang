.. _users:

Using NeuroLang
===============

NeuroLang is used by asking a question in English, which an agent turns into a
query, or by typing the query, in a browser or in a terminal, and this track
says how. It is for neuroscientists and for anyone who analyses data with
the engines of NeuroLang. To change NeuroLang itself, see :doc:`developers`.

.. toctree::
   :caption: Start
   :maxdepth: 1
   :hidden:

   online
   repl
   tutorial
   install

.. toctree::
   :caption: Learn
   :maxdepth: 1
   :hidden:

   tutorial_datalog
   tutorial_python
   tutorial_neurosynth_tests
   tutorial_decoding
   tutorial_cognitive_atlas
   tutorial_text_embeddings
   auto_examples/index

.. toctree::
   :caption: Reference
   :maxdepth: 1
   :hidden:

   concepts
   ontologies
   engine_configuration
   query_assistant
   performance

Start
   Ask a question in English on the :doc:`online server <online>`, as a guest
   and with nothing to install; use the :doc:`REPL <repl>` in the browser or
   in a terminal; run :doc:`a first walkthrough <tutorial>`; and :doc:`install`
   NeuroLang when you want it on your machine.

Learn
   The language, from rules to probabilities (:doc:`tutorial_datalog`); the
   same engine in a script or a notebook (:doc:`tutorial_python`); Neurosynth's
   tests as queries, with exact p-values corrected over the whole brain
   (:doc:`tutorial_neurosynth_tests`); decoding an image
   (:doc:`tutorial_decoding`); the Cognitive Atlas (:doc:`tutorial_cognitive_atlas`);
   semantic search over abstracts (:doc:`tutorial_text_embeddings`); and the
   :doc:`gallery of examples <auto_examples/index>`.

Reference
   The ideas behind the language (:doc:`concepts`); open-world queries over
   :doc:`ontologies`; the data of each engine, including live SPARQL
   endpoints such as Wikidata (:doc:`engine_configuration`);
   :doc:`the AI query assistant <query_assistant>`; :doc:`performance`; and
   the :doc:`API <api>`.
