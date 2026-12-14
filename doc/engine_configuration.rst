.. _neurolang-engine-registry:

Engine Configuration (engines.yaml)
===================================

Engines are declaratively configured in
``packages/neurolang_apps/neurolang_apps/utils/engines/engines.yaml`` and built by
:func:`~neurolang.utils.engine_registry.build_engine`.  Each engine entry
may specify the following keys, all of them optional:

- ``extends`` — name (or list of names) of engines whose configuration is
  inherited, see `Sharing configuration between engines`_
- ``abstract`` — when ``true`` the entry only serves as a base for other
  engines: it is neither listed nor buildable
- ``description`` — human-readable summary shown by ``--list-engines``
- ``requires_mni_mask`` — whether the engine needs an MNI brain mask (it is
  downloaded, optionally resampled with ``--resolution``, and passed to the
  init phases)
- ``use_base_symbols`` — when ``true`` (and an MNI mask is available),
  registers common neuroimaging symbols (``agg_count``,
  ``agg_create_region``, ``agg_create_region_overlay``,
  ``principal_direction``, ``region_union``)
- ``builtins`` — known Python functions exposed to the Datalog solver; the
  available names are ``exp``, ``log`` and ``startswith``
- ``python_init`` — dotted path of a Python *module* (not of a function)
  which must define ``init_engine(nl, mask, data_dir)``; it registers
  extensional data (predicates, regions, atlases) into the engine.  It may
  be a list of modules, whose ``init_engine`` run in order; an engine
  extending others runs theirs first (the lists are concatenated, parent
  first)
- ``solver_mixins`` — classes, as ``"module:Class"`` strings, put before
  the solver of the engine, e.g. to add Datalog commands ``.name(...)``
  (the ``tracts`` engine, below)
- ``python_init_options`` — keyword arguments given to every
  ``init_engine`` of ``python_init`` (one that has no use for the options
  of another takes them with ``**options``). The ``neurosynth`` and
  ``neurostore`` engines take ``unknown_space``, set once in
  ``coordinate_meta_analysis``: the peaks whose space is neither MNI nor
  Talairach (Neurosynth's ``UNKNOWN``, 10.6% of its peaks; NeuroStore's
  other or missing spaces) are taken as MNI (``mni``, the default, as
  Neurosynth and NiMARE do), converted as Talairach (``tal``) or left out
  (``drop``); only the Talairach peaks are converted to MNI otherwise
- ``downloads`` — list of ``{url, dest, extract, name, md5}`` entries
  fetched into the data directory (``extract: true`` uncompresses an
  archive, a list of member names extracts only those members; ``name`` is
  the file's name when the URL has none, ``md5`` its checksum)
- ``tractogram`` — ``{path, subsample, step, seed}``, for an engine whose
  ``datalog_init`` loads the whole-brain tractogram file ``path`` (relative
  to the data directory; usually one of its ``downloads``) with
  ``.load_tractogram(id, path)``: how the bundle of the browser's REPL
  (``doc/make_repl_bundle.py``) reduces it to ship it.  It replaces the file
  in the data it ships by its subsample, at the same path and in the same
  format (``.tck`` or ``.trk``), ``subsample`` streamlines drawn at random
  with the seed ``seed`` (default 0), each thinned to every ``step``-th point
  (default 1) and its last, so that the engine's program is the same there.
  The engine itself loads the file whole, wherever it runs; the entry is read
  by the bundle only (``neurosynth_iit``: 15,000 of the 37,980 streamlines of
  the IIT Human Brain Atlas v3's ``IIT3mean.tck``, ``step: 3``)
- ``templates`` — MNI templates fetched with nilearn or TemplateFlow,
  optionally registered as a ``predicate(i, j, k)`` of non-zero voxels
- ``atlases`` — declarative atlas loading (``destrieux``, ``schaefer``,
  ``tian``, ``difumo``) as region predicates ``name(label, region)``.  A
  deterministic atlas is a :class:`~neurolang.atlases.Atlas`, fetched and
  read as ``.load_atlas(name, kind="destrieux")`` (``"schaefer"``,
  ``"tian"``) reads it, its label names normalised (``-`` and ``_`` are
  spaces), and recorded in the engine's ``atlases`` by its key, where
  ``.index_tracts`` of the ``tracts`` engine finds it (the probabilistic
  DiFuMo is thresholded into regions).  A deterministic atlas with ``activated: {predicate_name, radius_mm,
  peaks}`` also registers ``predicate_name(label, study)``: the studies
  with a peak within ``radius_mm`` (by default the engine's
  ``kernel_radius_mm``, else 3) of a voxel of the
  region, the peaks being the millimetre coordinates of the relation
  ``peaks`` (``x, y, z, study``, ``peak_mni`` by default).  The distances
  are measured in millimetres through the atlas's affine, so its grid need
  not be the template's, and the pairs are kept in the data directory once
  found (see :ref:`engine-cache`).  With ``covered: {predicate_name,
  fwhm_mm, threshold, peaks}`` it registers ``predicate_name(label,
  study)`` (``{atlas}_covered`` by default) as probabilistic facts: how
  much the study covers the region,

  .. math::

     P(\text{covered}(l, s)) = \frac{1}{|l|} \sum_{v \in l}
     \max_{p \in s} \exp\left(-\frac{\lVert v - p \rVert^2}
     {2\sigma^2}\right),
     \qquad \sigma = \frac{\text{fwhm\_mm}}{\sqrt{8 \ln 2}},

  the mean over the voxels ``v`` of the region of the study's activation,
  a Gaussian kernel of ``fwhm_mm`` (10) around its nearest peak ``p``,
  truncated at :math:`3\sigma` (beyond, it counts 0); the facts below
  ``threshold`` (0.001) are left out, and those kept are cached as the
  pairs of ``activated`` are.  The facts of two regions are independent
  given the study, so ``PROB[covered(l, s) // topic(s)]``, with
  ``covered(l, s) :- destrieux_covered(l, s), selected_study(s)``, is the
  mean share of each region the studies of the topic cover.  With
  ``points: {predicate_name}`` a
  deterministic atlas also registers ``predicate_name(x, y, z, label)``:
  the centre of each voxel of each region, in millimetres through the
  atlas's affine, a stored relation, so that a rule bounding the distance
  of these points to those of another stored relation,
  ``EUCLIDEAN(x, y, z, x2, y2, z2) <= r``, finds the pairs with a k-d
  tree instead of comparing every pair; the engines extending
  ``mni_atlases`` have ``schaefer_points``, ``destrieux_points`` and
  ``tian_points`` (236,000 rows, 13 MB).  The key of an atlas is its
  kind unless it has ``kind``: ``structural_connectivity`` has
  ``schaefer400: {kind: schaefer, predicate_name: schaefer400, n_rois:
  400, ...}`` beside the ``schaefer`` of 100 parcels it inherits, each
  with its own grid and sort of labels.
  ``tian`` is the Melbourne subcortex atlas (Tian et al.,
  2020, Nat Neurosci, doi:10.1038/s41593-020-00711-6, whose licence asks
  for this citation), 3T, ``scale`` 1 to 4 (16, 32, 50 or 54 regions),
  downloaded from the authors' repository
- ``euclidean_join`` — settings of the Euclidean join that finds the pairs
  of points of a ``EUCLIDEAN(...) < r`` bound that differ from the profile
  in use (``kdtree_chunk_pairs: 500000``): the thresholds, the sizes of the
  chunks and the other values of
  ``neurolang/utils/euclidean_join.yaml``, whose profiles (``default``,
  and ``memory``, that of the interactive REPL) hold the others; see
  :ref:`euclidean-join-settings`.  The mappings of an engine and of the
  engines it extends are merged
- ``datalog_init`` — inline Datalog rules that are loaded at engine startup,
  run from the engine's data directory: the paths of its commands
  (``.load_tractogram``, ``.load_atlas``...) are relative to it, where
  ``downloads`` puts the files.  ``{kernel_radius_voxels}`` in them is
  ``kernel_radius_mm`` in voxels of the engine's grid
- ``kernel_radius_mm`` — the radius, in millimetres, of the sphere around a
  reported peak that a study activates, the same at every resolution: the
  bound of ``activated`` (``{kernel_radius_voxels}`` in ``datalog_init``,
  3 voxels on the 2 mm grid, 6 on the 1 mm one), the ``radius_mm`` of the
  ``activated`` atlases that do not set theirs, and the number written
  for ``{kernel_radius_mm}`` in the texts of the engine (descriptions,
  ``assistant_guidance``, examples).  The coordinate meta-analysis
  engines take 6 mm, the radius of the spheres of Neurosynth's activation
  maps (its software's default, ``r=6``; see
  :doc:`tutorial_neurosynth_tests`); ALE instead blurs each peak with a
  Gaussian whose width depends on the number of subjects of the study
  (Eickhoff et al., 2009)
- ``relations`` — CSV/TSV files (local paths or URLs) loaded as extensional
  predicates; a URL is downloaded once into the data directory, checked
  against the entry's ``md5`` if it has one
- ``acknowledgements`` — the sources of the engine's data, a text each
  with its citation and the acknowledgement its terms ask for; the REPL's
  ``.credits`` prints those of the engine and of the engines it extends
- ``probabilistic_choice`` — uniform probabilistic choices over an existing
  predicate, declared as YAML mappings (``source`` and an optional
  ``description``)
- ``resamplings`` — replicates of a probabilistic choice for confidence
  intervals, ``name: {choice: selected_study, n: 500, scheme: bayesian,
  seed: 0}``, queried with ``RESAMPLE[name](pred(x)) = b`` (see the
  tutorial :doc:`tutorial_datalog`, section 10.7); a ``scheme: subsample``
  without ``size`` is a template, queried with ``RESAMPLE[name, size](...)``
- ``sparse_views`` — relations also kept as sparse matrices, built with
  the engine (so before the REPL server forks its sessions, which share
  them): ``activated: [voxel, study]`` holds ``activated`` as a matrix
  whose rows are its voxels and columns its studies, and a third sort,
  of one column, gives the values of the entries (``term_in_study_tfidf:
  [study, term, tfidf]``).  The sorts are those of the predicate's
  ``arguments``, each once; the view spans all of them.  The predicate is
  a stored relation or a rule renaming one (as the ``EUCLIDEAN`` rule of
  ``activated``).  The entities of a sort are numbered alike in every
  view (one :class:`~nl_core.relational_algebra.linear_algebra.EntityIndex`
  per sort, a voxel ``(i, j, k)`` being one entity); the engine's
  ``sparse_views`` holds the
  :class:`~nl_core.relational_algebra.linear_algebra.SparseView` of each
  predicate, a ``scipy.sparse`` CSR matrix with int32 indices, of
  booleans when there is no value (its ``weighted()`` matrix, of
  float64 entries over the same indices, is the one to multiply: ``R @
  R.T`` counts the studies two regions share).  A view of a predicate
  the engine does not define (one a lightweight engine leaves out) is
  not built.  The probabilistic solver reads them when it computes sums
  of products as contractions; with ``[PROBABILISTIC_SOLVER]
  contractions`` off in the configuration, no view is built.  A build
  keeps the views with its tables (``derived_tables``) and the next one
  reads them memory-mapped, shared by the processes.  The
  engines of ``coordinate_meta_analysis`` declare ``activated`` and the
  activations of the atlases
- ``sparse_view_indexes`` — views of ``sparse_views`` also kept by their
  column entities (a
  :class:`~nl_core.relational_algebra.linear_algebra.ColumnIndex`, the
  view's ``by_columns``): for each, the row entities it is stored with,
  and the values of a view that has some (the entries of a view without
  values are 1 and not stored).  A product of the view with an operand
  of a few of its column entities, whose entries are at most
  ``[PROBABILISTIC_SOLVER] index_share`` (a tenth) of the view's, reads their entries alone
  rather than the whole view: ``activated`` (``[activated]`` in the
  engines of ``coordinate_meta_analysis``) by the studies of a term.
- ``materialised`` — deterministic predicates of the engine's rules
  solved once, in their order, when the engine is built, and stored as
  relations in place of their rules, marked as having no duplicate rows:
  a query reads them as it reads a stored relation, rather than deriving
  them. A build keeps their tables with its tables (``derived_tables``),
  named from the rules they are solved from and the relations those read.
  A predicate that depends on a probabilistic one is left a rule. A
  program cannot add a rule to a materialised predicate, as to any stored
  relation. The engines of ``coordinate_meta_analysis`` declare
  ``mentions``, ``term_in_study`` and ``term_studies``, selections and a
  count of the TF-IDF weights of the terms (10 million on neurostore).
  Inherited lists are concatenated.
  Kept with the build's tables apart from the views, memory-mapped and
  shared as they are; on neurostore, 4 GB for the 1 billion entries of
  ``activated``
- ``ontologies`` — list of OWL/RDF ontologies to load: ``url`` (a URL or
  a local path), ``urls`` (several files loaded together), or the triples
  of a SPARQL endpoint (see :ref:`ontologies-from-an-endpoint` below), and
  the ``format``, ``individuals``, ``names`` and ``negation`` options of
  :meth:`~neurolang.frontend.NeurolangPDL.load_ontology`; ``negation:
  open`` makes ``~`` of the ontology's classes and properties hold of what
  its disjointness axioms entail, and of nothing without one, where the
  default, ``closed``, is negation as failure (see
  :ref:`ontologies-open-negation`); another value is refused
- ``text_embeddings`` — semantic search over document texts, registered as
  a similarity function (see :ref:`text-embeddings-section` below)
- ``predicates`` — schema metadata (arity, column names, description) used
  by ``--list-predicates``, the interactive REPL and the web UI; see
  :ref:`predicate-arguments` below
- ``assistant_guidance`` — how the LLM query assistant (``.ask``,
  ``neurolang-query --ask``) is to answer questions on the engine: added
  to its system prompt.  The coordinate meta-analysis engines ask for
  probabilistic answers over ``selected_study`` (counts for "how
  many"), activation as a peak within ``kernel_radius_mm`` of a point in MNI
  millimetres, the Destrieux atlas for the classical anatomy of the
  cortex and the Schaefer and Tian atlases for the functional anatomy
- ``examples`` — example queries, as a list under ``datalog``; the
  interactive REPL suggests the first one at startup and lists them all in
  ``.help`` (by default it suggests obtaining the first declared predicate)
- ``questions`` — questions in English that the REPL in the browser lists
  first, a click putting one in the box of the query assistant; each is
  one of the questions of ``assistant_examples``, of which the tests check
  the queries.  The query examples are folded under them
- ``assistant_examples`` — the bank of questions with their ``datalog``
  queries from which the LLM query assistant takes its
  few-shot examples (see :doc:`query_assistant`)

The long entries, ``examples``, ``assistant_examples`` and
``assistant_guidance``, are kept out of ``engines.yaml``, in files of the
engine's directory next to it (see `Files of an engine`_).

The init phases run in the order described in :doc:`concepts`: builtins,
base symbols, Python init, downloads, templates, atlases, Datalog init,
relations, text embeddings, probabilistic choices, ontologies and sparse
views.

Example — the ``neurosynth`` engine (abridged)::

    engines:
      neurosynth:
        description: >
          Neurosynth database — forward and reverse inference over
          reported activation peaks, TF-IDF term frequencies, and a
          probabilistic choice over studies.
        requires_mni_mask: true
        use_base_symbols: true
        builtins: [exp, log, startswith]
        python_init: "neurolang.utils.engines.neurosynth.init"
        atlases:
          schaefer:
            predicate_name: schaefer
            n_rois: 100
            resolution_mm: 2
            yeo_networks: 17
        datalog_init: |
          study_with_peaks(S) :- peak_reported(I, J, K, S)
          mentions(s, t) :- term_in_study_tfidf(s, t, v), (v > 0.03)
          weighted_mention(s, t, w) :- term_in_study_tfidf(s, t, w)
        predicates:
          peak_reported:
            arity: 4
            columns: [i, j, k, study_id]
            description: "Reported activation peaks in voxel coordinates"
          study:
            arity: 1
            columns: [study_id]
            description: "All study identifiers"
          term_in_study_tfidf:
            arity: 3
            columns: [study_id, term, tfidf]
            description: "Term frequency–inverse document frequency values"

In this engine ``term_in_study_tfidf`` has columns ``(study_id, term,
tfidf)``, and the derived ``mentions(s, t)`` relation keeps the same
order: ``(study_id, term)``.  ``weighted_mention(study_id, term, tfidf)``
holds the same rows as ``term_in_study_tfidf`` under a shorter name.  The
``selected_study`` uniform choice over studies is registered by the Python
init module.

.. _predicate-arguments:

Predicate arguments and sorts
-----------------------------

A predicate may declare its ``arguments``: the entities it relates, in
column order, each of a ``sort`` spanning one or more ``columns`` of a
``type``.  The arity of a predicate, in the sense of the entities it
relates, is the number of its arguments, not of its columns: a voxel
``(i, j, k)`` is one argument, so ``reports(study_id, i, j, k)`` relates
a study and a voxel::

    reports:
      description: "Studies reporting an activation peak at a voxel"
      arguments:
        - {sort: study, columns: [study_id], type: int}
        - {sort: voxel, columns: [i, j, k], type: int}

``columns`` and ``arity`` (the number of columns) are then derived from
the arguments, and ``entities`` holds the number of arguments; declared
``columns`` or ``arity`` must agree with them.  A sort spans the same
columns everywhere.  ``probability: true`` marks a probabilistic symbol,
whose probability column is not an argument.
:func:`~neurolang.utils.engine_registry.get_signatures` returns the
arguments of each predicate.

A sort of points may declare its ``space``: ``space: voxel`` marks the
indices ``(i, j, k)`` of a grid, and ``space: mm`` coordinates
``(x, y, z)`` in millimetres in the space of the engine's template, the
MNI image of an engine with ``requires_mni_mask`` (``nl.template`` on the
engine :func:`~neurolang.utils.engine_registry.build_engine` returns).
The grid of a sort of voxels is that of the template unless the sort
names another with ``grid``: that of an atlas of the engine, by its key
under ``atlases``.  The Schaefer atlas of ``neurosynth`` has its own
2 mm grid, which ``labels`` and ``schaefer_voxels`` index::

    atlases:
      schaefer: {n_rois: 100, resolution_mm: 2, yeo_networks: 17}
    sorts:
      voxel: {columns: [i, j, k], type: int, space: voxel}
      mni: {columns: [x, y, z], type: float, space: mm}
      atlas_voxel:
        columns: [i, j, k]
        type: int
        space: voxel
        grid: schaefer

A grid is ``template`` or the key of an atlas of the engine, and only a
sort of ``space: voxel`` names one; the configuration is rejected
otherwise.  The engine holds the image of each grid in ``nl.grids``, by
name: the template's, as ``template``, and each atlas's, registered
when the atlas is loaded.

The REPL's ``.save out.nii.gz`` (and ``.view``) writes a result on a
grid, with its shape and affine.  Each column of the result has the sort
of the argument of the predicate its variable is in, in the last query:
``ans(x, y, z) :- voxel(x, y, z)`` holds voxel indices of the template
grid, whatever the names of its columns, ``ans(l, i, j, k) :- labels(l,
i, j, k)`` indices of the Schaefer atlas grid.  With a template, each
atlas is resampled to it (nearest neighbour) when it is loaded, so the
voxel (i, j, k) of an atlas is that of ``voxel`` and of the peaks.  The
sorts follow from
the predicates declaring their ``arguments``, then from the rules defined
from them, in Datalog.  The
columns of a ``space: voxel`` sort are written as they are on its grid,
those of an ``mm`` sort converted to the nearest voxel of the template.
A column of unknown sort, such as one of a relation loaded with
``.load``, is of the sort it is named as.  ``--voxel I J K`` and ``--mm
X Y Z`` give the columns, on the template's grid (see ``.help save``).

A sort of region labels names, with ``atlas``, the atlas whose regions
it labels, by its key under ``atlases``; it has one column and no
``space``.  Its name is ``label`` or ends in ``_label``, and the tests
check that every such sort of the engines names an atlas: without one,
``.view`` cannot draw its regions::

    destrieux_label:
      columns: [label]
      type: str
      atlas: destrieux

A sort labelling the regions of several atlases names them all, the
first being the one whose grid they are painted on; a label is looked
up in each in turn::

    schaefer400_tian_label:
      columns: [label]
      type: str
      atlas: [schaefer400, tian]

A result with a column of such a sort is then a result on the regions of
the atlas: ``.save out.nii.gz`` and ``.view`` paint each region, on the
atlas's grid, with the value of its row (``ans(l, p) :- PROB[...]``),
and ``.view`` shows a result with two such columns, pairs of regions and
a value, as a network over the brain, a node at the centre of each
region and an edge per pair (see ``.help view``).  The values labelling
each region in the image of the atlas, by name, are those of the atlas
the engine records under that key, ``nl.atlases`` (see
:func:`~neurolang.utils.engine_registry.atlas_label_values`).

The interactive REPL completes the columns of an entity together
(``i, j, k``).

A note on the ``datalog_init`` syntax: the text Datalog parser does not
distinguish variables from predicate names by case, so ``S`` and ``s`` are
both variables, and the final ``.`` of a rule is optional.  Comparisons must
be written between parentheses, as in ``(v > 0.03)``.  See
:doc:`tutorial_datalog` for the full syntax.

.. _text-embeddings-section:

Text embeddings
---------------

A ``text_embeddings`` entry embeds the title and abstract of every
document of a relation with SPECTER2 and registers a function
``function(query, doc)`` returning the cosine similarity between a
free-text query and a document, ``nan`` for an id that is not in the
relation (see :doc:`tutorial_text_embeddings`)::

    text_embeddings:
      study_abstracts:
        ids_from: study                 # first column holds the document ids
        source: pubmed                  # ids are PubMed ids
        model: allenai/specter2_base
        document_adapter: allenai/specter2
        query_adapter: allenai/specter2_adhoc_query
        function: query_similarity
        similarity_gate: 0.75           # the default
        description: "Similarity between a query and a study abstract"

It also registers ``function_cutoff(query)``, here
``query_similarity_cutoff``, computed once per text: the 95th percentile
of the positive similarities of the documents to the query text, or
``inf`` if the mean similarity of its 20 closest documents is below
``similarity_gate``, a text that no document is about.  The
meta-analysis engines define with them the studies about a text::

    similar_study(q, s) :- study(s) & (v == query_similarity(q, s)) & (c == query_similarity_cutoff(q)) & (v >= c)

the top 5% of the studies closest to the text, or none (see
:ref:`similarity-threshold`).

``source`` is ``pubmed`` (titles and abstracts fetched from the NCBI
E-utilities), a table of texts, local or remote::

        source:
          file: https://example.org/documents.tsv
          id_column: id
          text_columns: [title, abstract]   # first column is the title

or texts the engine already holds as predicates ``p(id, text)``, which is
how the meta-analysis engines embed the titles and abstracts of their
studies, ``study_title`` and ``study_abstract`` (see *The publications of
the studies*)::

        source:
          predicate: study_abstract
          title_predicate: study_title      # optional

``model``, ``document_adapter`` and ``query_adapter`` default to the values
above.  The engine build only reads the ids.  Texts are fetched and
embedded on the first query that uses the function, and cached under
``{data_dir}/{engine}/embeddings/``.  An engine whose entry is that of an
engine it extends shares its caches: ``{engine}`` is the most basic
non-abstract engine of its ``extends`` chain with the same resolved entry
(``neurosynth`` for ``neurosynth_iit``, ``neurostore`` for
``neurostore_iit``; see ``engine_registry.embeddings_owner``).  The engine
keeps embeddings in its own directory when the shared ones are of other
documents (its study set differs), or when only its own directory has
them.  The embeddings can be computed ahead
of time with ``python -m neurolang.utils.text_embeddings --engine
neurosynth --data-dir neurolang_data``.

.. _engine-cache:

Starting an engine without finding its tables again
---------------------------------------------------

Most of the build of the ``neurosynth`` engine, 58 s natively and 112 s in a
browser, finds what never changes for the same data: the studies activating
the regions of the atlases (48 s natively), and, from nilearn, the MNI mask
resampled to the grid of the engine, the voxels of the brain and of the cortex
on it, and where the atlases are, for which nilearn and scikit-learn are
imported, which takes more than a second and several in a browser.
:func:`~neurolang_apps.utils.engine_registry.build_engine` keeps all of them in
``DATA_DIR/ENGINE/engine_cache``, in files named by their kind and by what they
depend on, and reads them when they are there. Then nilearn is not imported at
all, the build takes 6 s natively and 8 s in a browser, and the page starts in
23 s instead of 127 s. A change of the atlas, the peaks, the radius or the
resolution makes other files; a file that is missing, damaged or cannot be
written means only that the table is found again. The MNI mask is named by
the resolution alone, so remove the files (``--clear``) if the template
changes.

The files hold arrays, an image and text, nothing of Python or of a version of
numpy or pandas, so the terminal REPL and the REPL in the browser read the same
ones, whichever implementation of Python wrote them. The engine itself cannot
be kept: its expressions cannot be pickled, and a snapshot of the memory of
Pyodide is 780 MB (270 MB compressed).

The tables an engine's rules derive from its source tables while it is built
are kept apart, as Arrow files of ``DATA_DIR/derived_tables``, one directory
for all engines: the pairs of points of a Euclidean bound, as ``activated``,
the voxels of the brain within reach of each peak (46 million rows for
``neurosynth``, 137 million for ``neurostore``, 35 s to find). Each file is
named by a checksum of the rows of the source tables it was derived from
(``brain_mask``, ``peak_reported``) and of the rule's bound
(:class:`~neurolang_apps.utils.engine_cache.DerivedTables`): another release
of the data makes another one, and engines deriving the same table from the
same data (``neurostore``, ``neurostore_iit``) find the same file. A file
kept is read memory-mapped, in under a second, its columns views of it, whose
pages the processes reading it share and the system may drop and read again
when memory is short. Only the build keeps them: a session's own rules
derive their tables as they are, and the browser, whose data zip does not
carry them, derives them too. Remove the directory to find them again.

The large source tables of the build are kept there the same way, each named
by a checksum of what it is found from, which is all it depends on: the
studies activating and covering the regions of the atlases and the points of
the regions (by the atlas image, its labels, the rows of the peaks and the
radius or kernel), the relation files of ``relations`` (by their bytes), the
bootstrap replicates of ``resamplings`` (by the rows of the choice, ``n``,
the scheme and the seed), and NeuroStore's peaks, TF-IDF and labels of the
studies (by the files of the release, the grid and the options). The next
build maps them rather than reading the arrays of ``engine_cache`` into
Python objects and finding them again. The tables held as Python objects
(the regions of an atlas) are not kept. ``build_engine(...,
map_tables=False)`` builds without any of them, as the build of the
browser's bundle and ``python -m neurolang_apps.utils.engine_cache`` do: the
files the browser reads are then all written.

``python -m neurolang_apps.utils.engine_cache ENGINE -d DATA_DIR -r MM`` builds
the engine at the resolution it will be used with, so that the tables are
kept; ``--list`` lists them and ``--clear`` removes them;
``neurolang-query --no-engine-cache`` builds the engine without reading or
writing them. The build of the browser's bundle (``doc/make_repl_bundle.py``,
run by the documentation workflow) keeps them in the data zip, 3.6 MB, builds
the engine from them and without them to check that the trimmed data suffices
for both, and stops if it kept none.

Sharing configuration between engines
-------------------------------------

Settings common to several engines live in an ``abstract`` engine that the
concrete ones pull in with ``extends``.  The built-in ``neurosynth`` and
``neurostore`` engines both extend ``coordinate_meta_analysis``, which
provides the MNI mask, the base symbols, the sorts, the predicates and
their Datalog rules, and the text embeddings; it extends ``mni_atlases``,
the atlases Destrieux, Schaefer and Tian with the sorts, predicates and
rules of their labels and regions, and adds to each atlas the studies that
activate its regions (``activated``), which need the peaks.  The ``tracts``
engine extends ``mni_atlases`` too, and so has the same atlases, loaded the
same way.  Each engine adds its ``python_init`` and what is specific to its
database::

    engines:
      mni_atlases:
        abstract: true
        atlases:
          destrieux:
            predicate_name: destrieux
            points: {predicate_name: destrieux_points}
          tian:
            predicate_name: tian
            scale: 2
            points: {predicate_name: tian_points}

      coordinate_meta_analysis:
        abstract: true
        extends: mni_atlases
        atlases:      # merged into those of mni_atlases, atlas by atlas
          destrieux:
            activated: {predicate_name: destrieux_activated}
            covered: {predicate_name: destrieux_covered}
          tian:
            activated: {predicate_name: tian_activated}
            covered: {predicate_name: tian_covered}
        kernel_radius_mm: 6
        requires_mni_mask: true
        use_base_symbols: true
        datalog_init: |
          study_with_peaks(s) :- peak_reported(i, j, k, s).
        text_embeddings:
          study_abstracts: {ids_from: study, source: pubmed,
                            function: query_similarity}

      neurostore:
        extends: coordinate_meta_analysis
        python_init: "neurolang.utils.engines.neurostore.init"
        text_embeddings:
          study_abstracts:
            source: {predicate: study_abstract}   # replaces ``pubmed``

With several bases (``extends: [a, b]``) later ones override earlier ones,
and the engine's own entries override all of them.  Merging works per key:

- ``datalog_init`` texts are concatenated, inherited rules first;
- ``builtins``, ``downloads``, ``ontologies``,
  ``dimension_type_predicates``, ``assistant_examples``,
  ``hidden_predicates``, ``solver_mixins``, ``acknowledgements`` and
  ``python_init`` (a single module is a list of one) are concatenated
  without duplicates, and ``assistant_guidance`` texts as
  ``datalog_init``;
- mappings (``atlases``, ``templates``, ``relations``, ``sorts``,
  ``predicates``, ``text_embeddings``, ...) are merged recursively by
  OmegaConf, so an engine can change one parameter of an inherited entry;
  setting an entry to ``null`` removes the inherited one (a list cannot
  replace a mapping, nor a mapping a list);
- every other value is replaced (``description``, ``requires_mni_mask``,
  ...).

A base reached by two paths (``extends: [a, b]`` where both ``a`` and
``b`` extend ``c``) is merged once, where it is first reached: its rules
are not defined twice.  Unknown bases and cyclic ``extends`` chains raise
``ValueError``.

Files of an engine
------------------

Every file ``<engine>/*.yaml`` in the directory of the built-in
``engines.yaml`` is merged into the entry of its engine, in the order of
the file names, with OmegaConf (``OmegaConf.merge``, which merges
mappings and replaces lists: a key is best set in one file only).  The
built-in engines keep there

- ``<engine>/examples.yaml``: the queries the REPL shows (``examples``)
  and the questions of the query assistant (``assistant_examples``);
- ``<engine>/guidance.yaml``: the ``assistant_guidance``.

``structural_connectivity/`` and ``functional_connectivity/`` hold those
of the structural and of the resting-state functional connectivity, which
``coordinate_meta_analysis`` extends (both, after the abstract
``connectivity_atlases``, the atlas of 400 Schaefer parcels and the sorts
of the gradients they share);
``coordinate_meta_analysis/`` holds the examples and the guidance shared by
``neurosynth`` and ``neurostore``, and ``neurostore/examples.yaml`` adds the
questions on NeuroStore's own predicates: an engine inherits
``assistant_examples`` as it inherits ``builtins``, those of its bases
first.  The OmegaConf interpolation ``${engines.<engine>.<key>}`` can refer
to any value of the composed configuration.  An engines file given to
the functions of :mod:`~neurolang_apps.utils.engine_registry` as
``yaml_path`` is read alone.

The ``neurostore`` engine
-------------------------

``neurostore`` loads the NeuroStore database (the one behind Neurosynth
Compose, which NiMARE fetches with ``fetch_neurostore``).  It downloads a
release archive from ``neurostore.org``, verifies its checksum and caches it
under ``<data_dir>/neurostore/<version>``; ``NEUROLANG_NEUROSTORE_RELEASE``
selects the release (``latest``, ``nightly`` or e.g. ``2026-10``).  It has
all the predicates of ``neurosynth``, with the same names and columns.
Study ids are NeuroStore's alphanumeric strings.  NeuroStore ships no term
table, so ``term_in_study_tfidf`` is computed from the study abstracts with
scikit-learn (words and sequences of two or three, so that terms such as
``working memory`` exist; English stop words, terms in at least 30 studies,
values above ``1e-3``) and is not comparable with Neurosynth's
curated-vocabulary values.  Peaks in spaces other than MNI or Talairach are
dropped.  It adds ``study_title(study_id, title)``,
``study_abstract(study_id, abstract)``, and
``study_concept(study_id, concept)`` / ``study_domain(study_id, domain)``,
the cognitive concepts and domains that an LLM extracted from the tasks of
each study.

Like ``neurosynth``, it defines the ``lift``, ``relative_risk``,
``uniformity`` and ``ratios`` of a term (:doc:`tutorial_neurosynth_tests`).
With SPECTER2 over its abstracts it also defines them for a free text,
``uniformity_llm('a description', i, j, k, u)`` and the like.

Its SPECTER2 ``query_similarity(query, study)`` embeds those titles and
abstracts; precompute the embeddings with ``python -m
neurolang.utils.text_embeddings --engine neurostore --data-dir
neurolang_data``.

The publications of the studies
-------------------------------

``neurosynth`` and ``neurostore``, and the engines extending them, have the
title, abstract, year and journal of each study: ``study_title(study_id,
title)``, ``study_abstract(study_id, abstract)``, ``study_year(study_id,
year)`` and ``study_journal(study_id, journal)``, so that a query, and the
query assistant, restricts the studies to years or journals and conditions
on them as on a term::

    recent(s) :- study_year(s, y), (y >= 2010), (y <= 2015)
    active(l, s) :- destrieux_activated(l, s), selected_study(s)
    cond(s) :- recent(s), mentions(s, 'pain'), selected_study(s)
    ans(l, p) :- PROB[active(l, s) // cond(s)] = p

Neurosynth's metadata holds the titles, years and journals; the abstracts
are PubMed's, asked for at the first build of the engine (about 70
requests of two hundred studies, four to five minutes; less with an
``NCBI_API_KEY``) and kept in
``<data_dir>/neurosynth/pubmed_abstracts.json``. A NeuroStore release holds
the titles, abstracts and journals but not the years, PubMed ids and DOIs:
they are those NeuroStore lists for its studies, about twenty requests of ten thousand
studies (700 MB, a few minutes) at the first build, kept in
``<data_dir>/neurostore/<version>-studies.parquet``. Both also have the identifiers of each study,
``study_pmid(study_id, pmid)``, its PubMed id as an integer, and
``study_doi(study_id, doi)``, its DOI in lower case without
``https://doi.org/``, the same in every engine: a Neurosynth study's id is
its PubMed id, and NeuroStore lists those of its studies (97% have one, 99%
a DOI; 14,358 of the 14,371 Neurosynth studies are in NeuroStore's 2026-11
release). The PubMed ids match the studies of the two databases: the
studies of a NeuroStore query saved with ``.save`` and loaded in
Neurosynth, joined on ``study_pmid``. Match on them rather than on the
DOIs, which the two databases give differently for 1.8% of their common
studies (one of them wrong: Neurosynth gives two studies the same DOI). The next builds ask for
nothing; without the network, the studies not kept have no abstract or
year, with a warning, until the next build. The journals are named as each
database names them (``Neuron``, but ``The Journal of neuroscience : the
official journal of the Society for Neuroscience`` in Neurosynth). In the
browser the tables are those of the page's data.

The Cognitive Atlas
-------------------

Both ``neurosynth`` and ``neurostore`` load the Cognitive Atlas ontology
with ``ontologies`` (see :doc:`tutorial_cognitive_atlas`), next to the
``cognitive_task`` relation: its classes, labels, definitions and axioms are
facts and constraints that queries use with the engine's data, in the
open-world manner of NeuroLang.  Because ``ontologies`` is loaded before
``datalog_init``, the rules of an engine can use the ontology's predicates,
as ``cogat_subclass_of`` and ``cogat_measures`` do.

.. _ontologies-from-an-endpoint:

Ontologies from a SPARQL endpoint
---------------------------------

An entry of ``ontologies`` may read its triples from a SPARQL endpoint,
its ``endpoint``, rather than from a file.  An endpoint is never read whole:
the entry says which triples with one of

- ``query``: a ``CONSTRUCT`` query of the endpoint;
- ``graph``: the IRI of a named graph, all of its triples;
- ``classes_under``: the IRI of a class, it and its subclasses at any
  depth, with their ``rdfs:subClassOf`` and labels, and the object
  properties that they are the subject of, with their labels (``part of``,
  named ``bfo_part_of`` by ``names: label``).

.. code-block:: yaml

   ontologies:
     # the 727 regional parts of the brain of UBERON, with their labels
     - endpoint: https://ubergraph.apps.renci.org/sparql
       classes_under: http://purl.obolibrary.org/obo/UBERON_0002616
     - endpoint: https://example.org/sparql
       query: |
         PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
         CONSTRUCT { ?c rdfs:subClassOf ?d } WHERE { ?c rdfs:subClassOf ?d }
       max_triples: 100000

The reply is kept in ``<data_dir>/<engine>/sparql/``, named by the endpoint
and its query, and read from there on the next builds; deleting it fetches
it again.  A reply is refused when it is too large, and the endpoint has a
time to answer; an entry may change these limits, whose defaults are those
of ``neurolang_apps/utils/sparql_endpoint.yaml``:

.. code-block:: yaml

   max_triples: 500000     # the most triples of a reply, else it is refused
   max_megabytes: 200      # the most megabytes of a reply, else it is refused
   timeout: 120            # seconds to wait for the endpoint
   user_agent: "NeuroLang (+https://github.com/NeuroLang/NeuroLang)"  # sent to the endpoint, which public endpoints (Wikidata, DBpedia) ask to identify the client
   retries: 2              # the times a request is asked again after a status of retry_statuses that gives a Retry-After
   retry_statuses: [429, 503]  # the HTTP statuses of a busy endpoint: the request waits for the Retry-After and is asked again
   retry_after_max: 30     # the most seconds of a Retry-After that is waited for (a longer one is waited for this long)
   refused_statuses: [400, 413, 414, 422, 500]  # the HTTP statuses of a refused query (500: an endpoint that rejects a heavy query so, Virtuoso, Blazegraph, where a server-side timeout is also a 500): a join asked at once then falls back to its atoms (a client timeout, a dropped connection, a 429 or 503 is the user's)
   row_cap_header: X-SPARQL-MaxRows  # the header with which an endpoint tells the most rows it answers (DBpedia: 10000); a reply with that many rows may be cut, and is an error
   max_rows: 100000        # the most rows a live relation asks of the endpoint
   max_template_inputs: 5  # the most constants a required column of a template (a search) is bound to, each a search of the endpoint's service; more is refused
   batch_iris: 1000        # classes or properties asked together in one query
   text_languages: [en]    # a text of a live query matches these language tags too
   graphs: []              # the graphs a live query reads (FROM); default: the FROM of the entry's query, else the endpoint's default graph
   log_level: INFO         # the level of the log of each live query, shown by the REPL
   log_characters: 2000    # the most characters of a live query's text in its log
   xml_starts: ["<?xml", "<rdf:RDF"]  # a reply of type text/plain starting so is RDF/XML (the NLM's MeSH endpoint calls it text/plain)
   xml_head_bytes: 1024      # the bytes of the start of a reply looked at for xml_starts
   names: label            # how a live ontology's predicates are named, unless the entry sets names
   live_builtins: [lcase, ucase, str_contains, strstarts, strends, strlen, regex]  # functions a live load adds to the engine, the text functions a query asks of the endpoint (see loose_text_functions)
   loose_text_functions: [lcase, ucase]  # case functions pushed as a pre-filter though an endpoint may map some letters differently from Python (the rows are checked here too); [] pushes none
   agent_advice:           # what the query assistant is told after a failed live request, by cause
     timeout: "Do not run the same query again: name the entity by a constant label in a live atom, or ask for fewer rows."
     refused: "Do not run the same query again: name the entity by a constant label in a live atom, or ask for fewer rows; if it is refused again, the endpoint cannot answer it."
     failed: "Do not run the same query again: the endpoint cannot be read now; answer from the relations that can be read, or tell the user."
   paths: true             # a recursive pair of rules over a live property of IRIs (T(x, y) :- p(x, y); T(x, z) :- p(x, y), T(y, z)) is asked of the endpoint as the property path p+; false: the rules are evaluated here
   path_unbound: refuse    # refuse: such a closure with neither end bound (not tied to a constant, directly or by the triples of the query) is an error; allow: it is asked anyway, which may exceed the endpoint's time limit
   templates: {}           # relations the entry defines by a SPARQL graph pattern of ?v0, ?v1... (the columns), as {name: {sparql: "?v0 <p> ?c . ?c <q> ?v1 .", doc: "what it says", required: [1], iris: [0]}}: only a trusted entry (an engine's ontologies, or the preset of the server's admin for the endpoint's address) has them, never a statement; a query asks a template with its constants in VALUES (alone, or as a group joined with the other live atoms in one SELECT), and required columns must be bound to constants; iris: the columns whose values are IRIs

A public endpoint ends a query on its own time limit and asks its clients
for a name and some patience: Wikidata's query service stops a query at
60 s, so an entry for it should set ``timeout: 55`` (the default is
longer), and ``user_agent`` names the client (change it to give a contact).
A reply of status ``retry_statuses`` (429, 503) that gives a ``Retry-After``
in seconds is waited for, at most ``retry_after_max`` s, and asked again,
``retries`` times at most, else it is an error; one without a
``Retry-After`` (or with one that is not a number of seconds, as a date, or
is negative) is an error at once.  A request thus waits (``retries`` + 1) *
``timeout`` + ``retries`` * ``retry_after_max`` seconds at most.  An endpoint that caps its answers
tells its cap in the header ``row_cap_header`` (DBpedia: ``X-SPARQL-MaxRows:
10000``): a reply of that many rows or more may be cut, and is an error.

In the REPL, ``.ontology ENDPOINT --query CONSTRUCT``, ``--graph IRI`` or
``--classes-under IRI`` loads the same into a session (see :doc:`repl`).

An entry with ``live: true`` (``--live`` in the REPL) keeps the triples as
the ontology, its classes, properties and axioms, but not the instances:
every class and property of the ontology is a relation that the endpoint
answers when a query reads it, as ``SELECT ?v0 WHERE { ?v0 a <class> }`` or
``SELECT ?v0 ?v1 WHERE { ?v0 <property> ?v1 }``, and nothing is copied: a
second query asks again, a query asks once.  The IRIs and texts of the body
of a rule are in the query (``VALUES``, found by the endpoint's index), a
text as an ``xsd:string`` and a literal of each language
of ``text_languages`` (not found: a text in another language or with a
region subtag, as ``@en-GB`` with ``[en]``, one of another datatype, as
``xsd:date``, a plain literal, on a store that keeps it apart from an ``xsd:string`` (RDF 1.0), an IRI that is not a web address, as ``urn:``, and a blank
node).  An atom asked alone binds a column only if every atom of its
relation in the body has a constant there (as ``p(x, 'a'), p(y, 'b')`` has,
not ``p(x, 'a'), p(y, z)``), for the rows are then compared with the
constant by value, a literal of the text of an IRI, or a text of any
language, matching it; a join asked at once (below) binds the constant of
each atom, so that ``label(t, 'temporal lobe'), part_of(c, t)`` is found
by index, except in a negation (a text there is compared by value, so
the join is not asked at once); when a join falls back to its atoms
(the endpoint refuses it, with a status of ``refused_statuses`` (400, 413,
414, 422, 500), or answers
more than ``max_rows`` or its ``row_cap_header``; a client ``timeout``, a
dropped connection or a failure of the endpoint is an error, not asked again
by atoms, but on Blazegraph and Virtuoso a server-side timeout is an HTTP 500,
a refused status, so it is asked again atom by atom), a text constant of an atom whose
relation another atom reads without a constant is compared by value, so
that a literal in another language may then match; the other
conditions (a number) filter the rows afterwards, as literals of any
datatype may match them; ``individuals`` and ``live`` exclude each other; more
than ``max_rows`` rows are an error that asks for a constant, never a
truncated answer; ``NEUROLANG_SPARQL_MAX_ROWS``, which the admin console
of a REPL server sets in its sessions, changes the default ``max_rows``.
Queries computing probabilities do not read live relations.  Each query
asked is logged (``neurolang_apps.utils.sparql_endpoint``, at
``log_level``) with its endpoint, rows or refusal, time and text, and the
REPL shows it in the log of the query that asked it, the records at the
default ``log_level`` and above. A part of a body that is not asked in one
query is logged too, with the reason (*not asked in one query (a join of
columns by position, or a cross product)*), before its atoms are asked.

A live property declared ``owl:ObjectProperty`` whose transitive closure the
rules of a program define, ``T(x, y) :- p(x, y)`` and ``T(x, z) :- p(x, y),
T(y, z)`` (or ``T(x, z) :- T(x, y), p(y, z)``), with no other rule for
``T``, is asked as the property path ``?x <p>+ ?y`` in one query, not
derived round by round (``rdfs:subClassOf``, Wikidata's ``wdt:P279``, MeSH's
``broaderDescriptor``); see :doc:`sparql_pushdown`.  A closure with neither
end bound (by a constant, or by another atom of the body, which is joined to
it) is an error that says to bind one, for the endpoint would enumerate the
whole closure and may end it on its time limit; ``path_unbound: allow``
asks it anyway, and ``paths: false`` leaves the rules to be evaluated here.

A relation of an endpoint that is no single class or property, as the entities
a text names, the class of a Wikidata item (``wdt:P31/wdt:P279*``), or a
property of a property, is defined by a ``templates`` entry of the
``ontologies`` of an engine: a name, and a SPARQL graph pattern of the
variables ``?v0``, ``?v1``, ... that are its columns (written with full IRIs,
or the prefixes of the endpoint, as ``wikibase:``, which need no declaration;
it has no ``#`` comment, which one line would swallow).  The relation is live as the others: a query
that reads it with a constant in a column asks the endpoint the pattern with
that constant in ``VALUES`` (a text as the literals of ``text_languages``),
rows over ``max_rows`` are an error that asks for a constant, and the
columns of ``required`` must be bound, which a search needs; ``iris`` are the
columns whose values are IRIs (a join compares such columns, never literals).  Wikidata's
entity search, a ``SERVICE`` that the endpoint answers by calling the
MediaWiki API, is one:

.. code-block:: yaml

   ontologies:
     - endpoint: https://query.wikidata.org/sparql
       live: true
       names: local
       timeout: 55
       query: "CONSTRUCT { <http://www.wikidata.org/prop/direct/P279> a <http://www.w3.org/2002/07/owl#ObjectProperty> } WHERE {}"
       templates:
         wikidata_search:
           doc: "Wikidata entities whose label or alias matches the text (the search of Wikidata, in English): wikidata_search(text, entity); the text is a constant."
           required: [0]
           iris: [1]
           sparql: >-
             SERVICE <http://wikiba.se/ontology#mwapi> {
             <http://www.bigdata.com/rdf#serviceParam> <http://wikiba.se/ontology#endpoint> "www.wikidata.org" ;
             <http://wikiba.se/ontology#api> "EntitySearch" ;
             <https://www.mediawiki.org/ontology#API/search> ?v0 ;
             <https://www.mediawiki.org/ontology#API/language> "en" .
             ?v1 <http://wikiba.se/ontology#apiOutputItem> <https://www.mediawiki.org/ontology#API/item> . }

``ans(e) :- wikidata_search("hippocampus", e)`` is then one request that gives the items
(``wd:Q74363``...).  A template is joined with the other live atoms in one
``SELECT``, or asked alone when a required column is unbound (:doc:`sparql_pushdown`).
Only a trusted entry has templates: a pattern may call a ``SERVICE`` of any
endpoint, so the REPL's ``.ontology`` has no option for them.  A server with an
admin console trusts them for an address: the ``templates`` of a preset of the
console (Wikidata's ``wikidata_search`` is one, in ``settings.yaml``), which
the sessions get with the preset's address (``NEUROLANG_SPARQL_TEMPLATES``);
the ``.ontology`` of that address has them, whatever its query, and no other
address has.  A preset carries no limits (the preset's ``wikidata_search`` is
the template alone): the admin sets ``timeout: 55`` in the ``ontologies`` entry
of an engine, as above; the ``.ontology`` of a session has the defaults of
``sparql_endpoint.yaml`` (a query then ends at the endpoint's 60 s, not before).

The live relations that the rules of a program read without a constant, as
the classes and properties a rule reads on every row of the ontology, are
asked together, ``batch_iris`` IRIs in a ``VALUES`` per query
(``SELECT ?c ?v0 ?v1 WHERE { VALUES ?c { <p> <q> } ?v0 ?c ?v1 . }``), not one query
each; a batch over ``max_rows`` or that the endpoint refuses is asked one by
one.  A rule that reads a relation with no rows is not evaluated.

The live atoms of a rule body that read one endpoint are asked together,
in one query of their join: ``p(x, y), q(y, z)`` asks
``SELECT DISTINCT ?x ?y ?z WHERE { ?x <p> ?y . ?y <q> ?z . }``, the
endpoint joining them on their shared variables, with the IRIs of the body
in ``VALUES`` as asked above.  The chase translates the body into
relational algebra as always; each largest part of the plan reading live
relations of one endpoint that SPARQL is asked becomes one query, else its
joins of them do (``PushToSources`` in ``nl_core``, ``SparqlPattern`` in
``sparql_pushdown``), and the rest runs here.  A comparison of a column
with a constant (``<``, ``<=``, ``>``, ``>=``, ``!=``, ``==``) is a
``FILTER`` that keeps the rows SPARQL does not compare as Python does (an
order of texts excepted, made here: endpoints collate them differently, Java
ones by UTF-16 code units): an
integer constant filters the ``xsd:integer`` literals, a text the
``xsd:string`` ones (an integer by the cast of its text, so that an ill-typed
``"abc"^^xsd:integer``, an error in SPARQL, is kept), and the rows are compared
here too, as are those of the other datatypes (a date, a decimal, a double);
a text with a code point escape (``\u0041``), which SPARQL reads first, or a
line break is neither in ``VALUES`` nor in a ``FILTER``; values Python does
not compare (a text and a number) have each atom asked on its own, as a comparison
of an IRI with a number or a condition of a function do, and a class that the
ontology's axioms make a rule (the subclasses of a class).  A comparison of two
columns is not pushed, but the join under it is.  A negated atom whose
variables are the body's is a ``MINUS`` of the join of the body and that atom:
``p(x, y), ~q(x)`` asks ``?x <p> ?y . MINUS { ?x <p> ?y . ?x a <q> . }``.  A
row taken away has the terms of a row of the body, so comparing terms takes
away the rows that comparing values does, but for the join itself (a literal
of the text of an IRI of the negated atom is not taken away, see below); that
join is not asked if it compares a constant here, or a literal.  A negated
atom with all the body's variables, ``p(x), ~q(x)``, is a ``MINUS`` of itself
(``?x a <p> . MINUS { ?x a <q> . }``) if each variable is an IRI in both,
else it is compared here.  Atoms sharing no variable (a cross product) are
not asked together, nor is a group joined on a variable that is not an IRI
in both atoms it joins (``p(x, y), q(z, y)``, ``p(x, y), q(y)``), which may
compare a literal with an IRI of its text; such a join is made here.  A
variable is an IRI as a subject, or as the value of a property that the
loaded ontology declares ``owl:ObjectProperty`` (``y`` above, if each property whose value ``y`` is is
one), whose values are IRIs, never literals.  The rows of a pushed part,
joined or filtered, are typed as a whole, so a column's type may differ from
that of the same atoms asked one by one when its values mix types: those make
a column of ``52`` and ``"x"`` texts, so that ``"52" != 52``, where the
``FILTER`` compares ``52`` as an integer and drops it.  A pushed
join is on IRIs or blank nodes, never literals, so it compares terms as
the rows are compared (a variable twice in an atom, ``p(x, x)``, is the one case
where a literal of the text of the subject's IRI is not kept), and
a column of numbers joined with one of IRIs gives no rows rather than an error;
likewise, a comparison is made on the rows of the join only, so a text compared
with a number is an error only if the join keeps it, and a number beyond
64 bits compared with a column that is not of numbers answers, where the atoms
asked one by one raise ``OverflowError``.

How a body is translated to SPARQL, and why the answers are exact, is
described in :doc:`sparql_pushdown`.

A server that confines its sessions (``neurolang.confine``) lets them ask
the endpoints of the list of the admin console only (*SPARQL endpoints*):
the addresses of its presets (Bgee, Uberon, MeSH and Wikidata at first, see the
REPL page's *Preset* menu) and the other whole addresses added, kept next to
the users file and given to the sessions, the running ones too, in
``NEUROLANG_CONFINE_ENDPOINTS``.  A redirection to another address is followed only if the
session may ask that one.  The live relations of an engine's own
``ontologies`` are the server's, not bound by it.

The ``tracts`` engine
---------------------

``tracts`` is tractography, ``neurolang_apps.utils.engines.tracts`` (the extra
``tracts`` of ``neurolang-apps``; without it the engine fails to build,
with a message that says so).  It extends ``mni_atlases``: its atlases are
those of ``neurosynth`` (Destrieux, Schaefer, Tian, about 270 KB downloaded
on the first build), without the studies that activate them and without
the MNI mask.  A program loads its tractograms with the commands
``.load_tractogram`` and ``.index_tracts``, which its ``solver_mixins``
entry,
``neurolang_apps.utils.engines.tracts.frontend:TractsCommandsMixin``, adds
to the solver;
``.index_tracts(t, "destrieux")`` indexes a tractogram in MNI152 by an
atlas of the engine, whose label names are those of its relation:
``label("destrieux", l, name, h)`` joins ``destrieux(name, region)``.  An
atlas of its own is loaded as any engine loads one, ``.load_atlas("fs",
"wmparc.mgz", "FreeSurferColorLUT.txt", kind="freesurfer",
space="MNI152")``, and indexed by its name; ``.index_tracts`` gives its
labels the terms of the vocabulary by the term mapping of its kind
(FreeSurfer, Destrieux, Tian) or by ``term_mapping=...``.  It
asks where the streamlines go in the vocabulary of
tractography, Datalog rules that its ``python_init``
(``neurolang_apps.utils.engines.tracts.frontend``) gives the engine:
``traverses(x, term, h)``,
``endpoint_in(x, e, term, h)``, ``anterior_of(x, term, h)`` and the like
(the engine's ``DESIGN.md``, section 16).  The same ``init_engine``
gives it the hooks with which ``.view`` draws a result of streamline ids
``x`` on the label image of the atlas.  The ends of the streamlines are
also points in millimetres, ``endpoint_point(x, e, px, py, pz)``, stored
as the points of the atlases are, so that the parcels near the ends are
found with a tree::

   near(x, e, n) :- endpoint_point(x, e, ex, ey, ez),
       schaefer_points(mx, my, mz, n),
       (EUCLIDEAN(ex, ey, ez, mx, my, mz) <= 3)

The uncinate fasciculus of
tract_querier is the engine's ``examples/uncinate.dl``::

   neurolang-query --engine tracts --file uncinate.dl
   neurolang-query --engine tracts -i --file uncinate.dl   # then .view

The ``neurosynth_tracts`` engine
--------------------------------

``neurosynth_tracts`` is both, ``extends: [neurosynth,
meta_analysis_tracts]``, the abstract engine ``meta_analysis_tracts``
extending ``coordinate_meta_analysis`` and ``tracts``: the
studies, terms, peaks and Cognitive Atlas of ``neurosynth``, its atlases
with the studies that activate their regions (``schaefer_activated(label,
study)``...) and the centres of their voxels in millimetres
(``schaefer_points(x, y, z, label)``...), and the commands, vocabulary and
``.view`` of ``tracts``.  Their common base ``mni_atlases`` is merged once,
and both ``python_init`` run, ``neurosynth``'s then
``neurolang_apps.utils.engines.tracts.frontend``.
It needs the extra ``tracts``, and ``embeddings`` for ``similar_study``
(SPECTER2; without it a query that uses it fails with a message saying what
to install).  The ends of the streamlines of a bundle, ``endpoint_point(x,
e, x, y, z)``, join the points of the parcels within a distance, and the
parcels the studies that activate them:
The engine's ``examples/uncinate_cogat.dl`` asks which Cognitive Atlas
concepts the studies of the parcels the uncinate fasciculus connects are
about::

   neurolang-query --engine neurosynth_tracts --file uncinate_cogat.dl

``neurosynth_iit`` adds the abstract engine ``iit_tractogram``: the
downloads and the commands that load the whole-brain tractogram of the IIT
Human Brain Atlas v3, index it by its wmparc and import tract_querier's
bundles.  ``neurostore_tracts`` (``extends: [neurostore,
meta_analysis_tracts]``) and ``neurostore_iit`` (``extends:
[neurostore_tracts, iit_tractogram]``) are the same over the studies of
``neurostore``, with the same questions of the query assistant.

To add a new engine, append an entry to ``engines.yaml`` and (if needed)
provide a ``python_init`` module whose ``init_engine`` function populates the
engine's symbol table.  The ``neurolang-query`` CLI and the web server will
automatically pick up the new engine.
