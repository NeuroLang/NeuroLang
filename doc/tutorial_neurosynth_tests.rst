.. _tutorial-neurosynth-tests:

Neurosynth's Association and Uniformity Tests as Probability Ratios
===================================================================

Neurosynth [yarkoni2011]_ maps each term with two tests on the counts of
studies activating each voxel:

- the *uniformity test* (formerly "forward inference"): is the
  proportion of the studies of the term activating the voxel different
  from its average over the brain?
- the *association test* (formerly "reverse inference"): are the term and
  the activation of the voxel independent?  The map comes with the
  posterior probability of the term given the activation, for a uniform
  prior of 0.5.

Both are :math:`\chi^2` tests, and both reduce to a ratio of probabilities
which is 1 when there is no effect.  With ``selected_study`` the uniform
choice over the :math:`N` studies of the ``neurosynth`` engine, every
probability of a query is a count of studies divided by :math:`N`, so
these ratios are queries of the engine.


The ratios
----------

Let :math:`T` be the event that the selected study has the term and
:math:`A_v` that it activates the voxel :math:`v`.

**Association.**  :math:`T` and :math:`A_v` are independent if and only
if the *lift*

.. math::

   L_v = \frac{P(A_v \mid T)}{P(A_v)} = \frac{P(T \mid A_v)}{P(T)}
       = \frac{P(A_v \land T)}{P(A_v)\, P(T)}

is 1, and the :math:`\chi^2` statistic of the test is :math:`N` times the
squared distance of the lift to 1:

.. math::

   \chi^2_\text{association} = N\, (L_v - 1)^2\,
       \frac{P(A_v)\, P(T)}{P(\lnot A_v)\, P(\lnot T)}.

The *relative risk* :math:`RR_v = P(A_v \mid T) / P(A_v \mid \lnot T)` is
also 1 under independence, and Neurosynth's posterior for a prior of 0.5
is :math:`RR_v / (1 + RR_v)`.

**Uniformity.**  The average over the :math:`M` voxels of the mask of
:math:`P(A_v \mid T)` is itself a probability: with ``selected_voxel`` a
uniform choice over the voxels and :math:`V` the voxel it selects, it is
:math:`\bar p = P(A_V \mid T)`, the probability that the selected study
activates the selected voxel, given the term.  The ratio

.. math::

   U_v = \frac{P(A_v \mid T)}{P(A_V \mid T)} = M\, P(V = v \mid A_V, T)

is 1 under uniformity, and, with :math:`N\, P(T)` the number of studies
of the term,

.. math::

   \chi^2_\text{uniformity} = N\, P(T)\, (U_v - 1)^2\,
       \frac{\bar p}{1 - \bar p}.


Predefined in the engines
-------------------------

The ``neurosynth`` and ``neurostore`` engines define these ratios for any
term, so that a query is one line, with the term as a constant (the engine then
computes the rules for it only)::

    ans(i, j, k, uniformity) :- uniformity('working memory', i, j, k, uniformity)
    ans(i, j, k, lift) :- lift('vision', i, j, k, lift)
    ans(i, j, k, lift, relative_risk, uniformity) :-
        ratios('pain', i, j, k, lift, relative_risk, uniformity)

``lift``, ``relative_risk``, ``uniformity`` and ``ratios`` are the quantities
of the previous section, as predicates ``(term, voxel, ratio…)``, and they are
listed by ``--list-predicates``.  Their definitions are the rules of the
next section, with three differences: a term is in a study when its TF-IDF is
above 0.001 (``term_in_study``), a study activates the voxels of the whole
brain within 6 mm of its peaks (``activated``; ``brain_mask``), and the
average of the uniformity test is over the brain rather than over
``cortical_mask``, so that the subcortical structures, the cerebellum and
the hippocampus are in the map; ``selected_voxel`` is the uniform choice over
the voxels of the brain.  The maps of *working memory* take about ten seconds
for the uniformity ratio and half a minute for the three ratios on the 2 mm
grid.  In the ``neurostore`` engine the terms are those of
:ref:`its TF-IDF <tutorial-cognitive-atlas>`.  A probabilistic query needs
the term as a constant: without one the rules cannot be rewritten for it.

Free-text queries
-----------------

The same ratios exist for a free text instead of a term, with the suffix
``_llm``: ``uniformity_llm``, ``lift_llm``, ``relative_risk_llm`` and
``ratios_llm``.  The studies of the "term" are then the 5% of the studies
closest to the text, by the cosine similarity of the SPECTER2 embeddings of
their title and abstract to the text (see :doc:`tutorial_text_embeddings`)::

    ans(i, j, k, u) :- uniformity_llm('cortical response to noxious heat applied to the skin', i, j, k, u)

``study_similarity(text, study, similarity)`` gives the similarity of every
study with a text, and ``similar_study(text, study)`` the studies of the top
5%, which one can use in rules of one's own.  As for a term, the text is a
constant of the query.  Neither it nor the predicates can be computed for
every text, so they are left out of ``solve_all``.  The first query embeds the
abstracts (the model, about 430 MB, and the embeddings are cached; see
:doc:`tutorial_text_embeddings` to compute them ahead of time) and needs
``pip install "neurolang[embeddings]"``.

SPECTER2 is for descriptions that do not contain the term: for a keyword,
its TF-IDF, that is ``uniformity('pain', ...)``, is the better selection.  On
36 Neurosynth terms described by three sentences that contain neither the
term nor its variants, the map of the studies close to the text identified the
term among the 36 first in about a third of the cases, against a fifth for the
TF-IDF of the same sentence.

In the REPL
-----------

Neurosynth works on the 2 mm MNI grid, a study activating the voxels
within 6 mm of its peaks, and a term being in the studies with a TF-IDF
above 0.001.  Start the REPL of the ``neurosynth`` engine on the 2 mm
grid::

    neurolang-query -i --engine neurosynth -d neurolang_data -r 2

and paste this block at the prompt.  It computes the lift and the
uniformity ratio of the term ``vision`` over the voxels of
``cortical_mask``, shows the five voxels of the largest uniformity
ratios, and opens both maps in the viewer.  Each line is preceded by a
``%`` comment saying what it computes, which the REPL skips.  The rules
which differ from the engine's, being over the cortex, end with
``_cortex``, as a second rule for a predicate of the engine would add to
its rules rather than replace them::

    % T, term_in_study(s, t), and P(T), p_term(t, PROB), are the engine's: the TF-IDF of the term t in the study s is above 0.001
    % A_v: the study s activates the voxel (i, j, k) of the cortex, within 3 voxels (6 mm) of one of its peaks
    activation(i, j, k, s) :- cortical_mask(i, j, k) & peak_reported(i1, j1, k1, s) & (EUCLIDEAN(i, j, k, i1, j1, k1) <= 3)
    % M: the number of voxels of the cortex
    n_voxels(count(i, j, k)) :- cortical_mask(i, j, k)
    % V: a uniform choice over the voxels of the cortex, each of probability 1 / M
    selected_voxel_cortex(i, j, k) ^ (1 / m) :- cortical_mask(i, j, k) & n_voxels(m)
    % P(A_v): the probability that the selected study activates the voxel
    p_a_cortex(i, j, k, PROB) :- activation(i, j, k, s) & selected_study(s)
    % P(A_v | T): the probability that a study with the term activates the voxel
    p_a_given_t_cortex(t, i, j, k, PROB) :- (activation(i, j, k, s) & selected_study(s)) // (term_in_study(s, t) & selected_study(s))
    % P(A_V | T): the same for the selected voxel, the average of P(A_v | T) over the cortex
    p_any_voxel_given_t_cortex(t, PROB) :- (activation(i, j, k, s) & selected_voxel_cortex(i, j, k) & selected_study(s)) // (term_in_study(s, t) & selected_study(s))
    % the lift P(A_v | T) / P(A_v), the relative risk P(A_v | T) / P(A_v | not T) and the uniformity ratio P(A_v | T) / P(A_V | T)
    ratios_cortex(t, i, j, k, lift, relative_risk, uniformity) :- p_a_given_t_cortex(t, i, j, k, pat) & p_a_cortex(i, j, k, pa) & p_term(t, pt) & p_any_voxel_given_t_cortex(t, pbar) & (lift == pat / pa) & (relative_risk == pat * (1 - pt) / (pa - pat * pt)) & (uniformity == pat / pbar)
    % sort the results by decreasing uniformity ratio
    .sort uniformity:desc
    % show the first 5 rows
    .head 5
    % the ratios of the term vision: magic sets compute the rules above for it only
    ans(i, j, k, lift, uniformity) :- ratios_cortex("vision", i, j, k, lift, relative_risk, uniformity)
    % open the lift and uniformity maps in the viewer
    .view

The REPL runs the rules as one submission, then each dot-command and the
query in turn, and prints the following; on a terminal, it opens the
viewer in the browser rather than telling to::

    defined activation/4
    defined n_voxels/1
    defined selected_voxel_cortex/3
    defined p_a_cortex/4
    defined p_a_given_t_cortex/5
    defined p_any_voxel_given_t_cortex/2
    defined ratios_cortex/7
    Running query...
    ╭────┬────┬────┬───────────────────┬────────────────────╮
    │ i  │ j  │ k  │ lift              │ uniformity         │
    ├────┼────┼────┼───────────────────┼────────────────────┤
    │ 74 │ 32 │ 38 │ 5.217901365952598 │ 10.953869296339628 │
    │ 73 │ 32 │ 36 │ 5.121273562879402 │ 10.953869296339628 │
    │ 72 │ 32 │ 37 │ 5.55224704372663  │ 10.576149665431366 │
    │ 74 │ 32 │ 37 │ 4.917084854014599 │ 10.198430034523103 │
    │ 73 │ 32 │ 38 │ 5.05757299270073  │ 10.198430034523103 │
    ╰────┴────┴────┴───────────────────┴────────────────────╯
    102691 rows · showing 1–5 · .more for next
    Query completed in 14.75 s
    Saved NIfTI image to: /var/folders/m_/9f8m55cs45g8_36d1wx67_jc0000gr/T/neurolang_view_6xbrumiu.nii.gz (102691 voxels of the 99×117×95 template grid, value: the max of 'lift' per voxel)
    Saved NIfTI image to: /var/folders/m_/9f8m55cs45g8_36d1wx67_jc0000gr/T/neurolang_view_5iz4zp45.nii.gz (102691 voxels of the 99×117×95 template grid, value: the max of 'uniformity' per voxel)
    Colormap of 'lift': one-sided, the image has no negative values (--symmetric for a symmetric one).
    Colormap of 'uniformity': one-sided, the image has no negative values (--symmetric for a symmetric one).
    Saved the viewer to: /var/folders/m_/9f8m55cs45g8_36d1wx67_jc0000gr/T/neurolang_view_r_39o2rq.html
    Open it in a browser to see the image.

The comments say what each line computes; some points need more words:

- The term is only given in the query, ``ratios_cortex("vision", ...)``:
  magic sets pass the constant ``"vision"`` to ``ratios_cortex``, then to
  ``p_term``, ``p_a_given_t_cortex``, ``p_any_voxel_given_t_cortex`` and
  ``term_in_study``, so that the probabilistic rules are only computed
  for this term.  Change it in the query to map another one; the rules
  stay defined.
- ``activation`` holds the voxels within 6 mm, 3 voxels of the grid, of a
  peak of each study, the ``EUCLIDEAN`` distance being in voxels.
- ``p_any_voxel_given_t_cortex`` is :math:`\bar p = P(A_V \mid T)`, a single
  probability per term: the selected study and the selected voxel are
  chosen independently, so it is the average over the :math:`M` voxels
  of :math:`P(A_v \mid T)`.
- ``ratios_cortex`` divides the probabilities.  The relative risk is computed
  from them, as :math:`P(A_v \mid \lnot T) = (P(A_v) - P(A_v \mid T)
  P(T)) / (1 - P(T))`, rather than with a query conditioned on
  ``~term_in_study(s, t)``, which is slower.

The voxels of the largest uniformity ratios, ``(74, 32, 38)`` and
``(73, 32, 36)`` of the grid, are at :math:`(50, -70, 4)` and
:math:`(48, -70, 0)` mm in MNI space, in the right lateral occipital
cortex (inferior division), around the motion area MT+ (V5): the
studies of vision activate them 11 times more often than the average
voxel of the cortex.

``.view`` shows each value column of the result as an overlay, here
``lift`` and ``uniformity``, each from the 95th percentile of its
values, with its colormap and colour bar; the read-out gives both values
at the cursor, here at the right lateral occipital cortex:

.. image:: _static/neurosynth_vision_view.png
   :alt: The lift and uniformity maps of vision in the viewer

The ``Overlay`` list chooses the map the controls apply to, and
``shown`` hides it; ``uniformity``, drawn over ``lift``, covers it where
both pass their threshold, until ▼ draws it under ``lift``.  The voxels without a value, those that no
study of the term activates, are 0 and not drawn; ``.view --fill 1``
gives them the ratio of no effect instead.  Add ``relative_risk`` to the
head of ``ans`` for a third overlay, its infinite values being drawn as
its largest finite one.

The second row of controls sets NiiVue's display: ``View`` shows one
slice, the three slices or the 3D render, ``Layout`` lays the three
slices out in a row, a column or a grid, ``with 3D`` adding the render;
``Drag`` chooses what a drag with the right button does (contrast, pan
and zoom, measure); the crosshair, the gamma of the background, NiiVue's
own colour bars, orientation cube and ruler, the radiological
convention, the interpolation and a clip plane of the render have their
controls too.  On the views, the keys V and C cycle the views and the
clip planes.

Notes:

- The mask is that of ``cortical_mask``: the average of the uniformity
  test is over the cortex, whereas Neurosynth's is over the whole brain.
- A voxel which no study of the term activates is not in the result: its
  ratios are 0.  The relative risk is infinite at a voxel which only the
  studies of the term activate.
- The lift and the relative risk are largest at voxels which few studies
  activate, where they are the least stable: to rank the voxels as
  Neurosynth's association test does, use the mutual information of
  :ref:`the next section <neurosynth-mutual-information>`.

.. _neurosynth-mutual-information:

Ranking the voxels as Neurosynth does
-------------------------------------

Neurosynth's association map is not a map of the lift: it is the
:math:`z`-score of the :math:`\chi^2` test, kept where it passes a false
discovery rate of 0.01.  The statistic multiplies the squared distance of
the lift to 1 by :math:`N\, P(A_v)\, P(T) / (P(\lnot A_v)\, P(\lnot T))`,
which weighs down the voxels that few studies activate.  The two maps
differ most for a frequent term.  *prefrontal* is in 4,400 of the 14,371
studies, so its lift is at most :math:`1 / P(T) = 3.27`, and that maximum
is reached at :math:`(12, -104, 18)` mm, in the occipital pole, which only
2 studies activate, both of them with the term.  Neurosynth's largest
:math:`z`, 10.1, is at :math:`(42, 38, 30)` mm, in the right dorsolateral
prefrontal cortex, where 247 of the 473 studies activating the voxel have
the term: a lift of only 1.71.

The *mutual information* of :math:`T` and :math:`A_v` is the expectation
of the logarithm of the lift over the four combinations of the term and
the activation,

.. math::

   I_v = \sum_{x \in \{T, \lnot T\}} \sum_{y \in \{A_v, \lnot A_v\}}
       P(x, y) \log \frac{P(x, y)}{P(x)\, P(y)},

0 under independence, and :math:`2 N I_v` is the likelihood-ratio
statistic of the same independence test, which follows the same
:math:`\chi^2` distribution with one degree of freedom.  It is a rule over
the probabilities that the engine predefines, ``p_term``, ``p_a`` and
``p_a_given_t``, the probabilities of the four combinations being

.. math::

   P(T, A_v) = P(T)\, P(A_v \mid T), \quad
   P(T, \lnot A_v) = P(T) - P(T, A_v), \quad
   P(\lnot T, A_v) = P(A_v) - P(T, A_v), \quad
   P(\lnot T, \lnot A_v) = 1 - P(A_v) - P(T) + P(T, A_v).

The rule keeps the voxels which the term activates more often than the
other studies do, :math:`P(A_v \mid T) > P(A_v)`, as Neurosynth's
positive map does::

    mutual_information(t, i, j, k, mi) :- p_a_given_t(t, i, j, k, pat) & p_a(i, j, k, pa) & p_term(t, pt) & (pat > pa) & (mi == pt * pat * log(pat / pa) + pt * (1 - pat) * log((1 - pat) / (1 - pa)) + (pa - pt * pat) * log((pa - pt * pat) / (pa * (1 - pt))) + (1 - pa - pt + pt * pat) * log((1 - pa - pt + pt * pat) / ((1 - pa) * (1 - pt))))
    ans(i, j, k, mi) :- mutual_information("prefrontal", i, j, k, mi)

It takes about 25 seconds on the 2 mm grid.  To compare it with Neurosynth,
take the 5% of the 235,375 voxels of ``brain_mask`` with the largest
values of each map, 11,769 voxels, and measure the overlap of the two sets
with the Dice coefficient, :math:`2 |A \cap B| / (|A| + |B|)`.  For *prefrontal*, against Neurosynth's association
map (its image 4382, downloaded from
https://neurosynth.org/api/images/4382/download):

==========================================================  ======
Map ranking the voxels                                       Dice
==========================================================  ======
``mutual_information``                                       0.826
:math:`z` of the :math:`\chi^2` test, recomputed             0.824
:math:`P(A_v \mid T) - P(A_v)`                               0.707
Lift :math:`P(A_v \mid T) / P(A_v)`, or the relative risk    0.514
:math:`P(A_v \mid T)`                                        0.227
==========================================================  ======

The mutual information ranks the voxels as the :math:`z`-score does: the
:math:`z` recomputed from the same counts overlaps no more with
Neurosynth's map, so what differs comes from the data, such as how the
Talairach peaks are converted to MNI, rather than from the statistic.  The voxels of its top 5% are activated by a
median of 246 studies, against 143 for the lift's.

A probability of association can be derived from it: comparing the model
in which the term and the activation are independent with the one in
which they are not, the Bayesian information criterion approximates the
log of the Bayes factor by :math:`N I_v - \tfrac{1}{2} \log N`, so that,
for a prior of 0.5,

.. math::

   P(\text{association} \mid \text{data}) \approx
       \frac{1}{1 + \sqrt{N}\, e^{-N I_v}},

which ranks the voxels as :math:`I_v` does.

.. _neurosynth-exact-fwe:

An exact test corrected over the whole brain
--------------------------------------------

The :math:`z`-score of the association test of a term is one test per
voxel, and its false discovery rate (0.01 in Neurosynth) controls the
proportion of false positives among the voxels it keeps, not the chance
of one at all.  To correct the tests over the whole brain, the default
here is the false discovery rate, as in Neurosynth, with Bonferroni's
family-wise error rate as the stricter option; neither needs a
permutation: the null that the term is unrelated to the
activations has a closed form.

Let :math:`N` be the number of studies, :math:`n_T` those of the term
:math:`T`, :math:`K_v = N\, P(A_v)` those that activate the voxel
:math:`v`, and :math:`x_v = n_T\, P(A_v \mid T)` those of the term that
do.  A permutation of the labels picks :math:`n_T` studies at random,
without replacement, so under the null the number :math:`X` of them
that activate :math:`v` is hypergeometric,
:math:`X \sim \mathrm{Hypergeom}(N, K_v, n_T)`, exactly the distribution
that the random permutations sample.  The one-sided test, for an
activation above the base rate as in Neurosynth's positive map, is
Fisher's exact test:

.. math::

   p_v = P(X \ge x_v) = \sum_{x \ge x_v}
       \frac{\binom{K_v}{x} \binom{N - K_v}{n_T - x}}{\binom{N}{n_T}}.

There is no floor: the :math:`p`-value is computed, not counted, and can
be as small as :math:`10^{-300}`.  The family is the :math:`m` voxels
that some study activates (those of ``p_a``), among which the voxels of
no study of the term have :math:`p_v = 1`.  The family-wise error rate
is controlled by Bonferroni's rule, :math:`m\, p_v \le \alpha`, which
holds whatever the dependence between the voxels, and the false
discovery rate, the default, by the procedure of Benjamini and Hochberg
(``fdr_adjust``), as Neurosynth does [yarkoni2011]_.

The builtin ``hypergeometric_pvalue(x, total, successes, draws)`` is
:math:`P(X \ge x)`; it rounds its counts to the nearest integer, so that
the products of a proportion and a number of studies are passed as they
are, and it takes the columns of a relation at once.  Count the studies
of the term in the query, so that no number is written in it, for the term
*pain*::

    n_studies(count(s)) :- study(s)
    n_term(count(s)) :- term_in_study(s, 'pain'), study(s)
    some_hit(i, j, k) :- p_a_given_t('pain', i, j, k, pat)
    p_voxel(i, j, k, p) :- p_a_given_t('pain', i, j, k, pat), p_a(i, j, k, pa), n_studies(t), n_term(n), (p == hypergeometric_pvalue(pat * n, t, pa * t, n))
    p_voxel(i, j, k, 1.0) :- p_a(i, j, k, pa), ~some_hit(i, j, k)
    n_tested(count(i, j, k)) :- p_voxel(i, j, k, p)

The rules, in order: :math:`N`, :math:`n_T`, the voxels that the studies
of the term activate (``p_a_given_t`` has a row only for these),
:math:`p_v` from :math:`x_v` (``pat * n``), :math:`K_v` (``pa * t``),
:math:`N` and :math:`n_T`, the :math:`p_v = 1` of the other voxels of
``p_a``, which the negation selects, and :math:`m`.

The voxels with a false discovery rate of 0.05, the default, are found
in two rules.  ``fdr_adjust(p)`` is an aggregation in a rule head: it
returns a table of the Benjamini-Hochberg adjusted :math:`p`-values
[benjamini1995]_, :math:`\tilde p_{(i)} = \min_{j \ge i} \min(1, m\,
p_{(j)} / j)`, which ``fdr_adjusted(table, p)`` looks up for each voxel; a
voxel has a false discovery rate of 0.05 when its adjusted :math:`p`-value
is at most 0.05, and that is what the rule returns::

    fdr_table(fdr_adjust(p)) :- p_voxel(i, j, k, p)
    ans(i, j, k, q) :- p_voxel(i, j, k, p), fdr_table(f), (q == fdr_adjusted(f, p)), (q <= 0.05)

``fdr_threshold(p, alpha)`` is the alternative that returns only the
cutoff, the largest :math:`p_v` that the procedure keeps, for a rule
``ans(i, j, k, p) :- p_voxel(i, j, k, p), cutoff(c), (p <= c)`` with
``cutoff(fdr_threshold(p, 0.05)) :- p_voxel(i, j, k, p)``; it keeps the
same voxels.

The stricter alternative controls the family-wise error rate at 0.05 with
Bonferroni's rule, in place of the last two rules, with the corrected
:math:`p`-value :math:`m\, p_v` (not capped at 1, which the condition makes
moot)::

    ans(i, j, k, p_fwe) :- p_voxel(i, j, k, p), n_tested(m), (p_fwe == p * m), (p_fwe <= 0.05)

This FDR rule is the default test of the engines' assistant.  These rules were
checked against scipy's Fisher exact test
(``scipy.stats.fisher_exact``) and the corrections computed with numpy on
a small example, with the same :math:`p`-values and the same voxels.

.. _neurosynth-permutation-fwe:

A permutation test corrected over the whole brain
-------------------------------------------------

The Bonferroni rule of the exact test above, the stricter option next to
its default false discovery rate, is valid whatever the dependence between the voxels, and conservative for the neighbouring
voxels that the kernel of ``activated`` makes strongly dependent.  The
minimum :math:`p`-value of a permutation test, the minP of Westfall and
Young [westfall1993]_ (see also [nichols2002]_), controls the
family-wise error rate, the probability of at least one false positive
voxel over the whole brain, by comparing the :math:`p`-value of each voxel
with the smallest one of the brain under the null, which accounts for the
dependence.

The null is that the term is unrelated to the activations: the studies
that have it are no different from any set of the same size.  Let
:math:`n_T` be the number of studies of the term :math:`T`.  A
permutation of the labels picks :math:`n_T` studies at random, without
replacement, and :math:`x_v^{(b)} = n_T\, P^{(b)}(A_v)` of them activate
the voxel :math:`v`, on the replicate :math:`b` of :math:`B`.  The exact
:math:`p`-value of the voxel on the replicate, :math:`p_v^{(b)} =
P(X \ge x_v^{(b)})`, is that of the section above, computed by the same
``hypergeometric_pvalue``, and the statistic is :math:`s_v = -\log p_v`,
for the term and for the replicates alike.  A voxel with many studies
and one with few are thus on the same scale, which the standardised count
does not give.  The maximum statistic of a replicate is
:math:`M^{(b)} = \max_u s_u^{(b)}` (the smallest :math:`p`-value), and the
corrected :math:`p`-value of the voxel is

.. math::

   p^{\mathrm{FWE}}_v = \frac{1 + \#\{b : M^{(b)} \ge s_v\}}{B + 1}.

The 1 added to the count and to :math:`B` keeps the :math:`p`-value valid
when the permutations are drawn at random rather than enumerated
[phipson2010]_: it is never 0, the smallest being :math:`1 / (B + 1)`.
Since :math:`P(\min_u p_u \le p) \le m\, p`, this :math:`p`-value is never
above Bonferroni's :math:`m\, p_v` of the exact test, in expectation
(up to the Monte Carlo error, and the floor :math:`1 / (B + 1)`), and
below it when the voxels are dependent: that is the gain, which can be
nothing for independent voxels.

The replicates are those of ``perm_studies``, a resampling of the engine
with the ``subsample`` scheme.  ``RESAMPLE[perm_studies, n_T](p_a(i, j,
k, x)) = b`` is ``p_a(i, j, k, x)`` computed on the replicate ``b`` of a
random subset of :math:`n_T` studies: the proportion of them that
activate the voxel.  It resamples ``p_a``, the probability over all the
studies, never ``p_a_given_t``: the latter would condition on the term
inside each subsample, which is not the null.  The size is a number
written in the query, so count the studies of the term first::

    ans(count(s)) :- term_in_study(s, 'pain'), study(s)

which gives 516 studies, of the 14,371 of the ``neurosynth`` engine; the
``study(s)`` keeps the studies with peaks, which are those the replicates
draw from.  The
query for the term *pain* follows the rules of the exact test above, up
to ``n_tested``, which it uses, the term and the size being the two numbers
to change::

    null(b, i, j, k, x) :- RESAMPLE[perm_studies, 516](p_a(i, j, k, x)) = b
    s_null(b, i, j, k, s) :- null(b, i, j, k, x), p_a(i, j, k, pa), n_studies(t), n_term(n), (s == 0 - log(hypergeometric_pvalue(x * n, t, pa * t, n)))
    max_null(b, max(s)) :- s_null(b, i, j, k, s)
    n_replicates(count(b)) :- max_null(b, y)
    s_obs(i, j, k, s) :- p_voxel(i, j, k, p), (s == 0 - log(p))
    exceeding(i, j, k, b) :- s_obs(i, j, k, s), max_null(b, y), fwe_tie_tolerance(tol), (y >= s - tol)
    some_exceeding(i, j, k) :- exceeding(i, j, k, b)
    n_exceeding(i, j, k, count(b)) :- exceeding(i, j, k, b)
    p_fwe(i, j, k, p) :- n_exceeding(i, j, k, e), n_replicates(n), (p == (e + 1.0) / (n + 1.0))
    p_fwe(i, j, k, p) :- s_obs(i, j, k, s), ~some_exceeding(i, j, k), n_replicates(n), (p == 1.0 / (n + 1.0))
    ans(i, j, k, s, p) :- s_obs(i, j, k, s), p_fwe(i, j, k, p)

The rules, in order: the null on each replicate, :math:`-\log p_v^{(b)}`,
:math:`M^{(b)}` and :math:`B`, then :math:`s_v`, the replicates whose
maximum reaches the :math:`s_v` of a voxel, and the two cases of
:math:`p^{\mathrm{FWE}}_v`: a voxel that some replicates reach, and one that
none does, for which the count is 0 (a rule over ``exceeding`` has no row
for it, hence the negation).  The voxels to keep at a family-wise error
rate of 0.05 are those with ``p <= 0.05``.

The tie tolerance ``fwe_tie_tolerance`` is a fact of the engine.  A
study activates a voxel or not, so the statistics are functions of counts
and tie up to the float precision, and a tie counts as exceeding: a
replicate whose maximum is within the tolerance below :math:`s_v` reaches
it.  Without the tolerance, a tie lost to rounding would make :math:`p`
too small.

With :math:`B` replicates the smallest :math:`p^{\mathrm{FWE}}_v` is
:math:`1 / (B + 1)`.  To go below it, fit a generalized Pareto
distribution to the tail of the :math:`B` maxima of :math:`-\log p`
[knijnenburg2009]_, as recommended for brain imaging by [winkler2016]_.
Let :math:`u` be the :math:`1 - q` quantile of the maxima
(``gpd_tail_fraction``, a fact of the engine, is :math:`q`),
:math:`k = \#\{b : M^{(b)} > u\}`, and :math:`\sigma` and :math:`\xi` the
scale and shape fitted by maximum likelihood to the excesses
:math:`M^{(b)} - u` of these maxima.  Then, for :math:`s_v > u`, that is,
for an empirical :math:`p`-value of about :math:`q` or less,

.. math::

   p^{\mathrm{FWE}}_v \approx \frac{k}{B}
       \left(1 + \xi \frac{s_v - u}{\sigma}\right)^{-1/\xi},

and the empirical :math:`p`-value elsewhere (the rate :math:`k / B`
against the :math:`(1 + \#) / (B + 1)` of the empirical :math:`p`-value
leaves a small jump at :math:`u`, as in [knijnenburg2009]_ and
[peschel2026]_).  The fit needs enough excesses: permApprox's default is
at least 250 [peschel2026]_, the fact ``gpd_min_exceedances`` of the
engine, below which the empirical :math:`p`-value is kept, for any
number of excesses, even none.  At :math:`q = 0.1` that is :math:`B \ge
2500` replicates.  The ``perm_studies`` of the engine has :math:`B = 100`
(``n`` in ``engines.yaml``), too few: the rules below then return the
empirical :math:`p`-value, and :math:`B` must be raised for the tail to
act.  On the ``neurosynth`` engine on the 2 mm grid, over the whole
brain, the replicates alone (``RESAMPLE``) already take about 3 minutes
and 17 GB of memory at :math:`B = 100`, so a larger :math:`B` is for
smaller regions or coarser grids.

When :math:`\xi < 0` the fitted distribution has an upper end,
:math:`u - \sigma / \xi`, and a statistic beyond it would get :math:`p = 0`;
the builtin ``gpd_fit`` refits with the end constrained to lie beyond the
largest statistic [peschel2026]_, the largest observed :math:`s_v` being
its third argument.  ``gpd_fit(y, q, top, e)`` is an aggregation, as
``fdr_threshold``, that gives the tuple :math:`(u, \sigma, \xi, k / B)`,
which a rule binds and ``gpd_pvalue(fit, s, p_emp)`` takes, with the
empirical :math:`p`-value, to give the :math:`p`-value of the hybrid.  In
place of the last rule, ``ans``, of the block above::

    s_top(max(s)) :- s_obs(i, j, k, s)
    tail(gpd_fit(y, q, top, e)) :- max_null(b, y), gpd_tail_fraction(q), gpd_min_exceedances(e), s_top(top)
    ans(i, j, k, s, p) :- s_obs(i, j, k, s), p_fwe(i, j, k, pe), tail(f), (p == gpd_pvalue(f, s, pe))

The tail is fitted to :math:`k` maxima only, so the extrapolation below
:math:`1 / (B + 1)` is an estimate; the exact test has no such
approximation.  ``gpd_pvalue`` does not return less than
:math:`e^{-s_v} = p_v`, the exact :math:`p`-value of the voxel alone, which
the maximum over the voxels cannot be less likely to reach.

The false discovery rate of the same test needs no maximum: each voxel
has the permutation :math:`p`-value of its own count,
:math:`p_v = (1 + \#\{b : P^{(b)}(A_v) \ge P(A_v \mid T)\}) / (B + 1)`,
to which the builtin ``fdr_threshold(p, alpha)``, the procedure of
Benjamini and Hochberg, gives the cutoff.  Its family is the voxels of
``p_a``, as in the exact test, whatever the data of the term, with
:math:`p = 1` for those that no study of the term activates.  Replace the
last rule, ``ans``, of the block above by these rules, which reuse the
others::

    n_reached(i, j, k, count(b)) :- p_a_given_t('pain', i, j, k, x), null(b, i, j, k, y), fwe_tie_tolerance(tol), (y >= x - tol)
    reached(i, j, k) :- n_reached(i, j, k, e)
    p_perm(i, j, k, p) :- n_reached(i, j, k, e), n_replicates(n), (p == (e + 1.0) / (n + 1.0))
    p_perm(i, j, k, p) :- some_hit(i, j, k), ~reached(i, j, k), n_replicates(n), (p == 1.0 / (n + 1.0))
    p_perm(i, j, k, 1.0) :- p_a(i, j, k, pa), ~some_hit(i, j, k)
    cutoff(fdr_threshold(p, 0.05)) :- p_perm(i, j, k, p)
    ans(i, j, k, p) :- p_perm(i, j, k, p), cutoff(c), (p <= c)

With :math:`B` replicates the smallest :math:`p`-value is :math:`1 / (B +
1)`, and the procedure rejects :math:`k` voxels only if :math:`p_{(k)} \le
k \alpha / m`, for :math:`m` voxels in the family: it can reject only when
at least :math:`m / (\alpha (B + 1))` voxels reach :math:`p = 1 / (B +
1)`, about 20% of the voxels at :math:`B = 100`.  The map is therefore
usually empty at 100 replicates, and the number of replicates must be
larger for the false discovery rate than for the family-wise error rate.

The replicates of a size are drawn once and kept for the engine's life,
so the next query of the same size does not draw them again.  The
engine's ``perm_studies`` in ``engines.yaml`` sets their number.  These
rules were checked against the same test computed with numpy on a small
example, with the same :math:`p`-values.

.. [benjamini1995] Y. Benjamini and Y. Hochberg. Controlling the false
   discovery rate: a practical and powerful approach to multiple testing.
   *Journal of the Royal Statistical Society B* 57(1):289-300, 1995.
   doi:10.1111/j.2517-6161.1995.tb02031.x

.. [westfall1993] P. H. Westfall and S. S. Young. *Resampling-Based
   Multiple Testing: Examples and Methods for p-Value Adjustment*. Wiley,
   1993.

.. [yarkoni2011] T. Yarkoni, R. A. Poldrack, T. E. Nichols, D. C. Van
   Essen and T. D. Wager. Large-scale automated synthesis of human
   functional neuroimaging data. *Nature Methods* 8(8):665–670, 2011.
.. [nichols2002] T. E. Nichols and A. P. Holmes. Nonparametric permutation
   tests for functional neuroimaging: a primer with examples. *Human Brain
   Mapping* 15(1):1–25, 2002. doi:10.1002/hbm.1058
.. [phipson2010] B. Phipson and G. K. Smyth. Permutation p-values should
   never be zero: calculating exact p-values when permutations are
   randomly drawn. *Statistical Applications in Genetics and Molecular
   Biology* 9(1), Article 39, 2010. doi:10.2202/1544-6115.1585
   https://arxiv.org/abs/1603.05766 (https://www.alphaxiv.org/abs/1603.05766)
.. [knijnenburg2009] T. A. Knijnenburg, L. F. A. Wessels, M. J. T.
   Reinders and I. Shmulevich. Fewer permutations, more accurate
   P-values. *Bioinformatics* 25(12):i161–i168, 2009.
   doi:10.1093/bioinformatics/btp211
.. [winkler2016] A. M. Winkler, G. R. Ridgway, G. Douaud, T. E. Nichols
   and S. M. Smith. Faster permutation inference in brain imaging.
   *NeuroImage* 141:502–516, 2016. doi:10.1016/j.neuroimage.2016.05.068
.. [peschel2026] S. Peschel, A.-L. Boulesteix, E. von Mutius and C. L.
   Müller. permApprox: a general framework for accurate permutation
   p-value approximation. arXiv:2602.22975, 2026.
   https://arxiv.org/abs/2602.22975 (https://www.alphaxiv.org/abs/2602.22975)
