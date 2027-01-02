.. _probabilistic-lifting:

Lifted probabilistic inference
==============================

This page lists the strategies NeuroLang uses to compute the probability
of a query exactly by *lifted inference*, that is by translating the query
into a plan of relational algebra operations on probabilities, without
grounding the program into a propositional formula. It gives first the
algorithms of the literature that NeuroLang implements, whose correctness
is that of the papers cited, then NeuroLang's own additions to them, each
with the formula applied, when it applies and, in `Correctness of the
plans`_, its proof.

.. contents::
   :local:
   :depth: 2

.. note::

   ``REL_RISK[a // b] = r``, the relative risk :math:`P(a \mid b) / P(a \mid
   \lnot b)` (:doc:`tutorial_datalog`, 5.2.2), adds no strategy and changes no plan:
   it is a node of the intermediate representation (``RelativeRisk``),
   which the engine rewrites (``TranslateProbabilityMixin``) into the
   ``PROB`` rules of :math:`a`, :math:`b`
   and :math:`a \land b` (the conjunction of their formulas), per group
   :math:`g` of the variables of the events that occur elsewhere in the
   rule, and a rule that combines them,

   .. math::

       \mathrm{RR}_g = \frac{P[a \land b]\,(1 - P[b])}
       {(P[a] - P[a \land b])\,P[b]}.

   *Correctness.* In a possible world :math:`a` holds with :math:`b` or
   with :math:`\lnot b`, which exclude each other, so
   :math:`P[a] = P[a \land b] + P[a \land \lnot b]`, that is
   :math:`P[a \land \lnot b] = P[a] - P[a \land b]`, and
   :math:`P[\lnot b] = 1 - P[b]`. Whenever :math:`0 < P[b] < 1` the two
   conditional probabilities are defined,
   :math:`P[a \mid b] = P[a \land b] / P[b]` and
   :math:`P[a \mid \lnot b] = P[a \land \lnot b] / P[\lnot b]`, and their
   ratio, defined when :math:`P[a \land \lnot b] > 0`, is the formula. It
   holds for every dependence of :math:`a` and :math:`b`, and needs none of
   the independence hypotheses of the plans. The identity needs :math:`a`
   and :math:`b` to be events of the same possible worlds, with their
   variables bound apart: with a variable projected in both,
   :math:`\exists x\, a(x) \land \exists x\, b(x)` is not :math:`\exists
   x\, (a(x) \land b(x))`, so that case is refused. ``PROB`` leaves out the
   groups of probability 0: the groups are those where :math:`a` and
   :math:`b` have a positive probability (the rows of the two ``PROB``
   rules joined), the others having :math:`P[b] = 0`, or :math:`P[a] = 0`
   and a ratio :math:`0/0`; the probability of :math:`a \land b` is read
   as 0 where its rule has no row, by the sum over tagged terms of
   ``PROB[COUNT]``, so that a group where :math:`a` and :math:`b` exclude
   each other has the relative risk 0; and the groups with :math:`P[b] =
   1` or :math:`P[a] - P[a \land b] = 0` have no row.

   *Liftable exactly when* :math:`a`, :math:`b` *and* :math:`a \land b`
   *are.* The rules are three positive queries: the lifted solvers answer
   each by the plans of this page, with no negation, and the arithmetic
   after them is deterministic, so the ``REL_RISK`` is solved by them exactly when
   the three ``PROB`` rules are, and is an error with the lifted solvers
   only as soon as one is refused. It is solved where the hand-written
   ``PROB[a // ~b]`` is not: a :math:`b` that repeats a relation is outside
   the non-repeating queries with negation, while here no negation remains.
   The three queries share atoms and are solved one after the other, each
   planned on its own.

.. note::

   ``EXPECT[f; a] = e`` and ``EXPECT_NORM`` (:doc:`tutorial_datalog`, 5.5)
   add no strategy and change no plan: the engine rewrites them, as it
   rewrites a conditional query, into one
   ``PROB`` rule over the event ``a``, ``p(g, x, PROB(g, x)) :- a``, which
   is planned as any other, and an aggregation of ``f`` times its
   probability over the answers. The expectation is
   :math:`\sum_x f(g, x)\,P[a(g, x)]` by linearity of the expectation,
   which needs none of the independence or exclusivity hypotheses of the
   plans, so an ``EXPECT`` is refused exactly when that ``PROB`` rule is.
   Every variable of ``a`` is an answer variable of the rule, so it can be
   planned where ``PROB[a] = p``, which marginalises the :math:`x`, is
   not: with ``r``, ``s`` and ``t`` probabilistic facts,
   ``EXPECT[1; r(x), s(x, y), t(y)] = e`` is solved by the lifted
   solvers, while ``PROB[r(x), s(x, y), t(y)] = p`` is refused. An
   anonymous variable ``_`` of ``a`` is projected by the parser, as in a
   negation or a disjunct: ``EXPECT[f; a(x, _)]`` is ``EXPECT[f; exists(y;
   a(x, y))]``, whose event has the answers :math:`x`, an :math:`x` once
   however many :math:`y` (:math:`\mathbf 1_x = \max_y \mathbf 1_{x,y}`),
   and the rewrite is that of this event as written, so it adds no strategy
   either.

   ``EXPECT[COUNT(x; a(g, x, Y))] = n`` is the same rewrite after one
   more: it is ``EXPECT[1; exists(Y; a(g, x, Y))] = n``, ``Y`` the
   variables of the event other than ``g`` and ``x``. Let
   :math:`\mathbf 1_{g,x}(W)` be the indicator that
   :math:`\exists Y\, a(g, x, Y)` holds in the world :math:`W`; the number
   of distinct :math:`x` is :math:`N_g = \sum_x \mathbf 1_{g,x}`, and
   :math:`\mathbb E[N_g] = \sum_x P[\exists Y\, a(g, x, Y)]` by the
   linearity of the expectation. The probabilities are those of ``PROB``
   rules over the event with :math:`Y` projected, planned as any other.
   ``EXPECT_NORM[COUNT(x; a)]`` would divide :math:`\mathbb E[N_g]` by
   itself, so it is refused.

.. note::

   ``PROB[a // c] = p`` and ``MARG[a // c] = p`` in a rule body, and
   ``PROB[COUNT(x; a) θ k // c] = p``, add no strategy and change no plan
   either, as ``REL_RISK``. They are nodes of the intermediate representation
   (``Probability`` and ``ProbabilityOfCount``, beside ``Expectation``),
   which the engine rewrites (``TranslateProbabilityMixin``) into a rule
   ``q(g, PROB(g)) :- a // c``, :math:`g` the variables of the events that
   occur elsewhere in the rule, and its atom ``q(g, p)`` in the place of the
   node: ``PROB`` in a head defines :math:`p` as :math:`P[\exists \bar y\,
   a \mid c]` for each :math:`g`, :math:`\bar y` the other variables of the
   events, so the rewrite is an equivalence by the definition of the node,
   and the rule is planned as any other. ``PROB[COUNT]`` is rewritten into
   the ``PROB`` rules of :math:`Q_j`, :math:`j` copies of the event for
   pairwise different values of :math:`x`, and their sum by group, as
   stated in *At least k* of `Negations and comparisons sharing
   relations`_. Without a group variable the one group exists in every
   world, so :math:`q(0) = 1`, the constant of the complements, is a rule of
   its own (:math:`P[c \mid c]` when :math:`c` is known) rather than read
   from the rows of :math:`Q_1`.
   When :math:`c` has a projected variable that :math:`a` has too, the event
   counted is :math:`a, c` and what is known is :math:`c` with its projected
   variables renamed. This is an equivalence, since :math:`\exists \bar y\,
   (a \wedge c)` is the event whose probability :math:`P[a \mid c]` divides
   by that of :math:`c`, and :math:`\exists \bar y\, c` does not depend on
   the names of :math:`\bar y`.
   A node that is not a conjunct of a rule body (under a
   negation, a disjunction or an ``exists``), ``REL_RISK`` included, is
   refused, since its value
   would depend on the variables that bind it there. The probability of a count is not encoded as an
   ``Expectation``: an expectation over the answers of an event is linear,
   :math:`\sum_x f(g, x)\,P[a(g, x)]`, while :math:`P[N_g \geq k]` is not a
   sum over the answers (two independent facts of probability
   :math:`1/2`: :math:`\mathbb E[N] = 1`, :math:`P[N \geq 2] = 1/4`).

   ``PROB[COUNT(x; a) θ k // COUNT(x; a') θ' k'] = p`` makes no other
   query. The events must be contained in each other, their variables but
   :math:`x` and the groups projected, so :math:`N_g` is the same number in
   every world. Each comparison is a sum of indicators,
   :math:`[N_g \,\theta\, k] = \sum_i c_i\,[N_g \ge i]` and
   :math:`[N_g \,\theta'\, k'] = \sum_j d_j\,[N_g \ge j]`, and
   :math:`[N_g \ge i]\,[N_g \ge j] = [N_g \ge \max(i, j)]`, so

   .. math::

       P[N_g \,\theta\, k \mid N_g \,\theta'\, k'] =
       \frac{\sum_{i, j} c_i d_j\, q(\max(i, j))}{\sum_j d_j\, q(j)},
       \qquad q(j) = P[N_g \ge j],

   where the denominator is more than ``min_condition_probability``: the sum
   is 0 only up to rounding when what is known is impossible.

Comparing two counts
--------------------

``PROB[COUNT(x; a) θ COUNT(y; b) // c] = p``, :math:`\theta` any of ``>=``,
``>``, ``==``, ``!=``, ``<``, ``<=``, is, for each group :math:`g`,

.. math::

    p = \frac{P[N_a \,\theta\, N_b \wedge c]}{P[c]}, \qquad
    N_a = \big|\{x : \exists \bar y\, a(g, x, \bar y)\}\big|, \quad
    N_b = \big|\{y : \exists \bar z\, b(g, y, \bar z)\}\big|,

:math:`p = P[N_a \,\theta\, N_b]` without ``//``. The two counts are of the
same possible world, and may use the same facts. As with one count, a
projected variable of ``a`` or ``b`` that :math:`c` has too is one: that
count is then of the event and :math:`c` together.

**Rewrite.** Each event becomes a rule of its own, and a last rule names
them (``CountNodeRules``):

.. code-block:: prolog

    a1(g, x) :- a.
    b1(g, y) :- b.
    q(g, PROB(g)) :- a1(g, x), b1(g, y), θ(x, y) // c.

The first two are equivalences: a tuple of ``a1`` holds in a world when ``a``
holds for some value of its other variables, so :math:`N_a = \sum_v I_v`,
:math:`I_v` the indicator of ``a1(g, v)``, and likewise for ``b``. The last
rule is a conditional query as any other, solved as the ratio of the queries
of ``(a1, b1, θ, c)`` and of ``c``, with its tolerance and warnings. Its
``θ(x, y)`` is a ``CountComparison`` expression, which marks that the body is
not read as a conjunction. Magic sets bind the atoms of such a rule from its
head only, as the tuples of one count restrict neither the groups nor the
numbers of the other. The rule goes through the solvers in their order: the
small dichotomy solver declines it, the Dalvi–Suciu solver solves independent
events, and weighted model counting the rest. A tuple of probability 0 does
not exist: it counts in no world and gives no group. Below, ``d`` is what
else the rule asks to hold: ``c``, and the atoms of magic sets, which are
certain.

**Independent events** (``solve_independent_counts``). *Hypotheses:* the
counted variable of each count separates its event, that is, every
probabilistic atom of the flattened event has it, at a common position for
two atoms of a relation, and none is of a probabilistic choice; two atoms of
a relation, one of each event, have different constants at some position; and
``d`` has no probabilistic atom. Then, within a group, no fact is in two
tuples of ``a1`` and ``b1``, so the events :math:`I_v` are independent, each of a probability
:math:`p_v` that the lifted solver computes for ``a1`` and ``b1`` on their
own, and :math:`d` only gives the groups. The counts are two independent
Poisson-binomial variables, and

.. math::

    P[N_a \,\theta\, N_b] = \sum_k P[N_b = k] \sum_{j \,\theta\, k}
    P[N_a = j],

computed as the convolution of the Bernoulli differences, :math:`+1` with
probability :math:`p_v` for ``a1`` and :math:`-1` for ``b1``, in
:math:`O(n^2)` time for :math:`n` tuples in a group. If a hypothesis fails,
or an event cannot be lifted, the solver declines.

**Blocks** (weighted model counting). The provenance of all the tuples of
``a1``, ``b1`` and ``d`` is built on one circuit and compiled into SDDs of
one manager, so that a fact has one variable wherever it is used. The tuples
of a group are split into blocks, the connected components of the relation
"the two SDDs have a variable in common".

*Hypotheses.* The variables are independent random variables: one for each
probabilistic fact, and, for a probabilistic choice, the independent
variables of its chain, where that of an option is used by the options after
it, so that the options of one choice are in one block. A function depends
only on the variables of its SDD. Functions of disjoint sets of independent
variables are independent. Hence the differences that the blocks add to
:math:`N_a - N_b` are independent, and the distribution of the difference is
their convolution. The independence is read from the facts that each tuple
uses, in the data, not from the shape of the rules.

**Distribution of a block.** Let :math:`S_d` be the worlds where the events
of the block taken so far add :math:`d` to the difference. A further event
:math:`e`, of sign :math:`s = 1` for ``a`` and :math:`-1` for ``b``, gives

.. math::

    S'_d = (S_d \wedge \lnot e) \vee (S_{d - s} \wedge e),

the two disjuncts being disjoint, and the :math:`S_d` of two sets of events
combine as :math:`\bigvee_{d_1 + d_2 = d} S_{d_1} \wedge S'_{d_2}`, by
which the events are merged in pairs. The probability of each :math:`S_d` is
its weighted model count. ``d`` is one event of the group, conjoined to every
:math:`S_d` of its block: the masses are then
:math:`P[N_a - N_b = m \wedge d]` for the differences :math:`m`, and

.. math::

    P[N_a \,\theta\, N_b \wedge d] =
    \sum_{m \,\theta\, 0} P[N_a - N_b = m \wedge d].

A result of 0 has no row.

**Events sharing facts.** A block of several events is solved by model
counting, exactly, in a time which can be exponential in the size of the
block, as model counting is. Blocks are still convolved: pairs of events of
``a`` and ``b`` sharing a fact of their own cost little more than independent
ones. A condition that joins the tuples of the two counts, as ``exists(z;
a(z), b(z))``, makes one block too, and so does one fact that every tuple
uses: about 0.4 s for 50 tuples per count, 3 s for 100 and 65 s for 200.

**Groups.** In what follows, the tuples of ``a1``, ``b1`` and ``c`` are those
of positive probability. Let :math:`G_a` and :math:`G_b` be the variables of
each count that occur elsewhere in the rule. The groups of the counts are

* the values of :math:`G_a` in the tuples of ``a1`` or of ``b1``, when
  :math:`G_a = G_b`;
* the values of :math:`G_a` in the tuples of ``a1`` alone, when
  :math:`G_b \subset G_a`, and conversely: ``b`` then counts the same in
  every group that agrees on :math:`G_b`;
* otherwise, the join of the values of :math:`G_a` in ``a1`` with those of
  :math:`G_b` in ``b1`` (their product if they have no common variable).

These are joined with the tuples of ``c``, which only removes groups or adds
the variables that neither count has. Without a variable in :math:`G_a` or
:math:`G_b` there is one group, also if both events are empty. A count with
no tuple in a group counts 0, but not every group where a count is 0 is
listed. With ``a(g, x)`` and ``b(g, h, y)``, the groups are the
:math:`(g, h)` of ``b``: a :math:`g` that only ``a`` has gets no row. With
``r(g, h, x)`` and ``q(h, k, y)``, they are the :math:`(g, h, k)` with
:math:`(g, h)` in ``r`` and :math:`(h, k)` in ``q``: a pair of one with no
match in the other gets no row.

Solvers and their order
-----------------------

:class:`~neurolang.frontend.NeurolangPDL` tries its solvers in order, and
uses the first one which accepts the query:

1. :mod:`neurolang.probabilistic.small_dichotomy_theorem_based_solver`, for
   conjunctive queries without negation whose existential variables all
   occur in atoms of probabilistic choices, which it computes by a join
   and a disjoint sum on the head (see `Conjunctive queries summed on
   probabilistic choices`_);
2. :mod:`neurolang.probabilistic.dalvi_suciu_lift`, which first plans
   non-repeating queries with negation (see `Non-repeating queries with
   negation`_ and `Planning non-repeating queries`_), and otherwise lifts
   unions of conjunctive queries with self-joins (see `The Dalvi–Suciu
   algorithm`_), with NeuroLang's additions (see `NeuroLang's
   additions`_);
3. :mod:`neurolang.probabilistic.weighted_model_counting`, which is not
   lifted: it compiles the provenance of the query into a sentential
   decision diagram (SDD) [Darwiche2011]_ with pysdd and computes its
   weighted model count [Chavira2008]_. It answers every query of the
   language but can be exponential in the size of the data.

.. figure:: _static/lifting_pipeline.svg
   :alt: The three solvers in order. The first sums a conjunctive query on
         its probabilistic choices. The second prepares the query, plans
         non-repeating queries with negation, normalises and checks the
         query, lifts negations and comparisons sharing relations, and
         applies the rules of the Dalvi–Suciu algorithm in order. A query
         that neither lifted solver plans is solved by weighted model
         counting.
   :width: 100%

   The lifting process. Each lifted solver either gives a plan, evaluated
   on the provenance semiring of probabilities, or declines the query,
   which is passed to the next solver. The steps of the second solver are
   described in `Preparing the query`_, `Planning non-repeating queries`_,
   `Negations and comparisons sharing relations`_ and `The Dalvi–Suciu
   algorithm`_.

A lifted solver declines a query by raising an
``UnsupportedSolverError``, such as ``NonLiftableException``, and the next
one is then tried. The Dalvi–Suciu solver turns the failures of the
conversions to normal forms of a formula outside the fragment they support
(``NotInFONegE``), and the splits into components it cannot plan, such as a
union with a negated component, into ``NonLiftableException``, so that
declining never depends on ``check_unate``. Other errors are not caught: a
query body with a universal quantifier, given through the Python API, is
rejected when the query is flattened
(:func:`~neurolang.datalog.expression_processing.flatten_query` raises
``UnsupportedProgramError``), and weighted model counting is not tried
either. The atoms of constants of a deterministic relation, as the magic
predicates of a query with constants, are evaluated when the query is
flattened: a true atom is dropped from its conjunction and a false one makes
it false, which does not change the probability of the query and keeps the
normal forms below as small as the probabilistic atoms make them.
A lifted solver also declines a query that is too large to lift
in reasonable time, which the stack of solvers then answers by weighted model
counting, whose result is exact: declining never changes an answer, only the
solver that gives it. Two bounds decide it. Both lifted solvers decline a
flattened query whose conjunctive and disjunctive normal forms, built by
distribution, would both have more than
``[PROBABILISTIC_SOLVER] max_normal_form_clauses`` (32 by default) clauses
(:func:`~neurolang.probabilistic.transforms.check_lifting_budget`): the
sizes are the sum of the sizes of the operands of the operator of the normal
form and the product of those of the other one, whose containment
tests that minimise the result take hours past a few dozen clauses. The
Dalvi–Suciu solver does not apply inclusion–exclusion to a conjunction of
more than ``[PROBABILISTIC_SOLVER] max_expansion_terms`` terms (see
:ref:`bound-of-the-expansions`), which it expands
into :math:`2^n - 1` disjunctions and tests the containment of each pair
of them. A Bayesian network written as chains of exclusive choices, whose
queries unfold into as many ground conjunctions as the paths of the network,
is the typical case. Lifted plans are
computed on the provenance semiring of probabilities
(:mod:`neurolang.relational_algebra_provenance`), whose operations are
listed in `Operations of the lifted plans`_. Conditional queries (``//``,
``given``, ``conditioned to``) are answered as the ratio of two such
queries, the joint and the condition.

The probabilistic semantics are those of CP-Logic [Vennekens2009]_, and the
overall approach is described in [Zanitti2023]_. Probabilistic facts are
*tuple-independent* relations; probabilistic choices are relations with a
single key-less block, where exactly one tuple is true, a special case of
*block-independent disjoint* (BID) relations [Suciu2011]_.

.. _bound-of-the-expansions:

Bound of the expansions
~~~~~~~~~~~~~~~~~~~~~~~

The conversions of a query to a normal form and inclusion–exclusion are
exponential in the size of the query: distributing a conjunction of
:math:`k` disjunctions of two atoms gives :math:`2^k` conjunctions, and
inclusion–exclusion on :math:`n` clauses has :math:`2^n - 1` terms, each
minimised and ordered by containment tests (``_formulas_weights``) before
it is lifted. On a query that is not liftable the solver spent this time
before it found a subquery it could not plan: the encoding of a Bayesian
network of 3 binary variables, a choice per row of each conditional
probability table and a rule per row, was declined after 3 minutes, and
one of 4 variables after more than 5, where weighted model counting
answers in under a second. Both lifted solvers therefore decline a query
whose expansion exceeds ``max_expansion_terms`` of the configuration
(``[PROBABILISTIC_SOLVER]`` of ``nl_expr/config/config.ini``, 64):

* a conversion to conjunctive (disjunctive) normal form, by the Dalvi–Suciu
  solver, or the conversion to disjunctive normal form of the shattering of
  constants, by the small dichotomy solver, is declined, raising
  ``NonLiftableException``
  (:func:`~neurolang.probabilistic.transforms.verify_the_expansion_is_bounded`),
  when the normal form would have more clauses (disjuncts) than the bound
  and than the formula has occurrences of atoms. The number is counted
  before the conversion by ``NormalFormSize``: a disjunction of formulas of
  :math:`n_1, \dots, n_k` clauses has :math:`n_1 \cdots n_k` clauses, a
  conjunction their sum (dually for the disjunctive normal form). A formula
  that the conversion does not multiply, as a conjunction of 250 atoms, is
  never declined;
* the shattering of constants and the checks of the ranking, of unateness
  and of quantifiers only move the negations to the atoms and the quantifiers
  to the front (:func:`~neurolang.logic.transformations.convert_to_pnf`):
  they do not multiply the formula, and decline none for its size;
* the conversions to disjunctive normal form of the ranking of the atoms and
  of the rule being planned are bounded in the same way as the expansions,
  counted once the negations are moved to the atoms, as the conversion moves
  them
  (:func:`~neurolang.probabilistic.transforms.convert_to_bounded_pnf_with_dnf_matrix`):
  the negation of a union of :math:`k` conjunctions of two atoms has
  :math:`2^k` conjunctions;
* inclusion–exclusion is not applied to a conjunction of :math:`n` clauses
  with :math:`2^n - 1` terms more than the bound, :math:`n \geq 7` with 64,
  and the rules after it are tried;
* the program of a query where only some rules of a predicate merge (*Rules
  which differ by a constant*) is declined when the conjunctive normal form
  of its shattered query has more clauses than the bound and than the query
  has occurrences of atoms.

The bound changes no answer. A query declined is solved exactly by the
next solver, weighted model counting; so is one below the bound but too deep
for the walkers, on which a lifted solver raises a ``RecursionError``, as each
solver starts from the same program. A query planned is planned by rules
whose plans are exact whatever the bound, which only removes some of them:
the rules after a skipped inclusion–exclusion, or, when a conversion is
declined inside the planning of the Dalvi–Suciu solver, the planning of
the query by projections (``projection_plan``). A union of 7 conjunctions
of two atoms on different relations, whose conjunctive normal form has 128
clauses, is planned before the conversion, its independent parts apart
(``_independent_disjunction_plan``). The bound restricts the queries the lifted
solvers plan, as the restrictions of the rules listed in `The Dalvi–Suciu
algorithm`_ do; no query of the earlier tests reaches it, the largest
inclusion–exclusion of which has 3 clauses. With the bound,
the queries on the Bayesian networks of 2 to 10 binary variables of BLInD
[Nafar2025]_ that the lifted solvers do not plan are declined in 0.3 to
6 s.

Variables of model counting
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The third solver computes the probability of each answer as the weighted
model count of the diagram of its lineage, the Boolean formula over the
facts that derive it. For a query without recursion it first builds that
formula as a circuit, without a diagram, and then gives an SDD variable to
each fact of the circuit alone: a fact that no derivation joins or subtracts
adds nothing to the formula, so it has no variable. A variable that a
diagram does not depend on has the weights :math:`1 - p` and :math:`p`,
which sum to 1, so leaving it out does not change the count. Neither does
the order of the variables or the shape of the vtree: they change only the
size of the diagrams [Darwiche2011]_.

That size is what bounds the queries this solver answers. Numbered relation
after relation, the facts that are joined are far apart, and the diagram of
:math:`\bigvee_x R(x) \land S(x)` under a right-linear vtree is then
exponential in the number of values of :math:`x`. The variables are instead
numbered depth first along the links between facts that a conjunction
joins, so that those of the same join values are next to each other, under
a balanced vtree. This is a heuristic: a query that is not liftable can
still have diagrams that are exponential in the size of the data.

With ``[PROBABILISTIC_SOLVER] sdd_minimization``, the diagrams are built as
they are computed, with a variable for every tuple of the relations of the
query, for the SDD library to reorder.

.. _recursive-predicates:

Recursive predicates
~~~~~~~~~~~~~~~~~~~~

A query that depends on a recursive predicate, as ``path`` in
``path(x, y) :- edge(x, y)``, ``path(x, y) :- edge(x, z), path(z, y)`` with
probabilistic ``edge`` facts, cannot be flattened into a union of conjunctive
queries: ``flatten_query`` raises ``RecursiveProgramError`` and the lifted
solvers decline it. Weighted model counting solves it in the way of ProbLog:
the program is grounded and compiled to decision diagrams, the idea of
[DeRaedt2007]_ (whose BDDs compile the SLD proofs of a query) and
[Fierens2015]_ (weighted Boolean formulas), and the formulas of the ground
program are taken to their fixpoint as in the Tp-compilation of
[Vlasselaer2015]_ [Vlasselaer2016]_ (ProbLog ships it as ``fsdd``):

1. *Ground.* The ground atoms are the tuples of the chase with the
   probabilistic facts as certain, ignoring the negated literals of the
   predicates that depend on probabilistic facts or choices
   (``drop_negated_literals``): a tuple that holds in some world must be in
   the support whatever the facts that are negated. Each of these literals
   becomes :math:`\top`, also when it is the whole body, as that of
   ``f() :- ~p('a')``: for each world :math:`W`, :math:`W \models \neg p`
   implies :math:`W \models \top`, and the rules without negation are
   monotone, so a tuple that a rule derives in some world is derived in the
   support; its formula, computed on the original rules, gives its
   probability, and a tuple of the support that holds in no world has
   probability 0. The negation of a
   deterministic predicate is the same in every world: the chase keeps it,
   which can bound a recursion, as a deterministic ``limit`` bounds
   ``cnt(n) :- cnt(m), (n == m + 1), ~limit(m)``, and a row of the step that
   it excludes is not in the support and is skipped. The relational algebra of
   each recursive predicate (the union of its rules), solved once on them
   with each tuple tagged by its ground atom (``path(a, b)``, a
   ``FunctionApplication`` of constants), gives the formula of each atom: a
   disjunction over its rule instances of the conjunction of their facts and
   ground atoms. The ground program is a ``Union`` of an ``Implication`` of
   each atom from its formula, in the logic classes of the other programs;
   the facts are leaves that carry their probability.

2. *Solve.* The atoms that a queried atom depends on are split into the
   strongly connected components of the atoms of their formulas (with
   ``strongly_connected_components``, which the stratification of the rules
   uses on predicates) and solved dependencies first
   (:func:`~neurolang.probabilistic.ground_circuit.solve_components`). A
   recursive component starts False and its formulas are evaluated in turn
   until no value changes. These rounds are not those of the chase, which
   derives sets of tuples with relational algebra: each round gives a value
   in the semiring to each ground atom, one ground atom (its ground rule) at
   a time. The values are SDDs of one manager (equal if they are the same
   node), whose model count is the probability of the tuple.

*Correctness.* This is a sketch of the standard argument for a monotone
operator, whose least fixpoint in a world is the least model
[VanEmden1976]_, not a theorem quoted from the papers above; nor do we claim
that they prove the decomposition into strongly connected components. The
formulas are monotone in the atoms of the component (negated facts, the
atoms of a lower stratum that are negated, whose values are final, and the
atoms that chain the options of a choice are not atoms of the component, so
they do not break it): after :math:`k` rounds an atom is true
in at least the worlds where it has a proof tree of height at most :math:`k`,
and never in more worlds than the least model has it. A minimal proof tree
has no atom below itself, so the rounds are bounded by the atoms of the
component, the atoms of the components it depends on being final, and the
fixpoint is the least model.

A negation or a choice gives ``left and not right``. An atom ``a`` that
``left`` requires (see ``RequiredReferences``) is not counted as negated,
wherever it appears in ``right``: at every round the value of ``left``
implies that of ``a``, so ``left and not right`` is ``left and not
right[a := true]``. ``left`` requires ``a`` if a conjunct of it is ``a``, or
if every disjunct of a disjunction in it requires ``a``, since the
disjunction then implies ``a``: the selection and the projection of a
recursive atom with a repeated variable or a constant is such a disjunction,
of one formula. A recursive component in which an atom is negated in the
formula of an atom of the same component is declined
(``UnsupportedSolverError``), since the fixpoint is then not defined. This
is the decline of the solver, and it depends on the data: it is that of the
ground program, which must be locally stratified. The stratification of the
frontend does not look at such a negation, but it rejects with
``ForbiddenRecursivityError`` a recursive predicate that has no rule starting
the recursion, as ``p(x) :- e(x, y), ~p(y)`` alone. With the rule
``p(x) :- f(x)`` besides it, the program reaches the solver: on an acyclic
``e`` it is solved (``e = {(a, b)}`` and ``f = {b}``, both with probability
.5, give ``p(a) = .25`` and ``p(b) = .5``), on a cyclic ``e`` it is declined.
The rewrite holds for Boolean values (the
SDDs); a semiring with a ``monus`` must satisfy ``monus(l, r) = monus(l, r[a
:= 1])`` for each atom ``a`` that ``l`` requires, which a general monus does
not. The form ``monus(l, times(l, r)) = monus(l, r)``, where ``r``
contains ``l``, holds for Boolean values as the condition does; it is not an
identity of every semiring.

*Ground queries: breaking the cycles.* The fixpoint computes the value of
every atom of a component, each about as large as the answer, at every
round. For one pair of a random graph of 30 nodes, ``path(n0, n29)``, the
component holds ``path(z, n29)`` for 25 nodes ``z`` and the fixpoint builds
313,275 SDD nodes through the frontend (``NeurolangPDL``). In an earlier
measurement, not reproduced through the frontend, it took 10 rounds and built
341,891, where the cycle-broken formula of ProbLog builds 15,121 in the same
manager and the same variable order. ProbLog's own
Tp-compilation (``fsdd``) builds as many as the fixpoint (241,988 in a
right-linear manager): the cost is that of the fixpoint, which pays off when
the query asks for many atoms of a component, as all the pairs of a graph.
So, if ``[PROBABILISTIC_SOLVER] max_cycle_breaking_states`` is above 0 (it
is 0, off, by default: see *Cost*), a recursive component that exactly one
formula refers to, the query's or that of an atom of another component, as
a ground query's (however many atoms that formula refers to; a component
that two formulas refer to, as two rows of a query, keeps the fixpoint), is
solved instead by breaking its cycles, the proof-based conversion of
[Mantadelis2010]_ that ProbLog applies by default ([Fierens2015]_, section
5.2; ``problog/cycles.py``), if its rules are linear, the semiring is
``idempotent`` (below) and it has at most that many states (below).
A component that is one simple cycle (each of its atoms refers to one atom of
it) keeps the fixpoint: breaking its cycle would visit about :math:`n^2`
states against :math:`n` updates. Each other component keeps the fixpoint.

The value of an atom ``a`` of the component in a derivation whose atoms above
it are ``A`` is that of its formula with the atoms of ``A`` False. It
depends on ``A`` only through the *region* of ``a``, the atoms of the
component that ``a`` reaches without going through ``A`` (``a`` included): a
derivation of ``a`` that avoids ``A`` uses only atoms of its region, and an
atom of the component that the region refers to and is not in it is in
``A``. So each *state*, an atom and its region, is evaluated once
(``break_cycles``), where ProbLog keys the copies of a node on the cycles
broken below it and its content. The walker ``ReferredStates`` gives the
states that the formula of a state refers to (``children``): an atom ``b``
that ``a`` refers to, if it is neither ``a`` nor in ``A``, has the region
that ``b`` reaches in that of ``a`` without ``a``, a strict subset of it. The
states are found from those of the atoms that the query's formula refers to,
whose region is the whole component, by walking the formula of each state in
turn from a list of the states left to visit (no recursion, whatever the
length of the cycles). A state refers only to states of smaller regions, so
they have no cycle: ``strongly_connected_components`` numbers each in a
component of its own, those it refers to first, and they are evaluated in
that order, each with the values of the states it refers to given to their
atoms.

*Correctness.* In a world, an atom is in the least model if and only if it
has a proof tree, and then a minimal one, with no atom below itself on a
branch (above). By induction on the size of the region, the value of a state
``(a, R)`` holds in the worlds where ``a`` has a proof tree whose atoms of the
component, on each branch from ``a``, are in ``R`` and are not repeated: a
rule instance of ``a`` holds with each of its atoms ``b`` of the component
replaced by the value of its state ``(b, R_b)`` exactly when each ``b`` has
such a tree whose branches avoid ``a`` and the atoms outside ``R``, and those
branches, which start at ``b``, are then in ``R_b``. The other atoms of the
formula are of lower components, with final values, so the formula is
monotone in the atoms of the component, and a negation is that of a lower
atom or of an atom that its ``left`` requires, as for the fixpoint. With
``R`` the whole component, the value of an atom is that of its minimal proof
trees, the least model, the value of the fixpoint. In a semiring, the value
is the ``plus`` of the derivations without a repeated atom, that of the
fixpoint if ``plus`` is idempotent and absorbs ``times`` (``a plus (a times
b) = a``), as for the fixpoint. A semiring says so with the attribute
``idempotent`` of :class:`~neurolang.probabilistic.ground_circuit.Evaluate`
(False by default, True for the SDDs), and any other keeps the fixpoint,
with what it gives: a counting semiring would count the derivations without
a repeated atom, not the value of the fixpoint, and one whose ``plus`` is
idempotent but does not absorb ``times``, as :math:`(\max, +)` with
positive weights, would give a value on a cycle where the fixpoint does not
converge and is declined.

*Cost.* For linear rules (each derivation conjoins at most one atom of the
component, ``ConjoinedReferences``), a proof is a chain and the states are
those of the paths from the atoms queried: 1,742 states for the random graph
of 30 nodes, which build 77,952 SDD nodes in all against 313,275 for the
fixpoint (both through the frontend), and 12,493 for a grid of 5 by 5 nodes
with its edges both ways. They can be exponentially many in the size of the
component: for one pair of the complete graph of :math:`n` nodes, from the
:math:`k = n - 1` entries that the query refers to, :math:`k + (2^k - 1) + k
(2^k - 2)`, 1,016 for 8 nodes. So ``break_cycles`` counts them before it
evaluates any, about 0.1 ms each on a quiet machine (0.16 to 0.4 ms measured
at a load average of 20 to 50): past ``max_cycle_breaking_states`` the
component is left to the fixpoint, after up to some 2 s of counting on a
quiet machine at a limit of 20,000 (3 to 8 s measured under that load). The
argument above holds for any rules, but a rule that conjoins two atoms of the
component, as ``path(x, y) :- path(x, z), path(z, y)``, gives proof trees
whose branches each carry their ancestors, and the states multiply (more than
100,000 for a component of 36 atoms whose fixpoint takes 0.5 s): such a
component keeps the fixpoint.

Breaking the cycles is not faster on every graph, so it is off by default.
The fixpoint evaluates each atom of the component at each round, each value
as large as the answer; breaking the cycles evaluates each state once, each
value smaller, but the states can be many more than the evaluations of the
fixpoint. Solve time (inside ``solve_components``) at a limit of 20,000,
against the fixpoint, measured on a machine shared with other jobs (load
average 20 to 55, so on a quiet machine the times are lower and the ratios
are what to read; each range is that of two measurement series): one pair of
the complete graph of 8 nodes takes 3 s instead of 38 to 43 s, of a grid of 5
by 5 nodes with its edges both ways 3.6 s instead of 38 to 62 s, of four
random graphs of 50 nodes with 2 edges a node 0.07 to 0.12 s, 1.5 to 3.4 s,
0.46 to 0.61 s and 0.48 to 0.55 s instead of 41 to 76 s, 2.2 to 5.9 s, 29 to
62 s and 8.8 to 18.6 s (the second gains only a factor of 1.5 to 1.7), and
every atom of a ladder of 2 by 15 nodes 3.3 s where the fixpoint does not
finish in 210 s. But every atom of the grid of 4 by 4 nodes takes 2.0 to
2.3 s instead of 0.18 to 0.34 s, one pair of a fifth random graph of 50 nodes
1.1 s instead of 0.43 s, one pair of a ring of 200 nodes with a chord 0.22 to
0.25 s instead of 0.08 to 0.10 s (also when the query refers to a single atom
of the component), every atom of a ring of 50 nodes with a chord 0.4 to 0.6 s
instead of 0.02 to 0.03 s, and every atom of a ring of 150 or 200 nodes with
a chord, of more than 20,000 states, pays 4 to 8 s of counting (some 2 s on a
quiet machine) before its fixpoint. No property of the component that was
measured tells the two cases apart before the work is done: the states
(1,016 for the complete graph of 8 nodes and 5,443 for a random graph that
gains, 2,174 for the random graph that loses and 400 for the ring), the
atoms and edges of the component (63 edges between 32 atoms for the random
graph that loses, 65 between 31 for one that gains), nor the number of
atoms that the query refers to (one atom: gains on random graphs, losses
on the rings). A query that asks for one atom of a large component of a
dense graph is the case to turn it on for.

A semiring is a pattern walker, a subclass of
:class:`~neurolang.probabilistic.ground_circuit.Evaluate` with a rule for each
of its operations on the formulas (``times`` on a ``Conjunction``, ``plus``
on a ``Disjunction``, the value of a ``Fact`` and ``monus`` on ``left and not
right``); the SDDs are ``SDDSemiring``. Another one is passed as
``solve_succ_query(..., semiring=...)``, a class instantiated for each query
with the number of its facts that are options of a choice. An instance keeps
its values (and the variables of the SDDs), which are not reset: it serves
one query, one call of ``solve_components``. ``plus`` must be
idempotent and absorbing, as the SDDs or :math:`(\max, \times)`: on cyclic
data a counting semiring does not converge and is declined, as is one without
``monus`` for a query with a negation or a choice (the base walker declines a
``Negation``, so also one that is not ``left and not right``). A semiring
whose ``plus`` is so sets ``idempotent = True``; without it, the cycles of a
ground query are not broken but taken to the fixpoint.

Three traps of a subclass. Every rule handles a False formula, whose value is
None, itself (a ``Conjunction`` rule gives None if one of its formulas is
None, a ``Disjunction`` rule keeps the formulas that are not None and gives
None if none is left): the atoms of a recursive component start False, so a
rule that does not crashes on the first recursive query, and an operation
without a rule raises ``NeuroLangPatternMatchingNoMatch``. The rules of a
subclass are tried before those of its parents and the first that matches is
used, so the rule of ``left and not right``, a ``Conjunction`` with the guard
``is_monus``, is declared before the rule of the plain ``Conjunction`` and
declared again by a subclass that overrides the latter: otherwise the plain
rule evaluates ``left and not right`` and the ``Negation`` rule declines its
second formula as if the semiring had no ``monus``. And an instance is not
reused between queries.

The default SDDs of recursive predicates number the choice facts first, in
the order of their first
evaluation, in a manager whose vtree is nearly balanced over them, and each
other fact by ``add_var_after_last`` in the order of its first evaluation,
a right-linear layout. This layout is NeuroLang's: ProbLog 2.3 creates the
manager with all its variables at once (``sdd_formula.build_sdd`` sets
``init_varcount`` to the number of atoms, ``SDDManager.__init__`` calls
``SddManager(var_count=...)``), under the balanced vtree of the SDD library,
and does not call ``add_var_after_last`` on its default path. The
right-linear layout is cheap for the long chains of facts of a recursion, as
the diagram of a derivation along a chain follows the order of the chain. It
makes a long choice quadratic, as the formula of its :math:`k`-th option is
the negation of all the options before it, and it can crash the SDD library
on a choice followed by a long chain of facts: a choice keeps a nearly
balanced region (the facts added after the last extend the right spine, so
the last leaves of the region are not balanced).

A function application or an aggregation in the head of a recursive
predicate is declined. A negation of a lower stratum is supported, in a
recursive rule as in a rule that is not recursive: the negated atoms are
final when the component that negates them is solved, so the formula stays
monotone in the atoms of the component. Only an atom negated in the formula
of an atom of its own recursive component, as in ``p(x) :- f(x), ~p(x)`` or
a mutual recursion through a negation, is declined (see above).

A tuple of a probabilistic relation has one probability: the edges ``(.5, a,
b)`` and ``(.6, a, b)`` are an error. A ``None`` in a column that also holds
strings is solved and comes back as ``nan``, as in the non-recursive path; a
NaN, as a float NaN or a ``None`` stored as one in a column of numbers, is
declined with ``UnsupportedSolverError``, since it is not equal to itself and
so not in the support.

Operations of the lifted plans
------------------------------

Each operation computes the probability :math:`p` of each tuple of its
result from the probabilities of its inputs.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Operation
     - Probability
     - Used for
   * - ``NaturalJoin`` (:math:`\bowtie`)
     - :math:`p_1 \, p_2`
     - independent conjunction
   * - ``Union``
     - :math:`1 - (1 - p_1)(1 - p_2)`
     - independent disjunction
   * - ``Difference``
     - :math:`p_1 \, (1 - p_2)`
     - independent negation, :math:`A \land \lnot B`
   * - ``Subtraction`` (:math:`-_P`)
     - :math:`p_1 - p_2`
     - :math:`P[A] - P[A \land B]`, for dependent :math:`A` and :math:`B`
   * - ``IndependentProjection`` (ind-∃-π)
     - :math:`1 - \prod_i (1 - p_i)`
     - existential quantifier on a separator variable
   * - ``IndependentProjectionUniversal`` (ind-∀-π)
     - :math:`\prod_i p_i`
     - not used by the implemented rules (see `The Dalvi–Suciu
       algorithm`_, separator variable)
   * - ``DisjointProjection`` (disj-π)
     - :math:`\sum_i p_i`
     - projection of mutually exclusive tuples
   * - ``ThresholdProjection`` (≥k-π)
     - :math:`T_{n,k}`, the tail of the Poisson-binomial distribution
     - at least :math:`k` of independent events
   * - ``SharedRowsProjection`` (≥k-π)
     - :math:`\sum_{|T| \geq k} F_m(T)`
     - at least :math:`k`, or all, of the events independent given the
       rows they share (see *Events sharing rows*)
   * - ``WeightedNaturalJoin`` (Σ)
     - :math:`\sum_j w_j \, p_j`
     - inclusion–exclusion with Möbius weights
   * - ``Support``
     - :math:`1`
     - the tuples of a plan, to give values to its variables

Algorithms from the literature
------------------------------

The algorithms of this section are published with their proofs, which
apply to the queries they are stated for: NeuroLang implements them, at
times with restrictions, which are given, so that a query they decline is
not necessarily #P-hard. `NeuroLang's additions`_ extend them beyond these
queries.

Conjunctive queries summed on probabilistic choices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first solver,
:func:`~neurolang.probabilistic.small_dichotomy_theorem_based_solver.solve_succ_query`,
is a restriction of the disjoint projection of Suciu et al. (see
`Disjoint projection on a probabilistic choice`_), and not an
implementation of the small dichotomy theorem, despite its name. It
accepts a query whose body, once flattened and the atoms of each
probabilistic choice made one (see `Preparing the query`_), is a
conjunction without negation in which

* every existential variable of an atom of a probabilistic fact relation
  also occurs in an atom of a probabilistic choice
  (``_verify_fact_and_choice_e_quantification``);
* no existential variable occurs in deterministic atoms only
  (``_verify_deterministic_e_quantification``);
* the probabilistic atoms form a hierarchical query without self-joins
  (``is_hierarchical_without_self_joins``, see `The small dichotomy
  theorem`_), a further restriction which the plan below does not need.

Its plan is the join of the atoms of the body, followed by the projection
on the head, which the provenance solver computes as a sum of the
probabilities of the tuples it merges
(``RelationalAlgebraProvenanceCountingSolverMixin``):

.. math::

   P[\exists \bar z\, Q] = \sum_{\bar a} P[Q[\bar a/\bar z]],

:math:`\bar z` being the existential variables. This is the disjoint
projection, exact because the merged tuples differ on the tuple of a
choice and are mutually exclusive (see `Correctness of the plans`_). No
completeness is claimed for the solver: the hierarchical query
:math:`\mathit{ans}(x) \leftarrow R(x, y) \land S(y)` of probabilistic
facts, for instance, is declined, as :math:`y` occurs in no choice, and
is lifted by the next solver. Queries with negations or disjunctions are
declined too.

The first two conditions are also checked on the quantifiers that are
explicit in the query once its double negations are removed. A negated
rule is unfolded, and :math:`\neg\neg\exists z\,\varphi(z)` is
:math:`\exists z\,\varphi(z)`: the quantifier of the rule is projected by
the same sum. By inclusion and exclusion, :math:`P[\exists z\,\varphi(z)] =
\sum_z P[\varphi(z)]` if and only if :math:`P[\varphi(z) \land
\varphi(z')] = 0` for :math:`z \neq z'`. This holds for the labels of one
choice, and not for independent facts of positive probability, for which
the sum is too high: such a query goes to the next solver.

Once the join is ordered (``RAQueryGOOOptimiser``), the projection is
pushed through it (``PushSumsThroughJoins``): at each join, each side is
summed over the columns of its own that the projection drops, before the
two are joined, rather than the join of all the atoms summed at the end,

.. math::

   \pi_X(L \bowtie R) = \pi_X\bigl(\pi_{(X \cup C(R)) \cap C(L)}(L)
   \bowtie \pi_{(X \cup C(L)) \cap C(R)}(R)\bigr),

:math:`C(\cdot)` being the columns of a plan (see `Correctness of the
plans`_). The decoding of an image, a voxel :math:`v` chosen in it, each voxel active with its probability, and a
study :math:`s` hitting it if it activates the voxel chosen,

.. code-block:: text

   image_hit(s) :- image_voxel(v), image_active(v), activated(v, s)
   p(t, PROB) :- (image_hit(s) & selected_study(s)) // (term_in_study(s, t) & selected_study(s))

is so summed over the voxels for each study, a sum of the joined image's
size, before the join with the terms of the studies, as the join order
puts the voxels' relations together. The greedy join ordering starts from
the join of two relations with the fewest rows at most, and adds at each
step the relation whose join with the joined ones has the fewest rows at
most: a set all of whose columns are columns of the other side matches
each of its rows at most once, so that ``image_active`` and then
``activated`` are joined with ``image_voxel`` before the studies and their
terms, even when the image has more voxels than there are studies. Started
from the smallest relation, ``selected_study``, the order joined its terms,
and then the activations of each study and term, before the image.

The small dichotomy theorem
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a conjunctive query in which no relation occurs twice, on
tuple-independent relations, the small dichotomy theorem applies
[Dalvi2007]_ [Fink2014]_: writing :math:`at(x)` for the atoms in which
variable :math:`x` occurs, the query can be computed in polynomial time if
it is *hierarchical*, that is if for any two variables :math:`x` and
:math:`y`,

.. math::

   at(x) \subseteq at(y) \quad\text{or}\quad
   at(x) \supseteq at(y) \quad\text{or}\quad
   at(x) \cap at(y) = \emptyset,

and is #P-hard otherwise. Each connected component of a hierarchical query
has a variable occurring in all of its atoms, on which it is computed by
the independent projection, and recursively: this is the separator
variable rule of `The Dalvi–Suciu algorithm`_, restricted to queries
without self-joins, and the projection
of the planner of `Planning non-repeating queries`_, which Fink and
Olteanu's extension of the theorem to negation (see `Non-repeating
queries with negation`_) justifies.

The Dalvi–Suciu algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~neurolang.probabilistic.dalvi_suciu_lift.dalvi_suciu_lift`
implements the algorithm of Dalvi and Suciu for unions of conjunctive
queries on tuple-independent relations [Dalvi2012]_. The query is first
shattered and ranked, then its rules are tried in the order below, each
one calling the algorithm on the subqueries it produces. A query to which
no rule applies is marked ``NonLiftable`` and declined. Dalvi and Suciu
prove their algorithm complete for unions of conjunctive queries on
tuple-independent databases: a query on which it fails is #P-hard
[Dalvi2012]_. The implementation restricts some of its rules, ranking and
inclusion–exclusion, so a query it declines is not necessarily #P-hard.
NeuroLang's additions are tried in between: the exclusive disjuncts,
first, independent negation, the disjoint separator and the guard on the
clauses of the conjunctive normal form (see `Extensions of the Dalvi–Suciu algorithm`_).

Shattering constants
   An atom with a constant, such as :math:`R(x, a)`, is replaced by an atom
   of a new relation holding the tuples of :math:`R` selected on that
   constant, so that the remaining atoms of :math:`R` refer to disjoint sets
   of tuples [Dalvi2012]_ (:mod:`neurolang.probabilistic.shattering`).
   The constants of a query with a negation are also shattered before the
   planner of non-repeating queries, and so before the unate check (see
   `Planning non-repeating queries`_).

Ranking
   The query must be *ranked*: there is an order on the bound variables
   such that the arguments of every atom follow it [Dalvi2012]_
   (:mod:`neurolang.probabilistic.ranking`). The answer variables, free,
   are constants for Dalvi and Suciu, and are not ordered: the query
   :math:`Q(x, y) = R(x) \land R(y) \land S(x, y) \land W(y, x)` is
   ranked, and lifted, its answers with :math:`x \neq y` and :math:`x = y`
   apart (``different_free_variables_plan``). Nor are the variables of
   the atoms of probabilistic choices (``_unordered_variables``): a
   single tuple of a choice is true, and the disjoint projection on a
   choice makes them free, so :math:`\exists x, y\, C(x, y) \land S(y,
   x)`, with :math:`C` a choice, is ranked and lifted as
   :math:`\sum_{a, b} p_C(a, b)\, p_S(b, a)`. Atoms with a repeated variable,
   such as :math:`R(x, x)`, are first replaced by atoms of a new relation
   holding the selected tuples. A query whose variables still occur in both
   orders, such as :math:`\exists x, y\, R(x, y) \land R(y, x)`, is then
   rewritten into an equivalent ranked query
   (:func:`~neurolang.probabilistic.ranking.rank_query`), following Dalvi
   and Suciu's Proposition 4.2. The variables to rank are those occurring in
   both orders or repeated, together with the variables at the same
   positions of the other atoms of their relations. For every weak order of
   them, each atom :math:`R(\bar x)` becomes an atom of the relation of the
   tuples of :math:`R` whose values at those positions are in that order,
   and the variables of each rank are the same in every order; the query is
   the disjunction of these queries, one per order. For
   :math:`R(x, y) \land R(y, x)`, the orders :math:`x < y`, :math:`x = y`
   and :math:`y < x` give

   .. math::

      \exists x_1, x_2\, R_<(x_1, x_2) \land R_>(x_1, x_2) \;\lor\;
      \exists x_1\, R_=(x_1) \;\lor\;
      \exists x_1, x_2\, R_<(x_1, x_2) \land R_>(x_1, x_2),

   with :math:`R_<(x_1, x_2)` standing for the tuple :math:`R(x_1, x_2)`
   with :math:`x_1 < x_2`, :math:`R_>(x_1, x_2)` for the tuple
   :math:`R(x_2, x_1)` with :math:`x_1 < x_2`, and :math:`R_=(x_1)` for
   the tuple :math:`R(x_1, x_1)`. The orders :math:`x < y` and
   :math:`y < x` give the same disjunct: in the first, :math:`x` is
   :math:`x_1` and :math:`y` is :math:`x_2`; in the second, :math:`y` is
   :math:`x_1` and :math:`x` is :math:`x_2`, and the atoms of
   :math:`R(x, y)` and :math:`R(y, x)` are exchanged. The ranked
   relations are computed on the data, each tuple keeping its probability
   (``_ranked_relation``). A comparison of two ranked variables of a split
   atom is true or false in each order, and replaced by its truth value, the disjuncts of
   the orders it falsifies dropped (``RankAtoms``): with :math:`x < y`,
   :math:`\exists x, y\, R(x, y) \land R(y, x) \land x < y` is
   :math:`\exists x_1, x_2\, R_<(x_1, x_2) \land R_>(x_1, x_2)`, whose
   pairs are independent, lifted as :math:`1 - \prod_{a < b} (1 - p(a,
   b)\, p(b, a))`.

   The query is declined, and left to the next solver, when a relation to
   split occurs within a negation; when a ranked position has a constant,
   or a comparison of a ranked variable with another term or a function
   has a ranked variable, or no order satisfies the comparisons; when an
   answer variable, or one of a choice, is at a ranked position, as
   in :math:`\exists y\, R(x, y) \land R(y, y)`, since the ranked relations
   do not shatter the constants it stands for; when the
   ranked columns are not all of real numbers or all of strings, the types
   with a total order and an equality, or contain NaN; or when more than
   ``[PROBABILISTIC_SOLVER] max_ranked_variables``, two by default, variables are to rank, as the number of
   orders, 1, 3, 13, 75…, makes planning exponential. Only variables in
   both orders in two atoms are detected, as in the check of rankedness: a
   cycle such as :math:`R(x, y) \land R(y, z) \land R(z, x)` is not
   ranked, which the separator variable rule still checks. A bound and an
   answer variable in both orders, :math:`Q(x) = \exists y\, R(x, y) \land
   R(y, x)`, need no ranking, and are split on :math:`y = x` and
   :math:`y \neq x` by "answer variables as constants".


Base cases
   A single atom is read from its relation; a subquery whose atoms are all
   deterministic is computed by ordinary relational algebra, with
   probability 1. The empty conjunction, true, as a conjunct
   :math:`\top \vee \psi` once minimised, is the empty tuple with
   probability 1, true in every world.

Minimisation
   Redundant atoms and disjuncts are removed with the containment test of
   :mod:`neurolang.probabilistic.containment`: a conjunctive query
   contains another when there is a homomorphism from the first into the
   second (Chandra and Merlin), and a union contains another when each
   disjunct of the second is contained in one of the first (Sagiv and
   Yannakakis). No containment is searched for a query with a
   negated ``∃``: the homomorphisms say nothing of it, and it is not expanded
   to the disjunctive normal form of its rules, exponential for the negation
   of a union of conjunctions. The base cases are then tried
   again.


Independent conjunction
   With the query in conjunctive normal form, if its conjuncts split into
   components with no probabilistic relation in common, they are
   independent:

   .. math::

      P[Q_1 \land Q_2] = P[Q_1]\,P[Q_2].


Independent disjunction
   With the query in disjunctive normal form, if its disjuncts split into
   components with no probabilistic relation in common:

   .. math::

      P[Q_1 \lor Q_2] = 1 - (1 - P[Q_1])(1 - P[Q_2]).

Plans of many components
   The plan of :math:`n` independent components is the join (the union) of
   their plans, whose probabilities multiply (:math:`1 - \prod_i (1 - p_i)`
   for the union): tuple by tuple these operations are associative and
   commutative, so that any bracketing of the :math:`n` plans gives the same
   probabilities, and the plan joins them in chunks of 16 consecutive
   components that share columns (``join_in_chunks``, also used by the
   greedy ordering of the joins) instead of in a chain: the walkers that
   optimise and solve a plan recurse once per level of its tree, and a chain
   of about 250 joins exceeded the limit of the recursion. For at most 16
   components, and where a component shares no column with the one before
   it, the plan is the chain, where a chunk would be a cross product. When
   the runs of components that share columns share none with each other,
   which is the case of independent components of different variables, their
   join is a product whatever the tree, and the runs are joined in chunks
   too. Otherwise the runs stay in a chain, except in the translation of a
   rule body to relational algebra, whose runs, when more than 16, are the
   operands of one n-ary join evaluated in the order of the chain (the
   solver of the plans takes no n-ary join).

Separator variable
   A variable :math:`z` is a separator variable of :math:`\exists z\,Q(z)`
   if it occurs in every atom and, for each relation, in the same position
   of all of its atoms; a constant is not one, as :math:`a` in
   :math:`\neg S(a)`, which would be lifted again as it is. The events
   :math:`Q(a)` for different values :math:`a` then concern different
   tuples and are independent:

   .. math::

      P[\exists z\, Q(z)] = 1 - \prod_a (1 - P[Q(a)]).

   The atoms of a deterministic relation need not have :math:`z`, nor at
   the same position, in ``find_separator_variables``: a deterministic
   relation in two atoms, as :math:`\mathit{organ}` in

   .. math::

      \exists g, d_1, d_2\, \mathit{te_{brain}}(d_1, g) \land
      \mathit{organ}(d_1, \mathit{brain}) \land
      \mathit{te_{blood}}(d_2, g) \land \mathit{organ}(d_2, \mathit{blood}),

   leaves :math:`g` a separator variable, as it is with two
   deterministic relations (see `Correctness of the plans`_).

   When the plan of the subqueries is not pure, the rules that follow are
   tried on the query as it is. The plan algebra also has ``IndependentProjectionUniversal``, the dual
   projection for a universally quantified separator variable
   [Suciu2020]_, but it is not one of the implemented rules: the
   algorithm's conversions to normal forms
   (``convert_to_dnf_existential_ucq``, ``convert_to_cnf_existential_ucq``)
   accept FO∃¬ formulas only, ``convert_ucq_to_ccq`` rewrites universals as
   :math:`\lnot\exists\lnot` before them, and ``separator_variable_plan``
   chooses the universal projection only when the prenex form of the query
   has no existential quantifier, as for :math:`\lnot\exists y\, R(y)`,
   whose plan is then impure. No test of the lifting builds it. It would
   need the opposite convention for the support of a plan (see the
   probabilistic model in `Correctness of the plans`_).


Inclusion–exclusion
   For a conjunction :math:`Q_1 \land \dots \land Q_n` in conjunctive normal
   form,

   .. math::

      P\Big[\bigwedge_{i} Q_i\Big] =
      \sum_{\emptyset \neq S \subseteq \{1..n\}}
      (-1)^{|S|+1}\, P\Big[\bigvee_{i \in S} Q_i\Big].

   :func:`~neurolang.probabilistic.dalvi_suciu_lift.inclusion_exclusion_conjunction`
   converts each of the :math:`2^n - 1` disjunctions
   :math:`f(S) = \bigvee_{i \in S} Q_i` to disjunctive normal form, and
   orders them (``_formulas_weights``): :math:`T \preceq S` when
   :math:`T \subseteq S`, or when
   :func:`~neurolang.probabilistic.containment.is_contained` finds that
   :math:`f(T)` implies :math:`f(S)`, the relation being then closed
   transitively. For positive unions of conjunctive queries without
   comparisons, the free variables being constants, the test is complete:
   a conjunctive query implies another exactly when there is a
   homomorphism from the second into the first (Chandra and Merlin), and
   a union implies another exactly when each of its disjuncts implies one
   of the other's (Sagiv and Yannakakis); the variables are frozen into
   values (``FrozenVariable``) different from every constant, so that a
   variable named as a constant, as in :math:`\exists a\, R(a)`, does not
   match it. Otherwise the test is sound but not complete: a negated atom
   :math:`\lnot R(\bar x)` is matched only by the same negated atom,
   through the relation :math:`\bar R` of ``NegatedSymbol``
   (``negations_as_atoms``), a disjunct with the negation of another
   formula, as :math:`\lnot\exists x\, R(x)`, is found contained in
   none, a comparison is matched as an atom, not by the implications of
   the orders (Klug), and two atoms of a probabilistic choice, which are
   the same tuple when both true, are known to be one only when the
   rewriting of the choices has unified them. The disjunctions contained in each other are
   one term, lifted once, and the weight of each term is
   :math:`\mu(S) = 1 - \sum_{T \prec S} \mu(T)`
   (``mobius_weights``, ``mobius_function``), so that a term whose weight
   is 0 is not lifted. These cancellations remove terms that may be
   #P-hard while the conjunction is not [Dalvi2012]_; a term that is not
   cancelled and that the algorithm cannot lift is marked ``NonLiftable``,
   which makes the plan impure (``is_pure_lifted_plan``), and the query is
   declined unless another rule lifts it. The rule is applied only when
   all the conjuncts have the same free variables
   (``_have_the_same_free_variables``), and when its :math:`2^n - 1` terms
   are at most ``max_expansion_terms`` (see `Bound of the expansions`_),
   and only after ``conjunction_sharing_rows_plan`` declines (see
   :ref:`events sharing rows <shared-rows>`).
   :ref:`inclusion-exclusion` proves that the plan is exact although the
   containment test is not complete.


Disjoint projection on a probabilistic choice
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suciu et al. [Suciu2011]_ (section 4.3.1) extend the algorithm to
block-independent disjoint relations, of which a probabilistic choice is
one block: the events of different tuples of a block are mutually
exclusive, and for a conjunctive query with an atom :math:`C(\bar z)` of
a choice, :math:`\bar z` being quantified,

.. math::

   P[\exists \bar z\, Q] = \sum_{\bar a} P[Q[\bar a/\bar z]].

NeuroLang applies it to unions of conjunctive queries as the disjoint
separator (see `Extensions of the Dalvi–Suciu algorithm`_).

Non-repeating queries with negation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A query is *non-repeating* when none of its probabilistic relations
occurs twice in it. Fink and Olteanu show that a non-repeating query
without union, built from joins, projections and negations, on
tuple-independent relations, can be computed in polynomial time if it is
hierarchical, and is #P-hard otherwise [Fink2014]_ [Fink2016]_. NeuroLang's
planner for these queries, which accepts more of them, is described in
`Planning non-repeating queries`_.

NeuroLang's additions
---------------------

The rewritings and rules of this section are NeuroLang's own: the
references they cite give the techniques they build on, not their
correctness, which is proved in `Correctness of the plans`_. They are
sound, but not known to be complete: some tractable queries may still be
declined, and left to weighted model counting.

Preparing the query
~~~~~~~~~~~~~~~~~~~

Before lifting, :func:`~neurolang.probabilistic.dalvi_suciu_lift.solve_succ_query`
rewrites the query as follows.

Rules which differ by a constant
   The rules of a predicate which only differ by the constant at a
   position of their heads, and by it in their bodies, as
   :math:`v(\mathtt{a}) \leftarrow \varphi(\mathtt{a})` and
   :math:`v(\mathtt{b}) \leftarrow \varphi(\mathtt{b})`, are made one
   rule with a relation of these constants
   (:func:`~neurolang.probabilistic.exclusive_views.program_with_merged_rules`,
   ``MergeRulesOfConstants``). The predicates reached from the query are
   rewritten. A body comparison ``g == 'a'`` of a head variable is
   already a constant of the head. *Proof.* :math:`x = c \land
   \varphi(c) \equiv x = c \land \varphi(x)`, and the variables of a body
   are local to its rule, so the rules can name them alike; hence

   .. math::

      \bigvee_i \exists \bar y\, (x = c_i \land \varphi(c_i, \bar y))
      \equiv \exists \bar y\, (\varphi(x, \bar y) \land D(x)),
      \quad D = \{c_1, \dots, c_n\}.

   :math:`D` is deterministic, the same in every world, so each world has
   the same tuples of :math:`v` with either rules, and every query over
   :math:`v` the same probability. A comparison of a ``COUNT`` of
   :math:`v` is then that of one conjunction, lifted by *At least k*
   [Re2009]_.

   The merged rule can be a harder query for the rules of the lifting.
   With :math:`\varphi(x) = \exists d\, (e(d, x) \land r(d))`,
   :math:`\exists g\, (v(g) \land s(g))` becomes
   :math:`\exists g\, \exists d\, (r(d) \land e(d, g) \land s(g) \land
   D(g))`, which is #P-hard for an arbitrary :math:`D` [Dalvi2012]_,
   while each of its two rules is over one value only. Both programs are
   equivalent, so the query is tried on both, and the order only depends on
   what the merge left:

   * when the rules of each merged predicate became one, the merged program
     is first: a comparison of its ``COUNT`` is that of one conjunction,
     while with the :math:`k` rules as written it goes through a normal
     form whose size is exponential in :math:`k`;
   * when some rules of a merged predicate stay apart, it is still a union,
     which :math:`D` can make #P-hard: the program as written is first, and
     the partly merged one is tried when the solver declines it. That second
     attempt is bounded: it is declined when the conjunctive normal form of
     its flattened query is too large (:ref:`bound-of-the-expansions`),
     before the query is shattered, ranked and lifted, which could take
     minutes, or recurse too deep, to decline it. The program as written and the fully merged one are not
     bounded so. A partly merged program over the bound that the lifting
     would plan is left to the next solver.

   In the same way, the equal disjunctions of values of a variable in a
   rule, :math:`x = c_1 \lor \dots \lor x = c_n` and :math:`y = c_1
   \lor \dots \lor y = c_n`, are one auxiliary predicate of the facts
   :math:`c_1, \dots, c_n` (``ConvertSRNFToHornClause``), so that the
   copies of an event that ``COUNT`` makes use the same relation.

Flattening
   The rules the query depends on are unfolded into its body, giving a
   union of conjunctive queries in disjunctive normal form.

Exclusive views
   The Dalvi–Suciu solver first keeps some intensional predicates out of
   the unfolding, as probabilistic choices of the tuples of their
   relations with their probabilities
   (:func:`~neurolang.probabilistic.exclusive_views.program_with_exclusive_views`).
   A predicate :math:`V` is a *view* of the query when

   * it is *exclusive*, at most one of its tuples being true in every
     world (``is_exclusive``): it is a choice, or each of its rules has
     every variable of its head as an argument of a positive conjunct of
     an exclusive relation, and any two of its rules have positive
     conjuncts of the same exclusive relation with different constants at
     a position;
   * no probabilistic relation that its rules use is used by the rest of
     the query, reached without going through :math:`V`;
   * it is reached from the query through predicates which are not views,
     and the query is not a single atom of :math:`V`.

   The probability of each tuple of :math:`V` is that of the query
   :math:`V(\bar x)`, lifted by the same solver first (recursively, with
   its own views); a view it declines is unfolded. A query with a negation,
   or rules with one, has no views. In a Bayesian network written with one
   choice per row of each table (see "Bayesian networks" in `Extensions of
   the Dalvi–Suciu algorithm`_), a node is exclusive, its rules selecting
   different values of its parents; the parent of the queried node of a
   tree is a view, so that :math:`P[X_9 = t]` on a chain of 10 variables
   is the sum over :math:`v` of :math:`P[X_8 = v]\,P[C_{9,v}(t)]`, and
   :math:`P[X_8 = v]` is computed so too, instead of the union of
   :math:`2^9` conjunctions that the budget of the normal forms declined.
   With :math:`P[X_5 = f \land X_9 = t]`, :math:`X_5` is a view, while the
   nodes between them are not, :math:`X_5` using what :math:`X_9` uses.
   A relation of at most one tuple is exclusive too.

   *Conditioning on an asserted tuple.* :math:`P[X_9 = t \mid X_0 = t]`
   has no view between :math:`X_0` and :math:`X_9`, all of which use the
   table of :math:`X_0`, and its joint is declined by the budget. When
   the budget declines a query whose body has a ground conjunct
   :math:`C(\bar a)` of a choice :math:`C` of more than one tuple (a view
   included), the query is solved again on the program conditioned on it
   (:func:`~neurolang.probabilistic.exclusive_views.given_an_asserted_choice`):
   :math:`C` is the deterministic relation of :math:`\bar a`, and the
   conjunct an atom of a fresh choice of the single tuple :math:`\bar a`
   with the probability :math:`P[C(\bar a)]`, since

   .. math::

      P[C(\bar a) \land \psi] = P[C(\bar a)]\; P[\psi \mid C(\bar a)].

   :math:`X_0` being then the relation of :math:`t`, of one tuple, the
   nodes below it are exclusive and use no probabilistic relation of the
   rest, and the parent of :math:`X_9` is a view. Each conditioning fixes
   one more choice, so that they end. The proofs are in `Correctness of
   the plans`_.

Constants of the query
   A rule is unfolded with the most general unifier of its head and the
   query's atom, so that a constant of the query, as in
   ``PROB[ind('a')]``, replaces the head variable in the whole body: the
   selection of the constant is pushed into the body, and the plan is
   that of the body for this constant, not of the rule for all values
   selected afterwards (``FlattenQueryInNonRecursiveUCQ``). A comparison
   of the body becomes then one of two constants, as
   :math:`d = \mathtt{a}` or :math:`d = d` for :math:`d = \mathtt{a}`,
   which is evaluated: a true one is removed, a false one makes the body
   false, and the rule gives no answer
   (``FlattenQueryInNonRecursiveUCQ.comparison_of_constants``, the truth
   values removed by ``SimplifyFlatQuery``). The truth values ``True``
   and ``False`` written in a body are kept by the flattening
   (``FlattenQueryInNonRecursiveUCQ.truth_value``) and removed in the
   same way.

   The existential quantifiers of the variables of the body out of the
   head are then pushed down (``PushExistentialsDownConjunctionsMixin``),
   :math:`\exists y\, (A \land B) \equiv A \land \exists y\, B` for
   :math:`y` not free in :math:`A`, and
   :math:`\exists x\, \exists y\, \varphi \equiv
   \exists y\, \exists x\, \varphi`. An outer quantifier is swapped
   through a chain :math:`\exists y_1 \dots \exists y_k\, \psi`, none
   of whose quantifiers moves into :math:`\psi`, only when it moves into
   :math:`\psi` itself (``_moves_into_matrix``): the number of walks is
   then polynomial in :math:`k` rather than :math:`2^k`, as for a
   deterministic atom with twenty columns that only it uses.

Absorption in negations
   Conjuncts asserted outside a negation are removed from it, by the
   absorption law

   .. math::

      A \land \lnot(A \land B) \equiv A \land \lnot B, \qquad
      A \land \lnot\exists y\,(A \land B) \equiv A \land \lnot\exists y\, B
      \quad (y \text{ not free in } A).

   The law holds in every interpretation, hence in every possible world.
   It removes, for instance, a probabilistic atom repeated within a
   negation, which can make the query non-repeating, the class of queries
   with negation for which Fink and Olteanu characterise liftability
   [Fink2016]_. A negated conjunction all of whose conjuncts are asserted
   is a contradiction and is left unchanged
   (:class:`~neurolang.logic.transformations.AbsorbAssertedConjunctsInNegations`).

Contradicting disjuncts
   A disjunct with a negated conjunct :math:`\lnot A`, where :math:`A` is
   one of its conjuncts or is asserted by the conjunction of which the
   disjunction is a conjunct, is removed:

   .. math::

      A \land (B \lor (C \land \lnot A)) \equiv A \land B, \qquad
      B \lor (A \land C \land \lnot A) \equiv B,

   also through the existentials of the disjunct which do not quantify a
   variable of :math:`A`. A disjunction all of whose disjuncts are
   contradictions is left unchanged. The translation of a negated
   existential to rules gives such disjuncts:
   :math:`\lnot\exists y\,(B \land A)`, with :math:`y` not free in
   :math:`A`, is :math:`\lnot\exists y\, B \lor \lnot A`, so that

   .. math::

      A \land \lnot\exists y\,(B \land A) \equiv
      A \land (\lnot\exists y\, B \lor \lnot A) \equiv
      A \land \lnot\exists y\, B,

   which is the absorption in negations, after the translation. For
   instance, with a choice :math:`C`, the query
   :math:`T(s, t) \land C(s) \land \lnot\exists t_1\,
   (T(s, t_1) \land t_1 \neq t \land C(s))` is rewritten without the
   choice in the negation, and is lifted by the projection on the choice
   (:class:`~neurolang.logic.transformations.RemoveContradictingDisjunctsMixin`,
   in :class:`~neurolang.logic.transformations.AbsorbAssertedConjuncts`).

   A query that has a formula and its negation as conjuncts, once its
   existentials are moved to the front, is false in every world: its answer
   is empty, without a plan (``is_contradiction``).

Deterministic negations
   A negated conjunct :math:`\lnot N(\bar x)` whose atoms are all
   deterministic relations or comparisons is the same relation in every
   possible world. With :math:`G(\bar x)` the deterministic conjuncts of
   the query whose variables are among :math:`\bar x`, it is replaced by a
   fresh deterministic relation defined by a relational algebra
   expression,

   .. math::

      D(\bar x) := G(\bar x) \land \lnot N(\bar x), \qquad
      G \land \lnot N \equiv G \land D,

   :math:`G` being conjoined within the existentials of :math:`N` so that
   they are range-restricted, as in
   :math:`\lnot\exists t_1\,(T(t_1) \land M(s, t_1) \land t_1 \neq t)`.
   The negation is left unchanged when no non-empty :math:`G` binds all of
   :math:`\bar x`, for instance when :math:`N` is closed
   (:mod:`neurolang.probabilistic.deterministic_subqueries`). The
   expression is not evaluated while planning: marked with
   :class:`~neurolang.relational_algebra.relational_algebra.Materialise`,
   it is a subexpression of the plan, computed as a set when the plan is
   evaluated.

Deterministic builtins
   The lifting rules plan comparisons but no other builtin, such as
   ``startswith``. The conjunction :math:`B(\bar y)` of the builtins of a
   conjunction whose variables are among those of one of its deterministic
   atoms :math:`R(\bar x)` is replaced with :math:`R` by a fresh
   deterministic relation, defined as for the deterministic negations,

   .. math::

      D(\bar x) := R(\bar x) \land B(\bar y), \qquad
      R \land B \equiv D,

   so that ``schaefer(l, r), startswith('17Networks LH Vis', l)`` in a
   probabilistic rule is lifted as when a deterministic rule selects the
   labels, instead of being solved by weighted model counting. The builtins
   are replaced wherever they are in the query, within a negation too, as in
   :math:`\lnot\exists y\, (R(y) \land B(y) \land S(y))`.

   Subqueries that only differ by the names of their columns are replaced by
   the same relation. In :math:`\mathrm{PROB}[\mathrm{COUNT}(x; a(x)) \geq
   k]` the event :math:`a` is copied :math:`k` times, and *At least k*
   requires the copies to be the same up to the renaming of their variables:
   with one relation per copy, a filter in :math:`a` would make them differ.

   An equality :math:`y = f(\bar x)` of a variable with a function of
   other variables, all of them in an atom :math:`A`, deterministic or
   probabilistic, of the conjunction, is replaced by a fresh deterministic
   relation of the values of the function on the tuples of :math:`A`, the
   support of :math:`A` if it is probabilistic:

   .. math::

      F(\bar x, y) := \pi_{\bar x}(A) \land y = f(\bar x), \qquad
      A \land y = f(\bar x) \equiv A \land F(\bar x, y).

   :math:`F` is a function of :math:`\bar x`, so that in :math:`R(x)
   \land T(y) \land y = x + 1`, :math:`y` separates the query (see the
   separator determined by a functional dependency, in `Extensions of the
   Dalvi–Suciu algorithm`_).

   Two atoms of the same probabilistic choice relation are true together
   only if they are the same tuple, as exactly one tuple of the choice is
   true. Their arguments are therefore made equal
   (:func:`~neurolang.probabilistic.expression_processing.lift_optimization_for_choice_predicates`).
   This holds for the atoms of a conjunction: the disjuncts of a
   disjunction are rewritten apart, and the atoms of a conjunction are not
   made equal to those within its disjunctions, since :math:`C(s) \lor
   C(f)` does not need both to be true. A variable made equal to a
   constant is replaced by it, and two atoms that cannot be made the same
   tuple, as :math:`C(0, 0) \land C(0, 1)` or :math:`C(x, x) \land C(0,
   1)`, make the conjunction false.

   A ground atom :math:`C(\bar a)` of a choice, a conjunct, does decide
   the atoms of :math:`C` within the other conjuncts, at any depth, as
   soon as the query is flattened and before the budget of the normal
   forms:

   .. math::

      C(\bar a) \land \varphi \equiv C(\bar a) \land
      \varphi[\top / C(\bar a),\ \bot / C(\bar t)]

   for every atom :math:`C(\bar t)` with, at a position, a constant other
   than that of :math:`\bar a`, and the truth values are simplified, with
   :math:`\top \lor \psi \equiv \top`
   (:class:`~neurolang.probabilistic.expression_processing.ChoicesGivenAsserted`,
   applied by both lifted solvers). An atom of :math:`C` with variables
   that agree with :math:`\bar a` on its constants is kept. In a Bayesian
   network written with one choice per row of each table (see "Bayesian
   networks" in `Extensions of the Dalvi–Suciu algorithm`_), evidence on a
   root, :math:`R(t)`, makes false the half of the unfolded union that
   selects :math:`R(f)`: :math:`P[X_6 = t \mid X_0 = t]` on the chain
   :math:`X_0 \to \dots \to X_6`, whose joint unfolds into 64
   conjunctions, was declined by the budget, and is lifted from the 32 of
   :math:`X_0 = t`. The proof is in `Correctness of the plans`_
   ("Rewriting of the choices").

   A ground atom :math:`A(\bar a)` of any relation, a conjunct, likewise
   decides its own occurrences, :math:`A(\bar a) \land \varphi \equiv
   A(\bar a) \land \varphi[\top / A(\bar a)]`, the other tuples of
   :math:`A` being kept. So, with three events :math:`B`, :math:`N` and
   :math:`W` on different tuples, the numerator of :math:`P[B \land \lnot
   N \land \lnot W \mid` exactly one of them :math:`]` is lifted as
   :math:`B \land \lnot N \land \lnot W`; kept whole beside :math:`B`,
   the condition unfolds into 48 conjunctions. A negated ground atom
   conjunct decides its atom as false, :math:`\lnot A(\bar a) \land
   \varphi \equiv \lnot A(\bar a) \land \varphi[\bot / A(\bar a)]`: an
   event that repeats :math:`\lnot A(\bar a)` is true, and a disjunct
   that asserts :math:`A(\bar a)`, with a negated existential that the
   normal forms would expand before declining the query, is dropped.

   An atom :math:`C(\bar v)` within a negated existential of a
   conjunction which asserts :math:`C(\bar u)` is made :math:`C(\bar u)`,
   when the variables of :math:`\bar v` that are not those of
   :math:`\bar u` are quantified by the existential, which loses them:

   .. math::

      C(\bar u) \land \lnot\exists W\, (C(\bar v) \land \psi) \equiv
      C(\bar u) \land \lnot\exists W'\, (C(\bar u) \land \psi)
      [\bar u/\bar v],

   and the absorption in negations then removes :math:`C(\bar u)` from the
   negation. For instance, :math:`R(x) \land \lnot\exists t\, (R(t) \land
   S(x, t))` becomes :math:`R(x) \land \lnot S(x, x)`. A negation in which
   the substitution makes a strict comparison of a term with itself, as
   :math:`s_2 \neq s` becoming :math:`s \neq s`, is true, and is removed
   (:class:`~neurolang.probabilistic.expression_processing.UnifyChoicesInNegations`).

   A negated atom of a choice :math:`C` is another tuple of :math:`C`,
   exactly one of its tuples being true:

   .. math::

      \lnot C(\bar u) \equiv \exists \bar f\, (C(\bar f) \land
      \bar f \neq \bar u),

   :math:`\bar f` fresh, after the absorption, so that a contradicting
   disjunct :math:`\lnot C(\bar s)` is first removed
   (:class:`~neurolang.probabilistic.expression_processing.NegatedChoicesAsOtherTuples`).
   With one column, :math:`\bar f \neq \bar u` is :math:`f \neq u`. The
   query :math:`\exists x\, R(x) \land \lnot C(x)` becomes
   :math:`\exists f\, (C(f) \land \exists x\, (R(x) \land x \neq f))`,
   the disjoint projection on :math:`f` of a query that the comparison
   rule lifts (see the projection on a variable, in `Negations and
   comparisons sharing relations`_), with the probability

   .. math::

      1 - \sum_a p_C(a) \prod_{b \neq a} (1 - p_R(b)).

   With several columns, :math:`\bar f \neq \bar u`, that is
   :math:`f_1 \neq u_1 \lor \dots \lor f_n \neq u_n`, is a single
   comparison of the tuples :math:`(f_1, \dots, f_n)` and :math:`(u_1,
   \dots, u_n)`, which the normal forms do not distribute over
   :math:`C(\bar f)`, and which the comparison rule selects as any
   other. The query :math:`\exists x\, R(x) \land \lnot C(x, 1)` is
   the disjoint projection on :math:`(f, g)` of :math:`C(f, g) \land
   \exists x\, (R(x) \land (f, g) \neq (x, 1))`, with the probability

   .. math::

      \sum_{(a, b)} p_C(a, b)\, \Big(1 - \prod_{c : (a, b) \neq (c, 1)}
      (1 - p_R(c))\Big).

   The comparison of tuples makes no single variable different from a
   term, so the comparison rule declines it when the existential conjunct
   shares a relation with the rest of the query, as in
   :math:`R(1) \land \exists x\, (R(x) \land \lnot C(x, 2))`. It also
   declines :math:`\exists x\, \exists y\,
   S(x, y) \land \lnot C(x, y)`, whose existential conjunct has two
   variables compared, although its probability, :math:`\sum_{\bar a}
   p_C(\bar a) (1 - \prod_{\bar b \neq \bar a} (1 - p_S(\bar b)))`, is
   computable.

Equalities within disjuncts
   The variables an equality makes the same are unified, in each disjunct
   of a union apart, as the equality holds in its disjunct only. A
   disjunct keeps its equalities if unifying them would replace a variable
   of the query's head, which every disjunct shares.


Checks
   The query must have no built-in function, except comparisons within
   existential conjuncts (see `Negations and comparisons sharing
   relations`_) and comparisons of the answer variables, conjuncts of the
   query (see `Extensions of the Dalvi–Suciu algorithm`_). Unless the ``check_unate`` option of
   ``[PROBABILISTIC_SOLVER]`` is turned off (see :doc:`performance`), it
   must also use a single kind of quantifier and be *unate*, each relation
   occurring only positively or only negatively.
   The negations and comparisons of `Negations and comparisons sharing
   relations`_ are exempt from this check, as their rules check each
   query they lift, and so are the queries with a negation that are
   non-repeating once their constants are shattered, planned before it
   (see `Planning non-repeating queries`_). Turning the option off disables these soundness
   checks: the rules are then applied to queries for which they are not
   proved, and can give wrong probabilities instead of declining the query
   to weighted model counting.


Comparisons with a constant
   Shattering moves a comparison of a variable with a constant, such as
   :math:`y > 1`, into the atoms of a tuple-independent relation with that
   variable, as it does for :math:`y \neq 1`. Each comparison
   :math:`R.i\ \theta\ c` of a column of :math:`R` with a constant splits
   the tuples of :math:`R` into those with :math:`R.i\ \theta\ c` and those
   with its complement, :math:`<` and :math:`\geq`, :math:`\leq` and
   :math:`>`, :math:`\neq` and :math:`=`, and the relation is split by the
   product of these partitions and of that of its constants. An atom of
   :math:`R` is replaced by the disjunction of the atoms of the sets
   compatible with its constants and with the comparisons of its
   variables in its conjunction, which are then removed: a comparison of a
   variable in no such atom is kept. A comparison outside the
   existentials of its variable's atoms, as in :math:`\exists y\,
   (\exists x\, (R(x) \land S(x, y)) \land y > 1)` once the quantifiers
   are pushed down, is first moved into them, :math:`C \land \exists x\,
   \psi \equiv \exists x\, (C \land \psi)`, :math:`x` being renamed apart
   from the variables of :math:`C`
   (:class:`~neurolang.logic.transformations.FactorConjunctQuantifiers`,
   the conjunction being then flattened),
   unless the conjunction has a negation or a disjunction. The query
   :math:`\exists x, y\, R(x) \land S_{>1}(x, y)` is then lifted by the
   separator variable :math:`x`. A comparison :math:`c\ \theta\ y` is
   first written :math:`y\ \theta'\ c`. The sets are those of the
   comparisons of the conjunctions of the query as written and of its
   disjunctive normal form: under a negation, :math:`\lnot\exists y\,
   (R(y) \land y > 2)` is :math:`\forall y\, (\lnot R(y) \lor y \leq 2)`
   there, with no conjunction of the atom and the comparison, and the
   shattering, which removes the comparison from the query, had not split
   :math:`R` on it: :math:`R(1) \land \lnot\exists y\, (R(y) \land y > 2)`
   was planned as :math:`R(1) \land \lnot\exists y\, R(y)`, of probability
   0.

Constants a deterministic atom excludes
   Before shattering, a conjunction gets :math:`v \neq c` when a variable
   :math:`v` is at a position of a tuple-independent atom where an atom of
   the same relation in the query has the constant :math:`c`, and a
   positive deterministic atom :math:`D(\ldots, v, \ldots)` of the
   conjunction has :math:`v` at a position of :math:`D` where no tuple of
   :math:`D` has :math:`c`
   (:class:`~neurolang.probabilistic.dalvi_suciu_lift.ExcludedConstants`).
   *Proof.* :math:`D` is deterministic, the same relation in every
   possible world, and no tuple of it has :math:`c` at that position: in
   every world, an assignment satisfying the conjunction maps
   :math:`D(\ldots, v, \ldots)` to a tuple of :math:`D`, hence
   :math:`v \neq c`. The conjunction implies the comparison, so that
   :math:`\phi \equiv \phi \land v \neq c` in every world, and the
   probabilities are the same. Shattering then moves the comparison into
   :math:`v`'s atoms (`Comparisons with a constant`_): an atom that could
   be the tuple of the constant's atom only through :math:`v = c` is
   replaced by the atom of the other tuples alone. In

   .. math::

      \exists t\, (S(0, t) \land T(t) \land S(t, l)),

   with :math:`T` a deterministic relation without :math:`0` (the regions
   of the thalamus, wired to the hippocampus and from them to a region
   :math:`l`), :math:`t \neq 0` makes :math:`S(t, l)` an atom of
   :math:`S_{\neq 0}`: the self-join on :math:`S` is gone, and the query
   is lifted by the separator :math:`t` (12.9 s by weighted model counting
   on neurosynth, 1.3 s lifted). With :math:`0` in :math:`T`, nothing is
   added and the query is declined, as before. The values of :math:`D`'s
   column are read at planning time, as those of a `Separator determined
   by a functional dependency`_ are. Not covered: the Boolean query,
   :math:`\exists l` being pushed onto :math:`S(t, l)` alone, the
   comparison is not moved into it.

Tuples deterministic atoms select disjointly
   Before shattering, the atoms of a tuple-independent relation :math:`R`
   in several atoms of the query are replaced by atoms of new relations,
   one per set of tuples of :math:`R` they select, when these sets are
   pairwise disjoint
   (:func:`~neurolang.probabilistic.dalvi_suciu_lift.rename_disjoint_restrictions`).
   The *restriction* of an atom :math:`R(u_1, \ldots, u_k)` gives, for
   each position :math:`i`, the set :math:`V_i` of the values allowed
   there: :math:`\{c\}` for a constant :math:`u_i = c`; for a variable
   :math:`u_i = v`, the values at :math:`v`'s position of the tuples, with
   its constants, of every positive deterministic atom :math:`D(\ldots,
   v, \ldots)` in the scope of the atom, a conjunct of a conjunction with
   a formula containing the atom, :math:`v` not quantified between them;
   all the values otherwise
   (:class:`~neurolang.probabilistic.dalvi_suciu_lift.AtomsInScope`).
   The atom then becomes the atom :math:`R_V(u_1, \ldots, u_k)` of the
   relation of the tuples of :math:`R` with a value of :math:`V_i` at each
   position :math:`i`, with their probabilities, computed on the data at
   planning time. This is done for a relation when its atoms have at
   least two restrictions, one of them by a deterministic atom, and any
   two restrictions allow disjoint sets of values at some position, so
   that the tuples they select are disjoint; otherwise, as when an atom
   of the relation is restricted by no deterministic atom, its atoms are
   left as they are. The values of a deterministic atom are those of each
   of its columns separately, which is sound but may miss a disjointness
   that only their combination shows. In the union

   .. math::

      \exists x, y\, R(x) \land S(x, y) \land D_1(y) \;\lor\;
      \exists x, y\, S(x, y) \land T(y) \land D_2(y),

   the query :math:`H_1` of Dalvi and Suciu, #P-hard, with deterministic
   :math:`D_1` and :math:`D_2`, the atoms of :math:`S` have the
   restrictions :math:`D_1` and :math:`D_2` at :math:`y`'s position. When
   no value is in both, the union is

   .. math::

      \exists x, y\, R(x) \land S_{D_1}(x, y) \land D_1(y) \;\lor\;
      \exists x, y\, S_{D_2}(x, y) \land T(y) \land D_2(y),

   two disjuncts without a probabilistic relation in common, lifted by
   independent disjunction; otherwise it is declined, as before. In

   .. math::

      \exists g, d_1, d_2\, \mathit{target}(X, g) \land
      \mathit{te}(d_1, g, \mathit{AD}) \land
      \mathit{organ}(d_1, \mathit{brain}) \land
      \mathit{te}(d_2, g, \mathit{AD}) \land
      \mathit{organ}(d_2, \mathit{blood}),

   with a single organ per dataset, the atoms of :math:`\mathit{te}`
   become atoms of :math:`\mathit{te}` on the datasets of the brain and
   of the blood, and the self-join is gone; with a dataset of both
   organs, the query is lifted as it is, by the separator :math:`g`. The
   proof is in `Correctness of the plans`_.


Planning non-repeating queries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The planner of non-repeating queries with a negation accepts
disjunctions, comparisons, constants, deterministic relations and
probabilistic choices, which the theorem of `Non-repeating queries with
negation`_ does not cover: its plans are proved correct in `Correctness
of the plans`_, and it is not claimed to plan every tractable query.
Before the Dalvi–Suciu algorithm,
:func:`~neurolang.probabilistic.non_repeating_lift.non_repeating_plan`
plans the non-repeating queries with a negation in this way. The negations
can be nested and can quantify variables, as in
:math:`\exists x\, R(x) \land \lnot\exists y\, (S(x, y) \land \lnot U(x,
y))`, whose quantifiers are mixed once the negations are moved to the
atoms, which the checks of the Dalvi–Suciu algorithm decline.

The query is first rewritten with two equivalences, which hold in every
possible world and keep it non-repeating:

* equalities with a quantified variable are eliminated in every
  subformula, :math:`\exists v\, (v = e \land \varphi) \equiv
  \varphi[e/v]` for a variable or a constant :math:`e`, as in
  :math:`\lnot\exists u\, (W(s, u) \land u = t) \equiv \lnot W(s, t)`;
* a negated disjunction is the conjunction of the negated disjuncts,
  :math:`\lnot(A \lor B) \equiv \lnot A \land \lnot B`, the disjuncts
  possibly having different free variables, as in
  :math:`M(s, t) \land \lnot(K(s) \lor G(s, t))`.

As the subformulas of a non-repeating query have different relations, they
are independent, and the plan is built with the independent operations
only:

* a conjunction is the join of its positive conjuncts, filtered by its
  comparisons, from which its negated conjuncts are removed with
  ``Difference``, :math:`P[A \land \lnot B] = P[A]\,(1 - P[B])`. Without
  positive conjuncts, as in :math:`\lnot R(\mathtt{a})` or
  :math:`\lnot\exists x\, R(x)`, they are removed from what is certain,
  :math:`P[\lnot B] = 1 - P[B]`;
* a disjunction of formulas with the same free variables is their
  independent union;
* :math:`\exists \bar v\, (\varphi_1 \lor \varphi_2)` is planned as
  :math:`\exists \bar v\, \varphi_1 \lor \exists \bar v\, \varphi_2`,
  each disjunct keeping the quantifiers of its variables. For instance, a
  negated predicate defined by two rules, :math:`N(s) \leftarrow F(s)` and
  :math:`N(s) \leftarrow M(s, t)`, flattens to
  :math:`\lnot\exists t\, (F(s) \lor M(s, t))`, which is planned as
  :math:`\lnot F(s) \land \lnot\exists t\, M(s, t)`;
* :math:`\exists \bar v\, \varphi` is first split into the groups of
  conjuncts of :math:`\varphi` connected by the variables of
  :math:`\bar v`, the other conjuncts being moved out of the quantifier.
  Each group is then projected on one of its variables :math:`v` that
  occurs in every probabilistic atom of the group, including those within
  its negations: the events :math:`\varphi(a)` for different values
  :math:`a` concern different tuples, and the projection is independent,
  :math:`1 - \prod_a (1 - P[\varphi(a)])`. When a probabilistic choice
  conjunct of the group has :math:`v`, the events are mutually exclusive
  instead, and the projection is disjoint, :math:`\sum_a P[\varphi(a)]`.
  If no variable of the group occurs in all of its probabilistic atoms, as
  in the #P-hard
  :math:`\exists x\, R(x) \land \lnot\exists y\, (S(x, y) \land T(y))`,
  or if another condition fails, such as a comparison or a negation whose
  variables are not bound by the rest of its conjunction, or a choice atom
  with the variable that is not a conjunct of the group, no plan is given
  and the query is left to the Dalvi–Suciu algorithm.

Deterministic relations do not count as repetitions, and do not need to
have the projected variable.

A query in which a tuple-independent relation occurs more than once is
first shattered on its constants, as by the Dalvi–Suciu algorithm (see
"Shattering constants" in `The Dalvi–Suciu algorithm`_), and then planned
if it has become non-repeating. Shattering thus applies before the
non-repeating test, and before the unate check of the Dalvi–Suciu
algorithm, which the planned query does not reach. Atoms of a relation
with different constants at the same position become atoms of different
relations. With ``test_evidence``, :math:`T`, tuple-independent and
``drug_target``, :math:`D`, deterministic, the query

.. code-block:: neurolang

   pd_hit() :- drug_target('Tirofiban Hydrochloride', g), test_evidence(d, g, 'PD')
   ad_hit() :- drug_target('Tirofiban Hydrochloride', g), test_evidence(d, g, 'AD')
   good() :- pd_hit(), ~ad_hit()

flattens to :math:`\exists g, d\, (D(\mathit{tir}, g) \land T(d, g, PD)) \land
\lnot\exists g', d'\, (D(\mathit{tir}, g') \land T(d', g', AD))`, which repeats
:math:`T` positively and negated, and was declined as not unate. Shattered,
it is :math:`\exists g, d\, (D(\mathit{tir}, g) \land T_{PD}(d, g)) \land
\lnot\exists g', d'\, (D(\mathit{tir}, g') \land T_{AD}(d', g'))`, non-repeating,
and planned as :math:`P[\mathit{pd\_hit}]\,(1 - P[\mathit{ad\_hit}])`.
The same constant in both atoms, as with ``'PD'`` for two drugs sharing a
gene, leaves the relation repeated, and the query to the next rules. The
choices are not shattered, as in the Dalvi–Suciu algorithm, and a query
repeating a choice stays repeating.

In Datalog, the rules of a predicate share their head variables, so the
negation of a predicate defined by several rules always has disjuncts with
the same free variables once the quantifiers are pushed into them;
disjuncts with different free variables only arise in queries built with
the Python API.

Extensions of the Dalvi–Suciu algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Independent negation
   With the query in conjunctive normal form, a negated component sharing
   no probabilistic relation with the rest is independent of it:

   .. math::

      P[Q_1 \land \lnot Q_2] = P[Q_1]\,(1 - P[Q_2]),

   computed with ``Difference``: the query is liftable when its positive
   and negated parts are (see `Correctness of the plans`_). ``Difference``
   keeping the columns of its left side, a variable of :math:`Q_2` that
   :math:`Q_1` does not have, and that another atom :math:`A(x)` of the
   query has, is first bound by the deterministic relation
   :math:`D = \{x : A(x)\}` (``bind_negations``); the plan is declined
   when no atom has it. Fink and
   Olteanu study the converse, for queries with negation without repeated
   relations [Fink2014]_ [Fink2016]_.

Conjunction of negations
   A query without free variables whose conjuncts are all negations is the
   negation of their union,

   .. math::

      P[\lnot Q_1 \land \dots \land \lnot Q_k] =
      1 - P[Q_1 \lor \dots \lor Q_k],

   and the union is lifted (``_negated_union``), its independent parts
   apart first: only for these is the probability the product of the :math:`1 -
   P[Q_i]` [Dalvi2012]_. For conjunctions :math:`Q_i` of two atoms, the
   disjunctive normal form of the conjunction has :math:`2^k` disjuncts, and
   that of the union :math:`k`. A conjunction with another conjunct, such as an
   atom, is not rewritten and its normal form multiplies the negations; it is
   declined over the bound. Nor is one whose union has a negation, which its
   own normal form can make positive.

Independent components apart
   The conjunctive normal form of a query is split into components that
   have no probabilistic relation in common, and the plans of the
   components are joined (the independent join of [Dalvi2012]_). When some
   component is not lifted, the rules below are tried on the query as it
   is, which they need when a component binds the variables of another,
   as :math:`C(x, y)` the tuples of the disjunction :math:`R(x) \lor
   T(y)`, whose disjuncts have different columns, and so no plan (see
   "Unions of plans with the same columns" below). They are tried apart on
   the *groups* of components that depend on each other: two components do
   when they share free variables and one has a union whose disjuncts have
   different columns (``_union_has_the_same_columns``), which the other
   binds, directly or through others. The groups are independent for each
   value of the free variables, which they may share:

   .. math::

      P[(Q_1 \land \dots \land Q_m)\theta] = \prod_i P[Q_i\theta],

   which the join of their plans on these variables computes. A query with
   a single group is tried as it is. The inclusion–exclusion of a
   conjunction is exponential in the number of its clauses: with
   :math:`n` independent atoms :math:`U_i(z_i)`, or :math:`U_i(w, z_i)`
   with an answer variable :math:`w` that the core has, next to a query
   that is not liftable, such as :math:`R(x) \land S(x, y) \land T(y)`,
   it enumerated the subsets of the :math:`n + 1` clauses before declining,
   ``dalvi_suciu_lift`` being called 1, 11, 30, 180 and 966 times for
   :math:`n` = 0, 1, 2, 4 and 6, and now at most :math:`2n + 2` times
   for :math:`n \ge 1`, a plan ending at its first component not lifted. The answers
   :math:`z` of the union of
   :math:`h(z) \leftarrow C(x, y) \land R(x) \land T(z)` and
   :math:`h(z) \leftarrow C(y, x) \land T(x) \land T(z)`, with :math:`C` a
   probabilistic choice, were declined because the component of
   :math:`z` kept the rules from the union of the choice: they are lifted.
   The proof is in `Correctness of the plans`_.

Disjoint separator
   The counterpart, for probabilistic choices, of the separator variable
   (:func:`~neurolang.probabilistic.dalvi_suciu_lift.disjoint_separator`).
   A choice cannot have a separator variable: the events of different
   values of its variables are exclusive, not independent. In the prenex
   form :math:`\exists \bar y\, \bigvee_i Q_i` of a union, the atoms of a
   choice :math:`C`, one in each disjunct, are made the same atom
   :math:`C(\bar z)` by renaming the quantified variables of each disjunct
   into those of the first. The events :math:`\bigvee_i Q_i(\bar a)` for
   different values :math:`\bar a` of :math:`\bar z` are then exclusive and

   .. math::

      P\Big[\exists \bar z\, \bigvee_i Q_i\Big] =
      \sum_{\bar a} P\Big[\bigvee_i Q_i(\bar a)\Big]

   This is the disjoint projection of Suciu et al. (see `Disjoint
   projection on a probabilistic choice`_), applied here to a union of
   conjunctive queries, as the separator variable is to unions; its proof
   is in `Correctness of the plans`_. When the atoms of the disjuncts
   other than the choice atoms are deterministic, :math:`P[C(\bar a) \land
   D(\bar a)] = P[C(\bar a)]\,[D(\bar a)]`: the plan joins the choice with
   the deterministic union :math:`D`, in a single projection, whatever the
   number of disjuncts. :math:`D` is a fresh deterministic relation,
   computed as a set (marked with ``Materialise``, as the deterministic
   subqueries above) when the tuples of its relations are known as sets,
   and otherwise as the support of its plan. Otherwise the union is
   lifted for every :math:`\bar a` by the other rules. When they decline
   it and no other atom has the relation of a choice atom, the rest is
   independent of the choices:
   :math:`P[\bigvee_i (C(\bar a) \land R_i(\bar a))] = P[C(\bar a)]\,
   P[\bigvee_i (D_C(\bar a) \land R_i(\bar a))]`, :math:`D_C` the
   deterministic relation of the tuples of :math:`C`. This gives every
   disjunct of the rest the variables of :math:`C`, as a union needs:
   :math:`\exists x, y\, (C(x, y) \land R(x)) \lor \exists x, y\,
   (C(y, x) \land T(x))`, renamed into :math:`\exists x, y\, C(x, y)
   \land (R(x) \lor T(y))`, has the rest :math:`R(a) \lor T(b)`, whose
   disjuncts have different columns, lifted as :math:`(D_C(a, b) \land
   R(a)) \lor (D_C(a, b) \land T(b))`. The rule applies
   when every disjunct has an atom of the choice, at each position either
   a quantified variable or the same free variable or constant in all of
   them, and every free variable of the query. A free variable or a
   constant :math:`u` of a choice atom, at a position where another
   disjunct has a quantified variable, is made one,
   :math:`C(u) \equiv \exists f\, (C(f) \land f = u)`, :math:`f` being
   fresh; with another atom :math:`C(a)` of the choice in the disjunct,
   :math:`C(a) \land C(f) \equiv C(a) \land a = f` and
   :math:`\exists f\, (f = a \land \varphi) \equiv \varphi[a/f]` then give
   :math:`C(a) \land a = u` (``ChoiceTermsAsEqualities``, one rule per
   equivalence). The equalities, as comparisons, are the same in every
   world and belong to the deterministic rest; a union with them and a
   rest which is not deterministic is declined. It is
   tried after the separator variables, a conjunctive query being the
   union of a single disjunct.

Exclusive disjuncts
   A choice is not shattered: its tuples are exclusive, not independent,
   so its atoms with different constants keep the same relation. The
   union :math:`C(a) \lor C(b)` has then a single component, no
   separator, and a conjunctive normal form of one clause, and was
   declined; so was the marginal of a node of a Bayesian network whose
   probability tables are choices, one per row of a table, as in
   :math:`(A(t) \land B_t(v)) \lor (A(f) \land B_f(v))` for a node
   :math:`B` of parent :math:`A`, inclusion–exclusion meeting
   :math:`A(t) \lor A(f)`. Two disjuncts are *exclusive* when each has,
   as a conjunct, an atom of the same choice, the two atoms having
   different constants at a position (``are_exclusive``): they are
   different tuples of the choice, at most one of which is true (Lemma 2
   in `Correctness of the plans`_). The disjuncts are grouped into the
   connected components of the graph of their pairs that are not
   exclusive, and, with more than one group,

   .. math::

      P\Big[\bigvee_i Q_i\Big] = \sum_g P\Big[\bigvee_{i \in g} Q_i\Big]

   for every answer (``_exclusive_disjuncts_plan``): the plan is the
   ``DisjointProjection`` on the free variables of the ``Union`` of the
   plans of the groups, each tagged with a column of its number, so that
   no two rows of the union are merged. Two disjuncts may be exclusive
   through different choices: in the marginal of :math:`E` in the chain
   :math:`A \to B \to E`, the disjunct of :math:`A = t, B = t` is
   exclusive with that of :math:`A = f, B = t` through :math:`A`, and with
   that of :math:`A = t, B = f` through :math:`B_t`. The rule applies to
   the union with its quantifiers pushed into the disjuncts, when every
   disjunct has every free variable of the query, and is tried first, as
   the normal forms of a union can be much larger than it: the
   conjunctive normal form of :math:`n` disjuncts of :math:`k` atoms has
   up to :math:`k^n` clauses; when a group is not lifted, the other rules
   are tried on the union as it is.

   A union in a conjunction, as in :math:`A \land \exists x\, ((C(1)
   \land B(x) \lor C(2) \land D(x)) \land E(x))`, which the negation of a
   negated predicate leaves, is multiplied out first: the rule applies to
   the disjunctive normal form of the conjunction, here :math:`(A \land
   C(1) \land \exists x\, (B(x) \land E(x))) \lor (A \land C(2) \land
   \exists x\, (D(x) \land E(x)))`. The clauses of its conjunctive normal
   form take an atom of each disjunct, up to :math:`2^n` of them for
   :math:`n` outcomes, and inclusion–exclusion the subsets of the clauses.
   Independent conjuncts, when none is a negation, are planned apart
   instead, as in *Independent components apart*, so that their outcomes
   are not multiplied, and a false disjunct, with two different tuples of
   a choice or with a conjunct and its negation, is dropped. This is tried
   only when two atoms of a relation differ by a constant. The proof is in
   `Correctness of the plans`_.

   Two disjuncts are exclusive too when one has a conjunct
   :math:`\lnot N`, with no variable but answer ones, and conjuncts of the
   other imply :math:`N`, as in
   :math:`(A \land \lnot B) \lor (B \land \lnot A)`. :math:`N` and the
   conjuncts used as premises have no negation, and a comparison too large
   to be made (:ref:`bound-of-the-expansions`) shows no exclusivity. Such
   a union, if it is the whole query and is declined, is solved group by
   group, each group with the full head of the query, so that the columns
   match: the union of their provenance sets, under the default provenance
   solver, sums the probabilities of equal rows, and so adds those of the
   groups.

   *Bayesian networks.* Let the probability table of each node :math:`Y`
   of a network be given by one choice :math:`C_{Y, \bar c}` per value
   :math:`\bar c` of its parents, and the node by the rules
   :math:`Y(v) \leftarrow \mathrm{pa}_Y(\bar c) \land C_{Y, \bar
   c}(v)`. A query fixing the values of a set of nodes (a marginal, a
   joint, or either side of a conditional probability) unfolds into the
   union, over the assignments :math:`\sigma` of the ancestors
   :math:`\mathcal{A}` of these nodes (themselves included) that agree
   with the query, of :math:`\bigwedge_{Y \in \mathcal{A}} C_{Y,
   \sigma(\mathrm{pa}_Y)}(\sigma(Y))`. Any two of these disjuncts are
   exclusive: for :math:`\sigma \neq \tau`, let :math:`Y` be the first
   node, in a topological order, with :math:`\sigma(Y) \neq
   \tau(Y)`; its parents come before it, so :math:`\sigma(\mathrm{pa}_Y)
   = \tau(\mathrm{pa}_Y)`, and both disjuncts have an atom of the choice
   :math:`C_{Y, \sigma(\mathrm{pa}_Y)}`, with the different constants
   :math:`\sigma(Y)` and :math:`\tau(Y)`. Each group is thus a single
   disjunct, a conjunction of atoms of different choices, lifted as their
   independent join, and the plan is the chain rule of the network,
   :math:`\sum_\sigma \prod_Y P[C_{Y, \sigma(\mathrm{pa}_Y)}(\sigma(Y))]`.
   This holds for any directed acyclic graph. The plan is linear in the
   size of the union, which is exponential in the number of ancestors;
   the budget of the normal forms (``check_lifting_budget``) declines the
   larger unions. The plan of variable elimination, linear in the network
   for a tree, would need the rules of the intermediate nodes, which the
   unfolding of the query into a union removes.


Clauses of the conjunctive normal form
   The conjunctive normal form :math:`K_1 \land \dots \land K_n` of a
   union is used to remove redundant atoms, to split it into independent
   components, and for inclusion–exclusion. The clauses are lifted apart,
   each into a relation of its free variables, and then joined. A clause
   that is a disjunction with a negated atom none of whose variables a
   positive atom of the same disjunct binds, such as :math:`\exists s\,
   M(s, t) \lor \lnot L(t)`, is not safe range: its answers are not a
   finite set of values of :math:`t`, though the conjunction it comes from
   is (another clause binds :math:`t`). The conversion makes such clauses
   from safe rules when it factors out an atom they share, as in
   :math:`(M(s, t) \land C(s) \land \lnot L(t)) \lor (M(s', t) \land
   C(f) \land M(f, c))`. The normal form is then not used
   (``_clauses_are_range_restricted``): the rules that follow, the
   disjoint separator among them, apply to the union as it is, and a union
   none of them lifts is declined, which is sound. They also apply when
   the components of the normal form are not all lifted. A negation alone
   as a clause is not a disjunction, and is the difference of a
   conjunction.

Answer variables as constants
   Dalvi and Suciu lift a query for each answer, its free variables being
   constants [Dalvi2012]_. Two atoms of a tuple-independent relation with
   free variables :math:`x` and :math:`y` at the same position, such as
   :math:`\exists s\, A(x, s) \land A(y, s)`, are then different tuples
   when :math:`x \neq y`, and the same when :math:`x = y`, which the
   algorithm, keeping the variables, cannot tell
   (``different_free_variables_plan``). When the other rules decline the
   query :math:`Q`, its answers are split on the equalities among the free
   variables :math:`x_1, \dots, x_k` at that position of the atoms of the
   relation :math:`R`: one branch per partition :math:`\Pi` of them into
   blocks (``_set_partitions``). In a branch, each variable is replaced by
   the first variable of its block, its representative,
   :math:`Q[\Pi]`, and the atoms of :math:`R` with a representative there,
   but the first, are renamed into those of an alias of :math:`R` for each
   representative, :math:`\rho`. For two variables, the partitions are
   :math:`\{x\}, \{y\}` and :math:`\{x, y\}`, and the plan is

   .. math::

      \sigma_{x \neq y}\, \mathrm{lift}(Q[R'/R]) \;\cup\;
      \pi_{y := x}\, \mathrm{lift}(Q[x/y]);

   in general, with :math:`r_1, \dots, r_m` the representatives of
   :math:`\Pi`, and the projection copying each into the variables of its
   block,

   .. math::

      \bigcup_{\Pi}\, \pi_{\Pi}\, \sigma_{\bigwedge_{j < l} r_j \neq
      r_l}\, \mathrm{lift}(Q[\Pi][\rho]).

   The rule applies when, in every branch, every renamed atom is a
   different tuple from the other atoms of :math:`R`, having its
   representative where they have another
   (``are_different_tuples_when_different``). A variable at that position
   in an atom of :math:`R` that is not free, as :math:`z` in :math:`A(x, s)
   \land A(y, s) \land A(z, s)`, prevents it. The number of branches is the
   Bell number of :math:`k`, 2, 5, 15 and 52 for 2, 3, 4 and 5
   variables; more than ``[PROBABILISTIC_SOLVER] max_answer_variables_at_a_position``, 4 by default,
   variables at a position are declined, the plan of 52 branches being
   deeper than the recursion limit of the walkers.

   A single free variable :math:`x` and a single variable :math:`y` of
   the existential prefix of a conjunctive query at that position are
   split so too: :math:`y` is made free, the branches are those of
   :math:`\{x\}, \{y\}` and :math:`\{x, y\}`, and their union is
   projected on the free variables of :math:`Q`. For :math:`Q(x) = \exists
   y\, R(x, y) \land R(y, x)`, the plan is

   .. math::

      \mathrm{ind}\text{-}\pi_{x}\big(\sigma_{x \neq y}\,
      \mathrm{lift}(R(x, y) \land R'(y, x)) \;\cup\;
      \pi_{y := x}\, \mathrm{lift}(R(x, x))\big),

   :math:`1 - (1 - p(x, x)) \prod_{y \neq x} (1 - p(x, y)\, p(y, x))`.
   It applies when the events of different values of :math:`y` have
   different tuples (``_partition_plan``): :math:`y` is a separator
   variable of the branch :math:`\{x\}, \{y\}` once renamed
   (``is_separator_variable``), and every atom of :math:`Q` has :math:`y`
   at a position where the atoms of the branch :math:`\{x, y\}`, of the
   same relation, have :math:`x` (``are_different_tuples_when_different``).
   The chain :math:`\exists y, z\, R(x, y) \land R(y, z)` fails the
   latter, :math:`R(x, y)` and :math:`R(x, z)` possibly being the same
   tuple.

Comparisons of answer variables
   A comparison of free variables, a conjunct of the query such as
   :math:`l_1 < l_2`, is a selection of the answers of the rest of the
   query, which is lifted without it.

Separator determined by a functional dependency
   A deterministic atom :math:`F(x, y)` whose relation is a function of
   :math:`x`, :math:`y` being the same for all the tuples with the same
   :math:`x`, determines :math:`y` from :math:`x`: in a conjunctive query,
   an atom :math:`R(x)` of a tuple-independent relation is then counted as
   having :math:`y` when looking for a separator variable
   (``_determined_variables``). In

   .. math::

      \exists p\, \exists s\, \mathit{reliable\_peak}(p) \land
      \mathit{peak\_study}(p, s) \land \mathit{term\_in\_study}(t, s),

   each peak being reported by one study, :math:`s` separates the query,
   which is otherwise the #P-hard query :math:`H_0` with a deterministic
   middle relation. Olteanu, Huang and Koch lift such queries, without
   self-joins, under functional dependencies [Olteanu2009b]_. The
   dependency is checked on the data of the relation, a deterministic
   subquery being computed for it; it is followed
   through several deterministic atoms, and from several columns. An atom
   of a choice keeps its variables, its tuples being exclusive for all the
   values of :math:`y`. The variables are determined by the atoms which
   are not negated and are conjuncts of every clause, of the disjunctive
   normal form of the union, with the relation of the atom; in

   .. math::

      \exists y\, \exists x\, (R(x) \land G(x, y) \land T(y)) \lor
      (R(x) \land G(x, y) \land U(y)),

   :math:`G` determines :math:`y` from :math:`x` in both clauses with
   :math:`R`, and :math:`y` separates the query, whereas an :math:`H(x, y)`
   instead of :math:`G(x, y)` in the second clause leaves :math:`R(x)`
   without :math:`y`. The separator variables of every probabilistic atom,
   if any, are separated before the others, which they determine in the
   subqueries.

Unions of plans with the same columns
   A union of plans, of the disjuncts of a deterministic formula or of the
   connected components of a disjunctive normal form, is only planned when
   every disjunct has all the free variables of the union: the plans are
   relations of their free variables, and :math:`A(s, r) \lor M(s)` holds
   for every :math:`r` when :math:`M(s)` does, which a union of the
   relations of :math:`(s, r)` and of :math:`(s)` cannot give. Such a
   disjunction comes from the conjunctive normal form of a safe union of
   rules, as :math:`(R(r) \land C(s) \land A(s, r)) \lor (R(r) \land C(s)
   \land M(s))`, factoring :math:`R(r)` out of it
   (``_union_has_the_same_columns``). It is declined, which is sound: the
   other rules apply to the formula, or another solver does.


Negations and comparisons sharing relations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~neurolang.probabilistic.dalvi_suciu_lift.lift_with_dependent_negations`
extends the algorithm to conjunctions :math:`A \land \lnot N` in which the
negated conjunct :math:`N` shares probabilistic relations with :math:`A`,
and to existential conjuncts with comparisons such as :math:`t \neq x`.
Such conjunctions fall outside unions of conjunctive queries, so the
completeness result above does not apply to them.
The rules below are tried in turn when the relations shared are
tuple-independent; a conjunction sharing a probabilistic choice, which
the rewriting of the choices in negations (see `Preparing the query`_)
leaves, is declined. Every rule checks each query it lifts, and the lifted plans are
sound (see `Correctness of the plans`_), but the rules are not known to be
complete: some liftable conjunctions of this kind may still be declined
and left to weighted model counting.

Comparisons in an existential conjunct
   For :math:`A \land \exists t\,(\psi(t) \land C)`, or its negation, where
   :math:`C` is a conjunction of comparisons between :math:`t`, the free
   variables and constants, e.g.
   :math:`P(x, y) \land \lnot\exists w\,(P(w, y) \land w \neq x)`. Following
   Olteanu and Huang [Olteanu2009]_, with :math:`L` the plan of :math:`A`,
   the event :math:`E = \exists t\,(\psi(t) \land C)` is computed as

   .. math::

      E = \text{ind-}\pi\;\sigma_C\big(\mathrm{lift}(\psi(t)) \bowtie
      \mathrm{support}(L)\big)

   and the plan is :math:`L \bowtie E`, or :math:`\mathrm{Difference}(L, E)`
   when negated. It applies when :math:`t` is a separator variable of
   :math:`\psi`, and when each probabilistic atom of :math:`\psi(t)` has
   :math:`t` in a position where the atoms of the same relation in
   :math:`A` have a term that :math:`C` makes different from :math:`t`, so
   that :math:`E` and :math:`A` concern different tuples. A positive
   conjunct can have free variables that :math:`A` has not, if they are
   in the atoms of :math:`\psi` (``_split_comparison_conjunct``), as
   :math:`y` in :math:`C(f) \land \exists x\, (S(x, y) \land x \neq f)`:
   :math:`E` is then projected on them too, and joined with :math:`L`.
   Comparisons that are conjuncts of the query select the plan of the
   rest, which must have their variables
   (``_lift_with_dependent_negations``): a comparison with a variable
   that only another conjunct of an enclosing conjunction has, as
   :math:`x \neq f` in the separator projection of :math:`\exists x\,
   (S(x, y) \land x \neq f)`, is left to the comparison rule.

Free-variable shattering
   For :math:`A \land \lnot\exists t\,\psi(t)` where the shared atoms have a
   free variable :math:`x` of :math:`A` in the position of :math:`t`, such
   as :math:`R(x) \land \lnot\exists t\,(R(t) \land S(x, t))`. Splitting the
   existential on :math:`t = x` and :math:`t \neq x`, as shattering does
   [Dalvi2012]_,

   .. math::

      \exists t\,\psi(t) \equiv \psi(x) \lor \exists t\,(t \neq x \land
      \psi(t)),

   gives the plan, with :math:`L = \mathrm{lift}(A \land \lnot\psi(x))`,

   .. math::

      \mathrm{Difference}\Big(L,\ \text{ind-}\pi\;\sigma_{t \neq x}
      \big(\mathrm{lift}(\psi(t)) \bowtie \mathrm{support}(L)\big)\Big).

   It applies when :math:`t` is a separator variable of :math:`\psi`, and
   when, for :math:`t \neq x`, each probabilistic atom of :math:`\psi(t)` is
   a different tuple from the atoms of the same relation in :math:`A` and
   :math:`\psi(x)`, the second part being then independent of :math:`L`.

Negation by subtraction
   For any :math:`A \land \lnot N`, as :math:`A \land N` implies :math:`A`,

   .. math::

      P[A \land \lnot N] = P[A] - P[A \land N],

   computed with ``Subtraction`` when both :math:`A` and :math:`A \land N`
   are liftable.

Existential shattering
   For a positive existential conjunct :math:`A \land \exists t\,\psi(t)`
   sharing relations with :math:`A`, which the Dalvi–Suciu algorithm declines,

   .. math::

      P[A \land \exists t\,\psi(t)] = P[A] - P[A \land \lnot\exists t\,
      \psi(t)],

   the latter being planned by free-variable shattering.

Projection on a variable
   When the rules above decline :math:`\exists X\, \varphi`, it is planned
   by projecting the plan of :math:`\varphi`, lifted with all the rules of
   this page, on variables of :math:`X` made free
   (:func:`~neurolang.probabilistic.dalvi_suciu_lift.projection_plan`).
   The quantifiers of the conjuncts of the query are first gathered,
   :math:`A \land \exists X\, \psi \equiv \exists X\, (A \land \psi)`
   (``FactorQuantifiersMixin`` of :mod:`neurolang.logic.transformations`),
   which holds as the query is standardised apart: a closed conjunct, such as an
   atom added by magic sets, does not prevent the projection. They are
   gathered at any depth of conjunctions, as the existential of a
   rewritten negated choice in :math:`\exists x\, (R(x) \land \exists f\,
   (C(f) \land f \neq x))` (``_existential_variables_and_body``), and the
   quantifiers of the variables not made free are pushed down again in
   the body to lift (``PushQuantifiersDown``, in ``_projected_plan``):
   :math:`\exists x\, (R(x) \land x \neq f) \land C(f)`. The
   projection is

   * *disjointly*, when a conjunct of :math:`\varphi` is an atom
     :math:`C(\bar u)` of a probabilistic choice :math:`C` with variables
     :math:`X'` of :math:`X`, and :math:`C` occurs nowhere else:

     .. math::

        P[\exists X\, (C(\bar u) \land \varphi')] =
        \sum_a P[(C(\bar u) \land \exists (X - X')\, \varphi')[a/X']];

   * *exclusively*, when :math:`\varphi` has the conjuncts :math:`R(\bar u)`,
     whose only variable of :math:`X` is :math:`v`, and
     :math:`\lnot\exists w\, (R(\bar u[w/v]) \land w \neq v)`, or with
     :math:`w < v` or :math:`w > v`: the
     values of :math:`v` for which :math:`\varphi` holds are unique, and

     .. math::

        P[\exists X\, \varphi] = \sum_a P[(\exists (X - \{v\})\,
        \varphi)[a/v]];

   * *independently*, when the conjuncts :math:`\psi` of :math:`\varphi`
     with variables of :math:`X` share no probabilistic relation with the
     others, :math:`A`, and a variable :math:`v` of :math:`X` is in all the
     probabilistic atoms of :math:`\psi`, within its negations and
     existentials too, at a common position for any two atoms of a
     relation:

     .. math::

        P[\exists X\, (A \land \psi)] = P[A]\, \Big(1 - \prod_a \big(1 -
        P[(\exists (X - \{v\})\, \psi)[a/v]]\big)\Big).

   An order comparison between atoms, as in
   :math:`\exists x\, \exists y\, (R(x) \land T(y) \land x < y)`, is
   projected exclusively on the least value of :math:`x` for which
   :math:`R(x)` holds (``_extremum_conjunct``). In general, a side of the
   comparisons can be a subquery: let :math:`K` be the conjuncts of
   :math:`\varphi` with :math:`v` but its comparisons, and those connected
   to them by the other variables :math:`Y` of :math:`X` in :math:`K`.
   When no comparison with :math:`v` has a variable of :math:`Y`, and
   :math:`v` is the lesser side of every comparison with it,
   :math:`v < t` or :math:`v \leq t`, :math:`t` being a term without
   :math:`v`, as :math:`x + 1`,

   .. math::

      \exists X\, \varphi \equiv \exists X\, \big(\varphi \land
      \lnot\exists w\, \exists Y'\, (K[w/v, Y'/Y] \land w < v)\big),

   and the same with :math:`w > v`, the greatest value, when it is the
   greater side of every comparison. This holds for any :math:`K`; to
   choose a variable whose rewritten query lifts, :math:`v` is only taken
   when :math:`K` is an atom :math:`R(\bar u)` whose only variable of
   :math:`X` is :math:`v`, or when :math:`v` separates :math:`\exists Y\,
   K`, its events for different values of :math:`v` having different
   tuples (``separates``): in
   :math:`R(x) \land S(x, y) \land T(z) \land y < z`, :math:`y` is not
   taken, :math:`R(x)` being in :math:`K` for every value of :math:`y`,
   and the projection is on the greatest :math:`z` of :math:`T(z)`; in
   :math:`S(x, y) \land V(z, w) \land y < w` it is on the greatest
   :math:`w` of :math:`\exists z\, V(z, w)`; in
   :math:`R(x) \land T(y) \land \lnot U(y) \land x < y` on the least
   :math:`x`, or on the greatest :math:`y` of
   :math:`T(y) \land \lnot U(y)`. The comparison rule then lifts the
   query with :math:`v` free, and, for tuple-independent :math:`R` and
   :math:`T`,

   .. math::

      P[\exists x\, \exists y\, (R(x) \land T(y) \land x < y)] =
      \sum_a p_R(a) \prod_{b < a} \big(1 - p_R(b)\big)
      \Big(1 - \prod_{c > a} \big(1 - p_T(c)\big)\Big).

   Olteanu and Huang [Olteanu2009]_ prove tractable a class of
   conjunctive queries without self-joins with inequalities, which
   includes this one, and compute them in one scan of the relations
   sorted on the values compared, with running products; the plan here
   computes the products :math:`\prod_{b < a}` with a join on
   :math:`b < a` instead, in quadratic time, with the existing operators.
   The answer variables can be in :math:`R(\bar u)`, e.g.
   :math:`\exists x\, \exists y\, (V(s, x) \land T(y) \land x < y)`.
   A chain such as
   :math:`R(x) \land T(y) \land U(z) \land x < y \land y < z` is lifted
   by applying the rule twice: the projection on the least :math:`x`
   leaves :math:`\exists y\, \exists z\, (T(y) \land U(z) \land y < z)`
   in its body, a query of the same form, whose quantifiers the
   projection plan pushes back down (``PQD``). Pushing an existential
   :math:`\exists y` down keeps with a negation of :math:`y` the conjuncts
   sharing a variable with it, so that the negation stays range
   restricted, but not those sharing a variable with another negation
   only, such as the conjunct added for the least :math:`x` in
   :math:`R(x) \land T(y) \land \lnot U(y) \land x < y`
   (``PushExistentialsDownConjunctionsMixin``):
   :math:`\exists y\, (A \land B) \equiv A \land \exists y\, B` when
   :math:`y` is not free in :math:`A`.

   *Comparisons as relations.* The comparison of :math:`v` projected with
   a quantified variable :math:`t` may be the only conjunct binding
   :math:`v` in a subquery: in
   :math:`T(z) \land \exists x\, (R(x) \land \exists y\, (S(x, y) \land y
   < z))`, :math:`y` is no separator, and the plan of the subquery would
   select on a column :math:`z` it does not have. When the projected
   query does not lift, each such comparison :math:`t \lhd v` is replaced
   by a deterministic atom :math:`L(t, v)`, of the values of :math:`t` and
   :math:`v` in the tuples of conjunct atoms :math:`A(t)` and
   :math:`B(v)` which satisfy it (``_comparisons_as_relations``, the
   relations of the atoms replaced by their tuples, as for the disjoint
   separator):

   .. math::

      A(t) \land B(v) \land t \lhd v \equiv
      A(t) \land B(v) \land L(t, v).

   The subquery is then lifted with :math:`v` free, here
   :math:`\exists x\, R(x) \land \exists y\, (S(x, y) \land L(y, z))`
   with the separators :math:`x` then :math:`y`, deterministic atoms not
   counting, so that

   .. math::

      P[\exists x\, \exists y\, \exists z\, (R(x) \land S(x, y) \land T(z)
      \land y < z)] = \sum_m p_T(m) \prod_{c > m} \big(1 - p_T(c)\big)\,
      P[\exists x\, R(x) \land \exists y\, (S(x, y) \land y < m)].

   Like the projection on the least value, :math:`L` has the pairs of the
   relations in order, in quadratic time. Declined remain, for instance,
   two comparisons between the variables of two subqueries,
   :math:`S(x, y) \land V(z, w) \land y < w \land x < z`, subqueries
   independent for no value of the variable compared on either side,
   :math:`R(x) \land S(x, y) \land V(z, w) \land U(z) \land y < w`, and a
   comparison with a constant shattered into the relation of the atom
   binding :math:`t`, whose tuples are not known as a set, and a
   comparison kept within an existential with a negation sharing its
   variable, :math:`S(x, y) \land \lnot W(x, y) \land T(z) \land y < z`.

   *At least k.* Let :math:`\psi(x, Y)` be a conjunction of atoms and
   comparisons whose quantified variables are :math:`x` and variables
   :math:`Y` of its own, with :math:`x` a separator of :math:`\exists x\,
   \exists Y\, \psi` (the projection on :math:`x` that
   ``_separator_projection_plan`` plans), and :math:`A` the closed
   conjuncts that share no relation with :math:`\psi`.
   The query :math:`Q_k` with :math:`k` copies :math:`\psi(x_i, Y_i)`, the
   same conjuncts up to the renaming of :math:`x` and :math:`Y`
   (``_copies_by_quantified_variable``: the copies are the components of
   the quantified variables connected by the conjuncts, matched by the
   permutations of at most ``max_copy_variables`` variables
   :math:`Y`, see below),
   :math:`A`, and one
   strict comparison of each pair :math:`x_i, x_j`, :math:`\neq`,
   :math:`<` or :math:`>`, satisfied by some order of :math:`x_1, \dots,
   x_k`, holds when :math:`\exists Y\, \psi(a, Y)` holds for at least
   :math:`k` values :math:`a` of :math:`x`: it is the aggregation-free
   rewriting of ``HAVING COUNT(*) >= k`` [Re2009]_ (for :math:`k = 2`,
   :math:`R(\bar u) \land R(\bar u[y/x]) \land x \neq y`, at least two
   tuples). Writing :math:`p_a = P[\exists Y\, \psi(a, Y)]`, the
   probability is :math:`P[A]` times the Poisson-binomial tail

   .. math::

      P[Q_k] = P[A]\; T_{n,k}, \quad
      T_{i,j} = (1 - p_i)\, T_{i-1,j} + p_i\, T_{i-1,j-1}, \quad
      T_{i,0} = 1, \; T_{0,j} = 0 \; (j > 0),

   computed by ``ThresholdProjection`` in :math:`O(nk)` time for the
   :math:`n` values :math:`a` of the plan of :math:`\exists Y\,
   \psi(x, Y)` with :math:`x` free (``_at_least_plan``), grouped by the
   free variables, the join with the plan of :math:`A` being that of the
   separator projection, with only :math:`x` as a candidate separator
   (a variable of :math:`Y` may separate :math:`\psi` too, as :math:`y` of
   :math:`R(x, y)`, and is not the one counted). It replaces a recursion on
   :math:`k` of :math:`O(n^k)` time, which limited :math:`k` to 4. For
   instance, at least three studies mentioning a term,

   .. math::

      \exists s_1\, \exists s_2\, \exists s_3\, (\mathrm{mentions}(s_1,
      t) \land \mathrm{mentions}(s_2, t) \land \mathrm{mentions}(s_3, t)
      \land s_1 \neq s_2 \land s_2 \neq s_3 \land s_1 \neq s_3),

   is lifted for each term :math:`t`, and so is at least five, or at
   least a hundred, in time linear in the number of studies; so are
   :math:`\mathrm{mentions}(s, t) \land D(t, s)` with :math:`D`
   deterministic, :math:`\mathrm{mentions}(s, \text{`pain'})`, whose
   constant shattering makes a variable of :math:`Y`, and
   :math:`\exists y\, S(x, y)`. The query is declined, and left to the
   other solvers, when :math:`x` is not a separator, as in :math:`R(x)
   \land S(x, y) \land T(y)`, where the events of two values share
   :math:`T`; when the copies differ; and without a comparison of each
   pair, as in :math:`x_1 \neq x_2 \land x_2 \neq x_3`, satisfied by
   :math:`x_1 = x_3`, or with comparisons no order satisfies, as in
   :math:`x_1 < x_2 < x_3 < x_1`. The query language writes it
   ``PROB[COUNT(x; a(x)) >= k] = p`` (:doc:`tutorial_datalog`, 5.2.1),
   and the other comparisons of the count as the complements :math:`1 -
   P[Q_k]`, :math:`P[Q_k] - P[Q_{k+1}]`, of at least :math:`k` and
   :math:`k + 1`.

   Copies are compared as follows. A variable of :math:`Y` that occurs
   once in a copy is told apart by its place: it is replaced by the same
   placeholder in every copy, and copies which are then equal are equal up
   to the renaming of those variables, which are distinct. The other
   variables of :math:`Y` are matched by their permutations, at most
   ``max_copy_variables`` of them. So a relation with many columns, of
   which each copy only names the one counted, as ``w(x, _, _, _, _, _)``,
   is counted whatever its number of columns.

   *Conditions of their own.* Conjuncts connected by quantified variables
   to none of the :math:`x_i`, as :math:`\exists t\, B(t)` in
   ``COUNT(x; R(x), B(t)) >= k``, are repeated by every copy, each with
   variables of its own. Those which are the same up to the renaming of
   their variables are kept once and are part of :math:`A`, as
   :math:`\exists t_1 B(t_1) \land \dots \land \exists t_k B(t_k) \equiv
   \exists t\, B(t)`, the conjunction being idempotent. :math:`A` must, as
   above, share no probabilistic relation with :math:`\psi`, once the
   constants are shattered.

   *Copies with a disjunction.* Where each copy has a disjunction, as
   :math:`\psi(x) = R(x) \land (S(x, \text{`a'}) \lor S(x, \text{`b'}))`, the
   disjunctive normal form of the :math:`k` copies has :math:`2^k`
   conjunctions, and is not built: before it, one copy is normalised,
   shattered and lifted with :math:`x` free, and ``ThresholdProjection``
   is applied to its plan (``counted_disjunction_plan``). It needs
   :math:`x` to be a separator of :math:`\psi` and no :math:`A`; otherwise,
   or when the copy is not lifted, the rules above are tried on the query
   as before. So is counted a predicate with two rules or with ``|`` in a
   rule body; a ``|`` written inline in the counted event is not covered.

   *At least k or a filtered value.* In a disjunction, the query
   :math:`Q_k` above with a disjunct
   :math:`A = \exists x\, (R(\bar u) \land \varphi(x))`, :math:`\varphi` a
   conjunction of deterministic atoms whose only variable is :math:`x`,
   is rewritten before shattering (``AtLeastOutsideAFilter``):

   .. math::

      A \lor Q_k \equiv A \lor Q_k[R'/R], \qquad
      R'(x, \bar v) := R(\bar u) \land \lnot\varphi(x),

   :math:`\bar v` being the free variables of :math:`R(\bar u)`.
   :math:`R'` is a fresh tuple-independent relation, the tuples of
   :math:`R` with the constants of :math:`\bar u` and a value of :math:`x`
   outside :math:`\varphi`, with their probabilities, defined by a
   relational algebra expression marked with ``Materialise``, as the
   deterministic negations are. :math:`A` and :math:`Q_k[R'/R]` then have
   no probabilistic relation in common, and

   .. math::

      P[A \lor Q_k] = 1 - (1 - P[A])\,(1 - P[Q_k[R'/R]]),

   the independent union of the plan of :math:`A` and of that of
   ``_at_least_plan`` on :math:`R'`, the shape it lifts, its constants
   being in :math:`R'`. The independent disjunction of
   ``dalvi_suciu_lift`` lifts its components with ``dalvi_suciu_lift``,
   which does not try ``_at_least_plan``;
   ``_independent_disjunction_plan``, tried before the conjunctive normal
   form and after the projections, lifts each component with every rule, a
   component that is a negation being declined as there; the comparisons
   of a disjunct within its existentials pass the check of the builtins,
   as those of an existential conjunct do. The rewrite applies
   when :math:`R` is a tuple-independent relation known as a set, the
   atom of :math:`A` is that of :math:`Q_k` with :math:`x` renamed, and
   :math:`R` is in no other atom of the query, which :math:`R'` would make
   look independent of it. Without :math:`\varphi`, :math:`Q_k` implies
   :math:`A` and is removed. For instance, evidence for a gene and a
   disease in a brain dataset, or in at least two datasets,

   .. code-block:: prolog

      brain_ev() :- test_evidence(d, 'G', 'D'), dataset_organ(d, 'brain')
      two_ev() :- test_evidence(d1, 'G', 'D'), test_evidence(d2, 'G', 'D'),
          (d1 != d2)
      q() :- brain_ev()
      q() :- two_ev()

   is the independent union of the brain datasets and of at least two of
   the other datasets. Not covered: a filter with another variable, as
   :math:`M(x, z)` with :math:`z` free or quantified, or with a negation,
   a disjunct :math:`A` with conjuncts on other probabilistic relations,
   several filtered disjuncts, a probabilistic choice :math:`R`, and a
   third atom of :math:`R`, such as a disjunct
   :math:`R(\text{blood1}, G, D)`. :math:`Q_k` alone with constants,
   ``two_ev`` above, is still declined: shattering replaces each
   constant by a quantified variable of the copies.

   .. _shared-rows:

   *Events sharing rows.* The probability that all, or at least
   :math:`k`, of the genes :math:`g_1, \dots, g_n` have evidence in a
   reliable dataset, a gene's evidence being
   :math:`E_i = \exists d\, (\mathrm{dr}(d) \land \mathrm{te}(d, g_i))`:
   the events :math:`E_i` depend on each other, but only by the rows of
   :math:`\mathrm{dr}`. In general, let the events be

   .. math::

      E_i = \exists z\, (C(z) \land \theta_i(z)), \qquad i = 1, \dots, n,

   where the variables quantified in :math:`C` and in :math:`\theta_i` are
   left out, :math:`z` separates the union of the :math:`E_i`, and no two
   of :math:`C, \theta_1, \dots, \theta_n` have a probabilistic relation
   in common. Let :math:`c_a = P[C(a)]` and
   :math:`p_{i,a} = P[\theta_i(a)]`, given by the plans of :math:`C` and
   :math:`\theta_i` with :math:`z` free, each lifted with every rule. With
   the values :math:`a_1, \dots, a_m` of :math:`z` taken in turn, let
   :math:`F_j(T)` be the probability that exactly the events of
   :math:`T \subseteq \{1, \dots, n\}` hold thanks to one of the
   :math:`j` first values:

   .. math::

      F_0(\emptyset) = 1, \qquad
      F_j(T) = (1 - c_{a_j})\, F_{j-1}(T) + c_{a_j}
      \sum_{U \subseteq T} F_{j-1}(U)
      \prod_{i \in T \setminus U} p_{i,a_j}
      \prod_{i \notin T} (1 - p_{i,a_j}),

   and the probability that at least :math:`k` events hold is
   :math:`\sum_{|T| \geq k} F_m(T)`, that all do :math:`F_m(\{1, \dots,
   n\})`. ``SharedRowsProjection`` computes the sum on :math:`U` an event at
   a time, so in :math:`O(2^n)` time for each of the at most :math:`nm`
   rows of the plans, for each value of the free variables. Every term is
   nonnegative: unlike those of inclusion–exclusion, none cancels another.
   Let :math:`F_A` be the same distribution for the values of a part
   :math:`A` of those of :math:`z`. As :math:`z` separates the events, those
   that hold thanks to disjoint parts :math:`A` and :math:`B` are
   independent, and an event holds if it does thanks to one of them:

   .. math::

      F_{A \cup B}(T) = \sum_{U \cup V = T} F_A(U)\, F_B(V),

   whose terms are nonnegative too. Taking an event at a time, :math:`3^n`
   products give all the :math:`F_{A \cup B}(T)`: either neither part makes
   the event hold, or :math:`A` does, whatever :math:`B`, or :math:`B`
   only. When :math:`n`, counting the events of all the answers, is at most
   ``[PROBABILISTIC_SOLVER] max_events_merged_by_pairs``, and the answers
   have :math:`3^n` rows of :math:`C` or more in all, those of every answer
   are so merged by pairs, in :math:`\lceil\log_2 m\rceil` rounds of
   operations on arrays.
   Two rules use it:

   * ``conjunction_sharing_rows_plan``, for a conjunction of :math:`n`
     clauses with the same free variables, each a conjunction of atoms:
     :math:`k = n`. :math:`C` is the atoms that all the clauses have once
     their variables are unified. It has :math:`n + 1` subqueries to lift,
     inclusion–exclusion :math:`2^n - 1`: it is tried first, and
     inclusion–exclusion when it declines;
   * ``at_least_sharing_rows_plan``, tried after ``_at_least_plan``, for the
     same query :math:`Q_k` of the copies :math:`\psi(x_i, Y_i)`, without
     other conjuncts, when a variable :math:`z` of :math:`Y` separates
     :math:`\exists x\, \exists Y\, \psi` and :math:`x` does not. The events
     are those of the values of :math:`x`, :math:`\theta(x, z)` the atoms
     connected to :math:`x` by the variables but :math:`z` and :math:`C` the
     others, and :math:`x` separates :math:`\exists x\, \theta(x, z)`.
     It declines a :math:`\psi` with a negation or a disjunction:

     .. code-block:: prolog

        ev(g) :- te(d, g), dr(d).
        ans(p) :- PROB[COUNT(g; chosen(g), ev(g)) >= 8] = p.

   The cost is exponential in the number :math:`n` of events, which the
   first rule reads in the query, and which the second bounds by the number
   of values of :math:`x` in a deterministic atom of :math:`\theta`, here
   ``chosen(g)``. A query of more than ``[PROBABILISTIC_SOLVER]
   max_events_sharing_rows`` events, 16 by default, is left to the other
   rules, and so is one without such an atom, one whose events share
   different rows, as :math:`\exists d\, (\mathrm{dr}(d) \land
   \mathrm{te}(d, g_1))` with :math:`\exists d\, (\mathrm{dr}(d) \land
   \mathrm{te}(d, g_2) \land \mathrm{qr}(d))`, a clause that is a union or
   has a negation, and :math:`R(x) \land S(x, y) \land T(y)`, where neither
   variable separates the query.

   For instance, the segregation of a term on the selected study,

   .. math::

      \exists s\, \mathrm{mentions}(s, t) \land \mathrm{selected}(s) \land
      \lnot\exists s_2\, (\mathrm{mentions}(s_2, t) \land s_2 \neq s),

   is the disjoint projection on :math:`s` of a query that the comparison
   rule lifts once :math:`s` is free; with :math:`t` projected too, an
   independent projection on :math:`t` follows. Without the choice,
   :math:`\exists s\, \mathrm{seg}(t, s)`, the probability that exactly one
   study mentions :math:`t`, is the exclusive projection on :math:`s`, and
   :math:`\exists t\, \mathrm{seg}(t, s)` the independent projection on
   :math:`t`. A body that is a union, of which the choice is not a conjunct
   of every disjunct, block-independent disjoint relations other than
   choices, and an exclusive projection whose atoms have a constant, which
   shattering replaces by a quantified variable, are not covered. When the
   query uses two kinds of quantifiers or is not unate, as the
   segregation is, and a projection applies, the global checks are
   skipped, and applied to each query lifted.

Correctness of the plans
------------------------

A rule is *liftable* when its plan computes the exact probability of the
query (soundness) in time polynomial in the size of the data, the query
being fixed (data complexity). This section proves both for the rules of
this page which are not covered by a cited theorem. Completeness, that
every tractable query is lifted, is not claimed for them.

The probabilistic model
   A tuple-independent relation has a Boolean random variable per tuple,
   these variables being independent. A probabilistic choice has one
   random variable whose value is the single tuple of the relation which
   is true: its probabilities sum to one, which
   :func:`~neurolang.probabilistic.expression_processing.check_probabilistic_choice_set_probabilities_sum_to_one`
   checks when the choice is added to the program. The variables of
   different relations are independent, and a possible world is a value
   for all of them. Deterministic relations are the same in every world.
   A formula over these alone is translated to relational algebra, and its
   answers have probability 1. A negation alone, :math:`\neg\varphi` without
   free variables, is the difference of the certain answer, the empty tuple,
   and the plan of :math:`\varphi`; one with free variables is not safe, and
   is declined.

   For a formula :math:`\varphi` and a tuple :math:`\theta` of values for
   its free variables, the answer variables being constants, the event
   :math:`\varphi\theta` is the set of worlds in which it holds. Its
   *tuples* are the tuples :math:`R(\bar a)` of the atoms of
   :math:`\varphi\theta` for the values of its quantified variables that
   satisfy the comparisons and the deterministic atoms conjoined with them:
   the other values make these conjunctions false in every world, so the
   event is determined by the random variables of its tuples alone. For
   instance, :math:`\exists t\, (t \neq x \land R(t))` has the tuples
   :math:`R(a)` with :math:`a \neq x\theta`, and not :math:`R(x\theta)`.

   Two distinct answer variables can take the same value in an answer:
   for :math:`x\theta = y\theta`, the atoms :math:`R(x)` and :math:`R(y)`
   are the same tuple. No rule shatters on the equality of two answer
   variables but the rule "answer variables as constants" of `Extensions
   of the Dalvi–Suciu algorithm`_, for two variables: the rules whose
   proofs reason on the term at a position of an atom
   (``are_different_tuples_when_different``, ``separates``,
   ``find_separator_variables``) require the same variable at that
   position in the atoms they compare, and do not take two different free
   variables to be different values.

   A plan computes, for every :math:`\theta` in its support,
   :math:`P[\varphi\theta]`, and :math:`P[\varphi\theta] = 0` outside it.
   All the implemented rules use this convention: an answer that is not
   in the plan of a formula has probability 0. A universal projection,
   :math:`\prod_a P[\varphi(a)]`, ranges over all the values :math:`a`:
   outside the support of the plan of :math:`\varphi`, the plan gives
   :math:`P[\varphi(a)] = 0`, which would make the product 0, while the
   projection needs :math:`P[\varphi(a)] = 1` there. It cannot be added to
   the rules without changing this convention.

   The rules identify the variables by their names, so the quantified
   variables are first renamed to fresh ones
   (:func:`~neurolang.logic.transformations.standardise_apart`, applied by
   :func:`~neurolang.probabilistic.dalvi_suciu_lift.solve_succ_query`): no
   substitution is captured and no atom has a variable on which it does
   not depend.

Lemma 1 (independence)
   If no two events of a family :math:`E_1, \dots, E_n` have a tuple of a
   tuple-independent relation in common, nor both have tuples of the same
   probabilistic choice, the events are mutually independent: they are
   determined by pairwise disjoint sets of independent random variables.
   Formulas without a common probabilistic relation satisfy this.

Lemma 2 (exclusivity)
   If :math:`E_1` implies that the tuple :math:`C(\bar a)` of a
   probabilistic choice :math:`C` is true, and :math:`E_2` that the tuple
   :math:`C(\bar b)` is, with :math:`\bar a \neq \bar b`, then
   :math:`E_1 \land E_2` is impossible, as a single tuple of :math:`C` is
   true.

Polynomial time
   Each operation of the plans (`Operations of the lifted plans`_) is
   computed in time polynomial in the size of its inputs: joins,
   selections, left joins for ``Difference`` and ``Subtraction``, and
   grouped products or sums for the projections. A plan is built from the
   query alone, so its size does not depend on the data, and it is
   computed in polynomial time if the construction terminates. The size of
   the plan can be exponential in the size of the query: inclusion–exclusion
   enumerates the :math:`2^n - 1` non-empty subsets of the :math:`n`
   clauses (``powerset``), and ranking the weak orders of the ranked
   variables (``_weak_orders``), of which there are at most
   ``[PROBABILISTIC_SOLVER] max_ranked_variables``, two by default.

   The rules of `Negations and comparisons sharing relations`_ call each
   other through the queries they lift. Each call is on a query that is
   smaller for the lexicographic order on (number of quantifiers, number
   of negations, size): negation by subtraction lifts :math:`A`, a part of
   :math:`A \land \lnot N`, and :math:`A \land N`, which has one negation
   less; free-variable shattering lifts :math:`A \land \lnot\psi(x)` and
   :math:`\psi(t)`, with one quantifier less than
   :math:`A \land \lnot\exists t\, \psi(t)`; existential shattering lifts
   :math:`A` and the queries of free-variable shattering; the comparison
   rule lifts :math:`A` and :math:`\psi(t)`, parts of the query; the
   projections lift a body with at least one quantifier less, and a part
   of the query. The Dalvi–Suciu rules, whose recursion terminates
   [Dalvi2012]_, do not call
   the rules of this section; the disjoint separator, added to them,
   lifts a union with the variables of the choice no longer quantified,
   one quantifier less, or nothing when the rest is deterministic; the
   exclusive disjuncts lift unions of fewer of the disjuncts. The
   order being well founded, the
   construction terminates.

Constants of the query
   The query :math:`R(\bar a)` of a rule :math:`R(\bar x) \leftarrow
   \varphi` holds in a world exactly when :math:`\varphi\sigma` does,
   :math:`\sigma` the most general unifier of :math:`R(\bar x)` and
   :math:`R(\bar a)`, the rule's other variables being existential: the
   selection :math:`\bar x = \bar a` applied to the answers of the rule is
   the body with :math:`\bar a` for :math:`\bar x`, an equivalence for a
   conjunctive rule, and for each rule of a union. A comparison of
   constants has the same truth value in every world: a true conjunct is
   removed, :math:`\top \land \psi \equiv \psi`, and a false one makes
   the conjunction false in every world, :math:`\bot \land \psi \equiv
   \bot`, the probability 0 of an answer that is not given; so are the
   truth values written in the body, which have the same value in every
   world. Swapping
   :math:`\exists x` through the chain
   :math:`\exists y_1 \dots \exists y_k\, \psi` gives
   :math:`\exists y_1 \dots \exists y_k \exists x\, \psi`, an
   equivalence. The chain is left unchanged by the walk, and so is each
   of its subchains, which the walk of the chain walks first. When the walk
   leaves :math:`\exists x\, \psi` unchanged, it leaves the swapped
   :math:`\exists x\, \exists y_2 \dots \exists y_k\, \psi` unchanged,
   by induction on :math:`k`: its body is an unchanged subchain, and its
   own swap is that of :math:`\exists x` through a shorter one. Skipping
   the swap then gives the same formula.

Absorption in negations
   In every world, for every :math:`\theta`: if :math:`A\theta` holds,
   :math:`\lnot(A \land B)\theta` and :math:`\lnot B\theta` agree;
   otherwise both sides of :math:`A \land \lnot(A \land B) \equiv A \land
   \lnot B` are false. When :math:`y` is not free in :math:`A`,
   :math:`\exists y\, (A \land B) \equiv A \land \exists y\, B`, which gives
   the rule through existentials. A conjunct is removed from a negation
   only if it is one of the conjuncts asserted outside it and no variable
   quantified between the negation and it is free in it
   (``_without_asserted_conjuncts``), so that its variables are the same
   inside and outside. A negation whose conjuncts would all be removed is
   left unchanged. The rewriting is done once, before lifting.

Contradicting disjuncts
   A disjunct :math:`\exists \bar y\,(C \land \lnot A)` is false in
   every world and for every :math:`\theta` where :math:`A\theta` holds,
   provided no variable of :math:`\bar y` is free in :math:`A`, so that
   :math:`A` has the same variables inside the disjunct and outside it
   (``is_contradiction``). If :math:`A` is a conjunct of the disjunct,
   the disjunct is false in every world. If :math:`A` is asserted by the
   conjunction :math:`A \land (B \lor D)`, then where :math:`A\theta`
   holds :math:`(B \lor D)\theta \equiv B\theta`, and where it does not
   both sides are false. Removing a false disjunct preserves the
   probability of every answer. A disjunction left with a single disjunct
   is replaced by it, and nested conjunctions are flattened, both
   equivalences. Every rewriting removes a disjunct or a nested
   conjunction, so it terminates. The rewriting is done once, before
   lifting, together with absorption in negations.

Deterministic negations
   The atoms of :math:`N` are deterministic relations or comparisons
   (``_is_deterministic``, the extensional database of a
   ``CPLogicProgram`` excluding its probabilistic relations), so
   :math:`N`, and the relation of :math:`D = G \land \lnot N`, defined by
   its relational algebra expression, are the same in every world. :math:`G` being asserted by the
   conjunction, :math:`G \land \lnot N \equiv G \land D` in every world.
   :math:`G` binds every free variable of :math:`N` (``_can_replace``),
   so :math:`D` is finite. :math:`G` is conjoined within the existentials
   of :math:`N`, whose variables are not free in :math:`G`:
   :math:`\lnot\exists t\, N \equiv \lnot\exists t\, (G \land N)` given
   :math:`G`, by absorption. :math:`D` is computed when the plan is, as
   one of its subexpressions, in time polynomial in the deterministic
   relations.

Deterministic builtins
   :math:`R` is a deterministic relation and a builtin is a function of
   its arguments, so the relation of :math:`D = R \land B` is the same in
   every world, and :math:`R(\bar x) \land B(\bar y) \equiv D(\bar x)`
   in every world by definition. As :math:`\bar y \subseteq \bar x`,
   :math:`D` is a selection of :math:`R`, which is finite. The replaced
   builtins are not comparisons, which the lifting rules plan. The
   replacement is an equivalence of the conjunction, so it holds wherever the
   conjunction is, under a negation too. Two definitions equal up to the
   renaming of their columns, :math:`D(\bar x) := \varphi(\bar x)` and
   :math:`D'(\bar z) := \varphi(\bar z)`, are the same relation by
   definition, so :math:`D' = D`.

   For :math:`y = f(\bar x)`, :math:`A` is true only for tuples of its
   support, so :math:`A \land y = f(\bar x)` implies :math:`F(\bar x,
   y)`, and the converse holds by definition of :math:`F`. :math:`F` is
   the same in every world, and finite.

Independent negation
   For :math:`A \land \lnot N` where :math:`N` shares no probabilistic
   relation with :math:`A` and its free variables are among those of
   :math:`A`, which the range restriction of the rules, checked when they
   are declared (:func:`~neurolang.datalog.range_restriction.check_range_restriction`),
   ensures for a rule but not for the parts of it planned apart, Lemma 1
   gives, for every :math:`\theta`,
   :math:`P[(A \land \lnot N)\theta] = P[A\theta]\,(1 - P[N\theta])`, which
   ``Difference`` computes, a tuple of :math:`A` absent from the plan of
   :math:`N` having :math:`P[N\theta] = 0`. The query is thus liftable when
   :math:`A` and :math:`N` are.

Variables bound outside of a negation
   A part :math:`Q \land \lnot N` of a query :math:`A \land Q \land \lnot N`
   planned apart from the conjunction :math:`A`, by a separator projection
   or within a negated component, can have a variable :math:`x` of
   :math:`N` that only :math:`A` binds, as in :math:`A(x) \land \exists u\,
   (K(u) \land \lnot N(x, u))`. Let :math:`D` have the values of :math:`x`
   in the tuples of the relation of an atom of :math:`A`, or of the atoms of
   a disjunction of :math:`A`, a relation whose constants were shattered
   being replaced by the relation they select rows of. In every possible
   world :math:`A` implies :math:`D(x)`, :math:`D` being the same in all of
   them, so that :math:`A \land \lnot N \equiv A \land D \land \lnot N`,
   and :math:`D \land Q` binds :math:`x`: the subtraction is then that of
   *Independent negation* or *Negation by subtraction*. :math:`D` being
   deterministic, it shares no probabilistic relation with the other parts
   and does not change their independence. A part with a variable that no such atom has is declined
   (``components_plan``), ``Difference`` having no column for it.

Negation by subtraction
   :math:`A\theta` is the disjoint union of :math:`(A \land N)\theta` and
   :math:`(A \land \lnot N)\theta`, so
   :math:`P[(A \land \lnot N)\theta] = P[A\theta] - P[(A \land N)\theta]`
   for any events. The free variables of :math:`N` being among those of
   :math:`A` (``_split_dependent_conjunct``), the plan of
   :math:`A \land N` has the columns of the plan of :math:`A`, and
   ``Subtraction`` computes this difference tuple by tuple. Existential
   shattering is the same identity, with :math:`\exists t\, \psi(t)` for
   :math:`N`.

Free-variable shattering
   Splitting on :math:`t = x`,
   :math:`\exists t\, \psi(t) \equiv \psi(x) \lor E` with
   :math:`E = \exists t\, (t \neq x \land \psi(t))`, so
   :math:`A \land \lnot\exists t\, \psi(t) \equiv L \land \lnot E` with
   :math:`L = A \land \lnot\psi(x)`. The rule checks that

   * :math:`t` is a separator variable of :math:`\psi`
     (``is_separator_variable``): every probabilistic atom of
     :math:`\psi` has :math:`t`, and any two atoms of the same relation
     have :math:`t` at a common position (``find_separator_variables``).
     A tuple of :math:`\psi(a)` through one of them and a tuple of
     :math:`\psi(b)` through the other have :math:`a` and :math:`b` at
     that position, so they differ when :math:`a \neq b`. A separator
     variable cannot be a variable of a
     probabilistic choice atom (``extract_probabilistic_root_variables``),
     so :math:`\psi` has no such atom, and the relations shared with
     :math:`A` are tuple-independent (``_shares_a_choice_relation``). By
     Lemma 1, the events :math:`\psi(a)\theta` being mutually
     independent,
     :math:`P[E\theta] = 1 - \prod_{a
     \neq x\theta} (1 - P[\psi(a)\theta])`, which the independent
     projection of the plan computes, ``support(L)`` giving the value of
     :math:`x`;
   * for :math:`t \neq x`, each probabilistic atom of :math:`\psi(t)` has
     :math:`t` at a position where each atom of the same relation in
     :math:`A` and :math:`\psi(x)` has :math:`x`
     (``are_different_tuples_when_different``): the tuples of
     :math:`E\theta`, those of :math:`\psi(a)\theta` for the values
     :math:`a \neq x\theta`, the comparison :math:`t \neq x` excluding
     :math:`a = x\theta`, are not tuples of :math:`L\theta`, and by Lemma 1
     :math:`P[(L \land \lnot E)\theta] = P[L\theta]\,(1 - P[E\theta])`,
     which ``Difference`` computes.

Comparisons in an existential conjunct
   With :math:`E = \exists t\, (\psi(t) \land C)`, the rule checks that
   :math:`t` is a separator variable of :math:`\psi`, which as above gives
   :math:`P[E\theta] = 1 - \prod_{a : C\theta(a)} (1 - P[\psi(a)\theta])`,
   computed by selecting :math:`C` before the independent projection; and
   that each probabilistic atom of :math:`\psi(t)` has :math:`t` at a
   position where each atom of the same relation in :math:`A` has a term
   :math:`u` with :math:`t \neq u`, :math:`t < u` or :math:`t > u` in
   :math:`C` (``_terms_different_from``, ``STRICT_COMPARISONS``), the
   terms of :math:`C` other than :math:`t` being free variables or
   constants (``comparison_conjunct_plan``), fixed by :math:`\theta`. The
   tuples of :math:`E\theta`, those of :math:`\psi(a)\theta` for the
   values :math:`a` with :math:`C\theta(a)`, are thus not tuples of
   :math:`A\theta`, and by Lemma 1
   :math:`P[(A \land E)\theta] = P[A\theta]\,P[E\theta]` and
   :math:`P[(A \land \lnot E)\theta] = P[A\theta]\,(1 - P[E\theta])`, which
   the join and ``Difference`` compute. The free variables of :math:`E`
   that :math:`A` has not are in the atoms of :math:`\psi`, not negated
   (``_split_comparison_conjunct``): they are fixed by :math:`\theta` too,
   :math:`E` is projected on them with the free variables of :math:`A`,
   and the join gives :math:`P[A\theta]\,P[E\theta]` for each of their
   values; a negated conjunct keeps its variables among those of
   :math:`A`, as ``Difference`` needs. A comparison selecting a plan has
   its variables among the columns of the plan
   (``_lift_with_dependent_negations``): otherwise the plan would not
   give them a value, and the query is declined. Olteanu and Huang
   [Olteanu2009]_ compute conjunctive queries with inequalities without
   self-joins on tuple-independent databases; this rule uses the
   inequalities instead to show that the tuples of a relation occurring
   in both :math:`A` and :math:`\psi` differ, which their result does not
   cover.

Conjunctive queries summed on probabilistic choices
   The body is a conjunction without negation and, the probabilistic
   atoms forming a query without self-joins
   (``is_hierarchical_without_self_joins``), no probabilistic relation
   occurs in two atoms. For an assignment of all its variables, the event
   of the body is then the conjunction of distinct tuples of distinct
   relations, deterministic tuples being true or false in every world, so
   its probability is the product that the join computes (Lemma 1). Every
   existential variable occurs in a probabilistic atom
   (``_verify_deterministic_e_quantification``), and if it occurs in an
   atom of a probabilistic fact relation, it also occurs in an atom of a
   probabilistic choice (``_verify_fact_and_choice_e_quantification``):
   every existential variable occurs in an atom of a choice. Two rows of
   the join that the projection on the head merges have the same answer
   and differ on an existential variable, so they imply different tuples
   of a choice, and are mutually exclusive by Lemma 2. Their probabilities
   add up, which the projection of the provenance solver computes. The
   hierarchy of the probabilistic atoms is not used.

Sums pushed through joins
   In the plan above, a projection is computed as the sum of the
   probabilities of the rows it merges and a join as the product of those
   of the rows it pairs (``RelationalAlgebraProvenanceCountingSolverMixin``):
   each row carries a number, and the plan is a sum of products, in the
   semiring of the reals. For the join :math:`L \bowtie R` of two plans
   whose columns are :math:`C(L)` and :math:`C(R)`, and the projection on
   :math:`X`, let :math:`A = C(L) \setminus (X \cup C(R))` and
   :math:`B = C(R) \setminus (X \cup C(L))` be the columns each side
   alone has that the projection drops. A row of the result, of values
   :math:`x` on :math:`X`, merges the pairs of rows agreeing on the shared
   columns :math:`c`, of every value of :math:`A` on the left and of
   :math:`B` on the right, so that its number is

   .. math::

      \sum_{c} \sum_{a} \sum_{b} \ell(x, c, a)\, r(x, c, b)
      = \sum_{c} \Bigl(\sum_{a} \ell(x, c, a)\Bigr)
                 \Bigl(\sum_{b} r(x, c, b)\Bigr),

   by the distributivity of the product over the sum, :math:`\ell` and
   :math:`r` being the numbers of the rows of each side (0 for no row):
   the projection of each side on :math:`X \cup c`, then their join and
   the projection on :math:`X`, as the rewriting computes. The equality
   holds in every commutative semiring, so the probabilities are those
   of the plan before. A side whose projection drops no column is left as
   it is, and the rewriting recurses into the joins of each side. It
   applies to the join of the provenance solver only: the
   ``NaturalJoinInverse`` of the conditional queries divides, and a sum
   does not distribute over a division. It applies to the plans of every
   solver built by ``generate_provenance_query_solver``: the lifted plans
   of the next solver compute a ``Projection`` and a ``NaturalJoin`` the
   same way (``ExtendedRAPToRAWalker`` extends this solver's walker), and
   their projections which are not sums, ``IndependentProjection`` and
   the other ``LiftedPlanProjection``, are other operators, never
   rewritten. A deterministic relation has the number 1
   on each of its rows, and a projection dropping its columns sums them
   as the projection at the top would. The sums of each side are no
   larger than the rows of that side, and the join of the summed sides no
   larger than that of the sides, so the rewriting keeps the plan
   polynomial.

Join order
   ``RAQueryGOOOptimiser`` only reorders the operands of a chain of
   natural joins. The product of the semiring being commutative and
   associative, so is the natural join of provenance sets: every order
   gives each row the same number, and the bound of the number of rows
   which picks the order (``_join_size_bound``) only decides the cost of
   the plan, never its probabilities.

Non-repeating queries
   :func:`~neurolang.probabilistic.non_repeating_lift.non_repeating_plan`
   applies only if no probabilistic relation, fact or choice, occurs
   twice in the query (``is_non_repeating``), the occurrences of an atom
   being counted: :math:`R(x) \land \lnot R(x)` has two occurrences of
   :math:`R`, which are not independent. Its rewrites add no atom,
   so this holds for every subformula planned, and by Lemma 1 two
   subformulas without a common atom are independent. Then:

   * *rewrites*, by ``NormaliseNonRepeatingQuery``:
     :math:`\exists v\, (v = e \land \varphi) \equiv \varphi[e/v]` when no
     variable of :math:`e` is captured, which
     ``UnifyExistentialVariableEqualitiesMixin`` checks with
     ``ExtractBoundVariables`` after the query is standardised apart;
     :math:`\lnot(A \lor B) \equiv \lnot A \land \lnot B`
     (``MoveNegationsIntoDisjunctionsMixin``);
     :math:`\exists v\, (A \lor B) \equiv \exists v\, A \lor \exists v\, B`
     (``PushExistentialsDownDisjunctionsMixin``); and, by the planner,
     :math:`\exists \bar v\, (A \land B) \equiv \exists \bar v_A\, A
     \land \exists \bar v_B\, B` when :math:`A` and :math:`B` share no
     variable of :math:`\bar v` (``_connected_groups``). These hold in
     every world;
   * *conjunction*: the join of independent positive conjuncts is the
     product of their probabilities; a comparison, deterministic, is a
     selection; for a negation whose free variables are bound by the
     positive conjuncts (checked in ``_conjunction_plan``),
     ``Difference`` computes :math:`P[A\theta]\,(1 - P[N\theta])` as for an
     independent negation above. Negations without a positive conjunct
     must thus have no free variable. As :math:`\lnot N \equiv \top \land
     \lnot N`, they are removed from the relation of the empty tuple with
     probability 1, that of :math:`\top` (``certain_succ_answer``), which
     is independent of every event: :math:`P[\lnot N] = 1\,(1 - P[N])`,
     and so on for each further negation. Atoms with constants or repeated
     variables are selected on named columns (``NonRepeatingPlanner.atom``);
   * *disjunction*: its disjuncts have the same free variables (checked in
     ``NonRepeatingPlanner.disjunction``) and are independent, so
     :math:`P[(A \lor B)\theta] = 1 - (1 - P[A\theta])(1 - P[B\theta])`;
   * *projection*: the variable :math:`v` occurs in every probabilistic
     atom of the group :math:`\varphi`, including those within its
     negations and existentials (``_root_variable``); the query being
     standardised apart, these atoms depend on :math:`v`. Each relation
     occurring once, its atom has :math:`v` at some position :math:`i`, so
     for :math:`a \neq b` the tuples of :math:`\varphi(a)\theta` and
     :math:`\varphi(b)\theta` of that relation differ at :math:`i`. If no
     probabilistic choice atom has :math:`v` (``_projection``), there is
     no choice atom in :math:`\varphi`, and by Lemma 1 the events
     :math:`\varphi(a)\theta` are mutually independent:
     :math:`P[\exists v\, \varphi\theta] = 1 - \prod_a (1 -
     P[\varphi(a)\theta])`. If a conjunct of :math:`\varphi` is an atom of
     a choice :math:`C` with :math:`v`, :math:`\varphi(a)\theta` and
     :math:`\varphi(b)\theta` imply different tuples of :math:`C`, and by
     Lemma 2 they are mutually exclusive:
     :math:`P[\exists v\, \varphi\theta] = \sum_a P[\varphi(a)\theta]`.
     Otherwise no plan is given;
   * deterministic relations are the same in every world, so they neither
     count as repetitions nor need to have :math:`v`.

   * *shattering*: a query repeating a tuple-independent relation is
     first shattered on its constants (``shatter_constants``, in
     ``_non_repeating_query_plan``). Shattering is an equivalence: the
     atom :math:`R(\bar u)` with the constant :math:`a` at position
     :math:`i` is true in a world exactly when the atom of
     :math:`R_{i=a} = \sigma_{i=a}(R)` without that position is, and an
     atom with a variable there is the disjunction of the atoms of the
     cells of the partition of :math:`R` by those constants, as in
     `Comparisons with a constant`_ below. The cells are disjoint sets of
     tuples of :math:`R`, each keeping its probability, so that, :math:`R`
     being tuple-independent, the shattered relations are
     tuple-independent and pairwise independent (Lemma 1). Atoms of
     :math:`R` with different constants at a position, as
     :math:`T(d, g, PD)` and :math:`\lnot T(d', g', AD)`, become atoms of
     different relations, the query may become non-repeating, and the
     cases above then apply to it. Atoms with the same constant, or one
     with a variable at that position, still share a cell, which is
     counted as a repetition, and the query is left to the next rules.

   Each recursive call is on a smaller formula: a part of a conjunction,
   negation or disjunction, or a group with one quantifier less. Pushing
   :math:`\exists \bar v` into a disjunction copies the quantifiers into
   every disjunct, but the disjuncts are planned one by one, and each
   :math:`\exists \bar v\, \varphi_i` is smaller than
   :math:`\exists \bar v\, (\varphi_1 \lor \dots \lor \varphi_n)`. The
   rewrites remove equalities and negations of disjunctions without adding
   atoms. The plan is thus built from the query alone, and computed in
   polynomial time in the data.

Disjoint separator
   *Renaming.* A quantified variable of a disjunct is renamed into the
   corresponding variable of the first disjunct's choice atom. As
   :math:`\exists` distributes over :math:`\lor`, a disjunct's quantified
   variables can be renamed without changing the union, provided the new
   name does not occur in the disjunct (no capture) and the renamings of
   the disjunct for different choices agree (``_renamings_are_safe``); at
   positions with a free variable or a constant, the atoms must already
   be equal (``_align_choice_atoms``). The renaming relies on the prenex
   form, all the quantifiers of the union before its disjunction: the rule
   declines a disjunct that still has a quantifier (``_has_quantifier``),
   which could capture a renamed variable.

   *Exclusivity.* Every disjunct has :math:`C(\bar z)`, a conjunct of it
   (``_choice_separators`` takes the atoms of a disjunct's conjunction,
   one per disjunct). For a given answer, the free positions are fixed, so
   for :math:`\bar a \neq \bar b` the events :math:`\bigvee_i
   Q_i(\bar a)` and :math:`\bigvee_i Q_i(\bar b)` imply different tuples
   of :math:`C` and are mutually exclusive by Lemma 2: their probabilities
   add up, which ``DisjointProjection`` computes. With several choices,
   two values differ on the variables of at least one of them.

   *Deterministic rest.* When every other atom is deterministic, the event
   :math:`\bigvee_i Q_i(\bar a)` is :math:`C(\bar a) \land D(\bar a)`,
   with :math:`D(\bar a)` true or false in every world, so its probability
   is :math:`P[C(\bar a)]` where :math:`D(\bar a)` holds and 0 elsewhere:
   the join of the choice with the support of :math:`D`. The choice atoms
   are kept in :math:`D`, which is then range-restricted. When the tuples
   of its relations are known as sets, :math:`D` is computed as a set, the
   choice atoms replaced by their tuples: the relational algebra plan of a
   formula over sets gives the tuples where it holds, the same in every
   world, so :math:`D` is a deterministic relation, each tuple labelled 1.
   Otherwise (a ranked choice, for instance), the choice atoms are
   replaced in the provenance plan of :math:`D` by their support, so that
   every label in :math:`D` is 0 or 1.
   :math:`D` may have negations: the difference of provenance sets gives
   a tuple the label :math:`l\,(1 - r)`, :math:`l` and :math:`r` those of
   the two sides, and keeps the tuple. With the probability :math:`q` of
   the choice in both sides, a tuple that the negation removes would get
   :math:`q(1 - q)`, not 0, as if the negation were independent of the
   choice; with the support, :math:`1 \cdot (1 - 1) = 0`. A tuple of null
   label is not in the support of a provenance set, which the plan of
   :math:`D` ends with.

   *Independent rest.* In every world, :math:`C(\bar a)` implies
   :math:`D_C(\bar a)`, a true tuple of :math:`C` being one of its
   tuples, so :math:`C(\bar a) \land R_i \equiv C(\bar a) \land
   D_C(\bar a) \land R_i`, and the conjunct :math:`C(\bar a)` of every
   disjunct factors out of the union. An atom of the rest equal to
   :math:`C(\bar a)` is true under it, as :math:`D_C(\bar a)` is, and is
   replaced by it too. No other atom of the rest has the relation of a
   choice atom, and the choices are independent of the other relations
   and of each other, so the probability of the conjunction of the
   choice atoms and the rest is the product of theirs: the join of the
   plans of the choice atoms and of the rest.

   *Free variables.* Every disjunct has all the free variables of the
   query: a disjunct without one, true for every value of it, could not be
   given by a plan, whose rows are a finite set of values.

   *Equalities.* In every world, :math:`C(u) \equiv \exists f\, (C(f)
   \land f = u)`, and, a single tuple of :math:`C` being true,
   :math:`C(f) \land C(u) \equiv C(f) \land f = u` (Lemma 2): the
   rewritten disjuncts are equivalent to the given ones, and their choice
   atoms have quantified variables where the others have, so that the
   renaming above applies. An equality, as any comparison, is true or
   false for given values in every world, and is thus part of the
   deterministic rest :math:`D`, whose plan selects on it.

   *Termination.* The rule lifts the union with the variables of the
   choice free, one quantifier less, then, if needed, the rest with them
   free, with fewer probabilistic atoms (independent rest), or lifts
   nothing (deterministic rest).

   *Sign of the other literals.* Let :math:`Q = \exists \bar z\,
   \bigvee_i Q_i`, each :math:`Q_i` a conjunction of literals, positive
   or negated, with the positive literal :math:`C(\bar z, \bar u)` as
   a conjunct, :math:`C` a choice, :math:`\bar z` quantified and
   :math:`\bar u` free variables or constants (what ``_choice_separators``
   establishes: it takes the atoms among the conjuncts of a disjunct, so
   a negated atom of :math:`C` is never a separator). Then, for fixed
   values of the free variables,

   .. math::

      P[Q] = \sum_{\bar a} P\Big[\bigvee_i Q_i[\bar a/\bar z]\Big].

   *Proof.* A world in which :math:`\bigvee_i Q_i[\bar a/\bar z]` holds
   satisfies :math:`C(\bar a, \bar u)`, as every :math:`Q_i` has it as a
   conjunct. For :math:`\bar a \neq \bar b`, no world satisfies both
   :math:`C(\bar a, \bar u)` and :math:`C(\bar b, \bar u)` (Lemma 2, the
   tuples of a choice are mutually exclusive), so the events for
   :math:`\bar a` and :math:`\bar b` are disjoint. Their union over all
   :math:`\bar a` is :math:`Q`, and the probability of a disjoint union is
   the sum of the probabilities. :math:`\square`

   The proof uses only that every disjunct has the positive conjunct
   :math:`C(\bar z, \bar u)` and Lemma 2: the other literals, positive
   or negated, are never looked at.

   *Coverage of the disjoint projection.* The rule lifts every query that
   the disjoint projection of Suciu et al. [Suciu2011]_ (section 4.3.1)
   lifted, but the two listed here. For a choice :math:`C`, a relation
   without key attribute, the disjoint projection applies to a
   conjunctive query :math:`\exists \bar y\, Q` that has an atom
   :math:`C(\bar u)` with a quantified variable; it sums over the values
   of the variables :math:`\bar z` of the choice atoms that are
   quantified, and lifts the query with them free, which is
   :math:`\exists \bar y'\, Q` with :math:`\bar y' = \bar y \setminus
   \bar z`: the old implementation
   (``disjoint_project_conjunctive_query``) removed the existential
   quantifiers of :math:`\bar z`. It was tried at the place of
   ``disjoint_separator``, after the separator variables, on the same
   query. For such a query, in prenex form with a single disjunct and one
   atom of each choice:

   * ``_align_choice_atoms`` has one atom to align and returns the empty
     renaming, ``_renamings_are_safe`` holds, and the disjunct is not
     changed;
   * the separators are the quantified variables of the choice atoms,
     :math:`\bar z`, which is not empty, so the rule applies;
   * the free variables are those of the only disjunct, so the
     free-variable condition and the prenex condition
     (``_has_quantifier``) hold, and there is no union to decline;
   * the sum is the one of the old rule (*Sign of the other literals*),
     negations included, and the rule lifts
     ``add_existentials_except`` on the free variables and :math:`\bar z`:
     the quantifiers of all the variables but those, the very query the
     old rule lifted, projected with ``DisjointProjection`` on the free
     variables as the old rule did. The plans are the same;
   * when the other atoms are all deterministic, the old rule lifted :math:`C(\bar a) \land D(\bar a)` by the
     algorithm, whose plan gives :math:`P[C(\bar a)]` where :math:`D(\bar
     a)` holds, and the new plan is the join of the choice with the
     support of :math:`D`: the same probabilities (*Deterministic rest*),
     without lifting :math:`D`.

   The rule declines, where the old rule applied, in two cases:

   * *A choice atom without a quantified variable,* all its terms being
     free variables or constants. There is no sum to take: the old rule
     removed no quantifier and lifted the same query again, making no
     progress. The solver answers such queries before the algorithm is
     called.
   * *Several atoms of the same choice* in a conjunction with different
     variables (``len(same) != 1`` in ``_choice_separators``). The rewriting
     of the choices (Lemma 2) makes them one atom before the algorithm
     runs, so the queries the solver gives it have none; a query that
     still has them, given to the algorithm directly, is declined where
     the old rule took the variables of both.

   An atom of a tuple-independent relation with only constants did not
   trigger the old rule: it raised an exception.

   On unions, the old rule was a different one (:math:`P[A \lor B] = P[A]
   + P[B] - P[A \land B]` with its own conditions, removed). The identity
   above holds for a union with negations too, and the rule lifts it.
   ``disjoint_separator`` lifts the unions
   whose every disjunct has the choice in a single projection, and the
   other unions are lifted by inclusion–exclusion, applied to the
   conjunctive queries that the rule lifts; that this covers all that the
   old union rule lifted is not proved.

Exclusive disjuncts
   Let :math:`Q = Q_1 \lor \dots \lor Q_n`, its quantifiers pushed into
   the disjuncts, and :math:`\theta` values of its free variables.

   *A union in a conjunction.* :math:`Q` is then the minimised disjunctive
   normal form of the query, equivalent to it: :math:`(\varphi \lor \psi)
   \land \chi \equiv (\varphi \land \chi) \lor (\psi \land \chi)`,
   :math:`\exists x\, (\varphi \lor \psi) \equiv \exists x\, \varphi \lor
   \exists x\, \psi`, and a disjunct contained in another is redundant.
   Every disjunct must have every free variable, as below. The rest of
   the proof is on :math:`Q`, whose disjuncts may share conjuncts,
   as :math:`A`: nothing below asks that they be independent.

   *Independent conjuncts.* Conjuncts without a probabilistic relation in
   common are, whatever their form, events of disjoint sets of independent
   random variables, so by Lemma 1 the probability of their conjunction is
   the product of theirs, which the join of their plans computes. A
   conjunct that does not bind its free variables has no plan alone: a
   negation, a universal of a negation being one, is not tried, the rules
   decline the others, and :math:`Q` is used instead.

   *Exclusivity.* Let :math:`Q_i` and :math:`Q_j` be exclusive: the body
   of :math:`Q_i`, below its existential prefix, has the conjunct
   :math:`C(\bar u)`, that of :math:`Q_j` the conjunct :math:`C(\bar w)`,
   :math:`C` a choice, and :math:`u_k`, :math:`w_k` are different
   constants. A world satisfying :math:`Q_i\theta` satisfies
   :math:`C(\bar u)\theta\beta` for some values :math:`\beta` of the
   quantified variables, and one satisfying :math:`Q_j\theta` satisfies
   :math:`C(\bar w)\theta\gamma` for some :math:`\gamma`. The two tuples
   differ at position :math:`k` whatever :math:`\beta` and
   :math:`\gamma`, so no world satisfies both (Lemma 2). One such pair of
   atoms is enough. Only the positive conjuncts are looked at
   (``ExtractConjunctAtoms`` of ``existential_variables_and_body``): an
   atom within a negation, a quantifier or a disjunction is not implied by
   the disjunct. In the same way, a disjunct with two such atoms, or a
   conjunct and its negation (``is_contradiction``), holds in no world:
   :math:`Q` is equivalent to the union of the others.

   For a conjunct :math:`\lnot N` of :math:`Q_i`, :math:`N` has only
   answer variables, so :math:`N\theta` does not depend on the values of
   the quantified variables. A world satisfying :math:`Q_j\theta`
   satisfies, for some of these values, conjuncts of :math:`Q_j` which
   imply :math:`N\theta` (``is_contained``), and one satisfying
   :math:`Q_i\theta` satisfies :math:`\lnot N\theta`. No world satisfies
   both.

   *Groups.* Two disjuncts of different groups are exclusive, otherwise
   an edge of the graph would join them. For groups :math:`g \neq h`,
   :math:`G_g\theta \land G_h\theta = \bigvee_{i \in g, j \in h}
   (Q_i\theta \land Q_j\theta)` is then impossible: the events of the
   groups are pairwise disjoint, their union is :math:`Q\theta`, and
   :math:`P[Q\theta] = \sum_g P[G_g\theta]`.

   *Plan.* The plan of a group gives each answer :math:`\theta` its
   probability, an answer without a row having probability 0. Every
   disjunct has every free variable of :math:`Q`
   (``union_has_the_same_columns``, without which the rule does not
   apply), so the plans have the same columns,
   and the tag column, a constant different for each group, makes the
   rows of the union of the tagged plans pairwise different: ``Union``,
   which combines only equal rows, keeps each row with its probability.
   ``DisjointProjection`` on the free variables sums them for each
   answer, the groups without a row adding nothing.

   *Termination.* With at least two groups, each group is a union of a
   proper subset of the disjuncts of :math:`Q`, smaller than :math:`Q`. It
   is its own normal form, so it is split again only after another rule
   has replaced it by a formula with fewer components or fewer quantified
   variables. Without the disjuncts that are false :math:`Q` has fewer
   disjuncts, and each of its independent conjuncts is smaller than it.
   When all are false none is dropped: the other rules then apply to it,
   as to :math:`A \land \neg A` alone, which they decline.

Exclusive views
   Let :math:`V` be a view of the query :math:`Q`, :math:`\mathcal R_V`
   the probabilistic relations its rules use, and :math:`\mathcal R'` those
   that the rest of the query uses without going through :math:`V`:
   :math:`\mathcal R_V \cap \mathcal R' = \emptyset`.

   *Exclusivity* (``is_exclusive``), by induction on the rules, the program
   being non-recursive. A choice has at most one true tuple. Let every
   relation of the positive conjuncts :math:`E_k` used below be
   exclusive. Two tuples :math:`V(\bar a) \neq V(\bar b)` true in a world
   are derived by rules :math:`r` and :math:`s` under assignments
   :math:`\beta` and :math:`\gamma` that satisfy their bodies. If
   :math:`r = s`, :math:`\bar a \neq \bar b` differ at a variable
   :math:`h` of the head, which is an argument of a conjunct
   :math:`E(\bar t)` of the body: :math:`E(\bar t\beta)` and :math:`E(\bar
   t\gamma)` are two true tuples of :math:`E`, different at the position of
   :math:`h`, which is impossible. If :math:`r \neq s`, their bodies have
   conjuncts :math:`E(\bar t)` and :math:`E(\bar w)` with different
   constants at a position, true tuples :math:`E(\bar t\beta) \neq E(\bar
   w\gamma)`, impossible too. So at most one tuple of :math:`V` is true.

   *Independence.* The tuples of :math:`V` in a world are a function of
   the tuples of :math:`\mathcal R_V`, its rules being evaluated; the
   query, :math:`V` not unfolded, is a function :math:`F` of the tuples of
   :math:`V` and of those of :math:`\mathcal R'` (its other atoms unfolded).
   The two families of random variables are disjoint, so independent (Lemma
   1): with :math:`S_V` the random set of the true tuples of :math:`V`,

   .. math::

      P[Q] = \sum_{s} P[S_V = s]\; P[F(s, \cdot)],

   the sum being over the sets :math:`s` of at most one tuple. The
   distribution of :math:`S_V` is so given by :math:`P[S_V = \{\bar a\}] =
   P[V(\bar a)]`, the marginals, and :math:`P[S_V = \emptyset] = 1 -
   \sum_{\bar a} P[V(\bar a)]`. A choice of the tuples :math:`\bar a` with
   the probabilities :math:`P[V(\bar a)]`, independent of the other
   relations, has the same distribution, and gives :math:`P[Q]` the same
   value. The choice is not of exactly one tuple, when the marginals sum to
   less than 1, which the rules use only in
   ``NegatedChoicesAsOtherTuples``: no view is made for a query with a
   negation, nor through rules with one. The other uses of the choices,
   Lemma 2 and the disjoint projections, need at most one tuple.

   *Marginals.* :math:`P[V(\bar a)]` for every :math:`\bar a` is the query
   :math:`V(\bar x)` lifted by the same solver, which declines a view it
   does not lift: the view is then unfolded. A tuple without a row has
   probability 0, as in the choice.

   *Termination.* The query of the marginals of :math:`V` is a single atom
   of :math:`V`, which is not a view of it, so its views are predicates
   strictly below :math:`V` in the non-recursive program.

   *A relation of at most one tuple* is exclusive in every world, being
   the same in all of them.

   *Conditioning on an asserted tuple.* Let :math:`Q = C(\bar a) \land
   \psi`, :math:`C(\bar a)` a ground conjunct of the body of :math:`Q`,
   :math:`C` a choice of the program (a view of it included, which is a
   choice of the program the query is planned on), independent of the
   other probabilistic relations. Then :math:`P[Q] = P[C(\bar a)]\,
   P[\psi \mid C(\bar a)]` when :math:`P[C(\bar a)] > 0` (the tuple is
   in the relation). Conditioned on :math:`C(\bar a)`, the tuples of
   :math:`C` are fixed, :math:`\bar a` true and the others false, and the
   other relations, independent of :math:`C`, keep their distribution:
   the conditioned program, in which :math:`C` is the deterministic
   relation of :math:`\bar a`, has the distribution of the worlds given
   :math:`C(\bar a)`, and :math:`P[\psi \mid C(\bar a)]` is the
   probability of :math:`\psi` on it. The conjunct :math:`C(\bar a)` is
   replaced by an atom :math:`C'(\bar a)` of a fresh choice of the single
   tuple :math:`\bar a` of probability :math:`P[C(\bar a)]`, used nowhere
   else, so independent of the rest (Lemma 1): the query solved,
   :math:`C'(\bar a) \land \psi`, has the probability
   :math:`P[C(\bar a)]\,P[\psi \mid C(\bar a)] = P[Q]`. :math:`C'` may
   have no true tuple, but appears only as this positive conjunct.
   *Termination.* A conditioning is done on a choice of more than one
   tuple and leaves it a deterministic relation, and adds a choice of one
   tuple, which is not conditioned on: the number of choices of more than
   one tuple decreases.

Rewriting of the choices
   By Lemma 2, :math:`C(\bar x) \land C(\bar y) \equiv C(\bar x) \land
   \bar x = \bar y` in every world. The equivalence needs the two atoms in
   the same conjunction: in :math:`(C(s) \land A(s)) \lor (C(f) \land
   B(f))`, the two disjuncts are not both true, and making :math:`s` and
   :math:`f` equal across them would turn the union into a conjunction.
   The rewriting descends into disjunctions and makes equal only the
   arguments of atoms conjoined with each other
   (``lift_optimization_for_choice_predicates``). For the same reason, the
   unification of the variables of equalities is done in each disjunct
   apart (``UnifyVariableEqualitiesMixin``). The equalities
   :math:`\bar x = \bar y` relate a term to a term at the same position;
   their classes, closed by transitivity, are unified, a variable with the
   constant of its class. A class with two different constants has no
   solution, so the conjunction is false, and so is a disjunction all of
   whose disjuncts are; a false disjunct is dropped.

   A ground conjunct :math:`C(\bar a)` decides the atoms of :math:`C`
   elsewhere in its conjunction (``ChoicesGivenAsserted``); the
   replacement of :math:`C(\bar a)` by :math:`\top` only needs that
   :math:`C(\bar a)` be asserted, and so holds for the ground atoms of
   any relation. In a world
   where :math:`C(\bar a)` is false, both sides of :math:`C(\bar a) \land
   \varphi \equiv C(\bar a) \land \varphi'` are false. In a world where it
   is true, :math:`C(\bar a)` is true in every assignment of the
   variables, as it has none, and so is replaced by :math:`\top`; and an
   atom :math:`C(\bar t)` with a constant :math:`t_k \neq a_k` is, under
   every assignment :math:`\beta` of its variables, the tuple
   :math:`C(\bar t\beta) \neq C(\bar a)`, false by Lemma 2, and so is
   replaced by :math:`\bot`. A subformula and its replacement have the
   same truth value under every assignment in that world, whether under
   a negation, a quantifier or a disjunction, so :math:`\varphi` and
   :math:`\varphi'` have the same truth value there (the replacement of
   equivalents), and the two sides of the rewriting are equivalent in
   every world. :math:`\top \lor \psi \equiv \top`, and the simplifications
   of the truth values, hold in every interpretation. The rewriting only
   needs at most one tuple of :math:`C` true. Likewise for a negated
   ground conjunct :math:`\lnot A(\bar a)`: in a world where
   :math:`A(\bar a)` is true, both sides are false; in a world where it
   is false, it is false under every assignment, having no variables, and
   so is replaced by :math:`\bot`. Each conjunct is decided by the other
   conjuncts only, so that :math:`\lnot A(\bar a)` is kept, and
   :math:`A(\bar a) \land \lnot A(\bar a)` is false; a ground conjunct
   :math:`C(\bar t)` is itself decided by another, :math:`C(\bar a)`,
   and :math:`C(\bar a) \land C(\bar t)` is false by the argument above.

   Within a negation, in every world and for every answer where
   :math:`C(\bar u)` holds, :math:`C(\bar v)` holds exactly when
   :math:`\bar v = \bar u`, a single tuple of :math:`C` being true. So
   :math:`\exists W\, (C(\bar v) \land \psi) \equiv \exists W\, (\bar v =
   \bar u \land C(\bar u) \land \psi)`, and as the variables of
   :math:`\bar v` set to those of :math:`\bar u` are in :math:`W`, each
   variable at most once, the equalities are eliminated by substitution,
   :math:`\exists v\, (v = u \land \varphi) \equiv \varphi[u/v]`, the
   query being standardised apart so that no variable is captured
   (``UnifyChoicesInNegations``). Where :math:`C(\bar u)` does not hold,
   both sides of the rewriting are false. A strict comparison of a term
   with itself is false, :math:`t \neq t \equiv \bot`
   (``StrictComparisonOfATermWithItselfMixin``), and the truth values are
   simplified by :math:`\bot \land \varphi \equiv \bot`,
   :math:`\top \land \varphi \equiv \varphi`, :math:`\bot \lor \varphi
   \equiv \varphi`, :math:`\lnot\bot \equiv
   \top` and :math:`\exists x\, \bot \equiv \bot`
   (``SimplifyTruthValuesMixin`` of :mod:`neurolang.logic.transformations`):
   every step of the rewriting is an equivalence.

   *Negated atom of a choice.* In every world exactly one tuple
   :math:`C(\bar a)` of a choice is true: the probabilities of its tuples
   add up to one, which
   :func:`~neurolang.probabilistic.expression_processing.check_probabilistic_choice_set_probabilities_sum_to_one`
   checks when the choice is added to the program, so there is no world
   without a true tuple of :math:`C`. For values :math:`\bar u` of the
   terms, :math:`\lnot C(\bar u)` holds if and only if :math:`\bar a \neq
   \bar u`, that is :math:`a_i \neq u_i` for some column :math:`i`, if
   and only if :math:`\exists \bar f\, (C(\bar f) \land \bar f \neq \bar
   u)` holds, with :math:`\bar f = \bar a`, the only tuple for which
   :math:`C(\bar f)` holds. The comparison of tuples
   (``_tuple``, compared by ``operator.ne``) is this disjunction of the
   comparisons of their columns. The fresh :math:`\bar f` capture no
   variable, and the rewriting is an equivalence in every world. It adds
   no negation, so it applies once to each negated choice atom
   (``NegatedChoicesAsOtherTuplesMixin`` matches the negation of an atom,
   and leaves those of other relations unchanged); the query
   :math:`\exists x\, R(x) \land \lnot C(x)` is then planned by the
   disjoint projection on :math:`f` (Lemma 2, and the projection on a
   variable below) of :math:`C(f) \land \exists x\, (R(x) \land x \neq f)`,
   whose second conjunct shares no relation with :math:`C(f)`, and is
   independent of it by Lemma 1: :math:`\sum_a p_C(a)\, (1 - \prod_{b
   \neq a} (1 - p_R(b)))`, equal to the closed form above as
   :math:`\sum_a p_C(a) = 1`. With several columns the plan is the same,
   the disjoint projection being on :math:`\bar f`, and the comparison
   rule selecting the comparison of tuples, whose value is fixed, as that
   of any comparison, once the tuple of :math:`C` and the separator
   variable are (see the comparisons in an existential conjunct below);
   ``_terms_different_from`` gets no term from it, as it makes no single
   variable different from a term, so the rule only applies when
   :math:`\psi` shares no probabilistic relation with the rest.

Answer variables as constants
   For an answer, the free variables have values, and their equalities
   are those of exactly one partition :math:`\Pi` of :math:`x_1, \dots,
   x_k`: the branches select different answers, and their independent
   union, :math:`1 - (1 - p)(1 - 0)`, gives each its probability. In the
   branch of :math:`\Pi`, :math:`Q` and :math:`Q[\Pi]` are the same query
   for the answer, and the projection copies each representative into the
   variables of its block. The representatives have pairwise different
   values :math:`a_1, \dots, a_m`, which the selection keeps. Every atom
   :math:`R(\bar u)` renamed for :math:`r_j` has :math:`a_j` at a position
   :math:`i` where every other atom :math:`R(\bar v)` of :math:`Q[\Pi]`,
   renamed for another representative or not, has another :math:`a_l`
   (``are_different_tuples_when_different``, given the other
   representatives), so their tuples differ, for all values of the
   quantified variables. An alias naming the relation :math:`R`,
   :math:`Q[\Pi][\rho] \equiv Q[\Pi]`; the atoms of different aliases,
   and of :math:`R`, have no tuple in common, and :math:`Q[\Pi][\rho]`,
   with each alias a relation with the tuples and probabilities of
   :math:`R`, has the probability of :math:`Q[\Pi]` for this answer: in
   every world the atoms have the values they have in :math:`Q[\Pi]`, and
   the tuples of the aliases are independent of each other and of those of
   :math:`R` that :math:`Q` uses, as Lemma 1 needs. Splitting on a pair
   :math:`x = y` or :math:`x \neq y` and renaming would not do: the
   alias would hide, from the next split, the pairs of the renamed
   variable with the others, whose atoms can then be the same tuple. The
   relation is tuple-independent: the tuples of a choice are exclusive,
   and an alias would make them independent. The rule terminates: a branch
   that merges variables has fewer free variables, and the branch of the
   partition into singletons the same free variables and fewer pairs of
   atoms of a relation with different free variables at a position, the
   renaming separating some and joining none.

   With a bound variable :math:`y` made free, the union gives, for each
   value :math:`x\theta` and each :math:`b`, the probability of the event
   :math:`E_b` of :math:`Q[b/y]\theta`, as above, and
   :math:`\exists y\, Q \equiv \bigvee_b E_b`. The events are mutually
   independent by Lemma 1. For :math:`b, b' \neq x\theta` different,
   :math:`y` being a separator variable of the renamed branch, every
   probabilistic atom has :math:`y`, two atoms of a relation or an alias
   at a common position, and the atoms of different aliases or of
   :math:`R` have no tuple in common, as above: :math:`E_b` and
   :math:`E_{b'}` share no tuple. For :math:`b = x\theta`, every
   probabilistic atom of :math:`Q` has :math:`y` at a position where the
   atoms of :math:`Q[x/y]` of its relation have :math:`x`, so its tuple
   in :math:`E_{b'}` has :math:`b' \neq x\theta` where theirs have
   :math:`x\theta`. The independent projection then computes
   :math:`1 - \prod_b (1 - P[E_b])`. :math:`y` being in the existential
   prefix (``_existential_variables_and_body``), making it free and
   projecting it is the quantifier, and the branches, with one free
   variable more and no bound variable split, terminate as above.

Comparisons of answer variables
   A comparison :math:`C` of free variables is true or false for an
   answer, in every world: :math:`P[(Q \land C)\theta] = P[Q\theta]` if
   :math:`C\theta` holds and 0 otherwise, which the selection computes.

Comparisons with a constant
   The sets of a relation are the cells of a product of partitions of its
   tuples, so they are disjoint and cover the relation: each atom of the
   query is the disjunction of the atoms of the cells it may be true in,
   and atoms of different cells are different tuples, as shattering
   requires [Dalvi2012]_. In a conjunction with :math:`y\ \theta\ c` and
   an atom :math:`R(\ldots, y, \ldots)`, :math:`y` at position :math:`i`,
   the cells with the complement of :math:`R.i\ \theta\ c` are false for
   every value of :math:`y` satisfying the comparison, and the others
   satisfy it: the conjunction without the comparison, with the atom
   replaced by the disjunction of the remaining cells, is equivalent. Moving
   the comparison into an existential is the prenex rule
   :math:`C \land \exists x\, \psi \equiv \exists x\, (C \land \psi)`, for
   :math:`x` not free in :math:`C`.

Separator determined by a functional dependency
   Let :math:`Q = \exists y\, \varphi(y)`, :math:`\varphi` a union of
   conjunctions, its clauses :math:`\varphi_1, \dots, \varphi_n` in
   disjunctive normal form, in which every atom of a tuple-independent
   relation has :math:`y`, or variables :math:`\bar x` from which a set
   :math:`D` of deterministic atoms determines :math:`y`: :math:`y =
   f(\bar x)` in every world satisfying them, :math:`f` being the same in
   every world. The atoms of :math:`D` are positive conjuncts of every
   clause with the relation of the atom (``_determined_variables``). Let
   :math:`R(\bar u)` be such an atom without :math:`y`; it is the only
   atom of :math:`R` in :math:`Q`, the separator variable rule declining
   a relation in two different atoms without :math:`y` at the same
   position. A tuple :math:`R(\bar a)` is in the lineage of
   :math:`\varphi(b)` through a clause :math:`\varphi_i` with
   :math:`R(\bar u)`, that is through a valuation :math:`\theta` of
   :math:`\varphi_i` with :math:`\theta(\bar u) = \bar a` and
   :math:`\theta(y) = b` which satisfies its deterministic atoms, among
   them those of :math:`D`: hence :math:`b = f(\bar a)`, the same
   function for every clause, as :math:`D` and :math:`R(\bar u)` are the
   same atoms in all of them. The events :math:`\varphi(b)` for different
   :math:`b` thus have no tuple in common and are independent, which is
   what the separator variable rule needs:
   :math:`P[Q] = 1 - \prod_b (1 - P[\varphi(b)])`. Different deterministic
   atoms in two clauses, as :math:`G(x, y)` and :math:`H(x, y)`, would give
   :math:`R(\bar a)` to the subqueries of two values,
   :math:`g(\bar a)` and :math:`h(\bar a)`; neither is then a conjunct of
   every clause with :math:`R`. The tuples of a choice are not independent
   of each other, so its atoms are not extended. The dependency is checked
   on the relation, by comparing the numbers of distinct values of
   :math:`\bar x` and of :math:`(\bar x, y)`, in polynomial time.
   Separating only the variables of every probabilistic atom, a subset of
   the separator variables, is sound by the same argument for each of
   them; trying the next rules when the plan is not pure is sound as each
   rule is.

Deterministic atoms of a separator variable
   ``find_separator_variables`` requires :math:`z` in every atom of a
   probabilistic relation, at the same position in the atoms of each, and
   nothing of the atoms of deterministic relations. A deterministic atom
   is the same in every world: for a value :math:`a` of :math:`z`, the
   tuples of the event :math:`Q(a)` (see the probabilistic model) are
   those of its probabilistic atoms with :math:`z = a`, its deterministic
   atoms only restricting the values of the other variables. Two events
   :math:`Q(a)` and :math:`Q(b)`, :math:`a \neq b`, thus have tuples with
   :math:`a`, respectively :math:`b`, at the position of :math:`z` in each
   probabilistic relation, and no tuple in common: they are independent
   by Lemma 1, and :math:`P[\exists z\, Q(z)] = 1 - \prod_a (1 -
   P[Q(a)])`, as for the other separator variables.

Tuples deterministic atoms select disjointly
   *Equivalence.* Let :math:`R(\bar u)` be an atom of the query in the
   scope of the positive deterministic atoms :math:`D_1, \ldots, D_m`, and
   :math:`V` its restriction. For a valuation :math:`\theta` of the
   variables free at the atom which satisfies the conjunctions of
   :math:`D_1, \ldots, D_m`, in a world: each :math:`D_j\theta` is a tuple
   of :math:`D_j`, the same in every world, with the constants of
   :math:`D_j`'s atom, so the value :math:`\theta(v)` of a variable
   :math:`v` of :math:`R(\bar u)` at a position of :math:`D_j`'s atom is
   in the values of that column of these tuples, and a constant of
   :math:`R(\bar u)` is its value: :math:`\bar u\theta` has a value of
   :math:`V_i` at each position :math:`i`, and :math:`R(\bar u)\theta`
   holds if and only if :math:`R_V(\bar u)\theta` does, :math:`R_V`
   holding the tuples of :math:`R` with these values. For a valuation
   that does not satisfy them, the conjunction of the :math:`D_j` with the
   formula containing the atom is false whichever the atom's value. In
   both cases the formula is unchanged by replacing :math:`R(\bar u)` by
   :math:`R_V(\bar u)`, whether the atom is negated, in a disjunction or
   under quantifiers within that formula, since the replacement holds
   for every value of the variables quantified inside it; :math:`v` is
   not quantified between the atom and :math:`D_j`
   (``AtomsInScope.quantifier``), so :math:`v` is the same
   variable in both. Replacing every atom, the query is equivalent in
   every world, and its probability is the same.

   *Independence.* :math:`R_V` and :math:`R_W` are relations of tuples of
   :math:`R` with their random variables. When :math:`V` and :math:`W`
   allow disjoint sets of values at a position :math:`i`, no tuple has a
   value of both at :math:`i`, so the two relations have no tuple, and no
   random variable, in common, and are independent tuple-independent
   relations, by Lemma 1. Every atom of :math:`R` is replaced, so no atom
   of :math:`R` is left to share tuples with them; atoms with the same
   restriction are of the same relation, a self-join the rules then see.
   The rules that follow treat different relations as independent,
   which these are.

   *Polynomial time.* For a query with :math:`n` atoms, the restrictions
   are the values of at most :math:`n` columns of deterministic relations,
   and their pairwise disjointness is checked in :math:`O(n^2)`
   intersections of sets of values of the data; each new relation is a
   selection of :math:`R`, linear in its size.

Independent components apart
   The components of the conjunctive normal form have no probabilistic
   relation in common, and deterministic relations are the same in every
   world, so for every :math:`\theta` the events of the components are
   determined by disjoint sets of independent random variables, and are
   mutually independent by Lemma 1, whether the components share free
   variables or not. Let :math:`G_1, \dots, G_m` be the classes of the
   components for the transitive closure of the relation "depend on each
   other" of `NeuroLang's additions`_, and :math:`\theta` a value of all the
   free variables. The conjunction of the components of :math:`G_i` is an
   event of the variables of its components alone, so by Lemma 1
   :math:`P[(G_1 \land \dots \land G_m)\theta] = \prod_i
   P[G_i\theta]`, which the join of the plans of the groups on the free
   variables that they share computes row by row, each :math:`G_i` lifted
   by the rules being sound; a :math:`\theta` absent from the plan of a
   group has :math:`P[G_i\theta] = 0`, and the product is 0, as the join
   gives. A negated component is a group alone, as its clause is not a
   disjunction; ``Difference`` of the join of the plans of the others by
   its plan is independent negation, the range restriction of the rules,
   checked when they are declared, binding its free variables in a
   positive component. The soundness of the rules applied to a group is
   that of the rules, for a query of fewer clauses.

   *Termination.* With a single group nothing changes. With several, each
   group has fewer components than the query, so the construction
   terminates by the number of clauses.

   *Polynomial time.* The query is split into at most as many groups as
   components, and each component is lifted at most twice by each call
   that splits the query, alone and in its group: the calls to
   ``dalvi_suciu_lift`` are linear in the number of components, and not
   the powerset of their clauses that inclusion–exclusion enumerates when
   the rules are tried on the whole query.

   *Completeness is not claimed.* The rules tried on a group see fewer
   atoms than on the whole query. In the Dalvi–Suciu algorithm the
   independent join already lifts the components apart [Dalvi2012]_, and the
   tests of the lifted solvers, which include queries whose components bind
   each other's free variables, give the same probabilities as before; a
   corpus of the queries of these tests conjoined with independent atoms,
   and of their variants with atoms of an answer variable, gives the same
   outcome as before, but for the queries with an independent component
   that was declined, and is lifted
   (``test_independent_components_with_a_free_variable``).

Declined unions
   Declining a query is sound: it is then solved by weighted model
   counting, exactly. The disjoint separator declines the unions with a
   disjunct without a free variable of the query, with a quantifier left
   in a disjunct, or with the equalities of a free variable or a constant
   of a choice atom and a rest that is not deterministic.

Projection on a variable
   *Disjoint projection.* The atom :math:`C(\bar u)` is a conjunct of the
   body (``_split_choice_projection``), so for two values :math:`a \neq b`
   of :math:`X'` the events imply the different tuples
   :math:`C(\bar u)[a/X']` and :math:`C(\bar u)[b/X']` of :math:`C`, and are
   mutually exclusive by Lemma 2: their probabilities add up, which
   ``DisjointProjection`` computes. :math:`C` occurring nowhere else in the
   body (the same check), :math:`C(\bar u)` is independent of the rest of
   the body by Lemma 1, as the plan of the body, lifted with every rule,
   assumes.

   *Independent projection.* Every probabilistic atom of :math:`\psi` has
   :math:`v`, and any two atoms of a relation have it at a common position
   (``separates``); the query being standardised apart, these atoms
   depend on :math:`v`. For :math:`a \neq b`, the tuples of
   :math:`\psi[a/v]` and :math:`\psi[b/v]` thus differ at that position, and
   none is of a probabilistic choice (also checked): the events are
   mutually independent by Lemma 1, and their disjunction has the
   probability that ``IndependentProjection`` computes. :math:`A` sharing
   no probabilistic relation with :math:`\psi`
   (``_split_separator_projection``), the join with its plan is a product
   by Lemma 1.

   *Exclusive projection.* Let :math:`E_a` be the event of
   :math:`(\exists (X - \{v\})\, \varphi)[a/v]`, for fixed values of the
   free variables. :math:`v` being the only variable of :math:`X` in
   :math:`R(\bar u)`, a conjunct of :math:`\varphi`
   (``_split_exclusive_projection``), :math:`E_a` implies
   :math:`R(\bar u[a/v])`. :math:`E_b` implies the conjunct
   :math:`\lnot\exists w\, (R(\bar u[w/v]) \land w \neq b)`
   (``ExcludingNegations``, the patterns of such a negated conjunct),
   hence, for :math:`w = a \neq b`, :math:`\lnot R(\bar u[a/v])`. With
   :math:`w < v` instead, for :math:`a < b`, :math:`E_b` implies
   :math:`\lnot R(\bar u[a/v])` the same way, and, for :math:`a > b`,
   :math:`E_a` implies :math:`\lnot R(\bar u[b/v])`; :math:`w > v` is
   symmetric. No world satisfies :math:`E_a` and
   :math:`E_b`: the events are mutually exclusive, their union is
   :math:`\exists X\, \varphi`, and its probability is the sum of theirs,
   which ``DisjointProjection`` computes. The proof does not depend on the
   relation of :math:`R`, which can be tuple-independent, a choice or
   deterministic, nor on the other conjuncts of :math:`\varphi`. With the
   conjunct :math:`\lnot\exists w\, \exists Y'\, (K[w/v, Y'/Y] \land w <
   v)` of ``_extremum_conjunct``, the same holds with
   :math:`\exists Y\, K` for :math:`R(\bar u)`: :math:`E_a` implies
   :math:`\exists Y\, K[a/v]`, :math:`K` being conjuncts of
   :math:`\varphi`, and, for :math:`a < b`, :math:`E_b` implies its
   negation.

   *Least value.* The conjunct added by ``_extremum_conjunct`` makes the
   query no stronger. Take a world and values of the variables, :math:`v
   = a` and :math:`Y = \bar b` among them, satisfying :math:`\varphi`. The
   values :math:`c` for which :math:`\exists Y\, K[c/v]` holds, the free
   variables being fixed, include :math:`a`, and are finite, :math:`v`
   being in a positive atom of :math:`K`, the query being range
   restricted: let :math:`m \leq a` be the least, the order compared being
   total, and :math:`\bar b'` values of :math:`Y` for which
   :math:`K[m/v, \bar b'/Y]` holds. With :math:`v = m` and
   :math:`Y = \bar b'`, :math:`K` holds and no :math:`\exists Y\, K[w/v]`
   with :math:`w < m`, so the added conjunct holds; the other conjuncts
   have neither :math:`v` nor a variable of :math:`Y`, :math:`K` being
   closed under the variables of :math:`Y`, but the comparisons with
   :math:`v`, which have no variable of :math:`Y` (both checked), and are
   unchanged; each comparison :math:`v < t` or :math:`v \leq t` holds, as
   :math:`m \leq a` and :math:`t` is a term without :math:`v` (with
   :math:`v < 2v`, the least value :math:`-1` fails where :math:`2`
   holds). These are all the conjuncts of :math:`\varphi`, which then
   holds with the added conjunct. The converse is immediate, so both
   queries have the same worlds; the greatest value is symmetric. The
   choice of :math:`v` by ``separates`` only selects a query that the
   rules lift, and plays no part in this proof. The query rewritten is
   then projected exclusively, proved above.

   *Comparisons as relations.* In a world satisfying the conjuncts
   :math:`A(t)` and :math:`B(v)` for values :math:`a` of :math:`t` and
   :math:`c` of :math:`v`, the tuples of :math:`A` and :math:`B` with
   these values are in their relations, so :math:`(a, c) \in L` exactly
   when :math:`a \lhd c`: :math:`t \lhd v` and :math:`L(t, v)` agree in
   every world and for all values satisfying the other conjuncts, and
   the rewritten query, its conjuncts being the same otherwise, has the
   same worlds. :math:`L` being deterministic, its atom has probability 1
   for its tuples and adds no dependence between atoms (Lemma 1); the
   rewritten query is lifted and checked by the rules of this page. The
   existentials pushed down by ``PushExistentialsDownConjunctionsMixin``
   are equivalences, :math:`\exists y\, (A \land B) \equiv A \land
   \exists y\, B` for :math:`y` not free in :math:`A`, whichever
   conjuncts it keeps.

   *At least k.* Take a world, the free variables being fixed, and let
   :math:`V` be the set of values :math:`a` for which :math:`\exists Y\,
   \psi(a, Y)` holds in it. :math:`A` does not depend on :math:`x`. If :math:`|V| \ge k`,
   give the :math:`i`-th least of :math:`k` values of :math:`V` to the
   :math:`i`-th variable of an order satisfying the comparisons: each
   :math:`<` and :math:`>` holds, the order of the values being total, as
   for the order comparisons above, and each :math:`\neq`, the values
   being distinct, so :math:`Q_k` holds with :math:`A`. Conversely, the
   comparison of each pair makes the :math:`k` values distinct, so
   :math:`Q_k \land A` holds only if :math:`A` holds and
   :math:`|V| \ge k`. Hence :math:`P[Q_k] = P[A \land |V| \ge k]`. :math:`A`
   shares no probabilistic relation with :math:`\psi`, so the atoms of
   :math:`A` and those of :math:`\psi` are different tuples and, by
   Lemma 1, the events :math:`A` and :math:`|V| \ge k` are independent: the
   probability is the product. The separator :math:`x` is in every
   probabilistic atom of :math:`\exists Y\, \psi`, at a common position for the
   atoms of a relation, and none is of a choice (``separates``), so the atoms for
   two values :math:`a \neq b` of :math:`x` are different tuples of
   tuple-independent relations: the events :math:`\exists Y\, \psi(a, Y)`,
   :math:`\exists Y\, \psi(b, Y)`, ... are independent (Lemma 1), with
   probabilities :math:`p_a`, those of the plan of :math:`\exists Y\, \psi`
   with :math:`x` free, the other variables being fixed. :math:`|V|` is then the sum of independent indicators of
   probabilities :math:`p_1, \dots, p_n`, and :math:`T_{i,j} =
   P[\text{at least } j \text{ of the first } i \text{ hold}]` satisfies, by
   conditioning on the :math:`i`-th, :math:`T_{i,j} = p_i T_{i-1,j-1} +
   (1 - p_i) T_{i-1,j}`, with :math:`T_{i,0} = 1` and :math:`T_{0,j} = 0`
   for :math:`j > 0`.
   :math:`T_{n,k}` is :math:`P[|V| \ge k]`. ``ThresholdProjection``
   evaluates it per group of the free variables, in :math:`O(nk)`;
   ``NaturalJoin`` multiplies it by the plan of :math:`A`. The conditions
   of the rule, the checks of the code, are exactly the hypotheses of the
   proof: the separator (independence of the values), the disjointness
   of :math:`A` (independence of :math:`A`), the copies being the same
   up to renaming (every value of :math:`x` has the same event, whose
   probabilities :math:`p_a` the one plan gives), and one comparison of
   each pair satisfied by an order (distinct values).

   ``counted_disjunction_plan`` checks the same hypotheses on the query
   before its normal forms, with :math:`A` empty: the copies the same up
   to renaming, one comparison of each pair satisfied by an order, and
   the separator :math:`x` of :math:`\psi` (every probabilistic atom has
   :math:`x`, at a common position for the atoms of one relation, and
   none is of a choice, within the disjunctions too), which is what makes
   the events :math:`\exists Y\, \psi(a, Y)` of different values
   independent, whatever the connectives of :math:`\psi`. The plan of one
   copy, lifted and checked by the rules of this page, gives the
   :math:`p_a`, and the tail above :math:`P[Q_k]`.

   *At least k or a filtered value.* In a world where :math:`R(\bar u)`
   holds for a value :math:`a` of :math:`x` satisfying :math:`\varphi`,
   :math:`A` holds, and both sides of the rewrite hold. Otherwise every
   value of :math:`x` for which :math:`R(\bar u)` holds satisfies
   :math:`\lnot\varphi`, and so :math:`R'(x, \bar v)`, the free variables
   being fixed: :math:`R(\bar u)` and :math:`R'(x, \bar v)` hold for the
   same values, so :math:`Q_k` and :math:`Q_k[R'/R]` agree, and so do both
   sides. :math:`\varphi` being deterministic, it is the same in every
   world, and :math:`R'` has, in each world, the tuples of :math:`R`
   outside :math:`\varphi` present in it, with their probabilities:
   splitting :math:`R` into :math:`R_\varphi := R \land \varphi` and
   :math:`R'`, disjoint sets of its independent tuples, gives the same
   distribution. :math:`A \equiv \exists x\, (R_\varphi(\bar u) \land
   \varphi(x))` depends on the tuples of :math:`R_\varphi` only, and
   :math:`Q_k[R'/R]` on those of :math:`R'`, :math:`R` being in no other
   atom: the two disjuncts are independent (Lemma 1), for each value of
   the free variables, and the independent union of their plans, each
   lifted and checked by the rules of this page, is exact. Without
   :math:`\varphi`, :math:`Q_k` implies :math:`\exists x\, R(\bar u) = A`.
   The plan of :math:`Q_k[R'/R]` is that of ``_at_least_plan``, in
   :math:`O(nk)` time, and :math:`R'` a selection and a difference of :math:`R` and the relations
   of :math:`\varphi`, in polynomial time.
   ``_independent_disjunction_plan`` is the independent disjunction
   above: its components have no probabilistic relation in common, so
   their events are independent (Lemma 1), and have the free variables
   of the disjunction (``_union_has_the_same_columns``), so that the
   independent union of their plans, each pure and lifted by a rule of
   this page, computes :math:`1 - \prod_i (1 - P[Q_i])` for every
   answer. Admitting the comparisons of a disjunct within its
   existentials adds no plan: they are planned, or the query declined,
   by the rules that lift the disjunct.

   *Events sharing rows.* Let the free variables be fixed. A value
   :math:`a` of :math:`z` makes :math:`E_i` hold in a world when
   :math:`C(a) \land \theta_i(a)` does. Every atom of the clauses that is
   connected to the atoms that only :math:`\theta_i` has by a variable
   other than :math:`z` is in :math:`\theta_i` (``_split_connected``), so
   :math:`C` and :math:`\theta_i` have no other quantified variable in
   common, and :math:`\exists Y\, (C(a) \land \theta_i(a)) \equiv (\exists
   Y\, C(a)) \land (\exists Y\, \theta_i(a))`: the plans of the two
   sides, with :math:`z` free, are those of :math:`c_a` and
   :math:`p_{i,a}`.

   *Different values.* :math:`z` is in every probabilistic atom of the
   clauses, at a common position for the atoms of a relation, and none is
   of a choice (``separates``, applied to the disjunction of the clauses,
   or to :math:`\psi`, for which the atoms of all the values of :math:`x`
   have :math:`z` at the same positions). The atoms of :math:`C(a),
   \theta_1(a), \dots, \theta_n(a)` and those of :math:`C(b),
   \theta_1(b), \dots, \theta_n(b)`, :math:`a \neq b`, are then
   different tuples of tuple-independent relations: the sets
   :math:`S_a = \{i : C(a) \land \theta_i(a)\}` are independent for
   different values (Lemma 1).

   *One value.* :math:`C(a), \theta_1(a), \dots, \theta_n(a)` are
   independent (Lemma 1), as no two have a probabilistic relation in
   common (``_shared_rows_plan``), or, for the events :math:`\theta(x, a)`
   of the values of :math:`x`, as :math:`x` separates them. Hence
   :math:`S_a` is empty if :math:`C(a)` does not hold, and otherwise has
   each :math:`i` with probability :math:`p_{i,a}`, independently:
   :math:`P[S_a = V] = (1 - c_a)\, [V = \emptyset] + c_a \prod_{i \in V}
   p_{i,a} \prod_{i \notin V} (1 - p_{i,a})`.

   *Recurrence.* The events that hold thanks to the :math:`j` first values
   are :math:`H_j = S_{a_1} \cup \dots \cup S_{a_j}`, and
   :math:`F_j(T) = P[H_j = T]`, with :math:`H_0 = \emptyset`. As
   :math:`S_{a_j}` is independent of :math:`H_{j-1}`, :math:`F_j(T) =
   \sum_{U \cup V = T} F_{j-1}(U)\, P[S_{a_j} = V]`. Its part in
   :math:`1 - c_{a_j}` has :math:`V = \emptyset`, :math:`U = T`. In that
   in :math:`c_{a_j}`, for :math:`U \subseteq T` the sets :math:`V` have
   :math:`T \setminus U \subseteq V \subseteq T`: the elements of
   :math:`U` are in :math:`V` or not, with probabilities of sum 1, which
   leaves :math:`\prod_{i \in T \setminus U} p_{i,a_j} \prod_{i \notin T}
   (1 - p_{i,a_j})`, the recurrence. The code makes it an event at a time:
   for the event :math:`i`, the sets with :math:`i` receive
   :math:`p_{i,a_j}` times the probability of the same sets without it,
   which keep :math:`1 - p_{i,a_j}` of theirs. A value without a row in
   the plan of :math:`C`, or an event without one for the value, has
   probability 0 and changes nothing, so the join of the plans has the rows
   needed; the events without any row never hold, and are in no :math:`T`.
   At least :math:`k` events hold when :math:`|H_m| \geq k`, all of them
   when :math:`|H_m| \geq n`.

   That the query :math:`Q_k` holds when at least :math:`k` values of
   :math:`x` satisfy :math:`\exists Y\, \psi` is proved for *At least k*
   above, without their independence, which only the tail
   :math:`T_{n,k}` needs: the recurrence replaces it.

Algorithms from the literature
   The rules of `Algorithms from the literature`_ are proved in the papers
   cited there: Dalvi and Suciu [Dalvi2012]_ for unions of conjunctive
   queries on tuple-independent databases, and Suciu et al. [Suciu2011]_
   (section 4.3.1) for the disjoint projection on probabilistic choices,
   which the disjoint separator applies to unions (its proof is above).

Inclusion–exclusion
   The weights computed by ``_formulas_weights`` from an incomplete
   containment test give the probability of the conjunction:
   :ref:`inclusion-exclusion` proves it.

Ranking
   Dalvi and Suciu prove the ranked query equivalent to the query, and its
   relations to be tuple-independent, by mapping each tuple of a relation
   to a single tuple of a single ranked relation [Dalvi2012]_
   (Proposition 4.2). ``rank_query`` keeps what the proof needs:

   * every atom of a relation has variables to rank at the same positions
     (``_ranked_variables_and_positions`` closes the set of variables to
     rank), so the ranked relations of :math:`R` partition its tuples by
     the order of their values at these positions, and keep their
     probabilities: a tuple-independent relation gives tuple-independent
     relations;
   * a probabilistic choice, a single block of exclusive tuples, is not
     split: its parts would not be independent choices. Its variables are
     not ordered (``_unordered_variables``), and declined at a ranked
     position (``_check_rankable``);
   * the atoms split are positive: each disjunct then implies the query,
     even when no atom forces its order, while a negated
     :math:`\lnot R_<(x, y)` would hold whenever :math:`x > y`;
   * the order compared is total, with equality: real numbers or strings
     (``_is_totally_ordered``), without NaN. Sets, ordered by inclusion,
     would leave the tuples of incomparable values in no ranked relation.

   A comparison of two ranked variables of a split atom
   (``_check_rankable``) has, in the disjunct of an order, the truth
   value of the comparison of their ranks, the values of the variables
   being in that order in every tuple of the ranked relation of the
   atom: replacing it by it, and simplifying the truth values
   (``SimplifyTruthValuesMixin``), is an equivalence, and so is dropping
   a false disjunct.

   The answer variables are not ordered (``verify_that_the_query_is_ranked``
   and ``_ranked_variables_and_positions`` leave out the free variables).
   Dalvi and Suciu lift the Boolean query of each answer, whose answer
   variables are constants, and rank its variables only. Rankedness is
   needed by no rule to be sound: the independent join and
   union need relations apart, the separator variable a common position
   of every two atoms of a relation (``find_separator_variables``),
   inclusion–exclusion is an identity, and
   ``different_free_variables_plan`` checks that the atoms renamed are
   different tuples. Ranking only lets them apply; a query whose answer
   variables would need it is lifted by them or declined. Nor are the
   variables of the atoms of a choice: no rule projects them but the
   disjoint projections on a choice (``_split_choice_projection``,
   ``disjoint_separator``), sound by Lemma 2 whatever their order, which
   make them free; they are never separator variables
   (``extract_probabilistic_root_variables``), nor is any variable of a
   formula with an atom of a choice, as a separator variable is in every
   probabilistic atom. An answer
   variable at a ranked position is still declined
   (``_check_rankable``): splitting the relation by the order of its
   values would order the constants.

Liftable queries that are declined
   The rules are not complete. These queries, among others, are
   polynomial but declined, and left to weighted model counting:

   * :math:`\mathit{ans}() \leftarrow R(x) \land \lnot C(x)`, with
     :math:`C` a probabilistic choice, whose probability is
     :math:`1 - \sum_a p_C(a) \prod_{b \neq a} (1 - p_R(b))`, exactly one
     tuple :math:`C(a)` being true: the atom of the choice is negated, so
     no conjunct of the choice has :math:`x` for the projections of
     `Planning non-repeating queries`_, and the Dalvi–Suciu algorithm marks
     the query ``NonLiftable``;
   * more than ``[PROBABILISTIC_SOLVER] max_answer_variables_at_a_position``, four, answer
     variables at the same position of atoms of a relation: "answer
     variables as constants" splits on all their equalities, and the
     plan of the Bell number of the branches is too deep.
   * :math:`\mathit{ans}() \leftarrow S(x, y) \land \lnot C_2(x, y)`,
     with :math:`C_2` a probabilistic choice of two columns: the
     rewriting of the negated choice would give the disjunction
     :math:`f \neq x \lor g \neq y`, which no rule selects (see
     `Preparing the query`_);
   * more than ``[PROBABILISTIC_SOLVER] max_answer_variables_at_a_position``, three, answer

The tests of the rules of `Negations and comparisons sharing relations`_
(``packages/nl_core/nl_core/probabilistic/tests/test_lifted_negation.py``) also compare
their plans with an enumeration of the possible worlds of small
databases.

Computing the plans as tensor contractions
------------------------------------------

The provenance plan of a query, its sums pushed through its joins, is
computed as relational algebra: joins materialised, then grouped and
summed. When the plan is a sum of products — joins, projections and
selections of relations annotated with probabilities, and the
projections and divisions of the lifted plans — the step
``SolveAsContractions``, a pattern walker, of the provenance solver
(``packages/nl_core/nl_core/probabilistic/sums_of_products.py``) computes
it instead as a contraction of sparse tensors, with the same answers. It
is on by default (``[PROBABILISTIC_SOLVER] contractions`` in
``config.ini``); a plan it cannot write as a contraction is computed by
relational algebra, unchanged.

A *tensor* has named axes; its entry at a tuple of values of its axes is
a non-negative real, 0 off its support. A relation annotated with
probabilities (a deterministic relation with 1) is the tensor of an axis
per column whose entry at a tuple is the tuple's probability. The
expressions of tensors (``nl_core.relational_algebra.linear_algebra.expressions``)
are NeuroLang expressions:

* :math:`F_R` (``Factor``), the tensor of a relation :math:`R`, of
  entries 1, and (``WeightedFactor``) of entries the numbers of one of
  its columns, its probabilities;
* :math:`T_1 \times \dots \times T_k` (``TensorProduct``), of axes the
  union of theirs, the product of their entries;
* :math:`\Sigma_K T` (``Contraction``), of axes :math:`K`, the sum of the
  entries of :math:`T` that agree on :math:`K`;
* :math:`\amalg_K T` (``NoisyOrContraction``), of axes :math:`K`,
  :math:`1 - \prod (1 - p)` over the entries :math:`p` of :math:`T` that
  agree on :math:`K`;
* :math:`T_1 \div T_2` (``TensorRatio``), the axes of :math:`T_2` among
  those of :math:`T_1`, the quotient at the entries of both;
* :math:`\rho_r T`, :math:`\sigma_{a=c} T`, :math:`\sigma_{a=b} T`
  (``RenameAxes``, ``SliceAxis``, ``Diagonal``): axes renamed, entries
  with axis :math:`a` equal to the constant :math:`c`, entries with axes
  :math:`a` and :math:`b` equal.

Translation
~~~~~~~~~~~

``ContractionPlan``, a pattern walker, maps a provenance plan :math:`P`
to a tensor expression :math:`T(P)`, or declines it:

=========================================================  =============================================
plan                                                       tensor
=========================================================  =============================================
deterministic relation :math:`R`                           :math:`F_R`, entries 1
probabilistic facts or choice :math:`R`, probability       :math:`F_R` on the other columns, entries
column :math:`c`                                           the column :math:`c`
provenance set :math:`R`, provenance column :math:`p`      :math:`F_R` on the other columns, entries :math:`p`
:math:`\sigma_{a=c}(P)`, :math:`\sigma_{a=b}(P)`           :math:`\sigma_{a=c} T(P)`, :math:`\sigma_{a=b} T(P)`
renaming of columns of :math:`P`                           :math:`\rho T(P)`, unless two columns merge
:math:`P_1 \bowtie P_2`, :math:`P_1 \times P_2`            :math:`T(P_1) \times T(P_2)`
:math:`\pi_K(P)`, disjoint projection :math:`\pi_K(P)`     :math:`\Sigma_K T(P)`
independent projection :math:`\pi_K(P)`                    :math:`\amalg_K T(P)`
``NaturalJoinInverse`` :math:`(P_1, P_2)`                  :math:`T(P_1) \div T(P_2)`
any other operation                                        declined
=========================================================  =============================================

A plan whose translation is a single factor, or has unnamed axes, is left
to relational algebra.

Normal form
~~~~~~~~~~~

``normal_form`` (``linear_algebra/rewrites.py``) rewrites :math:`T(P)`,
by equivalences only, into the form the backend computes: summed axes
named apart (``RenameSummedAxesApart``: each axis a contraction sums is
renamed to a name of its own, as the variables bound by a quantifier),
then renamings, slices and diagonals moved onto the factors and products
flattened (``PushAxisOperationsToFactors``). A renaming of a contraction
renames the axes it keeps only; a slice of a contraction on an axis it
sums is the contraction; a slice or a renaming of a product or a ratio is
that of each term; a diagonal of a product is the diagonal of the one
term holding both axes, and if no term holds both the expression has no
normal form and the plan is left to relational algebra.

Evaluation
~~~~~~~~~~

``ScipyTensorSolver`` (``linear_algebra/scipy_backend.py``), a pattern
walker, computes a normal form:

1. It groups the axes: the row axes and the column axes of a relation
   held by an engine's sparse view are a group each (the three columns
   of a voxel are one entity), every other axis a group of its own; each
   group's entities are numbered, by the view's index or by the values of
   the smallest factor holding the axis. It declines an expression in
   which an axis summed by a contraction is read outside it, and one of
   a factor with a missing value in an axis (relational algebra joins
   missing values with each other), with a tuple of two probabilities
   (two facts, whose noisy-or it would not compute, or two outcomes of a
   choice) or with values without an order to number them.
2. A factor is the view's sparse matrix, or its rows, sliced and tied,
   their entities encoded; a row whose entity has no number, a value
   absent from the smallest factor holding the axis, joins no row of
   that factor and is left out.
3. The terms of a product are multiplied in order, each axis no later
   term reads summed out as soon as possible: by scaling when the axes of
   one are kept axes of the other, by a dense ``einsum`` when the
   operands and the result are small (``dense_cells``), else by a sparse
   matrix product of the two laid out as kept-by-shared and shared-by-kept
   matrices.
4. A noisy-or contraction is :math:`1 - \exp(\sum \log(1 - p))` of the
   product of its terms; a ratio scales the numerator by the inverse of
   the denominator at their common entries.
5. The non-zero entries are decoded into the rows of a provenance set.

The translator declines a selection or a diagonal of a column which is
not an axis (a probability) and a naming of two columns alike. Any other
error of the step is a bug: it is logged, and the plan is computed by
relational algebra.

Magic sets restrict a stored relation with a rule (see *Restrictions of
magic sets left to the plans* below), which the plan joins: a relation
held as a sparse view is read as its matrix, and the join with the magic
predicate selects its rows in the product, without a restricted copy.

Correctness
~~~~~~~~~~~

**Proposition.** For a plan :math:`P` that is translated, the rows of
the provenance set computed from the normal form of :math:`T(P)` are the
rows of non-zero probability of the provenance set computed by
relational algebra, with the same probabilities.

*Proof.* By induction on :math:`P`, the tensor of the provenance set of
:math:`P` computed by relational algebra is the tensor :math:`T(P)`
denotes.

* A relation annotated with probabilities and its factor have the same
  entries by definition; a selection keeps the tuples whose column
  equals a constant or another column, as the slice and the diagonal keep
  those entries.
* The provenance solver computes a join as the product of the
  probabilities of the tuples it pairs, a projection as the sum of the
  probabilities of the tuples it merges, the independent projection as
  :math:`1 - \prod(1 - p)` and ``NaturalJoinInverse`` as the quotient
  (`Operations of the lifted plans`_): these are, entry by entry, the
  product, contraction, noisy-or contraction and ratio of the tensors of
  the operands. The translation follows the plan: it neither assumes the
  events disjoint or independent nor checks it; the lifted plan has
  established which (`Correctness of the plans`_).
* Renaming a summed axis apart, and moving a renaming, a slice or a
  diagonal through a product, a ratio or a contraction, give tensors of
  the same entries: a contraction binds the axes it sums, so renaming
  them consistently does not change its value, and a slice or a diagonal
  on axes that a product or a ratio carries restricts each operand that
  carries them, the others being constant along those axes.
* The backend computes the same sums in another order: grouping the
  axes of an entity is a bijection between the entities and their
  numbers; summing an axis out of an operand before multiplying is the
  distributivity of the product over the sum, valid because no later
  term reads the axis; the sparse product of the two laid-out matrices
  is, entry by entry, the sum over the shared axes of the products. Rows
  left out because an entity has no number pair with no tuple of the
  smallest factor holding the axis, so the natural join excludes them.
  For the noisy-or, :math:`1 - \prod(1 - p) = 1 - \exp(\sum \log(1 - p))`,
  an entry :math:`p = 1` giving :math:`\log 0 = -\infty` and a noisy-or
  of 1, an absent entry (:math:`p = 0`) adding :math:`\log 1 = 0`.

The relational algebra keeps rows of probability 0 that the backend may
leave out; the provenance solver filters them out of the answers in both
cases. :math:`\square`

The tests (``packages/neurolang/neurolang/frontend/tests/test_sums_of_products.py``)
solve random programs — a choice with weights of 0, facts of probability
0 and 1, deterministic relations with duplicate rows; marginals,
conditionals, pairs, constants in bodies and heads, repeated variables,
noisy-or and resampling — with contractions, with relational algebra and
by summing over every possible world, and compare the three to a relative
:math:`10^{-12}`; ``linear_algebra/tests/test_tensor_expressions.py``
tests the rewrites and the backend.

Restrictions of magic sets left to the plans
--------------------------------------------

Magic sets (``nl_core.datalog.magic_sets``) restrict a predicate to the
bindings its uses pass to it. Of a predicate defined by a stored relation,
as ``activated`` of the table of the voxels within reach of each peak,
the restriction is a rule

.. math::

   p^{a}(\bar x) \leftarrow \mathit{magic\_p}^{a}(\bar x_b) \wedge
   r(\bar x)

of the variables :math:`\bar x_b` bound by the adornment :math:`a`. A
bottom-up evaluation computes :math:`p^a` as a new relation, a copy of
the rows of :math:`r` the magic predicate keeps: 20 million rows of
``activated`` for the decoding of a mask, at each query, read by the plans
of the rules using it without the view the engine holds of :math:`r`.

``unfold_restrictions``, the last step of ``magic_rewrite``, substitutes
the body of such a rule for each use of :math:`p^a` and drops the rule
when nothing uses it any more. A rule is unfolded when it is the only rule
of :math:`p^a`, :math:`p^a` is not the goal, its head is of distinct
variables, its body is :math:`\mathit{magic\_p}^a` and one positive atom
of a deterministic relation of the extensional database, and
:math:`p^a` is not used under a negation. The use
:math:`p^a(\bar t)` becomes
:math:`\mathit{magic\_p}^a(\bar t_b) \wedge r(\bar t)`, the free
variables of the rule renamed apart and a constant or a repeated variable
of :math:`\bar t` an equality (``FlattenQueryInNonRecursiveUCQ``). The
plan of each rule then joins :math:`r` with the magic predicate as it
joins any relation: relational algebra as a join, the contractions as a
product with the matrix of the view of :math:`r`, which selects its rows
without copying them.

**Proposition.** The program with the restrictions unfolded has the
answers of the program rewritten by magic sets.

*Proof.* :math:`p^a` is defined by one rule whose body uses neither
:math:`p^a` nor any predicate defined in terms of it (its atoms are a magic
predicate, defined from the bodies of the rules using :math:`p^a`, left of
them, and a stored relation), so in every model of the program
:math:`p^a(\bar t)` holds exactly when
:math:`\exists \bar y\, \mathit{magic\_p}^a(\bar t_b) \wedge r(\bar t)`,
:math:`\bar y` the variables of the body not in the head, none here.
Replacing a positive atom by a formula equivalent to it in every model
leaves the minimal model of a stratified program unchanged, and the uses
under negation, which would change the strata, are not replaced. A
probabilistic rule using :math:`p^a` joins the same deterministic tuples
with its probabilistic atoms: the probabilities of its answers are the
same. :math:`\square`

The tests (``packages/nl_core/nl_core/datalog/tests/test_magic_sets.py``)
compare the answers of the rewritten programs with those of the programs
without magic sets: restrictions bound by a relation, by a constant, by
a repeated variable, used twice; a restriction under negation, of a
recursive predicate and the goal are kept. Of a probabilistic query, the
plan reads the view and has the answers of relational algebra
(``test_sums_of_products.py``).

Query-restricted grounding of CP-Logic programs
-----------------------------------------------

The solvers of ``nl_core.probabilistic.cplogic`` (the ProbLog translation
and the graphical model), which are not among those of
:class:`~neurolang.frontend.NeurolangPDL`, ground the program. For the
query :math:`Q(\bar t)`, ``get_query_reachable_predicates`` keeps the
predicates :math:`R` that :math:`Q` reaches through the antecedents of the
rules of the intensional database (negated atoms included), and
``ground_cplogic_program_for_query`` and ``cplogic_to_problog(cpl,
query_pred)`` ground and translate only the facts, choices and rules of
:math:`R`.

**Proposition.** The probability of :math:`Q(\bar a)` in the restricted
program is that in the program.

*Proof.* The rules of :math:`R` have all their body atoms in :math:`R`, so
the truth of an atom of :math:`R` in a possible world depends only on the
probabilistic facts and choices of :math:`R` and on the rules of :math:`R`.
The facts and choices of the other predicates are independent of those of
:math:`R` (tuple-independence, and a choice is one block), so summing the
weight of the worlds over them gives 1 and does not change the
probability of any event on :math:`R`. :math:`\square`

The tests (``cplogic/tests/test_grounding.py``, ``test_problog.py``) compare
the restricted groundings and the probabilities with those of the whole
program, with unreachable predicates and chains of rules.

References
----------

.. [Chavira2008] M. Chavira and A. Darwiche. *On probabilistic inference by
   weighted model counting*. Artificial Intelligence, 172(6–7), 772–799,
   2008.

.. [Dalvi2007] N. Dalvi and D. Suciu. *Efficient query evaluation on
   probabilistic databases*. The VLDB Journal, 16(4), 523–544, 2007.

.. [Dalvi2012] N. Dalvi and D. Suciu. *The dichotomy of probabilistic
   inference for unions of conjunctive queries*. Journal of the ACM,
   59(6), 1–87, 2012.

.. [Darwiche2011] A. Darwiche. *SDD: A new canonical representation of
   propositional knowledge bases*. In Proceedings of the 22nd International
   Joint Conference on Artificial Intelligence (IJCAI), 819–826, 2011.

.. [DeRaedt2007] L. De Raedt, A. Kimmig and H. Toivonen. *ProbLog: A
   probabilistic Prolog and its application in link discovery*. In
   Proceedings of the 20th International Joint Conference on Artificial
   Intelligence (IJCAI), 2462–2467, 2007.
   https://www.ijcai.org/Proceedings/07/Papers/396.pdf

.. [Fierens2015] D. Fierens, G. Van den Broeck, J. Renkens, D. Shterionov,
   B. Gutmann, I. Thon, G. Janssens and L. De Raedt. *Inference and
   learning in probabilistic logic programs using weighted Boolean
   formulas*. Theory and Practice of Logic Programming, 15(3), 358–401,
   2015. https://arxiv.org/abs/1304.6810

.. [Fink2014] R. Fink and D. Olteanu. *A dichotomy for non-repeating
   queries with negation in probabilistic databases*. In Proceedings of
   the 33rd ACM SIGMOD-SIGACT-SIGART Symposium on Principles of Database
   Systems (PODS), 144–155, 2014.

.. [Fink2016] R. Fink and D. Olteanu. *Dichotomies for queries with
   negation in probabilistic databases*. ACM Transactions on Database
   Systems, 41(1), 1–47, 2016.

.. [Mantadelis2010] T. Mantadelis and G. Janssens. *Dedicated tabling for a
   probabilistic setting*. In Technical Communications of the 26th
   International Conference on Logic Programming (ICLP), LIPIcs 7,
   124–133, 2010. https://doi.org/10.4230/LIPIcs.ICLP.2010.124

.. [Nafar2025] A. Nafar, K. B. Venable and P. Kordjamshidi. *Reasoning over
   uncertain text by generative large language models*. In Proceedings of
   the AAAI Conference on Artificial Intelligence, 2025. arXiv:2402.09614.

.. [Olteanu2009] D. Olteanu and J. Huang. *Secondary-storage confidence
   computation for conjunctive queries with inequalities*. In Proceedings
   of the 2009 ACM SIGMOD International Conference on Management of Data,
   389–402, 2009.

.. [Olteanu2009b] D. Olteanu, J. Huang and C. Koch. *SPROUT: Lazy vs.
   eager query plans for tuple-independent probabilistic databases*. In
   Proceedings of the 25th IEEE International Conference on Data
   Engineering (ICDE), 640–651, 2009.

.. [Re2009] C. Ré and D. Suciu. *The trichotomy of HAVING queries on a
   probabilistic database*. The VLDB Journal, 18(5), 1091–1116, 2009.

.. [Suciu2011] D. Suciu, D. Olteanu, C. Ré and C. Koch. *Probabilistic
   Databases*. Synthesis Lectures on Data Management. Morgan & Claypool,
   2011.

.. [Suciu2020] D. Suciu. *Probabilistic databases for all*. In Proceedings
   of the 39th ACM SIGMOD-SIGACT-SIGAI Symposium on Principles of Database
   Systems (PODS), 19–31, 2020.

.. [VanEmden1976] M. H. van Emden and R. A. Kowalski. *The semantics of
   predicate logic as a programming language*. Journal of the ACM, 23(4),
   733--742, 1976. https://doi.org/10.1145/321978.321991

.. [Vennekens2009] J. Vennekens, M. Denecker and M. Bruynooghe. *CP-logic:
   A language of causal probabilistic events and its relation to logic
   programming*. Theory and Practice of Logic Programming, 9(3), 245–308,
   2009.

.. [Vlasselaer2015] J. Vlasselaer, G. Van den Broeck, A. Kimmig, W. Meert and
   L. De Raedt. *Anytime inference in probabilistic logic programs with
   Tp-compilation*. In Proceedings of the 24th International Joint
   Conference on Artificial Intelligence (IJCAI), 1852–1857, 2015.
   https://ijcai.org/proceedings/2015/263

.. [Vlasselaer2016] J. Vlasselaer, G. Van den Broeck, A. Kimmig, W. Meert and
   L. De Raedt. *Tp-compilation for inference in probabilistic logic
   programs*. International Journal of Approximate Reasoning, 78, 15–32,
   2016. https://doi.org/10.1016/j.ijar.2016.06.009

[Zanitti2023]_ is listed in :doc:`ontologies`.
