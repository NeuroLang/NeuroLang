Datalog: A Rule-Based Query Language for NeuroLang
====================================================

NeuroLang reads Datalog: rules written with ``:-`` (implication), close to
the logical core of the system.

Every example of this tutorial runs in the REPL (:doc:`repl`), in the
browser or in ``neurolang-query -i --engine neurosynth``: type it at the
prompt, or follow *Run in the browser REPL* under it. An example that uses
the rules of earlier ones has no such link: type the earlier ones first.

This tutorial builds a Bayes Factor decoding example step by step.

The full program we will build, on the studies of Neurosynth and the
Destrieux atlas (it takes about 20 s):

.. nl-repl::

    activates(s, r) :- destrieux_activated(r, s)
    region(r) :- destrieux(r, x)

    active_region(r) :- region(r), selected_study(s), activates(s, r)
    region_probability(r, p_r) :- PROB[active_region(r)] = p_r

    mentioned_term(t) :- term(t), selected_study(s), mentions(s, t)
    term_probability(t, p_t) :- PROB[mentioned_term(t)] = p_t

    cooccurrence(r, t) :-
        region(r), term(t), selected_study(s),
        activates(s, r), mentions(s, t)
    joint_probability(r, t, p_rt) :- PROB[cooccurrence(r, t)] = p_rt

    bayes_factor(r, t, bf) :-
        joint_probability(r, t, p_rt),
        region_probability(r, p_r),
        term_probability(t, p_t),
        (bf == (p_rt / p_r) / ((p_t - p_rt) / (1.0 - p_r)))

    ans(r, t, bf) :- bayes_factor(r, t, bf), (r == 'R G oc temp lat fusifor')

.. contents:: Contents
   :local:
   :depth: 2


Part 1: The Bayes Factor Problem
==================================

1.1 What We Are Computing
--------------------------

Given a set of brain-imaging studies, each reporting activation peaks in some
anatomical region and associated with cognitive terms, we want to find which
terms are specifically associated with the **right fusiform gyrus**.

The Bayes Factor quantifies the evidence:

.. math::

   \mathrm{BF}(r, t) =
   \frac{P(T{=}t \mid R{=}r)}{P(T{=}t \mid R{\neq}r)}
   =
   \frac{P(R,T)/P(R)}{(P(T) - P(R,T))/(1 - P(R))}

where :math:`P(R,T)` is the joint probability that a randomly chosen study
activates region :math:`R` and mentions term :math:`T`,
:math:`P(R)` is the marginal probability of activating :math:`R`, and
:math:`P(T)` of mentioning :math:`T`.

We will compute all three probability distributions as Datalog rules, then
combine them with arithmetic to produce :math:`\mathrm{BF}` — all inside
NeuroLang with zero post-hoc pandas computation.

1.2 The Data
-------------

The program uses four relations of the ``neurosynth`` engine (``.predicates``
lists them all, with their columns):

``study(study_id)``
    The 14 371 studies of Neurosynth, by PubMed id.
``mentions(study_id, term)``
    The terms each study mentions (TF-IDF above 0.03).
``term(term)``
    The terms of Neurosynth's vocabulary.
``selected_study(study_id)``
    A uniform probabilistic choice over the studies (see Part 5).

and two it defines from the Destrieux atlas, the anatomical regions and the
studies whose peaks fall in them:

.. nl-repl::

    activates(s, r) :- destrieux_activated(r, s)
    region(r) :- destrieux(r, x)

The REPL answers ``defined activates/2`` and ``defined region/1``: the
rules stay in the session, and the examples below use them. The region we
look at is ``'R G oc temp lat fusifor'``, the right fusiform gyrus in the labels of
the atlas, which 2 836 of the studies activate.


Part 2: Datalog Preliminaries
===============================

2.1 Predicates as Relations
----------------------------

A **predicate** in Datalog names a relation — it is the equivalent of a table
name in SQL.  A predicate is written as an identifier
followed by parenthesised arguments:

.. code-block:: neurolang

    region(x)
    study(s)
    activates(s, r)

``region(x)`` refers to the ``region`` EDB (extensional database) relation.
Arguments are **variables** — they bind to columns of the relation. A
predicate is used with as many arguments as its relation has columns, one
for each: ``activates(s)`` on the two columns of ``activates`` is an error,
not the first column. ``_`` stands for a column that is not used.

2.2 Rules and the ``:-`` Operator
-----------------------------------

A Datalog **rule** has the form:

.. code-block:: neurolang

    head(x, y, ...) :- body1(x, z), body2(z, y), ...

which reads **"head holds if body1, body2, ... all hold"**.  The ``:-``
operator is logical implication — it is Datalog's only means of defining
new predicates.

Variables that appear in the head must also appear in the body (the
*range-restriction* property).  Variables used only in the body are
existentially quantified.  Such a variable may be in one disjunct only of a
disjunction (see below): in ``uses(x) :- tool(x) | traverses(x, y, h)``,
``y`` and ``h`` need no value for a ``tool``.  Not so when the head has an
aggregate, which reads a value once per binding of the body: there each
disjunct binds the variable, or it is quantified with ``exists``.

A body may be a **disjunction**, written ``|`` (or ``∨``); ``,`` binds tighter
than ``|``, and parentheses group:

.. code-block:: neurolang

    uncinate(x, h) :-
        (traverses(x, 'orbitofrontal_gyrus', h)
         | traverses(x, 'middle_frontal_gyrus', h)
         | traverses(x, 'inferior_frontal_gyrus', h)),
        endpoint_in(x, e, 'temporal', h).

stands for three rules, one per disjunct.  Each disjunct must bind the
variables of the head, and those of its negated atoms.  ``a(x), b(x) | c(x)``
is ``(a(x), b(x)) | c(x)``, also in ``exists(x; a(x), b(x) | c(x))``.  A
comparison is a formula of its own, so that
values are alternatives of a variable::

    ans(i, t) :- cogat_term(i, t), (t == 'motor execution' | t == 'motor planning')

It is written in a body with or without parentheses: ``b(x), x < 3`` is
``b(x), (x < 3)``.  Parentheses are needed after ``~``, as in ``~(x < 3)``,
and on a side of the ``//`` of a rule, as in ``a(x) // (x < 3)``.

.. note::

   Inside the brackets of ``PROB``, ``MARG``, ``EXPECT``, ``EXPECT_NORM``
   and ``REL_RISK``, a disjunction goes in parentheses:
   ``PROB[(a(x) | b(x))] = p`` is the probability of ``a(x) | b(x)``.
   A conditional probability is written with ``//``; ``PROB[a(x) | b(x)]``,
   which could be read as one, is refused.

A predicate without arguments, such as the event of a probabilistic query,
may be written without parentheses: ``event`` is ``event()``, in a head
(``event :- a(x), ~b``), in a body, and inside ``PROB[...]``, ``EXPECT[...]``
and ``exists(...)``, as in ``ans(p) :- PROB[event] = p``. A fact is written
``event.`` with its dot. ``ans()``, the head of a probabilistic rule
(``event() :: 0.3 :- b(x)``) and ``RESAMPLE[...]`` keep their parentheses.

2.3 The Query Predicate — ``ans(...)``
----------------------------------------

The special predicate ``ans(...)`` marks a **query**. The REPL runs it as
soon as it is entered and shows its answer as a table:

.. nl-repl::
    :norun:

    ans(x) :- region(x)

A rule without ``ans`` only defines a relation, for the queries to come.

A submission can hold several queries, each with a name in brackets,
``ans[name](...)``; the REPL shows each answer under its name (the page in
the browser, in a tab each), and ``.view`` shows them all at once, as one
image per query, with the networks and streamlines of the others.  A query
with nothing to draw, a table of terms beside regions, is left out of the
view, which says so:

.. code-block:: neurolang

    ans[left](x, y, z) :- activation(x, y, z, 'left hemisphere')
    ans[tract](s) :- uncinate(s, 'left')
    ans[network](r1, r2, p) :- coactivation(r1, r2, p)

The queries of a submission have each a name: ``ans`` stands for the one
without brackets, and two queries cannot share a name. They are solved
together, which is faster than one after the other when they share
predicates; see :ref:`several-queries`. In Python, a program's queries are
returned by ``execute_datalog_program`` (:doc:`tutorial_python`).

2.4 Variables
--------------

Variables are written as identifiers (letters, digits, underscores).  Unlike
Prolog, NeuroLang's text Datalog does **not** distinguish variables from
constants by case — the same identifier can be used in predicate position
(functor) or argument position (variable) and context determines its role:

.. code-block:: neurolang

    region(r)        % r is a variable in argument position
    term(t)          % t is a variable in argument position
    Region(R)        % upper-case identifiers work the same way
    bigger(x, y) :- size(x, a), size(y, b), (a > b).

Note that in ``bigger``, ``x`` and ``y`` are bound by the ``size`` atoms:
a comparison alone cannot bind a head variable (range restriction, §2.2).

For clarity, convention uses short lowercase names for variables that
correspond to columns (``r`` for region, ``t`` for term, ``s`` for study).

To ignore a column, use a variable name that appears only once (the engine
creates a fresh anonymous variable for each unique name):

.. code-block:: neurolang

    ans(r) :- activates(_study, r).

Here ``_study`` appears only once and is treated as a wildcard.

2.5 Constants and Strings
--------------------------

Constants are written inline:

.. code-block:: neurolang

    ans(x) :- region(x), (x == 'R G oc temp lat fusifor').

String literals use single quotes ``'...'``.  Numeric constants are written
directly: ``42``, ``3.14``.  The ``==`` operator tests equality and works for
both strings and numbers (see Part 8 for more comparisons).

``:=`` names a constant, or a function:

.. code-block:: neurolang

    threshold := 0.3
    double(x) := x * 2
    ans(x) :- size(x, a), (a > double(threshold)).

The name holds in the whole program, wherever it is written, in the modules
it imports, and in the programs after it, until another ``:=`` changes it (in
the REPL, a program with a query keeps its names, as its rules, to itself); a
rule keeps the value it was written with, and a module that has its own ``:=``
of the name uses that one.  A module does not see a value computed from what
it defines itself.  The name is then no longer a
variable of the rules, except as the ``x`` of ``count(x)`` or of another
aggregate; a rule that names it in its head and in its body, as a variable
would be, gives a warning.  So does a name without a value in equalities alone,
``region(x), (x == threshhold)``: it is a variable, and this equality filters
nothing.  An argument of a fact is a value, not a name.  A
name has one value in a program, and a predicate cannot be given one.  It can
be the probability of a fact, ``threshold::p('a')``.


.. _datalog-doc-comments:

2.6 Comments and Documentation
-------------------------------

A ``%`` starts a comment, to the end of the line, unless it is in a string,
an IRI or a name in backticks.
A block of lines starting with ``%%`` right before a rule or a
fact documents its predicate.  Its first line may give the signature of the
predicate, the names of its arguments and, after a ``:``, their sorts; the
other lines are its description:

.. code-block:: neurolang

    %% uncinate(x: streamline, h: hemisphere)
    %% The uncinate fasciculus: streamlines joining the orbitofrontal
    %% cortex to the anterior temporal lobe through the temporal stem,
    %% in hemisphere h.
    uncinate(x, h) :- ...

Without a signature, the whole block is the description.  The engine keeps
the documentation (see :doc:`tutorial_python` for it in Python): the
query assistant and the REPL's ``.predicates`` show it, and a column of the
sort ``streamline`` is drawn as streamlines by ``.view``.  The rules are:

* The block must be right before the statement: a block followed by a blank
  line, a ``%`` comment or nothing is a comment, as a header of a file.  A
  ``%%`` after the start of a line, or inside a rule, is a comment too.
* It documents the predicate of the rule, fact, probabilistic fact or
  choice, or ``name := ...`` statement after it, and the following rules of
  that predicate need none; it documents nothing before a query or a
  command.
* The signature is the first line only if it reads ``name(...)`` with the
  name of that predicate, and then it must give its number of arguments.
  Each argument is a column: the three columns of a voxel are written
  ``i: voxel, j: voxel, k: voxel``.
* The blocks of a predicate add up: their descriptions follow one another,
  each once, and the arguments of the last signature are kept.
* The documentation follows the scopes of the program, as its rules do:
  that of a rule defined in ``with nl.scope:``, or in the REPL's session
  that ``.clear`` empties, goes with it.  A module imported with
  ``.import`` documents its predicates as the program does.
* The documentation of a predicate in the program wins over its
  description in the engine's configuration.

``.document(name, "description")`` in a program documents a predicate too.


Part 3: Predicates and Simple Rules
=====================================

3.1 The Bayes Factor Relations
-------------------------------

The Bayes Factor problem needs two binary relations, three unary ones and
one probabilistic choice, of the engine or defined in 1.2:

.. code-block:: neurolang

    study(s)                % s is a study identifier
    region(r)               % r is an anatomical region name
    term(t)                 % t is a cognitive term name
    activates(s, r)         % study s activates region r
    mentions(s, t)          % study s mentions term t
    selected_study(s)       % s is a probabilistically chosen study

``selected_study`` is a **probabilistic predicate** — it is not a regular
relation but a uniform probabilistic choice over studies (see Part 5).

3.2 Simple Unary Rules
-----------------------

The first step in the Bayes Factor program defines intermediate unary
predicates that flatten the existential study quantifier:

.. code-block:: neurolang

    active_region(r) :- region(r), selected_study(s), activates(s, r).

This reads: *r is an active region if there exists a study s such that s is
selected and s activates r*.  The variable ``s`` appears only in the body —
it is existentially quantified away.

In Datalog notation:

.. math::

    \mathtt{active\_region}(r) \leftarrow
        \mathtt{region}(r) \land
        \mathtt{selected\_study}(s) \land
        \mathtt{activates}(s, r)

Similarly for terms:

.. code-block:: neurolang

    mentioned_term(t) :- term(t), selected_study(s), mentions(s, t).


Part 4: Multi-Variable Rules
==============================

4.1 Compound Rules with Multiple Variables
-------------------------------------------

To compute the joint distribution we need a **binary** relation —
``cooccurrence(region, term)`` — that links each study's region and term:

.. code-block:: neurolang

    cooccurrence(r, t) :-
        region(r), term(t), selected_study(s),
        activates(s, r), mentions(s, t).

This creates:

.. math::

    \mathtt{cooccurrence}(r, t) \leftarrow
        \mathtt{region}(r) \land \mathtt{term}(t) \land
        \mathtt{selected\_study}(s) \land
        \mathtt{activates}(s, r) \land \mathtt{mentions}(s, t).

The head variables ``r`` and ``t`` are bound by the first two body
predicates.  ``s`` appears only in the body and is existentially quantified.

4.2 Conjunction in the Body
-----------------------------

Multiple conditions in a rule body are joined with commas ``,`` (or the
``&`` operator, which is a synonym):

.. code-block:: neurolang

    cooccurrence(r, t) :-
        region(r) & term(t) & selected_study(s) &
        activates(s, r) & mentions(s, t).

Both forms are equivalent.  The comma form is more common in Datalog
literature.

In the Bayes Factor program, the three intermediate deterministic rules
are passed as a single program string:

.. code-block:: neurolang

    active_region(r) :- region(r), selected_study(s), activates(s, r).
    mentioned_term(t) :- term(t), selected_study(s), mentions(s, t).
    cooccurrence(r, t) :-
        region(r), term(t), selected_study(s),
        activates(s, r), mentions(s, t).


Part 5: Probabilistic Queries
===============================

Now we introduce probability — the core of the Bayes Factor computation.

5.1 The Probabilistic Choice
-----------------------------

Probabilistic queries need a predicate that is a probabilistic choice over
the studies. The ``neurosynth`` engine has one, ``selected_study``: each of
its :math:`N` studies is the selected one with probability :math:`1/N`, and
exactly one is selected in each possible world. ``selected_study(s)`` can
appear in rule bodies, and PROB and MARG compute probabilities over it. A
choice of your own can be written in Datalog (10.6); the engine's comes
from its configuration (:doc:`engine_configuration`).

5.2 PROB — Marginal Probability
---------------------------------

The ``PROB[pred(x, ...)] = p`` body predicate computes the marginal
probability of a predicate after marginalising over all unbound variables:

.. code-block:: neurolang

    region_probability(r, p_r) :- PROB[active_region(r)] = p_r.

This binds ``p_r`` to :math:`P(\mathtt{active\_region}(r))` —
the fraction of selected studies that activate region ``r``.

A bracket is compared directly when its value is not needed:
``PROB[active_region(r)] > 0.3`` is ``PROB[active_region(r)] = p, p > 0.3``,
with any comparison, on either side (``0.3 < PROB[...]``) and between two
brackets, and so are ``MARG``, ``PROB[COUNT(x; ...) >= k]``, ``EXPECT``,
``EXPECT_NORM`` and ``REL_RISK`` (below). What cannot happen has no
probability, so it has no row: ``PROB[a(x)] < 0.3`` keeps only the ``x`` that
can happen, and ``PROB[a(x)] == 0`` never holds.

The equivalent in the Bayes Factor program:

.. code-block:: neurolang

    region_probability(r, p_r) :- PROB[active_region(r)] = p_r.
    term_probability(t, p_t) :- PROB[mentioned_term(t)] = p_t.
    joint_probability(r, t, p_rt) :- PROB[cooccurrence(r, t)] = p_rt.

A conditioning filter can be added with ``//`` (``|`` is a disjunction,
not a conditioning, see 2.2):

.. code-block:: neurolang

    ans(r, p) :- PROB[active_region(r) // mentioned_term('face')] = p.

This computes the conditional probability
:math:`P(\mathtt{active\_region}(r) \mid \mathtt{mentioned\_term}(\mathit{face}))`,
i.e. the fraction of the studies mentioning *face* that activate ``r``.
Either side of ``//`` may be a conjunction, in parentheses or not:
``PROB[(a(x, s), (x < y)) // (b(s), c(s))] = p`` is
``PROB[a(x, s), (x < y) // b(s), c(s)] = p``.

What has probability 0 is not in the answer: there is no row with ``p`` 0
for a region that no selected study activates, nor for an event and a
condition that exclude each other. A rule that uses ``p`` has no row for it
either, even if the rule does not return ``p``. A probability that is 0 only
up to the rounding of floating-point numbers may keep a row, of some 1e-16.

A condition without any probabilistic atom holds in every possible world and
changes no probability: ``PROB[a(s) // c(s)]``, with ``c`` a plain relation, is
``PROB[a(s), c(s)]``, that *some* ``s`` with ``c`` has ``a``. The engine warns
of it. For a randomly chosen ``s``, write its probabilistic choice after
``//``: ``PROB[a(s) // chosen(s), c(s)]``.

5.2.1 PROB[COUNT] — Probability of a Count
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``PROB[COUNT(x; a(g, x)) >= k] = p`` is the probability that ``a(g, x)``
holds for at least ``k`` values of ``x``. The comparison is any of ``>=``,
``>``, ``==``, ``!=``, ``<``, ``<=``, with the count on either side
(``2 <= COUNT(x; a(g, x))``); ``k`` is an integer. ``COUNT`` holds the
event it counts, after ``;`` as in ``exists(x; a(x))`` (a disjunction goes in
parentheses: ``PROB[COUNT(x; (a(x) | b(x))) >= 2]`` counts the values of
``a`` or ``b``), and ``//`` conditions as in ``PROB``. In a possible world,
the count is the number of distinct values :math:`x` for which :math:`a(g, x)`
holds, and the answer is

.. math::

    P[N_g \,\theta\, k], \qquad
    N_g = \big|\{x : a(g, x) \text{ holds}\}\big|,

with one row per group :math:`g`, the variables of ``a`` that occur
elsewhere in the rule, as for ``PROB``; the other variables of ``a`` are
projected, as in ``PROB`` too: :math:`x`
counts the values for which *some* value of the others makes the event
hold.

.. nl-repl::

    0.9 :: seen('u', 1).
    0.6 :: seen('u', 2).
    0.3 :: seen('u', 3).
    0.5 :: seen('v', 1).
    0.5 :: seen('v', 2).
    ans[two_or_more](g, p) :- PROB[COUNT(x; seen(g, x)) >= 2] = p
    ans[exactly_one](g, p) :- PROB[COUNT(x; seen(g, x)) == 1] = p
    ans[fewer_than_two](g, p) :- PROB[COUNT(x; seen(g, x)) < 2] = p

For ``u``, the distribution of the count is :math:`P(0) = 0.028`,
:math:`P(1) = 0.306`, :math:`P(2) = 0.504`, :math:`P(3) = 0.162`, so the
three answers are 0.666, 0.306 and 0.334; for ``v``, :math:`P(0, 1, 2) =
0.25, 0.5, 0.25` give 0.25, 0.5 and 0.75.

**What it counts.** The count includes the worlds where no value holds:
``COUNT(x; a) < k`` is :math:`1 - P[N_g \ge k]`, :math:`N_g = 0` included
(for ``k`` greater than 0). This differs from SQL's ``HAVING``, whose
groups are those with at least one row. A group has a row when ``a`` has an
answer of positive probability for it, knowing the condition where there is
one, and the comparison a positive probability; the others have none, as for
``PROB``. Without a group variable there is one
group, which always exists: an event with no possible row has the count 0
with probability 1. A row of a comparison that is a
complement (``<``, ``<=``, ``==``, ``!=``) may have a value off by the
rounding of floating-point numbers, also where the exact one is 0.

**Knowing a count.** What is known can be any comparison of the count of the
same event. With the facts above, :math:`P[N_g \ge 2 \mid N_g \ge 1]` is

.. nl-repl::

    ans[two_given_one](g, p) :- PROB[COUNT(x; seen(g, x)) >= 2 // COUNT(x; seen(g, x)) >= 1] = p

which gives :math:`0.666 / 0.972 = 0.685` for ``u`` and
:math:`0.25 / 0.75 = 0.333` for ``v``. The names of the variables and the
order of the conjuncts of the two events may differ; an event not found to be
equivalent is refused. Another event is known with ``exists``, as in
``PROB[COUNT(x; a(x)) >= 2 // exists(y; b(y))] = p``. A condition of
probability at most ``min_condition_probability`` (``config.ini``), even if
possible, gives no row.

A projected variable that what is known shares with the event is the same in
both, as in ``PROB``: with ``chosen`` a probabilistic choice of one ``s``,
``PROB[COUNT(x; a(s, x)) >= 2 // chosen(s), c(s)] = p`` counts the ``x`` of
the chosen ``s``, knowing that it has ``c``. It is the count of
``a(s, x), chosen(s), c(s)`` knowing ``chosen(t), c(t)``: the pairs counted
are those where both hold of the same ``s``, and that some ``s`` is known does
not depend on its name. ``EXPECT[COUNT(x; a(s, x)) // chosen(s), c(s)]``
is read alike.

**Correctness.** The count is the sum of the indicators :math:`I_a` of
:math:`a(g, x{=}a)`. When the indicators are independent, :math:`T_{i,j}`,
the probability that at least :math:`j` of the first :math:`i` hold,
satisfies, by conditioning on the :math:`i`-th,
:math:`T_{i,j} = (1 - p_i)\, T_{i-1,j} + p_i\, T_{i-1,j-1}` with
:math:`T_{i,0} = 1` and :math:`T_{0,j} = 0` for :math:`j > 0`, and
:math:`P[N_g \ge k] = T_{n,k}` takes :math:`O(nk)` time for the
:math:`n` values, the Poisson-binomial tail, for any ``k``. The other
comparisons are complements of it,

.. math::

    P[N > k] = T_{k+1}, \quad P[N < k] = 1 - T_k, \quad
    P[N \le k] = 1 - T_{k+1}, \quad P[N = k] = T_k - T_{k+1}, \quad
    P[N \ne k] = 1 - T_k + T_{k+1},

with :math:`T_j = 1` for :math:`j \le 0`; :math:`T_1` is the probability
that ``a`` holds for some ``x``, which needs no count.

**When the indicators are independent.** The event is rewritten, as the
``HAVING COUNT(*) >= k`` of Ré and Suciu [Re2009]_ is, into the query with
``k`` copies of ``a`` for pairwise different values of ``x``,

.. code-block:: neurolang

    q(g, PROB) :- a(g, x1), a(g, x2), ..., a(g, xk), (x1 != x2), ...

for which the lifted solvers have a plan when ``x`` is a *separator*
variable of ``a``: it is in every probabilistic atom, none of which is a
choice, so different values of ``x`` use different tuples and the events
are independent (see :ref:`probabilistic-lifting`, *At least k*). Write
the count with ``COUNT``, not as this self-join: written by hand, the
query is still lifted, but from ``k = 3`` it does not reach the
:math:`O(nk)` plan of ``COUNT`` (for ``k = 3``, 0.39 s for 1000 tuples
and 20 s for 10000, against about 0.1 s). The event can have deterministic atoms, comparisons, constants, variables
projected in each copy (``exists(y; a(x, y))``, or ``a(x, y)`` with ``y``
nowhere else), and conjuncts of other relations that do not depend on
``x``; so can a probabilistic choice with independent tuples of what is
chosen, as in ``PROB[COUNT(x; sel(s), inside(s, x)) >= 2]``, whose count is
that of the chosen ``s``. Declined by the lifted solvers, and answered by
model counting on the default engine (the right probability, in a time
exponential in ``k``), are an event in which ``x`` is not a separator,
such as :math:`\exists y\, (R(x) \land S(x, y) \land T(y))`, whose events
share ``T``, a disjunction (``k`` is then at most 4), and a conditioning
that shares a relation with the event. With the lifted solvers only they
are an error. A disjunction of values of one
variable, as ``(g == 'a' | g == 'b')``, is a relation and has no such
bound, and nor do one rule per value, as ``v('a') :- ...`` and ``v('b') :-
...``, which are lifted as one rule. For a probabilistic choice alone, a world has at most one
tuple: the count is 0 or 1, and its probability of at least 2 is 0.
The number ``k`` is at most about 19: the query has
:math:`k` copies and :math:`k (k - 1) / 2` comparisons, and the lifting
transformations, which recurse on the conjuncts, bear 200 of them; its
preparation takes some 1 s at ``k = 10`` and 10 s at ``k = 20``, whatever
the data, the rest, :math:`O(nk)`, being linear in the data.

**Comparing two counts.** The count can be compared with another count,
with the same comparisons, for the probability that one event holds for more
values than another in the same possible world:

.. code-block:: neurolang

    ans(p) :- PROB[COUNT(x; a(x)) > COUNT(y; b(y))] = p
    ans(p) :- PROB[COUNT(x; a(x)) > COUNT(y; b(y)) // c(z)] = p

With two trials of one drug and one of another, each succeeding half of the
time, the first succeeds in more trials with probability 0.5:

.. nl-repl::

    0.5 :: succeeds('x', 't1').
    0.5 :: succeeds('x', 't2').
    0.5 :: succeeds('y', 't3').
    ans(p) :- PROB[COUNT(t; succeeds('x', t)) > COUNT(t; succeeds('y', t))] = p

This is not the probability that ``x`` succeeds and ``y`` does not, which is
0.375 here. Each count has its own counted and projected variables, except
that a projected variable that what is known has too is one, as above, and the
variables of the counts that occur elsewhere in the rule group the answer.
The counts may use the same facts, which are then the same in both: nothing
is assumed independent. What is known after ``//`` is an event, not a count.

When both counts group by the same variables, a group has one of the two
events at least, and the other may count 0. A tuple of
probability 0 does not exist: it makes no group. When the variables of one count
are among those of the other, the groups are those of the latter: with
``a(g, x)`` and ``b(g, h, y)``, a ``g`` that only ``a`` has gets no row.
Otherwise, as with ``r(g, h, x)`` and ``q(h, k, y)``, the groups are the
join of those of both events, and a group of one with no match in the other
gets no row. Without a group variable the one group exists even if both
events are empty. How it is computed, and its cost, are in
:doc:`probabilistic_lifting`, *Comparing two counts*.

Counting values chosen by a probabilistic choice, such as the studies of
``selected_study``, is better done before the probability: the count is
then a function of the selected study,

.. code-block:: neurolang

    n_terms(s, n) :- AGGREGATE[s](mentions(s, t) @ count(t)) = n
    many(s) :- n_terms(s, n), (n >= 10), selected_study(s)
    ans(p) :- PROB[many(s)] = p

and ``COUNT`` counts uncertain tuples, such as the probabilistic facts of
a relation of coverages:

.. code-block:: neurolang

    ans(label, p) :- PROB[COUNT(s; schaefer400_covered(label, s)) >= 10] = p

5.2.2 REL_RISK — Relative Risk
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``REL_RISK[a // b] = r`` is the relative risk of the event ``a`` given the event
``b``: how many times more likely ``a`` is when ``b`` holds than when it
does not,

.. math::

    \mathrm{RR} = \frac{P(a \mid b)}{P(a \mid \lnot b)}
    = \frac{P(a \land b) / P(b)}{\big(P(a) - P(a \land b)\big) / \big(1 - P(b)\big)}.

Write it with ``REL_RISK``, not as two ``PROB`` results divided in the rule, and
not as ``PROB[a // ~b]``, which the lifted solvers decline when ``b`` repeats
a relation. ``a`` and ``b`` are events as in ``PROB`` (conjunctions,
deterministic atoms, comparisons, ``exists``); the variables of either
that occur elsewhere in the rule are the groups :math:`g`, one row each,
and the others are projected in their event, as in ``PROB``. The result
variable is a column only if the head of the rule lists it.

.. nl-repl::

    0.9 :: peak('s1', 1).
    0.6 :: peak('s1', 2).
    0.3 :: peak('s1', 3).
    0.5 :: peak('s2', 1).
    0.5 :: peak('s2', 2).
    0.4 :: peak('s3', 1).
    ans(s, rr) :- REL_RISK[peak(s, x), (x < 3) // peak(s, y), (y > 1)] = rr

Here ``peak(s, k)`` holds when study ``s`` has a peak of size ``k``; the
event :math:`a` is that ``s`` has a peak smaller than 3 and :math:`b` that
it has one larger than 1, and the two share the peaks of size 2, which
makes them dependent. For ``s1``, :math:`P(a) = 0.96`, :math:`P(b) = 0.72`
and :math:`P(a \land b) = 0.708` (the peak of size 2, or the peaks 1 and 3),
so :math:`P(a \mid b) = 0.708 / 0.72 = 0.983`, :math:`P(a \mid \lnot b) =
(0.96 - 0.708) / (1 - 0.72) = 0.9` and :math:`\mathrm{RR} = 1.093`. For
``s2``, :math:`P(a) = 0.75`, :math:`P(b) = P(a \land b) = 0.5`: given
:math:`b`, :math:`a` is certain, and given :math:`\lnot b` it has
probability 0.5, so :math:`\mathrm{RR} = 2`. ``s3`` has no peak larger
than 1, :math:`P(b) = 0`: no row, see below.

**Undefined values.** A group has a row when the ratio is a finite
number. It has none where :math:`P(b) = 0` (as for the conditional
``PROB``), where :math:`P(b) = 1` (nothing to compare with) and where
:math:`P(a \land \lnot b) = 0`, in which the relative risk is infinite (or
0 / 0, if :math:`P(a \land b) = 0` too, or :math:`P(a) = 0`). It is not
``NaN`` or ``inf``, which no comparison filters out as the absence of a row
does. :math:`P(a \land b) = 0` with the others defined gives the row 0.
:math:`P(a \land \lnot b)` is computed as :math:`P(a) - P(a \land b)`, a
difference of two probabilities of the same magnitude when :math:`a` almost
implies :math:`b`: its relative error grows as :math:`P(a \land \lnot b)`
falls, and a value that is 0 in exact arithmetic but of the order of
:math:`10^{-16}` as computed gives a very large ratio instead of no row.
Read a relative risk of more than about :math:`10^{12}` as infinite.

**The variables of the events.** Each event projects its own variables: a
variable of both events that occurs nowhere else in the rule would be
projected jointly in :math:`a \land b` but separately in :math:`a` and
:math:`b`, for which :math:`P(a \land \lnot b) = P(a) - P(a \land b)` does
not hold, so it is refused. Bind them with ``exists`` and different names
(``REL_RISK[exists(x; a(x)) // exists(y; b(y))]``), or make them groups (write
them in the head).

**Why it is right, and the rewriting.** :math:`a` is the disjoint union of
:math:`a \land b` and :math:`a \land \lnot b`, so
:math:`P(a \land \lnot b) = P(a) - P(a \land b)`, and
:math:`P(\lnot b) = 1 - P(b)`. The rule

.. code-block:: neurolang

    ans(g, r) :- REL_RISK[a(g, x) // b(g, y)] = r

is rewritten into three ``PROB`` rules, none with a negation, and one rule
that combines them,

.. code-block:: neurolang

    pa(g, PROB(g)) :- a(g, x)
    pb(g, PROB(g)) :- b(g, y)
    pab(g, PROB(g)) :- a(g, x), b(g, y)
    ans(g, r) :- pa(g, wa), pb(g, wb), pab0(g, w), (wb < 1), (d == wa - w),
                 (d > 0), (r == w * (1 - wb) / (d * wb))

where ``pab0`` is the sum by group of ``pab`` and of 0 on the groups of
``pa`` and ``pb``: ``PROB`` leaves out the groups of probability 0, and
``pab`` has no row for a group where :math:`a` and :math:`b` exclude each
other, whose :math:`P(a \land b)` is 0. The groups are those of ``pa``
joined with ``pb`` (the ones of :math:`a` and of :math:`b` when they have
different variables). A relative risk is thus solved by the lifted solvers
exactly when ``a``, ``b`` and ``a, b`` are (see
:ref:`probabilistic-lifting`).

5.3 MARG — Marginal Probability of a Conjunction
--------------------------------------------------

``MARG[...] = p`` computes the same probability as ``PROB``; it is mostly
used with a conjunction inside the brackets:

.. code-block:: neurolang

    ans(r, p) :- MARG[selected_study(s), activates(s, r)] = p.

This computes :math:`P(\exists s.\ \mathtt{selected\_study}(s) \land
\mathtt{activates}(s, r))` for each region ``r``.  As with ``PROB``, adding
``//`` gives a conditional probability:

.. code-block:: neurolang

    ans(r, p) :- MARG[active_region(r) // mentioned_term('face')] = p.

The event of ``PROB`` and ``MARG`` may hold an ``exists`` over a conjunction
or a disjunction, ``PROB[exists(s; selected_study(s), mentions(s, t))] = p``;
the variables it binds are projected, the others are those of the answer.

5.4 SUCC — Success Probability
-------------------------------

The parser accepts ``SUCC[...] = p`` in a rule body for compatibility, but
these atoms are currently discarded before execution. Use ``PROB`` instead.


5.5 EXPECT — Expected Values
------------------------------

``EXPECT[f; a] = e`` binds ``e`` to the expected value of ``f`` summed over
the tuples of the probabilistic query ``a``. ``f`` is any deterministic
expression of the variables of ``a`` (arithmetic, a function such as
``log(w)``, a constant); ``a`` is a query over probabilistic and deterministic relations, as the
argument of ``PROB`` (the lifted solvers plan it as the ``PROB`` rule it is
rewritten to, see below).
``;`` separates ``f`` from ``a``; a disjunction goes in parentheses
(``EXPECT[f; (a | b)]`` is the expectation over ``a`` or ``b``).

The variables of ``a`` that occur elsewhere in the rule (in its head or free
in another conjunct of its body: an atom, a comparison, a negation, a
disjunction or an ``exists``, but not the brackets of another statistic) are its
*grouping variables* :math:`g`; the others, :math:`x`, can be several
variables and are the ones summed:

.. math::

    \mathbb{E}[f(g, x) \mid a(g, x)] \;=\; \sum_{x} f(g, x)\,
    P[a(g, x)]

with one row per value of :math:`g`. This differs from ``PROB``, which
marginalises the variables of its argument that occur nowhere else in the
rule: ``EXPECT`` sums them. A variable that several ``EXPECT`` or ``PROB`` of
different events share, and nothing else in the rule, is each one's own: the
engine warns of it. A variable that is not to be summed is
written under an ``exists`` (``EXPECT[w; exists(y; a(x, y)), score(x, w)]``
sums over the :math:`x` alone), or written ``_``, which is projected as in a
negation: ``EXPECT[1; a(x, _)]`` is ``EXPECT[1; exists(y; a(x, y))]``, the
expected number of :math:`x` (before, ``_`` was summed as a named variable,
and this was the expected number of pairs). An ``_`` in ``f`` is refused, as
no event binds it. The result variable is a column only if the head of the
rule lists it, as for the probability of ``PROB``.

.. nl-repl::

    ans(n) :- EXPECT[1; selected_study(s), mentions(s, t)] = n

Exactly one study is selected in each possible world, so this is the
expected number of terms the selected study mentions, the mean over the
studies of their number of terms. The sum is over the pairs
:math:`(s, t)`; with :math:`f = 1` it is the expected size of the answers of
``a``.

**Grouping.** ``r`` is in the head, so there is one expectation per region:

.. nl-repl::

    ans(r, n) :- EXPECT[1; selected_study(s), mentions(s, t), destrieux_activated(r, s)] = n

**Counting distinct values.** ``EXPECT[COUNT(x; a(g, x, y))] = n`` is the
expected number of distinct values of ``x`` for which the event holds: the
other variables of the event than the groups, ``y``, are projected, as
``PROB[COUNT(x; event) >= k]`` (5.2.1) projects them. It is written
``EXPECT[1; exists(y; a(g, x, y))] = n``, which counts ``x`` alone, where
``EXPECT[1; a(g, x, y)]`` counts the pairs :math:`(x, y)`:

.. nl-repl::

    ans(n) :- EXPECT[1; selected_study(s), mentions(s, t)] = n
    ans(n) :- EXPECT[COUNT(s; selected_study(s), mentions(s, t))] = n

The first is the expected number of pairs (study, term), the mean number of
terms of the selected study; the second is the expected number of studies
that mention a term, the probability that the selected study mentions one,
as the studies are counted once however many terms they mention. The counted
variable occurs nowhere else in the rule (``EXPECT[COUNT(x; ...)]`` counts
a single variable), ``//`` conditions as in ``EXPECT``, and
``EXPECT_NORM[COUNT(x; ...)]`` is refused: the count divided by its own
expectation is 1 whenever the event can hold. For ``EXPECT[COUNT(x; ...)]``
see also the proof in :doc:`probabilistic_lifting`.

**Why it is right.** Let :math:`S_g(W) = \{x : W \models a(g, x)\}` be the
random set of answers of ``a`` in a possible world :math:`W`, and
:math:`\mathbf 1_{g,x}(W)` the indicator that :math:`x \in S_g(W)`. Then
:math:`\sum_{x \in S_g(W)} f(g, x) = \sum_x f(g, x)\, \mathbf 1_{g,x}(W)`
and, by the linearity of the expectation,

.. math::

    \mathbb{E}\Big[\sum_{x \in S_g} f(g, x)\Big]
    = \sum_x f(g, x)\,\mathbb{E}[\mathbf 1_{g,x}]
    = \sum_x f(g, x)\, P[a(g, x)].

Linearity needs no independence: the formula holds whether the tuples of
``a`` come from a probabilistic choice, where exactly one :math:`x` holds
and the sum is the expected value of :math:`f` of the chosen :math:`x`;
from independent probabilistic facts, where it is the expected sum of
:math:`f` over the random set; or from any join of them, however the
tuples depend on each other. The groups :math:`g` are separate sums, one
per row of the answer; a group in which no :math:`x` has a positive
probability has no row, as with ``PROB`` and ``AGGREGATE``.

**Rewriting.** ``EXPECT`` is sugar: the probabilistic engine rewrites, as it
rewrites a conditional query, the rule

.. code-block:: neurolang

    ans(g, e) :- EXPECT[f(g, x); a(g, x)] = e

into one ``PROB`` rule, which the lifted solvers plan as any other, and
one aggregation over its answers (an ``ans`` query reads a rule that holds
the ``EXPECT``, as it does for an aggregation),

.. code-block:: neurolang

    p_a(g, x, PROB(g, x)) :- a(g, x)
    ex(g, sum(v)) :- p_a(g, x, p), (v == (f(g, x) * p))
    ans(g, e) :- ex(g, e)

The aggregation sums over the rows of the body, which keep :math:`x`, so two
tuples with the same value of :math:`f \cdot p` both count. An ``EXPECT``
that cannot be rewritten is refused with an error that says what to write
instead: ``f`` uses a variable that ``a`` does not bind (``a`` must
range-restrict ``f``), ``a`` has no variable to sum, an ``EXPECT`` is not a
conjunct of a rule body (under ``~``, ``|`` or ``exists``) or is inside
``PROB``, ``MARG``, ``AGGREGATE`` or the event of another ``EXPECT`` (write
it in a rule of its own and use that rule's result), or the engine has no
probabilistic layer (``NeurolangDL``: sum with ``AGGREGATE`` instead). The
one inside ``PROB``, ``MARG`` or ``AGGREGATE`` is refused when the program
is read, the others when the rule is added. ``f`` is deterministic: it is
built of the variables, constants,
arithmetic and builtin functions; a relation, probabilistic or not, called
in ``f`` (``EXPECT[score(x); a(x)]`` with ``score`` a relation) is refused
when the program is solved, with an error that says that a relation cannot
be called inside an expression. For the value of a relation write it in the
event, ``EXPECT[v; a(x), score(x, v)]``. From Python, ``nl.expect(f, a, e)``
builds the same expectation (:doc:`tutorial_python`); the head of its rule
is the one written, the result does not join it.

**Conditioning.** ``//`` conditions as in ``PROB``: for each
:math:`(g, x)`,

.. math::

    \mathbb{E}[f \mid a \,/\!/\, c] = \sum_x f(g, x)\,
    P[a(g, x) \mid c] = \sum_x f(g, x)\,
    \frac{P[a(g, x) \wedge c]}{P[c]},

the expected sum over the answers of ``a`` knowing ``c``:

.. nl-repl::

    ans(r, n) :- EXPECT[1; selected_study(s), destrieux_activated(r, s) // selected_study(u), mentions(u, 'face')] = n

A variable that ``c`` shares with ``a`` is a variable of the answer, and
it is the event of each :math:`(g, x)` that conditions its own term, as in
``PROB``; a variable of ``c`` that ``a`` does not have is projected,
unless it occurs elsewhere in the rule as above, where it is a grouping
variable (``ans(r, e) :- EXPECT[w; sel(s), size(s, w) // sel(t), act(t,
r)] = e`` has one expectation per ``r``). To know an event about the
same random outcome without tying the values, name the variables of
``c`` apart: in ``EXPECT[1; active(l, s) // close('fear', t)]`` the
study ``s`` of the answers is the chosen study and ``close('fear', t)``
says that the chosen study is close to fear, so the expectation is the
expected number of regions that the chosen study activates, knowing it is
close to fear.
The engine warns of a variable that is summed and that ``c`` has too.

**Normalised expectation.** ``EXPECT_NORM[f; a] = e`` is the average of
``f`` under the distribution of :math:`x` that ``a`` defines,

.. math::

    \mathbb{E}[f \mid a]_{\mathrm{norm}} \;=\;
    \frac{\sum_x f(g, x)\, P[a(g, x)]}{\sum_x P[a(g, x)]}.

It differs from ``EXPECT`` by the denominator, the expected number of
answers :math:`\sum_x P[a(g, x)]`. For a probabilistic choice, exactly one
:math:`x` satisfies ``a`` when it does at all, so :math:`\sum_x P[a(g, x)]`
is the probability that one does and ``EXPECT_NORM`` is the expected value
of :math:`f` knowing that ``a`` holds, whereas ``EXPECT`` is
:math:`\mathbb E[f\,\mathbf 1_a]`, smaller by that probability. For
independent tuples ``EXPECT_NORM`` is the mean of ``f`` over the tuples
weighted by their probabilities, not the expected mean over the random set.
With ``//`` the weights are the conditional probabilities. A group whose
weights sum to zero has no row. It desugars to the same ``PROB`` rule and
the aggregation of ``f`` * ``p`` divided by the aggregation of ``p``.

A choice of three values and an event on them make the difference visible:

.. nl-repl::

    value(1, 0.2).
    value(2, 0.3).
    value(4, 0.5).
    roll(x) ^ p :- value(x, p).
    ans[mean](e) :- EXPECT[x; roll(x)] = e
    ans[above](e) :- EXPECT[x; roll(x), (x > 1)] = e
    ans[above_norm](e) :- EXPECT_NORM[x; roll(x), (x > 1)] = e

The three answers are :math:`0.2 + 0.6 + 2.0 = 2.8`, :math:`0.6 + 2.0 =
2.6` and :math:`2.6 / 0.8 = 3.25`, the expected value of the roll knowing
that it is above 1. With independent facts the sum is the expected sum:

.. nl-repl::

    0.5 :: item(1).
    0.5 :: item(2).
    0.5 :: item(3).
    ans(e) :- EXPECT[x; item(x)] = e

is :math:`0.5 (1 + 2 + 3) = 3`, and ``EXPECT[1; item(x)]`` is the expected
number of items, 1.5.

**Worked example: expected number of approved drugs.** On the tables of the
probabilistic-query benchmark (BiomedSQL-style: ``drug_target(drug, gene)``
and ``drug_approved(drug)`` are deterministic, ``test_evidence(dataset, gene,
disease)`` is a probabilistic relation of the strength of the evidence),
"how many drugs approved for a mesh heading are expected to have a target
with evidence for PD?" was written as a sum over a ``PROB`` rule, with the
projected variables left implicit in the body:

.. code-block:: neurolang

    p(u, PROB) :- listed(u) & drug_approved(u) & drug_target(u, g) &
                  test_evidence(d, g, 'PD')
    ans(s) :- AGGREGATE[](p(u, q) @ sum(q)) = s

With ``EXPECT`` the two rules are one, the unit ``u`` is the summed
variable and the projected ones are written under an ``exists``:

.. code-block:: neurolang

    ans(s) :- EXPECT[1; listed(u), drug_approved(u),
                     exists(g, d; drug_target(u, g), test_evidence(d, g, 'PD'))] = s

(``listed`` is the deterministic rule of the drugs of the mesh heading.)
Without the ``exists`` the sum would be over the triples ``(u, g, d)``, the
expected number of drug-target-dataset triples with evidence. Both
programs are solved by the lifted solvers alone, and ``test_expectation.py``
checks, on a table of the same schema, that the two programs of P7a agree
and that P7a and P7b equal the enumeration of the possible worlds.

**Variance.** The variance is not a further construct. For the
normalised expectation it is :math:`\mathbb E[f^2] - \mathbb E[f]^2`,
written with two of them,

.. code-block:: neurolang

    ans(g, v) :- EXPECT_NORM[f(g, x) * f(g, x); a(g, x)] = m2,
                 EXPECT_NORM[f(g, x); a(g, x)] = m1, (v == (m2 - m1 * m1))

For ``EXPECT`` over independent tuples the variance of the sum is
:math:`\sum_x f^2\,P(1 - P)`, which is a different quantity (it needs the
tuples to be independent), so it has no sugar.

Part 6: Connectives
=====================

6.1 Conjunction
----------------

Multiple body atoms are joined with ``,`` or ``&``:

.. code-block:: neurolang

    p(x, y) :- a(x), b(x, y).
    p(x, y) :- a(x) & b(x, y).

Both are equivalent.  The comma is the standard Datalog convention.

6.2 Disjunction
----------------

Datalog expresses disjunction through multiple rules with the same head:

.. code-block:: neurolang

    p(x) :- a(x).
    p(x) :- b(x).

``p`` holds if either ``a`` holds or ``b`` holds (or both).

6.3 Negation
-------------

Negation-as-failure uses the ``~`` prefix (the grammar also lists the
Unicode ``¬``, but ``~`` is the recommended form):

.. code-block:: neurolang

    silent_region(r) :- region(r), ~activates(s, r).

This reads: *r is a silent region if r is a region and there is no proof
that a study activates it* — standard negation-as-failure semantics. Every
variable of a negated atom must also appear in a positive atom of the rule,
or, as ``s`` here, appear nowhere else: it is then existentially quantified
inside the negation.


Part 7: The Bayes Factor Formula
==================================

7.1 Arithmetic Expressions
---------------------------

Datalog rules support arithmetic expressions with ``+``, ``-``, ``*``,
``/``, and ``**`` (exponentiation), with standard operator precedence:

.. code-block:: neurolang

    (bf == (p_rt / p_r) / ((p_t - p_rt) / (1.0 - p_r)))

Parentheses control grouping.  The ``==`` operator binds the result of the
expression to the variable on the left.

7.2 The Complete Bayes Factor Rule
------------------------------------

The BF formula combines the three probability distributions with arithmetic:

.. code-block:: neurolang

    bayes_factor(r, t, bf) :-
        joint_probability(r, t, p_rt),
        region_probability(r, p_r),
        term_probability(t, p_t),
        (bf == (p_rt / p_r) / ((p_t - p_rt) / (1.0 - p_r))).

Each ``probability`` atom provides a probability column (``p_rt``, ``p_r``,
``p_t``) that was created by the PROB construct in Part 5.  The last line
evaluates the Bayes Factor formula inline using arithmetic.


Part 8: Querying and Optimization
===================================

8.1 The ``ans`` Query Predicate
---------------------------------

The ``ans`` predicate marks a query, run as soon as it is entered; with the
rules of Parts 1–7 in the session:

.. nl-repl::
    :norun:

    ans(r, t, bf) :-
        bayes_factor(r, t, bf),
        (r == 'R G oc temp lat fusifor')
    .sort bf:desc

``.sort bf:desc`` shows the answer with the largest Bayes factors first; in
the browser, a click on the column's header does it.

8.2 Filtering with Comparisons
--------------------------------

The ``(r == 'R G oc temp lat fusifor')`` filter uses the equality comparison
operator.  Text Datalog supports the full comparison suite:

========= =================
Operator  Meaning
========= =================
``==``    equal
``!=``    not equal
``<``     less than
``<=``    less or equal
``>``     greater than
``>=``    greater or equal
========= =================

Comparisons work on both numeric and string arguments.

8.3 Magic-Sets Optimization
-----------------------------

The ``(r == 'R G oc temp lat fusifor')`` filter does more than just post-process
— NeuroLang's **magic-sets** optimisation pushes the constant backwards
through all the rules in the chain:

1. The constant ``'R G oc temp lat fusifor'`` is inlined into the
   ``bayes_factor`` predicate before the SIPS (Sideways Information Passing
   Strategy) pass.
2. The SIPS creates an adorned predicate with the first argument marked as
   *bound*.
3. Magic rules propagate the bound value down the dependency chain:
   ``magic_joint_probability(r)``, ``magic_region_probability(r)``,
   ``magic_cooccurrence(r)``, ``magic_active_region(r)``.
4. Each adorned rule filters its body with a magic predicate, so only rows
   where ``r = 'R G oc temp lat fusifor'`` are evaluated.

The result: of the 14 371 studies, only the 2 836 that activate the right
fusiform gyrus are evaluated for the joint probabilities, and the query
completes in about 20 seconds.

.. note::

    Magic-sets works when the constant appears on an IDB (rule-defined)
    predicate, as it does here (``bayes_factor`` is defined by a rule).
    A constant on an EDB predicate does not restrict that predicate, but
    its rows bind its variables in the IDB predicates right of it: in
    ``ans(x) :- e("c", y) & p(y, x)``, with ``e`` an EDB predicate and
    ``p`` defined by rules, the values of ``y`` in the rows of ``e``
    with ``"c"`` are passed to ``p``. In the query's own rule, a small
    EDB predicate (``[MAGIC_SETS] seed_rows``, 100 tuples, at most) binds
    its variables without a constant, and is put first: in
    ``ans(t, i, j, k, u) :- chosen(t) & uniformity(t, i, j, k, u)``,
    ``uniformity`` is computed for the terms of ``chosen`` alone.
    A predicate whose rule binds a variable only through its head, as
    ``q`` in ``similar_study(q, s) :- study(s) & (v ==
    query_similarity(q, s)) & ...``, is a relation over the values the
    rules using it bind: there, an EDB predicate with a variable at
    such an argument binds it, as ``skos:definition`` does ``d`` in
    ``uses(s) :- cogat_term(t, 'stroop task') & skos:definition(t, d) &
    similar_study(d, s)``. It is put first, after the constants and the
    rules sharing its variables: in ``uses(s) :- ri_task(t) &
    skos:definition(t, d) & similar_study(d, s)``, ``similar_study`` is
    computed for the definitions of ``ri_task`` alone.

    The rewrite gives all the call sites of a predicate with the same
    bound arguments one adorned and one magic predicate. Two rules
    reading ``p`` and ``q`` in opposite orders, ``a(x) :- p(x, y) &
    q(y)`` and ``b(x) :- q(x) & p(x, y)``, then make ``magic_q`` depend
    on ``p``, and ``magic_p`` on ``q``: a cycle, though neither is
    recursive, which would have the whole program evaluated as one
    recursive stratum, rule by rule until nothing changes. When the
    rewrite has a cycle without a predicate recursive in the program
    (the WMQL tract bundles have them), the query is solved unrewritten,
    unless it has a predicate bound only through its head, such as
    ``similar_study``, which needs the rewrite. Before either, a program
    reading a stored relation of more than ``[MAGIC_SETS] seed_rows``
    tuples is rewritten with the bindings of the constants, of the heads
    and of the arguments a predicate needs bound alone, the other
    literals of a body binding nothing, which rarely adds a cycle:
    unrewritten, its rules would read all of that relation, such as
    ``endpoint_anterior_of(x, e, t, h) :- endpoint_coord(x, e, 1, v) &
    term_box_hi(t, h, 1, b) & (v > b)`` of the tract vocabulary, the
    product of 600 k endpoints by 285 term boxes.


Part 9: The Complete Program
==============================

Putting it all together, the program at the top of the page:

.. nl-repl::

    % The regions and the studies activating them, from the Destrieux atlas
    activates(s, r) :- destrieux_activated(r, s)
    region(r) :- destrieux(r, x)

    % Deterministic intermediate rules
    active_region(r) :- region(r), selected_study(s), activates(s, r)
    mentioned_term(t) :- term(t), selected_study(s), mentions(s, t)
    cooccurrence(r, t) :-
        region(r), term(t), selected_study(s),
        activates(s, r), mentions(s, t)

    % Probabilistic rules — marginal probabilities
    region_probability(r, p_r) :- PROB[active_region(r)] = p_r
    term_probability(t, p_t) :- PROB[mentioned_term(t)] = p_t
    joint_probability(r, t, p_rt) :- PROB[cooccurrence(r, t)] = p_rt

    % Bayes Factor formula
    bayes_factor(r, t, bf) :-
        joint_probability(r, t, p_rt),
        region_probability(r, p_r),
        term_probability(t, p_t),
        (bf == (p_rt / p_r) / ((p_t - p_rt) / (1.0 - p_r)))

    % Query — filter for the target region
    ans(r, t, bf) :- bayes_factor(r, t, bf), (r == 'R G oc temp lat fusifor')
    .sort bf:desc

It answers 3 228 terms; the top 10:

.. list-table:: Top terms by Bayes Factor for the right fusiform gyrus
   :header-rows: 1

   * - Term
     - Bayes Factor
   * - ffa
     - 8.92
   * - face ffa
     - 8.43
   * - fusiform gyri
     - 7.50
   * - fusiform face
     - 7.34
   * - visual stream
     - 4.50
   * - fusiform
     - 4.18
   * - face recognition
     - 3.97
   * - ventral visual
     - 3.95
   * - fusiform gyrus
     - 3.88
   * - occipital temporal
     - 3.80

All terms exceed the Jeffreys "substantial evidence" threshold of
:math:`\sqrt{10} \approx 3.16`.  The top cluster — FFA, face, fusiform
face — is exactly what the right fusiform gyrus is known for.


Part 10: Advanced Features
============================

This section documents features not used directly in the Bayes Factor
example but available in the text Datalog syntax.

10.1 Aggregation
-----------------

Aggregations summarise a set of values into a single result per group using
the ``AGGREGATE`` construct:

.. code-block:: neurolang

    ans(x, cnt) :- AGGREGATE[x](body(x, y) @ count(y)) = cnt.

The group-by variables appear in square brackets.  The ``@`` sign separates
the body from the aggregation function call.

Supported functions: ``count``, ``sum``, ``max``, ``min``, ``mean``,
``avg``, ``std``.

``count(y)`` counts the distinct values of ``y`` in each group, and
``count(y, z)`` the distinct pairs: ``count(s)`` over
``schaefer_activated(l, s)`` counts each study once, however many parcels
``l`` it activates.  There is no ``count()``: a count names what it counts.
The other functions take a value per row of the body:
``sum(w)`` over ``weight(s, w)`` adds the weights of all the studies ``s``,
equal or not, and ``mean(v)`` over the replicates ``rep(b, v)`` of a
resampling averages all of them.
The rows are the bindings of the free variables of the body, those of an
``exists`` left out: ``sum(w)`` over ``exists(s; weight(s, w))`` adds each
weight once.

Example — count studies per region:

.. code-block:: neurolang

    study_count(r, cnt) :-
        AGGREGATE[r](activates(s, r) @ count(s)) = cnt.

Global aggregation (no group-by) uses empty brackets:

.. code-block:: neurolang

    total_studies(cnt) :-
        AGGREGATE[](study(s) @ count(s)) = cnt.

``AGGREGATE`` is a conjunct of the body as any other, once or several times,
and is compared directly as ``PROB`` is (5.2):

.. code-block:: neurolang

    often(r, cnt) :-
        cortical(r), AGGREGATE[r](activates(s, r) @ count(s)) = cnt, cnt > 100.
    more_than_the_mean(r) :-
        AGGREGATE[r](activates(s, r) @ count(s))
        > AGGREGATE[](study_count(q, n) @ mean(n)).

A variable inside the parentheses that is not in the brackets, as ``s``, is
of that ``AGGREGATE`` only: used elsewhere in the rule, it is refused, to be
added to the brackets or renamed, but for a constant of the session.
``AGGREGATE`` cannot be under ``~``, ``|`` or ``exists``, nor inside another
bracket. A group without rows has no result: ``AGGREGATE[r](...) < 5`` leaves
out the regions of no study.

An aggregation can also be written directly in the head of a rule, the
variables of the head being the group-by variables.  This form accepts
aggregation functions with constant parameters, such as
``percentile(v, q)``: the ``q``-th percentile of ``v``, with ``q`` in
``[0, 100]``, ignoring NaN values.  It keeps, for instance, the top 10% of
the scores of each query:

.. code-block:: neurolang

    cutoff(q, percentile(v, 90)) :- score(q, s, v).
    top_score(q, s) :- score(q, s, v), cutoff(q, t), (v >= t).

Percentiles are linearly interpolated and ties are kept, so the top 10%
can hold slightly more than 10% of the rows.

The argument of an aggregation may be an expression: ``sum(x * w)`` is
``sum(v)`` with ``v == x * w`` in the body, so a function is applied to one
value at a time, and the expression holds no aggregation, as in
``sum(x - mean(x))``, which is refused.

Arithmetic in the head of a rule, ``ans(x, n / 2) :- r(x, n)``, is not an
aggregation, and is refused: a value computed from each row is computed in
the body, and named in the head,
``ans(x, v) :- r(x, n), (v == n / 2)``; a value computed from an
aggregation of the head, by a rule of its own over the aggregation's rule.

10.2 Existential Predicates
----------------------------

The ``exists`` construct asserts that there exists a tuple satisfying a set
of conditions, without binding the existential variable in the rule head:

.. code-block:: neurolang

    has_activations(r) :- region(r), exists(s; activates(s, r)).

This is equivalent to:

.. code-block:: neurolang

    has_activations(r) :- region(r), activates(s, r).

but not in the body of an aggregation, which reads a value for each ``s`` of
the second (§10.1).

The ``;`` separates the existential variable from the body predicates.
The variable is that of its ``exists`` alone: a rule that uses the name
outside of it too, as ``exists(s; a(s)), b(s)``, has two variables, and a
warning shows how it is read, ``exists(s1; a(s1)) ∧ b(s)``.
Multiple existential variables can be stacked:

.. code-block:: neurolang

    ans(r) :- exists(s, t; activates(s, r), mentions(s, t)).

10.3 Comparisons
-----------------

Besides equality (``==``), the full comparison suite is available:

.. code-block:: neurolang

    large_items(x) :- item(x), item_count(x, c), (c >= 2).
    not_empty(x) :- item_count(x, c), (c != 0).
    small(x) :- item(x), item_count(x, c), (c < 10).

Comparisons can be combined with conjunction in the same rule body.

10.4 Commands and Directives
-----------------------------

Commands use the ``.`` prefix and follow the Prolog convention.  The text
Datalog frontend executes two commands which load external data into a
relation:

.. code-block:: neurolang

    .load_csv(study_metadata, "https://example.com/metadata.tsv", sep="\t")
    .load_atlas(destrieux, "atlas.nii.gz", "labels.csv", "https://example.com/destrieux.tgz")
    .load_atlas(fs, "aparc+aseg.mgz", "FreeSurferColorLUT.txt", kind="freesurfer", space="MNI152")
    .load_atlas(schaefer, kind="schaefer", n_rois=100)

``.load_atlas`` adds the relation ``name(label, region)`` of an atlas: an
image and a CSV of its labels at URLs (the first form, downloaded to
``~/neurolang_data``), local files of ``kind`` ``"freesurfer"`` (a colour
LUT), ``"bids"`` (a ``dseg.tsv``) or ``"tsv"``, the atlases of the engines
(``"destrieux"``, ``"schaefer"``, ``"tian"``) or a fetcher of nilearn
(``kind="nilearn", fetcher="harvard_oxford"``).  The engine records the
atlas, a :class:`~neurolang.atlases.Atlas`, by name, in its ``atlases``.

and ``.import``, which imports a *Datalog module*, a file of facts, rules
and commands, as if its statements were written in its place:

.. code-block:: neurolang

    .import("bundles/uncinate.dl")
    .import("bundles/freesurfer_queries.dl")
    ans(x) :- uf(x, "left").

* The path of a module is relative to the directory of the importing file:
  the program run with ``neurolang-query --file``, or the module importing
  another; otherwise it is relative to the working directory.  A module not
  found there is looked for in the directories an engine gives its modules
  (``module_directories`` of its solver): with the engine ``tracts``,
  ``.import("bundles/freesurfer_queries.dl")`` is one of its modules.
  ``package:path`` is the file ``path`` shipped in the Python package
  ``package``, found with :mod:`importlib.resources`, so that an engine or
  a package can ship modules without their users knowing where it is
  installed.
* A module is imported once in a program (by its resolved path): importing
  it again, from the program or from another module, does nothing.  The
  imports belong to the scope they are made in: leaving a ``with
  nl.scope:`` block, or ``.clear`` in the REPL, forgets them with the
  rules they defined, and the module can be imported again.
* A module imported while it is being imported is an import cycle, an error
  naming the modules of the cycle.
* A module defines; it does not query: a module with a query
  (``ans(...) :- ...``) is refused.  An error in a module names its file,
  with the line and column of a syntax error.

:doc:`tutorial_python` imports modules from Python.

Any other command (for instance ``.set_backend('polars')``) is rejected with
an ``UnsupportedProgramError``.  To change the relational algebra backend
(``'pandas'`` or ``'polars'``), use Python (:doc:`tutorial_python`); see
:doc:`performance`.
Note that the backend is a process-wide setting.

10.5 Probabilistic Facts
-------------------------

Explicit probabilistic facts can be written inline:

.. code-block:: neurolang

    0.9 :: noisy_region('fusiform').

This creates a probabilistic fact with probability 0.9. The probability is a
number, as ``0.9`` or ``1``, or constant arithmetic, as ``1/3``.

Probabilistic rules (with a probability expression instead of a fixed
probability) also exist:

.. code-block:: neurolang

    p(x) :: exp(-d / 5.0) :- a(x, d), (d < 0.8).

A tuple has one probability: if ``a`` has several ``d`` for an ``x``, the rule
is an error. Aggregate them, as with ``p(x) :: max(exp(-d / 5.0)) :- ...``.


10.6 Probabilistic Choices
---------------------------

Probabilistic choices represent mutually exclusive alternatives — exactly one
alternative from each choice group holds in any possible world.  This is
different from probabilistic facts (``::``), where each fact is an
independent Bernoulli trial.

The choice operators are ``^`` and ``:~:`` (both are equivalent):

**Choice fact** — a standalone choice with a fixed probability:

.. code-block:: neurolang

    0.3 ^ choice('a').
    0.7 ^ choice('b').

This declares two mutually exclusive alternatives: ``choice('a')`` holds with
probability 0.3 and ``choice('b')`` holds with probability 0.7.  The
probabilities in a choice group must sum to 1.

**Choice rule** — a choice whose head depends on a body:

.. code-block:: neurolang

    n_studies(n) :- AGGREGATE[](study(s) @ count(s)) = n.
    picked_study(s) ^ (1 / n) :- study(s), n_studies(n).

Here the probability expression ``(1 / n)`` is evaluated at runtime, with
``n`` bound in the body to the number of studies; each tuple in the body
produces one arm of the choice, so ``picked_study`` is a uniform choice over
studies.  The ``:~:`` operator can be used interchangeably:

.. code-block:: neurolang

    picked_study(s) :~: (1 / n) :- study(s), n_studies(n).

10.7 Confidence Intervals by Resampling
-----------------------------------------

The Bayes factors of Part 9 are computed from one sample of studies.  How
much they would change with another sample is answered by resampling the
studies: a *resampling* of the choice ``selected_study`` is a set of
replicates ``b``, each reweighting the studies as a bootstrap of them does.
It is declared once, in the engine's configuration
(:doc:`engine_configuration`) or from Python (:doc:`tutorial_python`): the
``neurosynth`` engine has ``boot_studies``, 500 replicates of a Bayesian
bootstrap of ``selected_study``.

``RESAMPLE[boot_studies](pred(x)) = b`` in a rule body is then
``pred(x)`` computed on replicate ``b``, for any ``pred`` defined over
``PROB`` of the choice, including the arithmetic over the probabilities.
The confidence interval is the percentiles of the replicates:

.. nl-repl::
    :norun:

    bf_rep(b, r, t, bf) :- RESAMPLE[boot_studies](bayes_factor(r, t, bf)) = b

    ans(t, bf, percentile(x, 2.5), percentile(x, 97.5)) :-
        bayes_factor('R G oc temp lat fusifor', t, bf),
        bf_rep(b, 'R G oc temp lat fusifor', t, x),
        (bf > 4)

With the rules of Part 9, this gives the 95% intervals of the six terms of
Bayes factor above 4, in under a minute: ``ffa``, 8.92 [5.96, 13.64];
``face ffa``, 8.43 [5.40, 13.23]; ``fusiform gyri``, 7.50 [4.90, 11.28];
``fusiform face``, 7.34 [5.39, 10.23]; ``visual stream``, 4.50 [2.92, 7.09];
``fusiform``, 4.18 [3.73, 4.69].

``RESAMPLE[perm_studies, n_T](pred(x)) = b`` takes the replicates of a
subsample of ``n_T`` studies, such as the ``n_T`` studies of a term, from an
engine's ``perm_studies`` of scheme ``subsample``: their measures are the
permutation null of the measure of that set of studies.

The replicates of a resampling are the same in every query, so that two
measures computed on them can be compared replicate by replicate, joining
them on ``b``:

.. nl-repl::
    :norun:

    difference(b, d) :-
        bf_rep(b, 'R G oc temp lat fusifor', 'ffa', x),
        bf_rep(b, 'R G oc temp lat fusifor', 'navigation', y),
        (d == log(x) - log(y))
    ans(percentile(d, 2.5), percentile(d, 97.5)) :- difference(b, d)

The interval of the log ratio, [0.30, 1.51], excludes 0: ``ffa`` is more
specific to the region than ``navigation`` (3.57), in this sample of studies.

The interval of a difference cannot be obtained from the intervals of the
two measures, which are computed on the same studies and are correlated.

**Schemes.**  ``scheme`` sets the weight of each study in a replicate:
``"bayesian"``, the Bayesian bootstrap (Rubin, 1981, Ann. Stat.), weights
of a uniform Dirichlet distribution, never zero, so that a rare term keeps
a defined Bayes factor; ``"multinomial"``, the classical bootstrap, how
many times the study is drawn among ``N`` draws with replacement;
``"poisson"``, a Poisson(1) count.  ``seed`` fixes the draws.

**How it is computed.**  If the choice ``C`` takes the outcome ``c`` with
probability :math:`P(C = c)` and the replicate ``b`` with probability
:math:`P_b(C = c) = w_{bc}\, P(C = c)`, then for any query ``q``, as the
choice holds for exactly one outcome in every world,

.. math::

   P_b(q) = \sum_c P_b(C = c)\, P(q \mid C = c)
          = \sum_c w_{bc}\, P(q \wedge C = c).

:math:`P(q \wedge C = c)` is ``q`` with the outcome of the choice as one
more answer variable, which the probabilistic solvers compute as any other
query, and the sum over ``c`` is an aggregation joined with the resampling
relation ``boot_studies(b, c, w)``.  Hence ``RESAMPLE`` is a rewriting of
the rules ``pred`` depends on and needs no other solver:

1. the rules below a ``PROB`` that depend on the choice take the outcome
   ``c`` as their first argument, the same for all the atoms of a body,
   since all the atoms of the choice hold for the same outcome;
2. each ``PROB`` over them becomes :math:`P(q \wedge C = c)`, then its sum
   weighted by each replicate; a conditional ``PROB[q // e]`` is the ratio
   of two of them;
3. the rules over these probabilities take the replicate ``b`` as their
   first argument, the same for all the atoms of a body, so that the
   probabilities a measure combines come from the same replicate.

The rewritten rules are named after the resampling (``bayes_factor@boot_studies``)
and are added to the program once, then reused by every ``RESAMPLE`` of the
same predicate.  Each replicate recomputes the measure, so that a query over
``n`` replicates costs about ``n`` times its rows: ask for one region or
term rather than for every voxel.


.. _appendix-a-datalog:

Appendix A: Running Datalog from Python
=========================================

Every program of this tutorial runs from Python too, as the text of
``execute_datalog_program`` on a :class:`~neurolang.frontend.NeurolangPDL`,
an engine of the registry or one with relations of your own: see
:doc:`tutorial_python`.


.. _appendix-b-datalog:

Appendix B: Querying from the Command Line
============================================

The ``neurolang-query`` command-line tool lets you run Datalog
queries without writing Python code.  It picks up a preconfigured engine from
the :ref:`engine registry <neurolang-engine-registry>` and executes the query
directly.

Listing available engines and predicates::

    neurolang-query --list-engines
    neurolang-query --engine neurosynth --list-predicates

Running a Datalog query inline::

    neurolang-query --engine neurosynth \
        "ans(t) :- term_in_study_tfidf(s, t, w)"

Running a query from a file::

    neurolang-query --engine neurosynth -f query.dl

Sorting the output by a column of the answer (``--sort`` can be repeated;
append ``:desc`` for descending order)::

    neurolang-query --engine neurosynth \
        --sort "w:desc" \
        "ans(t, w) :- term_in_study_tfidf(s, t, w)"

Saving and viewing the results
------------------------------

``--save PATH`` also writes the result in a file, and ``--view`` shows
its brain image in the viewer of the interactive mode, as the REPL's
``.save`` and ``.view`` do for its last result (see ``.help save`` and
``.help view`` there for the details).  They need the ``tui`` extra
(``pip install "neurolang[tui]"``).

* ``--save out.csv`` or ``out.tsv`` (optionally ``.gz``) writes the table
  of the result, sorted as ``--sort`` asks.
* ``--save out.nii`` or ``out.nii.gz`` writes a NIfTI image on the grid of
  the engine's template.  The voxels are the columns of the result of a
  sort the engine declares as voxel indices, or as millimetres, such as
  ``i, j, k``; the value of a voxel is its probability or its one other
  numeric column, such as a count, else 1.  A program of several named queries
  (``ans[name]``) gives a file per query.
* ``--view`` writes the viewer's HTML page, prints its path and opens it
  in a browser when the standard error is a terminal.

For instance, the map of the number of studies mentioning pain that
report each voxel::

    neurolang-query --engine neurosynth --save pain.nii.gz --view \
        "n_pain(i, j, k, count(s)) :- reports(s, i, j, k), mentions(s, 'pain').
         ans(i, j, k, n) :- n_pain(i, j, k, n)"

A result on the regions of an atlas, a column of region labels such as
``l`` of ``destrieux_activated(l, s)``, is painted region by region, on
the atlas's grid, with the value of its rows; ``--view`` starts with the
regions of the top 5% of the values, as for voxels (``--threshold`` changes
it), and with every region of a result without values.  The probability that a study mentioning language
activates each Destrieux region::

    neurolang-query --engine neurosynth --view \
        "active(l, s) :- destrieux_activated(l, s), selected_study(s)
         term_association(s, t) :- mentions(s, t), selected_study(s)
         ans(l, p) :- PROB[active(l, s) // term_association(s, 'language')] = p"

The viewer names the region of the result under the mouse, and under the
cursor below the views; its control *atlas colours* draws the regions in
the colours their atlas gives them: Schaefer's networks, FreeSurfer's for
Destrieux (``aparc.a2009s``), those of Tian's subcortex.  A result of
regions alone, ``ans(l) :- schaefer_label(l), startswith('17Networks LH
Default', l)``, starts in them.

A result of pairs of regions, or of points (``x1, y1, z1, x2, y2, z2``),
with a value is a network: ``--view`` draws a node at the centre of each
region and an edge per pair, its colour and thickness the value, from
the thinnest at the edge threshold to the thickest at the largest value,
in the 3D render of the brain and on the slices, and lists the strongest
edges.  The edge threshold, the strongest 5% by default (``--threshold``),
is changed in the viewer, under the views: "Edges from" and its slider
draw the network again with the edges above it.  On a slice, the mouse
over a node shows the name of its region, and over an edge the names of
the two regions it joins and its value.  The co-activation of the
Schaefer regions by studies about reading, the probability that a study
mentioning reading activates both regions of a pair::

    neurolang-query --engine neurosynth --view \
        "active(l, s) :- schaefer_activated(l, s), selected_study(s)
         co_active(l1, l2, s) :- active(l1, s), active(l2, s)
         term_association(s, t) :- mentions(s, t), selected_study(s)
         ans(l1, l2, p) :- (l1 < l2), PROB[co_active(l1, l2, s) // term_association(s, 'reading')] = p"

Both work with ``--ask``, which then runs the query it writes.

Where an answer comes from
--------------------------

In the interactive mode, ``.graph`` draws the last query, run or written by
the assistant with ``.ask``, in a page opened in the browser; the REPL in
the browser shows it in its *Graph* tab after each query. It reads from left
to right: the data of the engine (its relations, its random choices, such as
``selected_study``, and its probabilistic facts), the rules of the query and
of the engine they go through, and the answer. A rule lists the atoms of its
body, where the edges of the relations they use arrive, and how it combines
them: the variables it joins them on, and those it keeps or drops. A rule
using a random choice is probabilistic: its rows hold for some choices only
(orange edges). ``PROB[...]`` turns it into the probability of each of its
rows, given the condition after ``//`` (dashed edges): with one uniform
choice, such as ``selected_study``, the share of the studies where the body
and the condition hold among those where the condition holds. After a run,
the answer shows the distribution of its probabilities. Clicking a node
shows its rules and what it depends on. The relations that come from an
ontology, such as the triples of the Cognitive Atlas (``rdfs:label``), are
teal hexagons, apart from the blue cylinders of the regular tables.

Inspecting query plans
----------------------

``--show-ra`` (``-Q``) prints, instead of the answer, the relational algebra
plan each rule of the query is evaluated with, stratum by stratum
(deterministic, probabilistic and post-probabilistic).  Plans are drawn as
trees; base relations are shown as atoms with their number of rows, the
predicate generated for the query is shown as ``ans``, probabilistic plans
name the solver that produced them (small dichotomy theorem, Dalvi–Suciu
lifted inference or weighted model counting) and label their probability
columns ``p``, and recursive rules are shown once, followed by the number of
iterations the fixpoint took.  The rewritten program is printed too when
``--show-rewritten`` is given.  Two flags refine the display:

* ``--ra-verbose`` prints the plans in full, without collapsing the renames
  and projections of base relations into atoms (``ρ[x, y](π[#0, #1](edge))``
  instead of ``edge(x, y)``);
* ``--ra-analyze`` runs the query and annotates every plan node with the
  number of rows it produced, like SQL's ``EXPLAIN ANALYZE``.  Counts that
  would require removing duplicates of values that are expensive to compare,
  such as regions, are upper bounds, printed ``‹≤N rows›``.

For instance::

    $ neurolang-query --engine neurosynth --show-ra --ra-analyze \
        "ans(l, s) :- reports(s, i, j, k), schaefer_voxels(i, j, k, l)."
    ── deterministic stratum ──
    ── rule reports(s, i, j, k) :-
        peak_reported(i, j, k, s) ──
    peak_reported(i, j, k, s) ‹447,477 rows›
    ── rule schaefer_voxels(I, J, K, l) :-
        schaefer(l, r),
        ⟨contains⟩(r, (I, J, K)) ──
    δ[r→('I', 'J', 'K')] ‹≤132,032 rows›
    └─ schaefer(l, r) ‹100 rows›
    ── rule ans(l, s) :-
        reports(s, i, j, k),
        schaefer_voxels(i, j, k, l) ──
    ⋈ ‹10,190 rows›
    ├─ reports(s, i, j, k) ‹447,477 rows›
    └─ schaefer_voxels(i, j, k, l) ‹132,032 rows›

From Python, pass ``show_ra=True`` to ``execute_datalog_program`` or ``query``, or a
:class:`~neurolang.frontend.show_ra.ShowRAOptions` such as
``ShowRAOptions(collapse=False, analyze=True)``.

For the full list of options, see ``neurolang-query --help`` or the
:py:mod:`neurolang.utils.cli` module documentation.


Appendix C: Engine Configuration (engines.yaml)
===============================================

See :doc:`engine_configuration` for the full engine registry reference.
