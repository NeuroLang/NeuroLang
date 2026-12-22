.. _expression-system:

The Expression System and its Walkers
=====================================

Everything NeuroLang computes with, from a rule parsed from text to a
relational algebra plan, is an expression, and everything it does to
expressions, a rewrite, a check or an evaluation, is a walker. This page says
what to know before writing either, in the order in which they meet: the
expressions, the patterns that select them and the walkers that rewrite them.
The classes are in :file:`packages/nl_expr/nl_expr`, the first package of
:doc:`architecture`.

.. contents:: On this page
   :local:
   :depth: 1


Expressions
-----------

An expression is a tree that is never changed once built, and a rewrite builds
a new one. Its classes are ``Symbol`` for a name,
``Constant`` for a Python value,
``FunctionApplication`` for a call such as ``f(a)``,
``Lambda``, ``Statement``
and the others of :file:`nl_expr/expressions.py`. Each layer adds its own
subclasses: the connectives and quantifiers of first-order logic in
:file:`nl_expr/logic`, rules and facts in :file:`nl_core/datalog`, the
operators of relational algebra in :file:`nl_core/relational_algebra`, and
``PROB`` and the other probabilistic constructs in
:file:`nl_core/probabilistic`.

To rewrite an expression, a walker takes it apart and builds it again.
``expression.unapply()`` returns the arguments it was built from, and
``expression.apply(*args)`` builds the same kind of expression from new ones.
An expression also has a type, written in brackets as in ``Constant[int](1)``
and unified when expressions combine, in :file:`nl_expr/type_system`. Hence a
generic walker needs to know nothing of the class it rebuilds.


Patterns
--------

To say which expressions a rule is for, a walker uses a pattern, which is an
expression with holes. A class matches its instances, an instance such as
``Symbol("a")`` matches the expressions equal to it, and ``...`` stands for
anything, so that ``Negation(Negation(...))`` matches a double negation. The
pattern ``Constant[bool]`` matches the constants whose type is ``bool`` or
below, and a tuple of patterns matches a tuple of expressions, as
``pattern_match``
details. A guard, a function of the expression that returns a boolean,
refines a pattern. Hence the shape of an expression is stated in the rule, and
a guard is for what a shape cannot say.


Walkers
-------

A walker is a class whose methods are decorated with
``@add_match(pattern, guard)``, and ``walker.walk(expression)`` calls the
method of the first pattern that matches. The patterns are tried in the order
they are written, those of the class before those of its base classes, and
``NeuroLangPatternMatchingNoMatch`` is raised when none matches. A method
returns the result, and walks with ``self.walk`` what it wants rewritten
further.

``PatternWalker``
   visits only what its patterns say, so that nothing is visited unless a rule
   walks it;
``ExpressionWalker``
   is a ``PatternWalker`` with a last rule that walks the arguments of every
   expression no other rule matched, tuple arguments too, rebuilds it with
   ``apply`` if one changed, and walks the rebuilt expression again until no
   rule changes it, so that a rule that never converges loops forever.
   Arguments that are unchanged are not walked again, so this is only right for
   rules whose result does not depend on what is walked in between (side
   effects, or state such as the symbol table changing);
``IdentityWalker``
   is a catch-all that returns what it is given, to end a stack of mixins.

To keep a rewrite small, a rule states only what changes and the walker does
the rest. ``ReplaceSymbolWalker`` is the
example, whose one rule changes a symbol wherever it is in an expression:

.. code-block:: python

   class ReplaceSymbolWalker(ExpressionWalker):
       def __init__(self, symbol_replacements):
           self.symbol_replacements = symbol_replacements

       @add_match(Symbol)
       def replace_free_variable(self, symbol):
           if symbol.name in self.symbol_replacements:
               replacement = self.symbol_replacements[symbol.name]
               replacement_type = unify_types(symbol.type, replacement.type)
               return replacement.cast(replacement_type)
           else:
               return symbol

To compose steps, each step is a mixin, and the class that uses them lists
them in front of the walker that visits the nodes. A mixin is a
``PatternWalker`` of one or a few equivalences, such as this one from
:file:`nl_expr/logic/transformations.py`:

.. code-block:: python

   class RemoveTrivialOperationsMixin(PatternWalker):
       @add_match(NaryLogicOperator, lambda e: len(e.formulas) == 1)
       def remove_single(self, expression):
           return self.walk(expression.formulas[0])

       @add_match(Negation(Negation(...)))
       def remove_double_negation(self, expression):
           return self.walk(expression.formula.formula)

The pattern of the second rule, ``Negation(Negation(...))``, matches a doubly
negated expression and binds the hole to what lies under the two negations,
which the rule returns:

.. image:: _static/architecture/walker.svg
   :class: only-light
   :alt: The pattern Negation(Negation(...)) matches a doubly negated expression, binds the hole to the subexpression f(a), and the rule returns that subexpression.

.. image:: _static/architecture/walker-dark.svg
   :class: only-dark
   :alt: The pattern Negation(Negation(...)) matches a doubly negated expression, binds the hole to the subexpression f(a), and the rule returns that subexpression.

and the composition is a class of the same file, which puts the mixin in
front of the walker that visits the nodes:

.. code-block:: python

   class RemoveTrivialOperations(
       RemoveTrivialOperationsMixin,
       RemoveDuplicatedConjunctsDisjunctsMixin,
       LogicExpressionWalker,
   ):
       pass

Hence a new rewrite begins as a search among the existing mixins, those of the
logic transformations, of Datalog in
:file:`nl_core/datalog/expression_processing.py` and of the probabilistic
programs in :file:`nl_core/probabilistic/transforms.py`.

To walk a plan whose operations use an operand twice, a walker must not visit
the operand twice, because such a plan is a DAG whose tree is exponentially
larger. ``WalkExpressionsOnceMixin`` keeps the result of walking an
expression, keyed by the identity of the object, for the duration of a walk,
and is only for walkers whose result does not change during a walk.
``WalkSharedExpressionsOnceMixin`` keeps only the results of the expressions
that are the argument of several others. Hence a walk takes the time of the
distinct expressions, not of the tree. ``EntryPointPatternWalker`` is the
other mixin to know: it forces every walk to begin with one pattern, declared
with ``add_entry_point_match``, to check a program against a grammar, and the
class raises without one.


Writing one
-----------

A new walker follows the *Code Rules* of :doc:`contributing`, which say how
small its patterns are and which mixins it reuses.
