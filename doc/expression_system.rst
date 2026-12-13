.. _expression-system:

The Expression System and its Walkers
=====================================

Everything NeuroLang computes with, from a rule parsed from text to a
relational algebra plan, is an *expression*, and everything it does to
those, a rewrite, a check, an evaluation, is a *walker*. This page is what
to know before writing either. The classes are in :mod:`nl_expr`
(:file:`packages/nl_expr/nl_expr`), and :doc:`architecture` says where they
sit.

.. contents:: On this page
   :local:
   :depth: 1


Expressions
-----------

An :class:`~nl_expr.expressions.Expression` is an immutable tree. Its
classes are :class:`~nl_expr.expressions.Symbol` (a name),
:class:`~nl_expr.expressions.Constant` (a Python value),
:class:`~nl_expr.expressions.FunctionApplication` (built by calling an
expression: ``f(a)``), :class:`~nl_expr.expressions.Lambda`,
:class:`~nl_expr.expressions.Statement` and the others of
:file:`nl_expr/expressions.py`. Each layer adds its own subclasses: the
connectives and quantifiers of first-order logic (:file:`nl_expr/logic`),
rules and facts (:file:`nl_core/datalog`), the operators of relational
algebra (:file:`nl_core/relational_algebra`), ``PROB`` and the other
probabilistic constructs (:file:`nl_core/probabilistic`).

An expression has a ``type``, written in brackets, ``Constant[int](1)``, and
unified when expressions combine (:file:`nl_expr/type_system`). Two methods
take it apart and put it back together: ``expression.unapply()`` returns the
arguments it was built from, and ``type(expression).apply(*args)`` (or
``expression.apply(*args)``) builds the same kind of expression from new
ones. A rewrite never changes an expression: it builds a new one.


Patterns
--------

A walker rule says which expressions it is for with a *pattern*
(:meth:`nl_expr.expression_pattern_matching.PatternMatcher.pattern_match`):

- an expression class, ``Conjunction``, matches every instance of it;
- an instance, ``Symbol("a")``, matches the expressions equal to it, and
  ``Negation(Negation(...))`` those of this shape, where ``...`` stands for
  anything: a pattern is an expression with holes;
- ``Constant[bool]`` matches the constants whose type is ``bool`` or below;
- a tuple of patterns matches a tuple of expressions.

A *guard*, a function of the expression returning a boolean, refines it.


Walkers
-------

A walker is a class whose methods are decorated with
``@add_match(pattern, guard)``. ``walker.walk(expression)`` calls the method
of the first pattern, in the order they are written, that matches, the
patterns of the class before those of its base classes, and raises
``NeuroLangPatternMatchingNoMatch`` if none does. The method returns the
result, and walks, with ``self.walk``, what it wants rewritten further.

:class:`~nl_expr.expression_walker.PatternWalker`
   only what its patterns say, nothing is visited unless a rule walks it;
:class:`~nl_expr.expression_walker.ExpressionWalker`
   a ``PatternWalker`` with a last rule that walks the arguments of every
   expression no other rule matched and, if one changed, rebuilds it with
   ``apply``: a rule only states what changes;
:class:`~nl_expr.expression_walker.IdentityWalker`
   a catch-all that returns what it is given, to end a stack of mixins.

A rewrite is the smallest rule of the expression it changes. This is
:class:`~nl_expr.expression_walker.ReplaceSymbolWalker`, whose one rule
changes a symbol, the walker doing the rest:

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

A walker of several steps is *composed*: each step is a mixin, a
``PatternWalker`` of the rules of one logical equivalence, and the class
that uses them lists them with the walker that visits the nodes. From
:file:`nl_expr/logic/transformations.py`:

.. code-block:: python

   class RemoveTrivialOperationsMixin(PatternWalker):
       @add_match(NaryLogicOperator, lambda e: len(e.formulas) == 1)
       def remove_single(self, expression):
           return self.walk(expression.formulas[0])

       @add_match(Negation(Negation(...)))
       def remove_double_negation(self, expression):
           return self.walk(expression.formula.formula)

The mixins of the logic transformations (negation normal form, the order of
quantifiers, the distribution of conjunctions and disjunctions), of Datalog
(:file:`nl_core/datalog/expression_processing.py`) and of the probabilistic
programs (:file:`nl_core/probabilistic/transforms.py`) are those to reuse
before writing a new walker.

``WalkExpressionsOnceMixin`` keeps the result of walking an expression for
the duration of a walk, which a plan that uses an operand twice (a DAG, whose
tree is exponentially larger) needs to be walked in linear time.
``EntryPointPatternWalker`` forces every walk to begin with one pattern, to
check a program against a grammar.


Writing one
-----------

Put the rewrite in a walker, with the smallest pattern for the shape it
changes, and a guard only for what a pattern cannot say, never in a
recursive function over ``isinstance`` tests; build a new expression rather
than changing one; document the rewrite as the logical equivalence it is, and
test it where the walkers it composes with are tested, in the ``tests`` of
its package. These are the *Code Rules* of :doc:`contributing`.
