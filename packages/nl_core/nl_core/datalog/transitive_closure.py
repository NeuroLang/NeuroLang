"""
The transitive closure of an on-demand relation, left to its source: the
pair of rules ``T(x, y) :- p(x, y)`` and ``T(x, z) :- p(x, y), T(y, z)`` (or
``T(x, z) :- T(x, y), p(y, z)``) of a predicate ``T`` with no other rule,
where ``p`` is an on-demand relation that can ask its own closure
(:meth:`~.wrapped_collections.OnDemandRelationalAlgebraSet.closure`), has
for least fixpoint the closure of ``p``: ``T`` is then that relation, read
from its source in one request instead of being derived round by round.
"""

from nl_expr.expression_walker import PatternWalker, add_match
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import Implication, Negation, Union
from nl_expr.logic.expression_processing import (
    extract_conjuncts, extract_logic_atoms, extract_logic_predicates,
)

from .expression_processing import TranslateToDatalogSemantics
from .wrapped_collections import OnDemandRelationalAlgebraSet

Binary = FunctionApplication(Symbol, (Symbol, Symbol))


def _atoms(rule):
    """The conjuncts of the body of *rule*."""
    return extract_conjuncts(rule.antecedent)


class TransitiveClosureRules(PatternWalker):
    """
    Walking the rules of a predicate (a :class:`~nl_expr.logic.Union`)
    gives the predicate ``p`` of which they are the transitive closure, or
    None for any other rules. The variables of an atom are distinct
    symbols; a rule with a constant, or another atom, is not one of them.
    """

    @add_match(
        Union((Implication(Binary, ...), Implication(Binary, ...))),
        lambda union: sorted(
            len(_atoms(rule)) for rule in union.formulas
        ) == [1, 2]
    )
    def base_and_step(self, union):
        base, step = sorted(union.formulas, key=lambda rule: len(_atoms(rule)))
        head, (body,) = base.consequent, _atoms(base)
        if not (
            isinstance(body, FunctionApplication)
            and isinstance(body.functor, Symbol) and body.args == head.args
            and head.args[0] != head.args[1]
            and step.consequent.functor == head.functor
        ):
            return None
        x, z = step.consequent.args
        for first, second in (_atoms(step), _atoms(step)[::-1]):
            if not all(
                isinstance(atom, FunctionApplication) and len(atom.args) == 2
                and all(isinstance(arg, Symbol) for arg in atom.args)
                for atom in (first, second)
            ):
                return None
            y = first.args[1]
            if len({x, y, z}) == 3 and first.args[0] == x and (
                second.args == (y, z)
            ) and (first.functor, second.functor) in (
                (body.functor, head.functor),  # T(x, z) :- p(x, y), T(y, z)
                (head.functor, body.functor),  # T(x, z) :- T(x, y), p(y, z)
            ):
                return body.functor
        return None

    @add_match(...)
    def other(self, expression):
        return None


def negated_functors(expressions):
    """The functors of the atoms negated in the *expressions*, as written
    (operators on atoms) or as rules."""
    translate = TranslateToDatalogSemantics()
    expressions = [translate.walk(e) for e in expressions]
    return {
        atom.functor
        for expression in expressions
        for predicate in extract_logic_predicates(expression)
        if isinstance(predicate, Negation)
        for atom in extract_logic_atoms(predicate.formula)
    }


def on_demand_closures(datalog, bodies=()):
    """
    The relations, by symbol, that replace the predicates of *datalog* that
    are the transitive closure of an on-demand relation whose source asks
    it (see the module): the on-demand set of each, as a constant. A
    predicate negated in a rule of *datalog* or in one of the *bodies* of
    queries is not replaced: the source would be asked its closure alone,
    which the rules do not need.
    """
    table = datalog.symbol_table
    if not any(
        isinstance(stored, Constant)
        and isinstance(stored.value, OnDemandRelationalAlgebraSet)
        for stored in datalog.extensional_database().values()
    ):
        return {}
    rules = TransitiveClosureRules()
    closures = {}
    idb = datalog.intensional_database()
    negated = negated_functors(
        tuple(bodies) + tuple(
            rule.antecedent for union in idb.values()
            if isinstance(union, Union) for rule in union.formulas
        )
    )
    for symbol, union in idb.items():
        p = (
            rules.walk(union)
            if isinstance(union, Union) and symbol not in negated else None
        )
        stored = table.get(p) if p is not None else None
        if isinstance(stored, Constant) and isinstance(
            stored.value, OnDemandRelationalAlgebraSet
        ):
            closure = stored.value.closure()
            if closure is not None:
                closures[symbol] = Constant[stored.type](
                    closure, auto_infer_type=False, verify_type=False
                )
    return closures
