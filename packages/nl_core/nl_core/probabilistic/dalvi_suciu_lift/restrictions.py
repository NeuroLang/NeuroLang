from collections import Counter
from itertools import combinations, product

from nl_expr.expression_walker import (
    ExpressionWalker,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import Conjunction, Quantifier
from ..probabilistic_ra_utils import (
    is_atom_a_deterministic_relation,
    is_atom_a_probabilistic_fact_relation,
)
from ..ranking import selected_relation
from ..shattering import NE

from .separators import _deterministic_relation


def _deterministic_atoms(formulas, symbol_table):
    """The positive deterministic atoms among *formulas*."""
    return [
        f for f in formulas
        if isinstance(f, FunctionApplication)
        and is_atom_a_deterministic_relation(f, symbol_table)
    ]


def _allowed_values(atom, position, symbol_table, cache):
    """The values at *position* of the tuples of the deterministic
    *atom*'s relation with its constants, as a set, kept in *cache*."""
    if (atom, position) not in cache:
        relation = _deterministic_relation(atom, symbol_table)
        values = frozenset()
        if not relation.is_empty():
            # Its columns may be unknown, and its atom is false.
            data = relation.as_pandas_dataframe()
            for i, arg in enumerate(atom.args):
                if isinstance(arg, Constant):
                    data = data[data.iloc[:, i] == arg.value]
            values = frozenset(data.iloc[:, position].unique())
        cache[atom, position] = values
    return cache[atom, position]


class ExcludedConstants(ExpressionWalker):
    """
    In a conjunction, ``v ≠ c`` for a variable ``v`` at a position of a
    probabilistic atom where an atom of the same relation in *query* has
    the constant ``c``, when a positive deterministic atom of the
    conjunction has ``v`` at a position of its relation where no tuple
    has ``c``. The conjunction implies it: shattering on ``c`` then puts
    ``v``'s atom in the tuples without ``c`` alone, where the self-join
    through ``c`` was (``S(0, t) ∧ T(t) ∧ S(t, l)``, ``T`` without 0:
    regions of the thalamus wired to the hippocampus and on).
    """

    def __init__(self, query, symbol_table):
        self.symbol_table = symbol_table
        self.constants = {}
        for _, atom in expression_iterator(query):
            if isinstance(atom, FunctionApplication) and (
                is_atom_a_probabilistic_fact_relation(atom, symbol_table)
            ):
                for i, arg in enumerate(atom.args):
                    if isinstance(arg, Constant):
                        self.constants.setdefault(
                            (atom.functor, i), set()
                        ).add(arg)
        self._values = {}

    @add_match(FunctionApplication)
    def atom(self, atom):
        """Atoms and comparisons are left as they are."""
        return atom

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        if not self.constants:
            return conjunction
        formulas = tuple(self.walk(f) for f in conjunction.formulas)
        deterministic = _deterministic_atoms(formulas, self.symbol_table)
        excluded = {}
        for atom in formulas:
            if not isinstance(atom, FunctionApplication):
                continue
            for i, arg in enumerate(atom.args):
                for constant in self.constants.get((atom.functor, i), ()):
                    if isinstance(arg, Symbol) and any(
                        constant.value not in _allowed_values(
                            d, j, self.symbol_table, self._values
                        )
                        for d in deterministic
                        for j, other in enumerate(d.args) if other == arg
                    ):
                        excluded.setdefault(NE(arg, constant), None)
        excluded = tuple(e for e in excluded if e not in formulas)
        if not excluded and formulas == conjunction.formulas:
            # the walker walks again what it is given anew
            return conjunction
        return Conjunction(formulas + excluded)


class AtomsInScope(ExpressionWalker):
    """
    *query* with each atom ``A`` of a relation (a symbol) replaced by
    ``rewrite(A, scope)``, *scope* being the positive deterministic atoms
    of the conjunctions with a formula containing ``A``, without those
    with a variable quantified between them and ``A``.
    """

    def __init__(self, symbol_table, rewrite):
        self.symbol_table = symbol_table
        self.rewrite = rewrite
        self._scope = ()

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        scope = self._scope
        self._scope += tuple(
            _deterministic_atoms(conjunction.formulas, self.symbol_table)
        )
        formulas = tuple(self.walk(f) for f in conjunction.formulas)
        self._scope = scope
        if all(f is g for f, g in zip(formulas, conjunction.formulas)):
            return conjunction
        return Conjunction(formulas)

    @add_match(Quantifier)
    def quantifier(self, quantifier):
        scope = self._scope
        self._scope = tuple(
            d for d in scope if quantifier.head not in d.args
        )
        body = self.walk(quantifier.body)
        self._scope = scope
        if body is quantifier.body:
            return quantifier
        return quantifier.apply(quantifier.head, body)

    @add_match(FunctionApplication(Symbol, ...))
    def atom(self, atom):
        return self.rewrite(atom, self._scope)


def _restriction(atom, scope, symbol_table, cache):
    """The *restriction* of an atom ``R(..., v, ...)`` of a
    tuple-independent relation is the set of the values allowed at each of
    its positions: its constant, or the values of the positive
    deterministic atoms ``D(..., v, ...)`` of its *scope* (`AtomsInScope`)
    at ``v``'s position in their tuples with their constants. In the
    scope, the atom only holds for tuples of ``R`` with these values
    (``te(d1, g)`` with ``organ(d1, 'brain')``: those of the datasets of
    the brain). Returns the restriction, a dict from position to values,
    and whether a deterministic atom restricts it."""
    restriction = {
        i: frozenset((arg.value,))
        for i, arg in enumerate(atom.args) if isinstance(arg, Constant)
    }
    deterministic = False
    for d in scope:
        for (i, arg), (j, other) in product(
            enumerate(atom.args), enumerate(d.args)
        ):
            if isinstance(arg, Symbol) and arg == other:
                values = _allowed_values(d, j, symbol_table, cache)
                restriction[i] = restriction.get(i, values) & values
                deterministic = True
    return restriction, deterministic


def rename_disjoint_restrictions(query, symbol_table):
    """
    *query* with each atom of a tuple-independent relation ``R`` replaced
    by an atom of the relation of the tuples of ``R`` its restriction
    selects (`_restriction`), when the atoms of ``R`` have several
    restrictions, a deterministic atom restricting one, and any two of
    them allow disjoint sets of values at a position, selecting disjoint
    sets of tuples: the relations are then independent, and the query
    equivalent (``te(d1, g) ∧ organ(d1, 'brain') ∧ te(d2, g) ∧ organ(d2,
    'blood')``, a dataset having one organ, is ``te_brain(d1, g) ∧
    organ(d1, 'brain') ∧ te_blood(d2, g) ∧ organ(d2, 'blood')``, without
    the self-join). The relations are added to *symbol_table*.
    """
    # The columns of the deterministic atoms are read only for the
    # relations with several atoms.
    occurrences = Counter(
        atom.functor for _, atom in expression_iterator(query)
        if isinstance(atom, FunctionApplication)
        and isinstance(atom.functor, Symbol)
        and is_atom_a_probabilistic_fact_relation(atom, symbol_table)
    )
    functors = {f for f, n in occurrences.items() if n > 1}
    if not functors:
        return query
    cache, restrictions, renamed = {}, {}, {}

    def visit(atom, scope):
        """Records the restriction of the atom, with its relation's arity
        and whether a deterministic atom restricts it, and renames it."""
        if atom.functor not in functors:
            return atom
        restriction, deterministic = _restriction(
            atom, scope, symbol_table, cache
        )
        key = (atom.functor, tuple(sorted(restriction.items())))
        restrictions[key] = (
            len(atom.args),
            deterministic or restrictions.get(key, (0, False))[1]
        )
        return renamed[key](*atom.args) if key in renamed else atom

    AtomsInScope(symbol_table, visit).walk(query)
    by_relation = {}
    for (functor, restriction), (arity, deterministic) in (
        restrictions.items()
    ):
        by_relation.setdefault(functor, []).append(
            (restriction, arity, deterministic)
        )
    for functor, group in by_relation.items():
        if len(group) < 2 or not any(r[2] for r in group):
            continue
        if not all(
            _allow_disjoint_values(first, second)
            for (first, _, _), (second, _, _) in combinations(group, 2)
        ):
            continue
        for restriction, arity, _ in group:
            symbol = Symbol.fresh()
            symbol_table[symbol] = selected_relation(
                functor,
                lambda value, offset, restriction=restriction: (
                    value.selection({
                        i + offset: values.__contains__
                        for i, values in restriction
                    })
                ),
                range(arity), symbol_table
            )
            renamed[functor, restriction] = symbol
    if not renamed:
        return query
    return AtomsInScope(symbol_table, visit).walk(query)


def _allow_disjoint_values(first, second):
    """Whether the restrictions *first* and *second* allow disjoint sets
    of values at a position."""
    second = dict(second)
    return any(
        values.isdisjoint(second[i]) for i, values in first if i in second
    )
