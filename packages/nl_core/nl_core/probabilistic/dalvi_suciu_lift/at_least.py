import operator
from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from itertools import chain, combinations, permutations
from typing import AbstractSet

from nl_expr.config import config
from nl_expr.expression_walker import (
    ExpressionWalker,
    ReplaceExpressionWalker,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Negation,
)
from nl_expr.logic.expression_processing import (
    extract_conjuncts,
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import existential_variables_and_body
from ...relational_algebra import int2columnint_constant
from ..deterministic_subqueries import materialised_relation
from ..expression_processing import STRICT_COMPARISONS, is_comparison
from ..probabilistic_ra_utils import (
    ProbabilisticFactSet,
    is_atom_a_deterministic_relation,
)

from .choices import _tuples_of


def _at_least_shape(formula):
    """The atom `R(ū)`, its variable `x` and the variables `x_1, …, x_k`
    of `formula` if it is `_at_least_plan`'s query with `R(ū)` as the only
    atom of each copy, `x` its only quantified variable, and no other
    atom, or None."""
    parsed = _at_least_copies(formula)
    if parsed is None:
        return None
    xs, ((x, ys, atoms), *_), outside = parsed
    if not (outside == () and not ys and len(atoms) == 1):
        return None
    atom, = atoms
    if not (
        isinstance(atom, FunctionApplication) and
        isinstance(atom.functor, Symbol)
    ):
        return None
    return atom, x, xs


def _at_least_copies(formula):
    """The variables `x_1, …, x_k`, the copies and the atoms outside
    them of `formula` if it is the query of `_at_least_plan`, or None."""
    variables, body = existential_variables_and_body(formula, True)
    conjuncts = extract_conjuncts(body)
    comparisons = [
        f for f in conjuncts if is_comparison(f) and set(f.args) <= variables
    ]
    xs = sorted(
        set(chain.from_iterable(c.args for c in comparisons)),
        key=lambda v: v.name
    )
    if not (
        len(xs) >= 2 and
        all(c.functor.value in STRICT_COMPARISONS for c in comparisons) and
        Counter(frozenset(c.args) for c in comparisons) ==
        Counter(map(frozenset, combinations(xs, 2))) and
        _comparisons_have_an_order(comparisons)
    ):
        return None
    copies, outside = _copies_by_quantified_variable(
        [f for f in conjuncts if f not in comparisons], variables, xs
    )
    if copies is None:
        return None
    return xs, copies, tuple(outside)


def _copies_by_quantified_variable(atoms, variables, xs):
    """The copies of `atoms` by `x` of `xs`, each the `x`, the other
    `variables` connected to it by the atoms and the atoms, sorted by
    `x`; and the conditions on none of them, the atoms without
    `variables` and the `_conditions` of the others; or None if there is
    not one copy for each `x`, the same up to the renaming of `x` and its
    variables (those that occur once being told apart by their place, and
    the others compared by the permutations of the at most
    ``[PROBABILISTIC_SOLVER] max_copy_variables`` of them)."""
    root = {v: v for v in variables}

    def find(v):
        while root[v] != v:
            root[v] = root[root[v]]
            v = root[v]
        return v

    for atom in atoms:
        first, *others = extract_logic_free_variables(atom) & variables or [
            None
        ]
        for other in others:
            root[find(other)] = find(first)
    groups = defaultdict(list)
    outside = []
    for atom in atoms:
        quantified = extract_logic_free_variables(atom) & variables
        if quantified:
            groups[find(next(iter(quantified)))].append(atom)
        else:
            outside.append(atom)
    copies = []
    for x in xs:
        ys = {v for v in variables if find(v) == find(x)} - {x}
        if not (ys.isdisjoint(xs) and groups.get(find(x))):
            return None, None
        copies.append((x, ys, tuple(groups.pop(find(x)))))
    if not all(_is_renaming(copy, copies[0]) for copy in copies[1:]):
        return None, None
    return copies, tuple(dict.fromkeys(outside)) + _conditions(
        groups, variables, find
    )


def _conditions(groups, variables, find):
    """The conjunctions of `groups`, connected by `variables` of none of
    the copies, as closed existentials, one of those which are the same up
    to the renaming of their variables: `∃y φ(y) ∧ ∃z φ(z) ≡ ∃y φ(y)`."""
    kept = []
    for root, atoms in groups.items():
        condition = (None, {v for v in variables if find(v) == root}, atoms)
        if not any(_is_renaming(condition, other) for other in kept):
            kept.append(condition)
    conditions = []
    for _, ys, atoms in kept:
        condition = Conjunction(tuple(atoms))
        for y in sorted(ys, key=lambda v: v.name):
            condition = ExistentialPredicate(y, condition)
        conditions.append(condition)
    return tuple(conditions)


def _is_renaming(copy, other):
    """Whether the atoms of `copy`, `(x, Y, atoms)`, are those of `other`
    up to the renaming of `x` and `Y`."""
    place = Symbol.fresh()
    x, ys, atoms = _name_by_place(copy, place)
    x_other, ys_other, atoms_other = _name_by_place(other, place)
    ys = sorted(ys, key=lambda v: v.name)
    ys_other = sorted(ys_other, key=lambda v: v.name)
    if len(ys_other) != len(ys) or len(ys) > config.getint(
        "PROBABILISTIC_SOLVER", "max_copy_variables"
    ):
        return False
    renamed_x = {} if x is None else {x: x_other}
    return any(
        Counter(
            ReplaceExpressionWalker(
                {**renamed_x, **dict(zip(ys, p))}
            ).walk(f) for f in atoms
        ) == Counter(atoms_other)
        for p in permutations(ys_other)
    )


def _name_by_place(copy, place):
    """The `copy` `(x, Y, atoms)` with each variable of `Y` that occurs
    once replaced by `place`, and removed from `Y`: two copies are the
    same up to the renaming of such variables when they are then equal."""
    x, ys, atoms = copy
    occurrences = Counter(
        expression for atom in atoms
        for _, expression in expression_iterator(atom)
        if expression in ys
    )
    once = {y: place for y, times in occurrences.items() if times == 1}
    walker = ReplaceExpressionWalker(once)
    return x, ys - set(once), tuple(walker.walk(atom) for atom in atoms)


def _comparisons_have_an_order(comparisons):
    """Whether some total order of their variables satisfies the strict
    `comparisons` (`≠` always does): the graph of `<` has no cycle."""
    graph = defaultdict(set)
    for c in comparisons:
        if c.functor.value is operator.lt:
            graph[c.args[1]].add(c.args[0])
        elif c.functor.value is operator.gt:
            graph[c.args[0]].add(c.args[1])
    try:
        TopologicalSorter(graph).prepare()
    except CycleError:
        return False
    return True


class AtLeastOutsideAFilter(ExpressionWalker):
    """
    In a disjunction, `Q_k`, at least `k` values of `x` for which `R(ū)`
    holds, of `_at_least_plan`, with `A = ∃x (R(ū) ∧ φ(x))`, `φ` a
    conjunction of deterministic atoms whose only variable is `x`, `R`
    tuple-independent and in no other atom of *query*:

        A ∨ Q_k ≡ A ∨ Q_k[R'/R],   R'(x, v̄) := R(ū) ∧ ¬φ(x),

    `v̄` being the free variables of `R(ū)`: if `R(ū)` holds for a value
    of `x` satisfying `φ`, `A` holds, otherwise its values are those of
    `R'`. `R'` is a fresh tuple-independent relation, the tuples of `R`
    outside `φ`, of which `A` has none: the two disjuncts are
    independent. Without `φ`, `Q_k` implies `A` and is removed.
    """

    def __init__(self, query, symbol_table):
        self.symbol_table = symbol_table
        self.functors = Counter(
            atom.functor for atom in extract_logic_atoms(query)
        )

    @add_match(
        Disjunction,
        lambda disjunction: any(
            _at_least_shape(formula) is not None
            for formula in disjunction.formulas
        )
    )
    def disjunction(self, disjunction):
        for at_least, filtered in permutations(disjunction.formulas, 2):
            rewritten = self._outside_the_filter(at_least, filtered)
            if rewritten is not at_least:
                return Disjunction(tuple(
                    f for f in (
                        rewritten if f is at_least else f
                        for f in disjunction.formulas
                    ) if f is not None
                ))
        return disjunction

    def _outside_the_filter(self, at_least, filtered):
        """`Q_k[R'/R]`, or None if `Q_k` is removed, or `Q_k` itself if
        the rewrite does not apply."""
        shape = _at_least_shape(at_least)
        variables, body = existential_variables_and_body(filtered, True)
        if shape is None or len(variables) != 1:
            return at_least
        atom, x, xs = shape
        y, = variables
        conjuncts = extract_conjuncts(body)
        filters = tuple(
            f for f in conjuncts
            if f != ReplaceExpressionWalker({x: y}).walk(atom)
        )
        if not (
            len(filters) == len(conjuncts) - 1 and
            all(
                isinstance(f, FunctionApplication) and
                is_atom_a_deterministic_relation(f, self.symbol_table) and
                extract_logic_free_variables(f) <= {y} for f in filters
            )
        ):
            return at_least
        if not filters:
            return None
        if self.functors[atom.functor] != len(xs) + 1:
            return at_least
        restricted = self._restricted(atom, x, ReplaceExpressionWalker(
            {y: x}
        ).walk(Conjunction(filters)))
        if restricted is None:
            return at_least
        return ReplaceExpressionWalker({
            ReplaceExpressionWalker({x: v}).walk(atom):
            ReplaceExpressionWalker({x: v}).walk(restricted)
            for v in xs
        }).walk(at_least)

    def _restricted(self, atom, x, filters):
        """The atom `R'(x, v̄)` of the fresh relation of the tuples of
        `R(ū)` with their probabilities and `x` outside `filters`, or
        None if a relation is not known as a set."""
        entry = self.symbol_table[atom.functor]
        if not isinstance(entry, ProbabilisticFactSet):
            return None
        tuples = self.symbol_table.get(entry.relation)
        relations = {
            f.functor: _tuples_of(f.functor, self.symbol_table)
            for f in filters.formulas
        }
        if not (
            isinstance(tuples, Constant[AbstractSet]) and
            entry.probability_column == int2columnint_constant(0) and
            None not in relations.values()
        ):
            return None
        probability, weighted = Symbol.fresh(), Symbol.fresh()
        relations[weighted] = tuples
        columns = (x,) + tuple(dict.fromkeys(
            arg for arg in atom.args if isinstance(arg, Symbol) and arg != x
        ))
        relation, functor = Symbol.fresh(), Symbol.fresh()
        self.symbol_table[relation] = materialised_relation(
            Conjunction((
                weighted(probability, *atom.args), Negation(filters)
            )),
            (probability,) + columns, relations
        )
        self.symbol_table[functor] = ProbabilisticFactSet(
            relation, int2columnint_constant(0)
        )
        return functor(*columns)
