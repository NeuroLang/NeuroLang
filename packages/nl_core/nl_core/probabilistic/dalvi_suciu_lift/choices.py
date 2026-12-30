from itertools import combinations
from typing import AbstractSet

import numpy as np

from ... import relational_algebra_provenance as rap
from nl_expr.expression_walker import (
    ExpressionWalker,
    ReplaceExpressionWalker,
    add_match,
)
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    LogicOperator,
    NaryLogicOperator,
    Negation,
    Quantifier,
)
from nl_expr.logic.expression_processing import (
    ExtractConjunctAtoms,
    extract_conjuncts,
    extract_logic_atoms,
    extract_logic_free_variables,
    union_has_the_same_columns,
)
from nl_expr.logic.transformations import (
    CollapseConjunctions,
    existential_variables_and_body,
)
from ...relational_algebra import (
    ExtendedProjection,
    FunctionApplicationListMember,
    Materialise,
    Projection,
    Selection,
    int2columnint_constant,
    str2columnstr_constant,
)
from ...relational_algebra.optimisers import join_in_chunks
from ..deterministic_subqueries import materialised_relation
from ..probabilistic_ra_utils import (
    DeterministicFactSet,
    ProbabilisticChoiceSet,
    ProbabilisticFactSet,
    is_atom_a_probabilistic_choice_relation,
)
from ..shattering import EQ
from ..expression_processing import are_exclusive

from .. import dalvi_suciu_lift as _package
from .connected_components import connected_components
from .helpers import RTO


def _exclusive_disjuncts_plan(disjunction, symbol_table):
    """
    Plan of a union of conjunctive queries whose disjuncts fall into
    mutually exclusive groups: the sum of the plans of the groups.

    Two disjuncts are exclusive when each has, as a conjunct, an atom of
    the same probabilistic choice, the two atoms having different
    constants at a position: they are different tuples of the choice, at
    most one of which is true. The groups are the connected components of
    the graph of the pairs of disjuncts that are not exclusive, so that
    any two disjuncts of different groups are, and, for every answer,

    .. math::

        P\\Big[\\bigvee_i Q_i\\Big]
        = \\sum_g P\\Big[\\bigvee_{i \\in g} Q_i\\Big]

    the disjoint union, planned as the disjoint projection of the union of
    the plans of the groups, each tagged by a column of its number. The
    function returns None when there is a single group. Its proof is in
    ``doc/probabilistic_lifting.rst``.
    """
    atoms = [
        [
            atom for atom in ExtractConjunctAtoms().walk(
                existential_variables_and_body(disjunct)[1]
            )
            if is_atom_a_probabilistic_choice_relation(
                atom, symbol_table
            )
        ]
        for disjunct in disjunction.formulas
    ]
    groups = exclusivity_components(atoms, are_exclusive)
    if len(groups) < 2 or not union_has_the_same_columns(disjunction):
        return None
    attributes = tuple(
        str2columnstr_constant(v.name)
        for v in extract_logic_free_variables(disjunction)
    )
    return disjoint_union_plan(
        [
            _package.dalvi_suciu_lift(
                Disjunction(tuple(
                    disjunction.formulas[i] for i in sorted(group)
                )),
                symbol_table
            )
            for group in groups
        ],
        attributes
    )


def exclusivity_components(items, exclusive):
    """The groups of the indices of the `items`, any two items of
    different groups being `exclusive`: the connected components of the
    graph of the pairs of items that are not."""
    return connected_components(np.array([
        [not exclusive(first, second) for second in items]
        for first in items
    ]))


def disjoint_union_plan(plans, attributes):
    """Plan of the union of mutually exclusive events, the sum of the
    probabilities of the `plans` for each value of the `attributes`: the
    disjoint projection of the union of the plans, each tagged by a column
    of its number."""
    tag = str2columnstr_constant(Symbol.fresh().name)
    tagged = [
        ExtendedProjection(
            plan,
            (FunctionApplicationListMember(Constant[int](i), tag),) +
            tuple(FunctionApplicationListMember(a, a) for a in attributes)
        )
        for i, plan in enumerate(plans)
    ]
    return rap.DisjointProjection(
        join_in_chunks(tagged, rap.Union), attributes
    )


def _materialised_atom(formula, columns, symbol_table):
    """The atom, on the variables `columns`, of a deterministic relation
    of the tuples of `formula`, its relations being replaced by their
    tuples, or None if one of them is not known as a set."""
    relations = {
        atom.functor: _tuples_of(atom.functor, symbol_table)
        for atom in extract_logic_atoms(formula)
        if isinstance(atom.functor, Symbol)
    }
    if any(r is None for r in relations.values()):
        return None
    relation, functor = Symbol.fresh(), Symbol.fresh()
    symbol_table[relation] = materialised_relation(
        formula, columns, relations
    )
    symbol_table[functor] = DeterministicFactSet(relation)
    return functor(*columns)


def _tuples_of(relation, symbol_table):
    """The set of the tuples of a relation, without their probabilities, or
    None if it is not known as a set."""
    entry = relation
    if isinstance(relation, Symbol):
        entry = symbol_table[relation]
    if isinstance(entry, (Projection, Selection)):
        # Shattering and ranking select rows and columns of another relation.
        tuples = _tuples_of(entry.relation, symbol_table)
        return None if tuples is None else entry.apply(
            tuples, entry.unapply()[1]
        )
    relation = entry.relation
    if isinstance(relation, Symbol):
        relation = symbol_table[relation]
    if isinstance(entry, DeterministicFactSet) and isinstance(
        relation, (Constant[AbstractSet], Materialise)
    ):
        return relation
    if (
        isinstance(entry, (ProbabilisticChoiceSet, ProbabilisticFactSet)) and
        isinstance(relation, Constant[AbstractSet]) and
        entry.probability_column == int2columnint_constant(0)
    ):
        return Projection(relation, tuple(
            int2columnint_constant(i)
            for i in range(1, relation.value.arity)
        ))
    return None


def _choice_terms_as_equalities(disjuncts, quantified, symbol_table):
    """The *disjuncts* rewritten by `ChoiceTermsAsEqualities`, at the
    positions of the choice atoms where a disjunct has a *quantified*
    variable, and the fresh variables of the equalities."""
    atoms = [
        atom for disjunct in disjuncts
        for atom in ExtractConjunctAtoms().walk(disjunct)
        if is_atom_a_probabilistic_choice_relation(atom, symbol_table)
    ]
    rewriter = ChoiceTermsAsEqualities(
        {atom.functor for atom in atoms},
        {
            (atom.functor, i) for atom in atoms
            for i, arg in enumerate(atom.args) if arg in quantified
        },
        quantified
    )
    return [rewriter.walk(disjunct) for disjunct in disjuncts], rewriter.fresh


class ChoiceTermsAsEqualities(ExpressionWalker):
    """
    Rewrite the terms `u`, not *quantified*, of the atoms of the choices
    `functors` at the `positions` by the equivalences

    * `C(u) ≡ ∃f (C(f) ∧ f = u)`, `f` being fresh, quantified in front of
      the formula, and recorded in `fresh`;
    * for the atoms of a conjunction, `C(a) ∧ C(f) ≡ C(a) ∧ a = f`, a
      single tuple of `C` being true (Lemma 2), and then
      `∃f (f = a ∧ φ) ≡ φ[a/f]`, `f` being fresh.
    """

    def __init__(self, functors, positions, quantified):
        self.functors = functors
        self.positions = positions
        self.quantified = quantified
        self.fresh = set()

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        conjunction = CollapseConjunctions().walk(Conjunction(tuple(
            self.walk(formula) for formula in conjunction.formulas
        )))
        for atom, fresh_atom in combinations(
            ExtractConjunctAtoms().walk(conjunction), 2
        ):
            substitution = self._same_tuple(atom, fresh_atom)
            if substitution:
                self.fresh -= set(substitution)
                return RTO.walk(
                    ReplaceExpressionWalker(substitution).walk(conjunction)
                )
        return conjunction

    @add_match(FunctionApplication(Symbol, ...))
    def atom(self, atom):
        if atom.functor not in self.functors:
            return atom
        args = tuple(
            Symbol.fresh() if (
                (atom.functor, i) in self.positions and
                arg not in self.quantified
            ) else arg
            for i, arg in enumerate(atom.args)
        )
        if args == atom.args:
            return atom
        self.fresh |= set(args) - set(atom.args)
        return Conjunction((atom.apply(atom.functor, args),) + tuple(
            EQ(new, old) for new, old in zip(args, atom.args) if new != old
        ))

    @add_match(LogicOperator)
    def other_operator(self, operator):
        """A fresh variable quantified in front of the formula changes the
        meaning of what is under a negation, a quantifier or a disjunct."""
        return operator

    def _same_tuple(self, atom, fresh_atom):
        """The substitution of the fresh variables of one of the atoms of
        a choice by the terms of the other, at the positions where they
        differ, or None."""
        if atom.functor != fresh_atom.functor:
            return None
        for a, b in ((atom, fresh_atom), (fresh_atom, atom)):
            differences = {
                y: x for x, y in zip(a.args, b.args) if x != y
            }
            if differences and set(differences) <= self.fresh:
                return differences
        return None


def _has_quantifier(formula):
    """Whether the logic *formula* has a quantifier in it."""
    stack = [formula]
    while stack:
        formula = stack.pop()
        if isinstance(formula, Quantifier):
            return True
        if isinstance(formula, NaryLogicOperator):
            stack += formula.formulas
        elif isinstance(formula, Negation):
            stack.append(formula.formula)
    return False


def _choice_separators(disjuncts, quantified, symbol_table):
    """
    Return the quantified variables of the choice atoms that every one of
    the *disjuncts* has and that can be made the same atom (see
    :func:`disjoint_separator`), the renaming of each disjunct which makes
    them so, and these atoms, as in the first disjunct.
    """
    atoms_by_disjunct = [
        [
            atom for atom in extract_logic_atoms(disjunct)
            if is_atom_a_probabilistic_choice_relation(atom, symbol_table)
            and atom in extract_conjuncts(disjunct)
        ]
        for disjunct in disjuncts
    ]
    substitutions = [{} for _ in disjuncts]
    separators = set()
    separator_atoms = []
    for functor in {atom.functor for atom in atoms_by_disjunct[0]}:
        atoms = []
        for disjunct_atoms in atoms_by_disjunct:
            same = {a for a in disjunct_atoms if a.functor == functor}
            if len(same) != 1:
                break
            atoms.append(same.pop())
        else:
            renamings = _align_choice_atoms(atoms, quantified)
            if renamings is None or not _renamings_are_safe(
                disjuncts, substitutions, renamings
            ):
                continue
            target = [
                arg for arg in atoms[0].args if arg in quantified
            ]
            if not target:
                continue
            separators.update(target)
            separator_atoms.append(atoms[0])
            for substitution, renaming in zip(substitutions, renamings):
                substitution.update(renaming)
    return separators, substitutions, set(separator_atoms)


def _renamings_are_safe(disjuncts, substitutions, renamings):
    """
    Whether each renaming of a disjunct captures none of its variables (a
    variable is renamed into one the disjunct does not have) and agrees
    with the renaming of the disjunct already chosen for other choices.
    """
    for disjunct, substitution, renaming in zip(
        disjuncts, substitutions, renamings
    ):
        variables = extract_logic_free_variables(disjunct)
        for term, target in renaming.items():
            if target in variables or substitution.get(term, target) != (
                target
            ):
                return False
    return True


def _align_choice_atoms(atoms, quantified):
    """
    Return, for each of the choice *atoms*, the renaming of its quantified
    variables into those of the first atom, or None if they cannot be made
    the same atom: at a position, the terms must be all quantified
    variables, or all the same free variable or constant.
    """
    first = atoms[0]
    renamings = [{}]
    for atom in atoms[1:]:
        renaming = {}
        for term, target in zip(atom.args, first.args):
            if target in quantified:
                if term not in quantified or (
                    renaming.get(term, target) != target
                ):
                    return None
                if term != target:
                    renaming[term] = target
            elif term != target:
                return None
        if len(set(renaming.values())) != len(renaming):
            return None
        renamings.append(renaming)
    return renamings
