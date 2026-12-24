from ... import relational_algebra_provenance as rap
from ...datalog.translate_to_named_ra import TranslateToNamedRA
from nl_expr.expression_walker import ReplaceExpressionWalker, ReplaceVariables
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Disjunction, ExistentialPredicate
from nl_expr.logic.expression_processing import (
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import convert_to_pnf_with_dnf_matrix
from ...relational_algebra import str2columnstr_constant
from ...relational_algebra.optimisers import join_in_chunks
from ..deterministic_subqueries import materialised_relation
from ..probabilistic_ra_utils import (
    DeterministicFactSet,
    is_atom_a_deterministic_relation,
)
from ..transforms import add_existentials_except

from .. import dalvi_suciu_lift as _package
from .choices import (
    _choice_separators,
    _choice_terms_as_equalities,
    _has_quantifier,
    _materialised_atom,
    _tuples_of,
)
from .helpers import RTO
from .ra_solver import SupportOfNamedProjections


def disjoint_separator(query, symbol_table):
    """
    The disjoint projection of a union of conjunctive queries on the
    variables of its probabilistic choices, the counterpart, for choices,
    of the projection on a separator variable [Dalvi2012]_.

    The query is rewritten in prenex normal form with a DNF matrix,
    :math:`\\exists \\bar y\\, \\bigvee_i Q_i`. A choice :math:`C` is a
    separator when every disjunct has a single atom of it, :math:`C(\\bar
    u_i)`, and these atoms can be made the same atom :math:`C(\\bar z)`:
    position by position, either all their terms are quantified variables,
    which are renamed to those of the first disjunct, or they are all the
    same free variable or constant. Then every :math:`Q_i(\\bar a)` implies
    :math:`C(\\bar a)`, the tuples of a choice are mutually exclusive, so
    the events :math:`\\bigvee_i Q_i(\\bar a)` for different values
    :math:`\\bar a` of the renamed variables are too, and

    .. math::

        P\\Big[\\exists \\bar z \\bigvee_i Q_i\\Big]
        = \\sum_{\\bar a} P\\Big[\\bigvee_i Q_i(\\bar a)\\Big]

    the disjoint projection of Suciu et al. (2011, section 4.3.1),
    applied to a union of conjunctive queries. When the other atoms are
    deterministic, :math:`P[C(\\bar a) \\land D(\\bar a)] =
    P[C(\\bar a)]\\,[D(\\bar a)]`, planned as the choice joined with the
    support of the deterministic union, whatever the number of
    disjuncts; otherwise the union is lifted for every :math:`\\bar a` by
    the other rules, or, if they decline it and the rest has no other
    atom of the choices, as the choice atoms joined with the rest, in
    which they are replaced by the deterministic relations of their
    tuples. A conjunctive query is the union of a single disjunct.

    The rule declines a union with a disjunct without a free variable of
    the query, true for every value of it, which a plan cannot give. Its
    proof is in ``doc/probabilistic_lifting.rst``.

    Returns whether the rule applies and its plan.
    """
    free_variables = extract_logic_free_variables(query)
    matrix = convert_to_pnf_with_dnf_matrix(query)
    quantified = set()
    while isinstance(matrix, ExistentialPredicate):
        quantified.add(matrix.head)
        matrix = matrix.body
    if isinstance(matrix, Disjunction):
        disjuncts = list(matrix.formulas)
    else:
        disjuncts = [matrix]
    if any(
        _has_quantifier(disjunct) for disjunct in disjuncts
    ):
        # The renaming of a disjunct's variables assumes the prenex form:
        # no quantifier in a disjunct could capture a renamed variable.
        return False, None
    if any(
        not free_variables <= extract_logic_free_variables(disjunct)
        for disjunct in disjuncts
    ):
        # A disjunct without a free variable is true for every value of
        # it, which a plan cannot give.
        return False, None
    disjuncts, equalities = _choice_terms_as_equalities(
        disjuncts, quantified, symbol_table
    )
    quantified |= equalities
    separators, substitutions, choice_atoms = _choice_separators(
        disjuncts, quantified, symbol_table
    )
    if not separators:
        return False, None
    disjuncts = [
        ReplaceVariables(substitution).walk(disjunct)
        if substitution else disjunct
        for disjunct, substitution in zip(disjuncts, substitutions)
    ]
    kept = free_variables | separators
    attributes = tuple(
        str2columnstr_constant(v.name) for v in free_variables
    )
    remainder_atoms = [
        atom for disjunct in disjuncts
        for atom in extract_logic_atoms(disjunct)
        if atom not in choice_atoms
    ]
    if all(
        isinstance(atom.functor, Constant) or
        is_atom_a_deterministic_relation(atom, symbol_table)
        for atom in remainder_atoms
    ):
        # Every disjunct is the choice atoms conjoined with deterministic
        # atoms or builtins, the same in every world: P[C(a) and D(a)] =
        # P[C(a)] [D(a)], D being the deterministic union.
        deterministic = RTO.walk(Disjunction(tuple(disjuncts)))
        if isinstance(deterministic, Disjunction):
            # The variables a disjunct alone has are projected in the
            # disjunct, so that the branches of the union have the same
            # columns.
            deterministic = Disjunction(tuple(
                add_existentials_except(disjunct, kept)
                for disjunct in deterministic.formulas
            ))
        else:
            deterministic = add_existentials_except(deterministic, kept)
        # D is computed as a set, the choice atoms in it being
        # replaced by their tuples.
        deterministic_atom = _materialised_atom(
            deterministic, sorted(kept, key=lambda v: v.name), symbol_table
        )
        if deterministic_atom is not None:
            plan = join_in_chunks([
                TranslateToNamedRA().walk(deterministic_atom),
                *(TranslateToNamedRA().walk(atom) for atom in choice_atoms),
            ])
            return True, rap.DisjointProjection(plan, attributes)
        # Otherwise D(a) is given by its support, the choice atoms in it
        # being replaced by their support, so that every label in D is 0
        # or 1, as a negation (a difference) needs.
        choice_plans = {
            atom: TranslateToNamedRA().walk(atom) for atom in choice_atoms
        }
        deterministic_plan = ReplaceExpressionWalker({
            plan: rap.Support(plan) for plan in choice_plans.values()
        }).walk(SupportOfNamedProjections().walk(
            TranslateToNamedRA().walk(deterministic)
        ))
        support = rap.Support(rap.Projection(
            deterministic_plan,
            tuple(str2columnstr_constant(v.name) for v in kept),
        ))
        plan = join_in_chunks([support, *choice_plans.values()])
        return True, rap.DisjointProjection(plan, attributes)
    if equalities:
        # The equalities are only translated in a deterministic rest.
        return False, None
    body = add_existentials_except(
        RTO.walk(Disjunction(tuple(disjuncts))), kept
    )
    plan = _package.dalvi_suciu_lift(body, symbol_table)
    tuples = {atom.functor: _tuples_of(atom, symbol_table)
              for atom in choice_atoms}
    if not _package.is_pure_lifted_plan(plan) and not any(
        atom.functor in tuples for atom in remainder_atoms
    ) and None not in tuples.values():
        # The rest is independent of the choices: P[C(a) and R(a)] =
        # P[C(a)] P[D_C(a) and R(a)], D_C the tuples of C, which give the
        # rest of every disjunct the variables of C.
        padding = {}
        for atom in choice_atoms:
            columns = [Symbol.fresh() for _ in atom.args]
            relation, padding[atom.functor] = Symbol.fresh(), Symbol.fresh()
            symbol_table[relation] = materialised_relation(
                atom.functor(*columns), columns, tuples
            )
            symbol_table[padding[atom.functor]] = DeterministicFactSet(
                relation
            )
        plan = join_in_chunks([
            _package.dalvi_suciu_lift(
                ReplaceExpressionWalker({
                    atom: padding[atom.functor](*atom.args)
                    for atom in choice_atoms
                }).walk(body), symbol_table
            ),
            *(TranslateToNamedRA().walk(atom) for atom in choice_atoms),
        ])
    return True, rap.DisjointProjection(plan, attributes)
