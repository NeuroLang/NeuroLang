from nl_expr.exceptions import NotUnateException, UnsupportedSolverError
from nl_expr.logic import Conjunction, Disjunction, Negation, Quantifier
from nl_expr.logic.expression_processing import (
    extract_conjuncts,
    extract_logic_atoms,
    extract_logic_free_variables,
    extract_logic_predicates,
    is_existential_conjunct,
)
from nl_expr.logic.transformations import convert_to_pnf_with_dnf_matrix
from ..expression_processing import is_builtin, is_comparison
from ..probabilistic_ra_utils import is_atom_a_deterministic_relation
from ..transforms import convert_rule_to_ucq

from .helpers import RTO


def _fails_the_checks(flat_query, shattered_query, symbol_table):
    """Whether the query uses two kinds of quantifiers or is not unate."""
    try:
        _verify_that_the_query_has_one_quantifier(flat_query)
        _verify_that_the_query_is_unate(shattered_query, symbol_table)
    except NotUnateException:
        return True
    return False


def _verify_that_the_query_has_no_builtins(shattered_query, cpl_program):
    """Builtins are only allowed as comparisons within existential
    conjuncts or disjuncts, possibly negated, see
    `comparison_conjunct_plan` and `_independent_disjunction_plan`, or as
    conjuncts, whose variables are free, see
    `_lift_with_dependent_negations`.
    """
    antecedent = RTO.walk(shattered_query.antecedent)
    if isinstance(antecedent, (Conjunction, Disjunction)):
        formulas = antecedent.formulas
    else:
        formulas = (antecedent,)
    if any(
        is_builtin(atom, known_builtins=cpl_program.builtins()) and not (
            is_comparison(atom) and (
                is_existential_conjunct(formula) or formula == atom
            )
        )
        for formula in formulas
        for atom in extract_logic_atoms(formula)
    ):
        raise UnsupportedSolverError(
            "Builtins not allowed for Dalvi-Suciu lifting"
        )


def _verify_that_the_query_is_unate(query, symbol_table):
    positive_relational_symbols = set()
    negative_relational_symbols = set()

    query = convert_rule_to_ucq(query)
    query = convert_to_pnf_with_dnf_matrix(query)
    for predicate in extract_logic_predicates(query):
        if isinstance(predicate, Negation):
            atom = predicate.formula
        else:
            atom = predicate
        if (
            is_comparison(atom) or
            is_atom_a_deterministic_relation(atom, symbol_table)
        ):
            continue
        if isinstance(predicate, Negation):
            while isinstance(predicate, Negation):
                predicate = predicate.formula
            negative_relational_symbols.add(predicate.functor)
        else:
            positive_relational_symbols.add(predicate.functor)

    if not positive_relational_symbols.isdisjoint(negative_relational_symbols):
        raise NotUnateException(f"Query {query} is not unate")


def _verify_that_the_query_has_one_quantifier(query):
    query = convert_rule_to_ucq(query)
    query = convert_to_pnf_with_dnf_matrix(query)
    if not isinstance(query, Quantifier):
        return

    first_quantifier = type(query)
    query_act = query.body
    while isinstance(query_act, Quantifier):
        if not isinstance(query_act, first_quantifier):
            raise NotUnateException(
                f"Query {query} uses two types of quantifiers"
            )
        query_act = query_act.body


def _clauses_are_range_restricted(cnf):
    """
    Whether no clause of the conjunction *cnf* is a disjunction with a
    disjunct that does not bind a free variable of the clause by a
    positive atom.

    The clauses are lifted apart, each into a relation of its free
    variables. A clause such as :math:`\\exists s\\, M(s, t) \\lor \\lnot
    L(t)` is not safe range, although the conjunction it comes from is: the
    negated atom is only restricted by the other conjuncts. The conversion
    to conjunctive normal form of a union of safe rules, with a negation in
    one, makes such clauses when it factors out a shared atom. A clause
    that is a negation alone is one of a conjunction, whose negative
    components are differences, and is not a disjunction.
    """
    clauses = extract_conjuncts(cnf)
    for clause in clauses:
        free = extract_logic_free_variables(clause)
        matrix = clause
        while isinstance(matrix, Quantifier):
            matrix = matrix.body
        if not isinstance(matrix, Disjunction):
            continue
        for disjunct in matrix.formulas:
            restricted = set()
            for formula in extract_logic_predicates(disjunct):
                if not isinstance(formula, Negation) and not (
                    is_comparison(formula)
                ):
                    restricted |= extract_logic_free_variables(formula)
            if not (free & extract_logic_free_variables(disjunct)) <= (
                restricted
            ):
                return False
    return True
