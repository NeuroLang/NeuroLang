from nl_expr.logic import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Negation,
)
from nl_expr.logic.expression_processing import (
    ExtractExistentialPrefix,
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import (
    AbsorbAssertedConjuncts,
    CollapseConjunctions,
    FactorConjunctQuantifiers,
    GuaranteeConjunction,
    MoveNegationsToAtoms,
    MoveQuantifiersUp,
    PushQuantifiersDown,
    RemoveTrivialOperations,
    RemoveUniversalPredicates,
)
from ..probabilistic_ra_utils import is_atom_a_deterministic_relation


AACN = AbsorbAssertedConjuncts()


GC = GuaranteeConjunction()


MNTA = MoveNegationsToAtoms()


MQU = MoveQuantifiersUp()


PQD = PushQuantifiersDown()


RTO = RemoveTrivialOperations()


RUP = RemoveUniversalPredicates()


def _existential_variables_and_body(formula, nested=False):
    """The variables quantified by `formula`, or by its conjuncts
    (`FactorConjunctQuantifiers`), and the conjunction of their bodies,
    or, if `nested`, those of the conjuncts of the bodies too."""
    variables, body = ExtractExistentialPrefix().walk(
        FactorConjunctQuantifiers().walk(RTO.walk(formula))
    )
    variables, body = set(variables), CollapseConjunctions().walk(body)
    if nested and variables:
        inner_variables, body = _existential_variables_and_body(body, True)
        variables |= inner_variables
    return variables, body


def _is_existential_conjunct(formula):
    if isinstance(formula, Negation):
        formula = formula.formula
    return isinstance(formula, ExistentialPredicate)


def _functors(formula):
    return set(atom.functor for atom in extract_logic_atoms(formula))


def _deterministic_symbols(rule, symbol_table):
    return frozenset(
        atom.functor for atom in extract_logic_atoms(rule)
        if is_atom_a_deterministic_relation(atom, symbol_table)
    )


def _union_has_the_same_columns(formula):
    """
    Whether the disjuncts of *formula*, below its existential quantifiers,
    all have its free variables, as the relations of a union need the
    same columns: ``R(x, y) ∨ S(x)`` holds for any ``y`` when ``S(x)``
    does, which the union of their plans cannot give.
    """
    free_variables = extract_logic_free_variables(formula)
    while isinstance(formula, ExistentialPredicate):
        formula = formula.body
    if not isinstance(formula, Disjunction):
        return True
    return all(
        free_variables <= extract_logic_free_variables(disjunct)
        for disjunct in formula.formulas
    )


def _is_negation(component):
    return isinstance(RTO.walk(component), Negation)


def positive_conjuncts_bind_all(conjuncts):
    """Whether every free variable of the `conjuncts` is free in one which
    is not a negation: a difference keeps the columns of its left side."""
    positive = tuple(f for f in conjuncts if not isinstance(f, Negation))
    return extract_logic_free_variables(
        Conjunction(conjuncts)
    ) <= extract_logic_free_variables(Conjunction(positive))


def have_the_same_free_variables(formulas):
    """Inclusion-exclusion is only sound when all conjuncts have the same
    free variables: the disjunctions in the expansion are otherwise
    not range-restricted and the containment test used to compute the
    Möbius weights does not apply.
    """
    free_variables = extract_logic_free_variables(formulas[0])
    return all(
        extract_logic_free_variables(formula) == free_variables
        for formula in formulas[1:]
    )
