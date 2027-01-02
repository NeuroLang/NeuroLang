import numpy as np

from nl_expr.exceptions import NonLiftableException, NotInFONegE
from nl_expr.expression_walker import ReplaceExpressionWalker, add_match
from nl_expr.expressions import Symbol
from nl_expr.logic import (
    Conjunction,
    ExistentialPredicate,
    NaryLogicOperator,
    Negation,
    Quantifier,
)
from nl_expr.logic.expression_processing import (
    extract_functors,
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import (
    ExtractConjunctiveQueryWithNegation,
    GuaranteeConjunction,
    GuaranteeDisjunction,
    LogicExpressionWalker,
)
from ...datalog.range_restriction import binds_its_variables
from ..transforms import (
    CNF_SIZE,
    DNF_SIZE,
    MNA,
    convert_to_cnf_existential_ucq,
    convert_to_dnf_existential_ucq,
    minimize_ucq_in_cnf,
    minimize_ucq_in_dnf,
    verify_the_expansion_is_bounded,
)

from .helpers import MNTA, PQD, RUP


class OpaqueNegations(LogicExpressionWalker):
    """
    Replace each negated conjunction, quantified or not, that binds its
    variables as written by an atom of a fresh relation on its free
    variables, kept in `negations`. The normal forms then hold for any
    relation, so for the negation, and do not split it from the atom that
    restricts it.
    """

    def __init__(self):
        self.negations = {}

    def restore(self, expression):
        """Put the negations back in place of their atoms."""
        return ReplaceExpressionWalker(
            {atom: negation for negation, atom in self.negations.items()}
        ).walk(expression)

    @add_match(Negation, lambda negation: isinstance(
        negation.formula, (Conjunction, ExistentialPredicate)
    ))
    def negated_conjunction(self, negation):
        # The guard is judged on the negation as written: this formula is
        # walked again once an inner negation is an atom, which would seem
        # to bind its variables, and `restore` replaces only once.
        if not binds_its_variables(self.restore(negation.formula)):
            formula = self.walk(negation.formula)
            if formula == negation.formula:
                return negation
            return Negation(formula)
        if negation not in self.negations:
            self.negations[negation] = Symbol.fresh()(*sorted(
                extract_logic_free_variables(negation), key=lambda v: v.name
            ))
        return self.negations[negation]


def convert_ucq_to_ccq(rule, transformation='CNF'):
    """Given a UCQ expression, this function transforms it into a connected
    component expression following the definition provided by Dalvi Suciu[1]
    in section 2.6 Special Query Expressions. The transformation can be
    parameterized to apply a CNF or DNF transformation, as needed.

    [1] Dalvi, N. & Suciu, D. The dichotomy of probabilistic inference
    for unions of conjunctive queries. J. ACM 59, 1–87 (2012).

    Parameters
    ----------
    rule : Definition
        UCQ expression

    Returns
    -------
    NAryLogicOperation
        Transformation of the initial expression
        in a connected component query.
    """
    opaque = OpaqueNegations()
    rule = PQD.walk(RUP.walk(PQD.walk(MNTA.walk(opaque.walk(rule)))))
    free_vars = extract_logic_free_variables(rule)
    existential_vars = set()
    for atom in extract_logic_atoms(rule):
        existential_vars.update(set(atom.args) - set(free_vars))

    conjunctions = ExtractConjunctiveQueryWithNegation().walk(rule)
    dic_components = extract_connected_components(
        conjunctions, existential_vars
    )

    fresh_symbols_expression = (
        ReplaceExpressionWalker(dic_components)
        .walk(rule)
    )
    if transformation == 'CNF':
        fresh_symbols_expression = _normal_form(
            convert_to_cnf_existential_ucq, CNF_SIZE, fresh_symbols_expression
        )
        minimize = minimize_ucq_in_cnf
        gcd = GuaranteeConjunction()
    elif transformation == 'DNF':
        fresh_symbols_expression = _normal_form(
            convert_to_dnf_existential_ucq, DNF_SIZE, fresh_symbols_expression
        )
        minimize = minimize_ucq_in_dnf
        gcd = GuaranteeDisjunction()
    else:
        raise ValueError(f'Invalid transformation type: {transformation}')

    final_expression = ReplaceExpressionWalker(
        {v: k for k, v in dic_components.items()}
    ).walk(fresh_symbols_expression)

    try:
        final_expression = minimize(final_expression)
    except NotInFONegE:
        pass

    return gcd.walk(opaque.restore(final_expression))


def _normal_form(convert, size, formula):
    """`convert(formula)`, declining a formula outside FO∃¬, which the
    conversions to normal forms do not support, and one whose normal form,
    of `size` formulas, is too large (`verify_the_expansion_is_bounded`):
    counted once the negations are at the atoms, as `convert` moves them."""
    try:
        verify_the_expansion_is_bounded(MNA.walk(formula), size)
        return convert(formula)
    except NotInFONegE as error:
        raise NonLiftableException(str(error), formula) from error


def extract_connected_components(list_of_conjunctions, existential_vars):
    """Given a list of conjunctions, this function is in charge of calculating
    the connected components of each one. As a result, it returns a dictionary
    with the necessary transformations so that these conjunctions are replaced
    by symbols that preserve their free variables.

    Parameters
    ----------
    list_of_conjunctions : list
        List of conjunctions for which we want to
        calculate the connected components

    existential_vars : set
        Set of variables associated with existentials
        in the expressions that compose the list of conjunctions.

    Returns
    -------
    dict
        Dictionary of transformations where the keys are the expressions that
        compose the list of conjunctions and the values are the components
        by which they must be replaced
    """
    transformations = {}
    for f in list_of_conjunctions:
        c_matrix = args_co_occurence_graph(f, existential_vars)
        components = connected_components(c_matrix)

        if isinstance(f, Quantifier):
            transformations[f] = calc_new_fresh_symbol(f, existential_vars)
            continue

        for c in components:
            form = [f.formulas[i] for i in c]
            if len(form) > 1:
                form = Conjunction(form)
                transformations[form] = \
                    calc_new_fresh_symbol(form, existential_vars)
            else:
                conj = Conjunction(form)
                transformations[form[0]] = \
                    calc_new_fresh_symbol(conj, existential_vars)

    return transformations


def calc_new_fresh_symbol(formula, existential_vars):
    """Given a formula and a list of variables, this function creates a new
    symbol containing only the unbound variables of the formula.

    Parameters
    ----------
    formula : Definition
        Formula to be transformed.

    existential_vars : set
        Set of variables associated with existentials.

    Returns
    -------
    Symbol
        New symbol containing only the unbound variables of the formula.

    """
    cvars = extract_logic_free_variables(formula) - existential_vars

    fresh_symbol = Symbol.fresh()
    new_symbol = fresh_symbol(tuple(cvars))

    return new_symbol


def symbol_connected_components(expression, ignore_symbols=frozenset()):
    if not isinstance(expression, NaryLogicOperator):
        raise ValueError(
            "Connected components can only be computed "
            "for n-ary logic operators."
        )
    c_matrix = symbol_co_occurence_graph(
        expression, ignore_symbols=ignore_symbols
    )
    components = connected_components(c_matrix)

    operation = type(expression)
    return [
        operation(tuple(expression.formulas[i] for i in component))
        for component in components
    ]


def symbol_co_occurence_graph(expression, ignore_symbols=frozenset()):
    """Symbol co-ocurrence graph expressed as
    an adjacency matrix.

    Parameters
    ----------
    expression : NAryLogicExpression
        logic expression for which the adjacency matrix is computed.
    ignore_symbols : AbstractSet[Symbol]
        predicate symbols which do not make two subformulas adjacent,
        e.g. deterministic relations, whose tuples are not random
        and therefore do not introduce dependencies.

    Returns
    -------
    numpy.ndarray
        squared binary array where a component is 1 if there is a
        shared predicate symbol between two subformulas of the
        logic expression.
    """
    c_matrix = np.zeros((len(expression.formulas),) * 2)
    for i, formula in enumerate(expression.formulas):
        atom_symbols = extract_functors(formula) - ignore_symbols
        for j, formula_ in enumerate(expression.formulas[i + 1:]):
            atom_symbols_ = extract_functors(formula_) - ignore_symbols
            if not atom_symbols.isdisjoint(atom_symbols_):
                c_matrix[i, i + 1 + j] = 1
                c_matrix[i + 1 + j, i] = 1
    return c_matrix


def args_co_occurence_graph(expression, variable_to_use=None):
    """Arguments co-ocurrence graph expressed as
    an adjacency matrix.

    Parameters
    ----------
    expression : LogicOperator
        logic expression for which the adjacency matrix is computed.

    Returns
    -------
    numpy.ndarray
        squared binary array where a component is 1 if there is a
        shared argument between two formulas of the
        logic expression.
    """

    if isinstance(expression, Quantifier):
        return np.ones((1,))

    c_matrix = np.zeros((len(expression.formulas),) * 2)
    for i, formula in enumerate(expression.formulas):
        f_args = set(b for a in extract_logic_atoms(formula) for b in a.args)
        if variable_to_use is not None:
            f_args &= variable_to_use
        for j, formula_ in enumerate(expression.formulas[i + 1:]):
            f_args_ = set(
                b for a in extract_logic_atoms(formula_) for b in a.args
            )
            if variable_to_use is not None:
                f_args_ &= variable_to_use
            if not f_args.isdisjoint(f_args_):
                c_matrix[i, i + 1 + j] = 1
                c_matrix[i + 1 + j, i] = 1

    return c_matrix


def connected_components(adjacency_matrix):
    """Connected components of an undirected graph.

    Parameters
    ----------
    adjacency_matrix : numpy.ndarray
        squared array representing the adjacency
        matrix of an undirected graph.

    Returns
    -------
    list of integer sets
        connected components of the graph.
    """
    node_idxs = set(range(adjacency_matrix.shape[0]))
    components = []
    while node_idxs:
        idx = node_idxs.pop()
        component = {idx}
        component_follow = [idx]
        while component_follow:
            idx = component_follow.pop()
            idxs = set(np.atleast_1d(adjacency_matrix[idx]).nonzero()[0]) - component
            component |= idxs
            component_follow += idxs
        components.append(component)
        node_idxs -= component
    return components


def variable_co_occurrence_graph(expression):
    """Free variable co-ocurrence graph expressed as
    an adjacency matrix.

    Parameters
    ----------
    expression : NAryLogicExpression
        logic expression for which the adjacency matrixis computed.

    Returns
    -------
    numpy.ndarray
        squared binary array where a component is 1 if there is a
        shared free variable between two subformulas of the logic expression.
    """
    c_matrix = np.zeros((len(expression.formulas),) * 2)
    for i, formula in enumerate(expression.formulas):
        free_variables = extract_logic_free_variables(formula)
        for j, formula_ in enumerate(expression.formulas[i + 1:]):
            free_variables_ = extract_logic_free_variables(formula_)
            if not free_variables.isdisjoint(free_variables_):
                c_matrix[i, i + 1 + j] = 1
                c_matrix[i + 1 + j, i] = 1
    return c_matrix
