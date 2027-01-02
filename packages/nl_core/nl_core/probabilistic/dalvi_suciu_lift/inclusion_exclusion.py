from itertools import chain, combinations, product

from ... import relational_algebra_provenance as rap
from nl_expr.expressions import Constant
from nl_expr.logic import Disjunction
from nl_expr.logic.expression_processing import extract_logic_atoms

from .. import dalvi_suciu_lift as _package
from .connected_components import convert_ucq_to_ccq
from .helpers import RTO


def inclusion_exclusion_conjunction(expression, symbol_table):
    """Produce a RAP query plan for the conjunction logic query
    based on the inclusion exclusion formula.

    Parameters
    ----------
    expression : Conjunction
        logic expression to produce a plan for.
    symbol_table : mapping of symbol to probabilistic table.
        mapping used to figure out specific strategies according to
        the probabilistic table type.

    Returns
    -------
    RelationalAlgebraOperation
        plan for the logic expression.
    """
    formula_powerset = []
    for subset in powerset(range(len(expression.formulas))):
        if len(subset) == 0:
            continue

        formula = RTO.walk(
            convert_ucq_to_ccq(
                Disjunction(tuple(expression.formulas[i] for i in subset)),
                transformation="DNF",
            )
        )
        formula_powerset.append((frozenset(subset), formula))
    formulas = dict(formula_powerset)
    formulas_weights, _ = _formulas_weights(formula_powerset)
    # The smallest first: one that is not lifted ends the plan.
    terms = sorted(
        (
            (formulas[subset], weight)
            for subset, weight in formulas_weights.items()
            if weight != 0
        ),
        key=lambda term: len(extract_logic_atoms(term[0])),
    )
    plans = []
    for formula, _ in terms:
        plan = _package.dalvi_suciu_lift(formula, symbol_table)
        if not _package.is_pure_lifted_plan(plan):
            return plan
        plans.append(plan)

    return rap.WeightedNaturalJoin(
        tuple(plans), tuple(Constant[int](w) for _, w in terms)
    )


def _formulas_weights(formula_powerset):
    """Möbius weights of the disjunctions of the clauses of a conjunction,
    see :ref:`inclusion-exclusion`.

    Parameters
    ----------
    formula_powerset : sequence of (frozenset, LogicExpression)
        each non-empty set `S` of indices of clauses, with the
        disjunction of these clauses.

    Returns
    -------
    dict, dict
        the weight of the representative set `S` of each class of
        mutually contained disjunctions, and the representatives
        strictly below it. `T ≼ S` when `T ⊆ S`, or when `is_contained`
        finds that each clause of `T` implies the disjunction of `S`, closed
        transitively: the order contains the inclusion of the subsets,
        and is contained in the implication of the disjunctions.
    """
    subsets = [subset for subset, _ in formula_powerset]
    clauses = [
        (subset, formula) for subset, formula in formula_powerset
        if len(subset) == 1
    ]
    # A disjunction implies a formula when each of its clauses does.
    implied = [
        subset.union(*(
            clause for clause, clause_formula in clauses
            if not clause <= subset and
            _package.is_contained(formula, clause_formula)
        ))
        for subset, formula in formula_powerset
    ]
    below = [[subset <= union for subset in subsets] for union in implied]
    for k, i, j in product(range(len(subsets)), repeat=3):
        below[i][j] = below[i][j] or (below[i][k] and below[k][j])

    representative = [
        max(
            (
                subsets[j]
                for j in range(len(subsets))
                if below[i][j] and below[j][i]
            ),
            key=lambda subset: (len(subset), sorted(subset)),
        )
        for i in range(len(subsets))
    ]
    order = {
        representative[i]: {
            representative[j]
            for j in range(len(subsets))
            if below[i][j] and not below[j][i]
        }
        for i in range(len(subsets))
    }
    return mobius_weights(order), order


def mobius_weights(formula_containments):
    _mobius_weights = {}
    for formula in formula_containments:
        _mobius_weights[formula] = mobius_function(
            formula, formula_containments, _mobius_weights
        )
    return _mobius_weights


def mobius_function(formula, formula_containments, known_weights=None):
    if known_weights is None:
        known_weights = dict()
    if formula in known_weights:
        return known_weights[formula]
    res = -1
    for f in formula_containments[formula]:
        weight = known_weights.setdefault(
            f,
            mobius_function(
                f,
                formula_containments, known_weights=known_weights
            )
        )
        res += weight
    return -res


def powerset(iterable):
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(len(s)+1))
