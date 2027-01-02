from functools import reduce
from itertools import combinations

import numpy as np

from ... import relational_algebra_provenance as rap
from nl_expr.config import config
from nl_expr.exceptions import (
    NegativeFormulaNotSafeRangeException,
    NonLiftableException,
)
from ...datalog.range_restriction import binds_its_variables
from ...datalog.translate_to_named_ra import TranslateToNamedRA
from nl_expr.expression_walker import ReplaceExpressionWalker, ReplaceVariables
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import Conjunction, Implication, Negation
from nl_expr.logic.expression_processing import (
    ExtractRelationalAtoms,
    extract_logic_atoms,
    extract_logic_free_variables,
    union_has_the_same_columns,
)
from nl_expr.logic.transformations import (
    MakeExistentialsImplicit,
    convert_to_pnf_with_dnf_matrix,
    existential_variables_and_body,
)
from ...relational_algebra import (
    ColumnStr,
    ExtendedProjection,
    str2columnstr_constant,
)
from ...relational_algebra.optimisers import join_in_chunks
from nl_expr.utils.orderedset import OrderedSet
from ..probabilistic_ra_utils import (
    NonLiftable,
    is_atom_a_deterministic_relation,
    is_atom_a_probabilistic_choice_relation,
)
from ..query_resolution import (
    compute_projections_needed_to_reintroduce_head_terms,
)
from ..non_repeating_lift import select_comparisons
from ..shattering import NE
from ..transforms import add_existentials_except

from .. import dalvi_suciu_lift as _package
from .connected_components import connected_components
from .dependent_negations import (
    are_different_tuples_when_different,
    bind_negations,
)
from .helpers import GC, RTO, RUP
from .separators import is_separator_variable


def different_free_variables_plan(rule, symbol_table):
    """Plan for a query with atoms of a tuple-independent relation `R`
    with free variables at the same position, which Dalvi and Suciu, who
    replace the free variables by constants, lift as different tuples when
    the variables are different. The answers are split on the partitions
    `Π` of these variables: the variables of a block are replaced by its
    first one, the representative, `Q[Π]`, and the atoms of `R` with a
    representative `r_j` there, but the first, renamed into an alias of
    `R`, `ρ`, if they are different tuples from the other atoms of `R` when
    the representatives are different. The plan is

        ∪_Π π_Π σ_{r_j ≠ r_l} lift(Q[Π][ρ])

    A single free variable `x` and a variable `y` of the existential
    prefix at the position are split so too, `y` made free and then
    projected, `ind-π_{-y} ∪_Π ...`, when the events of different values
    of `y` have different tuples, see `_partition_plan`.
    """
    free_variables = extract_logic_free_variables(rule)
    quantified, body = existential_variables_and_body(rule)
    atoms = [
        atom for atom in ExtractRelationalAtoms().walk(rule)
        if not (
            is_atom_a_deterministic_relation(atom, symbol_table) or
            is_atom_a_probabilistic_choice_relation(atom, symbol_table)
        )
    ]
    for functor, i in OrderedSet(
        (atom.functor, i) for atom in atoms for i in range(len(atom.args))
    ):
        terms = OrderedSet(
            atom.args[i] for atom in atoms if atom.functor == functor
        )
        variables = [v for v in terms if v in free_variables]
        bound = [v for v in terms if v in quantified]
        if len(variables) == 1 and len(bound) == 1:
            variables += bound
            query = Implication(
                Symbol.fresh()(*free_variables, *bound),
                add_existentials_except(body, free_variables | set(bound))
            )
        elif 2 <= len(variables) <= config.getint(
            "PROBABILISTIC_SOLVER", "max_answer_variables_at_a_position"
        ):
            bound = []
            query = Implication(Symbol.fresh()(*free_variables), rule)
        else:
            continue
        plans = []
        for blocks in _set_partitions(variables):
            plan = _partition_plan(
                query, functor, i, blocks, bound, symbol_table
            )
            if plan is None:
                break
            plans.append(plan)
        else:
            plan = join_in_chunks(plans, rap.Union)
            if bound:
                plan = rap.IndependentProjection(plan, tuple(
                    str2columnstr_constant(v.name)
                    for v in sorted(free_variables, key=lambda v: v.name)
                ))
            return plan
    return None


def _set_partitions(items):
    """The partitions of the list `items` into lists."""
    if not items:
        yield []
        return
    for blocks in _set_partitions(items[1:]):
        yield [[items[0]]] + blocks
        for j, block in enumerate(blocks):
            yield blocks[:j] + [[items[0]] + block] + blocks[j + 1:]


def _partition_plan(query, functor, i, blocks, bound, symbol_table):
    """The answers of `query` whose free variables of the partition
    `blocks` are equal in a block and different across blocks, or None.
    The events of different values of the `bound` variable `y` must have
    different tuples: `y` is a separator variable when it is a block,
    and, when it is in the block of `x`, the atoms with `y` have it at a
    position where those with `x` for `y` have `x`."""
    representatives = [block[0] for block in blocks]
    same = ReplaceVariables({
        v: block[0] for block in blocks for v in block[1:]
    }).walk(query)
    if any(
        y not in representatives and not are_different_tuples_when_different(
            query.antecedent, y, same.antecedent, set(representatives),
            symbol_table
        )
        for y in bound
    ):
        return None
    relation = [
        atom for atom in ExtractRelationalAtoms().walk(same.antecedent)
        if atom.functor == functor
    ]
    renaming = {}
    for x in representatives[1:]:
        renamed = [atom for atom in relation if atom.args[i] == x]
        if not are_different_tuples_when_different(
            Conjunction(tuple(renamed)), x,
            Conjunction(tuple(a for a in relation if a not in renamed)),
            set(representatives) - {x}, symbol_table
        ):
            return None
        alias = Symbol.fresh()
        symbol_table[alias] = symbol_table[functor]
        renaming.update({a: a.apply(alias, a.args) for a in renamed})
    renamed_query = ReplaceExpressionWalker(renaming).walk(same.antecedent)
    if any(
        y in representatives and
        not is_separator_variable(y, renamed_query, symbol_table)
        for y in bound
    ):
        return None
    plan = select_comparisons(
        _package.dalvi_suciu_lift(renamed_query, symbol_table),
        [NE(x, y) for x, y in combinations(representatives, 2)]
    )
    projections = compute_projections_needed_to_reintroduce_head_terms(
        None, query, same
    )
    if projections:
        plan = ExtendedProjection(plan, projections)
    return plan


def symbol_or_deterministic_plan(rule, symbol_table):
    """If the rule is a single relational symbol or a
    fully deterministic subquery, then return the safe plan.

    Parameters
    ----------
    rule : Expression
        rule to lift
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
        Tuple[bool, Union[Expression, NoneType]]
        if the rule is liftable then the boolean will be True and
        the second element of the tuple will be the lifted plan.
    """

    has_safe_plan = False
    res = None
    if isinstance(rule, FunctionApplication):
        has_safe_plan = True
        res = TranslateToNamedRA().walk(rule)
    elif (
        all(
            is_atom_a_deterministic_relation(atom, symbol_table)
            for atom in extract_logic_atoms(rule)
        )
        and union_has_the_same_columns(
            matrix := MakeExistentialsImplicit().walk(
                convert_to_pnf_with_dnf_matrix(rule)
            )
        )
    ):
        free_vars = extract_logic_free_variables(rule)
        try:
            # without the ∀ that the lifting makes, and as a conjunction: a
            # negation alone is no relation, and is refused if it has free
            # variables
            result = TranslateToNamedRA().walk(GC.walk(RUP.walk(matrix)))
        except NegativeFormulaNotSafeRangeException as error:
            raise NonLiftableException(str(error), rule) from error
        proj_cols = tuple(Constant(ColumnStr(v.name)) for v in free_vars)
        has_safe_plan = True
        res = rap.Support(rap.Projection(result, proj_cols))
    return has_safe_plan, res


def components_plan(
    components, operation, symbol_table,
    negative_operation=None,
    unary_negative_operation=None,
):
    components = tuple(map(RTO.walk, components))
    positive = tuple(c for c in components if not isinstance(c, Negation))
    # A difference keeps the columns of its left side: it cannot subtract a
    # negation with a variable that only the rest of the query binds.
    if positive and not binds_its_variables(Conjunction(components)):
        return NonLiftable(Conjunction(components))

    positive_formulas = []
    negative_formulas = []
    for component in components:
        if isinstance(component, Negation):
            formula = _package.dalvi_suciu_lift(bind_negations(
                component.formula, Conjunction(positive), symbol_table
            ), symbol_table)
            negative_formulas.append(formula)
        else:

            formula = _package.dalvi_suciu_lift(component, symbol_table)
            positive_formulas.append(formula)
        if not _package.is_pure_lifted_plan(formula):
            return formula

    if len(positive_formulas) > 0:
        output = join_in_chunks(positive_formulas, operation)

    if (
        len(positive_formulas) > 0 and
        len(negative_formulas) > 0
    ):
        if negative_operation is None:
            raise ValueError(
                "If negative components are included,"
                " a negative operation should be provided"
            )
        output = reduce(negative_operation, negative_formulas, output)
    elif len(negative_formulas) > 0:
        if unary_negative_operation is None:
            raise ValueError(
                "If negative components are included,"
                " and no positive formulas exist,"
                " a unary negative operation should be provided"
            )
        complemented_negative_formulas = [
            unary_negative_operation(f) for f in negative_formulas
        ]
        output = join_in_chunks(complemented_negative_formulas, operation)
    return output


def components_sharing_free_variables(components):
    """The sets of indices of the `components` that depend on each other
    for their plans: those that share free variables, when one has a union
    whose disjuncts have different columns, which another component binds.
    The others are independent for each value of the free variables."""
    free_variables = [extract_logic_free_variables(c) for c in components]
    needs_others = [
        not all(map(union_has_the_same_columns, c.formulas))
        for c in components
    ]
    adjacency = np.array([
        [
            i != j and (needs_others[i] or needs_others[j])
            and not free_variables[i].isdisjoint(free_variables[j])
            for j in range(len(components))
        ]
        for i in range(len(components))
    ], dtype=float)
    return connected_components(adjacency)
