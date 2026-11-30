import logging
import operator
import functools
from collections import Counter, defaultdict
from functools import reduce
from graphlib import CycleError, TopologicalSorter
from itertools import chain, combinations, permutations, product
from typing import AbstractSet

import numpy as np

from .. import relational_algebra_provenance as rap
from nl_expr.config import config
from ..datalog.expression_processing import (
    UnifyVariableEqualities,
    flatten_query
)
from ..datalog.translate_to_named_ra import TranslateToNamedRA
from nl_expr.exceptions import (
    NonLiftableException,
    NotInFONegE,
    NotRankedException,
    NotUnateException,
    UnsupportedSolverError,
)
from nl_expr.expression_walker import (
    ExpressionWalker,
    PatternWalker,
    ReplaceExpressionWalker,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import (
    FALSE,
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    LogicOperator,
    NaryLogicOperator,
    Negation,
    Quantifier,
    UniversalPredicate,
)
from nl_expr.logic.expression_processing import (
    ExtractConjunctAtoms,
    ExtractExistentialPrefix,
    extract_conjuncts,
    ExtractRelationalAtoms,
    extract_logic_atoms,
    extract_logic_free_variables,
    extract_logic_predicates,
)
from nl_expr.logic.transformations import (
    AbsorbAssertedConjuncts,
    CollapseConjunctions,
    ExtractConjunctiveQueryWithNegation,
    FactorConjunctQuantifiers,
    GuaranteeConjunction,
    GuaranteeDisjunction,
    MakeExistentialsImplicit,
    MakeUniversalsImplicit,
    MoveNegationsToAtoms,
    MoveQuantifiersUp,
    PushQuantifiersDown,
    RemoveTrivialOperations,
    RemoveUniversalPredicates,
    convert_to_pnf_with_dnf_matrix,
    standardise_apart,
)
from ..relational_algebra import (
    BinaryRelationalAlgebraOperation,
    ColumnStr,
    ExtendedProjection,
    FunctionApplicationListMember,
    Materialise,
    NamedRelationalAlgebraFrozenSet,
    NAryRelationalAlgebraOperation,
    Projection,
    RelationalAlgebraSolver,
    UnaryRelationalAlgebraOperation,
    int2columnint_constant,
    str2columnstr_constant
)
from ..relational_algebra.optimisers import join_in_chunks
from ..relational_algebra_provenance import ProvenanceAlgebraSet
from nl_expr.utils.orderedset import OrderedSet
from nl_expr.utils.various import log_performance
from .containment import is_contained
from .deterministic_subqueries import (
    materialised_relation,
    replace_deterministic_negations,
)
from .exclusive_views import (
    given_an_asserted_choice,
    program_with_exclusive_views,
)
from .expression_processing import (
    STRICT_COMPARISONS,
    ChoicesGivenAsserted,
    NegatedChoicesAsOtherTuples,
    UnifyChoicesInNegations,
    is_builtin,
    is_comparison,
    lift_optimization_for_choice_predicates
)
from .probabilistic_ra_utils import (
    DeterministicFactSet,
    GetProbabilisticSetAtom,
    NonLiftable,
    ProbabilisticChoiceSet,
    ProbabilisticFactSet,
    classify_and_wrap_symbols,
    generate_probabilistic_symbol_table_for_query,
    is_atom_a_deterministic_relation,
    is_atom_a_probabilistic_choice_relation,
    is_atom_a_probabilistic_fact_relation
)
from .probabilistic_semiring_solver import (
    ProbSemiringToRelationalAlgebraSolver
)
from .query_resolution import (
    compute_projections_needed_to_reintroduce_head_terms,
    generate_provenance_query_solver,
    lift_solve_marg_query
)
from .non_repeating_lift import (
    is_non_repeating,
    non_repeating_plan,
    select_comparisons
)
from .ranking import (
    partially_rank_query,
    rank_query,
    selected_relation,
    verify_that_the_query_is_ranked
)
from .shattering import EQ, GT, LT, NE, shatter_constants
from .transforms import (
    add_existentials_except,
    check_lifting_budget,
    convert_rule_to_ucq,
    convert_to_cnf_existential_ucq,
    convert_to_dnf_existential_ucq,
    minimize_ucq_in_cnf,
    minimize_ucq_in_dnf,
    unify_existential_variables
)

LOG = logging.getLogger(__name__)

# The answers are split on the Bell(k) partitions of k answer variables,
# 2, 5, 15 and 52 for 2, 3, 4 and 5, whose plan for k = 5 is deeper than
# the recursion limit of the walkers.
MAX_ANSWER_VARIABLES_AT_A_POSITION = 4


__all__ = [
    "dalvi_suciu_lift",
    "solve_succ_query",
    "solve_marg_query",
]


AACN = AbsorbAssertedConjuncts()
GC = GuaranteeConjunction()
MNTA = MoveNegationsToAtoms()
MQU = MoveQuantifiersUp()
PQD = PushQuantifiersDown()
RTO = RemoveTrivialOperations()
RUP = RemoveUniversalPredicates()


# For an order comparison, the comparison `w ⊲ v` of `_extremum_conjunct`
# when `v` is its first, or second, argument: `<` for the least value of
# `v`, `>` for the greatest.
ORDER_SIDES = {
    operator.lt: (LT, GT), operator.le: (LT, GT),
    operator.gt: (GT, LT), operator.ge: (GT, LT),
}


class ExtendedRAPToRAWalker(
    rap.IndependentDisjointProjectionsAndUnionMixin,
    rap.WeightedNaturalJoinSolverMixin,
    ProbSemiringToRelationalAlgebraSolver,
):
    pass


class ReplaceAllSymbolsButConstantSets(ExpressionWalker):
    def __init__(self, symbol_table):
        self.symbol_table = symbol_table

    @add_match(Symbol)
    def replace_symbol(self, expression):
        res = expression
        if expression in self.symbol_table:
            value = self.symbol_table[expression]
            if not isinstance(value, (Constant[AbstractSet], Materialise)):
                res = value
        return res


class SupportOfNamedProjections(ExpressionWalker):
    """
    The plan with each projection on named columns wrapped in a support.

    The projection of a provenance set sums the provenances of the tuples
    it merges. In the plan of a deterministic relation, whose provenances
    are 0 or 1, the sum would give a tuple a provenance above 1, which the
    union of provenances (the independent projection) does not support.
    """
    @add_match(rap.Support(rap.Projection))
    def projection_with_support(self, support):
        return support

    @add_match(
        rap.Projection,
        lambda projection: all(
            isinstance(attribute, Constant[ColumnStr])
            for attribute in projection.attributes
        )
    )
    def support_of_projection(self, projection):
        return rap.Support(rap.Projection(
            self.walk(projection.relation), projection.attributes
        ))


def solve_succ_query(query, cpl_program, run_relational_algebra_solver=True):
    """
    Solve a SUCC query on a CP-Logic program.

    Parameters
    ----------
    query : Implication
        SUCC query of the form `ans(x) :- P(x)`.
    cpl_program : CPLogicProgram
        CP-Logic program on which the query should be solved.
    run_relational_algebra_solver: bool
        When true the result's `relation` attribute is a
        NamedRelationalAlgebraFrozenSet,
        when false the attribute is the relational algebra expression that
        produces the such set.

    Returns
    -------
    ProvenanceAlgebraSet
        Provenance set labelled with probabilities for each tuple in the result
        set.

    """
    with log_performance(
        LOG,
        "Preparing query %s",
        init_args=(query.consequent.functor.name,),
    ):
        cpl_program = program_with_exclusive_views(
            query, cpl_program, solve_succ_query
        )
        flat_query_body = ChoicesGivenAsserted(
            cpl_program.pchoice_pred_symbs
        ).walk(flatten_query(query.antecedent, cpl_program))
        try:
            check_lifting_budget(flat_query_body)
        except UnsupportedSolverError:
            conditioned = given_an_asserted_choice(query, cpl_program)
            if conditioned is None:
                raise
            return solve_succ_query(
                *conditioned, run_relational_algebra_solver
            )

    if FALSE in (
        flat_query_body,
        lift_optimization_for_choice_predicates(flat_query_body, cpl_program)
    ) or (
        isinstance(flat_query_body, Conjunction)
        and any(conjunct == FALSE for conjunct in flat_query_body.formulas)
    ):
        head_var_names = tuple(
            term.name for term in query.consequent.args
            if isinstance(term, Symbol)
        )
        return ProvenanceAlgebraSet(
            Constant[AbstractSet](NamedRelationalAlgebraFrozenSet(
                ("_p_",) + head_var_names
            )),
            str2columnstr_constant("_p_"),
        )

    with log_performance(LOG, "Translation to extensional plan"):
        # The lifting rules identify variables by their names, which
        # standardising apart makes unambiguous.
        flat_query_body, deterministic_relations = \
            replace_deterministic_negations(
                NegatedChoicesAsOtherTuples(
                    cpl_program.pchoice_pred_symbs
                ).walk(AACN.walk(UnifyChoicesInNegations(
                    cpl_program.pchoice_pred_symbs
                ).walk(standardise_apart(flat_query_body)))), cpl_program
            )
        flat_query = Implication(query.consequent, flat_query_body)
        non_repeating = _non_repeating_query_plan(
            flat_query, cpl_program, deterministic_relations
        )
        if non_repeating is not None:
            ra_query, symbol_table, shattered_query = non_repeating
        else:
            shattered_query, symbol_table = _prepare_and_optimise_query(
                flat_query, cpl_program, deterministic_relations
            )
            # The checks that a projection skipped are applied to each
            # query lifted.
            ra_query = lift_with_dependent_negations(
                shattered_query, symbol_table,
                check=_projection_applies(
                    shattered_query.antecedent, symbol_table
                ) and _fails_the_checks(
                    flat_query, shattered_query, symbol_table
                )
            )
        if not is_pure_lifted_plan(ra_query):
            LOG.info(
                "Query not liftable %s",
                shattered_query
            )
            raise NonLiftableException(
                "Query %s not liftable, algorithm can't be applied",
                query
            )
        ra_query = (
            ReplaceAllSymbolsButConstantSets(symbol_table)
            .walk(ra_query)
        )

    needed_projections = compute_projections_needed_to_reintroduce_head_terms(
        ra_query, flat_query, shattered_query
    )

    query_solver = generate_provenance_query_solver(
        symbol_table, run_relational_algebra_solver,
        needed_projections=needed_projections,
        solver_class=ExtendedRAPToRAWalker
    )

    with log_performance(LOG, "Run RAP query %s", init_args=(ra_query,)):
        prob_set_result = query_solver.walk(ra_query)

    return prob_set_result


def _non_repeating_query_plan(
    flat_query, cpl_program, deterministic_relations=None
):
    """Plan of a non-repeating query with negations, see
    `non_repeating_plan`, with its symbol table and the query planned,
    or None if the query is not such a hierarchical query.

    A query with a negation repeating a tuple-independent relation, as in
    `R(x, 'a') ∧ ¬∃y R(y, 'b')`, is planned with its constants shattered
    first: atoms selecting different constants at a position become atoms
    of disjoint relations, and the query may become non-repeating.
    """
    antecedent = flat_query.antecedent
    if isinstance(antecedent, Conjunction):
        antecedent = lift_optimization_for_choice_predicates(
            antecedent, cpl_program
        )
    unified_query = UnifyVariableEqualities().walk(
        Implication(flat_query.consequent, antecedent)
    )
    symbol_table = generate_probabilistic_symbol_table_for_query(
        cpl_program, unified_query.antecedent
    )
    classify_and_wrap_symbols(
        deterministic_relations or {}, unified_query.antecedent,
        symbol_table, lambda s, _: DeterministicFactSet(s)
    )
    head_variables = {
        arg for arg in unified_query.consequent.args
        if isinstance(arg, Symbol)
    }
    formula = add_existentials_except(
        unified_query.antecedent, head_variables
    )
    if any(
        isinstance(e, Negation) for _, e in expression_iterator(formula)
    ) and not is_non_repeating(formula, symbol_table):
        formula = shatter_constants(formula, symbol_table)
        unified_query = Implication(unified_query.consequent, formula)
    plan = non_repeating_plan(formula, symbol_table)
    if plan is None:
        return None
    return plan, symbol_table, unified_query


def _prepare_and_optimise_query(
    flat_query, cpl_program, deterministic_relations=None
):
    flat_query_body = _normal_form(
        convert_to_dnf_existential_ucq, flat_query.antecedent
    )
    flat_query_body = RTO.walk(lift_optimization_for_choice_predicates(
        flat_query_body, cpl_program
    ))
    flat_query = Implication(flat_query.consequent, flat_query_body)
    unified_query = UnifyVariableEqualities().walk(flat_query)
    symbol_table = generate_probabilistic_symbol_table_for_query(
        cpl_program, unified_query.antecedent
    )
    classify_and_wrap_symbols(
        deterministic_relations or {}, unified_query.antecedent,
        symbol_table, lambda s, _: DeterministicFactSet(s)
    )
    ucq = convert_rule_to_ucq(unified_query)
    ucq = AtLeastOutsideAFilter(ucq, symbol_table).walk(ucq)
    ucq = rename_disjoint_restrictions(ucq, symbol_table)
    shattered_query_body = shatter_constants(
        ExcludedConstants(ucq, symbol_table).walk(ucq), symbol_table
    )
    shattered_query_body = partially_rank_query(
        shattered_query_body, symbol_table
    )
    if not verify_that_the_query_is_ranked(
        shattered_query_body, symbol_table
    ):
        shattered_query_body = rank_query(shattered_query_body, symbol_table)
    shattered_query = Implication(
        unified_query.consequent,
        shattered_query_body
    )
    _verify_that_the_query_has_no_builtins(shattered_query, cpl_program)
    if (
        config.get_probabilistic_solver_check_unate() and
        _split_dependent_conjunct(
            RTO.walk(shattered_query.antecedent), Negation, symbol_table
        ) is None and
        not _projection_applies(shattered_query.antecedent, symbol_table)
    ):
        # Otherwise the checks are applied by
        # `lift_with_dependent_negations` to each query it lifts.
        _verify_that_the_query_has_one_quantifier(flat_query)
        _verify_that_the_query_is_unate(shattered_query, symbol_table)
    if not verify_that_the_query_is_ranked(
        convert_rule_to_ucq(shattered_query), symbol_table
    ):
        raise NotRankedException(f"Query {flat_query} is not ranked")

    return shattered_query, symbol_table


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
                _is_existential_conjunct(formula) or formula == atom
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


def lift_with_dependent_negations(rule, symbol_table, check=False):
    """Lift a shattered rule whose negated conjuncts can share
    probabilistic symbols with the rest of the rule.

    A negated conjunct `¬N` sharing no probabilistic symbol with the rest
    `A` of the rule is left to `dalvi_suciu_lift`, which lifts the
    query as P[A] (1 - P[N]), as `A` and `N` are independent: the query
    is liftable when `A` and `N` are, see Fink & Olteanu [1] for queries
    with negation without repeated relations. Otherwise, if the shared
    relations are tuple-independent, `free_variable_shattering_plan`
    and `negation_subtraction_plan` are tried in turn. They are sound
    but not known to be complete. Shared probabilistic choices are not
    supported, as the queries these rules build would conjoin atoms of
    the same choice relation, which the choice optimisations applied
    before shattering expect to have unified. Comparisons are supported
    within existential conjuncts, possibly negated, by
    `comparison_conjunct_plan`.

    [1] Fink, R. & Olteanu, D. Dichotomies for queries with negation in
    probabilistic databases. ACM TODS 41, 1–47 (2016).

    Parameters
    ----------
    rule : Implication
        shattered and ranked rule.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols
    check : bool
        whether to apply the unate check, if enabled, before lifting
        a query with `dalvi_suciu_lift`.

    Returns
    -------
    RelationalAlgebraOperation
        lifted plan, possibly containing `NonLiftable` nodes.
    """
    try:
        plan = _lift_with_dependent_negations(rule, symbol_table, check)
    except NonLiftableException:
        projected_plan = projection_plan(rule, symbol_table)
        if projected_plan is None:
            raise
        return projected_plan
    if not is_pure_lifted_plan(plan):
        projected_plan = projection_plan(rule, symbol_table)
        if projected_plan is not None:
            return projected_plan
    return plan


def _lift_with_dependent_negations(rule, symbol_table, check):
    consequent, antecedent = rule.unapply()
    antecedent = RTO.walk(antecedent)
    comparisons = tuple(
        f for f in extract_conjuncts(antecedent) if is_comparison(f)
    )
    if comparisons:
        # Comparisons of free variables select the answers of the rest,
        # if the rest has them.
        rest = RTO.walk(Conjunction(tuple(
            f for f in extract_conjuncts(antecedent) if f not in comparisons
        )))
        if not extract_logic_free_variables(Conjunction(comparisons)) <= (
            extract_logic_free_variables(rest)
        ):
            return NonLiftable(antecedent)
        plan = lift_with_dependent_negations(
            Implication(consequent, rest), symbol_table, check
        )
        return select_comparisons(plan, comparisons)
    if any(is_comparison(atom) for atom in extract_logic_atoms(antecedent)):
        split = _split_comparison_conjunct(antecedent)
        if split is not None:
            plan = comparison_conjunct_plan(
                consequent, *split, symbol_table
            )
            if plan is not None:
                return plan
        return NonLiftable(antecedent)

    split = _split_dependent_conjunct(antecedent, Negation, symbol_table)
    if split is None:
        rule = Implication(consequent, antecedent)
        if check and config.get_probabilistic_solver_check_unate():
            _verify_that_the_query_has_one_quantifier(rule)
            _verify_that_the_query_is_unate(rule, symbol_table)
        ucq_rule = MNTA.walk(MQU.walk(convert_rule_to_ucq(rule)))
        plan = dalvi_suciu_lift(ucq_rule, symbol_table)
        if not is_pure_lifted_plan(plan):
            shattered_plan = existential_shattering_plan(
                consequent, antecedent, symbol_table
            )
            if shattered_plan is not None:
                plan = shattered_plan
        return plan

    remainder, negation = split
    negated_formula = negation.formula
    if _shares_a_choice_relation(negated_formula, remainder, symbol_table):
        return NonLiftable(antecedent)
    for plan_rule in (
        free_variable_shattering_plan, negation_subtraction_plan
    ):
        plan = plan_rule(consequent, remainder, negated_formula, symbol_table)
        if plan is not None:
            return plan
    return NonLiftable(antecedent)


def existential_shattering_plan(consequent, antecedent, symbol_table):
    """Plan for a conjunction `A ∧ ∃t ψ(t)` where `∃t ψ(t)` shares
    probabilistic symbols with `A`, as P[A] - P[A ∧ ¬∃t ψ(t)], which
    is sound for any `A` and `ψ`. The latter is planned with
    `free_variable_shattering_plan`.

    Parameters
    ----------
    consequent : FunctionApplication
        head of the rule.
    antecedent : LogicExpression
        body of the rule.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if the rule does not apply.
    """
    split = _split_dependent_conjunct(
        antecedent, ExistentialPredicate, symbol_table
    )
    if split is None:
        return None
    remainder, existential = split
    if _shares_a_choice_relation(existential, remainder, symbol_table):
        return None
    negation_plan = free_variable_shattering_plan(
        consequent, remainder, existential, symbol_table
    )
    if negation_plan is None:
        return None
    plans = _lift_pure((Implication(consequent, remainder),), symbol_table)
    if plans is None:
        return None
    return rap.Subtraction(plans[0], negation_plan)


def projection_plan(rule, symbol_table):
    """Plan for `∃X φ`, projecting the plan of `φ`, lifted with every rule,
    on variables of `X` made free, when their events are mutually
    exclusive or independent:

    * `C(ū) ∧ φ'` with `C` a probabilistic choice whose atom `C(ū)` has
      variables `X'` of `X` and which occurs nowhere else: two values of
      `X'` give two tuples of `C`, at most one of which is true, so the
      events are mutually exclusive, and the plan is the disjoint
      projection of `lift(C(ū) ∧ ∃(X - X') φ')`;
    * `A ∧ ψ`, with `A` the conjuncts without variables of `X` and `ψ`
      sharing no probabilistic relation with `A`, and `v` a separator
      variable of `∃(X - {v}) ψ`: the events of different values of `v`
      have different tuples, and the plan is
      `lift(A) ⋈ ind-π(lift(∃(X - {v}) ψ))`;
    * `R(ū) ∧ ¬∃w (R(ū[w/v]) ∧ w ≠ v) ∧ φ'`, `v` being the only variable
      of `X` in `R(ū)`: the event of a value `a` of `v` has `R(ū[a/v])`
      and that of `b ≠ a` has not, so the events are mutually exclusive,
      and the plan is the disjoint projection of `lift(∃(X - {v}) φ)`.

    `_at_least_plan` and `_independent_disjunction_plan` are tried last.

    Parameters
    ----------
    rule : Implication
        rule to plan.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if no projection applies.
    """
    plan = _disjoint_projection_plan(rule, symbol_table)
    if plan is None:
        plan = _separator_projection_plan(rule, symbol_table)
    if plan is None:
        plan = _at_least_plan(rule, symbol_table)
    if plan is None:
        plan = _independent_disjunction_plan(rule, symbol_table)
    return plan


def _independent_disjunction_plan(rule, symbol_table):
    """Plan for a disjunction whose disjuncts split into components with
    no probabilistic relation in common, the independent union of the
    plans of the components, each lifted with every rule, such as
    `_at_least_plan`, which `dalvi_suciu_lift` does not try."""
    antecedent = RTO.walk(rule.antecedent)
    if not (
        isinstance(antecedent, Disjunction) and
        _union_has_the_same_columns(antecedent)
    ):
        return None
    components = symbol_connected_components(
        antecedent, _deterministic_symbols(antecedent, symbol_table)
    )
    if len(components) < 2 or any(map(_is_negation, components)):
        return None
    plans = _lift_pure(tuple(
        Implication(rule.consequent, component) for component in components
    ), symbol_table)
    return None if plans is None else join_in_chunks(plans, rap.Union)


def _at_least_plan(rule, symbol_table):
    """Plan for `∃x_1 … ∃x_k ∃Y_1 … ∃Y_k (A ∧ ψ(x_1, Y_1) ∧ … ∧
    ψ(x_k, Y_k) ∧ c)`, the copies `ψ(x_i, Y_i)` being the same conjuncts up
    to the renaming of `x` and of its own variables `Y`, `x` separating
    `∃x ∃Y ψ(x, Y)`, `A` the conjuncts without quantified variables
    sharing no relation with `ψ`, and `c` one strict comparison of each
    pair of the `x_i`, satisfied by some order of them: `A` holds and
    `∃Y ψ(a, Y)` holds for at least `k` values `a` of `x`, the events of
    different values being independent, so that the probability is that
    of `A` and the tail of the Poisson-binomial distribution of the
    probabilities of the values. It is that of the separator projection
    of `A ∧ ∃x ∃Y ψ(x, Y)`, with the projection `ThresholdProjection` for
    `k`."""
    parsed = _at_least_copies(rule.antecedent)
    if parsed is None:
        return None
    xs, copies, outside = parsed
    x, ys, atoms = copies[0]
    quantified = {x} | ys
    formula = Conjunction(outside + atoms)
    return _separator_projection_plan(
        Implication(rule.consequent, add_existentials_except(
            formula, extract_logic_free_variables(formula) - quantified
        )),
        symbol_table, functools.partial(rap.ThresholdProjection, k=len(xs)),
        {x}
    )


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
    variables, body = _existential_variables_and_body(formula, True)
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


MAX_COPY_VARIABLES = 4
# Inclusion-exclusion expands a conjunction of m clauses into 2^m - 1
# disjunctions and tests the containment of each pair of them, a second per
# thousand pairs: a conjunction of more clauses is not lifted.
MAX_INCLUSION_EXCLUSION_CLAUSES = 5


def _copies_by_quantified_variable(atoms, variables, xs):
    """The copies of `atoms` by `x` of `xs`, each the `x`, the other
    `variables` connected to it by the atoms and the atoms, sorted by
    `x`; and the atoms without `variables`; or None if the atoms are not
    one copy for each `x`, the same up to the renaming of `x` and its
    variables (compared by the permutations of the at most
    `MAX_COPY_VARIABLES` of them)."""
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
    if groups:
        return None, None
    x0, ys0, atoms0 = copies[0]
    ys0 = sorted(ys0, key=lambda v: v.name)
    if len(ys0) > MAX_COPY_VARIABLES or not all(
        len(ys) == len(ys0) and any(
            Counter(
                ReplaceExpressionWalker(
                    {x: x0, **dict(zip(sorted(ys, key=lambda v: v.name), p))}
                ).walk(f) for f in fs
            ) == Counter(atoms0)
            for p in permutations(ys0)
        )
        for x, ys, fs in copies[1:]
    ):
        return None, None
    return copies, tuple(outside)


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


def _projection_applies(antecedent, symbol_table):
    """Whether `antecedent` is `∃X φ` with variables of `X` on which
    `projection_plan` projects: the checks of a single kind of quantifier
    and of unateness are then applied to each query it lifts."""
    return any(
        split(antecedent, symbol_table) is not None
        for split in (
            _split_choice_projection, _split_separator_projection,
            _split_exclusive_projection,
        )
    )


def _disjoint_projection_plan(rule, symbol_table):
    split = (
        _split_choice_projection(rule.antecedent, symbol_table) or
        _split_exclusive_projection(rule.antecedent, symbol_table)
    )
    if split is None:
        return None
    projected, other_variables, conjuncts = split
    plan = _projected_plan(
        rule.antecedent, Conjunction(conjuncts), projected, other_variables,
        rap.DisjointProjection, symbol_table
    )
    if plan is None:
        conjuncts = _comparisons_as_relations(
            projected, other_variables, conjuncts, symbol_table
        )
        if conjuncts is not None:
            plan = _projected_plan(
                rule.antecedent, Conjunction(conjuncts), projected,
                other_variables, rap.DisjointProjection, symbol_table
            )
    return plan


def _comparisons_as_relations(projected, quantified, conjuncts, symbol_table):
    """The conjuncts with each comparison `t ⊲ v` of a `projected`
    variable `v` and a `quantified` one `t` replaced by `L(t, v)`, `L`
    being the deterministic relation of the values of `t` and `v` in the
    tuples of conjunct atoms `A(t)` and `B(v)` which satisfy it, as
    `A(t) ∧ B(v) ∧ t ⊲ v ≡ A(t) ∧ B(v) ∧ L(t, v)`; `L` binds `v` where
    only the comparison has it. None if there is no such comparison or
    an atom or the tuples of its relation are missing.
    """
    atoms = [
        f for f in conjuncts
        if isinstance(f, FunctionApplication) and isinstance(f.functor, Symbol)
    ]
    replaced = tuple(
        f for f in conjuncts if is_comparison(f) and
        len(projected & set(f.args)) == len(quantified & set(f.args)) == 1
    )
    if not replaced:
        return None
    relations = {}
    for comparison in replaced:
        domains = tuple(
            next((atom for atom in atoms if term in atom.args), None)
            for term in comparison.args
        )
        if any(domain is None for domain in domains):
            return None
        relations[comparison] = _materialised_atom(
            add_existentials_except(
                Conjunction(domains + (comparison,)), set(comparison.args)
            ),
            comparison.args, symbol_table
        )
    if any(r is None for r in relations.values()):
        return None
    return tuple(relations.get(f, f) for f in conjuncts)


def _separator_projection_plan(
    rule, symbol_table, projection=rap.IndependentProjection, separators=None
):
    split = _split_separator_projection(
        rule.antecedent, symbol_table, separators
    )
    if split is None:
        return None
    separator, other_variables, inside, outside = split
    inside_formula = Conjunction(inside)
    plan = _projected_plan(
        add_existentials_except(
            inside_formula,
            extract_logic_free_variables(inside_formula) -
            other_variables - {separator}
        ),
        inside_formula, {separator}, other_variables,
        projection, symbol_table
    )
    if plan is None or len(outside) == 0:
        return plan
    outside_plans = _lift_pure(
        (Implication(
            Symbol.fresh()(*extract_logic_free_variables(
                Conjunction(outside)
            )),
            Conjunction(outside)
        ),),
        symbol_table
    )
    if outside_plans is None:
        return None
    return rap.NaturalJoin(outside_plans[0], plan)


def _projected_plan(
    formula, body, projected, other_variables, projection, symbol_table
):
    """`projection` of the plan of `body`, the `other_variables`
    quantified and the `projected` ones free, on the free variables of
    `formula`."""
    free_variables = extract_logic_free_variables(formula)
    body = PQD.walk(add_existentials_except(
        body, extract_logic_free_variables(body) - other_variables
    ))
    plans = _lift_pure(
        (Implication(Symbol.fresh()(*(free_variables | projected)), body),),
        symbol_table
    )
    if plans is None:
        return None
    return projection(
        plans[0],
        tuple(
            str2columnstr_constant(v.name)
            for v in sorted(free_variables, key=lambda v: v.name)
        )
    )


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


def _split_choice_projection(antecedent, symbol_table):
    """The variables of `∃X (C(ū) ∧ φ)` in `C(ū)`, the other variables of
    `X` and the conjuncts, if `C` is a probabilistic choice whose atom is
    a conjunct with variables of `X` and which occurs nowhere else, or
    None.
    """
    variables, body = _existential_variables_and_body(antecedent, True)
    functors = [atom.functor for atom in extract_logic_atoms(body)]
    for atom in ExtractConjunctAtoms().walk(body):
        projected = variables & set(atom.args)
        if (
            projected and functors.count(atom.functor) == 1 and
            is_atom_a_probabilistic_choice_relation(atom, symbol_table)
        ):
            return projected, variables - projected, extract_conjuncts(body)
    return None


def _split_separator_projection(antecedent, symbol_table, separators=None):
    """A separator variable `v` of the conjuncts `ψ` of `∃X φ` with
    variables of `X`, the other variables of `X`, `ψ` and the other
    conjuncts, sharing no probabilistic relation with `ψ`, or None. Only
    the `separators`, if given, are tried.
    """
    variables, body = _existential_variables_and_body(antecedent)
    if len(variables) == 0:
        return None
    conjuncts = extract_conjuncts(body)
    inside = tuple(
        f for f in conjuncts
        if not extract_logic_free_variables(f).isdisjoint(variables)
    )
    outside = tuple(f for f in conjuncts if f not in inside)
    deterministic_symbols = _deterministic_symbols(body, symbol_table)
    if (
        outside and
        (_functors(Conjunction(inside)) & _functors(Conjunction(outside)))
        - deterministic_symbols
    ):
        return None
    for variable in sorted(
        variables if separators is None else variables & separators,
        key=lambda v: v.name
    ):
        others = variables - {variable}
        quantified = Conjunction(inside)
        for other in sorted(others, key=lambda v: v.name):
            quantified = ExistentialPredicate(other, quantified)
        if _separates(variable, quantified, symbol_table):
            return variable, others, inside, outside
    return None


def _split_exclusive_projection(antecedent, symbol_table):
    """The variable `v` of `∃X φ`, the other variables of `X` and the
    conjuncts of `φ`, if `φ` has the conjuncts `R(ū)`, whose only
    variable of `X` is `v`, and `¬∃w (R(ū[w/v]) ∧ w ≠ v)`, or None.
    """
    variables, body = _existential_variables_and_body(antecedent)
    conjuncts = extract_conjuncts(body)
    for atom, variable in ExcludingNegations().walk(body):
        if atom in conjuncts and variables & set(atom.args) == {variable}:
            return {variable}, variables - {variable}, conjuncts
    variables, body = _existential_variables_and_body(antecedent, True)
    conjuncts = extract_conjuncts(body)
    for variable in sorted(variables, key=lambda v: v.name):
        extremum = _extremum_conjunct(
            variable, variables, conjuncts, symbol_table
        )
        if extremum is not None:
            return {variable}, variables - {variable}, conjuncts + (extremum,)
    return None


def _extremum_conjunct(variable, variables, conjuncts, symbol_table):
    """`¬∃w ∃Y' (K[w/v, Y'/Y] ∧ w < v)`, `v` being *variable*, if `v` is
    the lesser side of every comparison with it, whose other side is a
    term without `v`, `K` being the conjuncts
    with `v` but these comparisons and those connected to them by the
    other variables `Y` of `variables`, which the comparisons do not have,
    and `K` an atom whose only variable of `variables` is `v` or `∃Y K`
    independent for different values of `v`; or the same with `w > v` if
    it is the greater side, or None. The least (greatest) value of `v` for
    which `∃Y K` holds satisfies the comparisons of any other value, so
    the conjunct is implied.
    """
    sides = set()
    comparisons = [
        f for f in conjuncts
        if is_comparison(f) and variable in extract_logic_free_variables(f)
    ]
    for comparison in comparisons:
        if comparison.functor.value not in ORDER_SIDES or variable not in (
            comparison.args
        ) or [
            variable in extract_logic_free_variables(arg)
            for arg in comparison.args
        ].count(True) != 1:
            return None
        sides.add(ORDER_SIDES[comparison.functor.value][
            comparison.args.index(variable)
        ])
    formulas = Conjunction(tuple(
        f for f in conjuncts if f not in comparisons
    ))
    group = next(
        (
            Conjunction(tuple(formulas.formulas[i] for i in component))
            for component in connected_components(
                args_co_occurence_graph(formulas, variables)
            )
            if any(
                variable in extract_logic_free_variables(formulas.formulas[i])
                for i in component
            )
        ),
        None
    )
    if len(sides) != 1 or group is None:
        return None
    others = extract_logic_free_variables(group) & variables - {variable}
    if (
        others & extract_logic_free_variables(Conjunction(comparisons)) or
        not _separates(
            variable, add_existentials_except(
                group, extract_logic_free_variables(group) - others
            ), symbol_table
        ) and not (len(group.formulas) == 1 and not others)
    ):
        return None
    w = Symbol.fresh()
    renaming = {variable: w, **{y: Symbol.fresh() for y in others}}
    return Negation(add_existentials_except(
        Conjunction(
            ReplaceExpressionWalker(renaming).walk(group).formulas +
            (sides.pop()(w, variable),)
        ),
        extract_logic_free_variables(group) - others
    ))


class ExcludingNegations(PatternWalker):
    """The atoms `R(ū[v/w])` and the variables `v` of the negated conjuncts
    `¬∃w (R(ū) ∧ w ≠ v)` of a conjunction: where such a conjunct holds,
    `R(ū[a/v])` holds for no value `a` other than that of `v`. With
    `w < v`, or `w > v`, `v` is the least, or greatest, value for which
    it holds: in both cases, for at most one value of `v`."""

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        return OrderedSet(chain.from_iterable(
            self.walk(formula) for formula in conjunction.formulas
        ))

    @add_match(
        Negation(ExistentialPredicate(Symbol, Conjunction((
            FunctionApplication(Symbol, ...),
            FunctionApplication(Constant, (Symbol, Symbol))
        )))),
        lambda negation: _excludes(
            negation.formula.head, *negation.formula.body.formulas
        )
    )
    def atom_and_inequality(self, negation):
        return _excluded(
            negation.formula.head, *negation.formula.body.formulas
        )

    @add_match(
        Negation(ExistentialPredicate(Symbol, Conjunction((
            FunctionApplication(Constant, (Symbol, Symbol)),
            FunctionApplication(Symbol, ...)
        )))),
        lambda negation: _excludes(
            negation.formula.head, *reversed(negation.formula.body.formulas)
        )
    )
    def inequality_and_atom(self, negation):
        return _excluded(
            negation.formula.head, *reversed(negation.formula.body.formulas)
        )

    @add_match(...)
    def other(self, expression):
        return OrderedSet()


def _excludes(other, atom, inequality):
    return (
        inequality.functor.value in STRICT_COMPARISONS and
        other in atom.args and other in inequality.args and
        len(set(inequality.args)) == 2
    )


def _excluded(other, atom, inequality):
    """`R(ū[v/w])` and `v`, for `R(ū)` and `w ≠ v`, `w` being *other*."""
    variable, = set(inequality.args) - {other}
    return OrderedSet([
        (ReplaceExpressionWalker({other: variable}).walk(atom), variable)
    ])


def _separates(variable, formula, symbol_table):
    """Whether the events of `formula` for different values of `variable`
    have different tuples: every probabilistic atom of `formula`, within
    its negations and existentials too, has `variable`, at a common
    position for any two atoms of a relation, and none is of a
    probabilistic choice, whose tuples are not independent. Comparisons
    and deterministic relations do not count."""
    atoms = [
        atom for atom in extract_logic_atoms(formula)
        if isinstance(atom.functor, Symbol) and
        not is_atom_a_deterministic_relation(atom, symbol_table)
    ]
    if any(
        variable not in atom.args or
        is_atom_a_probabilistic_choice_relation(atom, symbol_table)
        for atom in atoms
    ):
        return False
    positions = [
        (
            atom.functor,
            {i for i, arg in enumerate(atom.args) if arg == variable}
        )
        for atom in atoms
    ]
    return all(
        not positions_a.isdisjoint(positions_b)
        for (functor_a, positions_a), (functor_b, positions_b)
        in combinations(positions, 2)
        if functor_a == functor_b
    )


def negation_subtraction_plan(
    consequent, remainder, negated_formula, symbol_table
):
    """Plan for `A ∧ ¬N` as P[A] - P[A ∧ N], which is sound for any `A`
    and `N`, as `A ∧ N` implies `A`.

    Parameters
    ----------
    consequent : FunctionApplication
        head of the rule.
    remainder : Conjunction
        the conjunction `A`.
    negated_formula : LogicExpression
        the formula `N`, whose free variables are those of `A` or a
        subset.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if `A` or `A ∧ N` is not liftable.
    """
    plans = _lift_pure(
        (
            Implication(consequent, remainder),
            Implication(
                consequent,
                Conjunction(remainder.formulas + (negated_formula,))
            ),
        ),
        symbol_table
    )
    if plans is None:
        return None
    return rap.Subtraction(*plans)


def free_variable_shattering_plan(
    consequent, remainder, negated_formula, symbol_table
):
    """Plan for `A ∧ ¬∃t ψ(t)` when the dependency between `A` and `ψ`
    comes from atoms in which a free variable `x` of `A` takes the place
    of `t`, such as `R(x) ∧ ¬∃t (R(t) ∧ S(x, t))` or
    `R(x, y) ∧ ¬∃t (R(x, t) ∧ T(t))`. As

        ∃t ψ(t) ≡ ψ(x) ∨ ∃t (t ≠ x ∧ ψ(t))

    the plan is, with `L = lift(A ∧ ¬ψ(x))`,

        Difference(L, ind-π σ_{t ≠ x}(lift(ψ(t)) ⋈ support(L)))

    where joining with the tuples of `L` provides the values of `x`
    when it is not a free variable of `ψ`.

    which is sound when

    * `t` is a separator variable of `ψ`, so that the events ψ(t) for
      different `t` are independent;
    * when t ≠ x, every probabilistic atom of `ψ(t)` is a different
      tuple from the atoms of the same relation in `A` and `ψ(x)`: it
      has `t` in a position where they have `x`.

    Parameters
    ----------
    consequent : FunctionApplication
        head of the rule.
    remainder : Conjunction
        the conjunction `A`.
    negated_formula : LogicExpression
        the formula `∃t ψ(t)`, whose free variables are those of `A` or
        a subset.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if the rule does not apply.
    """
    free_variables = extract_logic_free_variables(negated_formula)
    body = ExtractExistentialPrefix().walk(negated_formula)[1]
    remainder_variables = extract_logic_free_variables(remainder)
    for t in extract_logic_free_variables(body) - free_variables:
        psi_t = add_existentials_except(body, free_variables | {t})
        if not _is_separator_variable(t, psi_t, symbol_table):
            continue
        for x in sorted(remainder_variables, key=lambda v: v.name):
            psi_x = ReplaceExpressionWalker({t: x}).walk(psi_t)
            if not _are_different_tuples_when_different(
                psi_t, t, Conjunction(remainder.formulas + (psi_x,)), {x},
                symbol_table
            ):
                continue
            plans = _lift_pure(
                (Implication(
                    consequent,
                    Conjunction(remainder.formulas + (Negation(psi_x),))
                ),),
                symbol_table
            )
            if plans is None:
                continue
            separated_plan = _separated_existential_plan(
                t, psi_t, (NE(t, x),), plans[0], remainder_variables,
                symbol_table
            )
            if separated_plan is not None:
                return rap.Difference(plans[0], separated_plan)
    return None


def comparison_conjunct_plan(consequent, remainder, conjunct, symbol_table):
    """Plan for `A ∧ ∃t (ψ(t) ∧ C)` or `A ∧ ¬∃t (ψ(t) ∧ C)`, where `C`
    is a conjunction of comparisons between `t`, the free variables and
    constants, e.g. `P(x, y) ∧ ¬∃w (P(w, y) ∧ w ≠ x)`. Following
    Olteanu & Huang [1], with `L = lift(A)`, the event
    `E = ∃t (ψ(t) ∧ C)` is planned as

        ind-π σ_C(lift(ψ(t)) ⋈ support(L))

    and the plan is `L ⋈ E`, or `Difference(L, E)` if negated. This is
    sound when `t` is a separator variable of `ψ`, and when every
    probabilistic atom of `ψ(t)` is a different tuple from the atoms
    of the same relation in `A`, because it has `t` in a position where
    they have a term from which `C` makes `t` different.

    [1] Olteanu, D. & Huang, J. Secondary-storage confidence computation
    for conjunctive queries with inequalities. SIGMOD 2009, 389–402.

    Parameters
    ----------
    consequent : FunctionApplication
        head of the rule.
    remainder : Conjunction
        the conjunction `A`.
    conjunct : LogicExpression
        the existential conjunct, possibly negated.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if the rule does not apply.
    """
    negated = isinstance(conjunct, Negation)
    existential = conjunct.formula if negated else conjunct
    free_variables = extract_logic_free_variables(existential)
    body = ExtractExistentialPrefix().walk(existential)[1]
    formulas = extract_conjuncts(body)
    comparisons = tuple(f for f in formulas if is_comparison(f))
    psi_body = Conjunction(tuple(
        f for f in formulas if not is_comparison(f)
    ))
    if _shares_a_choice_relation(psi_body, remainder, symbol_table):
        return None
    remainder_variables = (
        extract_logic_free_variables(remainder) | free_variables
    )
    for t in extract_logic_free_variables(body) - free_variables:
        if not all(
            extract_logic_free_variables(comparison) <= free_variables | {t}
            for comparison in comparisons
        ):
            continue
        psi_t = add_existentials_except(psi_body, free_variables | {t})
        if not (
            _is_separator_variable(t, psi_t, symbol_table) and
            _are_different_tuples_when_different(
                psi_t, t, remainder,
                _terms_different_from(t, comparisons), symbol_table
            )
        ):
            continue
        plans = _lift_pure(
            (Implication(consequent, remainder),), symbol_table
        )
        if plans is None:
            return None
        separated_plan = _separated_existential_plan(
            t, psi_t, comparisons, plans[0], remainder_variables,
            symbol_table
        )
        if separated_plan is None:
            continue
        if negated:
            return rap.Difference(plans[0], separated_plan)
        return rap.NaturalJoin(plans[0], separated_plan)
    return None


def _separated_existential_plan(
    t, psi_t, comparisons, remainder_plan, remainder_variables,
    symbol_table
):
    """Plan for `∃t (ψ(t) ∧ C)`, `t` being a separator variable of `ψ`,
    for each tuple of `remainder_plan`, which provides the values of the
    free variables of `C` which are not free in `ψ`:

        ind-π σ_C(lift(ψ(t)) ⋈ support(remainder_plan))
    """
    plans = _lift_pure(
        (Implication(
            Symbol.fresh()(*extract_logic_free_variables(psi_t)), psi_t
        ),),
        symbol_table
    )
    if plans is None:
        return None
    plan = rap.NaturalJoin(plans[0], rap.Support(remainder_plan))
    plan = select_comparisons(plan, comparisons)
    return rap.IndependentProjection(
        plan,
        tuple(str2columnstr_constant(v.name) for v in remainder_variables)
    )


def _are_different_tuples_when_different(
    formula, t, other_formula, different_terms, symbol_table
):
    """Whether, when `t` is different from `different_terms`, every
    probabilistic atom of `formula` is a different tuple from the atoms of
    the same relation in `other_formula`, because it has `t` in a
    position where they have one of `different_terms`.
    """
    deterministic_symbols = _deterministic_symbols(formula, symbol_table)
    other_atoms = extract_logic_atoms(other_formula)
    return all(
        any(
            arg == t and other_arg in different_terms
            for arg, other_arg in zip(atom.args, other_atom.args)
        )
        for atom in extract_logic_atoms(formula)
        if atom.functor not in deterministic_symbols
        for other_atom in other_atoms
        if other_atom.functor == atom.functor
    )


def _is_separator_variable(t, formula, symbol_table):
    separator_variables, _ = find_separator_variables(
        ExistentialPredicate(t, formula), symbol_table
    )
    return t in separator_variables


def _is_existential_conjunct(formula):
    if isinstance(formula, Negation):
        formula = formula.formula
    return isinstance(formula, ExistentialPredicate)


def _terms_different_from(t, comparisons):
    """Terms from which the comparisons make `t` different."""
    terms = set()
    for comparison in comparisons:
        if comparison.functor.value in STRICT_COMPARISONS:
            left, right = comparison.args
            if left == t:
                terms.add(right)
            elif right == t:
                terms.add(left)
    return terms


def _lift_pure(rules, symbol_table):
    """Lift each rule, returning the plans if all of them are pure,
    None otherwise.
    """
    plans = tuple(
        lift_with_dependent_negations(rule, symbol_table, check=True)
        for rule in rules
    )
    if all(is_pure_lifted_plan(plan) for plan in plans):
        return plans
    return None


def _split_comparison_conjunct(antecedent):
    """Find an existential conjunct, possibly negated, with comparisons
    and whose free variables are among those of the rest, or, if it is
    not negated, of its atoms other than comparisons.

    Returns
    -------
    Optional[Tuple[Conjunction, LogicExpression]]
        the conjunction without the conjunct and the conjunct, or None if
        there is no such conjunct.
    """
    if not isinstance(antecedent, Conjunction):
        return None
    for i, formula in enumerate(antecedent.formulas):
        remainder = Conjunction(
            antecedent.formulas[:i] + antecedent.formulas[i + 1:]
        )
        atoms = extract_logic_atoms(formula)
        extra = (
            extract_logic_free_variables(formula) -
            extract_logic_free_variables(remainder)
        )
        if (
            _is_existential_conjunct(formula) and
            any(is_comparison(a) for a in atoms) and
            (not extra or (
                isinstance(formula, ExistentialPredicate) and
                extra <= extract_logic_free_variables(Conjunction(tuple(
                    a for a in atoms if not is_comparison(a)
                )))
            ))
        ):
            return remainder, formula
    return None


def _split_dependent_conjunct(antecedent, conjunct_class, symbol_table):
    """Find a conjunct of class `conjunct_class` sharing probabilistic
    symbols with the rest of the conjunction, and whose free variables
    are among those of the rest.

    Returns
    -------
    Optional[Tuple[Conjunction, LogicExpression]]
        the conjunction without the conjunct and the conjunct, or None if
        there is no such conjunct.
    """
    if not isinstance(antecedent, Conjunction):
        return None
    deterministic_symbols = _deterministic_symbols(antecedent, symbol_table)
    for i, formula in enumerate(antecedent.formulas):
        if not isinstance(formula, conjunct_class):
            continue
        remainder = Conjunction(
            antecedent.formulas[:i] + antecedent.formulas[i + 1:]
        )
        if (
            extract_logic_free_variables(formula) <=
            extract_logic_free_variables(remainder) and
            (_functors(formula) & _functors(remainder)) -
            deterministic_symbols
        ):
            return remainder, formula
    return None


def _shares_a_choice_relation(formula, other_formula, symbol_table):
    return any(
        is_atom_a_probabilistic_choice_relation(atom, symbol_table)
        for atom in extract_logic_atoms(formula)
        if atom.functor in _functors(other_formula)
    )


def solve_marg_query(rule, cpl):
    return lift_solve_marg_query(rule, cpl, solve_succ_query)


def dalvi_suciu_lift(rule, symbol_table):
    '''
    Translation from a datalog rule which allows disjunctions in the body
    to a safe plan according to [1]. Non-liftable segments are identified
    by the `NonLiftable` expression.
    [1] Dalvi, N. & Suciu, D. The dichotomy of probabilistic inference
    for unions of conjunctive queries. J. ACM 59, 1–87 (2012).
    '''
    #  rule = RemoveUniversalPredicates().walk(rule)
    rule = RTO.walk(rule)

    has_safe_plan, res = symbol_or_deterministic_plan(rule, symbol_table)
    if has_safe_plan:
        return res

    # Before the normal forms, which can be much larger than a union.
    disjunction = PQD.walk(rule)
    if isinstance(disjunction, Disjunction):
        plan = ExclusiveDisjunctsPlan(symbol_table).walk(disjunction)
        # Otherwise the rules below are tried on the query as it is.
        if plan is not None and is_pure_lifted_plan(plan):
            return plan

    deterministic_symbols = _deterministic_symbols(rule, symbol_table)
    rule_cnf = convert_ucq_to_ccq(rule, transformation='CNF')
    # The clauses of the conjunctive normal form are lifted apart.
    cnf_is_usable = _clauses_are_range_restricted(rule_cnf)
    if cnf_is_usable and (
        len(extract_logic_atoms(rule_cnf)) < len(extract_logic_atoms(rule))
    ):
        # Minimisation removed redundant atoms: the base cases
        # might apply to the minimised rule.
        return dalvi_suciu_lift(RTO.walk(rule_cnf), symbol_table)
    connected_components = symbol_connected_components(
        rule_cnf, ignore_symbols=deterministic_symbols
    )
    if (
        cnf_is_usable
        and len(connected_components) > 1
        and not all(map(_is_negation, connected_components))
    ):
        plan = components_plan(
            connected_components, rap.NaturalJoin, symbol_table,
            negative_operation=rap.Difference
        )
        if is_pure_lifted_plan(plan):
            return plan
        # Otherwise the rules below are tried on the query as it is,
        # but apart on the components that do not depend on each other.
        groups = components_sharing_free_variables(connected_components)
        if len(groups) > 1:
            return components_plan(
                [
                    Conjunction(tuple(chain.from_iterable(
                        connected_components[i].formulas
                        for i in sorted(group)
                    )))
                    for group in groups
                ],
                rap.NaturalJoin, symbol_table,
                negative_operation=rap.Difference
            )

    rule_dnf = convert_ucq_to_ccq(rule, transformation='DNF')
    connected_components = symbol_connected_components(
        rule_dnf, ignore_symbols=deterministic_symbols
    )
    if len(connected_components) > 1 and _union_has_the_same_columns(
        Disjunction(tuple(connected_components))
    ):
        if any(map(_is_negation, connected_components)):
            # The union of a negation is not planned.
            return NonLiftable(rule)
        return components_plan(
            connected_components, rap.Union, symbol_table
        )

    rule_pdnf = convert_to_pnf_with_dnf_matrix(rule_dnf)
    has_svs, plan = has_separator_variables(rule_pdnf, symbol_table)
    # Otherwise the rules below are tried on the query as it is.
    if has_svs and is_pure_lifted_plan(plan):
        return plan

    has_safe_plan, plan = disjoint_separator(rule_dnf, symbol_table)
    if has_safe_plan:
        return plan

    if (
        cnf_is_usable and
        1 < len(rule_cnf.formulas) <= MAX_INCLUSION_EXCLUSION_CLAUSES and
        _have_the_same_free_variables(rule_cnf.formulas)
    ):
        return inclusion_exclusion_conjunction(rule_cnf, symbol_table)

    plan = different_free_variables_plan(rule, symbol_table)
    if plan is not None:
        return plan

    return NonLiftable(rule)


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
    quantified, body = _existential_variables_and_body(rule)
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
        elif 2 <= len(variables) <= MAX_ANSWER_VARIABLES_AT_A_POSITION:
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
    same = ReplaceExpressionWalker({
        v: block[0] for block in blocks for v in block[1:]
    }).walk(query)
    if any(
        y not in representatives and not _are_different_tuples_when_different(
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
        if not _are_different_tuples_when_different(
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
        not _is_separator_variable(y, renamed_query, symbol_table)
        for y in bound
    ):
        return None
    plan = select_comparisons(
        dalvi_suciu_lift(renamed_query, symbol_table),
        [NE(x, y) for x, y in combinations(representatives, 2)]
    )
    projections = compute_projections_needed_to_reintroduce_head_terms(
        None, query, same
    )
    if projections:
        plan = ExtendedProjection(plan, projections)
    return plan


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


def _functors(formula):
    return set(atom.functor for atom in extract_logic_atoms(formula))


def _deterministic_symbols(rule, symbol_table):
    return frozenset(
        atom.functor for atom in extract_logic_atoms(rule)
        if is_atom_a_deterministic_relation(atom, symbol_table)
    )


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
        and _union_has_the_same_columns(
            convert_to_pnf_with_dnf_matrix(rule)
        )
    ):
        free_vars = extract_logic_free_variables(rule)
        rule = MakeExistentialsImplicit().walk(rule)
        result = TranslateToNamedRA().walk(rule)
        proj_cols = tuple(Constant(ColumnStr(v.name)) for v in free_vars)
        has_safe_plan = True
        res = rap.Support(rap.Projection(result, proj_cols))
    return has_safe_plan, res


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
    rule = PQD.walk(RUP.walk(PQD.walk(MNTA.walk(rule))))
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
            convert_to_cnf_existential_ucq, fresh_symbols_expression
        )
        minimize = minimize_ucq_in_cnf
        gcd = GuaranteeConjunction()
    elif transformation == 'DNF':
        fresh_symbols_expression = _normal_form(
            convert_to_dnf_existential_ucq, fresh_symbols_expression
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

    return gcd.walk(final_expression)


def _normal_form(convert, formula):
    """`convert(formula)`, declining a formula outside FO∃¬, which the
    conversions to normal forms do not support."""
    try:
        return convert(formula)
    except NotInFONegE as error:
        raise NonLiftableException(str(error), formula) from error


def _is_negation(component):
    return isinstance(RTO.walk(component), Negation)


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
        atom_symbols = _functors(formula) - ignore_symbols
        for j, formula_ in enumerate(expression.formulas[i + 1:]):
            atom_symbols_ = _functors(formula_) - ignore_symbols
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
        ReplaceExpressionWalker(substitution).walk(disjunct)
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
    plan = dalvi_suciu_lift(body, symbol_table)
    tuples = {atom.functor: _tuples_of(atom, symbol_table)
              for atom in choice_atoms}
    if not is_pure_lifted_plan(plan) and not any(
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
            dalvi_suciu_lift(
                ReplaceExpressionWalker(padding).walk(body), symbol_table
            ),
            *(TranslateToNamedRA().walk(atom) for atom in choice_atoms),
        ])
    return True, rap.DisjointProjection(plan, attributes)


class ExclusiveDisjunctsPlan(PatternWalker):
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
    walk returns None when there is a single group. Its proof is in
    ``doc/probabilistic_lifting.rst``.
    """
    def __init__(self, symbol_table):
        self.symbol_table = symbol_table

    @add_match(Disjunction)
    def disjunction(self, disjunction):
        atoms = [
            [
                atom for atom in ExtractConjunctAtoms().walk(
                    _existential_variables_and_body(disjunct)[1]
                )
                if is_atom_a_probabilistic_choice_relation(
                    atom, self.symbol_table
                )
            ]
            for disjunct in disjunction.formulas
        ]
        groups = connected_components(np.array([
            [not _are_exclusive(first, second) for second in atoms]
            for first in atoms
        ]))
        if len(groups) < 2 or not _union_has_the_same_columns(disjunction):
            return None
        attributes = tuple(
            str2columnstr_constant(v.name)
            for v in extract_logic_free_variables(disjunction)
        )
        tag = str2columnstr_constant(Symbol.fresh().name)
        plans = [
            ExtendedProjection(
                dalvi_suciu_lift(
                    Disjunction(tuple(
                        disjunction.formulas[i] for i in sorted(group)
                    )),
                    self.symbol_table
                ),
                (FunctionApplicationListMember(Constant[int](g), tag),) +
                tuple(FunctionApplicationListMember(a, a) for a in attributes)
            )
            for g, group in enumerate(groups)
        ]
        return rap.DisjointProjection(
            join_in_chunks(plans, rap.Union), attributes
        )


def _are_exclusive(atoms, other_atoms):
    """Whether an atom of `atoms` and one of `other_atoms` of the same
    relation have different constants at a position."""
    return any(
        atom.functor == other.functor and any(
            isinstance(term, Constant) and isinstance(other_term, Constant)
            and term != other_term
            for term, other_term in zip(atom.args, other.args)
        )
        for atom in atoms for other in other_atoms
    )


def _materialised_atom(formula, columns, symbol_table):
    """The atom, on the variables `columns`, of a deterministic relation
    of the tuples of `formula`, its relations being replaced by their
    tuples, or None if one of them is not known as a set."""
    relations = {
        atom.functor: _tuples_of(atom, symbol_table)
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


def _tuples_of(atom, symbol_table):
    """The set of the tuples of an atom, without their probabilities, or
    None if it is not known as a set."""
    entry = symbol_table[atom.functor]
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
            int2columnint_constant(i) for i in range(1, len(atom.args) + 1)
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


def has_separator_variables(query, symbol_table):
    """Returns true if `query` has a separator variable and the plan.

    According to Dalvi and Suciu [1]_ if `query` is in DNF,
    a variable z is called a separator variable if Q starts with ∃z,
    that is, Q = ∃z.Q1, for some query expression Q1, and (a) z
    is a root variable (i.e. it appears in every atom),
    (b) for every relation symbol R, there exists an attribute (R, iR)
    such that every atom with symbol R has z in position iR. This is
    equivalent, in datalog syntax, to Q ≡ Q0←∃z.Q1.

    Also, according to Suciu [2]_ the dual is also true,
    if `query` is in CNF i.e. the separation variable z needs to
    be universally quantified, that is Q = ∀x.Q1. But this is not
    implemented.

    [1] Dalvi, N. & Suciu, D. The dichotomy of probabilistic inference
    for unions of conjunctive queries. J. ACM 59, 1–87 (2012).
    [2] Suciu, D. Probabilistic Databases for All. in Proceedings of the
    39th ACM SIGMOD-SIGACT-SIGAI Symposium on Principles of Database Systems
    19–31 (ACM, 2020).

    Parameters
    ----------
    query : LogicExpression
        UCQ to check if it can have a plan based on a separator variable
        strategy.
    symbol_table : dict
        dictionary of symbols and probabilistic/deterministic fact sets.

    Returns
    -------
    boolean, Expression
        Returns true and the plan if the query has separation variables,
        if not, False and None.
    """
    svs, expression = find_separator_variables(query, symbol_table)
    # Those of every probabilistic atom are separated first, the others
    # being determined by them in the subqueries.
    svs = {
        var for var in svs
        if all(
            var in atom.args for atom in extract_logic_atoms(expression)
            if not is_atom_a_deterministic_relation(atom, symbol_table)
        )
    } or svs
    if len(svs) > 0:
        return True, separator_variable_plan(
            expression, svs, symbol_table
        )
    else:
        return False, None


def find_separator_variables(query, symbol_table):
    '''
    According to Dalvi and Suciu [1]_ if `query` is rewritten in prenex
    normal form (PNF) with a DNF matrix, then a variable z is called a
    separator variable if Q starts with ∃z that is, Q = ∃z.Q1, for some
    query expression Q1, and:
      a. z is a root variable (i.e. it appears in every atom); and
      b. for every relation symbol R in Q1, there exists an attribute (R, iR)
      such that every atom with symbol R has z in position iR.

    This algorithm assumes that Q1 can't be split into independent
    formulas.

    .. [1] Dalvi, N. & Suciu, D. The dichotomy of probabilistic inference
    for unions of conjunctive queries. J. ACM 59, 1–87 (2012).
    .. [2] Suciu, D. Probabilistic Databases for All. in Proceedings of the
    39th ACM SIGMOD-SIGACT-SIGAI Symposium on Principles of Database Systems
    19–31 (ACM, 2020).
    '''
    exclude_variables = extract_logic_free_variables(query)
    query = unify_existential_variables(query)

    if isinstance(query, NaryLogicOperator):
        formulas = query.formulas
    else:
        formulas = [query]

    candidates = extract_probabilistic_root_variables(formulas, symbol_table)
    all_atoms = extract_logic_atoms(query)

    separator_variables = set()
    for var in candidates:
        atom_positions = {}
        for atom in all_atoms:
            if is_atom_a_deterministic_relation(atom, symbol_table):
                # True or false in every world, as in Q1(a) as in Q1(b).
                continue
            functor = atom.functor
            pos_ = {i for i, v in enumerate(atom.args) if v == var}
            if any(
                pos_.isdisjoint(pos)
                for pos in atom_positions.setdefault(functor, [])
            ):
                break
            atom_positions[functor].append(pos_)
        else:
            separator_variables.add(var)

    query = convert_to_pnf_with_dnf_matrix(query)
    query = PQD.walk(query)
    return separator_variables - exclude_variables, query


def extract_probabilistic_root_variables(formulas, symbol_table):
    candidates = None
    # A fact's atom has the variables that the atoms of every clause with
    # its relation determine: a tuple belongs to the subquery of one value.
    clauses = []
    for formula in formulas:
        matrix = ExtractExistentialPrefix().walk(
            convert_to_pnf_with_dnf_matrix(formula)
        )[1]
        clauses += (
            matrix.formulas if isinstance(matrix, Disjunction) else (matrix,)
        )
    for formula in formulas:
        probabilistic_atoms = OrderedSet(
            atom
            for atom in extract_logic_atoms(formula)
            if not is_atom_a_deterministic_relation(atom, symbol_table)
        )
        if len(probabilistic_atoms) == 0:
            continue
        root_variables = reduce(
            lambda y, x: x & y,
            (
                _determined_variables(atom.args, [
                    clause for clause in clauses
                    if atom.functor in _functors(clause)
                ], symbol_table)
                if is_atom_a_probabilistic_fact_relation(atom, symbol_table)
                else set(atom.args)
                for atom in probabilistic_atoms
            )
        )
        pchoice_atoms = OrderedSet(
            atom
            for atom in probabilistic_atoms
            if is_atom_a_probabilistic_choice_relation(atom, symbol_table)
        )
        # all variables occurring in probabilistic choices cannot occur in key
        # positions, as probabilistic choice relations have no key attribute
        # (making their respective tuples mutually exclusive)
        nonkey_variables = set().union(*(set(a.args) for a in pchoice_atoms))
        # variables occurring in non-key positions cannot be root variables
        # because root variables must occur in every atom in a key position
        root_variables -= nonkey_variables
        if candidates is None:
            candidates = root_variables
        else:
            candidates &= root_variables
    if candidates is None:
        candidates = set()
    return candidates


def _determined_variables(variables, clauses, symbol_table):
    """`variables` and the variables that the deterministic atoms which
    are conjuncts of every one of the `clauses` determine from them: those
    of a column on which the columns of the variables already determined
    are a key."""
    variables = set(variables)
    atoms = [
        atom for atom in reduce(
            operator.and_, map(ExtractConjunctAtoms().walk, clauses)
        )
        if is_atom_a_deterministic_relation(atom, symbol_table)
    ]
    determined = None
    while determined != variables:
        determined = set(variables)
        for atom in atoms:
            variables |= _functions_of(atom, determined, symbol_table)
    return variables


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
        variables, body = _existential_variables_and_body(filtered, True)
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
            f.functor: _tuples_of(f, self.symbol_table)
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

def _deterministic_relation(atom, symbol_table):
    """The tuples of the deterministic *atom*'s relation."""
    relation = GetProbabilisticSetAtom(symbol_table).walk(
        atom.functor
    ).relation
    if isinstance(relation, Symbol):
        if not isinstance(symbol_table[relation], Constant):
            # A deterministic subquery, which is computed once.
            symbol_table[relation] = RelationalAlgebraSolver().walk(
                symbol_table[relation]
            )
        relation = symbol_table[relation]
    return relation.value


def _functions_of(atom, variables, symbol_table):
    relation = _deterministic_relation(atom, symbol_table)
    if relation.is_empty():
        # Its columns may be unknown, and its atom is false.
        return set()
    key = tuple(
        relation.columns[i]
        for i, arg in enumerate(atom.args) if arg in variables
    )
    return {
        arg for i, arg in enumerate(atom.args)
        if key and isinstance(arg, Symbol) and arg not in variables and
        _is_function(relation, key, relation.columns[i])
    }


def _is_function(relation, key, column):
    """Whether the *column* of *relation* is a function of its *key*
    columns. Two of its first rows with one key and two values disprove it
    without reading the rest: contiguous rows do at once when the relation
    is ordered by its key, as ``activated`` is by voxel (in about 1 ms;
    counting the distinct values of its 346 M rows took 30 to 45 s);
    otherwise the distinct keys and the distinct pairs of key and value
    are counted. The number of rows read is
    ``[PROBABILISTIC_SOLVER] function_sample_rows`` of the configuration."""
    rows = relation.sample_rows(
        config.getint("PROBABILISTIC_SOLVER", "function_sample_rows"),
        contiguous=True,
    )
    if rows is not None:
        columns = list(relation.columns)
        at = [columns.index(c) for c in key]
        value_at = columns.index(column)
        values = {}
        for row in rows:
            first = values.setdefault(
                tuple(row[i] for i in at), row[value_at]
            )
            # two missing values are one, as distinct values count them
            if first != row[value_at] and (
                first == first or row[value_at] == row[value_at]
            ):
                return False
    return (
        len(relation.projection(*key)) ==
        len(relation.projection(*key, column))
    )


class IsPureLiftedPlan(PatternWalker):
    @add_match(NonLiftable)
    def non_liftable(self, expression):
        return False

    @add_match(NAryRelationalAlgebraOperation)
    def nary(self, expression):
        return all(
            self.walk(relation)
            for relation in expression.relations
        )

    @add_match(BinaryRelationalAlgebraOperation)
    def binary(self, expression):
        return (
            self.walk(expression.relation_left) &
            self.walk(expression.relation_right)
        )

    @add_match(UnaryRelationalAlgebraOperation)
    def unary(self, expression):
        return self.walk(expression.relation)

    @add_match(...)
    def other(self, expression):
        return True


def is_pure_lifted_plan(query):
    return IsPureLiftedPlan().walk(query)


def separator_variable_plan(expression, separator_variables, symbol_table):
    """Generate RAP plan for the logic query expression assuming it has
    the given separator variables.

    Parameters
    ----------
    expression : LogicExpression
        expression to generate the plan for.
    separator_variables : Set[Symbol]
        separator variables for expression.
    symbol_table : mapping of symbol to probabilistic table.
        mapping used to figure out specific strategies according to
        the probabilistic table type.

    Returns
    -------
    RelationalAlgebraOperation
        plan for the logic expression.
    """
    variables_to_project = extract_logic_free_variables(expression)
    if any(
        isinstance(expression, ExistentialPredicate)
        for _, expression in expression_iterator(expression)
    ):
        make_implicit = MakeExistentialsImplicit()
        quantifier_class = ExistentialPredicate
        projection_class = rap.IndependentProjection
    else:
        make_implicit = MakeUniversalsImplicit()
        quantifier_class = UniversalPredicate
        projection_class = rap.IndependentProjectionUniversal

    expression = make_implicit.walk(expression)

    quantified_to_add = (
        extract_logic_free_variables(expression) -
        variables_to_project -
        separator_variables
    )

    for v in quantified_to_add:
        expression = quantifier_class(v, expression)
    return projection_class(
        dalvi_suciu_lift(expression, symbol_table),
        tuple(
            str2columnstr_constant(v.name)
            for v in variables_to_project
        )
    )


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


def components_plan(
    components, operation, symbol_table,
    negative_operation=None,
    unary_negative_operation=None,
):
    positive_formulas = []
    negative_formulas = []
    for component in components:
        component = RTO.walk(component)
        if isinstance(component, Negation):
            formula = dalvi_suciu_lift(component.formula, symbol_table)
            negative_formulas.append(formula)
        else:

            formula = dalvi_suciu_lift(component, symbol_table)
            positive_formulas.append(formula)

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
        not all(map(_union_has_the_same_columns, c.formulas))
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


def _have_the_same_free_variables(formulas):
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
    new_formulas, weights = zip(
        *(
            (dalvi_suciu_lift(formulas[subset], symbol_table), weight)
            for subset, weight in formulas_weights.items()
            if weight != 0
        )
    )

    return rap.WeightedNaturalJoin(
        tuple(new_formulas), tuple(Constant[int](w) for w in weights)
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
        finds that the disjunction of `T` implies that of `S`, closed
        transitively: the order contains the inclusion of the subsets,
        and is contained in the implication of the disjunctions.
    """
    subsets = [subset for subset, _ in formula_powerset]
    formulas = [formula for _, formula in formula_powerset]
    below = [
        [
            subsets[j] <= subsets[i] or is_contained(formulas[i], formulas[j])
            for j in range(len(subsets))
        ]
        for i in range(len(subsets))
    ]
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
