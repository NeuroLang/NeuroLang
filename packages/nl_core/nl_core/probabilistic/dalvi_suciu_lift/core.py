import logging
from contextlib import suppress
from functools import partial, reduce
from itertools import chain

import numpy as np

from ... import relational_algebra_provenance as rap
from nl_expr.config import config
from ...datalog.expression_processing import (
    UnifyVariableEqualities,
    flatten_query,
)
from nl_expr.exceptions import (
    NonLiftableException,
    NotRankedException,
    UnsupportedSolverError,
)
from nl_expr.expression_walker import expression_iterator
from nl_expr.expressions import Symbol
from nl_expr.logic import (
    FALSE,
    TRUE,
    Conjunction,
    Disjunction,
    Implication,
    Negation,
)
from nl_expr.logic.expression_processing import (
    extract_conjuncts,
    extract_logic_atoms,
    extract_logic_free_variables,
    extract_logic_predicates,
    have_the_same_free_variables,
    union_has_the_same_columns,
)
from nl_expr.logic.transformations import (
    existential_variables_and_body,
    is_contradiction,
    is_negation,
    standardise_apart,
)
from nl_expr.utils.various import log_performance
from ..deterministic_subqueries import replace_deterministic_negations
from ..exclusive_views import (
    given_an_asserted_choice,
    program_with_exclusive_views,
    program_with_merged_rules,
)
from ..expression_processing import (
    ChoicesGivenAsserted,
    NegatedChoicesAsOtherTuples,
    UnifyChoicesInNegations,
    are_exclusive,
    lift_optimization_for_choice_predicates,
)
from ..probabilistic_ra_utils import (
    DeterministicFactSet,
    NonLiftable,
    classify_and_wrap_symbols,
    extract_deterministic_symbols,
    generate_probabilistic_symbol_table_for_query,
)
from ..query_resolution import (
    compute_projections_needed_to_reintroduce_head_terms,
    certain_succ_answer,
    empty_succ_answer,
    generate_provenance_query_solver,
    lift_solve_marg_query,
)
from ..containment import is_contained
from ..count_comparison import refuse_plan
from ..expressions import count_comparison
from ..non_repeating_lift import is_non_repeating, non_repeating_plan
from ..ranking import (
    partially_rank_query,
    rank_query,
    verify_that_the_query_is_ranked,
)
from ..shattering import shatter_constants
from ..transforms import (
    CNF_SIZE,
    DNF_SIZE,
    add_existentials_except,
    check_lifting_budget,
    convert_rule_to_ucq,
    convert_to_bounded_pnf_with_dnf_matrix,
    convert_to_dnf_existential_ucq,
    verify_the_expansion_is_bounded,
)

from .. import dalvi_suciu_lift as _package
from .at_least import AtLeastOutsideAFilter
from .choices import _exclusive_disjuncts_plan
from .components import (
    components_plan,
    components_sharing_free_variables,
    different_free_variables_plan,
    symbol_or_deterministic_plan,
)
from .connected_components import (
    _normal_form,
    connected_components,
    convert_ucq_to_ccq,
    symbol_connected_components,
)
from .dependent_negations import (
    _projection_applies,
    _split_dependent_conjunct,
    counted_disjunction,
    counted_disjunction_plan,
    lift_with_dependent_negations,
    solve_independent_counts,
)
from .disjoint_separator import disjoint_separator
from .helpers import AACN, GC, PQD, RTO, RUP
from .query_checks import (
    _clauses_are_range_restricted,
    _fails_the_checks,
    _verify_that_the_query_has_no_builtins,
    _verify_that_the_query_has_one_quantifier,
    _verify_that_the_query_is_unate,
)
from .ra_solver import ExtendedRAPToRAWalker, ReplaceAllSymbolsButConstantSets
from .restrictions import ExcludedConstants
from .separators import has_separator_variables
from .shared_rows import conjunction_sharing_rows_plan


LOG = logging.getLogger(__name__)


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

    Notes
    -----
    Where rules reached from the query only differ by a constant, the query
    is solved on the program with those rules merged and on the program as
    written, the second being tried when the solver declines the first. The
    merged program is first when each predicate merged is left with one
    rule, and second when some rules of one stay apart.

    The comparison of two counts is lifted by `solve_independent_counts`.

    """
    if count_comparison(query) is not None:
        refuse_plan(run_relational_algebra_solver)
        return solve_independent_counts(query, cpl_program, solve_succ_query)
    programs, whole = (cpl_program,), True
    merged = program_with_merged_rules(query, cpl_program)
    if merged is not None:
        program, whole = merged
        programs = (program, cpl_program) if whole else (cpl_program, program)
    for program in programs[:-1]:
        with suppress(UnsupportedSolverError, RecursionError):
            return _solve_succ_query_on(
                query, program, run_relational_algebra_solver
            )
    return _solve_succ_query_on(
        query, programs[-1], run_relational_algebra_solver,
        partly_merged=not whole
    )


def _solve_succ_query_on(
    query, cpl_program, run_relational_algebra_solver, partly_merged=False
):
    """`solve_succ_query` on `cpl_program` itself, without merging its
    rules; the queries it poses in turn go through `solve_succ_query`.
    A `partly_merged` program is declined when the normal forms of the
    lifting are large (:ref:`bound-of-the-expansions`)."""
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
        too_large = None
        try:
            check_lifting_budget(flat_query_body)
        except UnsupportedSolverError as error:
            conditioned = given_an_asserted_choice(query, cpl_program)
            if conditioned is not None:
                return solve_succ_query(
                    *conditioned, run_relational_algebra_solver
                )
            # A counted disjunction can be lifted from one of its copies.
            if counted_disjunction(query.consequent, flat_query_body) is None:
                raise
            too_large = error

    try:
        return _lift_flat_query(
            query, flat_query_body, cpl_program,
            run_relational_algebra_solver, partly_merged, too_large
        )
    except UnsupportedSolverError:
        # A union declined whose disjuncts fall into exclusive groups has
        # the sum of the answers of the groups.
        groups = _exclusive_groups(
            RTO.walk(standardise_apart(flat_query_body)),
            set(query.consequent.args)
        )
        if groups is None:
            raise
    # The union of provenance sets adds the probabilities of equal rows.
    return generate_provenance_query_solver(
        {}, run_relational_algebra_solver
    ).walk(reduce(rap.Union, [
        _lift_flat_query(query, group, cpl_program, False, partly_merged)
        for group in groups
    ]))


def _lift_flat_query(
    query, flat_query_body, cpl_program, run_relational_algebra_solver,
    partly_merged, too_large=None
):
    """Lift `query`, whose antecedent is flattened into `flat_query_body`,
    on `cpl_program`. `too_large` is the error of a body above the bound of
    the lifting, raised unless it is lifted from one copy of its event."""
    if flat_query_body == TRUE:
        return certain_succ_answer()
    if FALSE in (
        flat_query_body,
        lift_optimization_for_choice_predicates(flat_query_body, cpl_program)
    ) or (
        isinstance(flat_query_body, Conjunction)
        and any(conjunct == FALSE for conjunct in flat_query_body.formulas)
    ):
        return empty_succ_answer(query)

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
        if is_contradiction(
            existential_variables_and_body(flat_query_body, nested=True)[1]
        ):
            return empty_succ_answer(query)
        flat_query = Implication(query.consequent, flat_query_body)
        lift = partial(
            _normal_form_plan, cpl_program=cpl_program,
            deterministic_relations=deterministic_relations,
            bounded=partly_merged
        )
        # A query above the bound is planned from one copy only.
        planned = (
            too_large is None and _non_repeating_query_plan(
                flat_query, cpl_program, deterministic_relations
            )
        ) or counted_disjunction_plan(flat_query, lift)
        if planned is not None:
            ra_query, symbol_table, shattered_query = planned
        elif too_large is not None:
            raise too_large
        else:
            union = _negated_union(flat_query_body)
            if union is not None:
                flat_query = Implication(query.consequent, union)
            ra_query, symbol_table, shattered_query = lift(flat_query)
            if ra_query is None:
                return (
                    empty_succ_answer(query) if union is None
                    else certain_succ_answer()
                )
            if union is not None:
                ra_query = rap.Difference(certain_succ_answer(), ra_query)
        if not _package.is_pure_lifted_plan(ra_query):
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


def _exclusive_groups(formula, answer_variables):
    """The disjunctions of the groups of disjuncts of `formula`, two or
    more, such that disjuncts of different groups are exclusive, or None,
    see "Exclusive disjuncts" in ``doc/probabilistic_lifting.rst``.

    Two disjuncts are exclusive when one has a conjunct `¬N`, with no
    variable but answer ones, and the conjuncts of the other imply `N`."""
    if not isinstance(formula, Disjunction):
        return None
    conjuncts = [
        extract_conjuncts(existential_variables_and_body(disjunct)[1])
        for disjunct in formula.formulas
    ]

    def negation_free(formula):
        return not any(
            isinstance(e, Negation) for _, e in expression_iterator(formula)
        )

    def implies(premises, formula):
        # The containment expands both into disjunctive normal form, a
        # pair too large for it is not proved.
        try:
            verify_the_expansion_is_bounded(
                Conjunction((formula,) + premises), DNF_SIZE
            )
        except NonLiftableException:
            return False
        return is_contained(formula, Conjunction(premises))

    def refutes(first, second):
        premises = tuple(filter(negation_free, second))
        return bool(premises) and any(
            isinstance(f, Negation) and
            negation_free(f.formula) and
            extract_logic_free_variables(f) <= answer_variables and
            implies(premises, f.formula)
            for f in first
        )

    components = connected_components(np.array([
        [not (refutes(i, j) or refutes(j, i)) for j in conjuncts]
        for i in conjuncts
    ]))
    if len(components) < 2:
        return None
    return [
        RTO.walk(Disjunction(tuple(
            formula.formulas[i] for i in sorted(component)
        )))
        for component in components
    ]


def _negated_union(formula):
    """`A ∨ B` for a `formula` `¬A ∧ ¬B` without free variables, whose
    probability is 1 - P[A ∨ B], otherwise None. It is (1 - P[A]) (1 - P[B])
    only if `A` and `B` are independent, which the plan of the union finds
    out, and not if they share a relation. The disjunctive normal form
    of the union is that of its disjuncts, while that of the conjunction
    multiplies them. The variables, standardised apart, are left free as in
    the body of a query. None too if the union has a negation, which the
    normal form of the conjunction can make positive."""
    conjuncts = extract_conjuncts(formula)
    if extract_logic_free_variables(formula) or not all(
        isinstance(conjunct, Negation) for conjunct in conjuncts
    ):
        return None
    union = Disjunction(tuple(
        existential_variables_and_body(conjunct.formula)[1]
        for conjunct in conjuncts
    ))
    if any(
        isinstance(predicate, Negation)
        for predicate in extract_logic_predicates(union)
    ):
        return None
    return union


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


def _normal_form_plan(
    flat_query, cpl_program, deterministic_relations, bounded
):
    """Plan of the normal form of `flat_query`, None if it is false, with
    its symbol table and the query planned."""
    shattered_query, symbol_table = _prepare_and_optimise_query(
        flat_query, cpl_program, deterministic_relations, bounded=bounded
    )
    if shattered_query.antecedent == FALSE:
        return None, symbol_table, shattered_query
    # The checks that a projection skipped are applied to each query lifted.
    ra_query = lift_with_dependent_negations(
        shattered_query, symbol_table,
        check=_projection_applies(
            shattered_query.antecedent, symbol_table
        ) and _fails_the_checks(flat_query, shattered_query, symbol_table)
    )
    return ra_query, symbol_table, shattered_query


def _prepare_and_optimise_query(
    flat_query, cpl_program, deterministic_relations=None, bounded=False
):
    flat_query_body = _normal_form(
        convert_to_dnf_existential_ucq, DNF_SIZE, flat_query.antecedent
    )
    flat_query_body = RTO.walk(lift_optimization_for_choice_predicates(
        flat_query_body, cpl_program
    ))
    flat_query = Implication(flat_query.consequent, flat_query_body)
    if bounded:
        # Shattering, ranking and lifting a union whose conjunctive normal
        # form is large can take minutes, or recurse too deep, to decline.
        verify_the_expansion_is_bounded(flat_query_body, CNF_SIZE)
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
    ucq = _package.rename_disjoint_restrictions(ucq, symbol_table)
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
    if rule in (TRUE, Conjunction(())):
        # True, as a minimised ⊤ ∨ ψ: the empty tuple of probability 1.
        return certain_succ_answer()

    has_safe_plan, res = symbol_or_deterministic_plan(rule, symbol_table)
    if has_safe_plan:
        return res

    deterministic_symbols = extract_deterministic_symbols(rule, symbol_table)
    atoms = extract_logic_atoms(rule)
    rule_dnf = parts_plan = None
    if are_exclusive(atoms, atoms):
        # Otherwise the rules below are tried on the query as it is.
        with suppress(NonLiftableException):
            # A universal of a negation is seen as a negation.
            disjunction = RUP.walk(PQD.walk(rule))
            # The normal form can be much larger than a union: it is only
            # for one in a conjunction, ∃x ((C(1) ∧ B ∨ C(2) ∧ D) ∧ E).
            if not isinstance(disjunction, Disjunction):
                # Its independent conjuncts apart: the normal form would
                # multiply their outcomes.
                parts = symbol_connected_components(
                    GC.walk(disjunction), ignore_symbols=deterministic_symbols
                )
                if len(parts) > 1 and not any(map(is_negation, parts)):
                    parts_plan = components_plan(
                        parts, rap.NaturalJoin, symbol_table
                    )
                    if _package.is_pure_lifted_plan(parts_plan):
                        return parts_plan
                disjunction = rule_dnf = convert_ucq_to_ccq(
                    rule, transformation='DNF'
                )
            plan = _exclusive_disjuncts_plan(disjunction, symbol_table)
            if plan is not None and _package.is_pure_lifted_plan(plan):
                return plan

    rule_cnf = convert_ucq_to_ccq(rule, transformation='CNF')
    # The clauses of the conjunctive normal form are lifted apart.
    cnf_is_usable = _clauses_are_range_restricted(rule_cnf)
    if cnf_is_usable and (
        len(extract_logic_atoms(rule_cnf)) < len(atoms)
    ):
        # Minimisation removed redundant atoms: the base cases
        # might apply to the minimised rule.
        return _package.dalvi_suciu_lift(RTO.walk(rule_cnf), symbol_table)
    connected_components = symbol_connected_components(
        rule_cnf, ignore_symbols=deterministic_symbols
    )
    if (
        cnf_is_usable
        and len(connected_components) > 1
        and not all(map(is_negation, connected_components))
    ):
        # Those of the clauses that are the conjuncts planned apart above
        # have their plan.
        plan = parts_plan if (
            parts_plan is not None and connected_components == parts
        ) else components_plan(
            connected_components, rap.NaturalJoin, symbol_table,
            negative_operation=rap.Difference
        )
        if _package.is_pure_lifted_plan(plan):
            return plan
        # Otherwise the rules below are tried on the query as it is,
        # but apart on the components that do not depend on each other.
        groups = components_sharing_free_variables(connected_components)
        if len(groups) == len(connected_components):
            # Each was already planned apart.
            return plan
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

    if rule_dnf is None:
        rule_dnf = convert_ucq_to_ccq(rule, transformation='DNF')
    connected_components = symbol_connected_components(
        rule_dnf, ignore_symbols=deterministic_symbols
    )
    if len(connected_components) > 1 and union_has_the_same_columns(
        Disjunction(tuple(connected_components))
    ):
        if any(map(is_negation, connected_components)):
            # The union of a negation is not planned.
            return NonLiftable(rule)
        return components_plan(
            connected_components, rap.Union, symbol_table
        )

    rule_pdnf = convert_to_bounded_pnf_with_dnf_matrix(rule_dnf)
    has_svs, plan = has_separator_variables(rule_pdnf, symbol_table)
    # Otherwise the rules below are tried on the query as it is.
    if has_svs and _package.is_pure_lifted_plan(plan):
        return plan

    has_safe_plan, plan = disjoint_separator(rule_dnf, symbol_table)
    if has_safe_plan:
        return plan

    if cnf_is_usable and len(rule_cnf.formulas) > 1:
        plan = _conjunction_plan(rule_cnf, symbol_table)
        if plan is not None:
            return plan

    plan = different_free_variables_plan(rule, symbol_table)
    if plan is not None:
        return plan

    return NonLiftable(rule)


def _conjunction_plan(conjunction, symbol_table):
    """Plan of a conjunction of clauses conditioning on the rows its clauses
    share, or else by inclusion-exclusion, which grows exponentially with
    the clauses, or None."""
    plan = conjunction_sharing_rows_plan(conjunction, symbol_table)
    if (
        plan is None and
        2 ** len(conjunction.formulas) - 1 <= config.getint(
            "PROBABILISTIC_SOLVER", "max_expansion_terms"
        ) and
        have_the_same_free_variables(conjunction.formulas)
    ):
        plan = _package.inclusion_exclusion_conjunction(
            conjunction, symbol_table
        )
    return plan
