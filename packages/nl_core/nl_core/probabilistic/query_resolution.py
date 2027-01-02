import logging
import operator
import typing
import warnings
from functools import partial
from typing import AbstractSet, Tuple

from ..datalog.aggregation import is_builtin_aggregation_functor
from ..datalog.expression_processing import (
    EQ,
    conjunct_formulas,
    extract_logic_atoms,
    extract_logic_free_variables,
    reachable_code,
)
from ..datalog.instance import MapInstance, WrappedRelationalAlgebraFrozenSet
from ..datalog.range_restriction import check_range_restriction
from nl_expr.config import config
from nl_expr.exceptions import NeuroLangWarning, UnsupportedSolverError
from nl_expr.expression_pattern_matching import add_match
from nl_expr.expression_walker import (
    ChainedWalker,
    ExpressionWalker,
    PatternWalker,
    WalkExpressionsOnceMixin,
    expression_iterator,
)
from nl_expr.expressions import (
    Constant,
    Expression,
    FunctionApplication,
    Symbol,
)
from nl_expr.logic import (
    TRUE,
    Conjunction,
    Implication,
    Negation,
    Union,
    UniversalPredicate,
)
from nl_expr.logic.expression_processing import extract_conjuncts
from ..relational_algebra import (
    EliminateTrivialProjections,
    ExtendedProjection,
    FunctionApplicationListMember,
    Materialise,
    NamedRelationalAlgebraFrozenSet,
    NaturalJoin,
    Projection,
    PushInSelections,
    RelationalAlgebraOperation,
    RelationalAlgebraSolver,
    RenameOptimizations,
    Selection,
    SimplifyExtendedProjectionsWithConstants,
    str2columnstr_constant
)
from ..relational_algebra.optimisers import (
    GreedyJoinOrdering,
    PushUnnamedSelectionsUp,
)
from ..relational_algebra.optimisers.projections import (
    _push_projection_through_join,
)
from ..relational_algebra_provenance import (
    NaturalJoinInverse,
    ProvenanceAlgebraSet
)
from .cplogic.program import CPLogicProgram
from .expression_processing import (
    build_probabilistic_fact_set,
    check_probabilities,
    construct_within_language_succ_result,
    is_query_based_probpredicate,
    is_within_language_prob_query,
    random_predicate_symbols,
    within_language_succ_query_to_intensional_rule
)
from .expressions import (
    CONDITION_ADORNMENT,
    Condition,
    ProbabilisticPredicate,
    is_count_comparison,
)
from .probabilistic_ra_utils import (
    DeterministicFactSet,
    ProbabilisticChoiceSet,
    ProbabilisticFactSet
)
from .sums_of_products import SolveAsContractions
from .probabilistic_semiring_solver import (
    ProbSemiringToRelationalAlgebraSolver
)

class RAQueryGOOOptimiser(
    GreedyJoinOrdering,
    ExpressionWalker,
):
    """
    Greedy join ordering of provenance RA queries.

    Symbols are resolved through ``symbol_table``, and probabilistic or
    deterministic sets through their relation, so that the sizes of the
    sets they stand for drive the join order.
    """

    _sets_with_relation = (
        DeterministicFactSet,
        ProbabilisticChoiceSet,
        ProbabilisticFactSet,
        ProvenanceAlgebraSet,
    )

    def __init__(self, symbol_table=None):
        """
        Create the optimiser.

        Parameters
        ----------
        symbol_table : Mapping, optional
            Mapping from symbols to the sets they stand for, used to
            estimate the size of join operands.

        """
        self.symbol_table = symbol_table

    def resolve_relation(self, expression):
        """
        Resolve symbols and probabilistic sets into their relation.

        Parameters
        ----------
        expression : Expression
            Leaf of a relational algebra expression.

        Returns
        -------
        Expression or None
            Expression for the same relation, or ``None``.

        """
        if isinstance(expression, self._sets_with_relation):
            return expression.relation
        if isinstance(expression, Symbol) and self.symbol_table is not None:
            return self.symbol_table.get(expression)
        return None


AND = Constant(operator.and_)
NE = Constant(operator.ne)

ZERO = Constant[float](0.)
GT = Constant(operator.gt)


def _qbased_probfact_needs_translation(formula: Implication) -> bool:
    if isinstance(formula.antecedent, FunctionApplication):
        antecedent_pred = formula.antecedent
    elif (
        isinstance(formula.antecedent, Conjunction)
        and len(formula.antecedent.formulas) == 1
        and isinstance(formula.antecedent.formulas[0], FunctionApplication)
    ):
        antecedent_pred = formula.antecedent.formulas[0]
    else:
        return True
    # A rule already translated has a fresh probability too: an AGGREGATE
    # of the body is an atom of a fresh symbol
    return not all(
        isinstance(symbol, Symbol) and symbol.is_fresh
        for symbol in (
            antecedent_pred.functor, formula.consequent.probability
        )
    )


LOG = logging.getLogger(__name__)


def empty_succ_answer(query):
    """The SUCC answer without any row, over the head variables of `query`."""
    head_var_names = tuple(
        term.name for term in query.consequent.args
        if isinstance(term, Symbol)
    )
    return ProvenanceAlgebraSet(
        Constant[AbstractSet](
            NamedRelationalAlgebraFrozenSet(("_p_",) + head_var_names)
        ),
        str2columnstr_constant("_p_"),
    )


def certain_succ_answer():
    """The SUCC answer of a query true in every possible world: the empty
    tuple, with probability 1."""
    probability_column = Symbol.fresh().name
    return ProvenanceAlgebraSet(
        Constant[AbstractSet](
            NamedRelationalAlgebraFrozenSet(
                (probability_column,), [(1.0,)]
            )
        ),
        str2columnstr_constant(probability_column),
    )


class QueryBasedProbFactToDetRule(PatternWalker):
    """
    Translate a query-based probabilistic fact to two rules. A deterministic
    rule that takes care of inferring the set of probabilistic tuples and their
    probabilities and a probabilistic rule that transforms the result from the
    deterministic resolution into a proper probabilistic table by re-attaching
    the deterministically-obtained probabilities.

    For example, the rule `P(x) : f(x) :- Q(x)` is translated into the rules

        _f1_(_f2_, x) :- Q(x), _f2_ = f(x)
        P(x) : _f2_ :- _f1_(_f2_, x)

    where `_f1_` and `_f2_` are fresh symbols. Note: we make sure not to
    expose the resulting `_f1_` relation to the user, as it is not part of
    her program.

    """

    @add_match(
        Union,
        lambda union: any(
            is_query_based_probpredicate(formula)
            and _qbased_probfact_needs_translation(formula)
            for formula in union.formulas
        ),
    )
    def union_with_query_based_pfact(self, union):
        new_formulas = list()
        for formula in union.formulas:
            if is_query_based_probpredicate(
                formula
            ) and _qbased_probfact_needs_translation(formula):
                (
                    det_rule,
                    prob_rule,
                ) = self._query_based_probabilistic_fact_to_det_and_prob_rules(
                    formula
                )
                new_formulas.append(det_rule)
                new_formulas.append(prob_rule)
            else:
                new_formulas.append(formula)
        return self.walk(Union(tuple(new_formulas)))

    @add_match(
        Implication,
        lambda implication: is_query_based_probpredicate(implication)
        and _qbased_probfact_needs_translation(implication),
    )
    def query_based_probafact(self, impl):
        (
            det_rule,
            prob_rule,
        ) = self._query_based_probabilistic_fact_to_det_and_prob_rules(impl)
        return self.walk(Union((det_rule, prob_rule)))

    @staticmethod
    def _query_based_probabilistic_fact_to_det_and_prob_rules(impl):
        prob_symb = Symbol.fresh()
        det_pred_symb = Symbol.fresh()
        agg_functor = QueryBasedProbFactToDetRule._get_agg_functor(impl)
        if agg_functor is None:
            eq_formula = EQ(prob_symb, impl.consequent.probability)
            det_consequent = det_pred_symb(
                prob_symb, *impl.consequent.body.args
            )
            prob_antecedent = det_consequent
            det_antecedent = conjunct_formulas(impl.antecedent, eq_formula)
        else:
            det_consequent = det_pred_symb(
                impl.consequent.probability, *impl.consequent.body.args
            )
            prob_antecedent = det_pred_symb(
                prob_symb, *impl.consequent.body.args
            )
            det_antecedent = impl.antecedent
        det_rule = Implication(det_consequent, det_antecedent)
        prob_consequent = impl.consequent.apply(
            prob_symb, impl.consequent.body
        )
        prob_rule = Implication(prob_consequent, prob_antecedent)
        return det_rule, prob_rule

    @staticmethod
    def _get_agg_functor(
        impl: Implication,
    ) -> typing.Union[None, typing.Callable]:
        if not isinstance(
            impl.consequent.probability, FunctionApplication
        ) or not is_builtin_aggregation_functor(
            impl.consequent.probability.functor
        ):
            return
        return impl.consequent.probability.functor


def _has_negation(rule, cpl):
    """Whether the body of `rule`, or of a rule it reaches, has a negation."""
    intensional_database = cpl.intensional_database()
    rules = tuple(
        reached_rule
        for atom in extract_logic_atoms(rule.antecedent)
        if isinstance(atom.functor, Symbol)
        and isinstance(intensional_database.get(atom.functor), Union)
        for reached_rule in intensional_database[atom.functor].formulas
    )
    if rules:
        rules = reachable_code(rules, cpl).formulas
    return any(
        isinstance(expression, (Negation, UniversalPredicate))
        for formula in (rule, *rules)
        for _, expression in expression_iterator(formula.antecedent)
    )


def _possible_conditions(provset, rule, cpl):
    """The tuples of `provset`, the probabilities of the conditions of a
    conditional query, of a possible condition, given which alone a
    conditional probability is defined. A negation gives an impossible
    condition a probability of 0 only up to rounding."""
    tolerance = 0.
    if _has_negation(rule, cpl):
        tolerance = config.getfloat(
            "PROBABILISTIC_SOLVER", "min_condition_probability"
        )
    return ProvenanceAlgebraSet(
        Selection(
            provset.relation,
            GT(provset.provenance_column, Constant(tolerance)),
        ),
        provset.provenance_column,
    )


def solve_within_language_prob_query(
    cpl: CPLogicProgram,
    rule: Implication,
    succ_prob_solver: typing.Callable,
    marg_prob_solver: typing.Callable,
) -> Constant[AbstractSet]:
    query = within_language_succ_query_to_intensional_rule(rule)
    if isinstance(rule.antecedent, Condition):
        provset = marg_prob_solver(query, cpl)
    else:
        # magic sets gave the rule the values that its callers bind
        check_range_restriction(query, cpl.symbol_table, query=True)
        provset = succ_prob_solver(query, cpl)
        adornment = getattr(rule.consequent.functor, "adornment", None)
        if adornment == CONDITION_ADORNMENT:
            provset = _possible_conditions(provset, query, cpl)
    relation = construct_within_language_succ_result(provset, rule)
    return relation


def _solve_for_probabilistic_rule(
    cpl: CPLogicProgram,
    rule: Implication,
    succ_prob_solver: typing.Callable,
):
    provset = succ_prob_solver(rule, cpl)
    return provset.relation


def solve_with_first_solver(solvers, solve):
    """Return ``solve`` of the first solver not raising
    :class:`UnsupportedSolverError`, nor :class:`RecursionError` on a query
    too deep for it; the last one's error propagates."""
    for solver in solvers[:-1]:
        try:
            return solve(solver)
        except (UnsupportedSolverError, RecursionError):
            pass
    return solve(solvers[-1])


def warn_of_certain_condition(rule, cpl):
    """
    Warn when *rule* is the condition of a conditional query, none of its
    atoms is random and it projects a variable. Its probability is then 1,
    and ``PROB[a(x) // c(x)]`` is ``PROB[a(x), c(x)]``, over every x at once.
    """
    if getattr(
        rule.consequent.functor, "adornment", None
    ) != CONDITION_ADORNMENT:
        return
    atoms = extract_logic_atoms(rule.antecedent)
    projected = {
        arg for atom in atoms for arg in atom.args if isinstance(arg, Symbol)
    } - set(rule.consequent.args)
    functors = {atom.functor for atom in atoms}
    if projected and not functors & random_predicate_symbols(cpl):
        names = ", ".join(sorted({
            functor.name for functor in functors
            if isinstance(functor, Symbol) and not functor.is_fresh
        }))
        warnings.warn(
            f"What is known after // ({names}) holds in every possible world: "
            "it is not probabilistic, so it changes no probability and is "
            "read as part of the event, over all its values at once. For a "
            "randomly chosen element, add its probabilistic choice after //, "
            "as chosen in PROB[a(x) // chosen(x)].", NeuroLangWarning
        )


def compute_probabilistic_solution(
    det_edb,
    pfact_db,
    pchoice_edb,
    prob_idb,
    solvers,
    check_qbased_pfact_tuple_unicity=False,
    builtins=None,
    count_comparison_solver=None,
):
    """Solve each probabilistic query with the first of ``solvers``, pairs of
    a SUCC and a MARG solver by priority, that does not decline it; the
    comparison of two counts with ``count_comparison_solver``."""
    solution = MapInstance()
    cpl, prob_idb = build_probabilistic_program(
        det_edb,
        pfact_db,
        pchoice_edb,
        prob_idb,
        check_qbased_pfact_tuple_unicity,
        builtins,
    )
    for rule in prob_idb.formulas:
        if is_within_language_prob_query(rule):
            warn_of_certain_condition(rule, cpl)
            rule_solvers = solvers
            if any(map(
                is_count_comparison, extract_conjuncts(rule.antecedent)
            )):
                if count_comparison_solver is None:
                    raise UnsupportedSolverError(
                        "No solver was given for the comparison of two counts"
                    )
                rule_solvers = ((count_comparison_solver,) * 2,)
            relation = solve_with_first_solver(
                rule_solvers,
                lambda pair: solve_within_language_prob_query(
                    cpl, rule, *pair
                ),
            )
            solution[rule.consequent.functor] = Constant[AbstractSet](
                relation.value.to_unnamed()
            )
    return solution


def lift_solve_marg_query(rule, cpl, succ_solver):
    """
    Solve a MARG query on a CP-Logic program.

    Parameters
    ----------
    query : Implication
        Consequent must be of type `Condition`.
        MARG query of the form `ans(x) :- P(x)`.
    cpl_program : CPLogicProgram
        CP-Logic program on which the query should be solved.

    Returns
    -------
    ProvenanceAlgebraSet
        Provenance set labelled with probabilities for each tuple in the result
        set.

    """
    res_args = tuple(s for s in rule.consequent.args if isinstance(s, Symbol))

    joint_antecedent = Conjunction(
        (
            rule.antecedent.conditioned,
            rule.antecedent.conditioning
        )
    )
    joint_logic_variables = set(res_args)
    joint_rule = Implication(
        Symbol.fresh()(*joint_logic_variables), joint_antecedent
    )
    joint_provset = succ_solver(
        joint_rule, cpl, run_relational_algebra_solver=False
    )

    denominator_antecedent = rule.antecedent.conditioning
    denominator_logic_variables = (
        extract_logic_free_variables(denominator_antecedent) & res_args
    )
    denominator_rule = Implication(
        Symbol.fresh()(*denominator_logic_variables), denominator_antecedent
    )
    denominator_provset = _possible_conditions(
        succ_solver(
            denominator_rule, cpl, run_relational_algebra_solver=False
        ),
        denominator_rule,
        cpl,
    )
    query_solver = generate_provenance_query_solver({}, True)
    provset = query_solver.walk(
        Projection(
            NaturalJoinInverse(joint_provset, denominator_provset),
            tuple(str2columnstr_constant(s.name) for s in res_args),
        )
    )
    return provset


def _discard_query_based_probpredicates(prob_idb):
    return Union(
        tuple(
            formula
            for formula in prob_idb.formulas
            if not (
                isinstance(formula.consequent, ProbabilisticPredicate)
                and formula.antecedent != TRUE
            )
        )
    )


def _add_to_probabilistic_program(
    add_fun,
    pred_symb,
    expr,
    det_edb,
    check_qbased_pfact_tuple_unicity=False,
):
    # handle set-based probabilistic tables
    if isinstance(expr, Constant[typing.AbstractSet]):
        ra_set = expr.value
    # handle query-based probabilistic facts
    elif isinstance(expr, Union):
        impl = expr.formulas[0]
        # we know the rule is of the form
        # P(x_1, ..., x_n) : y :- Q(y, x_1, ..., x_n)
        # where Q is an extensional relation symbol
        # so the values can be retrieved from the EDB
        if impl.antecedent == TRUE:
            # the facts written one at a time, in separate submissions
            ra_set = build_probabilistic_fact_set(
                pred_symb, expr.formulas
            ).value
        elif impl.antecedent.functor in det_edb:
            ra_set = det_edb[impl.antecedent.functor].value
        else:
            ra_set = WrappedRelationalAlgebraFrozenSet.dum()
    add_fun(pred_symb, ra_set.unwrap())
    if isinstance(expr, Union):
        check_probabilities(
            pred_symb, ra_set, unique=check_qbased_pfact_tuple_unicity
        )


def build_probabilistic_program(
    det_edb,
    pfact_db,
    pchoice_edb,
    prob_idb,
    check_qbased_pfact_tuple_unicity=False,
    builtins=None,
):
    """The program of the probabilistic stratum, in which the *builtins*,
    the functions the engine knows by name, are symbols, as they are in
    the engine's, for the queries to use them."""
    cpl = CPLogicProgram()
    for symbol, function in (builtins or {}).items():
        cpl.symbol_table[symbol] = function
    db_to_add_fun = [
        (det_edb, cpl.add_extensional_predicate_from_tuples),
        # checked when added to the engine's program, not at each query
        (pfact_db, partial(
            cpl.add_probabilistic_facts_from_tuples, check=False
        )),
        (pchoice_edb, partial(
            cpl.add_probabilistic_choice_from_tuples, check=False
        )),
    ]
    for database, add_fun in db_to_add_fun:
        for pred_symb, expr in database.items():
            _add_to_probabilistic_program(
                add_fun,
                pred_symb,
                expr,
                det_edb,
                check_qbased_pfact_tuple_unicity,
            )
    # remove query-based probabilistic facts that have already been processed
    # and transformed into probabilistic tables based on the deterministic
    # solution of their probability and antecedent
    prob_idb = _discard_query_based_probpredicates(prob_idb)
    cpl.walk(prob_idb)
    return cpl, prob_idb


class FloatArithmeticSimplifier(PatternWalker):
    @add_match(
        FunctionApplication(
            Constant[typing.Any](operator.mul),
            (Constant[float](1.0), Expression[typing.Any]))
        )
    def simplify_mul_left(self, expression):
        return self.walk(expression.args[1])

    @add_match(
        FunctionApplication(
            Constant[typing.Any](operator.mul),
            (Expression[typing.Any], Constant[float](1.0))
        )
    )
    def simplify_mul_right(self, expression):
        return self.walk(expression.args[0])


class KeepRelationsToMaterialise(PatternWalker):
    """Leave relations to materialise as they are: their expressions
    are optimised when they are built, and computed as sets."""

    @add_match(Materialise)
    def relation_to_materialise(self, expression):
        return expression


class RAQueryOptimiser(
    KeepRelationsToMaterialise,
    EliminateTrivialProjections,
    PushInSelections,
    RenameOptimizations,
    SimplifyExtendedProjectionsWithConstants,
    FloatArithmeticSimplifier,
    PushUnnamedSelectionsUp,
    WalkExpressionsOnceMixin,
    ExpressionWalker,
):
    pass


class PushSumsThroughJoins(ExpressionWalker):
    """
    Push the projections of a provenance query through its joins, once
    they are ordered (:class:`RAQueryGOOOptimiser`): sum out, on each side
    of a join, the columns of that side the projection drops.

    Of the provenance sets of the probabilities of a safe plan of choices
    and facts, a projection sums the probabilities of the tuples it
    merges, and a join multiplies those of the tuples it pairs; the sum
    distributes over the product, so that, A the columns of L that R has
    not, X those projected on,

        π_X(L ⋈ R) = π_X(π_{(X ∪ R) ∩ L}(L) ⋈ π_{(X ∪ L) ∩ R}(R))

    gives each tuple of the result the same probability, and pairs the
    tuples of the two sides once summed over A rather than before. Only a
    plain :class:`NaturalJoin` is a product: not the
    :class:`~..relational_algebra_provenance.NaturalJoinInverse`, which
    divides.
    """

    @add_match(
        Projection(NaturalJoin, ...),
        lambda expression: type(expression.relation) is NaturalJoin,
    )
    def push_sum_through_join(self, expression):
        pushed = _push_projection_through_join(expression)
        join = pushed.relation
        left = self.walk(join.relation_left)
        right = self.walk(join.relation_right)
        if (
            pushed is expression
            and left is join.relation_left
            and right is join.relation_right
        ):
            return expression
        return Projection(NaturalJoin(left, right), expression.attributes)


class AddNeededProjections(PatternWalker):
    def __init__(self, needed_projections):
        self.needed_projections = needed_projections

    @add_match(ProvenanceAlgebraSet)
    def add_projection(self, expression):
        if self.needed_projections:
            projections = (
                self.needed_projections +
                (FunctionApplicationListMember(
                    expression.provenance_column,
                    expression.provenance_column
                ),)
            )
            expression = ProvenanceAlgebraSet(
                ExtendedProjection(
                    expression.relation,
                    projections
                ),
                expression.provenance_column
            )
        return expression


class FilterZeroProbability(ExpressionWalker):
    @add_match(ProvenanceAlgebraSet)
    def add_zero_filter(self, expression):
        return ProvenanceAlgebraSet(
            Selection(
                expression.relation,
                GT(expression.provenance_column, ZERO)
            ),
            expression.provenance_column
        )


def generate_provenance_query_solver(
    symbol_table, run_relational_algebra_solver,
    needed_projections=None,
    solver_class=ProbSemiringToRelationalAlgebraSolver,
):
    """
    Generate a walker that solves a RAP query.

    Parameters
    ----------
    symbol_table : Mapping
        Mapping from symbols to probabilistic or deterministic sets to
        solve the query.
    run_relational_algebra_solver : bool
        if `true` the walker will return a ProvenanceAlgebraSet containing
        a NamedAlgebraSet as `relation` attribute. If `false` the walker will
        produce a relational algebra expression as `relation` attribute.
    solver_class: PatternWalker
        class to translate a provenance RA sets program into a RA program.
        Default is `ProbSemiringToRelationalAlgebraSolver`.
    """

    if needed_projections is None:
        needed_projections = tuple()

    class LogExpression(PatternWalker):
        def __init__(self, logger, message, level):
            self.logger = logger
            self.message = message
            self.level = level

        @add_match(...)
        def log_exp(self, expression):
            LOG.log(self.level, self.message, expression)
            return expression

    steps = [
        RAQueryGOOOptimiser(symbol_table=symbol_table),
        PushSumsThroughJoins(),
        RAQueryOptimiser(),
    ]
    if run_relational_algebra_solver and config.getboolean(
        "PROBABILISTIC_SOLVER", "contractions"
    ):
        steps.append(SolveAsContractions(symbol_table))
    steps += [
        solver_class(symbol_table=symbol_table),
        LogExpression(LOG, "About to optimise RA query %s", logging.INFO),
        AddNeededProjections(needed_projections),
        FilterZeroProbability(),
        RAQueryOptimiser(),
        LogExpression(LOG, "Optimised RA query %s", logging.INFO)
    ]

    if run_relational_algebra_solver:
        steps.append(RelationalAlgebraSolver())

    query_compiler = ChainedWalker(*steps)
    return query_compiler


def compute_projections_needed_to_reintroduce_head_terms(
    ra_query: RelationalAlgebraOperation,
    flat_query: Implication,
    unified_query: Implication,
) -> Tuple[FunctionApplicationListMember, ...]:
    """
    Produce the extended projection list for the terms that have been
    removed through unification of the query.

    There are two such cases:

    1. A head variable was repeated, such as in `ans(y, y)` and the extensional
    plan computes all possible values for `y` but will output only one column.
    This function makes sure that a second column for `y` is outputted, and that
    the resulting solution set will be a binary relation, as required.

    2. The query's head contains a constant, such as in `ans(2, y)`, in which
    case a constant column is added to the solution set.

    """
    proj_list = list()
    needed = False
    for old, new in zip(
        flat_query.consequent.args, unified_query.consequent.args
    ):
        dst_column = str2columnstr_constant(old.name)
        fun_exp = dst_column
        if new != old:
            if isinstance(new, Symbol):
                fun_exp = str2columnstr_constant(new.name)
            elif isinstance(new, Constant):
                fun_exp = new
            else:
                raise ValueError(
                    f"Unexpected argument {new}. "
                    "Expected symbol or constant"
                )
            needed = True
        member = FunctionApplicationListMember(fun_exp, dst_column)
        proj_list.append(member)
    if not needed:
        proj_list = []
    return tuple(proj_list)
