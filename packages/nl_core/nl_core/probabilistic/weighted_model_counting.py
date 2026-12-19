"""
    Implementation of the weighted model counting approach through knowledge
    compilation.
"""
import logging
import operator as op
from collections import Counter
from types import MappingProxyType
from typing import AbstractSet

import numpy as np
import pandas as pd

from nl_expr.config import config
from ..datalog.expression_processing import (
    UnifyExistentialVariableEqualities,
    extract_logic_atoms,
    extract_logic_predicates,
    flatten_query,
    recursive_components
)
from ..datalog.translate_to_named_ra import TranslateToNamedRA
from nl_expr.exceptions import NeuroLangException, UnsupportedSolverError
from nl_expr.expression_walker import (
    ExpressionWalker,
    PatternWalker,
    ReplaceExpressionWalker,
    add_match,
)
from nl_expr.expressions import (
    Constant,
    ExpressionBlock,
    FunctionApplication,
    Symbol,
    sure_is_not_pattern,
)
from nl_expr.logic import (
    FALSE,
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
    Union,
)
from nl_expr.logic.expression_processing import extract_logic_free_variables
from ..relational_algebra import (
    ColumnInt,
    ColumnStr,
    ExtendedProjection,
    FunctionApplicationListMember,
    NameColumns,
    NumberColumns,
    Projection,
    PushInSelections,
    RelationalAlgebraStringExpression,
    RenameOptimizations,
    int2columnint_constant,
    str2columnstr_constant
)
from ..relational_algebra.optimisers import (
    DegenerateNaturalJoinToProduct,
    GreedyJoinOrdering,
)
from ..relational_algebra_provenance import (
    ProvenanceAlgebraSet,
    RelationalAlgebraProvenanceExpressionSemringSolver
)
from nl_expr.utils.various import log_performance
from ..utils.relational_algebra_set import NamedRelationalAlgebraFrozenSet
from .expression_processing import lift_optimization_for_choice_predicates
from .transforms import add_existentials_except
from .probabilistic_ra_utils import (
    DeterministicFactSet,
    ProbabilisticChoiceSet,
    ProbabilisticFactSet,
    generate_probabilistic_symbol_table_for_query
)
from .query_resolution import lift_solve_marg_query as _solve_marg_query
from .stratification import reachable_code_from_query

# Reloaded on a backend switch, for the class of the backend's sets.
config.reload_on_backend_switch(__name__)

try:
    from pysdd import sdd
except ImportError:  # pysdd has no WebAssembly build, e.g. for Pyodide

    class _MissingPysdd:
        """Stand for pysdd, to tell what is missing when it is used."""

        def __getattr__(self, name):
            raise ImportError(
                "Weighted model counting needs pysdd, which is not "
                "installed: install it with `pip install pysdd`. Queries "
                "that lifted inference solves do not need it."
            )

    sdd = _MissingPysdd()

LOG = logging.getLogger(__name__)

ADD = Constant(op.add)
MUL = Constant(op.mul)
NEG = Constant(op.neg)


class SemiRingRAPToSDD(PatternWalker):
    def __init__(self, var_count, symbols_to_literals=None):
        self._init_manager(var_count)
        if symbols_to_literals is None:
            self.symbols_to_literals = dict()
        else:
            self.symbols_to_literals = symbols_to_literals
        self.literals_to_symbols = dict()

    def _init_manager(self, var_count):
        if isinstance(var_count, sdd.SddManager):
            self.manager = var_count.copy(list(var_count.vars))
        if isinstance(var_count, sdd.Vtree):
            self.manager = sdd.SddManager.from_vtree(var_count)
        else:
            self.manager = sdd.SddManager(var_count=var_count)

    @add_match(Symbol)
    def symbol(self, expression):
        if expression not in self.symbols_to_literals:
            var_num = len(self.symbols_to_literals) + 1
            self.symbols_to_literals[expression] = var_num
            self.literals_to_symbols[var_num] = expression

        lit = self.symbols_to_literals[expression]
        sdd_literal = self.manager.literal(lit)
        return sdd_literal

    @add_match(FunctionApplication(Constant(op.mul), ...))
    def mul(self, expression):
        args = list(expression.args)
        exp = self.manager.true()
        while len(args) > 0:
            arg = args.pop()
            if (
                isinstance(arg, FunctionApplication) and
                arg.functor == MUL
            ):
                args += arg.args
            else:
                arg = self.walk(arg)
                exp = exp & arg
        return exp

    @add_match(FunctionApplication(Constant(op.add), ...))
    def add(self, expression):
        args = self.walk(expression.args)
        args = list(expression.args)
        exp = self.manager.false()
        while len(args) > 0:
            arg = args.pop()
            if (
                isinstance(arg, FunctionApplication) and
                arg.functor == ADD
            ):
                args += arg.args
            else:
                arg = self.walk(arg)
                exp = exp | arg
        return exp

    @add_match(FunctionApplication(Constant(op.neg), ...))
    def neg(self, expression):
        arg = self.walk(expression.args[0])
        return ~arg

    @add_match(FunctionApplication(Constant(op.eq), ...))
    def eq(self, expression):
        args = self.walk(expression.args)
        return args[0].equiv(args[1])

    @add_match(FunctionApplication(Constant(op.or_), ...))
    def or_(self, expression):
        args = self.walk(expression.args)
        ret = args[0].condition(args[1])
        return ret

    @add_match(ExpressionBlock)
    def expression_block(self, expression):
        res = tuple(
            exp
            for exp in self.walk(expression.expressions)
        )
        for s in res:
            s.ref()
        return res


class EliminateSuperfluousProjectionMixin(PatternWalker):
    @add_match(
        Projection,
        lambda exp: (
            isinstance(
                exp.relation,
                (
                    DeterministicFactSet,
                    ProbabilisticFactSet,
                    ProbabilisticChoiceSet
                )
            )
            and all(att.type is ColumnInt for att in exp.attributes)
        )
    )
    def eliminate_superfluous_projection(self, expression):
        relation = self.walk(expression.relation)
        return relation


class DeterministicFactSetTranslation(PatternWalker):
    @add_match(
        DeterministicFactSet(Constant),
        lambda e: e.relation.value.is_empty()
    )
    def deterministic_fact_set_constant(self, deterministic_set):
        return ProvenanceAlgebraSet(
            deterministic_set.relation,
            int2columnint_constant(0)
        )


class WMCSemiRingSolver(
    EliminateSuperfluousProjectionMixin,
    DeterministicFactSetTranslation,
    RelationalAlgebraProvenanceExpressionSemringSolver,
):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.translated_probfact_sets = dict()
        self.tagged_sets = []

    def _semiring_mul(self, left, right):
        return FunctionApplication(Constant(self._internal_mul), (left, right))

    @staticmethod
    def _internal_mul(left, right):
        r = left * right
        return r

    @add_match(DeterministicFactSet(Symbol))
    def deterministic_fact_set(self, deterministic_set):
        relation_symbol = deterministic_set.relation
        if relation_symbol in self.translated_probfact_sets:
            return self.translated_probfact_sets[relation_symbol]

        with log_performance(
            LOG, f"Build deterministic fact set {relation_symbol}"
        ):
            relation = self.walk(relation_symbol)
            df = relation.value.as_pandas_dataframe()
            tags = [Symbol.fresh() for _ in range(len(df))]
            probs = [1.0 for _ in range(len(df))]
            tag_set = list(zip(tags, probs))
            prob_column = Symbol.fresh().name
            return self._build_tag_and_prov_sets(
                relation, relation_symbol, df, prob_column, tag_set, tags
            )

    @add_match(ProbabilisticFactSet(Symbol, Constant))
    def probabilistic_fact_set(self, prob_fact_set):
        relation_symbol = prob_fact_set.relation
        prob_column = prob_fact_set.probability_column.value
        if relation_symbol in self.translated_probfact_sets:
            return self.translated_probfact_sets[relation_symbol]

        with log_performance(
            LOG, f"Build probabilistic fact set {relation_symbol}"
        ):
            relation = self.walk(relation_symbol)
            df = relation.value.as_pandas_dataframe()
            tags = [Symbol.fresh() for _ in range(len(df))]
            probs = df[prob_column]
            tag_set = list(zip(tags, probs))
            return self._build_tag_and_prov_sets(
                relation, relation_symbol, df, prob_column, tag_set, tags
            )

    @add_match(ProbabilisticChoiceSet(Symbol, Constant))
    def probabilistic_choice_set(self, prob_choice_set):
        relation_symbol = prob_choice_set.relation
        prob_column = prob_choice_set.probability_column.value
        if relation_symbol in self.translated_probfact_sets:
            return self.translated_probfact_sets[relation_symbol]

        with log_performance(
            LOG, f"Build Probabilistic choice set {relation_symbol}"
        ):
            relation = self.walk(relation_symbol)
            df = relation.value.as_pandas_dataframe()
            previous = tuple()
            previous_probability = 0
            prov_column = []
            tag_set = []
            with sure_is_not_pattern():
                for probability in df[prob_column]:
                    adjusted_probability = (
                        probability / (1 - previous_probability)
                    )
                    previous_probability += probability
                    previous = self._generate_tag_choice_expression(
                        previous, adjusted_probability, prov_column, tag_set
                    )

            return self._build_tag_and_prov_sets(
                relation,
                relation_symbol,
                df,
                prob_column,
                tag_set,
                prov_column,
            )

    def _build_tag_and_prov_sets(
        self, relation, relation_symbol, df, prob_column, tag_set, prov_column
    ):
        tag_set = self._build_relation_constant(
            NamedRelationalAlgebraFrozenSet(("id", "prob"), tag_set)
        )
        self.tagged_sets.append(tag_set)
        tagged_df = df.copy()
        new_columns = tuple(f"col_{c}" for c in relation.value.columns)
        if prob_column not in df.columns:
            new_columns = new_columns + (f"col_{prob_column}",)
        tagged_df[prob_column] = prov_column
        tagged_ras_set = NamedRelationalAlgebraFrozenSet(
            new_columns, tagged_df
        )
        prov_set = ProvenanceAlgebraSet(
            Constant[AbstractSet](tagged_ras_set),
            str2columnstr_constant(f"col_{prob_column}")
        )
        self.translated_probfact_sets[relation_symbol] = prov_set
        return prov_set

    def _generate_tag_choice_expression(
        self, previous, adjusted_probability, prov_column, tag_set
    ):
        symbol = Symbol.fresh()
        neg_symbol = FunctionApplication(
            NEG, (symbol,), validate_arguments=False
        )
        if len(previous) == 0:
            tag_expression = symbol
            previous = (neg_symbol,)
        else:
            args = (symbol,) + previous
            tag_expression = FunctionApplication(
                MUL, args, validate_arguments=False
            )
        previous = (neg_symbol,) + previous
        prov_column.append(tag_expression)
        tag_set.append((symbol, adjusted_probability))
        return previous

    @add_match(ProbabilisticFactSet)
    def probabilistic_fact_set_invalid(self, prob_fact_set):
        raise NotImplementedError()


class SDDWMCSemiRingSolver(
    EliminateSuperfluousProjectionMixin,
    RenameOptimizations,
    DeterministicFactSetTranslation,
    RelationalAlgebraProvenanceExpressionSemringSolver,
):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.translated_probfact_sets = dict()
        self.tagged_sets = []
        self.var_count = 0
        symbols_seen = set()
        for v in self.symbol_table.values():
            if not isinstance(
                v,
                (
                    DeterministicFactSet,
                    ProbabilisticFactSet,
                    ProbabilisticChoiceSet
                )
            ):
                continue
            symbol = v.relation
            if symbol in symbols_seen:
                continue
            n = len(self.symbol_table[symbol].value)
            self.var_count += n
            symbols_seen.add(symbol)
        self.manager = sdd.SddManager(
            var_count=self.var_count,
            auto_gc_and_minimize=False
        )
        self.symbols_to_literals = dict()
        self.literals_to_symbos = dict()
        self.var_count = self.manager.var_count()
        self.positive_weights = []
        self._current_var = 1

    @add_match(Constant[AbstractSet], lambda e: e.value.is_dee())
    def dee(self, relation):
        """The relation of a conjunction without positive formulas, as
        that of ``~R(1)``: its tuple is true in every world."""
        column = Symbol.fresh().name
        return ProvenanceAlgebraSet(
            Constant[AbstractSet](NamedRelationalAlgebraFrozenSet(
                (column,), [(self.manager.true(),)]
            )),
            str2columnstr_constant(column)
        )

    def wmc_weights(self):
        if len(self.positive_weights) != self.var_count:
            raise NeuroLangException("Not all SDD variables have been used")
        pos_weights = np.array(self.positive_weights)
        return np.r_[
            1 - pos_weights[::-1],
            pos_weights
        ]

    def get_new_bernoulli_variable(self, probability):
        literal = self.manager.literal(self._current_var)
        self._current_var += 1
        self.positive_weights.append(probability)
        return literal

    def _semiring_agg_sum(self, args):
        return FunctionApplication(
            Constant(self._internal_sum),
            args,
            validate_arguments=False,
            verify_type=False,
        )

    def _internal_sum(self, x):
        sum_ = self.manager.false()
        for el in x:
            el.ref()
            sum_ = sum_ | el
            el.deref()
        sum_.ref()
        return sum_

    def _semiring_mul(self, left, right):
        return FunctionApplication(
            Constant(self._internal_mul),
            (left, right)
        )

    @staticmethod
    def _internal_mul(left, right):
        left.ref()
        right.ref()
        r = left & right
        r.ref()
        left.deref()
        right.deref()

        return r

    def _semiring_monus(self, left, right):
        return FunctionApplication(
            Constant(self._internal_monus),
            (left, right)
        )

    @staticmethod
    def _internal_monus(left, right):
        """Formula of `left` and not `right`, `right` being 0 when the
        tuple is absent from the subtracted relation."""
        if not isinstance(right, sdd.SddNode):
            return left
        left.ref()
        right.ref()
        r = left & ~right
        r.ref()
        left.deref()
        right.deref()

        return r

    @add_match(DeterministicFactSet(Symbol))
    def deterministic_fact_set(self, deterministic_set):
        relation_symbol = deterministic_set.relation
        if relation_symbol in self.translated_probfact_sets:
            return self.translated_probfact_sets[relation_symbol]

        relation = self.walk(relation_symbol)
        rap_column = Symbol.fresh().name

        new_columns = tuple(
            str2columnstr_constant(str(i))
            for i in relation.value.columns
        )

        relation = NameColumns(relation, new_columns)

        rap_column = str2columnstr_constant(Symbol.fresh().name)
        projection_list = tuple(
            FunctionApplicationListMember(
                Constant[RelationalAlgebraStringExpression](
                    RelationalAlgebraStringExpression(c.value),
                    verify_type=False
                ),
                c
            )
            for c in new_columns
        )
        deterministic_tag_function = FunctionApplication(
            Constant(lambda: self.get_new_bernoulli_variable(1.)),
            tuple()
        )

        new_relation = NumberColumns(
            ExtendedProjection(
                relation,
                projection_list + (
                    FunctionApplicationListMember(
                        deterministic_tag_function,
                        rap_column
                    ),
                )
            ),
            (rap_column,) + new_columns
        )

        tagged_relation = self.walk(new_relation)
        self.tagged_sets.append(tagged_relation)

        prov_set = ProvenanceAlgebraSet(
            tagged_relation, int2columnint_constant(0)
        )

        self.translated_probfact_sets[relation_symbol] = prov_set
        return prov_set

    @add_match(ProbabilisticFactSet(Symbol, Constant))
    def probabilistic_fact_set(self, prob_fact_set):
        relation_symbol = prob_fact_set.relation
        if relation_symbol in self.translated_probfact_sets:
            return self.translated_probfact_sets[relation_symbol]

        with log_performance(
            LOG, f"Build probabilistic fact set {relation_symbol}"
        ):
            relation = self.walk(relation_symbol)
            named_columns = tuple(
                str2columnstr_constant(f'col_{i}')
                for i in relation.value.columns
            )
            new_columns = tuple(
                c for i, c in enumerate(named_columns)
                if i != prob_fact_set.probability_column.value
            )

            relation = NameColumns(
                relation, named_columns
            )

            rap_column = str2columnstr_constant(Symbol.fresh().name)
            projection_list = [
                FunctionApplicationListMember(
                    Constant[RelationalAlgebraStringExpression](
                        RelationalAlgebraStringExpression(c.value),
                        verify_type=False
                    ),
                    c
                )
                for c in new_columns
            ]
            probfact_tag_function = FunctionApplication(
                Constant(self.get_new_bernoulli_variable),
                (named_columns[prob_fact_set.probability_column.value],)
            )

            tagged_relation = self.walk(
                NumberColumns(
                    ExtendedProjection(
                        relation,
                        projection_list + [
                            FunctionApplicationListMember(
                                probfact_tag_function,
                                rap_column
                            )
                        ]
                    ),
                    (rap_column,) + new_columns
                )
            )
            self.tagged_sets.append(tagged_relation)

            prov_set = ProvenanceAlgebraSet(
                tagged_relation, int2columnint_constant(0)
            )

            self.translated_probfact_sets[relation_symbol] = prov_set
        return prov_set

    @add_match(ProbabilisticChoiceSet(Symbol, Constant))
    def probabilistic_choice_set(self, prob_fact_set):
        relation_symbol = prob_fact_set.relation
        prob_column = prob_fact_set.probability_column.value
        if relation_symbol in self.translated_probfact_sets:
            return self.translated_probfact_sets[relation_symbol]

        with log_performance(
            LOG, f"Build Probabilistic choice set {relation_symbol}"
        ):
            relation = self.walk(relation_symbol)
            df = relation.value.as_pandas_dataframe()
            previous_probability = 0
            previous_expression = self.manager.true()
            tag_expressions = []
            for probability in df[prob_column]:
                adjusted_probability = probability / (1 - previous_probability)
                previous_probability += probability
                previous_expression = self.generate_sdd_expression(
                    adjusted_probability, tag_expressions, previous_expression
                )

            tagged_df = df.copy()
            tagged_df[prob_column] = tag_expressions
            new_columns = tuple(f'col_{c}' for c in relation.value.columns)
            tagged_ras_set = NamedRelationalAlgebraFrozenSet(
                new_columns, tagged_df
            )
        # A choice is a single random variable: its other occurrences use
        # the same Boolean variables.
        prov_set = ProvenanceAlgebraSet(
            NumberColumns(
                Constant[AbstractSet](tagged_ras_set, verify_type=False),
                tuple(str2columnstr_constant(c) for c in new_columns)
            ),
            int2columnint_constant(prob_column)
        )
        self.translated_probfact_sets[relation_symbol] = prov_set
        return prov_set

    def generate_sdd_expression(
        self, adjusted_probability, tag_expressions, previous_expression
    ):
        bv = self.get_new_bernoulli_variable(adjusted_probability)
        previous_expression.ref()
        exp = bv & previous_expression
        exp.ref()
        previous_expression &= ~bv
        previous_expression.ref()
        tag_expressions.append(exp)
        return previous_expression

    @add_match(ProbabilisticFactSet)
    def probabilistic_fact_set_invalid(self, prob_fact_set):
        raise NotImplementedError()


def generate_weights(symbol_probs, literals_to_symbols, extras=0):
    ixs = pd.Series(literals_to_symbols)
    probs = symbol_probs.loc[ixs, 'prob'].values
    nprobs = symbol_probs.loc[ixs, 'nprob'].values
    probs = np.r_[nprobs[::-1], [0] * extras, [1] * extras, probs]
    return probs


class RAQueryOptimiser(
    PushInSelections,
    ExpressionWalker
):
    pass


def _build_result_set(variables_to_project, tuples):
    """Provenance set of the *tuples*, whose last element is the
    provenance, with the columns *variables_to_project*."""
    cols = tuple(v.value for v in variables_to_project)
    prov_col = ColumnStr(Symbol.fresh().name)
    cols += (prov_col,)
    return ProvenanceAlgebraSet(
        Constant[AbstractSet](NamedRelationalAlgebraFrozenSet(
            iterable=tuples, columns=cols)
        ),
        str2columnstr_constant(prov_col),
    )


def _build_empty_result_set(variables_to_project):
    return _build_result_set(variables_to_project, [])


def solve_succ_query_boolean_diagram(
    query_predicate, cpl_program, run_relational_algebra_solver=False
):
    """
    Obtain the solution of a SUCC query on a CP-Logic program.

    The SUCC query must take the form

        SUCC[ P(x) ]
    """
    flat_query, ra_query = _prepare_and_translate_query(
        query_predicate, cpl_program
    )

    if flat_query == FALSE:
        return ra_query

    with log_performance(LOG, "Run RAP query"):
        symbol_table = generate_probabilistic_symbol_table_for_query(
            cpl_program, flat_query
        )

        solver = WMCSemiRingSolver(symbol_table)
        prob_set_result = solver.walk(ra_query)

    with log_performance(LOG, "SDD Model count"):
        res, provenance_column = sdd_compilation_and_wmc(
            prob_set_result, solver
        )

    return ProvenanceAlgebraSet(
        Constant[AbstractSet](res),
        str2columnstr_constant(provenance_column)
    )


def sdd_compilation_and_wmc(prob_set_result, solver):
    sdd_compiler, sdd_program, prob_set_program = \
        sdd_compilation(prob_set_result)

    if len(prob_set_program._symbols) > 0:
        res, provenance_column = perform_wmc(
            solver, sdd_compiler, sdd_program,
            prob_set_program, prob_set_result
        )
    else:
        provenance_column = ColumnStr('prob')
        res = NamedRelationalAlgebraFrozenSet(
            columns=(str(provenance_column),)
        )

    return res, provenance_column


def solve_succ_query_sdd_direct(
    query_predicate, cpl_program,
    per_row_model=True, run_relational_algebra_solver=True
):
    """
    Obtain the solution of a SUCC query on a CP-Logic program.

    The SUCC query must take the form

        SUCC[ P(x) ]

    The recursive predicates the query depends on are solved by a least
    fixpoint of their lineage, see :class:`RecursiveStepProgram`.
    """
    program, steps, delta_steps, flat_steps = cpl_program, {}, {}, []
    deltas = {}
    recursive = recursive_predicates(query_predicate, cpl_program)
    if recursive:
        program = RecursiveStepProgram(cpl_program, recursive)
        deltas = program.deltas
        for relations, step_symbols in (
            (steps, program.steps), (delta_steps, program.delta_steps)
        ):
            for predicate, step_query in program.step_queries(
                step_symbols
            ).items():
                flat_step, ra_step = _prepare_and_translate_query(
                    step_query, program
                )
                flat_steps.append(flat_step)
                relations[predicate] = (
                    ra_step, prepare_initial_query(step_query)[1]
                )
    flat_query, ra_query = _prepare_and_translate_query(
        query_predicate, program
    )

    if flat_query == FALSE:
        return ra_query

    with log_performance(LOG, "Run RAP query"):
        symbol_table = generate_probabilistic_symbol_table_for_query(
            cpl_program,
            Conjunction((flat_query, *flat_steps)) if flat_steps
            else flat_query
        )
        solver = SDDWMCSemiRingSolver(symbol_table)
        solve_least_fixpoint(solver, steps, delta_steps, deltas)
        prob_set_result = solver.walk(ra_query)

    df = prob_set_result.relation.value.as_pandas_dataframe()
    if per_row_model:
        probabilities = sdd_solver_per_individual_row(
            solver, df[prob_set_result.provenance_column.value]
        )
    else:
        probabilities = sdd_solver_global_model(
            solver, df[prob_set_result.provenance_column.value]
        )

    df[prob_set_result.provenance_column.value] = probabilities

    new_ras = type(prob_set_result.relation.value)(
        prob_set_result.relation.value.columns,
        df
    )

    return ProvenanceAlgebraSet(
        Constant[AbstractSet](new_ras),
        prob_set_result.provenance_column
    )


def recursive_predicates(query_predicate, program):
    """
    The recursive predicates the query depends on.

    Raises
    ------
    UnsupportedSolverError
        When the head of a rule of a recursive predicate has a function
        application or an aggregation, which generates new tuples for ever,
        or when such a rule negates a recursive predicate, whose lineage
        is then not monotone in the iteration of the recursive predicates
        together.
    """
    conjunctive_query, _ = prepare_initial_query(query_predicate)
    rules = reachable_code_from_query(
        Implication(
            FunctionApplication(Symbol.fresh(), ()), conjunctive_query
        ),
        program
    ).formulas
    recursive = set().union(*recursive_components(rules))
    for rule in rules:
        if rule.consequent.functor in recursive and (
            any(
                not isinstance(arg, (Symbol, Constant))
                for arg in rule.consequent.args
            ) or any(
                isinstance(predicate, Negation) and recursive & {
                    atom.functor for atom in extract_logic_atoms(predicate)
                }
                for predicate in extract_logic_predicates(rule.antecedent)
            )
        ):
            raise UnsupportedSolverError(
                "A function application or an aggregation in the head, or a "
                "negation of a recursive predicate, in a recursive rule is "
                "not supported."
            )
    return recursive


class RecursiveStepProgram:
    """
    View of a program in which the rules of the *recursive* predicates
    define fresh *step* predicates: flattening a step atom applies the
    rules of its predicate once, and leaves in their bodies the atoms of
    the recursive predicates, which have no rules in the view.

    The *delta* step of a predicate has the rules of its predicate with one
    atom of a recursive predicate replaced by an atom of the *delta* symbol
    of that predicate, standing for the tuples that changed in the last
    round, one rule for each such atom.
    """

    def __init__(self, program, recursive):
        self.program = program
        idb = program.intensional_database()
        self.steps = {predicate: Symbol.fresh() for predicate in recursive}
        self.deltas = {predicate: Symbol.fresh() for predicate in recursive}
        delta_rules = {
            predicate: tuple(
                variant for rule in idb[predicate].formulas
                for variant in self._delta_variants(rule)
            )
            for predicate in recursive
        }
        self.delta_steps = {
            predicate: Symbol.fresh()
            for predicate, rules in delta_rules.items() if rules
        }
        self._idb = MappingProxyType({
            **{
                predicate: predicate_rules
                for predicate, predicate_rules in idb.items()
                if predicate not in recursive
            },
            **{
                step: self._step_rules(step, idb[predicate].formulas)
                for predicate, step in self.steps.items()
            },
            **{
                step: self._step_rules(step, delta_rules[predicate])
                for predicate, step in self.delta_steps.items()
            }
        })

    def _delta_variants(self, rule):
        for atom in extract_logic_atoms(rule.antecedent):
            if atom.functor in self.deltas:
                yield Implication(
                    rule.consequent,
                    ReplaceExpressionWalker({
                        atom: FunctionApplication(
                            self.deltas[atom.functor], atom.args
                        )
                    }).walk(rule.antecedent)
                )

    @staticmethod
    def _step_rules(step, rules):
        return Union(tuple(
            Implication(
                FunctionApplication(step, rule.consequent.args),
                rule.antecedent
            )
            for rule in rules
        ))

    def intensional_database(self):
        return self._idb

    def __getattr__(self, name):
        return getattr(self.program, name)

    def step_queries(self, steps):
        """The query of each predicate on its step predicate in *steps*."""
        queries = {}
        for predicate, step in steps.items():
            arguments = tuple(
                Symbol.fresh()
                for _ in self._idb[step].formulas[0].consequent.args
            )
            queries[predicate] = Implication(
                FunctionApplication(predicate, arguments),
                FunctionApplication(step, arguments)
            )
        return queries


def solve_least_fixpoint(solver, steps, delta_steps, deltas):
    """
    Least fixpoint of the lineage of the recursive predicates, by
    semi-naive evaluation.

    The relational algebra queries *steps* of the recursive predicates are
    solved by *solver* on empty relations. Then, until no lineage changes,
    the *delta_steps* are solved on the relations of the last round, and
    on the tuples whose lineage changed in the last round, in the symbols
    *deltas*; the lineage of each tuple is the disjunction of its lineage
    and those derived. A tuple derived without a changed tuple was
    derived before. The lineages are SDD nodes, which are canonical in the
    manager of the solver: they are equal when the nodes are. A node is
    referenced while it is the lineage of a tuple, and dereferenced when it
    is replaced.

    The relations of the fixpoint are left in the symbol table of the
    solver, with numbered columns as those of the other relations.

    Parameters
    ----------
    solver : SDDWMCSemiRingSolver
        Solver whose symbol table the relations are set in.
    steps : dict
        For each recursive predicate, the relational algebra query of one
        application of its rules and the columns of its result.
    delta_steps : dict
        The same, for the application of its rules to the changed tuples,
        of the predicates whose rules have recursive atoms.
    deltas : dict
        For each recursive predicate, the symbol of its changed tuples.
    """
    def solve_tuples(ra_query, columns):
        result = solver.walk(ra_query)
        df = result.relation.value.as_pandas_dataframe()
        return zip(
            df[[column.value for column in columns]].itertuples(
                index=False, name=None
            ),
            df[result.provenance_column.value]
        )

    def relation(lineages, columns):
        return solver.walk(NumberColumns(
            _build_result_set(
                columns, [key + (node,) for key, node in lineages.items()]
            ),
            columns
        ))

    lineages = {predicate: {} for predicate in steps}
    solver.symbol_table.update({
        predicate: relation({}, columns)
        for predicate, (_, columns) in steps.items()
    })
    for predicate, (ra_query, columns) in steps.items():
        for key, node in solve_tuples(ra_query, columns):
            node.ref()
            lineages[predicate][key] = node
    changed = {
        predicate: dict(tuples) for predicate, tuples in lineages.items()
    }
    while any(changed.values()):
        solver.symbol_table.update({
            **{
                predicate: relation(lineages[predicate], columns)
                for predicate, (_, columns) in steps.items()
            },
            **{
                deltas[predicate]: relation(changed[predicate], columns)
                for predicate, (_, columns) in steps.items()
            }
        })
        changed = {predicate: {} for predicate in steps}
        for predicate, (ra_query, columns) in delta_steps.items():
            for key, node in solve_tuples(ra_query, columns):
                old = lineages[predicate].get(key)
                lineage = node if old is None else old | node
                if old is not None and lineage == old:
                    continue
                lineage.ref()
                if old is not None:
                    old.deref()
                lineages[predicate][key] = changed[predicate][key] = lineage
    solver.symbol_table.update({
        predicate: relation(lineages[predicate], columns)
        for predicate, (_, columns) in steps.items()
    })


def _prepare_and_translate_query(query_predicate, cpl_program):
    with log_performance(LOG, 'Preparing query'):
        conjunctive_query, variables_to_project = prepare_initial_query(
            query_predicate
        )

        flat_query = flatten_query(conjunctive_query, cpl_program)
        if len(cpl_program.pchoice_pred_symbs) > 0:
            flat_query = lift_optimization_for_choice_predicates(
                flat_query, cpl_program
            )

        if flat_query == FALSE:
            ra_query = _build_empty_result_set(variables_to_project)
        else:
            flat_query = _project_disjuncts(flat_query, variables_to_project)
            with log_performance(LOG, "Translation and lifted optimisation"):
                ra_query = TranslateToNamedRA().walk(flat_query)
                ra_query = Projection(ra_query, variables_to_project)
                class WMCOptimiser(
                    DegenerateNaturalJoinToProduct,
                    GreedyJoinOrdering,
                    ExpressionWalker,
                ):
                    pass
                ra_query = WMCOptimiser().walk(ra_query)
                ra_query = RAQueryOptimiser().walk(ra_query)
    return flat_query, ra_query


def _project_disjuncts(flat_query, variables_to_project):
    """
    Quantify existentially, in each disjunct of each disjunction of
    *flat_query*, the variables it alone has, so that the relations of
    the union of the disjuncts have the same columns: a rule of the query
    may have a variable that its head does not have, such as ``s2`` in
    ``a(t, s) :- m(s, 'x'), m(s2, t), c(s)``. The variables projected by
    the query, and those of the other conjuncts, are kept. The projection
    of a variable is the disjunction over its values, as the final
    projection of the query computes.
    """
    return _project_disjunction(flat_query, {
        Symbol(column.value) for column in variables_to_project
    })


def _project_disjunction(formula, kept):
    """
    *formula* with each disjunction, at any depth of its conjunctions,
    disjunctions, negations and existentials, having each disjunct
    quantified on its free variables but those *kept*, and the equalities
    between the variables quantified unified: the equalities that the rewriting of the choices leaves
    between the choice atoms of a rule would be translated to a
    projection overwriting a column of the joined atoms, which a
    provenance set does not allow.
    """
    if isinstance(formula, Conjunction):
        formulas = formula.formulas
        occurrences = Counter(
            variable for conjunct in formulas
            for variable in extract_logic_free_variables(conjunct)
        )
        shared = kept.union(
            variable for variable, count in occurrences.items() if count > 1
        )
        return Conjunction(tuple(
            _project_disjunction(conjunct, shared) for conjunct in formulas
        ))
    if isinstance(formula, Disjunction):
        return Disjunction(tuple(
            UnifyExistentialVariableEqualities().walk(
                add_existentials_except(
                    _project_disjunction(disjunct, kept), kept
                )
            )
            for disjunct in formula.formulas
        ))
    if isinstance(formula, Negation):
        return Negation(_project_disjunction(
            formula.formula,
            kept.union(extract_logic_free_variables(formula))
        ))
    if isinstance(formula, ExistentialPredicate):
        body = _project_disjunction(formula.body, kept - {formula.head})
        if formula.head not in extract_logic_free_variables(body):
            return body
        return ExistentialPredicate(formula.head, body)
    return formula


def sdd_solver_global_model(solver, set_probabilities):
    with log_performance(LOG, "Build global SAT problem"):
        rows, exclusive_clause, initial_var_count = \
            build_global_sdd_model_rows(
                solver,
                set_probabilities
            )

        while len(rows) > 1:
            new_rows = []
            node_sizes = 0
            nodes_processed = 0
            solver.manager.minimize()
            for i in range(0, len(rows) - 1, 2):
                node_sizes += rows[i].size() + rows[i + 1].size()
                nodes_processed += 2
                new_rows.append(rows[i].conjoin(rows[i + 1]))
                rows[i].deref()
                rows[i + 1].deref()
                new_rows[-1].ref()
            new_rows += rows[i + 2:]
            rows = new_rows
        model = rows[0].conjoin(exclusive_clause)
    with log_performance(LOG, "Minimize manager"):
        model.ref()
        solver.manager.minimize()

    with log_performance(LOG, "Model count"):
        probabilities = model_count_and_per_row_probability(
            model, solver, initial_var_count, set_probabilities.shape[0]
        )
    return probabilities


def sdd_solver_per_individual_row(solver, set_probabilities):
    probabilities = np.empty(set_probabilities.shape[0])
    new_rows = []
    with log_performance(LOG, "Minimize manager"):
        new_rows = set_probabilities
        solver.manager.minimize()
    with log_performance(LOG, "Model Count"):
        weights = solver.wmc_weights()
        for i, row in enumerate(new_rows):
            tt = [row]
            nm = solver.manager.copy(tt)
            tt[0].ref()
            nm.minimize()
            wmc = row.wmc(log_mode=False)
            wmc.set_literal_weights_from_array(weights)
            probabilities[i] = wmc.propagate()
    return probabilities


def prepare_initial_query(query_predicate):
    if isinstance(query_predicate, Implication):
        conjunctive_query = query_predicate.antecedent
        variables_to_project = tuple(
            str2columnstr_constant(s.name)
            for s in query_predicate.consequent.args
            if isinstance(s, Symbol)
        )
    else:
        conjunctive_query = query_predicate
        variables_to_project = tuple(
            str2columnstr_constant(s.name)
            for s in query_predicate._symbols
            if s not in (
                p.functor for p in
                extract_logic_predicates(query_predicate)
            )
        )
    return conjunctive_query, variables_to_project


def model_count_and_per_row_probability(model, solver, initial_var_count, n):
    probabilities = np.empty(n)
    wmc = model.wmc(log_mode=False)
    pos_weights = np.r_[
        solver.positive_weights,
    ]
    extra_ones = np.ones(solver.manager.var_count() - initial_var_count)
    weights = np.r_[
        extra_ones,
        1 - pos_weights[::-1],
        pos_weights,
        extra_ones
    ]
    wmc.set_literal_weights_from_array(weights)
    for i in range(len(probabilities)):
        lit = solver.manager.literal(
            initial_var_count + i + 1
        )
        probabilities[i] = wmc.literal_derivative(lit)

    return probabilities


def build_global_sdd_model_rows(solver, literal_probabilities):
    rows = []
    neg = solver.manager.true()
    exclusive_clause = solver.manager.false()
    initial_var_count = solver.manager.var_count()
    for sdd_ in literal_probabilities:
        solver.manager.add_var_after_last()
        new_literal = solver.manager.literal(solver.manager.var_count())
        clause = (new_literal).equiv(sdd_)
        sdd_.deref()
        clause.ref()
        rows.append(clause)
        exclusive_clause |= new_literal  # & exclusive_clause
        old_neg = neg
        neg = neg & ~new_literal
        neg.ref()
        old_neg.deref()
    exclusive_clause.ref()
    return rows, exclusive_clause, initial_var_count


def sdd_compilation(prob_set_result):
    result_symbols = (
        prob_set_result
        .relation
        .value
        .projection(prob_set_result.provenance_column.value)
    )
    if result_symbols.is_empty():
        result_symbols = tuple()
    else:
        result_symbols = tuple(
            result_symbols.
            as_pandas_dataframe()
            .iloc[:, 0]
        )

    prob_set_program = ExpressionBlock(result_symbols)
    if len(prob_set_program._symbols) > 0:
        sdd_compiler = SemiRingRAPToSDD(len(prob_set_program._symbols))
        sdd_program = sdd_compiler.walk(prob_set_program)
    else:
        sdd_compiler = None
        sdd_program = None
    return sdd_compiler, sdd_program, prob_set_program


def perform_wmc(
    solver, sdd_compiler, sdd_program,
    prob_set_program, prob_set_result
):
    ids_with_probs = generate_probability_table(solver)

    weights = generate_weights(
        ids_with_probs,
        sdd_compiler.literals_to_symbols
    )

    probs = dict()
    for i, sdd_exp in enumerate(sdd_program):
        wmc = sdd_exp.wmc(log_mode=False)
        wmc.set_literal_weights_from_array(weights)
        prob = wmc.propagate()
        probs[prob_set_program.expressions[i]] = prob

    provenance_column = 'prob'
    while str2columnstr_constant(provenance_column) in prob_set_result.columns():
        provenance_column += '_'
    provenance_column = ColumnStr(provenance_column)

    extended_projections = dict(
        [
            (c.value, RelationalAlgebraStringExpression(c.value))
            for c in prob_set_result.columns()
            if c != prob_set_result.provenance_column
        ] +
        [(
            provenance_column,
            lambda x: probs[x[prob_set_result.provenance_column.value]]
        )]
    )
    res = prob_set_result.relation.value.extended_projection(
        extended_projections
    )
    return res, provenance_column


def generate_probability_table(solver):
    ids_with_probs = []
    for ts in solver.tagged_sets:
        ts = ts.value.as_pandas_dataframe()
        if 'nprob' not in ts:
            ts = ts.eval('nprob = 1 - prob')
        ids_with_probs.append(ts)
    ids_with_probs = pd.concat(ids_with_probs, axis=0).set_index('id')
    return ids_with_probs


solve_succ_query = solve_succ_query_sdd_direct


def solve_marg_query(rule, cpl):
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
    return _solve_marg_query(rule, cpl, solve_succ_query)
