"""
    Implementation of the weighted model counting approach through knowledge
    compilation.
"""
import logging
import operator as op
from collections import Counter, defaultdict
from functools import lru_cache, reduce
from itertools import product
from typing import AbstractSet

import numpy as np
import pandas as pd

from nl_expr.config import config
from ..datalog.expression_processing import (
    HeadConstantToBodyEquality,
    HeadRepeatedVariableToBodyEquality,
    UnifyExistentialVariableEqualities,
    defining_rules,
    extract_logic_atoms,
    extract_logic_predicates,
    flatten_query,
    maybe_disjunct,
    reachable_code,
    recursive_components
)
from ..datalog.translate_to_named_ra import TranslateToNamedRA
from nl_expr.exceptions import NeuroLangException, UnsupportedSolverError
from nl_expr.expression_walker import (
    ExpressionWalker,
    PatternWalker,
    ReplaceExpressionWalker,
    WalkExpressionsOnceMixin,
    add_match,
)
from nl_expr.expressions import (
    Constant,
    Expression,
    ExpressionBlock,
    FunctionApplication,
    Symbol,
    sure_is_not_pattern,
)
from nl_expr.logic import (
    FALSE,
    TRUE,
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
from ..utils.relational_algebra_set import (
    NamedRelationalAlgebraFrozenSet,
    RelationalAlgebraFrozenSet
)
from ..datalog.chase import Chase
from .cplogic.grounding import DatalogWithNegation, cplogic_to_datalog
from .expression_processing import lift_optimization_for_choice_predicates
from .expressions import is_count_comparison
from .ground_circuit import Evaluate, Fact, is_monus, solve_components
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


def literal_weights(positive_weights):
    """The weights of the literals of the variables of the SDDs, the negative
    ones first, in reverse order."""
    pos_weights = np.array(positive_weights, dtype=float)
    return np.r_[1 - pos_weights[::-1], pos_weights]


class TagCertainRelations(ExpressionWalker):
    """
    Give the relations written in a plan the provenance *one*, as they are
    true in every world: the values of an equality, or the tuple of a
    conjunction without positive formulas, as that of ``~R(1)``.
    """

    def __init__(self, one):
        self.one = one

    @add_match(ProvenanceAlgebraSet)
    def tagged(self, provenance_set):
        return provenance_set

    @add_match(
        Constant[AbstractSet],
        lambda e: isinstance(e.value, NamedRelationalAlgebraFrozenSet)
    )
    def certain(self, relation):
        column = str2columnstr_constant(Symbol.fresh().name)
        columns = tuple(
            FunctionApplicationListMember(c, c)
            for c in map(str2columnstr_constant, relation.value.columns)
        )
        return ProvenanceAlgebraSet(
            ExtendedProjection(relation, columns + (
                FunctionApplicationListMember(Constant(self.one)(), column),
            )),
            column
        )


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
        self.var_count = self.count_variables()
        self.manager = self.new_manager()
        self.symbols_to_literals = dict()
        self.literals_to_symbos = dict()
        self.positive_weights = []
        self._current_var = 1

    def count_variables(self):
        var_count = 0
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
            var_count += n
            symbols_seen.add(symbol)
        return var_count

    def new_manager(self):
        # An SDD manager needs a variable: a query without any tuple gets an
        # unused one, which ``wmc_weights`` makes neutral in every count.
        return sdd.SddManager(
            var_count=max(self.var_count, 1),
            auto_gc_and_minimize=config.getboolean(
                "PROBABILISTIC_SOLVER", "sdd_minimization"
            ),
        )

    def solve(self, plan):
        return self.walk(TagCertainRelations(self.one).walk(plan))

    def one(self):
        return self.manager.true()

    def wmc_weights(self):
        if len(self.positive_weights) != self.var_count:
            raise NeuroLangException("Not all SDD variables have been used")
        # pysdd leaves a variable that the weights do not cover at weight 1
        # for both literals, which doubles every count: the unused variable of
        # a query without tuples gets the weights 0 (negative) and 1.
        return literal_weights(
            self.positive_weights
            + [1.] * (self.manager.var_count() - self.var_count)
        )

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
            previous_expression = self.one()
            tag_expressions = []
            # 1 but for the tolerance of a choice
            total = df[prob_column].sum()
            for probability in df[prob_column]:
                # given that no option before it holds; 0 / 0 is 0
                adjusted_probability = probability and probability / max(
                    probability, total - previous_probability
                )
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


def _build_empty_result_set(variables_to_project):
    cols = tuple(v.value for v in variables_to_project)
    prov_col = ColumnStr(Symbol.fresh().name)
    cols += (prov_col,)
    return ProvenanceAlgebraSet(
        Constant[AbstractSet](NamedRelationalAlgebraFrozenSet(
            iterable=[], columns=cols)
        ),
        str2columnstr_constant(prov_col),
    )


def solve_succ_query_boolean_diagram(
    query_predicate, cpl_program, run_relational_algebra_solver=False
):
    """
    Obtain the solution of a SUCC query on a CP-Logic program.

    The SUCC query must take the form

        SUCC[ P(x) ]
    """
    flat_query, ra_query = prepare_and_translate_query(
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


def solve_count_comparison(query, cpl_program):
    """
    The probability of ``COUNT(x; a) θ COUNT(y; b) // c``, by group.

    The query is ``ans(g) :- a'(g_a, x), b'(g_b, y), c'(g_c, z), θ(x, y, z)``
    (``z`` and ``c'`` only when there is a ``// c``), its last conjunct the
    builtin :class:`~.expressions.ComparedCounts` that names the value of
    each atom. The provenance of the tuples of each atom, the events, is
    built on one circuit, so that events sharing facts share variables.

    The events are split into blocks, two of them being in the same block
    when their SDDs share a variable. Blocks with no variable in common are
    independent, and so are their contributions to ``COUNT a - COUNT b``,
    whose distribution is then the convolution of theirs. The distribution
    of a block is that of its events, merged in pairs: with ``S_d`` the
    worlds where the difference is ``d``, an event ``e`` of sign ``s`` has
    ``S_0 = not e`` and ``S_s = e``, and two sets of events have the
    difference ``d`` where theirs are ``d1`` and ``d2`` with ``d1 + d2 = d``.
    The condition ``c`` is conjoined to every ``S_d`` of its block, so that
    the masses add up to ``P(c)``. Where every event has facts of its own,
    each block has one event, and the result is ``Σ_k P(B = k) P(A θ k)``.

    Returns the provenance set of the groups of positive probability.
    """
    comparison = next(
        f for f in query.antecedent.formulas if is_count_comparison(f)
    )
    events = tuple(
        next(
            f for f in query.antecedent.formulas
            if f != comparison and f.args[-1] == value
        )
        for value in comparison.args
    )
    # the sign of the events of each atom in the difference; None, a condition
    signs = (1, -1, None)[:len(events)]
    rows, semiring = _event_rows(
        tuple(Implication(Symbol.fresh()(*e.args), e) for e in events),
        cpl_program
    )
    group = tuple(
        arg for arg in query.consequent.args if isinstance(arg, Symbol)
    )
    variables = tuple(
        tuple(arg for arg in e.args[:-1] if arg in group) for e in events
    )
    by_key = tuple(defaultdict(list) for _ in events)
    for names, keys, event_rows in zip(variables, by_key, rows):
        for row, node in event_rows:
            keys[_key(row, names)].append(node)

    groups = _groups_of_events(variables, by_key)
    blocks, supports = [], {}
    for values in groups:
        events_of_group = []
        for names, keys, sign in zip(variables, by_key, signs):
            nodes = keys.get(tuple(values[v] for v in names), [])
            if sign is None:
                false = semiring.manager.false()
                events_of_group.append((reduce(op.or_, nodes, false), sign))
            else:
                events_of_group += [(node, sign) for node in nodes]
        blocks.append([
            _difference_distribution(block, semiring)
            for block in _independent_blocks(events_of_group, supports)
        ])
    masses = iter(semiring.finalize(pd.Series([
        node
        for group_blocks in blocks
        for states in group_blocks
        for node in states.values()
    ], dtype=object)))

    minimum = config.getfloat(
        "PROBABILISTIC_SOLVER", "min_condition_probability"
    ) if len(events) == 3 else 0.
    holds = comparison.functor.value.holds
    result = []
    for values, group_blocks in zip(groups, blocks):
        distribution, lowest = np.ones(1), 0
        for states in group_blocks:
            first = min(states)
            block = np.zeros(max(states) - first + 1)
            for difference in states:
                block[difference - first] = next(masses)
            distribution = np.convolve(distribution, block)
            lowest += first
        total = distribution.sum()
        if total <= minimum:
            continue
        mass = sum(
            p for difference, p in enumerate(distribution, lowest)
            if holds(difference, 0)
        )
        if mass > 0:
            # the masses of a condition add up to its probability
            probability = mass / total if len(events) == 3 else mass
            result.append(
                tuple(values[v] for v in group) + (min(probability, 1.),)
            )

    column = Symbol.fresh().name
    return ProvenanceAlgebraSet(
        Constant[AbstractSet](NamedRelationalAlgebraFrozenSet(
            columns=tuple(v.name for v in group) + (column,), iterable=result
        ), verify_type=False),
        str2columnstr_constant(column)
    )


def _event_rows(queries, cpl_program):
    """The rows of each query, as pairs of a row and the SDD of its
    provenance, and the semiring of the SDDs, one for all the queries."""
    recursive, steps, flat_steps = ground_steps(queries, cpl_program)
    flat_queries, ra_queries = zip(*(
        prepare_and_translate_query(query, cpl_program, recursive)
        for query in queries
    ))
    symbol_table = generate_probabilistic_symbol_table_for_query(
        cpl_program, Conjunction(tuple(
            flat for flat in flat_queries + tuple(flat_steps.values())
            if flat != FALSE
        ))
    )
    solver = CircuitSolver(symbol_table)
    ground_recursive_atoms(solver, cpl_program, steps)
    frames = []
    for ra_query in ra_queries:
        result = solver.solve(ra_query)
        frames.append((
            result.relation.value.as_pandas_dataframe(),
            result.provenance_column.value
        ))
    semiring = (SDDSemiring if recursive else LineageSDDSemiring)(
        solver.choice_count
    )
    program = Union(tuple(solver.rules))
    roots = [root for frame, column in frames for root in frame[column]]
    semiring.prepare(program, roots)
    nodes = iter(solve_components(program, roots, semiring))
    rows = []
    for frame, column in frames:
        rows.append([
            (row, node)
            for row, node in zip(frame.to_dict("records"), nodes)
            if node is not None
        ])
    return rows, semiring


def _key(row, variables):
    """
    The values of `variables` in `row`, a missing value being `np.nan`
    itself: a NaN is not equal to itself, and keys are compared by identity
    first.
    """
    return tuple(
        np.nan if pd.api.types.is_scalar(value) and pd.isna(value) else value
        for value in (row[v.name] for v in variables)
    )


def _groups_of_events(variables, by_key):
    """
    The groups, as mappings of each group variable to its value, that the
    events with these `variables` and rows `by_key` give: those of the counts
    with the most variables, joined, then joined with those of what is known,
    the third. Events with fewer variables count the same in each group that
    agrees on theirs.
    """
    counts = list(zip(variables[:2], by_key[:2]))
    names = {frozenset(v) for v, _ in counts}
    sources = [
        [source for source in counts if frozenset(source[0]) == maximal]
        for maximal in names
        if not any(maximal < other for other in names)
    ]
    sources += [[known] for known in zip(variables[2:], by_key[2:])]
    groups = [{}]
    for source in sources:
        keys = {frozenset()} if not source[0][0] else {
            frozenset(zip(event_variables, key))
            for event_variables, rows in source
            for key in rows
        }
        # compared as tuples, by identity first, so that NaN matches itself
        groups = [
            {**group, **dict(key)}
            for group in groups for key in keys
            if all((group.get(v, value),) == (value,) for v, value in key)
        ]
    return groups


def _independent_blocks(events, supports):
    """The `events`, pairs of an SDD and a sign, split into blocks whose
    SDDs have no variable in common; `supports` keeps the variables of the
    nodes already met."""
    blocks = []
    for node, sign in events:
        variables, block = _support(node, supports), [(node, sign)]
        apart = []
        for other_variables, other in blocks:
            if variables & other_variables:
                variables = variables | other_variables
                block += other
            else:
                apart.append((other_variables, other))
        blocks = apart + [(variables, block)]
    return [block for _, block in blocks]


def _support(node, supports):
    """The variables of the SDD `node`."""
    if node.id not in supports:
        if node.is_literal():
            variables = frozenset((abs(node.literal),))
        elif node.is_decision():
            variables = frozenset().union(*(
                _support(part, supports)
                for element in node.elements() for part in element
            ))
        else:
            variables = frozenset()
        supports[node.id] = variables
    return supports[node.id]


def _difference_distribution(block, semiring):
    """The SDD of the worlds of each value of the difference of the counts
    of the events of `block`, pairs of an SDD and a sign (None for a
    condition, which every SDD is conjoined with)."""
    parts = [
        {0: ~node, sign: node} for node, sign in block if sign is not None
    ] or [{0: semiring.manager.true()}]
    # by pairs, so that each SDD has few variables but the last ones
    while len(parts) > 1:
        parts = [
            _add_differences(*parts[i:i + 2], semiring=semiring)
            for i in range(0, len(parts), 2)
        ]
    states = parts[0]
    for node, sign in block:
        if sign is None:
            states = {d: state & node for d, state in states.items()}
    return states


def _add_differences(first, second=None, semiring=None):
    """The worlds of each value of the sum of two differences."""
    if second is None:
        return first
    added = {}
    for (d, state), (e, other) in product(first.items(), second.items()):
        previous = added.get(d + e, semiring.manager.false())
        added[d + e] = previous | (state & other)
    return added


def recursive_predicates(query_predicate, cpl_program):
    """
    The recursive predicates that the query depends on, a set of symbols.

    The query is a rule, or a bare formula such as ``P(x) & Q(x)``.
    """
    if not isinstance(query_predicate, Implication):
        query_predicate = Implication(Symbol.fresh()(), query_predicate)
    rules = reachable_code_from_query(query_predicate, cpl_program).formulas
    return set().union(*recursive_components(rules))


def ground_steps(query_predicates, cpl_program):
    """
    The recursive predicates that the queries depend on, and the relational
    algebra step of each one with its flat query, both by predicate.
    """
    recursive = set().union(*(
        recursive_predicates(query, cpl_program) for query in query_predicates
    ))
    steps, flat_steps = {}, {}
    for predicate in sorted(recursive, key=lambda symbol: symbol.name):
        step_query = recursive_step(
            predicate, cpl_program.intensional_database()[predicate].formulas
        )
        flat_step, ra_step = prepare_and_translate_query(
            step_query, cpl_program, recursive
        )
        flat_steps[predicate] = flat_step
        steps[predicate] = (ra_step, prepare_initial_query(step_query)[1])
    return recursive, steps, flat_steps


def solve_succ_query_sdd_direct(
    query_predicate, cpl_program,
    per_row_model=True, run_relational_algebra_solver=True, semiring=None
):
    """
    Obtain the solution of a SUCC query on a CP-Logic program.

    The SUCC query must take the form

        SUCC[ P(x) ]

    With `per_row_model`, and unless ``sdd_minimization`` is set, the
    provenance of a query without recursion is built as a circuit too, so
    that only the facts it uses have SDD variables
    (:class:`LineageSDDSemiring`).

    The recursive predicates the query depends on are grounded once and
    solved one strongly connected component at a time in the `semiring`, a
    subclass of the walker :class:`~.ground_circuit.Evaluate`, by default
    the SDDs and their model count (:class:`SDDSemiring`); see
    ``doc/probabilistic_lifting.rst``. Then `per_row_model` has no effect,
    as the probability is that of each row. A negation or a
    probabilistic choice needs a semiring with a ``monus``. The negation of
    a predicate of a lower stratum is supported, also in a recursive rule;
    only an atom negated in its own recursive component is declined.
    """
    recursive, steps, flat_steps = ground_steps((query_predicate,), cpl_program)
    flat_query, ra_query = prepare_and_translate_query(
        query_predicate, cpl_program, recursive
    )

    if flat_query == FALSE:
        return ra_query

    with log_performance(LOG, "Run RAP query"):
        symbol_table = generate_probabilistic_symbol_table_for_query(
            cpl_program,
            Conjunction((flat_query, *flat_steps.values())) if flat_steps
            else flat_query
        )
        circuit = recursive or semiring is not None or (
            per_row_model and not config.getboolean(
                "PROBABILISTIC_SOLVER", "sdd_minimization"
            )
        )
        if circuit:
            solver = CircuitSolver(symbol_table)
            ground_recursive_atoms(solver, cpl_program, steps)
            result = solver.solve(ra_query)
            default = SDDSemiring if recursive else LineageSDDSemiring
            semiring = (semiring or default)(solver.choice_count)
            prob_set_result = evaluate_circuit(
                result, Union(tuple(solver.rules)), semiring
            )
        else:
            solver = SDDWMCSemiRingSolver(symbol_table)
            prob_set_result = solver.solve(ra_query)

    df = prob_set_result.relation.value.as_pandas_dataframe()
    values = df[prob_set_result.provenance_column.value]
    if circuit:
        probabilities = semiring.finalize(values)
    elif per_row_model:
        probabilities = sdd_solver_per_individual_row(solver, values)
    else:
        probabilities = sdd_solver_global_model(solver, values)

    df[prob_set_result.provenance_column.value] = probabilities
    if semiring is None or isinstance(semiring, SDDSemiring):
        # what has probability 0 is not in the answer, as when lifted
        df = df[df[prob_set_result.provenance_column.value] > 0]

    new_ras = type(prob_set_result.relation.value)(
        prob_set_result.relation.value.columns,
        df
    )

    return ProvenanceAlgebraSet(
        Constant[AbstractSet](new_ras),
        prob_set_result.provenance_column
    )


class HeadNormaliser(
    HeadConstantToBodyEquality,
    HeadRepeatedVariableToBodyEquality,
    ExpressionWalker
):
    pass


def recursive_step(predicate, rules):
    """One application of the *rules* of a recursive *predicate*."""
    head = predicate(*(Symbol.fresh() for _ in rules[0].consequent.args))
    bodies = []
    for rule in map(HeadNormaliser().walk, rules):
        if not all(isinstance(arg, Symbol) for arg in rule.consequent.args):
            raise UnsupportedSolverError(
                "A recursive predicate with a function application or an "
                "aggregation in its head is not supported."
            )
        variables = dict(zip(rule.consequent.args, head.args))
        bodies.append(ReplaceExpressionWalker(variables).walk(rule.antecedent))
    return Implication(head, maybe_disjunct(bodies))


class CircuitSolver(SDDWMCSemiRingSolver):
    """The provenance of the rows is the circuit of the ground program, not
    a diagram. `rules` are those of the ground atoms it adds."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rules = []
        self.choice_count = 0

    def count_variables(self):
        return 0

    def new_manager(self):
        return None

    def one(self):
        return Conjunction(())

    def get_new_bernoulli_variable(self, probability, choice=False):
        self.positive_weights.append(probability)
        self.choice_count += choice
        return Fact(len(self.positive_weights), probability, choice)

    def _internal_sum(self, x):
        return Disjunction(tuple(x))

    @staticmethod
    def _internal_mul(left, right):
        return Conjunction((left, right))

    @staticmethod
    def _internal_monus(left, right):
        """The relation subtracted has 0 for the tuple that it lacks."""
        if not isinstance(right, Expression):
            return left
        return Conjunction((left, Negation(right)))

    def generate_sdd_expression(
        self, adjusted_probability, tag_expressions, previous_expression
    ):
        """That no option up to this one holds is an atom of its own: as
        nested expressions they would be as deep as the choice is long."""
        bv = self.get_new_bernoulli_variable(adjusted_probability, True)
        tag_expressions.append(self._internal_mul(bv, previous_expression))
        atom = Symbol.fresh()()
        monus = self._internal_monus(previous_expression, bv)
        self.rules.append(Implication(atom, monus))
        return atom


class SDDSemiring(Evaluate):
    """The SDDs of a manager of its own for each query, with a variable for
    each of its facts, and their model count. The variables of the options of
    the choices are the first, under a nearly balanced vtree; each other
    fact adds one after the last, a right-linear layout (ProbLog 2 creates
    all its variables at once, under a balanced vtree). All are numbered in
    the order of their first evaluation (see "Recursive predicates" in
    ``doc/probabilistic_lifting.rst``)."""

    idempotent = True

    def __init__(self, choice_count=0):
        super().__init__(choice_count)
        self.facts, self.probabilities, self.ordinary = {}, {}, 0
        self.manager = self.initial_manager()

    def initial_manager(self):
        return self.new_manager(self.choice_count)

    def new_manager(self, var_count):
        # A manager needs at least one variable. Unlike the manager of
        # ``SDDWMCSemiRingSolver.new_manager``, it does not collect garbage
        # or minimise: the values of the atoms are kept without references
        # between the rounds of a fixpoint, and compared with ``!=``, and
        # the minimisation changes the vtree, whose order of the variables
        # is that of the choices and facts above.
        return sdd.SddManager(
            var_count=max(var_count, 1), auto_gc_and_minimize=False
        )

    def wmc_weights(self):
        # The variables that no formula uses have the literal weights 0 and
        # 1 (the probability 1), which are neutral.
        return literal_weights([
            self.probabilities.get(variable, 1.)
            for variable in range(1, self.manager.var_count() + 1)
        ])

    @add_match(Fact)
    def fact(self, fact):
        if fact.variable not in self.facts:
            if fact.choice:
                variable = len(self.probabilities) - self.ordinary + 1
            else:
                self.ordinary += 1
                variable = self.choice_count + self.ordinary
                if variable > self.manager.var_count():
                    self.manager.add_var_after_last()
            self.probabilities[variable] = fact.probability
            self.facts[fact.variable] = self.manager.literal(variable)
        return self.facts[fact.variable]

    @add_match(Conjunction, is_monus)
    def monus(self, conjunction):
        left, negation = conjunction.formulas
        left, right = self.walk(left), self.walk(negation.formula)
        return left if left is None or right is None else left & ~right

    @add_match(Conjunction)
    def times(self, conjunction):
        values = [self.walk(formula) for formula in conjunction.formulas]
        return None if None in values else reduce(
            op.and_, values, self.manager.true()
        )

    @add_match(Disjunction)
    def plus(self, disjunction):
        values = [self.walk(formula) for formula in disjunction.formulas]
        kept = [value for value in values if value is not None]
        return reduce(op.or_, kept, self.manager.false()) if kept else None

    def finalize(self, values):
        return sdd_solver_per_individual_row(self, values)


def depends_on_probabilistic(functor, cpl_program):
    """Whether the relation of the predicate `functor` can differ between
    worlds: it is probabilistic, or defined from a probabilistic predicate."""
    probabilistic = cpl_program.probabilistic_predicate_symbols
    return functor in probabilistic or any(
        atom.functor in probabilistic
        for rule in reachable_code(
            defining_rules([functor], cpl_program), cpl_program
        ).formulas
        for atom in extract_logic_atoms(rule.antecedent)
    )


def drop_negated_literals(cpl_program):
    """A walker replacing by ⊤ the negated literals that depend on
    probabilistic predicates, the others being the same in every world:
    the tuples of the rules without them hold in some world, whatever the
    facts that are negated."""
    class DropNegatedLiterals(ExpressionWalker):
        @add_match(Negation, lambda negation: any(
            depends_on_probabilistic(atom.functor, cpl_program)
            for atom in extract_logic_atoms(negation)
        ))
        def negated_literal(self, negation):
            return TRUE

    return DropNegatedLiterals()


class LinkConjoinedFacts(WalkExpressionsOnceMixin, PatternWalker):
    """
    The leaf, a fact or a ground atom, that stands for a formula, None if it
    has none. The leaves of the operands of each conjunction are linked in
    `links`, whose keys are all the leaves met.
    """

    def __init__(self):
        self.links = {}

    @add_match(Fact)
    def fact(self, fact):
        self.links.setdefault(fact, {})
        return fact

    @add_match(FunctionApplication)
    def atom(self, atom):
        self.links.setdefault(atom, {})
        return atom

    @add_match(Negation)
    def negation(self, negation):
        return self.walk(negation.formula)

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        leaves = [
            leaf for leaf in map(self.walk, conjunction.formulas)
            if leaf is not None
        ]
        for left, right in zip(leaves, leaves[1:]):
            self.links[left][right] = self.links[right][left] = None
        return next(iter(leaves), None)

    @add_match(Disjunction)
    def disjunction(self, disjunction):
        leaves = list(map(self.walk, disjunction.formulas))
        return next((leaf for leaf in leaves if leaf is not None), None)

    def facts_in_order(self):
        """The facts, depth first along the links."""
        order, stack = {}, list(self.links)[::-1]
        while stack:
            leaf = stack.pop()
            if leaf not in order:
                order[leaf] = None
                stack.extend(reversed(self.links[leaf]))
        return [leaf for leaf in order if isinstance(leaf, Fact)]


class LineageSDDSemiring(SDDSemiring):
    """
    The SDDs of a query without recursion: a variable for each fact of its
    circuit, those that are conjoined next to each other, under a balanced
    vtree (see "Variables of model counting" in
    ``doc/probabilistic_lifting.rst``).
    """

    def initial_manager(self):
        """None: :meth:`prepare` makes it, once the facts are known."""

    @add_match(Fact)
    def fact(self, fact):
        """The literal of a fact that :meth:`prepare` numbered."""
        return self.facts[fact.variable]

    def prepare(self, program, roots):
        walker = LinkConjoinedFacts()
        for rule in program.formulas:
            # an atom is linked to its formula as if conjoined with it
            walker.walk(Conjunction((rule.consequent, rule.antecedent)))
        for root in roots:
            walker.walk(root)
        facts = walker.facts_in_order()
        # the vtree of the SDD library for a number of variables is balanced
        self.manager = self.new_manager(len(facts))
        for variable, fact in enumerate(facts, 1):
            self.probabilities[variable] = fact.probability
            self.facts[fact.variable] = self.manager.literal(variable)


def deterministic_support(cpl_program, predicates):
    """The chase of the rules of the `predicates`, on the facts of the
    program as if all were true: their tuples that hold in some world."""
    rules = reachable_code(
        defining_rules(predicates, cpl_program), cpl_program
    ).formulas
    heads = {rule.consequent.functor for rule in rules}
    used = {
        atom.functor for rule in rules
        for atom in extract_logic_atoms(rule.antecedent)
    }
    program = cplogic_to_datalog(
        cpl_program,
        sorted(
            (used - heads) & cpl_program.predicate_symbols,
            key=lambda symbol: symbol.name
        ),
        DatalogWithNegation
    )
    walker = drop_negated_literals(cpl_program)
    for rule in rules:
        program.walk(walker.walk(rule))
    return Chase(program).build_chase_solution()


def ground_recursive_atoms(solver, cpl_program, steps):
    """
    The rule of each ground atom of the recursive predicates, in the
    circuit of `solver`, added to its `rules`: the relational algebra
    `steps` are solved once on the tuples of their support, tagged with
    their own ground atom.
    """
    def numbered(provenance_set, columns):
        return solver.walk(NumberColumns(provenance_set, columns))

    support, atoms = deterministic_support(cpl_program, steps), {}
    constant = lru_cache(maxsize=None, typed=True)(Constant)
    for predicate, (_, columns) in steps.items():
        atoms[predicate] = {
            row: predicate(*map(constant, row))
            for row in support.elements[predicate].itervalues()
        } if predicate in support.elements else {}
        tuples = [(atom, *row) for row, atom in atoms[predicate].items()]
        solver.symbol_table[predicate] = (
            ProvenanceAlgebraSet(
                Constant[AbstractSet](RelationalAlgebraFrozenSet(tuples)),
                int2columnint_constant(0)
            ) if tuples else
            numbered(_build_empty_result_set(columns), columns)
        )
    rows = [
        (predicate, formula, tuple(terms))
        for predicate, (ra_step, columns) in steps.items()
        for formula, *terms in numbered(
            solver.solve(ra_step), columns
        ).relation.value.itervalues()
    ]
    for predicate, formula, terms in rows:
        if terms in atoms[predicate]:
            solver.rules.append(Implication(atoms[predicate][terms], formula))
        elif any(term != term for term in terms):
            raise UnsupportedSolverError(
                f"The tuple {terms} of a recursive step contains a NaN, "
                "which is not equal to itself and so not in the "
                "deterministic support of the recursive predicates."
            )
        # else a deterministic negation of the support chase excludes it


def evaluate_circuit(provenance_set, program, semiring):
    """The provenance set of the rows that are not False, with their value
    in the `semiring`."""
    relation = provenance_set.relation.value
    column = provenance_set.provenance_column.value
    df = relation.as_pandas_dataframe()
    roots = list(df[column])
    semiring.prepare(program, roots)
    values = solve_components(program, roots, semiring)
    kept = [i for i, value in enumerate(values) if value is not None]
    df = df.iloc[kept].copy()
    df[column] = [values[i] for i in kept]
    return ProvenanceAlgebraSet(
        Constant[AbstractSet](type(relation)(relation.columns, df)),
        provenance_set.provenance_column
    )


def prepare_and_translate_query(
    query_predicate, cpl_program, opaque=frozenset()
):
    with log_performance(LOG, 'Preparing query'):
        conjunctive_query, variables_to_project = prepare_initial_query(
            query_predicate
        )

        flat_query = flatten_query(conjunctive_query, cpl_program, opaque)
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
    with log_performance(LOG, "Model Count"):
        weights = solver.wmc_weights()
        for i, row in enumerate(set_probabilities):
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
