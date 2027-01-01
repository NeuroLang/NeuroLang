"""
Support for aggregations according to [1]_. For instance
the encoding of ``P(x, count<y>):-Q(x, y)`` in intermediate
representation ``Implication(P(x, AggregationApplication(count, y), Q(x, y))``
produces the set ``P(x, z)`` where ``z`` is the number of tuples ``(x, ...)``
in the set ``Q``.

.. [1] T. J. Green, S. S. Huang, B. T. Loo, W. Zhou,
   Datalog and Recursive Query Processing.
   FNT in Databases. 5, 105–195 (2012).
"""
import operator
import typing
from functools import wraps
from types import FunctionType

import numpy
from typing_inspect import is_callable_type, is_union_type

from nl_expr.exceptions import (
    ForbiddenExpressionError,
    ForbiddenUnstratifiedAggregation,
    NeuroLangException,
    NotConjunctiveExpressionNestedPredicates,
    SymbolNotFoundError,
)
from nl_expr.expression_walker import (
    FunctionApplicationToPythonLambda,
    PatternWalker,
    ReplaceSymbolsByConstants,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import (
    Constant,
    Expression,
    FunctionApplication,
    Keyword,
    Symbol,
)
from nl_expr.logic import Conjunction
from nl_expr.logic.expression_processing import (
    extract_conjuncts,
    extract_logic_free_variables,
)
from nl_expr.type_system import (
    Unknown,
    get_args,
    get_generic_type,
    get_origin,
    is_parameterized,
)
from ..relational_algebra import (
    FunctionApplicationListMember, GroupByAggregation,
    str2columnstr_constant,
)
from ..utils.relational_algebra_set import (
    RelationalAlgebraStringExpression, count_distinct
)
from . import (
    Implication,
    Union,
    is_conjunctive_expression_with_nested_predicates,
)
from .basic_representation import UnionOfConjunctiveQueries
from .expression_processing import (
    EQ,
    extract_logic_atoms,
    is_aggregation_rule,
    with_values_in_head,
)
from .expressions import AggregationApplication, TranslateToLogic
from .range_restriction import (
    check_range_restriction,
    unbound_head_variables_error,
)

FA2L = FunctionApplicationToPythonLambda()


AGG_MAX = Symbol("max")
AGG_MEAN = Symbol("mean")
AGG_COUNT = Symbol("count")
AGG_SUM = Symbol("sum")
AGG_STD = Symbol("std")
AGG_MIN = Symbol("min")
AGG_AVG = Symbol("avg")
AGG_PERCENTILE = Symbol("percentile")


def aggregated_column(position):
    """The column of the aggregation at *position* in the head of a rule,
    of its :class:`GroupByAggregation` (``ChaseAggregationMixin.
    aggregation_plan``)."""
    return f"aggregation_{position}"


def is_builtin_aggregation_functor(functor):
    return functor in (
        AGG_MAX, AGG_MIN, AGG_MEAN, AGG_AVG, AGG_COUNT, AGG_SUM, AGG_STD,
        AGG_PERCENTILE
    )


def reads_repeated_values(rule):
    """Whether an aggregation of *rule* depends on how often a value is
    repeated, as ``sum`` does and ``max`` does not."""
    return any(
        isinstance(arg, AggregationApplication)
        and arg.functor not in (AGG_MAX, AGG_MIN, AGG_COUNT)
        for arg in rule.consequent.args
    )


def percentile(values: typing.Iterable, q: float) -> float:
    """
    Return the ``q``-th percentile of ``values``, ignoring NaNs.

    ``q`` is in ``[0, 100]`` and the percentile is linearly
    interpolated, as in :func:`numpy.nanpercentile`.  The rows in the
    top ``p``% of a column ``v`` are those with
    ``v >= percentile(v, 100 - p)``; with ties or interpolation, they
    can be slightly more than ``p``%.
    """
    return float(numpy.nanpercentile(numpy.asarray(values, dtype=float), q))


class BuiltinAggregationMixin:
    """The aggregations of the engine, registered as keywords."""

    constant_max = Keyword("max", numpy.max)
    constant_min = Keyword("min", numpy.min)
    constant_mean = Keyword("mean", numpy.mean)
    constant_avg = Keyword("avg", numpy.mean)
    constant_sum = Keyword("sum", sum)
    constant_std = Keyword("std", numpy.std)

    constant_count = Keyword("count", count_distinct)
    constant_percentile = Keyword("percentile", percentile)


# The operators of arithmetic, which compute a value of each row, not of
# a group: in the head of a rule they are no aggregation.
ARITHMETIC_OPERATORS = {
    operator.add: "+", operator.sub: "-", operator.mul: "*",
    operator.truediv: "/", operator.floordiv: "//", operator.mod: "%",
    operator.pow: "**", operator.neg: "-",
}


def parameter_types(functor, symbol_table):
    """The types of the parameters of the function *functor*, none if they
    are not known."""
    type_ = symbol_table.get(functor, functor).type
    if not (is_callable_type(type_) and is_parameterized(type_)):
        return ()
    parameters, _ = get_args(type_)
    return () if parameters is ... else parameters


def is_single_value(type_):
    """Whether *type_*, of a parameter, is that of one value: neither
    ``Unknown`` nor a column, as ``Iterable`` or a union with it."""
    if is_union_type(type_):
        return all(map(is_single_value, get_args(type_)))
    type_ = get_origin(type_) or type_
    if type_ is Unknown or not isinstance(type_, type):
        return type_ is typing.Any
    return issubclass(type_, (str, tuple)) or not issubclass(
        type_, typing.Iterable
    )


def computes_a_value(functor, symbol_table):
    """Whether *functor* is a function of single values and no aggregate, by
    the annotations of its parameters."""
    parameters = parameter_types(functor, symbol_table)
    return bool(parameters) and all(map(is_single_value, parameters))


def function_name(functor):
    """The name of the function *functor*, a symbol or a constant."""
    return getattr(functor, "name", None) or functor.value.__name__


def aggregations_of_nothing(rule):
    """The built-in aggregations of *rule* that have no argument."""
    return [
        application for _, application in expression_iterator(rule)
        if isinstance(application, FunctionApplication)
        and is_builtin_aggregation_functor(application.functor)
        and not application.args
    ]


class TranslateToLogicWithAggregation(TranslateToLogic):
    @add_match(Implication, aggregations_of_nothing)
    def refuse_aggregation_of_nothing(self, rule):
        name = aggregations_of_nothing(rule)[0].functor.name
        raise ForbiddenExpressionError(
            f"{name}() has no argument: name the variable of the "
            f"body it aggregates, as {name}(x)"
        )

    @add_match(
        Implication(FunctionApplication(Symbol, ...), Expression),
        lambda rule: any(
            isinstance(arg, FunctionApplication)
            and get_generic_type(type(arg)) is FunctionApplication
            for arg in rule.consequent.args
        )
    )
    def transform_function_application_consequent_to_aggregation(self, rule):
        consequent_arguments, values = tuple(), ()
        for arg in rule.consequent.args:
            if (
                isinstance(arg, FunctionApplication)
                and get_generic_type(type(arg)) is FunctionApplication
            ):
                if (
                    isinstance(arg.functor, Constant)
                    and arg.functor.value in ARITHMETIC_OPERATORS
                ):
                    raise ForbiddenExpressionError(
                        "An arithmetic operation in the head of a rule "
                        f"({ARITHMETIC_OPERATORS[arg.functor.value]} in "
                        f"{rule.consequent.functor.name}) is not an "
                        "aggregation: compute its value in the body, as "
                        "ans(x, v) :- r(x, n), (v == n / 2)"
                    )
                if computes_a_value(arg.functor, self.symbol_table):
                    # P(f(x)) ← φ(x) ≡ P(v) ← φ(x), v == f(x)
                    value = Symbol.fresh()
                    values += (EQ(value, arg),)
                    arg = value
                else:
                    arg = AggregationApplication(*arg.unapply())
            consequent_arguments += (arg,)

        return self.walk(
            Implication(
                rule.consequent.functor(*consequent_arguments),
                Conjunction(extract_conjuncts(rule.antecedent) + values)
                if values else rule.antecedent
            )
        )


def one_value_by_group(function, name):
    """*function*, an aggregate with *name*, refusing the column that a
    function of single values gives for the one of a group."""
    @wraps(function)
    def aggregate(*columns):
        result = function(*columns)
        if hasattr(result, "__array__") and numpy.size(result) > 1:
            raise ForbiddenExpressionError(
                f"{name} is applied to the values of a group, as its "
                "parameters are not annotated, and gives several: for the "
                f"value of each row, apply it in the body, (v == {name}(x)), "
                "or annotate its parameters, as x: int, or x: Iterable if "
                "the array is the value of the group"
            )
        return result

    return aggregate


class DatalogWithAggregationMixin(PatternWalker):
    # in the body of a rule: the aggregates of its head are not walked
    @add_match(
        FunctionApplication(Keyword, ...),
        lambda application: is_builtin_aggregation_functor(
            Symbol(application.functor.word)
        )
    )
    def refuse_aggregation_in_a_body(self, application):
        raise ForbiddenExpressionError(
            f"{application.functor.word} is an aggregate, computed from the "
            "values of a group: a rule applies it in its head, or in its "
            "body with AGGREGATE, as "
            "AGGREGATE[g](r(g, x) @ count(x)) = n, (n > 2)"
        )

    @add_match(
        Implication(FunctionApplication(Symbol, ...), Expression),
        is_aggregation_rule
    )
    def statement_intensional_aggregation(self, expression):
        expression = with_values_in_head(expression, self.symbol_table)
        consequent = expression.consequent
        # the session symbols holding constants, as in statement_intensional
        antecedent = self.resolve_session_symbols(
            consequent, expression.antecedent
        )
        expression = Implication(consequent, antecedent)

        self._validate_aggregation_implication_syntax(consequent, antecedent)
        check_range_restriction(expression, self.symbol_table)

        if consequent.functor in self.symbol_table:
            eb = self._new_intensional_internal_representation(consequent)
        else:
            eb = tuple()

        eb = eb + (expression, )
        symbol = consequent.functor.cast(UnionOfConjunctiveQueries)
        self.symbol_table[symbol] = Union(eb)

        return expression

    def _validate_aggregation_implication_syntax(self, consequent, antecedent):
        if consequent.functor in self.protected_keywords:
            raise NeuroLangException(
                f'symbol {self.constant_set_name} is protected'
            )

        aggregation_functor_symbols = set()
        seen_aggregations = 0
        for arg in consequent.args:
            if isinstance(arg, AggregationApplication):
                seen_aggregations += 1
                if computes_a_value(arg.functor, self.symbol_table):
                    name = function_name(arg.functor)
                    raise ForbiddenExpressionError(
                        f"{name} computes a value of single values, by its "
                        "annotations, and not one of a group: it cannot be "
                        "in AGGREGATE. Apply it in the body, as in "
                        f"(v == {name}(x))"
                    )
                aggregation_functor_symbols |= arg.functor._symbols
            elif not isinstance(arg, (Constant, Symbol)):
                raise NeuroLangException(
                    f'The consequent {consequent} can only be '
                    'constants, symbols'
                )

        consequent_symbols = (
            consequent._symbols - consequent.functor._symbols -
            aggregation_functor_symbols
        )

        if not consequent_symbols.issubset(antecedent._symbols):
            raise unbound_head_variables_error(
                Implication(consequent, antecedent)
            ) or NeuroLangException(
                "All variables on the consequent need to be on the antecedent"
            )

        if not is_conjunctive_expression_with_nested_predicates(
            antecedent, allow_negation=True
        ):
            raise NotConjunctiveExpressionNestedPredicates(
                f'Expression {antecedent} is not conjunctive'
            )


class ChaseAggregationMixin:
    """Aggregation Chase Mixin to add support for aggregation to a Chase
    class. Can be used with StratifiedChase.
    """
    def check_constraints(self, instance_update):
        seen_in_stratum = set()
        aggregate_rules = []
        for rule in self.rules:
            seen_in_stratum.add(rule.consequent.functor)
            if is_aggregation_rule(rule):
                aggregate_rules.append(rule)

        self._stratum_is_aggregation_viable(
            seen_in_stratum, aggregate_rules
        )

        super().check_constraints(instance_update)

    def _stratum_is_aggregation_viable(self, seen_in_stratum, aggregate_rules):
        for rule in aggregate_rules:
            if any(
                atom.functor in seen_in_stratum
                for atom in extract_logic_atoms(rule.antecedent)
            ):
                raise ForbiddenUnstratifiedAggregation(
                    f"Unstratifiable aggregation {rule.consequent.functor}"
                )

    def compute_result_set(
        self, rule, substitutions, instance, restriction_instance=None
    ):
        if not is_aggregation_rule(rule):
            return super().compute_result_set(
                rule,
                substitutions,
                instance,
                restriction_instance=restriction_instance
            )
        if restriction_instance is None:
            restriction_instance = dict()

        aggregated = [
            aggregated_column(i) for i, arg in enumerate(rule.consequent.args)
            if isinstance(arg, AggregationApplication)
        ]
        if set(aggregated) <= set(getattr(substitutions, "columns", ())):
            # aggregated by the plan of the body (aggregation_plan)
            new_tuples = substitutions.projection_to_unnamed(*(
                arg.name if isinstance(arg, Symbol) else aggregated_column(i)
                for i, arg in enumerate(rule.consequent.args)
            ))
            return self.compute_instance_update(
                rule, self.datalog_program.new_set(new_tuples), instance,
                restriction_instance
            )
        group_vars, output_args = self._get_groups_and_aggregations(rule)
        new_tuples = (
            substitutions
            .aggregate(group_vars, output_args)
            .projection_to_unnamed(*(oa[0] for oa in output_args))
        )
        new_tuples = self.datalog_program.new_set(new_tuples)
        return self.compute_instance_update(
            rule, new_tuples, instance, restriction_instance
        )

    def aggregation_plan(self, rule):
        """
        A :class:`GroupByAggregation` of the plan of the body of *rule*, if
        each aggregation of its head is a function of a variable (``count(
        x)``), its column named by its position (:func:`aggregated_column`);
        else None (see :meth:`ChaseNamedRelationalAlgebraMixin.
        aggregation_plan`).
        """
        if not is_aggregation_rule(rule) or not all(
            isinstance(arg, Symbol) or isinstance(arg, AggregationApplication)
            and len(arg.args) == 1 and isinstance(arg.args[0], Symbol)
            for arg in rule.consequent.args
        ):
            return None
        groupby = tuple(dict.fromkeys(
            str2columnstr_constant(arg.name) for arg in rule.consequent.args
            if isinstance(arg, Symbol)
        ))
        members = tuple(
            FunctionApplicationListMember(
                FunctionApplication(
                    Constant(self._obtain_aggregations(arg)[1]),
                    (str2columnstr_constant(arg.args[0].name),),
                ),
                str2columnstr_constant(aggregated_column(i)),
            )
            for i, arg in enumerate(rule.consequent.args)
            if isinstance(arg, AggregationApplication)
        )
        return lambda plan: GroupByAggregation(plan, groupby, members)

    def _get_groups_and_aggregations(self, rule):
        output_args = []
        group_vars = []
        for arg in rule.consequent.args:
            if isinstance(arg, Symbol):
                group_vars.append(arg.name)
                aggregation_args = arg.name
                fun = RelationalAlgebraStringExpression('first')
            elif isinstance(arg, AggregationApplication):
                aggregation_args, fun = self._obtain_aggregations(arg)
            output_args.append(
                (
                    Symbol.fresh().name,
                    aggregation_args,
                    fun
                )
            )
        return list(dict.fromkeys(group_vars)), output_args

    def _obtain_aggregations(self, arg):
        if (
            len(arg.args) == 1 and
            isinstance(arg.args[0], Symbol)
        ):
            resolved_functor = self.datalog_program.walk(arg.functor)
            if not (
                isinstance(resolved_functor, Constant)
                and callable(resolved_functor.value)
            ):
                raise SymbolNotFoundError(
                    f"Symbol not found {arg.functor.name}"
                )
            fun = resolved_functor.value
            aggregation_args = arg.args[0].name
        else:
            aggregation_args = None
            # the symbols left are functions, and variables, which can have
            # the name of a constant of the session
            variables = extract_logic_free_variables(arg)
            fa = ReplaceSymbolsByConstants({
                symbol: value for symbol, value
                in self.datalog_program.symbol_table.items()
                if symbol not in variables
            }).walk(FunctionApplication(*arg.unapply()))
            fun_, arg_names = FA2L.walk(fa)
            fun_str = (
                "lambda t: fun_(" +
                ", ".join(f't.{arg_}' for arg_ in arg_names) +
                ")"
            )
            # Globals of their own, so that the lambdas of several
            # aggregations of a head don't all call the last fun_.
            fun = eval(fun_str, dict(globals(), fun_=fun_))
            if (
                hasattr(fun_, "__annotations__")
                and "return" in fun_.__annotations__
            ):
                fun.__annotations__["return"] = fun_.__annotations__["return"]
        # not one of pandas, which it computes for all the groups at once, nor
        # one annotated with a column, whose value can be an array
        if isinstance(fun, FunctionType) and Unknown in parameter_types(
            arg.functor, self.datalog_program.symbol_table
        ):
            fun = one_value_by_group(fun, function_name(arg.functor))
        return aggregation_args, fun
