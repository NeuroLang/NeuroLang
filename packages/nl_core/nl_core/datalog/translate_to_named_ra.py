import collections
from operator import contains, eq, not_
from typing import AbstractSet, Callable, Tuple

from nl_expr.exceptions import (
    CouldNotTranslateConjunctionException,
    ForbiddenExpressionError,
    NegativeFormulaNotNamedRelationException,
    NegativeFormulaNotSafeRangeException,
)
from nl_expr.expression_walker import (
    ExpressionBasicEvaluator,
    ReplaceExpressionsByValues,
    add_match,
)
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Negation,
)
from nl_expr.logic.expression_processing import extract_logic_free_variables
from nl_expr.logic.transformations import GuaranteeConjunction
from ..relational_algebra import (
    ColumnInt,
    ColumnStr,
    Destroy,
    Difference,
    ExtendedProjection,
    FunctionApplicationListMember,
    NameColumns,
    NaturalJoin,
    Projection,
    RelationalAlgebraOperation,
    Selection,
    Union,
    get_expression_columns
)
from ..relational_algebra.optimisers import join_in_chunks
from ..relational_algebra.relational_algebra import str2columnstr_constant
from nl_expr.type_system import is_leq_informative
from ..utils.relational_algebra_set import NamedRelationalAlgebraFrozenSet
from .range_restriction import (
    unbound_variables_error,
    unsafe_negation_error,
)

EQ = Constant(eq)
CONTAINS = Constant(contains)
EQ_pattern = Constant[Callable](eq)
Builtin_pattern = Constant[Callable]
REBV = ReplaceExpressionsByValues({})


def is_ground_term(term):
    """Whether ``term`` is a constant or a builtin of them, as ``3 + 3``; a
    column is not."""
    if isinstance(term, FunctionApplication):
        return isinstance(term.functor, Constant) and all(
            map(is_ground_term, term.args)
        )
    return isinstance(term, Constant) and not isinstance(
        term.value, (ColumnInt, ColumnStr)
    )


class TranslateToNamedRA(ExpressionBasicEvaluator):
    """Partial implementation of algorithm 5.4.8 from [1]_.

    .. [1] S. Abiteboul, R. Hull, V. Vianu, Foundations of databases
       (Addison Wesley, 1995), Addison-Wesley.
    """

    # Whether the runs of atoms joined are the operands of one n-ary join,
    # when they are many (see :func:`join_in_chunks`): the optimisers of
    # the chase take it, the solvers of the probabilistic plans do not.
    nary_joins = False

    @add_match(FunctionApplication(EQ_pattern, (Constant, Symbol)))
    def translate_eq_c_s(self, expression):
        return self.walk(EQ(*expression.args[::-1]))

    @add_match(FunctionApplication(EQ_pattern, (Symbol, Constant)))
    def translate_eq_s_c(self, expression):
        symbol, constant = expression.args
        return self.walk(
            FunctionApplication(
                EQ,
                (
                    Constant[ColumnStr](symbol.name, verify_type=False),
                    constant,
                ),
            )
        )

    @add_match(FunctionApplication(EQ_pattern, (FunctionApplication, Symbol)))
    def translate_eq_fa_s(self, expression):
        return self.walk(EQ(*expression.args[::-1]))

    @add_match(FunctionApplication(EQ_pattern, (Symbol, FunctionApplication)))
    def translate_eq_c_fa(self, expression):
        processed_fa = self.walk(expression.args[1])
        if isinstance(processed_fa, RelationalAlgebraOperation):
            processed_fa = expression.args[1]
        if processed_fa is not expression.args[1]:
            res = self.walk(
                FunctionApplication(EQ, (expression.args[0], processed_fa))
            )
        else:
            dst = Constant[ColumnStr](
                ColumnStr(expression.args[0].name), verify_type=False
            )
            res = FunctionApplication(EQ, (dst, processed_fa))
        return res

    @add_match(FunctionApplication(EQ_pattern, (Symbol, Symbol)))
    def translate_eq_c_c(self, expression):
        left = Constant[ColumnStr](
            ColumnStr(expression.args[0].name), verify_type=False
        )
        right = Constant[ColumnStr](
            ColumnStr(expression.args[1].name), verify_type=False
        )
        res = FunctionApplication(EQ, (left, right))
        return res

    @add_match(FunctionApplication(EQ_pattern, ...))
    def translate_eq(self, expression):
        new_args = tuple()
        changed = False
        for arg in expression.args:
            # a constant is a value here: a truth value is not a relation
            new_arg = arg if isinstance(arg, Constant) else self.walk(arg)
            changed |= new_arg is not arg
            new_args += (new_arg,)

        if changed:
            return EQ(*new_args)
        else:
            return expression

    @add_match(
        FunctionApplication(Builtin_pattern, ...),
        lambda exp: len(exp._symbols) > 0,
    )
    def translate_builtin_fa(self, expression):
        args = expression.args
        new_args = tuple()
        changed = False
        for arg in args:
            # a constant is a value here: a truth value is not a relation
            new_arg = arg if isinstance(arg, Constant) else self.walk(arg)
            if isinstance(new_arg, Symbol):
                new_arg = Constant[ColumnStr](
                    ColumnStr(new_arg.name), verify_type=False
                )
                changed |= True
            elif isinstance(new_arg, Constant[Tuple]) and all(
                isinstance(v, Symbol) for v in new_arg.value
            ):
                n = len(new_arg.value)
                new_arg = Constant[Tuple[(ColumnStr,) * n]](
                    tuple(ColumnStr(v.name) for v in new_arg.value)
                )
                changed |= True
            else:
                changed |= new_arg is not arg
            new_args += (new_arg,)

        if changed:
            res = FunctionApplication(expression.functor, new_args)
        else:
            res = expression
        return res

    @add_match(
        FunctionApplication(Builtin_pattern, ...),
        lambda exp: all(map(is_ground_term, exp.args)),
    )
    def translate_builtin_fa_constants(self, expression):
        return ExpressionBasicEvaluator.evaluate_function(
            self, FunctionApplication(expression.functor, tuple(
                self.walk(arg) if isinstance(arg, FunctionApplication)
                else arg for arg in expression.args
            ), expression.kwargs)
        )

    @add_match(FunctionApplication)
    def translate_fa(self, expression):
        functor = self.walk(expression.functor)
        named_args = list()
        projections = list()
        selections = dict()
        selection_columns = dict()
        stack = list(reversed(expression.args))
        counter = 0
        while stack:
            arg = stack.pop()
            if isinstance(arg, Constant):
                selections[counter] = arg
            elif arg in named_args:
                selection_columns[counter] = projections[
                    named_args.index(arg)
                ].value
            elif isinstance(arg, FunctionApplication):
                stack += list(reversed(arg.args))
            else:
                projections.append(
                    Constant[ColumnInt](counter, verify_type=False)
                )
                named_args.append(arg)
            counter += 1
        in_set = self.generate_ra_expression(
            functor,
            selections,
            selection_columns,
            tuple(projections),
            tuple(named_args),
        )
        return in_set

    def generate_ra_expression(
        self, functor, selections, selection_columns, projections, named_args
    ):
        in_set = functor
        for k, v in selections.items():
            criterium = EQ(Constant[ColumnInt](k, verify_type=False), v)
            in_set = Selection(in_set, criterium)
        for k, v in selection_columns.items():
            criterium = EQ(
                Constant[ColumnInt](k, verify_type=False),
                Constant[ColumnInt](v, verify_type=False),
            )
            in_set = Selection(in_set, criterium)

        in_set = Projection(in_set, projections)
        for arg in named_args:
            if not isinstance(arg, Symbol):
                raise ForbiddenExpressionError(
                    "An expression calls a relation or a function that is "
                    "not a builtin: a relation holds values, it cannot be "
                    "called inside an expression. Join it in the body and "
                    "use the variable of its value, e.g. score(x, v), "
                    "(v > 2) instead of (score(x) > 2)"
                )
        column_names = tuple(
            Constant[ColumnStr](ColumnStr(arg.name), verify_type=False)
            for arg in named_args
        )
        in_set = NameColumns(in_set, column_names)
        return in_set

    @add_match(Constant[bool])
    def translate_truth_value(self, truth_value):
        """⊤ is the relation without columns holding the empty tuple, ⊥ the
        one holding none: the neutral and the absorbing relations of the
        natural join, as ⊤ and ⊥ are of the conjunction."""
        return Constant[AbstractSet[Tuple]](
            NamedRelationalAlgebraFrozenSet.dee() if truth_value.value
            else NamedRelationalAlgebraFrozenSet.dum()
        )

    @add_match(Negation)
    def translate_negation(self, expression):
        if isinstance(expression.formula, Negation):
            return self.walk(expression.formula.formula)

        formula = expression.formula
        if isinstance(formula, FunctionApplication) and isinstance(
            formula.functor, Constant
        ):
            res = FunctionApplication(Constant(not_), (formula,))
            res = self.walk(res)
        else:
            res = Negation(self.walk(expression.formula))
        return res

    @add_match(Disjunction)
    def translate_disjunction(self, expression):
        # as conjunctions: a lone comparison is not translated to a relation
        ra_formulas = self.walk(tuple(
            map(GuaranteeConjunction().walk, expression.formulas)
        ))
        ra_formulas = list(ra_formulas)
        formula = ra_formulas.pop()
        while len(ra_formulas) > 0:
            formula_ = ra_formulas.pop()
            formula = Union(formula_, formula)

        return formula

    @add_match(Conjunction)
    def translate_conjunction(self, expression):
        classified_formulas = self.classify_formulas_obtain_names(expression)

        output = self.process_positive_formulas(classified_formulas)

        # early, for the equalities not to compute on the rows they drop
        output = self.process_negative_formulas(classified_formulas, output)

        while (
            len(classified_formulas["neg_formulas"])
            + len(classified_formulas["destroy_formulas"])
            + len(classified_formulas["selection_formulas"])
            + len(classified_formulas["eq_formulas"])
            + len(classified_formulas["ext_proj_formulas"])
        ) > 0:
            new_output = self.process_destroy_formulas(
                classified_formulas, output
            )

            new_output = self.process_equality_formulas(
                classified_formulas, new_output
            )

            new_output = self.process_extended_projection_formulas(
                classified_formulas, new_output,
                self.definitions_to_negate(classified_formulas)
            )

            new_output = self.process_negative_formulas(
                classified_formulas, new_output
            )

            new_output = self.process_selection_formulas(
                classified_formulas, new_output
            )

            if new_output is output:
                new_output = self.process_extended_projection_formulas(
                    classified_formulas, new_output,
                    classified_formulas["ext_proj_formulas"]
                )

            if new_output is output:
                new_output = self.process_equality_formulas_as_extended_projections(
                    classified_formulas, new_output
                )

            if new_output is output:
                raise self._untranslatable_conjunction_error(
                    expression, classified_formulas["neg_formulas"]
                )
            output = new_output

        return output

    @staticmethod
    def _untranslatable_conjunction_error(expression, neg_formulas):
        """
        Return the error for the conjunction *expression*, that cannot be
        translated: its unbound variables, if it has any, *neg_formulas*
        being the negated formulas left.
        """
        return (
            unbound_variables_error(expression)
            or unsafe_negation_error(expression)
            or (
                NegativeFormulaNotSafeRangeException if neg_formulas
                else CouldNotTranslateConjunctionException
            )(expression)
        )

    @add_match(ExistentialPredicate)
    def translate_existential_predicate(self, expression):
        free_variables = extract_logic_free_variables(expression)
        # as a conjunction: a lone comparison is not translated to a relation
        body = self.walk(GuaranteeConjunction().walk(expression.body))
        return Projection(
            body,
            tuple(str2columnstr_constant(fv.name) for fv in free_variables)
        )

    def classify_formulas_obtain_names(self, expression):
        classified_formulas = {
            "pos_formulas": [],
            "neg_formulas": [],
            "eq_formulas": [],
            "ext_proj_formulas": [],
            "selection_formulas": [],
            "destroy_formulas": [],
            "named_columns": set(),
        }

        for formula in expression.formulas:
            formula = self.walk(formula)
            if isinstance(formula, Constant[bool]):
                formula = self.translate_truth_value(formula)
            if isinstance(formula, Negation):
                classified_formulas["neg_formulas"].append(formula.formula)
            elif isinstance(formula, FunctionApplication):
                self.classify_formulas_obtain_named_function_applications(
                    formula, classified_formulas
                )
            else:
                classified_formulas["pos_formulas"].append(formula)
                if isinstance(formula, Constant):
                    classified_formulas["named_columns"].update(
                        formula.value.columns
                    )
                elif isinstance(formula, RelationalAlgebraOperation):
                    classified_formulas["named_columns"].update(
                        formula.columns()
                    )
        return classified_formulas

    def classify_formulas_obtain_named_function_applications(
        self, formula, classified_formulas
    ):
        if formula.functor == EQ:
            if self.is_column_equal_to_itself(formula):
                pass
            elif not isinstance(formula.args[0], Constant[ColumnStr]):
                # only a column is defined by an equality: else a condition
                classified_formulas["selection_formulas"].append(formula)
            elif isinstance(formula.args[1], (Constant, Symbol)):
                classified_formulas["eq_formulas"].append(formula)
            elif isinstance(formula.args[1], FunctionApplication):
                classified_formulas["ext_proj_formulas"].append(formula)
        elif (
            formula.functor == CONTAINS
            # a set that is no column, as one of the session, is a condition
            and isinstance(formula.args[0], Constant[ColumnStr])
            and self.is_destroy_target(formula.args[1])
        ):
            classified_formulas["destroy_formulas"].append(formula)
        else:
            classified_formulas["selection_formulas"].append(formula)

    @staticmethod
    def is_destroy_target(element):
        """
        Whether the *element* of a ``contains`` names the columns the set
        is exploded into: a column, or a tuple of columns; a constant, or
        a tuple of constants, is an element the set is filtered by.
        """
        return isinstance(element, Constant[ColumnStr]) or (
            isinstance(element, Constant[Tuple])
            and all(isinstance(column, ColumnStr) for column in element.value)
        )

    @staticmethod
    def is_column_equal_to_itself(formula):
        """`x = x`: a constant equal to the column, as in `x = 'x'`, is
        not the column."""
        return (
            isinstance(formula.args[1], Constant[ColumnStr])
            and formula.args[0] == formula.args[1]
        )

    def process_positive_formulas(self, classified_formulas):
        pos_formulas = self.compute_shared_columns(classified_formulas)
        if len(pos_formulas) == 0:
            # An empty conjunction is TRUE
            return Constant[AbstractSet](NamedRelationalAlgebraFrozenSet.dee())
        classified_formulas["pos_formulas"] = pos_formulas
        sources, targets, new_columns = (
            TranslateToNamedRA.split_computed_join_columns(classified_formulas)
        )
        if len(new_columns) == 0:
            return self.natural_join(pos_formulas)
        return self.join_on_computed_columns(sources, targets, new_columns)

    def compute_shared_columns(self, classified_formulas):
        """
        The positive formulas, extended with the columns to join them on.

        A column `x` that several formulas `x == expr` define is computed
        in the join of the positive formulas that bind the columns of each
        `expr`: else `x` would be compared in the product of them all. So
        `expr` is computed for the rows of these formulas, which others
        may restrict further. The formulas used are removed from the
        extended projection formulas.
        """
        pos_formulas = classified_formulas["pos_formulas"]
        formulas = classified_formulas["ext_proj_formulas"]
        definitions = collections.Counter(f.args[0] for f in formulas)
        to_keep = []
        for formula in formulas:
            column, expression = formula.args
            others, related = self.split_formulas_by_columns(
                pos_formulas, get_expression_columns(expression)
            )
            columns = self.formulas_columns(related)
            if (
                related
                and definitions[column] > 1
                and column not in columns
                and get_expression_columns(expression) <= columns
            ):
                pos_formulas = [self.extend_with_columns(
                    self.natural_join(related), columns, {column: expression}
                )] + others
                classified_formulas["named_columns"].add(column)
            else:
                to_keep.append(formula)
        classified_formulas["ext_proj_formulas"] = to_keep
        return pos_formulas

    def natural_join(self, formulas):
        return join_in_chunks(formulas, nary=self.nary_joins)

    def join_on_computed_columns(self, sources, targets, new_columns):
        """
        Join ``targets`` with ``sources`` extended by ``new_columns``.

        ``new_columns`` maps each column bound by ``targets`` to the
        expression computing it from the columns of ``sources``, so the
        natural join is on the computed columns.
        """
        return NaturalJoin(
            self.extend_with_columns(
                self.natural_join(sources),
                self.formulas_columns(sources),
                new_columns,
            ),
            self.natural_join(targets),
        )

    @staticmethod
    def extend_with_columns(relation, columns, new_columns):
        """``relation``, of ``columns``, with those that ``new_columns``
        maps to the expression computing them."""
        return ExtendedProjection(relation, tuple(
            FunctionApplicationListMember(fun_exp, dst_column)
            for dst_column, fun_exp in new_columns.items()
        ) + tuple(
            FunctionApplicationListMember(column, column)
            for column in columns
        ))

    @staticmethod
    def split_computed_join_columns(classified_formulas):
        """
        Find the `x == expr` formulas to compute before a join on `x`.

        Such a formula has `x` bound by some positive formulas, the
        targets, and the columns of `expr` bound by the others, the
        sources. Return the sources, the targets and the map from each
        `x` to its `expr`; the formulas used are removed from the
        extended projection formulas. The map is empty if there is no
        such formula.
        """
        candidates = TranslateToNamedRA.bound_equality_candidates(
            classified_formulas
        )
        sources, targets, candidates = (
            TranslateToNamedRA.computable_candidates(
                classified_formulas["pos_formulas"], candidates
            )
        )
        if len(sources) == 0:
            return sources, targets, {}
        classified_formulas["ext_proj_formulas"] = [
            formula for formula in classified_formulas["ext_proj_formulas"]
            if formula not in candidates.values()
        ]
        return sources, targets, {
            dst_column: formula.args[1]
            for dst_column, formula in candidates.items()
        }

    @staticmethod
    def computable_candidates(pos_formulas, candidates):
        """
        Keep the `x == expr` candidates whose `expr` the sources bind.

        The sources are the positive formulas binding none of the
        candidate columns. Dropping a candidate can turn a target into a
        source, so iterate until no candidate is dropped. Return the
        sources, the targets and the kept candidates.
        """
        while True:
            sources, targets = TranslateToNamedRA.split_formulas_by_columns(
                pos_formulas, candidates
            )
            source_columns = TranslateToNamedRA.formulas_columns(sources)
            computable = {
                dst_column: formula
                for dst_column, formula in candidates.items()
                if get_expression_columns(formula.args[1]) <= source_columns
            }
            if len(computable) == len(candidates):
                return sources, targets, candidates
            candidates = computable

    @staticmethod
    def bound_equality_candidates(classified_formulas):
        """
        Map each bound column `x` to its first `x == expr` formula.
        """
        named_columns = classified_formulas["named_columns"]
        candidates = {}
        for formula in classified_formulas["ext_proj_formulas"]:
            dst_column = formula.args[0]
            if dst_column in named_columns:
                candidates.setdefault(dst_column, formula)
        return candidates

    @staticmethod
    def split_formulas_by_columns(formulas, columns):
        """
        Split ``formulas`` into those not binding ``columns`` and the rest.
        """
        sources = []
        targets = []
        for formula in formulas:
            if TranslateToNamedRA.formula_columns(formula).isdisjoint(columns):
                sources.append(formula)
            else:
                targets.append(formula)
        return sources, targets

    @staticmethod
    def formulas_columns(formulas):
        columns = {}
        for formula in formulas:
            columns.update(
                dict.fromkeys(TranslateToNamedRA.formula_columns(formula))
            )
        return columns.keys()

    @staticmethod
    def formula_columns(formula):
        if isinstance(formula, Constant):
            return set(
                str2columnstr_constant(column)
                for column in formula.value.columns
            )
        return formula.columns()

    @staticmethod
    def process_negative_formulas(classified_formulas, output):
        # Each negation subtracts the rows of the positive formulas, not of
        # the previous difference, that match it: the result is the same,
        # and the expression grows linearly with the negations instead of
        # doubling with each (the previous difference was in both operands)
        positive = output
        named_columns = classified_formulas["named_columns"]
        to_keep = []
        for neg_formula in classified_formulas["neg_formulas"]:
            neg_cols = TranslateToNamedRA.obtain_negative_columns(neg_formula)
            if not neg_cols <= named_columns:
                to_keep.append(neg_formula)
                continue
            if named_columns > neg_cols:
                neg_formula = NaturalJoin(positive, neg_formula)
            output = Difference(output, neg_formula)
        classified_formulas["neg_formulas"] = to_keep
        return output

    @staticmethod
    def obtain_negative_columns(neg_formula):
        if isinstance(neg_formula, Constant):
            neg_cols = set(neg_formula.value.columns)
        elif isinstance(neg_formula, RelationalAlgebraOperation):
            neg_cols = neg_formula.columns()
        if any((col.type is ColumnInt) for col in neg_cols):
            raise NegativeFormulaNotNamedRelationException(neg_formula)
        return neg_cols

    @staticmethod
    def rename_bound_destroy_columns(destination, classified_formulas):
        """
        The *destination* columns of a destroy, those already bound
        replaced by fresh columns that an equality formula constrains to
        the bound ones: a column of the relation is not a destination.
        """
        named_columns = classified_formulas["named_columns"]
        is_tuple = is_leq_informative(destination.type, Tuple)
        columns = (
            tuple(Constant(column) for column in destination.value)
            if is_tuple else (destination,)
        )
        renamed = []
        for column in columns:
            if column in named_columns:
                fresh = str2columnstr_constant(Symbol.fresh().name)
                classified_formulas["eq_formulas"].append(EQ(column, fresh))
                column = fresh
            renamed.append(column)
        if renamed == list(columns):
            return destination
        if not is_tuple:
            return renamed[0]
        return Constant[destination.type](
            tuple(column.value for column in renamed)
        )

    @staticmethod
    def process_destroy_formulas(classified_formulas, output):
        destroy_to_keep = []
        named_columns = classified_formulas["named_columns"]
        for destroy in classified_formulas["destroy_formulas"]:
            if destroy.args[0] in named_columns:
                destination = TranslateToNamedRA.rename_bound_destroy_columns(
                    destroy.args[1], classified_formulas
                )
                output = Destroy(output, destroy.args[0], destination)
                if is_leq_informative(destination.type, Tuple):
                    for arg in destination.value:
                        named_columns.add(Constant(arg))
                else:
                    named_columns.add(destination)
            else:
                destroy_to_keep.append(destroy)
        classified_formulas["destroy_formulas"] = destroy_to_keep
        return output

    @staticmethod
    def process_equality_formulas(classified_formulas, output):
        named_columns = classified_formulas["named_columns"]
        to_keep = []
        for formula in classified_formulas["eq_formulas"]:
            new_output = TranslateToNamedRA.process_equality_formula(
                formula, named_columns, output
            )
            if new_output is output:
                to_keep.append(formula)
            output = new_output
        classified_formulas["eq_formulas"] = to_keep
        return output

    @staticmethod
    def process_equality_formula(formula, named_columns, output):
        left, right = formula.args

        if (
            isinstance(left, Constant[ColumnStr])
            and isinstance(right, Constant)
            and not isinstance(right, Constant[ColumnStr])
        ):
            return TranslateToNamedRA.process_equality_formulas_constant(
                output, left, right, named_columns
            )

        criteria = EQ(left, right)
        if left in named_columns and right in named_columns:
            output = Selection(output, criteria)
        return output

    @staticmethod
    def process_equality_formulas_constant(output, left, right, named_columns):
        if isinstance(output, Constant[AbstractSet]) and output.value.is_dee():
            named_columns.add(left)
            return Constant[AbstractSet[Tuple[right.type]]](
                NamedRelationalAlgebraFrozenSet(
                    (left.value,), [(REBV.walk(right),)]
                )
            )
        elif left in named_columns:
            return Selection(output, EQ(left, right))
        else:
            return output

    @staticmethod
    def process_equality_formulas_as_extended_projections(
        classified_formulas, output
    ):
        named_columns = classified_formulas["named_columns"]
        extended_projections = tuple(
            FunctionApplicationListMember(c, c) for c in named_columns
        )
        stack = list(classified_formulas["eq_formulas"])
        if len(stack) == 0:
            return output
        seen_counts = collections.defaultdict(int)
        conditions = []
        while stack:
            formula = stack.pop()
            if formula.args[0] in named_columns and (
                formula.args[1] in named_columns
                or TranslateToNamedRA.is_col_to_const_equality(formula)
            ):
                # both sides are bound: a condition, selected next round
                conditions.append(formula)
                continue
            seen_counts[formula] += 1
            if seen_counts[formula] > 2:
                raise ForbiddenExpressionError(
                    f"Could not resolve equality {formula}"
                )
            # case y = x where y already in set (create new column x)
            if formula.args[0] in named_columns:
                src, dst = formula.args
            elif (
                # case x = y where y already in set (create new column x)
                formula.args[1] in named_columns
                # case x = C where C is a constant (create new constant col x)
                or TranslateToNamedRA.is_col_to_const_equality(formula)
            ):
                dst, src = formula.args
            else:
                stack.insert(0, formula)
                continue
            extended_projections += (FunctionApplicationListMember(src, dst),)
            named_columns.add(dst)
            seen_counts = collections.defaultdict(int)
        new_output = ExtendedProjection(output, extended_projections)
        classified_formulas["eq_formulas"] = conditions
        return new_output

    @staticmethod
    def is_col_to_const_equality(formula):
        return (
            isinstance(formula.args[0], Constant)
            and formula.args[0].type is ColumnStr
            and isinstance(formula.args[1], Constant)
            and formula.args[1].type is not ColumnStr
        )

    @staticmethod
    def definitions_to_negate(classified_formulas):
        """
        The `x == expr` formulas whose `x` is in a negated formula left,
        all of them if there are none: the others are not to be computed
        on the rows a negation drops.
        """
        columns = set().union(*map(
            TranslateToNamedRA.obtain_negative_columns,
            classified_formulas["neg_formulas"]
        ))
        return [
            formula for formula in classified_formulas["ext_proj_formulas"]
            if not columns or formula.args[0] in columns
        ]

    @staticmethod
    def process_extended_projection_formulas(
        classified_formulas, output, formulas
    ):
        named_columns = classified_formulas["named_columns"]
        new_columns = TranslateToNamedRA.split_extended_projection_formulas(
            classified_formulas, formulas
        )
        if len(new_columns) > 0:
            extended_projections = [
                FunctionApplicationListMember(fun_exp, dst_column)
                for dst_column, fun_exp in new_columns.items()
            ]
            for column in named_columns:
                extended_projections.append(
                    FunctionApplicationListMember(column, column)
                )
            output = ExtendedProjection(output, extended_projections)

        named_columns.update(new_columns)
        return output

    @staticmethod
    def split_extended_projection_formulas(classified_formulas, formulas):
        """
        Split the `x == expr` *formulas* into new columns and filters.

        If `x` is already bound, or is defined by a previous formula of
        this batch, the equality constrains `x` and is moved to the
        selection formulas. If every column of `expr` is bound, `x` is
        returned as a new column mapped to `expr`. Otherwise the formula
        is kept for a later round.
        """
        named_columns = classified_formulas["named_columns"]
        new_columns = {}
        to_keep = []
        for ext_proj in classified_formulas["ext_proj_formulas"]:
            dst_column, fun_exp = ext_proj.args
            if ext_proj not in formulas:
                to_keep.append(ext_proj)
            elif dst_column in named_columns.union(new_columns):
                classified_formulas["selection_formulas"].append(ext_proj)
            elif get_expression_columns(fun_exp).issubset(named_columns):
                new_columns[dst_column] = fun_exp
            else:
                to_keep.append(ext_proj)
        classified_formulas["ext_proj_formulas"] = to_keep
        return new_columns

    @staticmethod
    def process_selection_formulas(classified_formulas, output):
        to_keep = []
        for selection in classified_formulas["selection_formulas"]:
            selection_columns = get_expression_columns(selection)
            if selection_columns.issubset(
                classified_formulas["named_columns"]
            ):
                output = Selection(output, selection)
            else:
                to_keep.append(selection)
        classified_formulas["selection_formulas"] = to_keep
        return output


class TranslateToNamedRAWithNaryJoins(TranslateToNamedRA):
    """The translation of the chase, whose optimisers take n-ary joins."""

    nary_joins = True
