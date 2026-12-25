import functools
import math
import operator

import numpy
import pandas

from nl_expr.config import config
from nl_expr.exceptions import RelationalAlgebraError
from nl_expr.expression_walker import PatternWalker, add_match
from nl_expr.expressions import (
    Constant,
    FunctionApplication,
    Symbol,
    sure_is_not_pattern,
)
from .relational_algebra import (
    BinaryRelationalAlgebraOperation,
    ColumnInt,
    ColumnStr,
    ConcatenateConstantColumn,
    Destroy,
    Difference,
    ExtendedProjection,
    FunctionApplicationListMember,
    GroupByAggregation,
    LeftNaturalJoin,
    NameColumns,
    NAryRelationalAlgebraOperation,
    NaturalJoin,
    NumberColumns,
    Product,
    Projection,
    RelationalAlgebraOperation,
    RelationalAlgebraSolver,
    RenameColumn,
    RenameColumns,
    ReplaceNull,
    Selection,
    UnaryRelationalAlgebraOperation,
    Union,
    eq_,
    int2columnint_constant,
    str2columnstr_constant
)
from nl_expr.utils.orderedset import OrderedSet
from .utils.relational_algebra_set import GroupsFunction

ADD = Constant(operator.add)
MUL = Constant(operator.mul)
SUB = Constant(operator.sub)
LT = Constant(operator.lt)
EQ = Constant(operator.eq)
SUM = Constant(sum)
EXP = Constant(math.exp)
LOG = Constant(math.log)
ONE = Constant[float](1.)
LARGE_NEG = Constant[float](-1e20)


def check_do_not_share_non_prov_col(prov_set_1, prov_set_2):
    shared_columns = set(prov_set_1.non_provenance_columns) & set(
        prov_set_2.non_provenance_columns
    )
    if len(shared_columns) > 0:
        raise RelationalAlgebraError(
            "Provenance sets should not share non-provenance columns. "
            "Shared columns found: {}".format(
                ", ".join(repr(col) for col in shared_columns)
            )
        )


def is_provenance_operation(operation):
    stack = list(operation.unapply())
    while stack:
        stack_element = stack.pop()
        if isinstance(stack_element, ProvenanceAlgebraSet):
            return True
        if isinstance(stack_element, tuple):
            stack += list(stack_element)
        elif isinstance(stack_element, RelationalAlgebraOperation):
            stack += list(stack_element.unapply())
    return False


class ProvenanceAlgebraSet(UnaryRelationalAlgebraOperation):
    def __init__(self, relation, provenance_column):
        self.relation = relation
        self.provenance_column = provenance_column
        self._columns = None
        self._non_provenance_columns = None

    def columns(self):
        if self._columns is None:
            if isinstance(self.relation, Constant):
                columns = OrderedSet(
                    str2columnstr_constant(c) if isinstance(c, str)
                    else int2columnint_constant(c)
                    for c in self.relation.value.columns
                )
            else:
                columns = self.relation.columns()
            self._columns = columns
        return self._columns

    @property
    def non_provenance_columns(self):
        if self._non_provenance_columns is None:
            self._non_provenance_columns = (
                self.columns() - {self.provenance_column}
            )
        return self._non_provenance_columns

    def __repr__(self):
        return (f"RAP[{self.relation}, {self.provenance_column}]")


class NaturalJoinInverse(NaturalJoin):
    def __repr__(self):
        return (
            f"[{self.relation_left}"
            f"INVERSE \N{JOIN}"
            f"{self.relation_right}]"
        )


class Subtraction(BinaryRelationalAlgebraOperation):
    """Probabilistic subtraction of two provenance sets.

    Every tuple of `relation_left` is kept and its provenance becomes
    p_left - p_right, where p_right is 0 for tuples absent from
    `relation_right`. The columns of `relation_right` must be a subset
    of those of `relation_left`.

    It is used to lift P[A AND NOT B] = P[A] - P[A AND B] when A and B
    are not independent.
    """
    def __repr__(self):
        return f"[{self.relation_left} \N{MINUS SIGN}_P {self.relation_right}]"


class Support(UnaryRelationalAlgebraOperation):
    """Tuples of a provenance set, all with provenance 1."""
    def __init__(self, relation):
        self.relation = relation

    def __repr__(self):
        return f"support({self.relation})"


class WeightedNaturalJoin(NAryRelationalAlgebraOperation):
    def __init__(self, relations, weights):
        self.relations = relations
        self.weights = weights

    def __repr__(self):
        return (
            "\N{Greek Capital Letter Sigma}"
            f"_{self.weights}({self.relations})"
        )


class LiftedPlanProjection(UnaryRelationalAlgebraOperation):
    def __init__(self, relation, attributes):
        self.relation = relation
        self.attributes = attributes

    def columns(self):
        return OrderedSet(self.attributes)


class IndependentProjection(LiftedPlanProjection):
    def __repr__(self) -> str:
        if self.attributes is Ellipsis:
            attributes_repr = "..."
        else:
            attributes_repr = ",".join(repr(attr) for attr in self.attributes)
        return "ind-∃-π_[{}]({})".format(attributes_repr, repr(self.relation))


class IndependentProjectionUniversal(LiftedPlanProjection):
    def __repr__(self) -> str:
        if self.attributes is Ellipsis:
            attributes_repr = "..."
        else:
            attributes_repr = ",".join(repr(attr) for attr in self.attributes)
        return "ind-∀-π_[{}]({})".format(attributes_repr, repr(self.relation))


class DisjointProjection(LiftedPlanProjection):
    def __repr__(self) -> str:
        if self.attributes is Ellipsis:
            attributes_repr = "..."
        else:
            attributes_repr = ",".join(repr(attr) for attr in self.attributes)
        return "disj-π_[{}]({})".format(attributes_repr, repr(self.relation))


class ThresholdProjection(LiftedPlanProjection):
    """The probability that at least `k` of the independent events of the
    rows of each group hold: the tail of their Poisson-binomial
    distribution. The rows of a group are independent events when the
    plan is that of a separator variable, as for `IndependentProjection`,
    which is `k = 1`.
    """
    def __init__(self, relation, attributes, k):
        super().__init__(relation, attributes)
        self.k = k

    def __repr__(self) -> str:
        attributes_repr = ",".join(repr(attr) for attr in self.attributes)
        return "≥{}-π_[{}]({})".format(
            self.k, attributes_repr, repr(self.relation)
        )


def probability_of_at_least(probabilities, k):
    """Probability that at least `k` of independent events of the given
    `probabilities` hold, in `O(len(probabilities) * k)` time: `tail[j]`
    is that of at least `j` of the events so far, and a new event of
    probability `p` makes it `(1 - p) tail[j] + p tail[j - 1]`."""
    tail = numpy.zeros(k + 1)
    tail[0] = 1.
    for p in probabilities:
        tail[1:] += p * (tail[:-1] - tail[1:])
    return tail[k]


class SharedRowsProjection(NAryRelationalAlgebraOperation):
    """The probability that at least `k` of events sharing uncertain rows
    hold. The first of the `relations` has the probability of the shared
    rows of each value of the column `shared`, and the others those of the
    events with these rows, for that value: one event for each of these
    relations, or, if there is only one, for each value of its column
    `event`. An event holds if it does for some value of `shared`.
    """
    def __init__(self, relations, attributes, shared, event, k):
        self.relations = relations
        self.attributes = attributes
        self.shared = shared
        self.event = event
        self.k = k

    def columns(self):
        return OrderedSet(self.attributes)

    def __repr__(self) -> str:
        return "≥{}-π_[{}|{}]({})".format(
            self.k, ",".join(repr(attr) for attr in self.attributes),
            self.shared, self.relations
        )


def _with_shared_rows(satisfied, p_shared, p_events):
    """`satisfied[t_1, ..., t_n]` has the probability that exactly the events
    with `t_i = 1` hold, for each value of its last axis. Return it with
    other shared rows, of probability `p_shared`: with them, each event holds
    besides with its probability, independently; without them, none does."""
    given_rows = satisfied * numpy.ones_like(p_shared)
    for i, p in enumerate(p_events):
        if p.any():
            fails, holds = given_rows.swapaxes(0, i)
            holds += p * fails
            fails *= 1 - p
    given_rows *= p_shared
    given_rows += (1 - p_shared) * satisfied
    return given_rows


def _satisfied_by_either(first, second):
    """`satisfied`, as in `_with_shared_rows`, of two independent parts of
    the shared rows together, by `3 ** n` products, all nonnegative: an event
    holds by neither part, by the first, or by the second only."""
    if first.ndim == 1:
        return first * second
    (fails, holds), (fails_too, holds_too) = first, second
    return numpy.stack((
        _satisfied_by_either(fails, fails_too),
        _satisfied_by_either(holds, fails_too + holds_too) +
        _satisfied_by_either(fails, holds_too)
    ))


def _without_shared_rows(n):
    """`satisfied`, as in `_with_shared_rows`, of `n` events before any
    shared row: none holds."""
    satisfied = numpy.zeros((2,) * n + (1,))
    satisfied[(0,) * n] = 1.
    return satisfied


def _at_least(satisfied, k):
    """Probability that at least `k` events hold, for each value of the last
    axis of `satisfied`, which is as in `_with_shared_rows`."""
    counts = numpy.indices(satisfied.shape[:-1], sparse=True)
    return satisfied[sum(counts) >= k].sum(axis=0)


def _at_least_row_by_row(p_shared, p_events, k):
    """`_at_least` of the shared rows of one group, added one at a time. Only
    the events that these rows have take part, not those of other groups."""
    p_events = p_events[p_events.any(axis=1)]
    satisfied = _without_shared_rows(len(p_events))
    for p_row, p in zip(p_shared, p_events.T):
        satisfied = _with_shared_rows(satisfied, p_row, p)
    return _at_least(satisfied, k)


def _numbers_of_values(rows, *columns):
    """For each row, the number, from 0 in order of appearance, of its values
    of the `columns`, a null being a value."""
    return pandas.DataFrame({c: rows[c] for c in columns}).groupby(
        list(columns), sort=False, dropna=False
    ).ngroup().to_numpy()


def probability_of_at_least_sharing_rows(rows, groups, columns, k):
    """Probability that at least `k` of the events of the `rows` hold, for
    each of the `groups`, `groups` being the number of that of each row and
    `columns` those of the shared value, the probability of its shared rows,
    the event and its probability given these rows.

    The shared rows are added one at a time, in `O(2 ** n)` time for each
    event of their group, `n` being the number of these events. For few
    events and many shared rows, those of all the groups are merged by pairs
    instead, in `O(3 ** n)` time for each, `n` counting the events of all
    the groups, but by operations on arrays."""
    value, p_shared, event, p = columns
    values = _numbers_of_values(rows, value, p_shared)
    events = _numbers_of_values(rows, event)
    n, size = events.max() + 1, values.max() + 1
    lines, first, line = numpy.unique(
        groups * size + values, return_index=True, return_inverse=True
    )
    groups = lines // size
    p_shared = numpy.asarray(rows[p_shared], float)[first]
    # A probability can round above 1, where log1p is not defined.
    p = numpy.minimum(numpy.asarray(rows[p], float), 1)
    with numpy.errstate(divide="ignore"):
        p_events = -numpy.expm1(numpy.bincount(
            events * len(lines) + line, numpy.log1p(-p), n * len(lines)
        )).reshape(n, -1)
    if 3 ** n > len(lines) or n > config.getint(
        "PROBABILISTIC_SOLVER", "max_events_merged_by_pairs"
    ):
        starts = numpy.flatnonzero(numpy.diff(groups)) + 1
        return numpy.concatenate([
            _at_least_row_by_row(p_group_shared, p_group_events, k)
            for p_group_shared, p_group_events in zip(
                numpy.split(p_shared, starts),
                numpy.split(p_events, starts, axis=1)
            )
        ])
    satisfied = _with_shared_rows(_without_shared_rows(n), p_shared, p_events)
    while len(groups) > groups[-1] + 1:
        rank = numpy.arange(len(groups)) - numpy.searchsorted(groups, groups)
        kept = rank % 2 == 0
        left = numpy.flatnonzero(~kept) - 1
        satisfied[..., left] = _satisfied_by_either(
            satisfied[..., left], satisfied[..., left + 1]
        )
        satisfied, groups = satisfied[..., kept], groups[kept]
    return _at_least(satisfied, k)


class SharedRowsProjectionSolverMixin(PatternWalker):
    @add_match(
        SharedRowsProjection,
        lambda projection: all(
            isinstance(relation, ProvenanceAlgebraSet)
            for relation in projection.relations
        )
    )
    def shared_rows_projection(self, projection):
        shared_rows, *events = projection.relations
        shared_prov_col, prov_col, event_col = (
            str2columnstr_constant(Symbol.fresh().name) for _ in range(3)
        )
        shared_rows = RenameColumn(
            shared_rows.relation, shared_rows.provenance_column,
            shared_prov_col
        )
        relations = []
        for i, event in enumerate(events):
            relation = NaturalJoin(shared_rows, RenameColumn(
                event.relation, event.provenance_column, prov_col
            ))
            if projection.event is None:
                relation = ConcatenateConstantColumn(
                    relation, event_col, Constant[int](i)
                )
            relations.append(relation)
        columns = (
            projection.shared, shared_prov_col,
            event_col if projection.event is None else projection.event,
            prov_col
        )
        return self.walk(ProvenanceAlgebraSet(
            GroupByAggregation(
                functools.reduce(Union, relations),
                projection.attributes,
                [FunctionApplicationListMember(
                    FunctionApplication(
                        Constant(GroupsFunction(functools.partial(
                            probability_of_at_least_sharing_rows,
                            columns=tuple(c.value for c in columns),
                            k=projection.k
                        ))),
                        columns
                    ),
                    shared_prov_col,
                )],
            ),
            shared_prov_col
        ))


class WeightedNaturalJoinSolverMixin(PatternWalker):
    @add_match(
        WeightedNaturalJoin,
        lambda join_op: all(
            isinstance(relation, ProvenanceAlgebraSet)
            for relation in join_op.relations
        )
    )
    def prov_weighted_join(self, join_op):
        relations = join_op.relations
        weights = join_op.weights

        prov_columns = [
            str2columnstr_constant(Symbol.fresh().name)
            for _ in relations
        ]

        dst_columns = relations[0].non_provenance_columns
        for relation in relations[1:]:
            dst_columns = dst_columns | relation.non_provenance_columns
        dst_columns = tuple(dst_columns)

        relations = [
            ExtendedProjection(
                relation.relation,
                (FunctionApplicationListMember(
                    weight * relation.provenance_column,
                    prov_column
                ),) + tuple(
                    FunctionApplicationListMember(
                        c, c
                    )
                    for c in relation.non_provenance_columns
                )
            )
            for relation, weight, prov_column in
            zip(relations, weights, prov_columns)
        ]

        relation = relations[0]
        for relation_ in relations[1:]:
            relation = NaturalJoin(relation, relation_)

        prov_col = str2columnstr_constant(Symbol.fresh().name)
        dst_prov_expr = sum(prov_columns[1:], prov_columns[0])
        relation = ExtendedProjection(
            relation,
            (FunctionApplicationListMember(
                dst_prov_expr,
                prov_col
            ),) + tuple(
                FunctionApplicationListMember(
                    c, c
                )
                for c in dst_columns
            )
        )

        return self.walk(ProvenanceAlgebraSet(
            relation,
            prov_col
        ))


class IndependentDisjointProjectionsAndUnionMixin(PatternWalker):
    @add_match(IndependentProjection(ProvenanceAlgebraSet, ...))
    def independent_projection(self, proj_op):
        prov_set = proj_op.relation
        prov_col = prov_set.provenance_column
        proj_list = [
            FunctionApplicationListMember(col, col)
            for col in prov_set.non_provenance_columns
        ]
        proj_list_log = proj_list + [
            FunctionApplicationListMember(
                LOG(ONE - prov_col),
                prov_col,
            )
        ]
        proj_list_0 = proj_list + [
            FunctionApplicationListMember(
                LARGE_NEG,
                prov_col,
            )
        ]
        relation_log = ExtendedProjection(
            Selection(prov_set.relation, FunctionApplication(LT, (prov_col, ONE))),
            proj_list_log
        )
        relation_zero = ExtendedProjection(
            Selection(prov_set.relation, FunctionApplication(EQ, (prov_col, ONE))),
            proj_list_0
        )
        relation = Union(relation_log, relation_zero)
        relation = GroupByAggregation(
            relation,
            groupby=proj_op.attributes,
            aggregate_functions=(
                FunctionApplicationListMember(
                    FunctionApplication(Constant(sum), (prov_col,)),
                    prov_col,
                ),
            ),
        )
        proj_list = [
            FunctionApplicationListMember(col, col)
            for col in relation.groupby
        ]
        proj_list.append(
            FunctionApplicationListMember(
               ONE - EXP(prov_col),
               prov_col,
            )
        )

        relation = ExtendedProjection(relation, proj_list)
        return ProvenanceAlgebraSet(relation, prov_col)

    @add_match(IndependentProjectionUniversal(ProvenanceAlgebraSet, ...))
    def independent_projection_universal(self, proj_op):
        prov_set = proj_op.relation
        prov_col = prov_set.provenance_column
        proj_list = [
            FunctionApplicationListMember(col, col)
            for col in prov_set.non_provenance_columns
        ]
        proj_list.append(
            FunctionApplicationListMember(
                LOG(prov_col),
                prov_col,
            )
        )
        relation = ExtendedProjection(prov_set.relation, proj_list)
        relation = GroupByAggregation(
            relation,
            groupby=proj_op.attributes,
            aggregate_functions=(
                FunctionApplicationListMember(
                    FunctionApplication(Constant(sum), (prov_col,)),
                    prov_col,
                ),
            ),
        )
        proj_list = [
            FunctionApplicationListMember(col, col)
            for col in relation.groupby
        ]
        proj_list.append(
            FunctionApplicationListMember(
               EXP(prov_col),
               prov_col,
            )
        )
        relation = ExtendedProjection(relation, proj_list)
        return ProvenanceAlgebraSet(relation, prov_col)

    @add_match(DisjointProjection(ProvenanceAlgebraSet, ...))
    def disjoint_projection(self, proj_op):
        prov_set = proj_op.relation
        prov_col = prov_set.provenance_column
        aggregate_functions = [
            FunctionApplicationListMember(
                FunctionApplication(Constant(sum), (prov_col,)),
                prov_col,
            ),
        ]
        operation = GroupByAggregation(
            prov_set.relation,
            proj_op.attributes,
            aggregate_functions,
        )
        res = ProvenanceAlgebraSet(operation, prov_col)
        return res

    @add_match(ThresholdProjection(ProvenanceAlgebraSet, ..., ...))
    def threshold_projection(self, proj_op):
        prov_col = proj_op.relation.provenance_column
        return ProvenanceAlgebraSet(
            GroupByAggregation(
                proj_op.relation.relation,
                proj_op.attributes,
                [FunctionApplicationListMember(
                    FunctionApplication(
                        Constant(
                            functools.partial(
                                probability_of_at_least, k=proj_op.k
                            )
                        ),
                        (prov_col,)
                    ),
                    prov_col,
                )],
            ),
            prov_col
        )

    @add_match(Union(ProvenanceAlgebraSet, ProvenanceAlgebraSet))
    def union_rap(self, union):
        prov_column_left = union.relation_left.provenance_column
        prov_column_right = union.relation_right.provenance_column
        relation_left = union.relation_left.relation
        relation_right = union.relation_right.relation
        if prov_column_left != prov_column_right:
            relation_right = RenameColumn(
                relation_right,
                prov_column_right,
                prov_column_left,
            )
        columns_to_keep = union.relation_left.non_provenance_columns
        # A column with a different value for each relation keeps a tuple
        # with the same probability in both, two independent events.
        dummy_col = str2columnstr_constant(Symbol.fresh().name)
        relation_left = ConcatenateConstantColumn(
            relation_left, dummy_col, Constant[int](0)
        )
        relation_right = ConcatenateConstantColumn(
            relation_right, dummy_col, Constant[int](1)
        )
        operation = IndependentProjection(
            ProvenanceAlgebraSet(
                Union(relation_left, relation_right),
                prov_column_left
            ),
            columns_to_keep
        )
        return self.walk(operation)


class BuildProvenanceAlgebraSetWalkIntoMixin(PatternWalker):
    @add_match(
        ProvenanceAlgebraSet,
        lambda exp: any(not isinstance(arg, Constant) for arg in exp.unapply())
    )
    def cycle_in_build_provenance_algebra_set(self, expression):
        relation = self.walk(expression.relation)
        provenance_column = self.walk(expression.provenance_column)
        if (
            (relation is not expression.relation) or
            (provenance_column is not expression.provenance_column)
        ):
            return self.walk(
                ProvenanceAlgebraSet(relation, provenance_column)
            )
        else:
            return expression


class ProvenanceSelectionMixin(PatternWalker):
    @add_match(
        Selection(
            ProvenanceAlgebraSet,
            FunctionApplication(
                eq_, (Constant[ColumnInt], Constant[ColumnInt])
            )
        )
    )
    def selection_rap_eq_columnint_columnint(self, selection):
        columns = selection.relation.non_provenance_columns
        formula = selection.formula
        new_formula = FunctionApplication(
            eq_, (
                columns[formula.args[0].value],
                columns[formula.args[1].value],
            )
        )
        return self.walk(
            ProvenanceAlgebraSet(
                Selection(selection.relation.relation, new_formula),
                selection.relation.provenance_column
            )
        )

    @add_match(
        Selection(
            ProvenanceAlgebraSet,
            FunctionApplication(eq_, (Constant[ColumnInt], ...))
        )
    )
    def selection_rap_eq_columnint(self, selection):
        columns = selection.relation.non_provenance_columns
        formula = selection.formula
        new_formula = FunctionApplication(
            eq_, (
                columns[formula.args[0].value],
                formula.args[1]
            )
        )
        new_relation = ProvenanceAlgebraSet(
            Selection(selection.relation.relation, new_formula),
            selection.relation.provenance_column
        )
        return self.walk(new_relation)

    @add_match(
        Selection(ProvenanceAlgebraSet, ...)
    )
    def selection_provenance_set(self, selection):
        res = ProvenanceAlgebraSet(
            Selection(
                selection.relation.relation,
                selection.formula
            ),
            selection.relation.provenance_column
        )
        return self.walk(res)


class ProvenanceColumnManipulationMixin(PatternWalker):
    @add_match(ConcatenateConstantColumn(ProvenanceAlgebraSet, ..., ...))
    def prov_concatenate_constant_column(self, concat_op):
        if concat_op.column_name == concat_op.relation.provenance_column:
            new_prov_col = str2columnstr_constant(Symbol.fresh().name)
            relation = RenameColumn(
                concat_op.relation.relation,
                concat_op.relation.provenance_column,
                new_prov_col,
            )
        else:
            relation = concat_op.relation.relation
            new_prov_col = concat_op.relation.provenance_column

        res = ProvenanceAlgebraSet(
            ConcatenateConstantColumn(
                relation,
                concat_op.column_name,
                concat_op.column_value
            ),
            new_prov_col
        )
        return self.walk(res)

    @add_match(
        NameColumns(ProvenanceAlgebraSet, ...),
        lambda expression: all(
            isinstance(column, Constant[ColumnInt])
            for column in expression.relation.non_provenance_columns
        )
    )
    def name_columns_int_rap(self, expression):
        relation = expression.relation.relation
        rap_column = str2columnstr_constant(Symbol.fresh().name)
        rap_column_index = expression.relation.provenance_column.value
        new_columns_named = (
            expression.column_names[:rap_column_index] +
            (rap_column,) +
            expression.column_names[rap_column_index:]
        )
        new_relation = ProvenanceAlgebraSet(
            NameColumns(
                relation,
                new_columns_named
            ),
            new_columns_named[0]
        )

        return self.walk(new_relation)

    @add_match(NameColumns(ProvenanceAlgebraSet, ...))
    def name_columns_rap(self, expression):
        relation = expression.relation.relation
        columns_to_name = (
            c for c in expression.relation.columns()
            if c != expression.relation.provenance_column
        )
        ne = RenameColumns(
            relation,
            tuple(
                (src, dst)
                for src, dst in zip(
                    columns_to_name, expression.column_names
                )
            )
        )
        return self.walk(ProvenanceAlgebraSet(
            ne,
            expression.relation.provenance_column
        ))

    @add_match(NumberColumns(ProvenanceAlgebraSet, ...))
    def number_columns_rap(self, expression):
        new_columns = (
            (expression.relation.provenance_column,) +
            expression.column_names
        )
        new_expression = ProvenanceAlgebraSet(
            NumberColumns(
                expression.relation.relation,
                new_columns
            ),
            int2columnint_constant(0)
        )
        return self.walk(new_expression)

    @add_match(RenameColumn(ProvenanceAlgebraSet, ..., ...))
    def prov_rename_column(self, rename_column):
        if rename_column.src == rename_column.relation.provenance_column:
            provenance_column = rename_column.dst
        else:
            provenance_column = rename_column.relation.provenance_column
        res = ProvenanceAlgebraSet(
            RenameColumn(
                rename_column.relation.relation,
                rename_column.src,
                rename_column.dst
            ),
            provenance_column
        )
        return self.walk(res)

    @add_match(RenameColumns(ProvenanceAlgebraSet, ...))
    def prov_rename_columns(self, rename_columns):
        res = ProvenanceAlgebraSet(
            RenameColumns(
                rename_columns.relation.relation,
                rename_columns.renames
            ),
            rename_columns.relation.provenance_column
        )
        return self.walk(res)


class ProvenanceExtendedProjectionMixin(PatternWalker):
    """
    Mixin that implements specific cases of extended projections on provenance
    sets for which the semantics are not modified.

    An extended projection on a provenance set is allowed if all the
    non-provenance columns `c` are projected as-is (i.e. `c -> c`), which
    ensures the number of tuples is going to be exactly the same in the
    resulting provenance set, and the provenance label is still going to be
    semantically valid. This is useful in particular for projecting a constant
    column, which can happen when dealing with rules with constant terms or
    variable equalities.

    """
    @add_match(ExtendedProjection(ProvenanceAlgebraSet, ...))
    def prov_extended_projection(self, extended_proj):
        relation = extended_proj.relation
        equality_columns = {
            c.dst_column for c in extended_proj.projection_list
            if c.keeps_its_column()
        }
        if equality_columns != relation.non_provenance_columns:
            raise ValueError("Invalid provenance ExtendedProjection")

        if any(
            proj_list_member.dst_column == relation.provenance_column
            for proj_list_member in extended_proj.projection_list
        ):
            new_prov_col = str2columnstr_constant(Symbol.fresh().name)
            relation = RenameColumn(
                relation,
                relation.provenance_column,
                new_prov_col
            )
        else:
            new_prov_col = relation.provenance_column

        new_proj_list = extended_proj.projection_list + (
            FunctionApplicationListMember(
                fun_exp=new_prov_col, dst_column=new_prov_col
            ),
        )
        return self.walk(ProvenanceAlgebraSet(
                ExtendedProjection(
                    relation.relation, new_proj_list,
                ),
                new_prov_col
        ))


class ProvenanceDestroyMixin(PatternWalker):
    @add_match(Destroy(ProvenanceAlgebraSet, ..., ...))
    def prov_destroy(self, destroy):
        """Each element of a set has the provenance of the row of the set."""
        relation = destroy.relation
        return self.walk(ProvenanceAlgebraSet(
            Destroy(
                relation.relation, destroy.src_column, destroy.dst_column
            ),
            relation.provenance_column
        ))


class ProvenanceSetOperationsMixin(PatternWalker):
    @add_match(Union(ProvenanceAlgebraSet, ProvenanceAlgebraSet))
    def prov_union(self, union_op):
        left = union_op.relation_left
        right = union_op.relation_right
        if left.non_provenance_columns != right.non_provenance_columns:
            raise RelationalAlgebraError(
                "All non-provenance columns must be the same: {} != {}".format(
                    left.non_provenance_columns, right.non_provenance_columns,
                )
            )
        prov_col = left.provenance_column
        result_columns = left.non_provenance_columns
        # move to non-provenance relational algebra
        np_left = left.relation
        np_right = right.relation
        # make the the provenance columns match
        np_right = RenameColumn(
            np_right,
            right.provenance_column,
            prov_col,
        )
        # add a dummy column with different values for each relation
        # this ensures that all the tuples will be part of the result
        dummy_col = str2columnstr_constant(Symbol.fresh().name)
        np_left = ConcatenateConstantColumn(
            np_left, dummy_col, Constant[int](0)
        )
        np_right = ConcatenateConstantColumn(
            np_right, dummy_col, Constant[int](1)
        )
        ra_union_op = Union(np_left, np_right)
        result = ProvenanceAlgebraSet(ra_union_op, prov_col)
        # provenance projection that removes the dummy column and sums the
        # provenance of matching tuples
        result = Projection(result, result_columns)
        return self.walk(result)


class RelationalAlgebraProvenanceExpressionSemringSolverMixin(
    ProvenanceSelectionMixin,
    ProvenanceExtendedProjectionMixin,
    ProvenanceColumnManipulationMixin,
    ProvenanceDestroyMixin,
    ProvenanceSetOperationsMixin,
):
    @add_match(NaturalJoin(
        ProvenanceAlgebraSet, ProvenanceAlgebraSet
    ))
    def prov_naturaljoin(self, naturaljoin):
        return self.walk(self._apply_provenance_join_operation(
            naturaljoin.relation_left,
            naturaljoin.relation_right,
            NaturalJoin,
            self._semiring_mul,
        ))

    def _apply_provenance_join_operation(
        self, left, right, np_op, prov_binary_op
    ):
        res_columns = set(left.columns()) | (
            set(right.columns()) - {right.provenance_column}
        )
        res_columns = tuple(col for col in res_columns)
        res_prov_col = left.provenance_column
        # provenance columns are temporarily renamed for executing the
        # non-provenance operation on the relations
        tmp_left_col = str2columnstr_constant(
            f"{left.provenance_column.value}1"
        )
        tmp_right_col = str2columnstr_constant(
            f"{right.provenance_column.value}2"
        )
        tmp_left = RenameColumn(
            left.relation,
            left.provenance_column,
            tmp_left_col,
        )
        tmp_right = RenameColumn(
            right.relation,
            right.provenance_column,
            tmp_right_col,
        )
        tmp_np_op_args = (tmp_left, tmp_right)
        if np_op is Product:
            tmp_non_prov_result = np_op(tmp_np_op_args)
        elif np_op is NaturalJoin:
            tmp_non_prov_result = np_op(*tmp_np_op_args)
        else:
            raise RelationalAlgebraError(
                "Cannot apply non-provenance operation: {}".format(np_op)
            )
        result = ExtendedProjection(
            tmp_non_prov_result,
            (
                FunctionApplicationListMember(
                    fun_exp=prov_binary_op(tmp_left_col, tmp_right_col),
                    dst_column=res_prov_col,
                ),
            )
            + tuple(
                FunctionApplicationListMember(fun_exp=col, dst_column=col)
                for col in set(res_columns) - {res_prov_col}
            ),
        )
        return ProvenanceAlgebraSet(
            result, res_prov_col
        )

    @add_match(
        Product,
        lambda product: all(
            isinstance(ras, ProvenanceAlgebraSet)
            for ras in product.relations
        )
    )
    def prov_product(self, product):
        rel_res = product.relations[0]
        for relation in product.relations[1:]:
            check_do_not_share_non_prov_col(rel_res, relation)
            rel_res = self._apply_provenance_join_operation(
                rel_res, relation, Product, self._semiring_mul,
            )
        return self.walk(rel_res)

    def _semiring_mul(self, left, right):
        return left * right

    @add_match(
        Projection(ProvenanceAlgebraSet, ...),
        lambda proj: (
            all(
                issubclass(att.type, ColumnInt) for att in proj.attributes
            ) and issubclass(proj.relation.provenance_column.type, ColumnInt)
            and (
                len(proj.attributes) ==
                len(proj.relation.non_provenance_columns)
            )
        )
    )
    def projection_rap_columnint(self, projection):
        columns = projection.relation.non_provenance_columns
        new_attributes = (projection.relation.provenance_column,)
        for att in projection.attributes:
            if issubclass(att.type, ColumnInt):
                att = columns[att.value]
            new_attributes += (att,)
        return self.walk(
            ProvenanceAlgebraSet(
                Projection(
                    projection.relation.relation,
                    new_attributes
                ),
                int2columnint_constant(0)
            )
        )

    @add_match(
        Projection(ProvenanceAlgebraSet, ...),
        lambda proj: (
            all(
                issubclass(att.type, ColumnInt) for att in proj.attributes
            ) and issubclass(proj.relation.provenance_column.type, ColumnInt)
        )
    )
    def projection_rap_columnint_subset(self, projection):
        columns = projection.relation.non_provenance_columns
        new_columns = tuple(str2columnstr_constant(f'col_{i}') for i in range(len(columns)))
        new_attributes = tuple(
            new_columns[a.value] for a in projection.attributes
        )
        new_expression = NumberColumns(
            Projection(
                NameColumns(
                    projection.relation,
                    new_columns
                ),
                new_attributes
            ),
            new_attributes
        )
        return self.walk(new_expression)

    @add_match(
        Projection(ProvenanceAlgebraSet, ...),
        lambda proj: all(
            issubclass(att.type, ColumnStr) for att in proj.attributes
        )
    )
    def projection_rap(self, projection):
        if (
            set(projection.attributes) ==
            projection.relation.non_provenance_columns
        ):
            return self.walk(projection.relation)

        aggregate_functions = (
            FunctionApplicationListMember(
                self._semiring_agg_sum(
                    (projection.relation.provenance_column,)
                ),
                projection.relation.provenance_column
            ),
        )
        operation = GroupByAggregation(
            projection.relation.relation,
            projection.attributes,
            aggregate_functions,
        )

        with sure_is_not_pattern():
            res = self.walk(
                ProvenanceAlgebraSet(
                    operation,
                    projection.relation.provenance_column
                )
            )
        return res

    def _semiring_agg_sum(self, args):
        return FunctionApplication(
            SUM, args, validate_arguments=False, verify_type=False
        )

    @add_match(
        Difference(ProvenanceAlgebraSet, ProvenanceAlgebraSet)
    )
    def difference(self, diff):
        return self._left_join_combine_provenances(
            diff, self._semiring_monus
        )

    @add_match(
        Subtraction(ProvenanceAlgebraSet, ProvenanceAlgebraSet)
    )
    def subtraction(self, subtraction):
        return self._left_join_combine_provenances(subtraction, SUB)

    @add_match(Support(ProvenanceAlgebraSet))
    def support(self, support):
        relation = support.relation
        # A tuple with a null provenance, as that of a difference, is not
        # in the support.
        non_null = Selection(
            relation.relation,
            FunctionApplication(
                Constant(operator.gt),
                (relation.provenance_column, Constant[float](0.))
            )
        )
        return self.walk(ProvenanceAlgebraSet(
            ConcatenateConstantColumn(
                Projection(
                    non_null, tuple(relation.non_provenance_columns)
                ),
                relation.provenance_column,
                ONE
            ),
            relation.provenance_column
        ))

    def _left_join_combine_provenances(self, operation, combine):
        left = operation.relation_left
        right = operation.relation_right
        res_columns = tuple(
            col for col in left.columns()
        )
        res_prov_col = left.provenance_column
        tmp_left_prov_col = str2columnstr_constant(Symbol.fresh().name)
        tmp_right_prov_col = str2columnstr_constant(Symbol.fresh().name)
        tmp_left = RenameColumn(
            left.relation,
            left.provenance_column,
            tmp_left_prov_col,
        )
        tmp_right = RenameColumn(
            right.relation,
            right.provenance_column,
            tmp_right_prov_col,
        )
        tmp_np_op_args = (tmp_left, tmp_right)
        tmp_non_prov_result = LeftNaturalJoin(*tmp_np_op_args)
        tmp_non_prov_result = ReplaceNull(
            tmp_non_prov_result,
            tmp_right_prov_col,
            Constant(0.)
        )
        result = ExtendedProjection(
            tmp_non_prov_result,
            (
                FunctionApplicationListMember(
                    fun_exp=combine(
                        tmp_left_prov_col, tmp_right_prov_col
                    ),
                    dst_column=res_prov_col,
                ),
            )
            + tuple(
                FunctionApplicationListMember(fun_exp=col, dst_column=col)
                for col in set(res_columns) - {res_prov_col}
            ),
        )
        return self.walk(ProvenanceAlgebraSet(
            result, res_prov_col
        ))

    def _semiring_monus(self, left, right):
        return MUL(
            left,
            SUB(Constant(1), right)
        )


class RelationalAlgebraProvenanceCountingSolverMixin(
    RelationalAlgebraProvenanceExpressionSemringSolverMixin,
    PatternWalker
):
    """
    Mixing that walks through relational algebra expressions and
    executes the operations and provenance calculations.

    """

    @add_match(NaturalJoinInverse)
    def prov_naturaljoin_inverse(self, naturaljoin):
        return self.walk(self._apply_provenance_join_operation(
            naturaljoin.relation_left,
            naturaljoin.relation_right,
            NaturalJoin,
            Constant(operator.truediv),
        ))


class RelationalAlgebraProvenanceCountingSolver(
    BuildProvenanceAlgebraSetWalkIntoMixin,
    RelationalAlgebraProvenanceCountingSolverMixin,
    RelationalAlgebraSolver,
):
    pass


class RelationalAlgebraProvenanceExpressionSemringSolver(
    BuildProvenanceAlgebraSetWalkIntoMixin,
    RelationalAlgebraProvenanceExpressionSemringSolverMixin,
    RelationalAlgebraSolver,
):
    pass
