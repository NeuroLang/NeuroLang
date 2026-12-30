import math
import operator
from typing import AbstractSet, Tuple

import numpy
import pytest

from ...datalog.basic_representation import WrappedRelationalAlgebraSet
from nl_expr.exceptions import NeuroLangException
from nl_expr.expressions import Constant, FunctionApplication, Symbol, Unknown
from ...relational_algebra import (
    ColumnInt,
    ColumnStr,
    ConcatenateConstantColumn,
    Destroy,
    EquiJoin,
    ExtendedProjection,
    FunctionApplicationListMember,
    GroupByAggregation,
    Intersection,
    Materialise,
    NameColumns,
    NaturalJoin,
    Product,
    Projection,
    RelationalAlgebraSolver,
    RenameColumn,
    RenameColumns,
    Selection,
    Union,
    eq_,
    str2columnstr_constant
)
from ...utils.relational_algebra_set import (
    ColumnwiseFunction,
    NamedRelationalAlgebraFrozenSet,
    RelationalAlgebraFrozenSet,
)
from ...utils.relational_algebra_set import RelationalAlgebraStringExpression
from ..relational_algebra import (
    EVAL_OP_TO_STR,
    Difference,
    FullOuterNaturalJoin,
    LeftNaturalJoin,
    ReplaceNull,
    _const_relation_type_is_known,
    _get_const_relation_type,
    _infer_relation_type,
    _sort_typed_const_named_relation_tuple_type_args
)

C_ = Constant


@pytest.fixture
def R1():
    return WrappedRelationalAlgebraSet([(i, i * 2) for i in range(10)])


@pytest.fixture
def R2():
    return WrappedRelationalAlgebraSet([(i * 2, i * 3) for i in range(10)])


def test_selection(R1):
    s = Selection(C_(R1), eq_(C_(ColumnInt(0)), C_(0)))
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == R1.selection({0: 0})


def test_selection_columns(R1):
    s = Selection(C_(R1), eq_(C_(ColumnInt(0)), C_(ColumnInt(1))))
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == R1.selection_columns({0: 1})


def test_selection_general(R1):
    gt_ = C_(operator.gt)
    r1_named = NamedRelationalAlgebraFrozenSet(('x', 'y'), R1)
    c = C_[AbstractSet[Tuple[int, int]]](r1_named)
    s = Selection(c, gt_(C_(ColumnStr('x')), C_(5)))
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == r1_named.selection(lambda t: t.x > 5)


def test_selection_by_a_function_of_one_column():
    """A Python function of one column is applied to the column, not to
    each row: a startswith on a relation of 300,000 rows took 4 s."""
    selections = []

    class Relation(NamedRelationalAlgebraFrozenSet):
        def selection(self, select_criteria):
            selections.append(select_criteria)
            return super().selection(select_criteria)

    def starts(prefix: str, label: str) -> bool:
        return label.startswith(prefix)

    relation = Relation(('l', 's'), [('ab', 1), ('ba', 2), ('ac', 3)])
    s = Selection(
        C_[AbstractSet[Tuple[str, int]]](relation),
        C_(starts)(C_('a'), str2columnstr_constant('l'))
    )
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == NamedRelationalAlgebraFrozenSet(
        ('l', 's'), [('ab', 1), ('ac', 3)]
    )
    assert isinstance(selections[0], dict)


def _distance(x, y, cx, cy):
    return numpy.sqrt((x - cx) ** 2 + (y - cy) ** 2)


def test_selection_by_a_columnwise_function():
    """A selection by a function marked ``columnwise``, compared with a
    constant, is computed once on the columns (a ColumnwiseFunction), with
    the rows of the function applied row by row."""
    selections = []

    class Relation(NamedRelationalAlgebraFrozenSet):
        def selection(self, select_criteria):
            selections.append(select_criteria)
            return super().selection(select_criteria)

    columnwise = _distance
    columnwise.columnwise = True

    def row_by_row(x, y, cx, cy):
        return _distance(x, y, cx, cy)

    rows = [(0., 0., 'a'), (3., 4., 'b'), (1., 1., 'c'), (6., 8., 'd')]
    answers = []
    for function in (columnwise, row_by_row):
        selections.clear()
        s = Selection(
            C_[AbstractSet[Tuple[float, float, str]]](
                Relation(('x', 'y', 'n'), rows)
            ),
            C_(operator.le)(
                C_(function)(
                    str2columnstr_constant('x'),
                    str2columnstr_constant('y'), C_(0.), C_(0.)
                ),
                C_(5.),
            ),
        )
        answers.append(RelationalAlgebraSolver().walk(s).value)
        assert isinstance(selections[0], ColumnwiseFunction) is (
            function is columnwise
        )
    assert answers[0] == answers[1] == NamedRelationalAlgebraFrozenSet(
        ('x', 'y', 'n'), rows[:3]
    )


def test_selection_computes_native_conditions_first():
    """The conditions pandas computes are not given to the function of
    another, which is called with the rows they leave only."""
    called_with = []

    def is_even(value):
        called_with.append(value)
        return value % 2 == 0

    x, y = map(str2columnstr_constant, 'xy')
    and_ = C_(operator.and_)
    relation = NamedRelationalAlgebraFrozenSet(
        ('x', 'y'), [(i, i % 3) for i in range(100)]
    )
    s = Selection(
        C_[AbstractSet[Tuple[int, int]]](relation),
        and_(
            and_(C_(operator.lt)(x, C_(10)), C_(is_even)(x)),
            C_(operator.eq)(y, C_(1)),
        ),
    )

    res = RelationalAlgebraSolver().walk(s).value

    assert res == NamedRelationalAlgebraFrozenSet(('x', 'y'), [(4, 1)])
    assert set(called_with) == {1, 4, 7}


@pytest.mark.parametrize("condition, expected", [
    (lambda x, y: C_(operator.lt)(C_(math.log)(x, C_(2)), C_(3)), {1, 4}),
    (lambda x, y: C_(operator.lt)(C_(max)(x, C_(3)), C_(4)), {1}),
    (lambda x, y: C_(operator.ne)(y, C_("a\r\nb")), {4, 8}),
    (lambda x, y: C_(operator.eq)(C_(operator.add)(y, C_("c")), C_("ac")),
     {4}),
])
def test_selection_by_conditions_not_translated_as_they_are(
    condition, expected
):
    """What pandas does not evaluate, as ``log(x, 2)``, is not translated,
    and a text is, whatever its characters."""
    x, y = map(str2columnstr_constant, 'xy')
    rows = [(1, "a\r\nb"), (4, "a"), (8, "b")]
    relation = C_[AbstractSet[Tuple[int, str]]](
        NamedRelationalAlgebraFrozenSet(('x', 'y'), rows)
    )
    formula = condition(x, y)
    by_function = C_(operator.gt)(C_(lambda value: value)(x), C_(0))

    for selection in (
        Selection(relation, formula),
        Selection(relation, C_(operator.and_)(formula, by_function)),
    ):
        res = RelationalAlgebraSolver().walk(selection).value
        assert {row.x for row in res} == expected


def test_extended_projection_by_a_columnwise_function():
    """A projection by a ``columnwise`` function computes the column once
    on the columns; called with a row, the same function gives the row's
    value, as for a backend computing it row by row."""
    columnwise = _distance
    columnwise.columnwise = True
    relation = NamedRelationalAlgebraFrozenSet(
        ('x', 'y'), [(0., 0.), (3., 4.)]
    )
    projection = ExtendedProjection(
        C_[AbstractSet[Tuple[float, float]]](relation),
        (FunctionApplicationListMember(
            C_(operator.mul)(
                C_(columnwise)(
                    str2columnstr_constant('x'),
                    str2columnstr_constant('y'), C_(0.), C_(0.)
                ),
                C_(2.),
            ),
            str2columnstr_constant('d'),
        ),),
    )
    sol = RelationalAlgebraSolver().walk(projection).value
    assert sorted(sol.as_pandas_dataframe().d) == [0., 10.]

    function = ColumnwiseFunction(lambda x, y: x + y, ('x', 'y'))

    class Row:
        x, y = 1, 2

    assert function(Row()) == 3
    assert list(function.of_columns({'x': numpy.array([1, 2]),
                                     'y': numpy.array([3, 4])})) == [4, 6]


def test_projections(R1):
    s = Projection(C_(R1), (C_(ColumnInt(0)),))
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == R1.projection(0)


def test_equijoin(R1, R2):
    s = EquiJoin(
        C_(R1), (C_(ColumnInt(0)),),
        C_(R2), (C_(ColumnInt(0)),)
    )
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == R1.equijoin(R2, [(0, 0)])


def test_naturaljoin(R1, R2):
    r1_named = NamedRelationalAlgebraFrozenSet(('x', 'y'), R1)
    r2_named = NamedRelationalAlgebraFrozenSet(('x', 'z'), R2)
    s = NaturalJoin(
        C_[AbstractSet[Tuple[int, int]]](r1_named),
        C_[AbstractSet[Tuple[int, int]]](r2_named)
    )
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == r1_named.naturaljoin(r2_named)


def test_leftnaturaljoin(R1, R2):
    r1_named = NamedRelationalAlgebraFrozenSet(('x', 'y'), R1)
    r2_named = NamedRelationalAlgebraFrozenSet(('x', 'z'), R2)
    s = LeftNaturalJoin(
        C_[AbstractSet[Tuple[int, int]]](r1_named),
        C_[AbstractSet[Tuple[int, int]]](r2_named)
    )
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == r1_named.left_naturaljoin(r2_named)


def test_fullouterjoin(R1, R2):
    r1_named = NamedRelationalAlgebraFrozenSet(('x', 'y'), R1)
    r2_named = NamedRelationalAlgebraFrozenSet(('x', 'z'), R2)
    s = FullOuterNaturalJoin(
        C_[AbstractSet[Tuple[int, int]]](r1_named),
        C_[AbstractSet[Tuple[int, int]]](r2_named)
    )
    expected = (
        r1_named.left_naturaljoin(r2_named) |
        r2_named.left_naturaljoin(r1_named)
    )
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == expected


def test_union_unnamed():
    r1 = C_[AbstractSet](WrappedRelationalAlgebraSet([(1, 2), (7, 8)]))
    r2 = C_[AbstractSet](WrappedRelationalAlgebraSet([(5, 0), (7, 8)]))
    res = RelationalAlgebraSolver().walk(Union(r1, r2))
    assert res == C_[AbstractSet](
        WrappedRelationalAlgebraSet([(1, 2), (7, 8), (5, 0)])
    )
    assert (
        RelationalAlgebraSolver().walk(
            Union(r1, C_[AbstractSet](WrappedRelationalAlgebraSet()))
        )
        == r1
    )


def test_union_named():
    r1 = C_[AbstractSet](
        NamedRelationalAlgebraFrozenSet(("x", "y"), [
            (1, "a"),
            (2, "b"),
            (3, "a"),
            (3, "b"),
        ])
    )
    r2 = C_[AbstractSet](
        NamedRelationalAlgebraFrozenSet(("x", "y"), [
            (3, "b"),
            (3, "a"),
            (3, "c"),
        ])
    )
    empty = C_[AbstractSet](NamedRelationalAlgebraFrozenSet(('x', 'y'), []))
    res = RelationalAlgebraSolver().walk(Union(r1, r2))
    expected = C_[AbstractSet[Tuple[int, str]]](
        NamedRelationalAlgebraFrozenSet(('x', 'y'), [
            (1, "a"), (2, "b"), (3, "a"), (3, "b"), (3, "c")
        ])
    )
    assert res == expected
    assert RelationalAlgebraSolver().walk(Union(r1, empty)) == r1
    assert RelationalAlgebraSolver().walk(Union(empty, r1)) == r1


def test_intersection_unnamed():
    r1 = C_[AbstractSet](WrappedRelationalAlgebraSet([(1, 2), (7, 8)]))
    r2 = C_[AbstractSet](WrappedRelationalAlgebraSet([(5, 0), (7, 8)]))
    res = RelationalAlgebraSolver().walk(Union(r1, r2))
    assert res == C_[AbstractSet](
        WrappedRelationalAlgebraSet([(1, 2), (7, 8), (5, 0)])
    )
    assert (
        RelationalAlgebraSolver().walk(
            Union(r1, C_[AbstractSet](WrappedRelationalAlgebraSet()))
        )
        == r1
    )


def test_intersection_named():
    r1 = C_[AbstractSet](
        NamedRelationalAlgebraFrozenSet(("x", "y"), [
            (1, "a"),
            (2, "b"),
            (3, "a"),
            (3, "b"),
        ])
    )
    r2 = C_[AbstractSet](
        NamedRelationalAlgebraFrozenSet(("x", "y"), [
            (3, "b"),
            (3, "a"),
            (3, "c"),
        ])
    )
    empty  = C_[AbstractSet](NamedRelationalAlgebraFrozenSet(('x', 'y'), []))
    res = RelationalAlgebraSolver().walk(Intersection(r1, r2))
    expected = C_[AbstractSet[Tuple[int, str]]](
        NamedRelationalAlgebraFrozenSet(('x', 'y'), [(3, "a"), (3, "b")])
    )
    assert res == expected
    assert RelationalAlgebraSolver().walk(Intersection(r1, empty)) == empty
    assert RelationalAlgebraSolver().walk(Intersection(empty, r1)) == empty


def test_product(R1, R2):
    s = Product((C_(R1), C_(R2)))
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == R1.cross_product(R2)

    s = Product((C_(R1), C_(R2), C_(R1)))
    sol = RelationalAlgebraSolver().walk(s).value

    assert sol == R1.cross_product(R2).cross_product(R1)

    s = Product(tuple())
    sol = RelationalAlgebraSolver().walk(s).value
    assert len(sol) == 0


def test_named_columns_projection():
    s = NamedRelationalAlgebraFrozenSet(
        columns=("x", "y"), iterable=[("c", "g"), ("b", "h"), ("a", "a")]
    )

    op = Projection(
        Constant[AbstractSet[Tuple[str, str]]](s), (Constant(ColumnStr("x")),)
    )

    solver = RelationalAlgebraSolver()
    result = solver.walk(op)
    assert result == Constant[AbstractSet[Tuple[str, ]]](
        NamedRelationalAlgebraFrozenSet(
            columns=("x",), iterable=[("c",), ("b",), ("a",)]
        )
    )


def test_name_columns_after_projection():
    r = Constant[AbstractSet](
        RelationalAlgebraFrozenSet([(56, "bonjour"), (42, "second"),])
    )
    r = Projection(r, (Constant(ColumnInt(0)), Constant(ColumnInt(1))))
    r = NameColumns(r, (Constant(ColumnStr("x")), Constant(ColumnStr("n"))))
    solver = RelationalAlgebraSolver()
    result = solver.walk(r).value
    expected = NamedRelationalAlgebraFrozenSet(
        ("x", "n"), [(56, "bonjour"), (42, "second"),],
    )
    assert result == expected
    for tuple_result, tuple_expected in zip(result, expected):
        assert tuple_result == tuple_expected


def test_name_columns_symbolic_column_name():
    symbol_table = {
        Symbol("my_column_name_symbol"): Constant[ColumnStr](
            ColumnStr("a_column_name")
        )
    }
    solver = RelationalAlgebraSolver(symbol_table)
    assert solver.walk(Constant[ColumnStr](ColumnStr("test"))) == Constant[
        ColumnStr
    ](ColumnStr("test"))


def test_const_relation_type_is_known():
    type_ = AbstractSet[Tuple[int, str]]
    values = [(42, "bonjour"), (21, "galaxy")]
    relation = RelationalAlgebraFrozenSet(values)
    assert _const_relation_type_is_known(Constant[type_](relation))
    assert not _const_relation_type_is_known(Constant[AbstractSet](relation))
    assert not _const_relation_type_is_known(
        Constant[AbstractSet[Tuple]](relation)
    )


def test_sort_typed_const_named_relation_tuple_type_args():
    type_ = AbstractSet[Tuple[int, str]]
    sorted_type = AbstractSet[Tuple[str, int]]
    columns = ("b", "a")
    values = [(42, "bonjour"), (21, "galaxy")]
    sorted_named_relation = NamedRelationalAlgebraFrozenSet(
        sorted(columns), [t[::-1] for t in values]
    )
    not_sorted_named_relation = NamedRelationalAlgebraFrozenSet(
        columns, values
    )
    assert (
        _sort_typed_const_named_relation_tuple_type_args(
            Constant[type_](not_sorted_named_relation)
        )
        is sorted_type
    )
    assert (
        _sort_typed_const_named_relation_tuple_type_args(
            Constant[sorted_type](sorted_named_relation)
        )
        is sorted_type
    )


def test_difference_of_named_relations_one_of_a_known_type():
    """A named relation of no known type has its type inferred in the order
    of its columns; the type of another is known in the order of their
    names: both are in the order of the names, so that they unify."""
    left = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(("x", "h"), [(1, "a"), (2, "b")])
    )
    right = Constant[AbstractSet[Tuple[int, str]]](
        NamedRelationalAlgebraFrozenSet(("x", "h"), [(2, "b")])
    )
    solution = RelationalAlgebraSolver().walk(Difference(left, right))
    assert solution.value == NamedRelationalAlgebraFrozenSet(
        ("x", "h"), [(1, "a")]
    )
    assert solution.type == AbstractSet[Tuple[int, str]]


def test_infer_relation_type():
    assert (
        _infer_relation_type(RelationalAlgebraFrozenSet())
        is AbstractSet[Tuple]
    )
    assert (
        _infer_relation_type(RelationalAlgebraFrozenSet([(2, "hello")]))
        is AbstractSet[Tuple[int, str]]
    )


def test_get_const_relation_type():
    type_ = AbstractSet[Tuple[int, str]]
    values = [(42, "bonjour"), (21, "galaxy")]
    columns = ('y', 'z')
    relation = NamedRelationalAlgebraFrozenSet(columns, values)
    assert _get_const_relation_type(Constant[type_](relation)) is type_
    type_ = AbstractSet[Tuple[int, str]]
    sorted_type = AbstractSet[Tuple[str, int]]
    values = [(42, "bonjour"), (21, "galaxy")]
    columns = ('z', 'y')
    relation = NamedRelationalAlgebraFrozenSet(columns, values)
    assert _get_const_relation_type(Constant[type_](relation)) is sorted_type


def test_concatenate_constant_column():
    columns = ("x", "y")
    values = [("a", "b"), ("a", "c")]
    dst_column = Constant(ColumnStr("z"))
    cst = Constant(3)
    exp_columns = ("x", "y", dst_column.value)
    exp_values = list(val + (cst.value,) for val in values)
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(columns, values)
    )
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(exp_columns, exp_values)
    )
    concat_op = ConcatenateConstantColumn(relation, dst_column, cst)
    solver = RelationalAlgebraSolver()
    result = solver.walk(concat_op)
    assert result == expected


def test_concatenate_constant_column_already_existing_column():
    columns = ("x", "y")
    values = [("a", "b"), ("a", "c")]
    dst_column = Constant(ColumnStr("y"))
    cst = Constant(3)
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(columns, values)
    )
    concat_op = ConcatenateConstantColumn(relation, dst_column, cst)
    solver = RelationalAlgebraSolver()
    with pytest.raises(NeuroLangException, match=r"Cannot concatenate"):
        solver.walk(concat_op)


def test_extended_projection_divide_columns():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(50, 100), (20, 80),]
        )
    )
    dst_column = Constant(ColumnStr('z'))
    proj = FunctionApplicationListMember(
        Constant(ColumnStr('y')) / Constant(ColumnStr('x')),
        dst_column
    )
    extended_proj_op = ExtendedProjection(relation, (proj, ))
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("z",), iterable=[(2.0,), (4.0,)]
        )
    )
    solver = RelationalAlgebraSolver()
    result = solver.walk(extended_proj_op)
    assert result == expected


def test_extended_projection_lambda_function():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[(50, 100), (20, 80),]
        )
    )
    lambda_fun = lambda df: (df.x + df.y) / 10.0
    extended_proj_op = ExtendedProjection(
        relation,
        (
            FunctionApplicationListMember(
                Constant(lambda_fun), Constant(ColumnStr("z"))
            ),
            FunctionApplicationListMember(
                Constant(RelationalAlgebraStringExpression("x")),
                Constant(ColumnStr("pomme_de_terre"))
            )
        )
    )
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("z", "pomme_de_terre"),
            iterable=[(15.0, 50), (10.0, 20)]
        )
    )
    solver = RelationalAlgebraSolver()
    result = solver.walk(extended_proj_op)
    assert result == expected


def test_extended_projection_numeric_named_columns():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=(1, "y"), iterable=[(50, 100), (20, 80),]
        )
    )
    extended_proj_op = ExtendedProjection(
        relation,
        (
            FunctionApplicationListMember(
                Constant(ColumnInt(1)),
                Constant(ColumnStr("pomme_de_terre"))
            ),
        )
    )
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("pomme_de_terre",),
            iterable=[(50,), (20,)]
        )
    )
    solver = RelationalAlgebraSolver()
    result = solver.walk(extended_proj_op)
    assert result == expected


def test_extended_projection_other_relation_length():
    r1 = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"), iterable=[("a", 100), ("b", 80)]
        )
    )
    length = 2
    r2 = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("hello",), iterable=[(i,) for i in range(length)]
        )
    )
    proj = FunctionApplicationListMember(
        Constant(ColumnStr("y")) / Constant(len)(r2), Constant(ColumnStr("y"))
    )
    extended_proj_op = ExtendedProjection(r1, (proj, ))
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("y",), iterable=[(50.0,), (40.0,)]
        )
    )
    solver = RelationalAlgebraSolver()
    result = solver.walk(extended_proj_op)
    assert result == expected


def test_groupby_aggregate_sum():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("x", "y", "z"),
            iterable=[(10, 20, 30), (10, 20, 50), (1, 2, 3)],
        )
    )
    agg_op = GroupByAggregation(
        relation,
        (Constant(ColumnStr("x")), Constant(ColumnStr("y"))),
        [
            FunctionApplicationListMember(
                FunctionApplication(Constant(sum), (Constant(ColumnStr("z")),), verify_type=False),
                Constant(ColumnStr("z_sum")),
            )
        ],
    )
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("x", "y", "z_sum"), iterable=[(10, 20, 80), (1, 2, 3)]
        )
    )
    solver = RelationalAlgebraSolver()
    result = solver.walk(agg_op)
    assert result == expected


def test_groupby_aggregate_lambda():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("x", "y", "z"),
            iterable=[(10, 20, 30), (10, 20, 50), (10, 2, 50)],
        )
    )
    custom_lambda = lambda y: min(y) - 2
    agg_op = GroupByAggregation(
        relation,
        (Constant(ColumnStr("x")), Constant(ColumnStr("z"))),
        [
            FunctionApplicationListMember(
                FunctionApplication(
                    Constant(custom_lambda), (Constant(ColumnStr("y")),), verify_type=False
                ),
                Constant(ColumnStr("y_min")),
            )
        ],
    )
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("x", "z", "y_min"), iterable=[(10, 30, 18), (10, 50, 0)]
        )
    )
    solver = RelationalAlgebraSolver()
    result = solver.walk(agg_op)
    assert result == expected


def test_rename_columns():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("a", "b"),
            iterable=[("bonjour", "hello"), ("namaste", "ciao")],
        )
    )
    rename = RenameColumns(
        relation,
        (
            (Constant(ColumnStr("a")), Constant(ColumnStr("d"))),
            (Constant(ColumnStr("b")), Constant(ColumnStr("e"))),
        )
    )
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=("d", "e"),
            iterable=[("bonjour", "hello"), ("namaste", "ciao")],
        )
    )
    solver = RelationalAlgebraSolver()
    result = solver.walk(rename)
    assert result == expected
    with pytest.raises(ValueError):
        rename = RenameColumns(
            relation,
            (
                (str2columnstr_constant("a"), str2columnstr_constant("y")),
                (str2columnstr_constant("a"), str2columnstr_constant("z")),
            ),
        )
        solver.walk(rename)


def test_rename_columns_empty_relation():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(columns=("x", "y"))
    )
    rename = RenameColumns(
        relation, (
            (Constant(ColumnStr("x")), Constant(ColumnStr("z"))),
            (Constant(ColumnStr("y")), Constant(ColumnStr("x"))),
        )
    )
    solver = RelationalAlgebraSolver()
    result = solver.walk(rename)
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(columns=("x", "z"))
    )
    assert result == expected


def test_rename_column_empty_relation():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(columns=("x", "y"))
    )
    rename = RenameColumn(
        relation, Constant(ColumnStr("x")), Constant(ColumnStr("z"))
    )
    solver = RelationalAlgebraSolver()
    result = solver.walk(rename)
    expected = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(columns=("z", "y"))
    )
    assert result == expected


def test_set_destroy():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=['x', 'y', 'z'],
            iterable=[
                (0, 1, frozenset({3, 4})),
                (0, 2, frozenset({5})),
            ]
        )
    )
    expected_relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=['x', 'y', 'z', 'w'],
            iterable=[
                (0, 1, frozenset({3, 4}), 3),
                (0, 1, frozenset({3, 4}), 4),
                (0, 2, frozenset({5}), 5),
            ]
        )
    )

    destroy = Destroy(
        relation,
        Constant(ColumnStr('z')),
        Constant(ColumnStr('w'))
    )

    solver = RelationalAlgebraSolver()
    result = solver.walk(destroy)

    assert result == expected_relation


def test_set_destroy_no_grouping():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=['z'],
            iterable=[
                (frozenset({3, 4}),),
                (frozenset({5}),),
            ]
        )
    )
    expected_relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=['z', 'w'],
            iterable=[
                (frozenset({3, 4}), 3,),
                (frozenset({3, 4}), 4,),
                (frozenset({5}), 5,),
            ]
        )
    )

    destroy = Destroy(
        relation,
        Constant(ColumnStr('z')),
        Constant(ColumnStr('w'))
    )

    solver = RelationalAlgebraSolver()
    result = solver.walk(destroy)

    assert result == expected_relation


def test_set_destroy_multiple_columns():
    relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=['x', 'y', 'z'],
            iterable=[
                (0, 1, frozenset({(3, 4), (4, 5)})),
                (0, 2, frozenset({(5, 6)})),
            ]
        )
    )
    expected_relation = Constant[AbstractSet](
        NamedRelationalAlgebraFrozenSet(
            columns=['x', 'y', 'z', 'v', 'w'],
            iterable=[
                (0, 1, frozenset({(3, 4), (4, 5)}), 3, 4),
                (0, 1, frozenset({(3, 4), (4, 5)}), 4, 5),
                (0, 2, frozenset({(5, 6)}), 5, 6),
            ]
        )
    )

    destroy = Destroy(
        relation,
        Constant(ColumnStr('z')),
        Constant[Tuple[ColumnStr, ColumnStr]](
            (ColumnStr('v'), ColumnStr('w'))
        )
    )

    solver = RelationalAlgebraSolver()
    result = solver.walk(destroy)

    assert result == expected_relation


def test_columns():
    r1 = Symbol('r1')
    r2 = Symbol('r2')
    a = Constant[ColumnStr](ColumnStr('a'))
    b = Constant[ColumnInt](ColumnInt(0))

    rc = NameColumns(r1, (a, b))
    assert rc.columns() == set((a, b))

    rc2 = NameColumns(r2, (b,))
    assert NaturalJoin(rc, rc2).columns() == set((a, b))


def test_numpy_log():
    r = Constant[AbstractSet[Tuple[str, float]]](
        NamedRelationalAlgebraFrozenSet(
            columns=("x", "y"),
            iterable=[
                ("a", 1.0),
                ("b", 2.0),
            ],
        )
    )
    projlist = (
        FunctionApplicationListMember(
            fun_exp=Constant(RelationalAlgebraStringExpression("x")),
            dst_column=Constant(ColumnStr("x")),
        ),
        FunctionApplicationListMember(
            fun_exp=Constant(numpy.log)(Constant(ColumnStr("y"))),
            dst_column=Constant(ColumnStr("z")),
        ),
    )
    op = ExtendedProjection(r, projlist)
    solver = RelationalAlgebraSolver()
    result = solver.walk(op)
    expected = Constant[AbstractSet[Tuple[str, float]]](
        NamedRelationalAlgebraFrozenSet(
            iterable={
                ("a", 0.0),
                ("b", numpy.log(2.0)),
            },
            columns=("x", "z"),
        )
    )
    assert result == expected


def test_aggregation_translation():
    x = Constant(ColumnStr("x"))
    np_max = Constant(numpy.max, auto_infer_type=False)
    np_exp = Constant(numpy.exp, auto_infer_type=False)
    fun_exp = np_max(np_exp(x + Constant(2)))
    solver = RelationalAlgebraSolver()
    result = solver._saw.walk(fun_exp)
    expected = Constant(RelationalAlgebraStringExpression("max(exp((x + 2)))"))
    assert result == expected


def test_evaluatable_function_applications():
    x = Constant(ColumnStr("x"))
    for fun in EVAL_OP_TO_STR:
        fun_exp = Constant(fun)(x + Constant(2))
        solver = RelationalAlgebraSolver()
        result = solver._saw.walk(fun_exp)
        expected = Constant(
            RelationalAlgebraStringExpression(
                "{}((x + 2))".format(EVAL_OP_TO_STR[fun])
            )
        )
        assert result == expected


def test_materialise_evaluates_its_relation():
    r1 = Constant(NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(1, "a"), (2, "b")]
    ))
    r2 = Constant(NamedRelationalAlgebraFrozenSet(
        ("y", "z"), [("a", 3), ("c", 4)]
    ))
    join = NaturalJoin(r1, r2)
    materialised = Materialise(join)

    assert materialised.columns() == join.columns()
    result = RelationalAlgebraSolver().walk(materialised)
    assert result == RelationalAlgebraSolver().walk(join)


def test_replace_null_in_an_empty_relation():
    """An empty relation is typed AbstractSet[Tuple], without the types of
    its columns."""
    a, b = ColumnStr("a"), ColumnStr("b")
    relation = C_[AbstractSet[Tuple]](
        NamedRelationalAlgebraFrozenSet((a, b), [])
    )
    result = RelationalAlgebraSolver().walk(
        ReplaceNull(relation, C_[ColumnStr](b), C_[float](0.))
    )
    assert result.value.is_empty()
    assert result.value.columns == (a, b)


def test_replace_null_in_an_empty_relation_without_columns():
    relation = C_[AbstractSet[Tuple]](NamedRelationalAlgebraFrozenSet((), []))
    result = RelationalAlgebraSolver().walk(
        ReplaceNull(relation, C_[ColumnStr](ColumnStr("b")), C_[float](0.))
    )
    assert result.value.is_empty()
    assert result.value.columns == ()


def test_replace_null_of_a_column_that_a_relation_with_rows_lacks():
    relation = C_[AbstractSet[Tuple[int]]](
        NamedRelationalAlgebraFrozenSet(("a",), [(1,)])
    )
    with pytest.raises(ValueError):
        RelationalAlgebraSolver().walk(
            ReplaceNull(relation, C_[ColumnStr](ColumnStr("b")), C_[float](0.))
        )


@pytest.mark.parametrize("operation", ["Difference", "Union", "Intersection"])
def test_the_type_of_a_set_operation_follows_the_columns_of_its_result(
    operation
):
    """The two named relations have their columns in different orders, and
    those of the left one are not sorted: the type of the result is in the
    order of its own columns."""
    op = {"Difference": Difference, "Union": Union,
          "Intersection": Intersection}[operation]
    left = C_[AbstractSet[Tuple[int, str]]](NamedRelationalAlgebraFrozenSet(
        ("x", "h"), [(1, "left"), (2, "right")]
    ))
    right = C_[AbstractSet[Tuple[str, int]]](NamedRelationalAlgebraFrozenSet(
        ("h", "x"), [("right", 2)]
    ))
    result = RelationalAlgebraSolver().walk(op(left, right))
    column_types = {"x": int, "h": str}
    assert result.type == AbstractSet[Tuple[tuple(
        column_types[c] for c in result.value.columns
    )]]


@pytest.mark.parametrize(
    "operation", [NaturalJoin, LeftNaturalJoin, Difference, Union]
)
def test_a_column_of_values_of_several_types(operation):
    """The types of the relations are inferred from a tuple of each, as
    `int` for the column `x` of one and `str` for the other: the column is
    of no known type, and that of the same type in both keeps it."""
    left = C_[AbstractSet[Tuple[int, float]]](
        NamedRelationalAlgebraFrozenSet(("x", "p"), [(1, 0.5), ("b", 0.5)])
    )
    right = C_[AbstractSet[Tuple[str, float]]](
        NamedRelationalAlgebraFrozenSet(("x", "p"), [("b", 0.5), (1, 0.5)])
    )
    result = RelationalAlgebraSolver().walk(operation(left, right))
    expected = {
        NaturalJoin: [(1, 0.5), ("b", 0.5)],
        LeftNaturalJoin: [(1, 0.5), ("b", 0.5)],
        Difference: [],
        Union: [(1, 0.5), ("b", 0.5)],
    }[operation]
    assert result.value == NamedRelationalAlgebraFrozenSet(
        ("x", "p"), expected
    )
    assert result.type == AbstractSet[Tuple[Unknown, float]]


def test_a_constant_tuple_is_one_value():
    """Not the values of as many rows as it has elements."""
    x, y = C_(ColumnStr("x")), C_(ColumnStr("y"))
    pair = C_(("a", "b"))
    relation = C_[AbstractSet[Tuple[str]]](
        NamedRelationalAlgebraFrozenSet(("x",), [("a",), ("b",)])
    )
    solver = RelationalAlgebraSolver()

    selected = solver.walk(Selection(relation, C_(operator.eq)(x, pair)))
    extended = solver.walk(ExtendedProjection(relation, (
        FunctionApplicationListMember(x, x),
        FunctionApplicationListMember(pair, y),
    )))

    assert selected.value.is_empty()
    assert set(map(tuple, extended.value)) == {
        ("a", ("a", "b")), ("b", ("a", "b"))
    }
