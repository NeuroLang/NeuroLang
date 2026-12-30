import contextlib
import operator
from functools import reduce
from typing import AbstractSet, Tuple

import pytest

from ...datalog.basic_representation import WrappedRelationalAlgebraSet
from nl_expr.expression_walker import ExpressionWalker
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from ...utils.relational_algebra_set import NamedRelationalAlgebraFrozenSet
from ..optimisers import (
    JOIN_CHUNK,
    EliminateTrivialProjections,
    FlattenAndReorderJoins,
    GreedyJoinOrdering,
    PushInSelections,
    PushProjectionsDown,
    PushUnnamedSelectionsUp,
    RelationalAlgebraOptimiser,
    RenameOptimizations,
    RewriteSelections,
    SimplifyExtendedProjectionsWithConstants,
    join_in_chunks,
    _estimated_size,
    ra_columns,
    _sort_join_operands
)
from ..relational_algebra import (
    ColumnInt,
    ColumnStr,
    EquiJoin,
    ExtendedProjection,
    FullOuterNaturalJoin,
    FunctionApplicationListMember,
    GroupByAggregation,
    LeftNaturalJoin,
    NameColumns,
    NaryNaturalJoin,
    NaturalJoin,
    NumberColumns,
    Product,
    Projection,
    RelationalAlgebraSolver,
    RenameColumn,
    RenameColumns,
    ReplaceNull,
    Selection,
    eq_,
    int2columnint_constant,
    str2columnstr_constant
)

C_ = Constant
ne = Constant(operator.ne)


@pytest.fixture
def r1():
    return WrappedRelationalAlgebraSet([(i, i * 2) for i in range(10)])


@pytest.fixture
def r2():
    return WrappedRelationalAlgebraSet([(i * 2, i * 3) for i in range(10)])


@pytest.fixture
def rs():
    return Symbol[AbstractSet]('R')


@pytest.fixture
def str_columns():
    return tuple(str2columnstr_constant(n) for n in ('a', 'b', 'c', 'd', 'e'))


def test_selection_reorder(r1):
    raop = RelationalAlgebraOptimiser()
    s = Selection(C_(r1), eq_(C_(ColumnInt(0)), C_(1)))
    assert raop.walk(s) is s

    s1 = Selection(C_(r1), eq_(C_(1), C_(ColumnInt(0))))
    assert raop.walk(s1) == s

    s = Selection(C_(r1), eq_(C_(ColumnInt(0)), C_(ColumnInt(1))))
    assert raop.walk(s) is s

    s1 = Selection(C_(r1), eq_(C_(ColumnInt(1)), C_(ColumnInt(0))))
    assert raop.walk(s1) == s

    s_in = Selection(C_(r1), eq_(C_(ColumnInt(1)), C_(ColumnInt(1))))
    s_out = Selection(s_in, eq_(C_(ColumnInt(0)), C_(ColumnInt(1))))
    assert raop.walk(s_out) is s_out

    s_in1 = Selection(C_(r1), eq_(C_(ColumnInt(0)), C_(ColumnInt(1))))
    s_out1 = Selection(s_in1, eq_(C_(ColumnInt(1)), C_(ColumnInt(1))))
    assert raop.walk(s_out1) == s_out


def test_push_selection_equijoins(r1, r2):
    raop = RelationalAlgebraOptimiser()
    s2 = Selection(
        EquiJoin(
            C_(r1), (C_(ColumnInt(0)),),
            C_(r2), (C_(ColumnInt(0)),)
        ),
        eq_(C_(ColumnInt(0)), C_(1))
    )
    s2_res = EquiJoin(
        Selection(
            C_(r1),
            eq_(C_(ColumnInt(0)), C_(1))
        ),
        (C_(ColumnInt(0)),),
        C_(r2), (C_(ColumnInt(0)),)
    )

    assert raop.walk(s2) == s2_res

    s2 = Selection(
        EquiJoin(
            C_(r1), (C_(ColumnInt(0)),),
            C_(r2), (C_(ColumnInt(0)),)
        ),
        eq_(C_(ColumnInt(2)), C_(1))
    )
    s2_res = EquiJoin(
        C_(r1),
        (C_(ColumnInt(0)),),
        Selection(
            C_(r2),
            eq_(C_(ColumnInt(0)), C_(1))
        ),
        (C_(ColumnInt(0)),)
    )

    assert raop.walk(s2) == s2_res

    s2 = Selection(
        EquiJoin(
            C_(r1), (C_(ColumnInt(0)),),
            C_(r2), (C_(ColumnInt(0)),)
        ),
        eq_(C_(ColumnInt(0)), C_(ColumnInt(1)))
    )
    s2_res = EquiJoin(
        Selection(
            C_(r1),
            eq_(C_(ColumnInt(0)), C_(ColumnInt(1)))
        ),
        (C_(ColumnInt(0)),),
        C_(r2),
        (C_(ColumnInt(0)),)
    )

    assert raop.walk(s2) == s2_res

    s2 = Selection(
        EquiJoin(
            C_(r1), (C_(ColumnInt(0)),),
            C_(r2), (C_(ColumnInt(0)),)
        ),
        eq_(C_(ColumnInt(2)), C_(ColumnInt(3)))
    )
    s2_res = EquiJoin(
        C_(r1),
        (C_(ColumnInt(0)),),
        Selection(
            C_(r2),
            eq_(C_(ColumnInt(0)), C_(ColumnInt(1)))
        ),
        (C_(ColumnInt(0)),)
    )

    assert raop.walk(s2) == s2_res

    s2 = Selection(
        EquiJoin(
            C_(r1), (C_(ColumnInt(0)),),
            C_(r2), (C_(ColumnInt(0)),)
        ),
        eq_(C_(ColumnInt(1)), C_(ColumnInt(2)))
    )
    assert raop.walk(s2) == s2


def test_push_and_infer_equijoins(r1, r2):
    raop = RelationalAlgebraOptimiser()
    inner = Product((C_(r1), C_(r2)))
    formula1 = eq_(C_(ColumnInt(0)), C_(ColumnInt(1)))
    s = Selection(inner, formula1)
    assert raop.walk(s) == Product((Selection(C_(r1), formula1), C_(r2)))

    inner = Product((C_(r1), C_(r2)))
    formula2 = eq_(C_(ColumnInt(2)), C_(ColumnInt(3)))
    s = Selection(inner, formula2)
    res = raop.walk(s)
    expected_res = Product((C_(r1), Selection(C_(r2), formula1)))
    assert res == expected_res

    inner = Product((C_(r1), C_(r2)))
    formula3 = eq_(C_(ColumnInt(0)), C_(ColumnInt(3)))
    s = Selection(inner, formula3)
    assert raop.walk(s) == EquiJoin(
        C_(r1),
        (C_(ColumnInt(0)),),
        C_(r2),
        (C_(ColumnInt(1)),),
    )

    inner = Product((C_(r1), C_(r2), C_(r1)))
    formula3 = eq_(C_(ColumnInt(0)), C_(ColumnInt(3)))
    s = Selection(inner, formula3)
    assert raop.walk(s) == Product((
        EquiJoin(
            C_(r1),
            (C_(ColumnInt(0)),),
            C_(r2),
            (C_(ColumnInt(1)),),
        ),
        C_(r1)
    ))

    raop = RelationalAlgebraOptimiser()
    inner = Product((C_(r1), C_(r2)))
    formula4 = eq_(C_(ColumnInt(0)), C_(1))
    s = Selection(inner, formula4)
    assert raop.walk(s) == Product(
        (Selection(C_(r1), formula4), C_(r2))
    )

    raop = RelationalAlgebraOptimiser()
    inner = Product((C_(r1), C_(r2)))
    formula5 = eq_(C_(ColumnInt(2)), C_(1))
    s = Selection(inner, formula5)
    res = raop.walk(s)
    theoretical_res = Product(
        (C_(r1), Selection(C_(r2), formula4))
    )
    assert res == theoretical_res


def test_push_in_selection_of_columns_of_both_join_sides():
    class Opt(PushInSelections, ExpressionWalker):
        pass

    r = Symbol('r')
    a, b = str2columnstr_constant('a'), str2columnstr_constant('b')
    exp = Selection(
        NaturalJoin(NameColumns(r, (a, b)), NameColumns(r, (b, a))),
        eq_(a, b)
    )
    assert Opt().walk(exp) == exp


def test_push_in_optimiser():
    class Opt(PushInSelections, ExpressionWalker):
        pass

    opt = Opt()

    r1 = Symbol('r1')
    r2 = Symbol('r2')
    a = Constant[ColumnStr](ColumnStr('a'))
    b = Constant[ColumnStr](ColumnStr('b'))
    c = Constant[ColumnStr](ColumnStr('c'))
    op = Symbol('op')

    exp1 = NaturalJoin(r1, r2)
    assert opt.walk(exp1) is exp1

    formula = op(a)
    exp2 = Selection(NaturalJoin(RenameColumn(r1, b, a), r2), formula)
    res = opt.walk(exp2)
    exp_res = NaturalJoin(Selection(
        RenameColumn(r1, b, a), formula),
        r2
    )
    assert res == exp_res

    exp3 = Selection(NaturalJoin(r2, RenameColumn(r1, b, a)), formula)
    res = opt.walk(exp3)
    exp_res = NaturalJoin(
        r2,
        Selection(
            RenameColumn(r1, b, a), formula
        )
    )
    assert res == exp_res

    formula = op(a)
    exp4 = Selection(LeftNaturalJoin(RenameColumn(r1, b, a), r2), formula)
    res = opt.walk(exp4)
    exp_res = LeftNaturalJoin(Selection(
        RenameColumn(r1, b, a), formula),
        r2
    )
    assert res == exp_res

    exp5 = Selection(LeftNaturalJoin(r2, RenameColumn(r1, b, a)), formula)
    res = opt.walk(exp5)
    exp_res = LeftNaturalJoin(
        r2,
        Selection(
            RenameColumn(r1, b, a), formula
        )
    )
    assert res == exp_res

    exp6 = Selection(
        ExtendedProjection(
                NameColumns(r1, (c,)),
                (
                    FunctionApplicationListMember(c, a),
                    FunctionApplicationListMember(Constant(1), b)
                )
        ),
        op(a)
    )
    res = opt.walk(exp6)
    exp_res = ExtendedProjection(
        Selection(
            NameColumns(r1, (c,)),
            op(c)
        ),
        (
            FunctionApplicationListMember(c, a),
            FunctionApplicationListMember(Constant(1), b)
        )
    )
    assert res == exp_res

    exp7 = Selection(
        ExtendedProjection(
                NameColumns(r1, (c,)),
                (
                    FunctionApplicationListMember(c, a),
                    FunctionApplicationListMember(Constant(1), b)
                )
        ),
        op(b)
    )
    res = opt.walk(exp7)

    assert res == exp7

    exp8 = Selection(
        GroupByAggregation(
                NameColumns(r1, (a, b)),
                (a,),
                (
                    FunctionApplicationListMember(op, b),
                )
        ),
        op(a)
    )
    res = opt.walk(exp8)

    exp_res = GroupByAggregation(
        Selection(NameColumns(r1, (a, b)), op(a)),
        (a,),
        (
            FunctionApplicationListMember(op, b),
        )
    )

    assert res == exp_res

    exp9 = Selection(
        ReplaceNull(
            NameColumns(r1, (a, b, c)),
            a,
            Constant(1.0)
        ),
        op(a)
    )
    res = opt.walk(exp9)
    assert res == exp9

    exp9 = Selection(
        ReplaceNull(
            NameColumns(r1, (a, b, c)),
            b,
            Constant(1.0)
        ),
        op(a)
    )
    res = opt.walk(exp9)
    exp_res = ReplaceNull(
        Selection(
            NameColumns(r1, (a, b, c)),
            op(a)
        ),
        b,
        Constant(1.0)
    )
    assert res == exp_res

    exp9 = Selection(
        Projection(
            NameColumns(r1, (a, b, c)),
            (a, c)
        ),
        op(a)
    )
    res = opt.walk(exp9)
    exp_res = Projection(
        Selection(
            NameColumns(r1, (a, b, c)),
            op(a)
        ),
        (a, c)
    )
    assert res == exp_res


@pytest.mark.parametrize("left, right", [
    (("a",), ("b",)),
    (("a", "b"), ("b",)),
    (("a", "b"), ("a", "b")),
])
def test_push_in_equality_of_columns_of_both_sides_of_a_join(left, right):
    """
    An equality of a column of each side of a join is pushed in by
    renaming only when each column is of one side alone: a column of both
    sides is joined on, and renaming it loses that join, or, when no
    column is of one side alone, crashed with a ``KeyError``.
    """
    class Opt(PushInSelections, ExpressionWalker):
        pass

    def relation(columns, rows):
        return NameColumns(
            C_[AbstractSet[Tuple[(int,) * len(columns)]]](
                WrappedRelationalAlgebraSet(
                    row[:len(columns)] for row in rows
                )
            ),
            tuple(str2columnstr_constant(c) for c in columns),
        )

    a, b = str2columnstr_constant("a"), str2columnstr_constant("b")
    exp = Selection(
        NaturalJoin(
            relation(left, [(0, 1), (1, 0)]),
            relation(right, [(1, 1)] if len(right) == 1 else [(1, 1), (1, 0)])
        ),
        eq_(a, b)
    )
    solver = RelationalAlgebraSolver()
    assert solver.walk(Opt().walk(exp)) == solver.walk(exp)


def test_eliminate_trivial_projections_optimiser(r1):
    class Opt(EliminateTrivialProjections, ExpressionWalker):
        pass

    opt = Opt()

    rc = Constant(r1)
    exp = Projection(
        rc,
        (Constant[ColumnInt](ColumnInt(0)), Constant[ColumnInt](ColumnInt(1)))
    )

    res = opt.walk(exp)
    assert res is rc

    a = Constant[ColumnStr](ColumnStr('a'))
    b = Constant[ColumnStr](ColumnStr('b'))
    rv = NamedRelationalAlgebraFrozenSet(
        columns=('a', 'b'),
        iterable=r1
    )

    r = C_[AbstractSet[Tuple[int, int]]](rv)

    exp1 = Projection(r, (a, b))
    res1 = opt.walk(exp1)
    assert res1 is r

    r0 = Symbol('r0')
    exp = Projection(Projection(r0, (a, b)), (a,))
    res = opt.walk(exp)
    assert res == Projection(r0, (a,))

    exp = Projection(Projection(r0, (a, b)), (a, b))
    res = opt.walk(exp)
    assert res == Projection(r0, (a, b))

    exp = ExtendedProjection(
        r0,
        (
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(b, b)
        )
    )
    res = opt.walk(exp)
    assert res == Projection(r0, (a, b))

    exp = Projection(exp, (a,))
    res = opt.walk(exp)
    assert res == Projection(r0, (a,))


def test_simple_extended_projection_to_rename(rs, str_columns):
    class Opt(EliminateTrivialProjections, ExpressionWalker):
        pass

    a, b, c, d, _ = str_columns

    exp = ExtendedProjection(
        NameColumns(rs, (a, c)),
        (
            FunctionApplicationListMember(a, b),
            FunctionApplicationListMember(c, d)
        )
    )

    res = Opt().walk(exp)

    assert res == RenameColumns(
        exp.relation,
        (
            (a, b),
            (c, d)
        )
    )

    exp = ExtendedProjection(
        NameColumns(rs, (a, c)),
        (
            FunctionApplicationListMember(a, b),
        )
    )

    res = Opt().walk(exp)

    assert res == res


@pytest.mark.parametrize(
    "join_op",
    [NaturalJoin, LeftNaturalJoin, FullOuterNaturalJoin]
)
def test_composite_extended_projection_join(r1, str_columns, join_op):
    class Opt(SimplifyExtendedProjectionsWithConstants, ExpressionWalker):
        pass

    opt = Opt()

    a, b, c, d, _ = str_columns
    r1 = NameColumns(Constant(r1), (a, b))

    exp = ExtendedProjection(
        join_op(
            ExtendedProjection(
                r1, (
                    FunctionApplicationListMember(Constant(1), c),
                    FunctionApplicationListMember(a, a)
                )
            ),
            r1
        ),
        (
            FunctionApplicationListMember(c + c, d),
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(b, b)
        )
    )

    res = opt.walk(exp)
    if join_op is FullOuterNaturalJoin:
        # The constant of a side that may be null is not moved up.
        assert res == exp
        return
    exp = ExtendedProjection(
        join_op(
            ExtendedProjection(r1, (FunctionApplicationListMember(a, a),)),
            r1),
        (
            FunctionApplicationListMember(
                FunctionApplication(
                    Constant(operator.add),
                    (Constant(1), Constant(1))
                ),
                d
            ),
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(b, b)
        )
    )
    assert res == exp

    exp = ExtendedProjection(
        join_op(
            r1,
            ExtendedProjection(
                r1, (
                    FunctionApplicationListMember(Constant(1), c),
                    FunctionApplicationListMember(a, a)
                )
            )
        ),
        (
            FunctionApplicationListMember(c + c, d),
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(b, b)
        )
    )

    res = opt.walk(exp)
    if join_op is LeftNaturalJoin:
        assert res == exp
        return
    exp = ExtendedProjection(
        join_op(
            r1,
            ExtendedProjection(r1, (FunctionApplicationListMember(a, a),))),
        (
            FunctionApplicationListMember(
                FunctionApplication(
                    Constant(operator.add),
                    (Constant(1), Constant(1))
                ),
                d
            ),
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(b, b)
        )
    )
    assert res == exp


@pytest.mark.parametrize("join_op", [NaturalJoin, LeftNaturalJoin])
def test_composite_extended_projection_constant_join(r1, str_columns, join_op):
    class Opt(SimplifyExtendedProjectionsWithConstants, ExpressionWalker):
        pass

    opt = Opt()

    a, b, c, d, _ = str_columns
    r1 = NameColumns(Constant(r1), (a, b))

    exp = ExtendedProjection(
        join_op(
            ExtendedProjection(
                r1, (
                    FunctionApplicationListMember(Constant(1), c),
                    FunctionApplicationListMember(a, a)
                )
            ),
            RenameColumns(r1, ((b, c),))
        ),
        (
            FunctionApplicationListMember(c + c, d),
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(b, b)
        )
    )

    res = opt.walk(exp)
    exp = ExtendedProjection(
        join_op(
            ExtendedProjection(r1, (FunctionApplicationListMember(a, a),)),
            Selection(RenameColumns(r1, ((b, c),)), eq_(c, Constant(1)))
        ),
        (
            FunctionApplicationListMember(
                FunctionApplication(
                    Constant(operator.add),
                    (Constant(1), Constant(1))
                ),
                d
            ),
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(b, b)
        )
    )
    assert res == exp


@pytest.mark.parametrize(
    "join_op",
    [NaturalJoin, LeftNaturalJoin, FullOuterNaturalJoin]
)
def test_composite_extended_projection_function_join(r1, str_columns, join_op):
    class Opt(SimplifyExtendedProjectionsWithConstants, ExpressionWalker):
        pass

    opt = Opt()

    a, b, c, d, _ = str_columns
    r1 = NameColumns(Constant(r1), (a, b))

    exp = ExtendedProjection(
        join_op(
            ExtendedProjection(
                r1, (
                    FunctionApplicationListMember(b + Constant(1), c),
                    FunctionApplicationListMember(a, a)
                )
            ),
            r1
        ),
        (
            FunctionApplicationListMember(c + c, d),
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(b, b)
        )
    )

    res = opt.walk(exp)
    fresh_column = [
        s for s in res.relation.columns()
        if s.value.startswith('fresh')
    ][0]
    exp = ExtendedProjection(
        join_op(
            ExtendedProjection(
                r1,
                (
                    FunctionApplicationListMember(a, a),
                    FunctionApplicationListMember(b, fresh_column),
                )
            ),
            r1
        ),
        (
            FunctionApplicationListMember(
                FunctionApplication(
                    Constant(operator.add),
                    (fresh_column + Constant(1), fresh_column + Constant(1))
                ),
                d
            ),
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(b, b)
        )
    )
    assert res == exp


def test_composite_extended_projection_replacenull(r1, str_columns):
    class Opt(SimplifyExtendedProjectionsWithConstants, ExpressionWalker):
        pass

    opt = Opt()

    a, b, c, _, _ = str_columns
    r1 = NameColumns(Constant(r1), (a, b))

    exp = ReplaceNull(
        ExtendedProjection(
            r1, (
                FunctionApplicationListMember(Constant(1), c),
                FunctionApplicationListMember(a, b)
            )
        ),
        b,
        Constant(1)
    )

    res = opt.walk(exp)
    exp = ExtendedProjection(
        ReplaceNull(
            r1,
            a,
            Constant(1)
        ),
        (
            FunctionApplicationListMember(Constant(1), c),
            FunctionApplicationListMember(a, b)
        )
    )
    assert res == exp


def test_extended_projection_groupby_trivial(r1, str_columns):
    class Opt(SimplifyExtendedProjectionsWithConstants, ExpressionWalker):
        pass

    opt = Opt()

    a, b, c, d, _ = str_columns
    r1 = NameColumns(Constant(r1), (a, b))

    exp = GroupByAggregation(
        ExtendedProjection(
            r1, (
                FunctionApplicationListMember(Constant(1), c),
                FunctionApplicationListMember(a, b)
            )
        ),
        (b,),
        (FunctionApplicationListMember(Constant(sum)(c), d),)
    )

    res = opt.walk(exp)
    exp = GroupByAggregation(
        ExtendedProjection(
            r1, (
                FunctionApplicationListMember(a, b),
            )
        ),
        (b,),
        (FunctionApplicationListMember(Constant(len)(), d),)
    )
    assert res == exp


def test_rename_column_to_rename_columns(rs, str_columns):
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    opt = Opt()

    exp = RenameColumn(rs, str_columns[0], str_columns[1])

    res = opt.walk(exp)

    assert res == RenameColumns(rs, ((str_columns[0], str_columns[1]),))


def test_trivial_rename_columns(rs, str_columns):
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    opt = Opt()

    exp = RenameColumns(rs, tuple())

    res = opt.walk(exp)

    assert res == rs

    exp = RenameColumns(rs, tuple((s, s) for s in str_columns))

    res = opt.walk(exp)

    assert res == rs


def test_nested_rename_columns(rs, str_columns):
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    a, b, c, d, e = str_columns

    opt = Opt()

    exp = RenameColumns(
        RenameColumns(rs, ((a, b), (d, e))),
        ((b, c),)
    )

    res = opt.walk(exp)

    assert res == RenameColumns(rs, ((a, c), (d, e)))


def test_nested_rename_columns_extended_projection(rs, str_columns):
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    a, b, c, d, _ = str_columns

    opt = Opt()

    exp = RenameColumns(
        ExtendedProjection(
            rs,
            (
                FunctionApplicationListMember(a, b),
                FunctionApplicationListMember(Constant(1), c)
            )
        ),
        ((b, c), (c, d))
    )

    res = opt.walk(exp)

    assert res == ExtendedProjection(
        rs,
        (
            FunctionApplicationListMember(a, c),
            FunctionApplicationListMember(Constant(1), d)
        )
    )


def test_nested_rename_columns_groupby_agg(rs, str_columns):
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    a, b, c, _, e = str_columns

    opt = Opt()

    exp = RenameColumns(
        GroupByAggregation(
            rs,
            (a,),
            (
                FunctionApplicationListMember(Constant(sum)(c), b),
            )
        ),
        ((a, e),)
    )

    res = opt.walk(exp)

    assert res == GroupByAggregation(
        RenameColumns(rs, ((a, e),)),
        (e,),
        (
            FunctionApplicationListMember(Constant(sum)(c), b),
        )
    )

    exp = RenameColumns(
        GroupByAggregation(
            rs,
            (a,),
            (FunctionApplicationListMember(Constant(sum)(c), b),)
        ),
        ((a, b), (b, c))
    )

    res = opt.walk(exp)

    assert res == GroupByAggregation(
        RenameColumns(rs, ((a, b),)),
        (b,),
        (
            FunctionApplicationListMember(Constant(sum)(c), c),
        )
    )

    exp = RenameColumns(
        GroupByAggregation(
            rs,
            (a,),
            (FunctionApplicationListMember(Constant(sum)(b), b),)
        ),
        ((a, b), (b, c))
    )

    res = opt.walk(exp)

    assert res == RenameColumns(
        GroupByAggregation(
            rs,
            (a,),
            (FunctionApplicationListMember(Constant(sum)(b), c),)
        ),
        ((a, b),)
    )


def test_rename_name(rs, str_columns):
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    a, b, c, _, _ = str_columns

    opt = Opt()

    exp = RenameColumns(NameColumns(rs, (a, b)), ((a, c), (b, a)))

    res = opt.walk(exp)

    assert res == NameColumns(rs, ((c, a)))


def test_rename_selection(rs, str_columns):
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    a, _, c, _, _ = str_columns

    opt = Opt()

    one = Constant(1)
    two = Constant(2)

    exp = RenameColumns(Selection(rs, eq_(a + two, one)), ((a, c),))

    res = opt.walk(exp)

    assert res == Selection(RenameColumns(rs, ((a, c),)), eq_(c + two, one))


def test_rename_projection(rs, str_columns):
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    a, b, c, _, _ = str_columns

    opt = Opt()

    exp = RenameColumns(Projection(rs, (a, b)), ((a, c),))

    res = opt.walk(exp)

    assert res == Projection(RenameColumns(rs, ((a, c),)), (c, b))


def test_rename_replacenull(rs, str_columns):
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    a, _, c, _, _ = str_columns

    opt = Opt()

    zero = Constant(0)

    exp = RenameColumns(ReplaceNull(rs, a, zero), ((a, c),))

    res = opt.walk(exp)

    assert res == ReplaceNull(RenameColumns(rs, ((a, c),)), c, zero)


def test_nested_selections(rs, str_columns):
    class Opt(RewriteSelections, ExpressionWalker):
        pass

    a, b, _, _, _ = str_columns

    opt = Opt()

    and_ = Constant(operator.and_)
    one = Constant(1)

    exp = Selection(Selection(rs, eq_(a, one)), eq_(b + one, one))

    res = opt.walk(exp)

    assert res == Selection(rs, and_(eq_(a, one), eq_(b + one, one)))


def test_push_unnamed_selections_up(r1):
    raop = RelationalAlgebraOptimiser()
    x = str2columnstr_constant("x")
    y = str2columnstr_constant("y")

    s = NameColumns(
        Selection(C_(r1), eq_(C_(ColumnInt(0)), C_(ColumnInt(1)))),
        (x, y)
    )
    res = Selection(NameColumns(C_(r1), (x, y)), eq_(x, y))
    assert raop.walk(s) == res

    s = NameColumns(
        Selection(C_(r1), eq_(C_(ColumnInt(1)), C_(ColumnInt(0)))),
        (x, y)
    )
    res = Selection(NameColumns(C_(r1), (x, y)), eq_(y, x))
    assert raop.walk(s) == res

    s = Projection(
        Selection(C_(r1), eq_(C_(ColumnInt(1)), C_(0))),
        (C_(ColumnInt(1)),)
    )
    # The column 1 of r1 is the column 0 of the projection.
    res = Selection(
        Projection(C_(r1), (C_(ColumnInt(1)),)), eq_(C_(ColumnInt(0)), C_(0))
    )
    assert raop.walk(s) == res

    s = Projection(
        Selection(C_(r1), eq_(C_(ColumnInt(1)), C_(ColumnInt(0)))),
        (C_(ColumnInt(0)),)
    )
    res = Projection(
        Selection(C_(r1), eq_(C_(ColumnInt(0)), C_(ColumnInt(1)))),
        (C_(ColumnInt(0)),)
    )
    assert raop.walk(s) == res

    s = Projection(
        Selection(C_(r1), eq_(C_(ColumnInt(0)), C_(ColumnInt(1)))),
        (C_(ColumnInt(1)),)
    )
    assert raop.walk(s) == res

    s = Projection(
        Selection(C_(r1), eq_(C_(ColumnInt(1)), C_(ColumnInt(0)))),
        (C_(ColumnInt(0)), C_(ColumnInt(1)))
    )

    res = Selection(
        Projection(C_(r1), (C_(ColumnInt(0)), C_(ColumnInt(1)))),
        eq_(C_(ColumnInt(1)), C_(ColumnInt(0)))
    )

    assert raop.walk(s) == res

    s = Selection(
        Selection(C_(r1), ne(C_(ColumnInt(1)), C_(ColumnInt(2)))),
        eq_(C_(ColumnInt(0)), C_(ColumnInt(1)))
    )

    res = Selection(
        Selection(C_(r1), eq_(C_(ColumnInt(0)), C_(ColumnInt(1)))),
        ne(C_(ColumnInt(0)), C_(ColumnInt(2)))
    )

    assert raop.walk(s) == res


def _has_cross_product(expr):
    """
    Check whether a binary join tree joins operands sharing no column.

    Operands whose columns cannot be computed are not counted as cross
    products.
    """
    if not (hasattr(expr, 'relation_left') and hasattr(expr, 'relation_right')):
        return False
    with contextlib.suppress(Exception):
        lc = ra_columns(expr.relation_left)
        rc = ra_columns(expr.relation_right)
        if len(lc & rc) == 0:
            return True
    return (
        _has_cross_product(expr.relation_left)
        or _has_cross_product(expr.relation_right)
    )


def _named_constant(columns, row):
    """Build a one-row named relation constant with integer columns."""
    return C_[AbstractSet[Tuple[(int,) * len(columns)]]](
        NamedRelationalAlgebraFrozenSet(columns, [row])
    )


def _cross_product_under_projection():
    """
    Build ``π[s1,s5](A(s5) ⋈ B(s1))`` and the constant ``C(s1, s5)``.

    A ⋈ B is a cross product since A and B share no columns.
    """
    A = _named_constant(('s5',), (5,))
    B = _named_constant(('s1',), (1,))
    C = _named_constant(('s1', 's5'), (1, 5))
    proj = Projection(NaturalJoin(A, B), (
        str2columnstr_constant('s1'),
        str2columnstr_constant('s5'),
    ))
    return proj, C


def _optimise_to_fixpoint(expression, max_iterations=10):
    """Apply RelationalAlgebraOptimiser until the plan stops changing."""
    for _ in range(max_iterations):
        prev_repr = repr(expression)
        expression = RelationalAlgebraOptimiser().walk(expression)
        if repr(expression) == prev_repr:
            break
    return expression


def _named_symbol(name, column_names):
    """Build ``NameColumns(Symbol(name), column_names)`` with str columns."""
    return NameColumns(
        Symbol[AbstractSet](name),
        tuple(Constant[ColumnStr](ColumnStr(c)) for c in column_names),
    )


def test_push_projection_into_join_operands(r1, r2, str_columns):
    """
    Check that PushProjectionsDown pushes projections into join operands.

    PushProjectionsDown pushes the projection down into join operands
    and eliminates the outer projection boundary.

    π[b,d](R(a,b)⋈S(c,b)) ⋈ T(b,d)
    → after pipeline: π[b,d](π[b](R)⋈π[b](S)) ⋈ T with column-a pruned
      from R.
    """
    a, b, c, d, _ = str_columns

    # Build π[b,d](R⋈S) ⋈ T(b,d)
    # R(a,b) ⋈ S(c,b) — shared=b, cols={b,d}. Guard: shared={b} ⊆ cols={b,d} ✓
    # T(b,d) shares {b,d} with inner result {a,b,c}. Both ⊆ cols ✓
    r_named = NameColumns(C_(r1), (a, b))
    s_named = NameColumns(C_(r2), (c, b))
    t_named = NameColumns(C_(r2), (b, d))

    proj = Projection(NaturalJoin(r_named, s_named), (b, d))
    tree = NaturalJoin(proj, t_named)

    raop = RelationalAlgebraOptimiser()
    result = raop.walk(tree)

    # Verify no cross products in result — all NaturalJoin children
    # share at least one column after optimisation.
    assert not _has_cross_product(result), (
        "Cross product still present after optimisation"
    )

    # Verify the tree converged to a join of T and of the projection of
    # R⋈S with column a pruned from R. Joins of two operands are not
    # flattened.
    assert type(result).__name__ == "NaturalJoin", (
        "Expected NaturalJoin, got " + type(result).__name__
    )
    inner = result.relation_left
    assert type(inner).__name__ == "Projection"
    assert type(inner.relation).__name__ == "NaturalJoin"
    assert all(
        a not in ra_columns(op)
        for op in (inner.relation.relation_left, inner.relation.relation_right)
    ), "Column a should have been pruned from R"


def test_push_projection_eliminates_cross_product_across_projection():
    """
    Check that pushing projections removes a trapped cross product.

    Integration: PushProjectionIntoJoinOperands + FlattenAndReorderJoins
    eliminates a cross product trapped inside a projection.

    Tree: π[s₁,s₅](A(s₅) ⋈ B(s₁)) ⋈ C(s₁,s₅)
    A⋈B is a cross product (no shared columns).
    C has both columns — absorbing C enables natural joins throughout.
    """
    proj, C = _cross_product_under_projection()
    tree = NaturalJoin(proj, C)  # C can be absorbed (C.columns ⊆ proj.columns)

    curr = _optimise_to_fixpoint(tree)

    assert not _has_cross_product(curr), (
        "Cross product still present after optimisation"
    )


def test_push_projections_down_through_join(r1, str_columns):
    """Check that PushProjectionsDown prunes join inputs with projections."""
    a, b, c, _, _ = str_columns
    # R1 has columns (int, int) → name them a, b
    # R2 has columns (int, int) → name them c, b (shares b)
    r_named = NameColumns(C_(r1), (a, b))
    s_named = NameColumns(C_(r2), (c, b))

    join = NaturalJoin(r_named, s_named)  # natural join on b
    proj = Projection(join, (b, c))        # output needs b, c (drops a from R1)

    pj = PushProjectionsDown()
    result = pj.walk(proj)

    # result should be Projection(NaturalJoin(Projection(R1, (b,)), Projection(R2, (b, c))))
    assert type(result).__name__ == "Projection"
    assert tuple(result.attributes) == (b, c)

    inner = result.relation
    assert type(inner).__name__ == "NaturalJoin"

    left = inner.relation_left
    right = inner.relation_right

    # R1 should be projected to only (b) — column a is dropped
    # R2 should be projected to (b, c) — shared + output columns
    if type(left).__name__ == "Projection":
        r1_proj = left
    else:
        r1_proj = right

    assert type(r1_proj).__name__ == "Projection"
    # The projected attributes for R1: should only contain 'b' (shared column)
    proj_attrs = tuple(c.value for c in r1_proj.attributes)
    assert 'b' in proj_attrs
    assert 'a' not in proj_attrs, (
        "Column 'a' should have been pruned from R1 input"
    )


def test_push_projections_down_full_pipeline():
    """
    Check that the full optimiser pipeline leaves no cross products.

    End-to-end: the full RelationalAlgebraOptimiser pipeline
    (push projections into join operands → flatten/reorder → push projections)
    produces a plan with no cross products.
    """
    # π[s₁,s₅](A⋈B) ⋈ C ⋈ D
    # A⋈B is cross product, C provides s₁/s₅ to join with A/B, D provides s₄
    proj, C = _cross_product_under_projection()
    D = _named_constant(('s4', 's1', 's5'), (4, 1, 5))
    tree = NaturalJoin(NaturalJoin(proj, C), D)

    curr = _optimise_to_fixpoint(tree)

    # At minimum the pipeline should not crash and should eliminate cross
    # products. Projection pushdown is a best-effort optimisation — the
    # exact shape depends on what EliminateTrivialProjections cleans up.
    assert not _has_cross_product(curr), f"Cross product still present:\n{curr!r}"


class GreedyJoinOrderingWalker(GreedyJoinOrdering, ExpressionWalker):
    """GreedyJoinOrdering walking the expressions it does not rewrite."""


def test_greedy_join_ordering_reorders_mixed_product_join():
    """
    Check that greedy join ordering joins shared-column operands first.

    Regression test: GreedyJoinOrdering reorders a mixed Product/NaturalJoin
    chain so operands with shared ColumnStr names are joined first.

    Tree: NaturalJoin(Product(R1[a,b], R2[c,d]), R3[b,c])
    R1 and R2 share no columns → Product.
    R3 shares 'b' with R1 and 'c' with R2.
    After GOO: R1 and R3 should be joined first (share 'b'),
    then R2 (shares 'c' with the result).
    Expected: nested NaturalJoin tree with no bare Product between
    operands that share columns.
    """
    r1_named = _named_symbol('R1', 'ab')
    r2_named = _named_symbol('R2', 'cd')
    r3_named = _named_symbol('R3', 'bc')

    # NaturalJoin(Product(R1[a,b], R2[c,d]), R3[b,c])
    tree = NaturalJoin(Product((r1_named, r2_named)), r3_named)

    opt = GreedyJoinOrderingWalker()
    result = opt.walk(tree)

    # The result must NOT be a bare Product — the cross product should
    # have been eliminated by reordering.
    assert type(result).__name__ != "Product", (
        "Expected join (NaturalJoin), got Product — cross product not eliminated"
    )

    # The result should be a NaturalJoin (nested tree), not NaryNaturalJoin,
    # not Product.
    assert type(result).__name__ == "NaturalJoin", (
        "Expected NaturalJoin, got " + type(result).__name__
    )

    # Verify no cross product remains: walk the tree and check that
    # no Product node exists between operands that share columns.
    def _check_no_product(expr):
        if isinstance(expr, Product):
            # Product is only OK if its operands truly share no columns
            ops = list(expr.relations)
            for i, op_i in enumerate(ops):
                for op_j in ops[i + 1:]:
                    lc = ra_columns(op_i)
                    rc = ra_columns(op_j)
                    assert len(lc & rc) == 0, (
                        f"Cross product between operands that share columns: "
                        f"{lc} ∩ {rc} ≠ ∅"
                    )
        elif isinstance(expr, NaturalJoin):
            _check_no_product(expr.relation_left)
            _check_no_product(expr.relation_right)

    _check_no_product(result)


def test_greedy_join_ordering_preserves_disconnected_product():
    """
    Check that greedy join ordering keeps a disconnected product.

    Regression test: GreedyJoinOrdering must NOT convert a Product of
    two operands with NO shared column names into a NaturalJoin.

    Tree: Product(R1[a,b], R2[c,d])
    R1 and R2 share no columns → must remain Product.
    """
    tree = Product((_named_symbol('R1', 'ab'), _named_symbol('R2', 'cd')))

    opt = GreedyJoinOrderingWalker()
    result = opt.walk(tree)

    # Must remain a Product — no shared columns means no join possible.
    assert type(result).__name__ == "Product", (
        "Expected Product (no shared columns), got " + type(result).__name__
    )


def test_push_projections_down_terminates_when_nothing_to_push():
    """
    Check that the optimiser stops when a projection cannot be pushed.

    In ``π[b](π[b](R(b, g)) ⋈ S(c))`` the left side is already narrowed
    and ``S`` needs no column, so pushing the projection changes nothing.
    PushProjectionsDown used to rebuild an equal expression in that case,
    and together with FlattenAndReorderJoins the walker rewrote the plan
    forever (RecursionError).
    """
    r = _named_constant(("b", "g"), (0, 1))
    s = _named_constant(("c",), (0,))
    t = _named_constant(("f", "a", "c"), (0, 1, 2))
    u = _named_constant(("c", "e", "f"), (2, 3, 0))
    plan = Product((
        Projection(NaturalJoin(r, s), (str2columnstr_constant("b"),)),
        NaturalJoin(
            Projection(
                t,
                (str2columnstr_constant("a"), str2columnstr_constant("f")),
            ),
            u,
        ),
    ))

    optimised = RelationalAlgebraOptimiser().walk(plan)

    expected = RelationalAlgebraSolver().walk(plan).value
    result = RelationalAlgebraSolver().walk(optimised).value
    assert result == expected


def _sized_constant(columns, n_rows):
    """Build a named relation constant with ``n_rows`` distinct rows."""
    return C_[AbstractSet[Tuple[(int,) * len(columns)]]](
        NamedRelationalAlgebraFrozenSet(
            columns, [(i,) * len(columns) for i in range(n_rows)]
        )
    )


def _left_deep_operands(expression):
    """Return the operands of a left-deep NaturalJoin tree in join order."""
    operands = []
    while isinstance(expression, NaturalJoin):
        operands.append(expression.relation_right)
        expression = expression.relation_left
    return [expression] + operands[::-1]


def test_estimated_size_of_wrapped_constants():
    """
    Check the size estimation of constant relations.

    Renames, projections and selections are estimated with the size of
    their input; other expressions and symbols have an unknown size.
    """
    r = _sized_constant(("a", "b"), 7)
    a, b, c = (str2columnstr_constant(n) for n in "abc")
    assert _estimated_size(r) == 7
    assert _estimated_size(Projection(RenameColumn(r, b, c), (a,))) == 7
    assert _estimated_size(Selection(r, eq_(a, C_(1)))) == 7
    assert _estimated_size(_named_symbol("R", "ab")) is None
    assert _estimated_size(NaturalJoin(r, r)) is None


def test_row_count_estimate_does_not_drop_duplicates():
    """Check that the pandas row count estimate does not deduplicate."""
    ras = NamedRelationalAlgebraFrozenSet(("a",), [(1,), (1,), (2,)])
    assert ras.row_count_estimate() == 3
    assert ras.might_have_duplicates
    assert len(ras) == 2


def test_sort_join_operands_prefers_small_connected_operands():
    """
    Check that known sizes drive the greedy order of join operands.

    The operand of the join of two with the fewest rows at most starts the
    order, then the operand whose join with the placed ones has the fewest
    rows at most: ``voxel(x)``, all of whose columns are joined, before
    ``reports(s, x)``, never introducing a cross product. Without sizes
    the order only depends on column overlap.
    """
    reports = _sized_constant(("s", "x"), 50)
    voxel = _sized_constant(("x",), 100)
    labels = _sized_constant(("l", "x"), 5)
    label = _sized_constant(("l",), 2)
    operands = [reports, voxel, labels, label]
    sizes = [50, 100, 5, 2]

    assert _sort_join_operands(operands, sizes) == [
        label, labels, voxel, reports
    ]
    assert _sort_join_operands(operands) == [labels, reports, voxel, label]
    assert _sort_join_operands(operands, [None, None, None, 2]) == (
        _sort_join_operands(operands)
    )


def test_greedy_join_ordering_joins_small_relation_first():
    """
    Check that GreedyJoinOrdering joins the smallest relations first.

    In ``(R(a, b) ⋈ V(b)) ⋈ L(b, c)`` with sizes 50, 100 and 5, the
    small relation ``L`` starts, then ``V``, all of whose columns are
    joined, which keeps at most the 5 rows of ``L``, then ``R``. The result
    of the plan is unchanged.
    """
    r = _sized_constant(("a", "b"), 50)
    v = _sized_constant(("b",), 100)
    l_ = _sized_constant(("b", "c"), 5)
    tree = NaturalJoin(NaturalJoin(r, v), l_)

    result = GreedyJoinOrderingWalker().walk(tree)

    assert _left_deep_operands(result) == [l_, v, r]
    assert (
        RelationalAlgebraSolver().walk(result).value
        == RelationalAlgebraSolver().walk(tree).value
    )
    assert GreedyJoinOrderingWalker().walk(result) is result


def test_greedy_join_ordering_makes_no_join_without_a_common_column():
    """
    Check that the chain of a connected group has a common column at each join.

    In ``w(500), xz(50), x(50), wz(?)`` with the size of the last unknown,
    ``w`` shares no column with ``xz`` and ``x``, which come first: the one
    that shares most columns with all the operands placed, ``wz``, must
    come before it. Else the join has no common column, and if an operand
    has a product inside, as that of an ``|``, the join is made a product
    and ordered again into the same chain, without end.
    """
    tree = Product((
        _sized_constant(("w",), 500),
        _sized_constant(("x", "z"), 50),
        _sized_constant(("x",), 50),
        _named_symbol("S", "wz"),
    ))

    result = GreedyJoinOrderingWalker().walk(tree)

    joins, node = [], result
    while isinstance(node, NaturalJoin):
        joins.append(node)
        node = node.relation_left
    assert all(
        set(ra_columns(join.relation_left))
        & set(ra_columns(join.relation_right))
        for join in joins
    )
    assert GreedyJoinOrderingWalker().walk(result) is result


def test_greedy_join_ordering_unknown_sizes_keep_order():
    """
    Check that joins of relations of unknown size are not reordered.

    Symbols have no known size, and a single known size is not enough to
    compare operands, so the join trees are left untouched.
    """
    tree = NaturalJoin(
        NaturalJoin(_named_symbol("R", "ab"), _named_symbol("V", "b")),
        _named_symbol("L", "bc"),
    )
    assert GreedyJoinOrderingWalker().walk(tree) is tree

    tree = NaturalJoin(
        NaturalJoin(_named_symbol("R", "ab"), _named_symbol("V", "b")),
        _sized_constant(("b", "c"), 5),
    )
    assert GreedyJoinOrderingWalker().walk(tree) is tree


def test_greedy_join_ordering_resolves_symbol_sizes():
    """
    Check that subclasses can resolve the size of symbols.

    Overriding ``resolve_relation`` with a symbol table lookup lets
    GreedyJoinOrdering order joins of symbols by the size of their values.
    """
    table = {
        Symbol[AbstractSet]("R"): _sized_constant(("0", "1"), 50),
        Symbol[AbstractSet]("V"): _sized_constant(("0",), 100),
        Symbol[AbstractSet]("L"): _sized_constant(("0", "1"), 5),
    }

    class SymbolTableJoinOrdering(GreedyJoinOrdering, ExpressionWalker):
        def resolve_relation(self, expression):
            return table.get(expression)

    r = _named_symbol("R", "ab")
    v = _named_symbol("V", "b")
    l_ = _named_symbol("L", "bc")
    tree = NaturalJoin(NaturalJoin(r, v), l_)

    result = SymbolTableJoinOrdering().walk(tree)

    assert _left_deep_operands(result) == [l_, v, r]


def test_greedy_join_ordering_sizes_order_product_components():
    """
    Check that sizes order the joins built when removing a cross product.

    ``Product(A(a), B(b)) ⋈ C(a, b) ⋈ D(b)``: the cross product is
    eliminated and, within the connected group, the smallest operand
    ``D`` starts the join, followed by ``B``, of the same columns, then by
    the smallest connected ones.
    """
    a = _sized_constant(("a",), 40)
    b = _sized_constant(("b",), 30)
    c = _sized_constant(("a", "b"), 20)
    d = _sized_constant(("b",), 3)
    tree = NaturalJoin(NaturalJoin(Product((a, b)), c), d)

    result = GreedyJoinOrderingWalker().walk(tree)

    assert _left_deep_operands(result) == [d, b, c, a]
    assert (
        RelationalAlgebraSolver().walk(result).value
        == RelationalAlgebraSolver().walk(tree).value
    )


def _relation(columns, rows):
    """Build a named relation constant with integer columns."""
    return C_[AbstractSet[Tuple[(int,) * len(columns)]]](
        NamedRelationalAlgebraFrozenSet(columns, rows)
    )


def _same_result(expression, optimised):
    """Check that two plans evaluate to the same relation."""
    solver = RelationalAlgebraSolver()
    return solver.walk(optimised).value == solver.walk(expression).value


def test_push_selection_into_join_of_constants():
    """
    Check that a selection is pushed into the operand holding its column.

    The operands are constant relations, which mention no column.
    """
    class Opt(PushInSelections, ExpressionWalker):
        pass

    left = _relation(("g", "e"), [(0, 1), (1, 1)])
    right = _relation(("g", "f", "c"), [(0, 2, 0), (1, 2, 1)])
    c = str2columnstr_constant("c")
    tree = Selection(NaturalJoin(left, right), eq_(c, C_(0)))

    result = Opt().walk(tree)

    assert result == NaturalJoin(left, Selection(right, eq_(c, C_(0))))
    assert _same_result(tree, result)


def test_rename_not_pushed_below_projection_dropping_its_target():
    """
    Check that a renaming is not pushed where its target column exists.

    The projected relation already has the column ``g`` that ``c`` is
    renamed into.
    """
    class Opt(RenameOptimizations, ExpressionWalker):
        pass

    f, c, g = (str2columnstr_constant(n) for n in "fcg")
    tree = RenameColumn(
        Projection(_relation(("f", "c", "g"), [(0, 1, 2), (1, 0, 0)]), (f, c)),
        c, g
    )

    result = Opt().walk(tree)

    assert result == RenameColumns(tree.relation, ((c, g),))
    assert _same_result(tree, result)


def test_greedy_join_ordering_keeps_projection_not_distributing():
    """
    Check that a projection which does not distribute is kept whole.

    In ``π[e](F(f, g) ⋈ G(g, e)) ⋈ (H(e, f) × K(b))`` the projection drops
    the column ``f`` of ``F`` which ``H`` also has: pushing it onto the
    join operands would join ``F`` and ``H`` on ``f``.
    """
    e = str2columnstr_constant("e")
    left = Projection(
        NaturalJoin(_relation("fg", [(0, 0)]), _relation("ge", [(0, 1)])),
        (e,)
    )
    h = _relation("ef", [(1, 5)])
    k = _relation("b", [(7,)])
    tree = NaturalJoin(left, Product((h, k)))

    result = GreedyJoinOrderingWalker().walk(tree)

    assert result == Product((NaturalJoin(left, h), k))
    assert _same_result(tree, result)


def test_flatten_and_reorder_joins_only_rewrites_nested_joins():
    """
    Check that only nested joins are flattened and reordered.

    A join of two relations is left untouched, a join chain becomes an
    NaryNaturalJoin, which is a fixpoint of the optimiser.
    """
    class Opt(FlattenAndReorderJoins, ExpressionWalker):
        pass

    a = _relation("ab", [(0, 1)])
    b = _relation("bc", [(1, 2)])
    c = _relation("cd", [(2, 3)])
    binary = NaturalJoin(a, b)
    assert Opt().walk(binary) is binary

    chain = NaturalJoin(NaturalJoin(a, b), c)
    result = Opt().walk(chain)
    assert isinstance(result, NaryNaturalJoin)
    assert sorted(map(id, result.relations)) == sorted(map(id, (a, b, c)))
    assert Opt().walk(result) is result
    assert _same_result(chain, result)


class _PushUnnamedSelectionsUp(PushUnnamedSelectionsUp, ExpressionWalker):
    pass


def test_push_selection_above_a_reordering_projection():
    """The columns of the selection are those of the relation, and become
    those of the projection, at their positions in its attributes."""
    c0, c1, c2 = (int2columnint_constant(i) for i in range(3))
    relation = Constant[AbstractSet[Tuple[int, int, int]]](
        WrappedRelationalAlgebraSet([(1, 1, 2), (1, 2, 2)])
    )
    expression = Projection(
        Selection(relation, eq_(c0, c1)), (c1, c2, c0)
    )
    solver = RelationalAlgebraSolver()
    expected = solver.walk(expression).value
    assert set(expected) == {(1, 2, 1)}
    rewritten = _PushUnnamedSelectionsUp().walk(expression)
    assert solver.walk(rewritten).value == expected

    expression = Projection(
        Selection(relation, C_(operator.lt)(c1, c0)), (c1, c0)
    )
    assert _PushUnnamedSelectionsUp().walk(expression) == Selection(
        Projection(relation, (c1, c0)), C_(operator.lt)(c0, c1)
    )


@pytest.mark.parametrize("optimiser, expression", [
    (RenameOptimizations, lambda relation, a, b, formula: Selection(
        NumberColumns(NameColumns(relation, (a, b)), (a, b)), formula
    )),
    (PushUnnamedSelectionsUp, lambda relation, a, b, formula: NameColumns(
        Selection(relation, formula), (a, b)
    )),
])
def test_integer_constant_equal_to_a_column_is_kept(
    optimiser, expression, str_columns
):
    """In σ_{0 = 1}, the integer 1 is equal, as a constant, to the column
    1: renaming the columns of the formula must keep it."""
    class Opt(optimiser, ExpressionWalker):
        pass

    a, b = str_columns[:2]
    relation = C_[AbstractSet[Tuple[int, str]]](
        WrappedRelationalAlgebraSet([(1, "x"), (2, "y"), (1, "y")])
    )
    formula = eq_(int2columnint_constant(0), C_[int](1))
    result = RelationalAlgebraSolver().walk(
        Opt().walk(expression(relation, a, b, formula))
    )
    assert {tuple(row) for row in result.value} == {(1, "x"), (1, "y")}


def test_string_constant_equal_to_its_destination_column_is_computed():
    """In π_{z + 1 → k, 'z' → z}(R(z, y)) ⋈ S(y, w), the constant 'z' is
    equal to the column z: pushing the computed columns above the join
    must still read z + 1 from the column z of R, and leave no other
    column."""
    class Opt(SimplifyExtendedProjectionsWithConstants, ExpressionWalker):
        pass

    y, z, k, w = (str2columnstr_constant(c) for c in "yzkw")
    r = NameColumns(C_[AbstractSet[Tuple[int, str]]](
        WrappedRelationalAlgebraSet([(10, "1"), (20, "2")])
    ), (z, y))
    s = NameColumns(C_[AbstractSet[Tuple[str, str]]](
        WrappedRelationalAlgebraSet([("1", "a"), ("2", "b")])
    ), (y, w))
    expression = NaturalJoin(
        ExtendedProjection(r, (
            FunctionApplicationListMember(z + C_[int](1), k),
            FunctionApplicationListMember(C_[str]("z"), z),
            FunctionApplicationListMember(y, y),
        )),
        s,
    )

    result = RelationalAlgebraSolver().walk(Opt().walk(expression)).value
    assert result == NamedRelationalAlgebraFrozenSet(
        ("k", "z", "y", "w"), [(11, "z", "1", "a"), (21, "z", "2", "b")]
    )


@pytest.mark.parametrize("join_op, constant_on_the_right", [
    (LeftNaturalJoin, True),
    (FullOuterNaturalJoin, True),
    (FullOuterNaturalJoin, False),
])
def test_constant_of_the_null_side_of_an_outer_join(
    str_columns, join_op, constant_on_the_right
):
    """In R ⟕ π_{a, 1 → p}(S), a row of R without a match in S has no
    value for p: moving the constant above the join would give it 1."""
    a, b, p, _, _ = str_columns
    r = NameColumns(C_[AbstractSet[Tuple[int, int]]](
        WrappedRelationalAlgebraSet([(1, 2), (3, 4)])
    ), (a, b))
    s = ExtendedProjection(
        NameColumns(C_[AbstractSet[Tuple[int]]](
            WrappedRelationalAlgebraSet([(1,)])
        ), (a,)),
        (
            FunctionApplicationListMember(a, a),
            FunctionApplicationListMember(C_[float](1.), p),
        )
    )
    join = join_op(r, s) if constant_on_the_right else join_op(s, r)
    expression = ExtendedProjection(join, (
        FunctionApplicationListMember(a, a),
        FunctionApplicationListMember(p, p),
    ))
    class Opt(SimplifyExtendedProjectionsWithConstants, ExpressionWalker):
        pass

    expected = RelationalAlgebraSolver().walk(expression).value
    result = RelationalAlgebraSolver().walk(Opt().walk(expression)).value
    assert result == expected


def test_projection_of_a_join_of_joins_is_ordered_as_one_join():
    """
    Check that a projection of nested joins gives one join ordered by size.

    In ``π[l, s]((((D(l, s) ⋈ C(s)) ⋈ A(f, s)) ⋈ L(f))``, pushing the
    projection into the outer join first hid its join operand, which was
    then never flattened: the large ``D`` and ``A`` were joined before
    the small ``L``.
    """
    d = _sized_constant(("l", "s"), 300)
    c = _sized_constant(("s",), 140)
    a = _sized_constant(("f", "s"), 290)
    small = _sized_constant(("f",), 14)
    tree = Projection(
        NaturalJoin(NaturalJoin(NaturalJoin(d, c), a), small),
        (str2columnstr_constant("l"), str2columnstr_constant("s")),
    )

    result = RelationalAlgebraOptimiser().walk(tree)

    join = result.relation
    assert isinstance(join, NaryNaturalJoin)
    assert join.relations[0] is small
    assert _same_result(tree, result)


def _join_depth(expression):
    """Depth of the nesting of the NaturalJoins of *expression*, iteratively."""
    depth, to_visit = 0, [(expression, 1)]
    while to_visit:
        node, level = to_visit.pop()
        depth = max(depth, level)
        if isinstance(node, NaturalJoin):
            to_visit.append((node.relation_left, level + 1))
            to_visit.append((node.relation_right, level + 1))
    return depth


def _join_operands(expression):
    """Operands of the NaturalJoin tree *expression*, in order, iteratively."""
    operands, to_visit = [], [expression]
    while to_visit:
        node = to_visit.pop()
        if isinstance(node, NaturalJoin):
            to_visit.append(node.relation_right)
            to_visit.append(node.relation_left)
        else:
            operands.append(node)
    return operands


def _joined(operands):
    """The relation the join of the constants *operands* computes."""
    return reduce(
        lambda left, right: left.naturaljoin(right),
        (operand.value for operand in operands)
    )


def _operands_sharing_a_column(n):
    return [_sized_constant(("x", f"y{i}"), 2 + i % 3) for i in range(n)]


def test_join_in_chunks_is_the_left_deep_chain_of_a_few_operands():
    operands = _operands_sharing_a_column(JOIN_CHUNK)
    result = join_in_chunks(operands)
    assert _join_depth(result) == JOIN_CHUNK
    assert _left_deep_operands(result) == operands


def test_join_in_chunks_keeps_a_tree_of_many_operands_shallow():
    operands = _operands_sharing_a_column(300)
    result = join_in_chunks(operands)

    assert _join_operands(result) == operands
    assert _join_depth(result) < 4 * JOIN_CHUNK
    assert not _has_cross_product(result)


def test_join_in_chunks_joins_as_the_chain_does():
    operands = _operands_sharing_a_column(3 * JOIN_CHUNK)
    result = join_in_chunks(operands)

    assert RelationalAlgebraSolver().walk(result).value == _joined(operands)
    assert (
        RelationalAlgebraSolver().walk(RelationalAlgebraOptimiser().walk(
            result
        )).value == _joined(operands)
    )


def test_join_in_chunks_keeps_the_chain_where_chunks_would_be_cross_products():
    """The operands joined to the first one only: no tree but the chain
    joins them without a cross product."""
    centre = _sized_constant(tuple(f"x{i}" for i in range(40)), 3)
    operands = [centre] + [_sized_constant((f"x{i}",), 3) for i in range(40)]
    result = join_in_chunks(operands)

    assert _left_deep_operands(result) == operands
    assert not _has_cross_product(result)


def test_join_in_chunks_keeps_the_chain_around_operands_of_unknown_columns():
    """The columns of a symbol are not known: no chunk is made across it,
    and it does not fail."""
    operands = _operands_sharing_a_column(40)
    operands[20] = Symbol[AbstractSet]("R")
    result = join_in_chunks(operands)

    assert _join_operands(result) == operands
    # (the operands before it joined) ⋈ it, then ⋈ (those after it joined)
    assert result.relation_left.relation_right is operands[20]


def test_greedy_join_ordering_keeps_the_tree_of_many_operands_shallow():
    operands = [
        _sized_constant(("x", f"y{i}"), 3 + (7 * i) % 11) for i in range(100)
    ]
    result = GreedyJoinOrderingWalker().walk(reduce(NaturalJoin, operands))

    assert sorted(map(id, _join_operands(result))) == sorted(map(id, operands))
    assert _join_depth(result) < 4 * JOIN_CHUNK
    assert not _has_cross_product(result)
    assert GreedyJoinOrderingWalker().walk(result) is result


def test_greedy_join_ordering_of_many_operands_joins_as_the_chain_does():
    operands = [
        _sized_constant(("x", f"y{i}"), 3 + (7 * i) % 11)
        for i in range(3 * JOIN_CHUNK)
    ]
    result = GreedyJoinOrderingWalker().walk(reduce(NaturalJoin, operands))

    assert RelationalAlgebraSolver().walk(result).value == _joined(operands)


def _nary_operands(columns):
    return [_sized_constant(c, 3) for c in columns]


def test_join_in_chunks_of_runs_is_a_nary_join_where_asked():
    """A centre joined to leaves that share columns with it only: no binary
    tree of them but the chain is free of cross products, which a flat
    join does not make deeper."""
    centre = _sized_constant(tuple(f"x{i}" for i in range(40)), 3)
    operands = [centre] + [_sized_constant((f"x{i}",), 3) for i in range(40)]
    result = join_in_chunks(operands, nary=True)

    assert isinstance(result, NaryNaturalJoin)
    assert len(result.relations) == 40
    assert result.relations[0].relation_left is centre
    assert RelationalAlgebraSolver().walk(result).value == RelationalAlgebraSolver().walk(
        join_in_chunks(operands)
    ).value


def test_join_in_chunks_is_the_same_chain_for_nary_with_few_runs():
    operands = _nary_operands(
        [("x", f"y{i}") for i in range(JOIN_CHUNK)]
    )
    assert join_in_chunks(operands, nary=True) == join_in_chunks(operands)
    assert isinstance(join_in_chunks(operands, nary=True), NaturalJoin)


def test_join_in_chunks_of_independent_operands_is_a_shallow_tree():
    """Operands sharing no column: a product, whatever the tree."""
    operands = _nary_operands([(f"x{i}",) for i in range(300)])
    result = join_in_chunks(operands)

    assert _left_deep_depth(result) < 4 * JOIN_CHUNK
    assert _tree_operands(result) == operands


def test_join_in_chunks_of_independent_operands_computes_their_product():
    operands = [_sized_constant((f"x{i}",), 1) for i in range(3 * JOIN_CHUNK)]
    expected = reduce(
        lambda left, right: left.naturaljoin(right),
        (operand.value for operand in operands),
    )

    assert RelationalAlgebraSolver().walk(
        join_in_chunks(operands)
    ).value == expected


def test_join_in_chunks_keeps_the_chain_of_operands_that_do_not_all_share():
    """Runs that are not independent are joined in a chain, as before."""
    centre = _sized_constant(tuple(f"x{i}" for i in range(40)), 3)
    operands = [centre] + [_sized_constant((f"x{i}",), 3) for i in range(40)]

    assert _left_deep_operands(join_in_chunks(operands)) == operands


def test_the_columns_of_a_nary_join_are_those_of_its_operands_in_order():
    operands = _nary_operands(
        [(f"x{i % 7}", f"y{i}") for i in range(300)]
    )
    columns = NaryNaturalJoin(tuple(operands)).columns()

    expected = []
    for operand in operands:
        for column in operand.value.columns:
            if column not in expected:
                expected.append(column)
    assert [str(c.value) for c in columns] == expected


def _tree_operands(expression):
    operands, to_visit = [], [expression]
    while to_visit:
        node = to_visit.pop()
        if isinstance(node, NaturalJoin):
            to_visit.extend((node.relation_right, node.relation_left))
        else:
            operands.append(node)
    return operands


def _left_deep_depth(expression):
    depth, to_visit = 0, [(expression, 1)]
    while to_visit:
        node, level = to_visit.pop()
        depth = max(depth, level)
        if isinstance(node, NaturalJoin):
            to_visit.append((node.relation_left, level + 1))
            to_visit.append((node.relation_right, level + 1))
    return depth


def test_join_in_chunks_keeps_the_chain_of_operands_of_unknown_columns():
    """The columns of a symbol are not known: operands that may share
    columns are not taken for independent, and joined in chunks."""
    operands = [Symbol[AbstractSet](f"R{i}") for i in range(40)]
    result = join_in_chunks(operands)

    assert _left_deep_operands(result) == operands
