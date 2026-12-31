import operator
from typing import AbstractSet, Tuple
import numpy
import pandas as pd
import pytest

from nl_expr.exceptions import (
    IncompatibleJoinColumnsError, IncompatibleUnionColumnsError,
    RelationalAlgebraError,
)

from ..relational_algebra_set import (
    GroupsFunction,
    RelationalAlgebraColumnInt,
    RelationalAlgebraColumnStr,
    pandas,
)

try:
    from ..relational_algebra_set import polars
    fixture_ids = ["pandas", "polars"]
    fixture_params = [(pandas,), (polars,)]
except ImportError:
    fixture_ids = ["pandas"]
    fixture_params = [(pandas,)]


@pytest.fixture(ids=fixture_ids, params=fixture_params)
def ra_module(request):
    return request.param[0]


def test_relational_algebra_set_semantics_empty(ra_module):
    ras = ra_module.RelationalAlgebraSet()

    assert len(ras) == 0
    assert ras.is_empty()
    assert ras.arity == 0
    assert 0 not in ras
    assert list(iter(ras)) == []
    assert ras == ra_module.RelationalAlgebraSet.dum()

    ras.add((0, 1))
    assert (0, 1) in ras
    assert len(ras) == 1
    assert ras.arity == 2


@pytest.mark.parametrize("rows", [
    [("a", 1), ("b", 2)], [((1, 2), 1)], [(float("nan"), 1)], [()],
])
def test_a_row_added_again_after_a_read_counts_once(ra_module, rows):
    ras = ra_module.RelationalAlgebraSet(rows)
    assert len(ras) == len(rows)
    ras.add(rows[0])
    assert len(list(ras)) == len(ras) == len(rows)
    if ras.arity:
        ras.add((rows[0][0], 3))
        ras.add((rows[0][0], 3))
        assert len(list(ras)) == len(rows) + 1


def test_rows_of_an_empty_set(ra_module):
    frame = ra_module.RelationalAlgebraFrozenSet().as_pandas_dataframe()
    assert frame is None or len(frame) == 0


def test_projection_of_an_empty_set_keeps_the_columns_projected(ra_module):
    empty = ra_module.NamedRelationalAlgebraFrozenSet(("a", "b"), [])
    unnamed = empty.to_unnamed()
    assert unnamed.projection(1).arity == 1
    assert unnamed.projection(1, 0, 1).arity == 3
    assert empty.projection_to_unnamed("b").arity == 1
    assert unnamed.projection(1).is_empty()
    assert unnamed.projection() == ra_module.RelationalAlgebraFrozenSet.dum()


def test_relational_algebra_set_semantics(ra_module):
    a = [5, 4, 3, 2, 3, 1]
    ras = ra_module.RelationalAlgebraSet(a)
    ras_ = ra_module.RelationalAlgebraSet(a)
    ras__ = set((e,) for e in a)

    assert list(map(int, ras.columns)) == [0]

    assert ras == ras_
    assert ras == ras__

    assert len(ras) == len(a) - 1
    ras.discard(5)
    assert 5 not in ras
    assert len(ras) == len(a) - 2
    ras.add(10)
    assert len(ras) == len(a) - 1
    assert 10 in ras
    assert [10] in ras
    assert (5, 2) not in ras
    assert all(a_ in ras for a_ in a if a_ != 5)
    assert ras.fetch_one() in ras__

    dee = ra_module.RelationalAlgebraSet.dee()
    dum = ra_module.RelationalAlgebraSet.dum()

    assert len(dee) > 0 and dee.arity == 0
    assert len(dum) == 0 and dum.arity == 0

    r = ra_module.RelationalAlgebraSet.create_view_from(ras)
    assert r == ras
    assert r is not ras

    r = ra_module.RelationalAlgebraSet(ras)
    assert r == ras
    assert r is not ras

    r = ra_module.RelationalAlgebraSet([()])
    assert r.is_dee()


def test_iter_and_fetch_one(ra_module):
    a = [(i, i * j) for i in (1, 2) for j in (2, 3, 4)]

    ras_a = ra_module.RelationalAlgebraSet(a)
    res = list(iter(ras_a))
    assert res == a
    assert ras_a.fetch_one() in res

    res_dee = ra_module.RelationalAlgebraSet.dee()
    assert list(iter(res_dee)) == [tuple()]
    assert res_dee.fetch_one() == tuple()


def test_as_numpy_array(ra_module):
    a = set((i % 2, i, i * 2) for i in range(5))
    ras = ra_module.RelationalAlgebraSet(a)
    ras_array = ras.as_numpy_array()
    assert ras_array.shape == (5, 3)
    assert ras_array.dtype == int
    assert set(tuple(r) for r in ras_array) == a


def test_contains_takes_elements_as_values():
    functions = pandas.RelationalAlgebraFrozenSet([(len,), (max,)])
    letters = pandas.RelationalAlgebraFrozenSet([("a",), ("b",)])

    assert (len,) in functions
    assert (min,) not in functions
    assert (("a", "b"),) not in letters


def test_relational_algebra_ra_projection(ra_module):
    a = [(i % 2, i, i * 2) for i in range(5)]
    ras = ra_module.RelationalAlgebraSet(a)

    ras_0 = ras.projection(0)
    assert (0,) in ras_0 and (1,) in ras_0
    assert len(ras_0) == 2
    assert ra_module.RelationalAlgebraSet.dum().projection(0).is_empty()
    assert ra_module.RelationalAlgebraSet.dee().projection().is_dee()

    ras_0 = ras.projection(0, 2)
    assert all((i % 2, i * 2) for i in range(5))
    assert ras.projection() == ra_module.RelationalAlgebraSet.dee()


def test_relational_algebra_ra_selection(ra_module):
    a = [(i % 2, i, i * 2) for i in range(5)]
    ras = ra_module.RelationalAlgebraSet(a)

    # Select elements where col0 == 1
    ras_0 = ras.selection({0: 1})
    a_sel = set((i % 2, i, i * 2) for i in range(5) if i % 2 == 1)
    assert ras_0 == a_sel

    # Select elements where col0 == 1 and col1 == 2. Result should be empty.
    ras_0 = ras.selection({0: 1, 1: 2})
    a_sel = set()
    assert ras_0 == a_sel

    # Select elements where the first parameter is 0
    ras_0 = ras.selection(lambda x: x[0] == 0)
    assert ras_0 == set((i % 2, i, i * 2) for i in range(5) if i % 2 == 0)

    # Select elements where the col1 has values that are odd
    ras_0 = ras.selection({1: lambda x: x % 2 == 1})
    assert ras_0 == set((i % 2, i, i * 2) for i in range(5) if i % 2 == 1)

    # Select elements where the col0 is 1 and col2 > 2
    ras_0 = ras.selection({0: 1, 2: lambda x: x > 2})
    assert ras_0 == set(
        (i % 2, i, i * 2) for i in range(5) if i % 2 == 1 and i > 1
    )

    assert ra_module.RelationalAlgebraSet.dum().selection({0: 1}).is_empty()


def empty_ternary_set(ra_module):
    return ra_module.RelationalAlgebraSet([(0, 1, 2)]).selection({0: 1})


def test_selection_of_an_empty_set_keeps_its_arity(ra_module):
    ras = empty_ternary_set(ra_module)
    assert ras.arity == 3
    assert ras.selection({0: 1}).arity == 3
    assert ras.selection_columns({0: 1}).arity == 3


@pytest.mark.parametrize("method", ("selection", "selection_columns"))
def test_selection_of_an_empty_set_is_not_the_set(ra_module, method):
    source = empty_ternary_set(ra_module)
    selected = getattr(source, method)({0: 1})
    selected.add((5, 5, 5))
    assert source.is_empty()
    assert source.arity == 3

    source = empty_ternary_set(ra_module)
    selected = getattr(source, method)({0: 1})
    source.add((5, 5, 5))
    assert selected.is_empty()
    assert selected.arity == 3


def test_copy_of_an_empty_set_keeps_its_arity(ra_module):
    ras = empty_ternary_set(ra_module)
    assert ras.copy().arity == 3


@pytest.mark.parametrize(
    "operation", (operator.and_, operator.or_, operator.sub),
    ids=("intersection", "union", "difference")
)
def test_operations_with_an_empty_set_keep_its_arity(ra_module, operation):
    full = ra_module.RelationalAlgebraSet([(3, 4, 5)])
    same = empty_ternary_set(ra_module)
    assert operation(same, same).arity == 3
    other = empty_ternary_set(ra_module)
    assert operation(empty_ternary_set(ra_module), other).arity == 3
    assert operation(empty_ternary_set(ra_module), full).arity == 3
    assert operation(full, empty_ternary_set(ra_module)).arity == 3


@pytest.mark.parametrize("size", (1, 2000), ids=("small", "large"))
def test_difference_emptying_a_set_keeps_its_arity(ra_module, size):
    rows = [(i, i + 1, i + 2) for i in range(size)]
    frozen = ra_module.RelationalAlgebraFrozenSet(rows)
    # a plain Python set, as handed over by the wrapped set operators, always
    # goes through the generic difference, whatever the size
    assert (frozen - set(rows)).arity == 3
    assert (frozen - ra_module.RelationalAlgebraFrozenSet(rows)).arity == 3

    mutable = ra_module.RelationalAlgebraSet(rows)
    mutable -= ra_module.RelationalAlgebraSet(rows + [(-1, -1, -1)])
    assert mutable.is_empty()
    assert mutable.arity == 3


@pytest.mark.parametrize("operand", (5, None))
def test_difference_with_a_non_iterable_is_a_type_error(ra_module, operand):
    frozen = ra_module.RelationalAlgebraFrozenSet([(3, 4, 5)])
    with pytest.raises(TypeError):
        frozen - operand


def test_difference_keeps_the_dee_and_dum_arity(ra_module):
    dee = ra_module.RelationalAlgebraSet.dee()
    dum = ra_module.RelationalAlgebraSet.dum()
    assert (dee - dee).is_dum()
    assert (dum - dee).is_dum()
    assert (dee - dum).is_dee()


def test_relational_algebra_ra_selection_columns(ra_module):
    a = [(i % 2, i, i * 2) for i in range(5)]
    ras = ra_module.RelationalAlgebraSet(a)

    # Select elements where col0 == col1 and col1 == col2.
    # Result should be set((0, 0, 0))
    ras_1 = ras.selection_columns({0: 1, 1: 2})
    assert ras_1 == set(t for t in a if t[0] == t[1] & t[1] == t[2])
    assert (
        ra_module.RelationalAlgebraSet.dum()
        .selection_columns({0: 1})
        .is_empty()
    )


def test_relational_algebra_ra_equijoin(ra_module):
    a = [(i, i * 2) for i in range(5)]
    b = [(i * 2, i * 3) for i in range(5)]
    c = [(i, i * 2, i * 2, i * 3) for i in range(5)]
    d = [(i, i * 2, i, i * 2) for i in range(5)]

    ras_a = ra_module.RelationalAlgebraSet(a)
    ras_b = ra_module.RelationalAlgebraSet(b)
    ras_c = ra_module.RelationalAlgebraSet(c)
    ras_d = ra_module.RelationalAlgebraSet(d)
    ras_empty = ras_d.selection({0: 1000})
    dee = ra_module.RelationalAlgebraSet.dee()
    dum = ra_module.RelationalAlgebraSet.dum()

    res = ras_a.equijoin(ras_b, [(1, 0)])
    assert res == ras_c

    res = ras_a.equijoin(ras_a, [(0, 0)])
    assert res == ras_d

    res = ras_a.equijoin(dee, [(0, 0)])
    assert res == ras_a

    res = ras_a.equijoin(dum, [(0, 0)])
    assert res == dum

    res = ras_a.equijoin(ras_empty, [(0, 0)])
    assert res.is_empty()


def test_relational_algebra_ra_cross_product(ra_module):
    a = [(i, i * 2) for i in range(5)]
    b = [(i * 2, i * 3) for i in range(5)]
    c = [u + v for u in a for v in b]

    ras_a = ra_module.RelationalAlgebraSet(a)
    ras_b = ra_module.RelationalAlgebraSet(b)
    ras_c = ra_module.RelationalAlgebraSet(c)
    ras_empty = ras_a.selection({0: 1000})
    dee = ra_module.RelationalAlgebraSet.dee()
    dum = ra_module.RelationalAlgebraSet.dum()

    res = ras_a.cross_product(ras_b)
    assert res == ras_c

    res = ras_a.cross_product(dee)
    assert res == ras_a

    res = ras_a.cross_product(dum)
    assert res == dum

    res = ras_a.cross_product(ras_empty)
    assert res.is_empty()

    res = ras_empty.cross_product(ras_a)
    assert res.is_empty()


def test_relational_algebra_ra_equijoin_mixed_types(ra_module):
    a = [(chr(ord("a") + i), i * 2) for i in range(5)]
    b = [(i * 2, i * 3) for i in range(5)]
    c = [(chr(ord("a") + i), i * 2, i * 2, i * 3) for i in range(5)]

    ras_a = ra_module.RelationalAlgebraSet(a)
    ras_b = ra_module.RelationalAlgebraSet(b)
    ras_c = ra_module.RelationalAlgebraSet(c)

    res = ras_a.equijoin(ras_b, [(1, 0)])
    assert res == ras_c


def test_groupby(ra_module):
    a = [(i, i * j) for i in (1, 2) for j in (2, 3, 4)]

    b = [(1, j) for j in (2, 3, 4)]
    c = [(2, 2 * j) for j in (2, 3, 4)]

    ras_a = ra_module.RelationalAlgebraSet(a)
    ras_b = ra_module.RelationalAlgebraSet(b)
    ras_c = ra_module.RelationalAlgebraSet(c)

    res = list(ras_a.groupby(0))
    assert res[0] == (1, ras_b)
    assert res[1] == (2, ras_c)


def test_relational_algebra_difference(ra_module):
    first = ra_module.RelationalAlgebraFrozenSet([(7, 8), (9, 2)])
    second = ra_module.RelationalAlgebraFrozenSet([(9, 2), (42, 0)])
    third = ra_module.RelationalAlgebraFrozenSet([(1, 2, 3), (4, 5, 6)])
    dee = ra_module.RelationalAlgebraFrozenSet.dee()
    dum = ra_module.RelationalAlgebraFrozenSet.dum()

    assert first - second == ra_module.RelationalAlgebraFrozenSet([(7, 8)])
    assert second - first == ra_module.RelationalAlgebraFrozenSet([(42, 0)])
    assert (first - first).is_empty()
    assert dee - dee == dum
    assert dum - dee == dum
    with pytest.raises(
        ValueError,
        match="Relational algebra set operators can"
        " only be used on sets with same columns.",
    ):
        first - third


def test_relational_algebra_ra_union(ra_module):
    first = ra_module.RelationalAlgebraFrozenSet([(7, 8), (9, 2)])
    second = ra_module.RelationalAlgebraFrozenSet([(9, 2), (42, 0)])
    assert first | first == first
    expected = ra_module.RelationalAlgebraFrozenSet([(7, 8), (9, 2), (42, 0)])
    assert first | second == expected
    empty = ra_module.RelationalAlgebraFrozenSet([])
    dee = ra_module.RelationalAlgebraFrozenSet.dee()
    dum = ra_module.RelationalAlgebraFrozenSet.dum()

    assert first | empty == first
    assert empty | first == first
    assert dee | dee == dee
    assert first | dum == first
    assert dum | first == first
    assert first | empty | second == first | second

    assert first | set() == first


def test_union_of_sets_with_a_common_row_has_it_once(ra_module):
    first = ra_module.RelationalAlgebraFrozenSet([(7, 8), (9, 2)])
    second = ra_module.RelationalAlgebraFrozenSet([(9, 2), (42, 0)])
    union = first | second
    assert len(union) == 3
    assert sorted(union) == [(7, 8), (9, 2), (42, 0)]


def test_union_of_numeric_columns_of_different_types(ra_module):
    """An integer and a float in a column are floats: the union does not
    truncate the floats."""
    integers = ra_module.RelationalAlgebraFrozenSet([(1, "a"), (2, "b")])
    floats = ra_module.RelationalAlgebraFrozenSet([(2.5, "c"), (2.0, "b")])
    for union in (integers | floats, floats | integers):
        assert sorted(union) == [(1, "a"), (2, "b"), (2.5, "c")]
        assert len(union) == 3


def test_union_keeps_the_nullable_type_of_a_column():
    nullable = pandas.RelationalAlgebraFrozenSet(
        pd.DataFrame({0: pd.array([1, 2], dtype="Int64")})
    )
    plain = pandas.RelationalAlgebraFrozenSet([(3,)])
    for union in (nullable | plain, plain | nullable):
        assert union.as_pandas_dataframe()[0].dtype == "Int64"
        assert sorted(union) == [(1,), (2,), (3,)]


@pytest.mark.parametrize(
    "first, second, expected",
    [
        (
            pd.array(["a"], dtype="string"), pd.array([1, "z"], dtype=object),
            [("a",), ("z",), (1,)],
        ),
        (
            pd.array(["a"], dtype="category"),
            pd.array(["b"], dtype="string"), [("a",), ("b",)],
        ),
        (
            pd.array([True], dtype=bool), pd.array(["q", 2], dtype=object),
            [(True,), ("q",), (2,)],
        ),
        (
            pd.array([1], dtype="int64"), pd.array([None, 3], dtype=object),
            [(1,), (3,), (None,)],
        ),
    ],
)
def test_union_of_columns_of_other_types_keeps_every_value(
    first, second, expected
):
    """The values and their Python types are those of the operands, not
    those of the first."""
    sets = [
        pandas.RelationalAlgebraFrozenSet(pd.DataFrame({0: values}))
        for values in (first, second)
    ]
    for left, right in (sets, sets[::-1]):
        assert sorted(map(repr, left | right)) == sorted(map(repr, expected))


def test_union_of_text_and_numbers_is_an_error():
    text = pandas.RelationalAlgebraFrozenSet(
        pd.DataFrame({0: pd.array(["1"], dtype="string")})
    )
    numbers = pandas.RelationalAlgebraFrozenSet([(1,)])
    for first, second in ((text, numbers), (numbers, text)):
        with pytest.raises(IncompatibleUnionColumnsError, match="unite"):
            first | second


def test_relational_algebra_ra_intersection(ra_module):
    first = ra_module.RelationalAlgebraFrozenSet([(7, 8), (9, 2)])
    second = ra_module.RelationalAlgebraFrozenSet([(9, 2), (42, 0)])
    assert first & first == first
    expected = ra_module.RelationalAlgebraFrozenSet([(9, 2)])
    assert first & second == expected
    empty = ra_module.RelationalAlgebraFrozenSet([])
    assert first & empty == empty
    assert empty & first == empty
    assert first & empty & second == empty

    assert first & set() == empty


def a_column_of_text_and_a_column_of_nulls_only():
    """
    Two sets of the same columns, the second column being text in the first
    and nulls only in the second, which pandas holds as floats. Only pandas:
    polars holds a null as a null of the type of its column, and refuses
    floats beside text.
    """
    import numpy as np
    import pandas as pd

    text = pandas.RelationalAlgebraFrozenSet(
        pd.DataFrame({0: ["a", "b"], 1: ["b", np.nan]})
    )
    nulls = pandas.RelationalAlgebraFrozenSet(
        pd.DataFrame({0: ["b", "c"], 1: [np.nan, np.nan]})
    )
    assert nulls.as_pandas_dataframe()[1].dtype.kind == "f"
    return text, nulls


def rows_with_none(rows):
    import pandas as pd

    return {tuple(None if pd.isna(v) else v for v in row) for row in rows}


@pytest.mark.parametrize(
    "operation, expected",
    (
        (operator.or_, {("a", "b"), ("b", None), ("c", None)}),
        (operator.and_, {("b", None)}),
    ),
    ids=("union", "intersection"),
)
def test_a_column_of_text_and_a_column_of_nulls_only(operation, expected):
    text, nulls = a_column_of_text_and_a_column_of_nulls_only()
    assert rows_with_none(operation(text, nulls)) == expected
    assert not text == nulls


def test_a_column_of_nulls_only_beside_text_the_other_way_round():
    text, nulls = a_column_of_text_and_a_column_of_nulls_only()
    assert rows_with_none(nulls | text) == {
        ("a", "b"), ("b", None), ("c", None)
    }
    assert rows_with_none(nulls & text) == {("b", None)}
    assert not nulls == text


def test_update_with_a_column_of_nulls_only_beside_text():
    text, nulls = a_column_of_text_and_a_column_of_nulls_only()
    united = pandas.RelationalAlgebraSet(text)
    united |= pandas.RelationalAlgebraSet(nulls)
    assert rows_with_none(united) == {("a", "b"), ("b", None), ("c", None)}
    remaining = pandas.RelationalAlgebraSet(text)
    remaining -= pandas.RelationalAlgebraSet(nulls)
    assert rows_with_none(remaining) == {("a", "b")}


def test_named_intersection_with_a_column_of_nulls_only_beside_text():
    text, nulls = (
        pandas.NamedRelationalAlgebraFrozenSet(
            ("x", "y"), unnamed.as_pandas_dataframe()
        )
        for unnamed in a_column_of_text_and_a_column_of_nulls_only()
    )
    assert rows_with_none(text & nulls) == {("b", None)}
    assert rows_with_none(nulls & text) == {("b", None)}
    assert text != nulls


def test_an_empty_set_does_not_change_the_type_of_a_column_of_nulls():
    import numpy as np
    import pandas as pd

    empty = pandas.RelationalAlgebraSet(
        pd.DataFrame({0: ["x"], 1: ["y"]}).iloc[:0]
    )
    nulls = pandas.RelationalAlgebraSet(
        pd.DataFrame({0: ["k"] * 30, 1: [np.nan] * 30})
    )
    assert len((empty | nulls) - nulls) == 0


def test_named_intersection_of_nulls_with_an_empty_set_of_datetimes():
    import numpy as np
    import pandas as pd

    nulls = pandas.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), pd.DataFrame({"x": ["b"], "y": [np.nan]})
    )
    dates = pandas.NamedRelationalAlgebraFrozenSet(
        ("x", "y"),
        pd.DataFrame(
            {"x": ["b"], "y": pd.to_datetime(["2020-01-01"])}
        ).iloc[:0],
    )
    assert len(nulls & dates) == 0
    assert len(dates & nulls) == 0


def test_a_column_of_nulls_beside_a_column_of_categories():
    import numpy as np
    import pandas as pd

    categories = pandas.RelationalAlgebraFrozenSet(
        pd.DataFrame({0: ["a"], 1: pd.Categorical(["u"])})
    )
    nulls = pandas.RelationalAlgebraFrozenSet(
        pd.DataFrame({0: ["b"], 1: [np.nan]})
    )
    united = categories | nulls
    assert rows_with_none(united) == {("a", "u"), ("b", None)}
    assert not isinstance(
        united.as_pandas_dataframe()[1].dtype, pd.CategoricalDtype
    )


def test_relational_algebra_ra_union_update(ra_module):
    first = ra_module.RelationalAlgebraSet([(7, 8), (9, 2)])
    second = ra_module.RelationalAlgebraSet([(9, 2), (42, 0)])
    f = first.copy()
    f |= first
    assert f == first
    expected = ra_module.RelationalAlgebraSet([(7, 8), (9, 2), (42, 0)])
    f = first.copy()
    f |= second
    assert f == expected
    empty = ra_module.RelationalAlgebraSet([])
    dee = ra_module.RelationalAlgebraSet.dee()
    dum = ra_module.RelationalAlgebraSet.dum()

    f = first.copy()
    f |= empty
    assert f == first

    e = empty.copy()
    e |= first
    assert e == first

    d = dee.copy()
    d |= dee
    assert d == dee

    f = first.copy()
    f |= dum
    assert f == first

    d = dum.copy()
    d |= first
    assert d == first

    f = first.copy()
    f |= empty
    f |= second
    assert f == first | second

    f = first.copy()
    f |= set()
    assert f == first


@pytest.mark.skip("Not implemented yet")
def test_relational_algebra_ra_intersection_update(ra_module):
    first = ra_module.RelationalAlgebraSet([(7, 8), (9, 2)])
    second = ra_module.RelationalAlgebraSet([(9, 2), (42, 0)])
    f = first.copy()
    f |= first
    assert f == first
    expected = ra_module.RelationalAlgebraSet([(9, 2)])
    f = first.copy()
    f &= second
    assert f == expected
    empty = ra_module.RelationalAlgebraSet([])
    dee = ra_module.RelationalAlgebraSet.dee()
    dum = ra_module.RelationalAlgebraSet.dum()

    f = first.copy()
    f &= empty
    assert f.is_empty()

    e = empty.copy()
    e &= first
    assert e.is_empty()

    d = dee.copy()
    d &= dee
    assert d == dee

    f = first.copy()
    f &= dum
    assert f == dum

    d = dum.copy()
    d &= first
    assert d == dum

    f = first.copy()
    f &= second
    assert f == first & second

    f = first.copy()
    f &= set()
    assert f.is_empty()


def test_relational_algebra_ra_difference_update(ra_module):
    first = ra_module.RelationalAlgebraSet([(7, 8), (9, 2)])
    second = ra_module.RelationalAlgebraSet([(9, 2), (42, 0)])
    f = first.copy()
    f -= first
    assert f.is_empty()
    expected = ra_module.RelationalAlgebraSet([(7, 8)])
    f = first.copy()
    f -= second
    assert f == expected
    empty = ra_module.RelationalAlgebraSet([])
    dee = ra_module.RelationalAlgebraSet.dee()
    dum = ra_module.RelationalAlgebraSet.dum()

    f = first.copy()
    f -= empty
    assert f == first

    e = empty.copy()
    e -= first
    assert e.is_empty()

    d = dee.copy()
    d -= dee
    assert d.is_empty()
    assert d.is_dum()

    f = first.copy()
    f -= dum
    assert f == first

    d = dum.copy()
    d -= first
    assert d.is_dum()

    f = first.copy()
    f -= empty
    f -= second
    assert f == expected

    f = first.copy()
    f |= set()
    assert f == first


def test_columns(ra_module):
    first = ra_module.RelationalAlgebraSet(
        [(7, 8), (9, 2)]
    )

    assert tuple(int(c) for c in first.columns) == (0, 1)
    assert len(ra_module.RelationalAlgebraSet.dum().columns) == 0


def test_named_relational_algebra_set_semantics_empty(ra_module):
    ras = ra_module.NamedRelationalAlgebraFrozenSet(("y", "x"))

    assert ras.columns == ("y", "x")

    assert ras.is_empty()
    assert len(ras) == 0
    assert ras.arity == 2
    assert list(iter(ras)) == []
    assert ras != ra_module.NamedRelationalAlgebraFrozenSet.dum()
    assert ras.projection() == ra_module.NamedRelationalAlgebraFrozenSet.dum()

    ras = ra_module.NamedRelationalAlgebraFrozenSet(("y", "x"), [(0, 1)])
    assert (0, 1) in ras
    assert {"x": 1, "y": 0} in ras
    assert {"y": 1, "x": 1} not in ras
    assert len(ras) == 1
    assert ras.arity == 2

    ras_b = ra_module.NamedRelationalAlgebraFrozenSet(("y", "z"), [(0, 1)])
    assert ras != ras_b

    ras_c = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), [(1, 0)])
    assert ras == ras_c

    dee = ra_module.NamedRelationalAlgebraFrozenSet.dee()
    dum = ra_module.NamedRelationalAlgebraFrozenSet.dum()

    assert len(dee) > 0 and dee.arity == 0
    assert len(dum) == 0 and dum.arity == 0
    assert dee != dum

    r = ra_module.NamedRelationalAlgebraFrozenSet.create_view_from(ras)
    assert r == ras
    assert r is not ras

    r = ra_module.NamedRelationalAlgebraFrozenSet(ras)
    assert r == ras
    assert r is not ras

    r_unnamed = ra_module.RelationalAlgebraSet([(0, 1)])
    r = ra_module.NamedRelationalAlgebraFrozenSet(["y", "x"], r_unnamed)
    assert r == ras


def test_named_relational_algebra_ra_projection(ra_module):
    a = [(i % 2, i, i * 2) for i in range(5)]
    ras = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y", "z"), a)

    ras_x = ras.projection("x")
    assert (0,) in ras_x and (1,) in ras_x
    assert len(ras_x) == 2
    assert ras_x.columns == ("x",)

    ras_xz = ras.projection("x", "z")
    assert all((i % 2, i * 2) in ras_xz for i in range(5))

    ras_ = ras.projection()
    assert ras_.arity == 0
    assert len(ras_) > 0
    assert ras_.projection("x") == ras_

    assert ras_.projection() == ra_module.NamedRelationalAlgebraFrozenSet.dee()


def test_named_relational_algebra_ra_projection_to_unnamed(ra_module):
    a = [(i % 2, i, i * 2) for i in range(5)]
    ras = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y", "z"), a)

    ras_x = ras.projection_to_unnamed("x")
    assert (0,) in ras_x and (1,) in ras_x
    assert len(ras_x) == 2
    assert tuple(map(int, ras_x.columns)) == (0,)

    ras_xz = ras.projection_to_unnamed("x", "z")
    assert all((i % 2, i * 2) in ras_xz for i in range(5))
    assert tuple(map(int, ras_xz.columns)) == (0, 1)

    ras_xx = ras.projection_to_unnamed("x", "x")
    assert all((i % 2, i % 2) in ras_xx for i in range(5))
    assert tuple(map(int, ras_xx.columns)) == (0, 1)

    ras_ = ras.projection_to_unnamed()
    assert ras_.arity == 0
    assert len(ras_) > 0
    assert (
        ras.projection_to_unnamed()
        == ra_module.RelationalAlgebraFrozenSet.dee()
    )


def test_named_relational_algebra_ra_selection(ra_module):
    a = [(i % 2, i, i * 2) for i in range(5)]

    ras = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y", "z"), a)

    ras_0 = ras.selection({"x": 1})
    a_sel = ra_module.NamedRelationalAlgebraFrozenSet(
        ras.columns, set((i % 2, i, i * 2) for i in range(5) if i % 2 == 1)
    )
    assert ras_0 == a_sel

    ras_0 = ras.selection({"x": 1, "y": 2})
    a_sel = ra_module.NamedRelationalAlgebraFrozenSet(
        ras.columns,
        set((i % 2, i, i * 2) for i in range(5) if i % 2 == 1 and i == 2),
    )
    assert ras_0 == a_sel

    ras_0 = ras.selection({"x": lambda x: x == 1, "y": lambda y: y == 2})
    assert ras_0 == a_sel

    ras_0 = ras.selection(lambda t: (t.x == 1) & (t.y == 2))
    assert ras_0 == a_sel

    ras_0 = ras.selection(
        ra_module.RelationalAlgebraStringExpression("x == 1 and y == 2")
    )
    assert ras_0 == a_sel


def test_named_relational_algebra_ra_naturaljoin(ra_module):
    a = [(i, i * 2) for i in range(5)]
    b = [(i * 2, i * 3) for i in range(5)]
    c = [(i, i * 2, i * 3) for i in range(5)]
    d = [(i, i * 2, j * 2, j * 3) for i in range(5) for j in range(5)]

    ras_a = ra_module.NamedRelationalAlgebraFrozenSet(("z", "y"), a)
    ras_b = ra_module.NamedRelationalAlgebraFrozenSet(("y", "x"), b)
    ras_b2 = ra_module.NamedRelationalAlgebraFrozenSet(("u", "v"), b)
    ras_c = ra_module.NamedRelationalAlgebraFrozenSet(("z", "y", "x"), c)
    ras_d = ra_module.NamedRelationalAlgebraFrozenSet(("z", "y", "u", "v"), d)
    empty = ra_module.NamedRelationalAlgebraFrozenSet(("z", "y"), [])
    dee = ra_module.NamedRelationalAlgebraFrozenSet.dee()
    dum = ra_module.NamedRelationalAlgebraFrozenSet.dum()

    assert len(ras_a.naturaljoin(empty)) == 0
    assert len(empty.naturaljoin(ras_a)) == 0
    assert ras_a.naturaljoin(dee) == ras_a
    assert dee.naturaljoin(ras_a) == ras_a
    assert ras_a.naturaljoin(dum) == dum
    assert dum.naturaljoin(ras_a) == dum

    res = ras_a.naturaljoin(ras_b)
    assert res == ras_c

    res = ras_a.naturaljoin(ras_a)
    assert res == ras_a

    res = ras_a.naturaljoin(ras_b2)
    assert res == ras_d


def test_named_relational_algebra_ra_left_naturaljoin(ra_module):
    ras_a = ra_module.NamedRelationalAlgebraFrozenSet(
        ("z", "y"), [(0, 0), (1, 2), (2, 4), (3, 6), (4, 8)]
    )

    ras_b = ra_module.NamedRelationalAlgebraFrozenSet(
        ("z", "y", "v"),
        [(0, 0, 1), (2, 3, 2), (4, 6, 3), (6, 9, 4), (8, 12, 5)],
    )

    ras_c = ra_module.NamedRelationalAlgebraFrozenSet(
        ("y", "v"), [(0, 0), (2, 6), (4, 9), (8, 4)]
    )

    ras_d = ra_module.NamedRelationalAlgebraFrozenSet(
        ("w",), [(2,)]
    )

    ras_e = ra_module.NamedRelationalAlgebraFrozenSet(
        ("w",), []
    )

    ras_e_null = ra_module.NamedRelationalAlgebraFrozenSet(
        ("w",), [(ra_module.NA,)]
    )

    empty = ra_module.NamedRelationalAlgebraFrozenSet(("z", "y"), [])
    dee = ra_module.NamedRelationalAlgebraFrozenSet.dee()
    dum = ra_module.NamedRelationalAlgebraFrozenSet.dum()

    expected_a_b = ra_module.NamedRelationalAlgebraFrozenSet(
        ("z", "y", "v"),
        [
            (0, 0, 1),
            (1, 2, ra_module.NA),
            (2, 4, ra_module.NA),
            (3, 6, ra_module.NA),
            (4, 8, ra_module.NA),
        ],
    )

    expected_b_a = ras_b

    expected_a_c = ra_module.NamedRelationalAlgebraFrozenSet(
        ("y", "z", "v"),
        [(0, 0, 0), (2, 1, 6), (4, 2, 9), (6, 3, ra_module.NA), (8, 4, 4)],
    )

    res = ras_a.left_naturaljoin(ras_b)
    assert res == expected_a_b

    res = ras_b.left_naturaljoin(ras_a)
    assert res == expected_b_a

    res = ras_a.left_naturaljoin(ras_a)
    assert res == ras_a

    res = ras_a.left_naturaljoin(ras_c)
    assert res == expected_a_c

    res = ras_a.left_naturaljoin(ras_d)
    assert res == ras_a.cross_product(ras_d)

    res = ras_a.left_naturaljoin(ras_e)
    assert res == ras_a.cross_product(ras_e_null)

    assert len(ras_a.left_naturaljoin(empty)) == 5
    assert len(empty.left_naturaljoin(ras_a)) == 0
    assert ras_a.left_naturaljoin(dee) == ras_a
    assert dee.left_naturaljoin(ras_a) == dee
    assert ras_a.left_naturaljoin(dum) == ras_a
    assert dum.left_naturaljoin(ras_a) == dum


def test_named_relational_algebra_ra_cross_product(ra_module):
    a = [(i, i * 2) for i in range(5)]
    b = [(i * 2, i * 3) for i in range(5)]
    c = [u + v for u in a for v in b]

    ras_a = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), a)
    ras_b = ra_module.NamedRelationalAlgebraFrozenSet(("u", "v"), b)
    ras_c = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y", "u", "v"), c)
    dee = ra_module.NamedRelationalAlgebraFrozenSet.dee()
    dum = ra_module.NamedRelationalAlgebraFrozenSet.dum()

    res = ras_a.cross_product(ras_b)
    assert res == ras_c

    assert ras_a.naturaljoin(dee) == ras_a
    assert dee.naturaljoin(ras_a) == ras_a
    assert ras_a.naturaljoin(dum) == dum
    assert dum.naturaljoin(ras_a) == dum


def test_named_relational_algebra_difference(ra_module):
    a = [(i, i * 2) for i in range(5)]
    b = [(i, i * 2) for i in range(1, 5)]
    c = [(i, i * 2) for i in range(1)]

    ras_a = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), a)
    ras_b = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), b)
    ras_b_inv = ra_module.NamedRelationalAlgebraFrozenSet(
        ("y", "x"), [t[::-1] for t in b]
    )
    ras_c = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), c)

    empty = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), [])
    dee = ra_module.NamedRelationalAlgebraFrozenSet.dee()

    assert (ras_a - empty) == ras_a
    assert (empty - ras_a) == empty
    assert (empty - empty) == empty
    assert (dee - empty) == dee
    assert (dee - dee) == ra_module.NamedRelationalAlgebraFrozenSet.dum()

    res = ras_a - ras_b
    assert res == ras_c

    res = ras_b - ras_a
    assert len(res) == 0

    res = ras_a - ras_b_inv
    assert res == ras_c

    res = ras_b_inv - ras_a
    assert len(res) == 0


def test_named_groupby(ra_module):
    a = [(i, i * j) for i in (1, 2) for j in (2, 3, 4)]

    b = [(1, j) for j in (2, 3, 4)]
    c = [(2, 2 * j) for j in (2, 3, 4)]

    cols = ("x", "y")

    ras_a = ra_module.NamedRelationalAlgebraFrozenSet(cols, a)
    ras_b = ra_module.NamedRelationalAlgebraFrozenSet(cols, b)
    ras_c = ra_module.NamedRelationalAlgebraFrozenSet(cols, c)
    empty = ra_module.NamedRelationalAlgebraFrozenSet(cols, [])

    res = list(ras_a.groupby("x"))
    assert res[0] == (1, ras_b)
    assert res[1] == (2, ras_c)

    assert list(empty.groupby("x")) == []


def test_named_iter_and_fetch_one(ra_module):
    a = [(i, i * j) for i in (1, 2) for j in (2, 3, 4)]

    cols = ("y", "x")

    ras_a = ra_module.NamedRelationalAlgebraFrozenSet(cols, a)
    res = list(iter(ras_a))
    assert res == a
    assert ras_a.fetch_one() in res

    res_dee = ra_module.NamedRelationalAlgebraFrozenSet.dee()
    assert list(iter(res_dee)) == [tuple()]
    assert res_dee.fetch_one() == tuple()


def test_rename_column(ra_module):
    a = [(i, i * j) for i in (1, 2) for j in (2, 3, 4)]

    cols = ("y", "x")

    ras_a = ra_module.NamedRelationalAlgebraFrozenSet(cols, a)
    ras_b = ras_a.rename_column("y", "z")
    assert all(
        el_a.x == el_b.x and el_a.y == el_b.z
        for el_a, el_b in zip(ras_a, ras_b)
    )

    ras_c = ra_module.NamedRelationalAlgebraFrozenSet.dum()
    ras_c = ras_c.rename_column("x", "y")
    assert ras_c.is_dum()


def test_named_to_unnamed(ra_module):
    a = [(i, i * j) for i in (1, 2) for j in (2, 3, 4)]

    cols = ("y", "x")

    ras_a = ra_module.NamedRelationalAlgebraFrozenSet(cols, a)
    ras_b = ra_module.RelationalAlgebraFrozenSet(a)
    assert ras_a.to_unnamed() == ras_b


def test_named_to_unnamed_leaves_the_named_set_unchanged(ra_module):
    ras = ra_module.NamedRelationalAlgebraFrozenSet(
        ("y", "x"), [(1, 2), (3, 4)]
    )
    unnamed = ras.to_unnamed()
    assert unnamed.arity == 2
    assert ras.columns == ("y", "x")
    assert set(ras.projection("x")) == {(2,), (4,)}
    assert set(unnamed) == {(1, 2), (3, 4)}


def test_named_ra_set_from_other(ra_module):
    first = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "n"), [(56, "bonjour"), (42, "aurevoir")]
    )
    second = ra_module.NamedRelationalAlgebraFrozenSet(
        first.columns,
        first,
    )
    assert first == second
    for tuple_a, tuple_b in zip(first, second):
        assert tuple_a == tuple_b

    third = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x",), ra_module.NamedRelationalAlgebraFrozenSet(tuple())
    )

    assert len(third) == 0
    assert third.columns == ("x",)

    fourth = ra_module.NamedRelationalAlgebraFrozenSet(
        (), ra_module.RelationalAlgebraFrozenSet.dee()
    )
    assert fourth.is_dee()


class _Unordered:
    """A hashable value without an order, as the SDD nodes of weighted
    model counting."""

    def __init__(self, name):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, _Unordered) and self.name == other.name

    def __hash__(self):
        return hash(self.name)

    def __lt__(self, other):
        raise TypeError("not ordered")


def test_named_ra_union_of_unordered_values():
    """A union needs no order on the values: the provenance column of
    weighted model counting holds SDD nodes."""
    a, b, c = (_Unordered(n) for n in "abc")
    first = pandas.NamedRelationalAlgebraFrozenSet(
        ("x", "p"), [(1, a), (2, b)]
    )
    second = pandas.NamedRelationalAlgebraFrozenSet(
        ("x", "p"), [(2, b), (3, c)]
    )
    assert set(first | second) == {(1, a), (2, b), (3, c)}


def test_named_ra_union(ra_module):
    first = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(7, 8), (9, 2)]
    )
    second = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(9, 2), (42, 0)]
    )
    expected = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(7, 8), (9, 2), (42, 0)]
    )
    assert first | second == expected
    empty = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), [])
    dee = ra_module.NamedRelationalAlgebraFrozenSet.dee()
    dum = ra_module.NamedRelationalAlgebraFrozenSet.dum()

    assert first | empty == first
    assert empty | first == first
    assert dee | dee == dee
    assert first | dum == first
    assert dum | first == first
    assert first | empty | second == first | second


def test_named_ra_intersection(ra_module):
    first = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(7, 8), (9, 2)]
    )
    second = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(9, 2), (42, 0)]
    )
    expected = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), [(9, 2)])
    assert first & second == expected
    empty = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), [])
    assert first & empty == empty
    assert empty & first == empty
    assert first & empty & second == empty


def test_aggregate(ra_module):
    initial_set = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y", "z"), [(7, 8, 1), (7, 8, 9)]
    )
    expected_sum = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y", "z"), [(7, 8, 10)]
    )
    expected_str = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y", "z"), [(7, 8, 2)]
    )
    expected_lambda = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y", "z"), [(7, 8, 8)]
    )

    initial_set2 = ra_module.NamedRelationalAlgebraFrozenSet(
        ("w", "x", "y", "z"), [(1, 7, 8, 1), (2, 7, 8, 9)]
    )
    expected_op2 = ra_module.NamedRelationalAlgebraFrozenSet(
        ("w", "x", "y", "z"), [(2, 7, 8, 8)]
    )
    expected_op3 = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y", "qq"), [(7, 8, 13)]
    )

    new_set = initial_set.aggregate(["x", "y"], {"z": sum})
    assert expected_sum == new_set
    new_set = initial_set.aggregate(["x", "y"], {"z": "count"})
    assert expected_str == new_set
    new_set = initial_set.aggregate(["x", "y"], {"z": lambda x: max(x) - 1})
    assert expected_lambda == new_set
    new_set = initial_set.aggregate(
        ["x", "y"],
        [
            ("z", "z", lambda x: max(x) - 1),
        ],
    )
    assert expected_lambda == new_set
    new_set = initial_set2.aggregate(
        ["x", "y"], {"z": lambda x: max(x) - 1, "w": "count"}
    )
    assert expected_op2 == new_set

    new_set = initial_set2.aggregate(
        ["x", "y"], {"qq": lambda t: sum(t.w + t.z)}
    )

    assert new_set == expected_op3


def test_aggregate_by_a_function_of_the_groups(ra_module):
    """The function is called once, and the numbers of the groups are in
    the order of the result's rows, here not the sorted one."""
    ras = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y", "z"), [("c", 1, 2), ("a", 3, 4), ("c", 5, 6), ("b", 0, 9)]
    )
    calls = []

    def dot_of_groups(rows, groups):
        calls.append(groups)
        return numpy.bincount(
            numpy.broadcast_to(groups, len(rows["y"])),
            numpy.multiply(rows["y"], rows["z"])
        )

    dot = GroupsFunction(dot_of_groups)
    assert ras.aggregate(["x"], [("p", ("y", "z"), dot)]) == (
        ra_module.NamedRelationalAlgebraFrozenSet(
            ("x", "p"), [("c", 32.), ("a", 12.), ("b", 0.)]
        )
    )
    assert len(calls) == 1
    assert ras.aggregate([], [("p", ("y", "z"), dot)]) == (
        ra_module.NamedRelationalAlgebraFrozenSet(("p",), [(44.,)])
    )
    assert len(calls) == 2


def test_aggregate_with_duplicates(ra_module):
    initial_set = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y", "z"), [(7, 8, 1), (7, 8, 9), (7, 8, 1)]
    )
    expected_sum = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y", "z"), [(7, 8, 10)]
    )

    new_set = initial_set.aggregate(["x", "y"], {"z": sum})
    assert expected_sum == new_set

    initial_set2 = ra_module.NamedRelationalAlgebraFrozenSet(
        ("w", "x", "y", "z"), [(1, 7, 8, 1), (2, 7, 8, 9), (2, 7, 8, 9)]
    )
    expected_op2 = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y", "t"), [(7, 8, 13)]
    )
    new_set = initial_set2.aggregate(
        ["x", "y"], {"t": lambda t: sum(t.w + t.z)}
    )
    assert expected_op2 == new_set


def test_aggregate_with_pandas_builtin_functions(ra_module):
    initial_set = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(i, i * j) for i in range(3) for j in range(3)]
    )
    expected_set = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(0, 9)]
    )
    agg_set = initial_set.aggregate(
        [],
        {
            "x": ra_module.RelationalAlgebraStringExpression("first"),
            "y": lambda x: sum(x),
        },
    )
    assert agg_set == expected_set


def test_aggregate_with_empty_sets(ra_module):
    expected_set = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=("x", "y")
    )
    agg_set = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=("x", "y")
    ).aggregate(("x",), [("y", "y", sum)])
    assert agg_set == expected_set

    agg_set = ra_module.NamedRelationalAlgebraFrozenSet.dum().aggregate(
        ("x",), [("y", "y", sum)]
    )
    assert agg_set == expected_set

    with pytest.raises(ValueError):
        agg_set = ra_module.NamedRelationalAlgebraFrozenSet.dee().aggregate(
            ("x",), [("y", "y", sum)]
        )


def test_relational_algebra_set_python_type_support(ra_module):
    data = [
        (5, "dog", frozenset({(1, 2), (5, 6)})),
        (10, "cat", frozenset({(5, 6), (8, 9)})),
    ]
    ras_a = ra_module.RelationalAlgebraFrozenSet(data)
    assert set(data) == set(ras_a)


def test_extended_projection(ra_module):
    initial_set = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(7, 8), (9, 2)]
    )
    expected_sum = ra_module.NamedRelationalAlgebraFrozenSet(
        ("z",), [(15,), (11,)]
    )
    expected_lambda = ra_module.NamedRelationalAlgebraFrozenSet(
        ("z",), [(14,), (10,)]
    )
    expected_lambda2 = ra_module.NamedRelationalAlgebraFrozenSet(
        ("z", "x"), [(14, 8), (10, 10)]
    )
    expected_new_colum_str = ra_module.NamedRelationalAlgebraFrozenSet(
        (
            "x",
            "z",
        ),
        [
            (
                7,
                "a",
            ),
            (
                9,
                "a",
            ),
        ],
    )
    expected_new_colum_int = ra_module.NamedRelationalAlgebraFrozenSet(
        ("z",), [(1,), (1,)]
    )
    new_set = initial_set.extended_projection({"z": sum})
    assert expected_sum == new_set
    new_set = initial_set.extended_projection(
        {"z": ra_module.RelationalAlgebraStringExpression("x+y")}
    )
    assert expected_sum == new_set
    new_set = initial_set.extended_projection({"z": lambda r: r.x + r.y - 1})
    assert expected_lambda == new_set
    new_set = initial_set.extended_projection(
        {
            "z": lambda r: (r.x + r.y - 1),
            "x": ra_module.RelationalAlgebraStringExpression("x+1"),
        }
    )
    assert expected_lambda2 == new_set
    new_set = initial_set.extended_projection(
        {"z": "a", "x": ra_module.RelationalAlgebraStringExpression("x")}
    )
    assert expected_new_colum_str == new_set
    new_set = initial_set.extended_projection({"z": 1})
    assert expected_new_colum_int == new_set

    new_set = initial_set.extended_projection(
        {"x": RelationalAlgebraColumnStr("x")}
    )
    assert initial_set.projection("x") == new_set

    base_set = ra_module.NamedRelationalAlgebraFrozenSet(
        (1, 2), [(7, 8), (9, 2)]
    )

    new_set = base_set.extended_projection(
        {
            "x": RelationalAlgebraColumnInt(1),
            "y": RelationalAlgebraColumnInt(2),
        }
    )

    assert initial_set == new_set


def test_extended_projection_of_a_function_reads_a_row_as_its_callers_do(
    ra_module
):
    """A function of the row reads a column as an attribute, by its label or
    among the row's values, as the solvers' functions do, whatever its name
    (``_n``, which a namedtuple renames); with pandas, the labels may be
    integers (polars makes them strings)."""
    rows = [("a1", 7, 0.5), ("b2", 9, 0.25)]
    initial_set = ra_module.NamedRelationalAlgebraFrozenSet(
        ("s", "_n", "p"), rows
    )
    new_set = initial_set.extended_projection({
        "s": RelationalAlgebraColumnStr("s"),
        "a": lambda r: f"{r.s}:{r['_n']}",
        "b": lambda r: list(r)[2] * r._n,
    })
    assert set(new_set) == {("a1", "a1:7", 3.5), ("b2", "b2:9", 2.25)}
    if ra_module is not pandas:
        return
    unnamed = ra_module.NamedRelationalAlgebraFrozenSet((1, 2), [(7, 8)])
    assert set(unnamed.extended_projection({"z": lambda r: r[1] - r[2]})) \
        == {(-1,)}


def test_extended_projection_on_dee(ra_module):
    ras_a = (
        ra_module.NamedRelationalAlgebraFrozenSet.dee().extended_projection(
            {"new_col": "b"}
        )
    )
    expected_set = ra_module.NamedRelationalAlgebraFrozenSet(
        ("new_col",), [("b",)]
    )
    assert ras_a == expected_set


def test_extended_projection_on_python_sets(ra_module):
    data = [
        (5, "dog", frozenset({(1, 2), (5, 6)})),
        (10, "cat", frozenset({(5, 6), (8, 9)})),
    ]
    ras = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y", "z"), data)
    expected_len = ra_module.NamedRelationalAlgebraFrozenSet(
        ("l",), [(3,), (3,)]
    )

    new_set = ras.extended_projection({"l": lambda x: len(x)})
    assert expected_len == new_set


def test_extended_projection_callable_runs_once_per_distinct_row(ra_module):
    calls = []

    def f(r):
        calls.append(r.x)
        return r.x * 10

    ras = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"), [(1, 2), (1, 3), (1, 4), (2, 5)]
    ).projection("x")
    new_set = ras.extended_projection(
        {"x": RelationalAlgebraColumnStr("x"), "z": f}
    )
    expected = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "z"), [(1, 10), (2, 20)]
    )
    assert new_set == expected
    assert sorted(calls) == [1, 2]


def test_rename_columns(ra_module):
    first = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"),
        [(0, 2), (0, 4)],
    )
    assert first.rename_columns({"x": "x"}) == first
    assert id(first.rename_columns({"x": "x"})) != id(first)
    second = ra_module.NamedRelationalAlgebraFrozenSet(
        ("y", "x"),
        [(0, 2), (0, 4)],
    )
    assert first.rename_columns({"x": "y", "y": "x"}) == second
    with pytest.raises(ValueError, match=r"non-existing columns: {'z'}"):
        first.rename_columns({"z": "w"})

    ras_c = ra_module.NamedRelationalAlgebraFrozenSet.dum()
    ras_c = ras_c.rename_columns({"x": "y"})
    assert ras_c.is_dum()


def test_rename_columns_duplicates(ra_module):
    first = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"),
        [(0, 2), (0, 4)],
    )
    with pytest.raises(ValueError, match=r"Duplicated.*{'z'}"):
        first.rename_columns({"x": "z", "y": "z"})


def test_equality(ra_module):
    first = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "y"),
        [(0, 2), (0, 4)],
    )
    assert first == first
    second = ra_module.NamedRelationalAlgebraFrozenSet(
        ("y", "x"),
        [(0, 2), (0, 4)],
    )
    assert first != second
    assert second != first
    third = ra_module.NamedRelationalAlgebraFrozenSet(columns=())
    assert first != third
    assert third != first
    assert third == third


def test_relation_duplicated_columns(ra_module):
    with pytest.raises(ValueError, match=r".*Duplicated.*: {'x'}"):
        ra_module.NamedRelationalAlgebraFrozenSet(
            ("x", "x"),
            [(0, 2), (0, 4)],
        )


def test_extended_projection_ra_string_expression_empty_relation(ra_module):
    # reported in GH387
    relation = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x", "y"],
        iterable=[],
    )
    eval_expressions = {
        "z": ra_module.RelationalAlgebraStringExpression("(x / y)")
    }
    expected = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["z"],
        iterable=[],
    )
    assert relation.extended_projection(eval_expressions) == expected


def test_replace_null(ra_module):
    relation_left = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x"],
        iterable=[(0,), (1,)],
    )

    relation_right = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x", "y"],
        iterable=[(1, 2)],
    )

    relation = relation_left.left_naturaljoin(relation_right)

    expected = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x", "y"],
        iterable=[(0, -1), (1, 2)],
    )

    assert relation.replace_null("y", -1) == expected


def test_explode(ra_module):
    data = [
        (5, frozenset({1, 2, 5, 6}), "dog"),
        (10, frozenset({5, 9}), "cat"),
    ]
    relation = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x", "y", "z"],
        iterable=data,
    )

    expected = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x", "y", "z", "t"],
        iterable=[
            (5, frozenset({1, 2, 5, 6}), "dog", 1),
            (5, frozenset({1, 2, 5, 6}), "dog", 2),
            (5, frozenset({1, 2, 5, 6}), "dog", 5),
            (5, frozenset({1, 2, 5, 6}), "dog", 6),
            (10, frozenset({5, 9}), "cat", 5),
            (10, frozenset({5, 9}), "cat", 9),
        ],
    )
    result = relation.explode("y", "t")
    assert result == expected
    if hasattr(result, "set_row_type"):
        assert result.set_row_type == Tuple[int, AbstractSet[int], str, int]


def test_explode_multi_columns(ra_module):
    data = [
        (0, 1, frozenset({(3, 4), (4, 5)})),
        (0, 2, frozenset({(5, 6)})),
    ]
    relation = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x", "y", "z"],
        iterable=data,
    )
    expected = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x", "y", "z", "v", "w"],
        iterable=[
            (0, 1, frozenset({(3, 4), (4, 5)}), 3, 4),
            (0, 1, frozenset({(3, 4), (4, 5)}), 4, 5),
            (0, 2, frozenset({(5, 6)}), 5, 6),
        ],
    )
    result = relation.explode("z", ("v", "w"))
    assert result == expected


def test_explode_multi_columns_empty_relation(ra_module):
    relation = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x", "y", "z"],
        iterable=[(0, 1, frozenset({(3, 4)}))],
    ).selection({"x": 2})
    for empty in (
        relation,
        ra_module.NamedRelationalAlgebraFrozenSet(
            columns=["x", "y", "z"], iterable=[]
        ),
    ):
        result = empty.explode("z", ("v", "w"))
        assert result.columns == ("x", "y", "z", "v", "w")
        assert len(result) == 0


def test_aggregate_repeated_group_column(ra_module):
    relation = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x", "y"],
        iterable=[("a", 4), ("b", 5)],
    )
    with pytest.raises(ValueError, match="Cannot group on repeated columns"):
        relation.aggregate(["x", "x"], {"y": sum})


def test_unsupported_aggregation_function(ra_module):
    relation = ra_module.NamedRelationalAlgebraFrozenSet(
        columns=["x"],
        iterable=[("a",), ("b",)],
    )
    with pytest.raises(ValueError, match="Unsupported aggregate_function"):
        relation.aggregate(["x"], None)


def test_hash_none_container(ra_module):
    # GH584: hash of RA set with None _container
    relation = ra_module.RelationalAlgebraSet()
    assert hash(relation) == hash((tuple(), None))


def test_relational_algebra_difference_large(ra_module):
    # Large enough to use the vectorised path, with mixed column types and
    # duplicated rows on both sides.
    left = [(i, f"s{i % 7}", i / 2) for i in range(300)] * 2
    right = [(i, f"s{i % 7}", i / 2) for i in range(0, 600, 3)] * 2
    first = ra_module.RelationalAlgebraFrozenSet(left)
    second = ra_module.RelationalAlgebraFrozenSet(right)

    expected = set(left) - set(right)
    result = first - second
    assert set(result) == expected
    assert len(result) == len(expected)
    assert result == ra_module.RelationalAlgebraFrozenSet(expected)
    assert first - ra_module.RelationalAlgebraFrozenSet.dee() == first


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_no_duplicates_flag_kept_by_copies_and_full_projections(backend):
    module = pytest.importorskip(
        f"nl_core.utils.relational_algebra_set.{backend}"
    )
    ras = module.RelationalAlgebraFrozenSet([(0, 1), (1, 2)])
    ras.might_have_duplicates = False
    assert not module.RelationalAlgebraFrozenSet(ras).might_have_duplicates
    view = module.RelationalAlgebraFrozenSet.create_view_from(ras)
    assert not view.might_have_duplicates
    named = module.NamedRelationalAlgebraFrozenSet(("x", "y"), ras)
    assert not named.might_have_duplicates
    assert not named.projection("y", "x").might_have_duplicates
    assert named.projection("x").might_have_duplicates
    assert set(named.projection("y", "x")) == {(1, 0), (2, 1)}


def _rows(ras):
    return set(ras.as_pandas_dataframe().itertuples(index=False, name=None))


@pytest.mark.parametrize("all_match", [True, False])
def test_naturaljoin_with_a_relation_unique_on_the_key(ra_module, all_match):
    import random

    rng = random.Random(0)
    keys = list(range(0, 40, 2))
    left = {(rng.randrange(10), rng.choice(keys + ([] if all_match else [1, 3])))
            for _ in range(200)}
    right = {(k, k / 7) for k in keys}
    joined = ra_module.NamedRelationalAlgebraFrozenSet(("i", "s"), left) \
        .naturaljoin(ra_module.NamedRelationalAlgebraFrozenSet(("s", "p"), right))
    expected = {(i, s, p) for i, s in left for t, p in right if s == t}
    assert joined.columns == ("i", "s", "p")
    assert _rows(joined) == expected


def test_naturaljoin_with_the_unique_relation_on_the_left(ra_module):
    left = {(k, k * 10) for k in range(5)}
    right = {(i, k) for i in range(4) for k in range(7)}
    joined = ra_module.NamedRelationalAlgebraFrozenSet(("s", "p"), left) \
        .naturaljoin(ra_module.NamedRelationalAlgebraFrozenSet(("i", "s"), right))
    assert joined.columns == ("s", "p", "i")
    assert _rows(joined) == {
        (s, p, i) for s, p in left for i, t in right if s == t
    }


def test_naturaljoin_on_a_unique_key_keeps_the_column_types(ra_module):
    left = ra_module.NamedRelationalAlgebraFrozenSet(
        ("i", "s"), [(1, 10), (2, 20), (3, 10)]
    )
    right = ra_module.NamedRelationalAlgebraFrozenSet(
        ("s", "p", "name"), [(10, 0.5, "a"), (20, 0.25, "b")]
    )
    frame = left.naturaljoin(right).as_pandas_dataframe()
    assert frame["i"].dtype.kind == "i" and frame["s"].dtype.kind == "i"
    assert frame["p"].dtype.kind == "f" and frame["name"].iloc[0] in "ab"


@pytest.mark.parametrize("value", [1e-3, "a study"])
def test_naturaljoin_on_a_unique_key_takes_little_memory(value):
    """
    Joining a relation with one unique on the common column, e.g. pairs
    with the probabilities of a choice, is a look-up: it holds little more
    than the column it adds, not copies of the larger relation, also when
    that column is of pandas' strings, not of a NumPy type.
    """
    import tracemalloc

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "i": rng.integers(0, 99, 1_000_000),
        "j": rng.integers(0, 99, 1_000_000),
        "s": rng.integers(0, 1000, 1_000_000),
    }).drop_duplicates()
    left = pandas.NamedRelationalAlgebraFrozenSet(("i", "j", "s"), frame)
    right = pandas.NamedRelationalAlgebraFrozenSet(
        ("s", "p"), pd.DataFrame({"s": np.arange(1000), "p": value})
    )
    len(left), len(right)
    tracemalloc.start()
    try:
        joined = left.naturaljoin(right)
        assert len(joined) == len(frame)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1.5 * frame.memory_usage(index=False).sum()


@pytest.mark.parametrize("small_first", [True, False])
def test_naturaljoin_on_a_unique_string_key(small_first):
    """
    The look-up join on a unique key of pandas' strings, held by Arrow as
    the study ids of NeuroStore are, matches the rows a merge matches, the
    keys of the larger relation missing from the smaller one left out.
    """
    import numpy as np
    import pandas as pd

    small_rows = [("a1", 0.5), ("b2", 0.25), ("c3", 0.125)]
    keys = ["b2", "a1", "zz", "b2", "c3"]
    large_rows = [(k, n) for n, k in enumerate(keys)]
    small = pandas.NamedRelationalAlgebraFrozenSet(
        ("s", "p"), pd.DataFrame(small_rows, columns=["s", "p"])
    )
    large = pandas.NamedRelationalAlgebraFrozenSet(
        ("s", "n"), pd.DataFrame(large_rows, columns=["s", "n"])
    )
    assert not isinstance(large._container["s"].dtype, np.dtype)
    p = dict(small_rows)
    if small_first:
        joined = small.naturaljoin(large)
        expected = {(k, p[k], n) for k, n in large_rows if k in p}
    else:
        joined = large.naturaljoin(small)
        expected = {(k, n, p[k]) for k, n in large_rows if k in p}
    assert set(joined.to_unnamed()) == expected


def test_naturaljoin_on_a_unique_key_keeps_nan_apart_from_na():
    import numpy as np
    import pandas as pd

    # A NaN that is a value, not a missing one, then a missing one
    p = pd.arrays.FloatingArray(
        np.array([np.nan, 1.0, 2.0]), np.array([False, True, False])
    )
    small = pd.DataFrame({"s": [0, 1, 2], "p": p})
    large = pd.DataFrame({"s": [0, 1, 2, 0], "n": range(4)})
    joined = pandas.NamedRelationalAlgebraFrozenSet(("s", "n"), large) \
        .naturaljoin(pandas.NamedRelationalAlgebraFrozenSet(("s", "p"), small))
    result = joined.as_pandas_dataframe()["p"]
    expected = large.merge(small)["p"]
    assert list(map(str, result)) == list(map(str, expected))


def test_aggregate_sum_of_floats_is_python_sum(ra_module):
    import math

    rows = [(g, 0.1 * k) for g in range(3) for k in range(1, 50)]
    rows.append((3, float("nan")))
    rows.append((3, 1.0))
    result = ra_module.NamedRelationalAlgebraFrozenSet(("g", "v"), rows) \
        .aggregate(["g"], {"v": sum}).as_pandas_dataframe()
    sums = dict(zip(result["g"], result["v"]))
    for g in range(3):
        assert math.isclose(sums[g], sum(v for h, v in rows if h == g))
    assert math.isnan(sums[3])


@pytest.mark.parametrize("function", [max, min, len])
def test_aggregate_builtins_on_numbers(ra_module, function):
    rows = [(g, v) for g in range(4) for v in range(g, g + 6)]
    result = ra_module.NamedRelationalAlgebraFrozenSet(("g", "v"), rows) \
        .aggregate(["g"], {"v": function}).as_pandas_dataframe()
    assert dict(zip(result["g"], result["v"])) == {
        g: function([v for h, v in rows if h == g]) for g in range(4)
    }


def test_aggregate_builtins_run_as_pandas_reductions(monkeypatch):
    """Python's sum, max, min and len run per group in Python: pandas'
    own reductions compute the same, much faster, on numbers."""
    from pandas.core.groupby import DataFrameGroupBy

    used = []
    agg = DataFrameGroupBy.agg

    def recording(self, *args, **kwargs):
        used.extend(named.aggfunc for named in kwargs.values())
        return agg(self, *args, **kwargs)

    monkeypatch.setattr(DataFrameGroupBy, "agg", recording)
    rows = [(g, v / 3) for g in range(3) for v in range(5)]
    initial = pandas.NamedRelationalAlgebraFrozenSet(("g", "v"), rows)
    for function in (sum, max, min, len):
        initial.aggregate(["g"], {"v": function})
    assert all(isinstance(function, str) for function in used), used


def test_named_ra_union_of_integers_and_floats(ra_module):
    """The union of an integer column and a float column is a float
    column: the floats are not truncated, whatever the order of the
    columns or of the operands."""
    integers = ra_module.NamedRelationalAlgebraFrozenSet(
        ("x", "p"), [(0, 1)]
    )
    floats = ra_module.NamedRelationalAlgebraFrozenSet(
        ("p", "x"), [(0.5, 2), (0.62, 3)]
    )
    expected = {(0, 1.), (2, .5), (3, .62)}
    assert set(integers | floats) == expected
    assert {(x, p) for p, x in floats | integers} == expected


def test_a_set_made_from_a_frame_does_not_copy_its_columns():
    """
    With copy-on-write (pandas 3, or its option), a set made from a data
    frame shares its columns: the set's rows do not change when the frame
    does, and no copy is made, which for the pairs of a Euclidean bound,
    tens of millions of rows, would take gigabytes. Without copy-on-write
    the frame is copied, the set's rows not to change with it.
    """
    import tracemalloc

    import numpy as np
    import pandas as pd

    frame = pd.DataFrame({c: np.arange(1_000_000) for c in "ijks"})
    tracemalloc.start()
    try:
        ras = pandas.RelationalAlgebraFrozenSet(frame)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    frame.iloc[0, 0] = -1
    assert ras.as_pandas_dataframe().iloc[0, 0] == 0
    if pandas._COPY_ON_WRITE:
        assert peak < 0.1 * frame.memory_usage(index=False).sum()


def _left_and_choice(rows, studies=1000, seed=0, extent=60):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "i": rng.integers(0, extent, rows),
        "j": rng.integers(0, extent, rows),
        "k": rng.integers(0, extent, rows),
        "s": rng.integers(0, studies, rows),
    }).drop_duplicates()
    choice = pd.DataFrame({"s": np.arange(studies), "p": 1 / studies})
    return frame, choice


def _peak(function):
    import tracemalloc

    tracemalloc.start()
    try:
        result = function()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("dtype", ["float64", "str"])
def test_a_look_up_join_holds_little_more_than_the_column_it_adds(
    monkeypatch, dtype
):
    """The rows are looked up a chunk at a time: the index of the rows
    matched, as long as the relation, is never whole."""
    monkeypatch.setattr(pandas, "_CHUNK_ROWS", 100_000)
    frame, choice = _left_and_choice(1_000_000)
    choice = choice.astype({"p": dtype})
    left = pandas.NamedRelationalAlgebraFrozenSet(("i", "j", "k", "s"), frame)
    right = pandas.NamedRelationalAlgebraFrozenSet(("s", "p"), choice)
    len(left), len(right)
    joined, peak = _peak(lambda: left.naturaljoin(right))
    added = 8 * len(frame)  # the float64 column of p
    if dtype == "float64":
        assert peak < added + 0.25 * frame.memory_usage(index=False).sum()
    result = joined.as_pandas_dataframe()
    assert result["p"].dtype == choice["p"].dtype
    assert set(result.itertuples(index=False)) == set(
        frame.merge(choice).itertuples(index=False)
    )


@pytest.mark.parametrize("function", [sum, max, min, len])
def test_large_aggregations_by_chunks_are_those_of_the_whole(
    monkeypatch, function
):
    """Sums, maxima, minima and counts of many rows are computed a chunk
    at a time and combined: groups span several chunks."""
    import numpy as np

    frame, _ = _left_and_choice(50_000, studies=50)
    frame["v"] = (frame["s"] * 7 % 13) / 3.0
    whole = frame.groupby(["i", "j"])["v"].agg(
        {sum: "sum", max: "max", min: "min", len: "size"}[function]
    )
    monkeypatch.setattr(pandas, "_CHUNK_ROWS", 4_000)
    ras = pandas.NamedRelationalAlgebraFrozenSet(
        ("i", "j", "k", "s", "v"), frame
    )
    result = ras.aggregate(["i", "j"], {"v": function}).as_pandas_dataframe()
    got = result.set_index(["i", "j"])["v"].sort_index()
    assert len(got) == len(whole)
    assert np.allclose(got.to_numpy(), whole.sort_index().to_numpy())


def test_a_large_sum_by_chunks_takes_little_memory(monkeypatch):
    import numpy as np

    monkeypatch.setattr(pandas, "_CHUNK_ROWS", 100_000)
    # many more rows than groups, as activations are than voxels
    frame, choice = _left_and_choice(1_000_000, extent=20)
    frame = frame.merge(choice)
    ras = pandas.NamedRelationalAlgebraFrozenSet(
        ("i", "j", "k", "s", "p"), frame
    )
    len(ras)
    result, peak = _peak(lambda: ras.aggregate(["i", "j", "k"], {"p": sum}))
    assert peak < 0.4 * frame.memory_usage(index=False).sum()
    expected = frame.groupby(["i", "j", "k"])["p"].sum()
    got = result.as_pandas_dataframe().set_index(["i", "j", "k"])["p"]
    assert np.allclose(got.sort_index(), expected.sort_index())


def test_an_aggregation_with_missing_values_is_not_by_chunks(monkeypatch):
    """Python's sum of a group with NaN is NaN, which pandas' is not."""
    import numpy as np

    monkeypatch.setattr(pandas, "_CHUNK_ROWS", 2)
    rows = [(0, 1.0), (0, float("nan")), (1, 2.0), (1, 3.0), (1, 4.0)]
    result = pandas.NamedRelationalAlgebraFrozenSet(("g", "v"), rows) \
        .aggregate(["g"], {"v": sum}).as_pandas_dataframe()
    sums = dict(zip(result["g"], result["v"]))
    assert np.isnan(sums[0]) and sums[1] == 9.0


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("values", [["a", "b", "a"], [1, 2, 1]])
def test_count_distinct_counts_values(backend, values):
    from nl_core.utils.relational_algebra_set import count_distinct

    module = pytest.importorskip(
        f"nl_core.utils.relational_algebra_set.{backend}"
    )
    relation = module.NamedRelationalAlgebraFrozenSet(
        ("g", "x", "y"), [(0, v, i) for i, v in enumerate(values)]
    )
    if backend == "pandas":
        assert relation._reduction("x", count_distinct) == "nunique"
    result = relation.aggregate(["g"], [("n", "x", count_distinct)])
    assert _rows(result) == {(0, 2)}
    result = relation.aggregate([], [("n", "x", count_distinct)])
    assert _rows(result) == {(2,)}


def test_named_set_from_a_pandas_frame(ra_module):
    """A named set takes the rows of a pandas frame, its columns in the
    set's order whatever their names (the answer of the contractions of
    the probabilistic solver), values Polars does not hold natively
    included."""
    import pandas as pd

    class Region:
        def __init__(self, n):
            self.n = n

        def __eq__(self, other):
            return isinstance(other, Region) and other.n == self.n

        def __hash__(self):
            return hash(self.n)

    frame = pd.DataFrame({"x": [1, 2], "fresh": ["a", "b"], 0: [.5, .25]})
    rel = ra_module.NamedRelationalAlgebraFrozenSet(("x", "t", "p"), frame)
    assert rel.columns == ("x", "t", "p")
    assert set(rel) == {(1, "a", .5), (2, "b", .25)}
    regions = pd.DataFrame({"r": [Region(1), Region(2)], "p": [.5, .25]})
    rel = ra_module.NamedRelationalAlgebraFrozenSet(("r", "p"), regions)
    assert set(rel) == {(Region(1), .5), (Region(2), .25)}


@pytest.mark.parametrize("small, large", [
    # a magic set of a term with a relation of terms in studies, duplicated
    ((("t",), [("pain",)]),
     (("s", "t", "v"), [(1, "pain", .5), (1, "pain", .5), (2, "fear", .1),
                        (3, "pain", .2), (4, "emotion", .3)])),
    # two common columns, each value present but not their pairs
    ((("s", "t"), [(1, "emotion"), (3, "pain")]),
     (("s", "t", "v"), [(1, "pain", .5), (1, "emotion", .4), (3, "pain", .2),
                        (3, "fear", .1)])),
    # an int column with a float one, and missing values, as merge has them
    ((("k",), [(2.,), (float("nan"),)]),
     (("k", "x"), [(1, "a"), (2, "b"), (2, "c"), (None, "d")])),
])
def test_naturaljoin_cut_by_the_smaller_relation(small, large, monkeypatch):
    """A natural join with a much smaller relation first keeps the rows of
    the larger one whose values of the common columns are among the
    smaller one's: the rows of the join are those without the cut."""
    from nl_expr.config import config

    cuts = []
    cut_by_smaller = pandas.NamedRelationalAlgebraFrozenSet._cut_by_smaller
    monkeypatch.setattr(
        pandas.NamedRelationalAlgebraFrozenSet, "_cut_by_smaller",
        lambda self, other, on: cuts.append(1) or cut_by_smaller(
            self, other, on
        ),
    )

    def join(rows, ratio):
        monkeypatch.setitem(config["RAS"], "join_cut_rows", str(rows))
        monkeypatch.setitem(config["RAS"], "join_cut_ratio", str(ratio))
        joined = pandas.NamedRelationalAlgebraFrozenSet(*large).naturaljoin(
            pandas.NamedRelationalAlgebraFrozenSet(*small)
        )
        frame = joined.as_pandas_dataframe()
        return sorted(
            map(repr, frame.itertuples(index=False, name=None))
        ), list(frame.columns)

    plain = join(0, 1)  # no cut: no relation has at most 0 rows
    cut_rows = []
    named = pandas.NamedRelationalAlgebraFrozenSet
    original = named._light_init_same_structure

    def light_init(self, container, *args, **kwargs):
        cut_rows.append(len(container))
        return original(self, container, *args, **kwargs)

    monkeypatch.setattr(
        pandas.NamedRelationalAlgebraFrozenSet, "_light_init_same_structure",
        light_init,
    )
    assert join(10, 1) == plain
    assert cuts and cut_rows[0] < len(large[1])


def _text_and_numbers(ra_module):
    named = ra_module.NamedRelationalAlgebraFrozenSet
    return named(("s", "t"), [(0, "a"), (1, "b")]), named(("t",), [(1,), (2,)])


@pytest.mark.parametrize("operation", [
    lambda a, b: a.naturaljoin(b),
    lambda a, b: b.naturaljoin(a),
    lambda a, b: a.left_naturaljoin(b),
    lambda a, b: b.left_naturaljoin(a),
], ids=["join", "join-reversed", "left", "left-reversed"])
def test_a_column_of_text_and_one_of_numbers_are_not_compared(
    ra_module, operation
):
    """
    A text is never equal to a number: the backends refused them with
    their own errors (pandas' ValueError, polars' SchemaError), now one
    error of the relational algebra that names the column.
    """
    a, b = _text_and_numbers(ra_module)
    with pytest.raises(IncompatibleJoinColumnsError, match="'t'") as error:
        operation(a, b)
    assert isinstance(error.value, RelationalAlgebraError)
    # the wording does not depend on which relation holds the text
    assert "one relation holds text and the other numbers" in str(error.value)


def test_a_difference_of_text_and_numbers(ra_module):
    """
    The named difference of pandas, as its joins, refuses them; polars'
    keeps every row of the first relation, nothing being equal.
    """
    named = ra_module.NamedRelationalAlgebraFrozenSet
    text = named(("t",), [("a",), ("b",)])
    numbers = named(("t",), [(1,), (2,)])
    if ra_module is pandas:
        with pytest.raises(IncompatibleJoinColumnsError, match="'t'"):
            text - numbers
        with pytest.raises(IncompatibleJoinColumnsError, match="'t'"):
            numbers - text
    else:
        assert sorted(text - numbers) == [("a",), ("b",)]


def test_columns_of_numbers_of_different_types_are_still_joined(ra_module):
    named = ra_module.NamedRelationalAlgebraFrozenSet
    ints = named(("s", "t"), [(0, 1), (1, 2)])
    floats = named(("t",), [(1.0,), (3.0,)])
    assert sorted(ints.naturaljoin(floats)) == [(0, 1.0)]


def test_a_join_with_an_empty_relation_of_numbers_and_one_of_text(ra_module):
    """
    pandas' merge does not compare the types when a set is empty, as a
    relation of numbers emptied by a selection is, and joins them to
    nothing; polars' join compares the schemas, and refused them already.
    """
    named = ra_module.NamedRelationalAlgebraFrozenSet
    text = named(("s", "t"), [(0, "a"), (1, "b")])
    numbers = named(("t",), [(1,), (2,)])
    emptied = numbers.selection(lambda row: False)
    if ra_module is pandas:
        assert len(text.naturaljoin(emptied)) == 0
        assert len(emptied.naturaljoin(text)) == 0
        assert len(text.left_naturaljoin(emptied)) == 2
    else:
        with pytest.raises(IncompatibleJoinColumnsError):
            text.naturaljoin(emptied)
def test_hash_of_equal_sets_is_equal(ra_module):
    """Equal sets hash alike, whatever the order of their rows, and a
    set's hash is the same at each call: it is of the values, not of the
    objects holding them."""
    rows = [(f"term{i}" * 2, i) for i in range(20)]
    first = ra_module.RelationalAlgebraFrozenSet(rows)
    second = ra_module.RelationalAlgebraFrozenSet(
        [("".join(s), i) for s, i in reversed(rows)]
    )
    assert first == second
    assert hash(first) == hash(second)
    held = [str(i) * 3 for i in range(1000)]
    assert hash(first) == hash(first)
    assert held

    empty = ra_module.RelationalAlgebraFrozenSet()
    assert empty == ra_module.RelationalAlgebraFrozenSet([]) == (
        first - first
    )
    assert hash(empty) == hash(first - first)
    assert hash(ra_module.RelationalAlgebraFrozenSet.dee()) == hash(
        ra_module.RelationalAlgebraFrozenSet.dee()
    )
def test_a_view_dropping_duplicates_drops_them_from_its_origin():
    """A set made from another sharing its rows (a view, or the named
    set of a stored one), when it drops its duplicates, leaves the
    origin with the same rows, without them: the next set made from the
    origin does not drop them again. The origin's hash and equality are
    unchanged."""
    import pandas as pd

    from ..relational_algebra_set import pandas as backend

    rows = pd.DataFrame([(1, "a"), (2, "b"), (1, "a"), (3, "c"), (2, "b")])
    origin = backend.RelationalAlgebraFrozenSet(rows)
    expected = backend.RelationalAlgebraFrozenSet(rows.drop_duplicates())
    expected_hash = hash(expected)
    assert origin.might_have_duplicates
    named = backend.NamedRelationalAlgebraFrozenSet(("x", "y"), origin)
    assert len(named) == 3
    assert not origin.might_have_duplicates
    assert len(origin._container) == 3
    assert origin == expected and hash(origin) == expected_hash
    again = backend.NamedRelationalAlgebraFrozenSet(("x", "y"), origin)
    assert not again.might_have_duplicates
    view = backend.RelationalAlgebraFrozenSet.create_view_from(
        backend.RelationalAlgebraFrozenSet(rows)
    )
    assert len(view) == 3  # its origin is gone: nothing to update


def test_a_view_of_changed_rows_leaves_its_origin():
    """A set whose origin's rows changed since it was made does not
    update it when it drops its duplicates."""
    import pandas as pd

    from ..relational_algebra_set import pandas as backend

    rows = pd.DataFrame([(1, "a"), (1, "a"), (2, "b")])
    origin = backend.RelationalAlgebraFrozenSet(rows)
    named = backend.NamedRelationalAlgebraFrozenSet(("x", "y"), origin)
    origin._container = pd.DataFrame([(5, "e"), (5, "e")])
    assert len(named) == 2
    assert origin.might_have_duplicates
    assert len(origin._container) == 2
def test_copies_share_no_writes(ra_module):
    """Writing to a set or to what it was made from reaches neither."""
    if ra_module is not pandas:
        pytest.skip("pandas copies")
    import pandas as pd

    frame = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    named = ra_module.NamedRelationalAlgebraFrozenSet(("x", "y"), frame)
    frame.iloc[0, 0] = 99
    assert set(named) == {(1, 3), (2, 4)}

    named._container.iloc[0, 0] = 77
    assert frame.iloc[0, 0] == 99

    projected = named.extended_projection(
        {"x": ra_module.RelationalAlgebraStringExpression("x + 1"),
         "z": RelationalAlgebraColumnStr("y")}
    )
    projected._container.iloc[0, 0] = 55
    assert set(named) == {(77, 3), (2, 4)}

    unnamed = ra_module.RelationalAlgebraFrozenSet([(1, 2), (3, 4)])
    copied = unnamed.copy()
    copied._container.iloc[0, 0] = 9
    assert (1, 2) in unnamed

    other = ra_module.RelationalAlgebraSet([(1, 2)])
    target = ra_module.RelationalAlgebraSet()
    target |= other
    target._container.iloc[0, 0] = 9
    assert set(other) == {(1, 2)}
    target |= ra_module.RelationalAlgebraSet([(5, 6)])
    assert set(other) == {(1, 2)}


def test_left_join_without_common_columns_does_not_write_through(ra_module):
    left = ra_module.NamedRelationalAlgebraFrozenSet(("x",), [(1,), (2,)])
    right = ra_module.NamedRelationalAlgebraFrozenSet(("y",), [])
    joined = left.left_naturaljoin(right)
    assert joined.columns == ("x", "y")
    assert left.columns == ("x",)
    assert set(left) == {(1,), (2,)}


def test_relation_without_columns_contains_the_empty_tuple(ra_module):
    for cls in (
        ra_module.RelationalAlgebraFrozenSet,
        ra_module.NamedRelationalAlgebraFrozenSet,
    ):
        assert () in cls.dee()
        assert ("a",) not in cls.dee()
        assert () not in cls.dum()


def test_discard_does_not_change_a_frozen_copy(ra_module):
    mutable = ra_module.RelationalAlgebraSet([(1, 2), (3, 4)])
    # Deduplicate first: otherwise hashing the copy gives it a new frame.
    len(mutable)
    frozen = ra_module.RelationalAlgebraFrozenSet(mutable)
    before = hash(frozen)

    mutable.discard((1, 2))

    assert len(frozen) == 2
    assert hash(frozen) == before
