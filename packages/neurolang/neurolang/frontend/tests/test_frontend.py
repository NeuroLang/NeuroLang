import multiprocessing
from collections import namedtuple
from operator import add, contains, gt, invert
from typing import AbstractSet, Any, Callable, Iterable, Tuple, Union
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from nl_expr import exceptions, expressions as exp
from ... import frontend
from nl_core.datalog import DatalogProgram, Fact, Implication
from nl_core.datalog.horn_clauses import Fol2DatalogTranslationException
from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NeuroLangException,
    SymbolNotFoundError,
    UnsupportedProgramError,
    WrongArgumentsInPredicateError,
)
from nl_expr.expression_walker import ExpressionBasicEvaluator
from ...regions import ExplicitVBR, SphericalVolume
from nl_expr.type_system import Unknown
from .. import query_resolution, query_resolution_expressions as qre


def test_symbol_management():
    class Solver(DatalogProgram, ExpressionBasicEvaluator):
        pass

    neurolang = query_resolution.QueryBuilderBase(Solver())

    sym = neurolang.new_symbol(int)
    assert sym.expression.type is int

    sym_ = neurolang.new_symbol(type_=(float, int))
    assert sym_.expression.type == Tuple[float, int]
    assert sym.expression.name != sym_.expression.name

    a = neurolang.new_symbol(int, name="a")
    assert a.expression.name == "a"

    b = neurolang.add_symbol(1, name="b")
    assert "b" in neurolang.symbols
    assert b.value == 1
    assert b.type is int
    assert neurolang.symbols.b == b

    with pytest.raises(AttributeError):
        assert neurolang.symbols.c

    @neurolang.add_symbol
    def id(x: int) -> int:
        return x

    assert "id" in neurolang.symbols
    assert id == neurolang.symbols.id
    assert id == neurolang.symbols["id"]
    assert id.type == Callable[[int], int]

    f = neurolang.new_symbol()
    new_expression = f(..., 1)
    assert isinstance(new_expression.expression, exp.FunctionApplication)
    assert new_expression.expression.functor == f.expression
    assert isinstance(new_expression.expression.args[0], exp.Symbol)
    assert new_expression.expression.args[0].is_fresh
    assert isinstance(new_expression.expression.args[1], exp.Constant)
    assert new_expression.expression.args[1].value == 1


def test_symbol_environment():
    class Solver(DatalogProgram, ExpressionBasicEvaluator):
        pass

    neurolang = query_resolution.QueryBuilderBase(Solver())

    b = neurolang.add_symbol(1, name="b")
    neurolang.symbols._dynamic_mode = True
    assert "c" not in neurolang.symbols
    c = neurolang.symbols.c
    assert c.type is Unknown
    assert c.expression.name == "c"
    del neurolang.symbols.b
    assert b not in neurolang.symbols
    neurolang.symbols._dynamic_mode = False

    with neurolang.environment as e:
        assert "c" not in e
        c = e.c
        assert c.type is Unknown
        assert c.expression.name == "c"

        e.d = 5
        assert e.d.value == 5
        assert e.d.type is int

    assert neurolang.symbols.d.value == 5
    assert neurolang.symbols.d.type is int

    with neurolang.scope as e:
        assert "f" not in e
        f = e.f
        assert f.type is Unknown
        assert f.expression.name == "f"

        e.g = 5
        assert e.g.value == 5
        assert e.g.type is int

    assert "f" not in neurolang.symbols
    assert "g" not in neurolang.symbols


def test_add_set():
    neurolang = frontend.NeurolangDL()

    s = neurolang.add_tuple_set(range(10), int)
    res = neurolang[s]

    assert s.type == AbstractSet[int]
    assert res.type == AbstractSet[int]
    assert res.value == frozenset((i,) for i in range(10))
    assert isinstance(repr(res), str)

    v = frozenset(zip(("a", "b", "c"), range(3)))
    s = neurolang.add_tuple_set(v, (str, int))
    res = neurolang[s]

    assert s.type == AbstractSet[Tuple[str, int]]
    assert res.type == AbstractSet[Tuple[str, int]]
    assert res.value == v
    assert isinstance(repr(res), str)

    v = pd.DataFrame([[0, 's', .1], [1, 'p', .3]], columns=['A', 'B', 'C'])
    s = neurolang.add_tuple_set(v)
    res = neurolang[s]

    assert s.type == AbstractSet[Tuple[int, str, float]]
    assert res.type == AbstractSet[Tuple[int, str, float]]
    assert res.value == set(v.itertuples(index=False))
    assert isinstance(repr(res), str)


def test_add_set_neurolangdl():
    neurolang = frontend.NeurolangDL()

    s = neurolang.add_tuple_set(range(10), int)
    res = neurolang[s]

    assert s.type == AbstractSet[int]
    assert res.type == AbstractSet[int]
    assert res.value == frozenset((i,) for i in range(10))

    v = frozenset(zip(("a", "b", "c"), range(3)))
    s = neurolang.add_tuple_set(v, (str, int))
    res = neurolang[s]

    assert s.type == AbstractSet[Tuple[str, int]]
    assert res.type == AbstractSet[Tuple[str, int]]
    assert res.value == v


def test_query_regions_from_region_set():
    neurolang = frontend.NeurolangDL()

    central = ExplicitVBR(np.array([[0, 0, 5], [1, 1, 8]]), np.eye(4))

    i1 = ExplicitVBR(np.array([[0, 0, 2], [1, 1, 3]]), np.eye(4))
    i2 = ExplicitVBR(np.array([[0, 0, -1], [1, 1, 2]]), np.eye(4))
    i3 = ExplicitVBR(np.array([[0, 0, -10], [1, 1, -5]]), np.eye(4))
    regions_ = {(i1,), (i2,), (i3,)}
    regions = neurolang.add_tuple_set(regions_)

    x = neurolang.new_region_symbol(name="x")
    query_result = neurolang.query(
        (x,), regions(x) & neurolang.symbols.inferior_of(x, central)
    )

    assert len(query_result) == len(regions)
    assert query_result.to_unnamed() == {(i1,), (i2,), (i3,)}


def test_query_new_predicate():
    neurolang = frontend.NeurolangDL()

    central = ExplicitVBR(np.array([[0, 0, 5], [1, 1, 8]]), np.eye(4))
    inferior_posterior = ExplicitVBR(
        np.array([[0, -10, -10], [1, -5, -5]]), np.eye(4)
    )

    inferior_central = ExplicitVBR(
        np.array([[0, 0, -1], [1, 1, 2]]), np.eye(4)
    )
    inferior_anterior = ExplicitVBR(
        np.array([[0, 2, 2], [1, 5, 3]]), np.eye(4)
    )

    regions_ = {
        (inferior_posterior,),
        (inferior_central,),
        (inferior_anterior,),
    }
    regions = neurolang.add_tuple_set(regions_)

    def posterior_and_inferior(y, z):
        return neurolang.symbols.anatomical_posterior_of(
            y, z
        ) & neurolang.symbols.anatomical_inferior_of(y, z)

    x = neurolang.new_region_symbol(name="x")
    query_result = neurolang.query(
        (x,), regions(x) & posterior_and_inferior(x, central)
    )
    assert len(query_result) == 1
    assert next(iter(query_result)) == (inferior_posterior,)


def test_query_single_symbol():
    neurolang = frontend.NeurolangDL()

    s = neurolang.add_tuple_set(
        [(i,) for i in range(5)]
    )

    with neurolang.scope as e:
        e.q[e.x] = s(e.x)

        res = neurolang.query(e.x, e.q(e.x))

    assert res.to_unnamed() == {(i,) for i in range(5)}


def test_query_wrong_head_arguments():
    neurolang = frontend.NeurolangDL()

    s = neurolang.add_tuple_set(
        [(i, i) for i in range(5)]
    )

    with neurolang.scope as e:
        e.q[e.x, e.y] = s(e.x, e.y)

        with pytest.raises(WrongArgumentsInPredicateError):
            neurolang.query((e.x, e.y, e.z), e.q(e.x, e.y, e.z))

        with pytest.raises(NeuroLangException):
            neurolang.query((e.x, e.y, e.z), e.q(e.x, e.y))


ENGINES = (frontend.NeurolangDL, frontend.NeurolangPDL)


def _pair_engine(engine_class):
    neurolang = engine_class()
    neurolang.add_tuple_set([("a", "b"), ("c", "d")], name="p")
    return neurolang


@pytest.mark.parametrize("engine_class", ENGINES)
@pytest.mark.parametrize(
    "program, predicate, used",
    [
        ("ans(x) :- p(x)", "p", 1),
        ("ans(x) :- p(x, y, z)", "p", 3),
        ("ans() :- p()", "p", 0),
        ("q(x) :- p(x)\nans(x) :- q(x)", "p", 1),
        ("q(x, y) :- p(x, y)\nans(x) :- q(x)", "q", 1),
        ("q(x, y) :- p(x, y)\nans(x) :- q(x, y, z)", "q", 3),
        ("ans(x) :- p(x, y), ~p(x)", "p", 1),
    ],
)
def test_predicate_with_wrong_number_of_arguments(
    engine_class, program, predicate, used
):
    """
    An atom with fewer arguments than the columns of its relation was
    solved on the leading columns; with more, it was an error.
    """
    neurolang = _pair_engine(engine_class)
    with pytest.raises(WrongArgumentsInPredicateError) as error:
        neurolang.execute_datalog_program(program)
    assert str(error.value) == (
        f"`{predicate}` has 2 columns but is used with {used}"
    )
    assert (error.value.predicate, error.value.arity) == (predicate, 2)
    assert "noun" not in error.value.suggestion


@pytest.mark.parametrize("engine_class", ENGINES)
def test_predicate_with_wrong_number_of_arguments_in_the_builder(
    engine_class
):
    neurolang = _pair_engine(engine_class)
    with neurolang.scope as e:
        e.q[e.x] = e.p[e.x]
        with pytest.raises(WrongArgumentsInPredicateError, match="`p` has"):
            neurolang.query((e.x,), e.q[e.x])
    with neurolang.scope as e:
        with pytest.raises(WrongArgumentsInPredicateError, match="`p` has"):
            neurolang.query((e.x,), e.p[e.x])


@pytest.mark.parametrize("engine_class", ENGINES)
def test_predicate_with_the_arity_of_its_relation(engine_class):
    neurolang = _pair_engine(engine_class)
    neurolang.add_tuple_set([("a",)], name="d")
    neurolang.add_tuple_set([], name="e", type_=Tuple[str, str])
    result = neurolang.execute_datalog_program(
        "q(x, y) :- p(x, y)\n"
        "ans(x) :- q(x, y), ~p(y, x), p('a', y)"
    )
    assert {tuple(row) for row in result} == {("a",)}
    # An empty relation has no known arity: it is not checked
    result = neurolang.execute_datalog_program("ans(x) :- d(x), e(x)")
    assert len(result) == 0
    # An anonymous variable stands for one argument
    result = neurolang.execute_datalog_program("ans(x) :- p(x, _)")
    assert {tuple(row) for row in result} == {("a",), ("c",)}


def test_probabilistic_relations_are_checked_without_their_probability():
    neurolang = frontend.NeurolangPDL()
    neurolang.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.4, "b")], name="item"
    )
    neurolang.add_probabilistic_choice_from_tuples(
        [(0.3, "u"), (0.7, "v")], name="pick"
    )
    result = neurolang.execute_datalog_program(
        "q(x) :- item(x)\nans(x, p) :- PROB[q(x)] = p"
    )
    assert {tuple(row) for row in result} == {("a", 0.5), ("b", 0.4)}
    result = neurolang.execute_datalog_program(
        "ans(x, p) :- PROB[pick(x)] = p"
    )
    assert {tuple(row) for row in result} == {("u", 0.3), ("v", 0.7)}
    with pytest.raises(WrongArgumentsInPredicateError, match="`item` has"):
        neurolang.execute_datalog_program(
            "q(x) :- item(x, y)\nans(x, p) :- PROB[q(x)] = p"
        )


def test_query_with_constant():
    neurolang = frontend.NeurolangDL()

    s = neurolang.add_tuple_set(
        (("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"))
    )

    with neurolang.scope as e:
        e.q[e.x, e.y] = s(e.x, e.y)
        res = neurolang.query((e.y), e.q("a", e.y))

    print(res.to_unnamed())
    assert res.to_unnamed() == {("b",), ("c",), ("d",)}


@pytest.mark.skip()
def test_load_spherical_volume_first_order():
    neurolang = frontend.RegionFrontend()

    inferior = ExplicitVBR(np.array([[0, 0, 0], [1, 1, 1]]), np.eye(4))

    neurolang.add_region(inferior, name="inferior_region")
    neurolang.sphere((0, 0, 0), 0.5, name="unit_sphere")
    assert neurolang.symbols["unit_sphere"].value == SphericalVolume(
        (0, 0, 0), 0.5
    )

    x = neurolang.new_region_symbol(name="x")
    query = neurolang.query(
        x, neurolang.symbols.overlapping(x, neurolang.symbols.unit_sphere)
    )
    query_result = query.do()
    assert len(query_result.value) == 1
    assert next(iter(query_result.value)) == inferior

    neurolang.make_implicit_regions_explicit(np.eye(4), (500, 500, 500))
    query = neurolang.query(
        x, neurolang.symbols.overlapping(x, neurolang.symbols.unit_sphere)
    )
    query_result = query.do()
    sphere_constant = neurolang.symbols["unit_sphere"].value
    assert (
        isinstance(sphere_constant, ExplicitVBR)
        and np.array_equal(sphere_constant.affine, np.eye(4))
        and sphere_constant.image_dim == (500, 500, 500)
        and np.array_equal(sphere_constant.voxels, [[0, 0, 0]])
    )
    assert len(query_result.value) == 1
    assert next(iter(query_result.value)) == inferior


def test_load_spherical_volume_datalog():
    neurolang = frontend.NeurolangDL()

    inferior = ExplicitVBR(np.array([[0, 0, 0], [1, 1, 1]]), np.eye(4))

    regions = neurolang.add_tuple_set(
        {(inferior, "inferior_region")}, name="regions"
    )
    neurolang.sphere((0, 0, 0), 0.5, name="unit_sphere")
    assert neurolang.symbols["unit_sphere"].value == SphericalVolume(
        (0, 0, 0), 0.5
    )

    q = neurolang.new_symbol()
    x = neurolang.new_region_symbol(name="x")
    n = neurolang.new_region_symbol(name="n")
    query = neurolang.query(
        q(x),
        neurolang.symbols.overlapping(x, neurolang.symbols.unit_sphere)
        & regions(x, n),
    )

    assert len(query.value) == 1
    assert next(iter(query.value))[0] == inferior

    neurolang.make_implicit_regions_explicit(np.eye(4), (500, 500, 500))
    query = neurolang.query(
        q(x),
        neurolang.symbols.overlapping(x, neurolang.symbols.unit_sphere)
        & regions(x, n),
    )

    assert len(query.value) == 1
    assert next(iter(query.value))[0] == inferior

    sphere_constant = neurolang.symbols["unit_sphere"].value
    assert (
        isinstance(sphere_constant, ExplicitVBR)
        and np.array_equal(sphere_constant.affine, np.eye(4))
        and sphere_constant.image_dim == (500, 500, 500)
        and np.array_equal(sphere_constant.voxels, [[0, 0, 0]])
    )


def test_neurolang_dl_query():
    neurolang = frontend.NeurolangDL()
    r = neurolang.new_symbol(name="r")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")
    z = neurolang.new_symbol(name="z")

    dataset = {(i, i * 2) for i in range(10)}
    q = neurolang.add_tuple_set(dataset, name="q")
    sol = neurolang.query((x, y), q(x, y))
    assert sol.to_unnamed() == dataset
    assert sol.row_type == Tuple[int, int]

    sol = neurolang.query(tuple(), q(x, x))
    assert sol
    assert neurolang.query(q(x, x))

    sol = neurolang.query(tuple(), q(100, x))
    assert not sol
    assert not neurolang.query(q(100, x))

    sol = neurolang.query((x,), q(x, y) & q(y, z)).to_unnamed()
    res = set((x,) for x in range(5))
    assert sol == res

    r[x, y] = q(x, y)
    r[x, z] = r[x, y] & q(y, z)
    sol = neurolang.query((y,), r(1, y)).to_unnamed()
    assert sol == set((x,) for x in (2, 4, 8, 16))


def test_neurolang_dl_solve_all():
    neurolang = frontend.NeurolangDL()
    r = neurolang.new_symbol(name="r")
    x = neurolang.new_symbol(name="x")

    dataset = {(i, i * 2) for i in range(10)}
    q = neurolang.add_tuple_set(dataset, name="q")
    r[x] = q(x, x)
    sol = neurolang.solve_all()
    assert sol["q"].to_unnamed() == dataset
    assert sol["r"].to_unnamed() == set((i,) for i, j in dataset if i == j)
    assert len(sol) == 2
    assert neurolang.predicate_parameter_names(r) == ("x",)


def test_neurolange_dl_get_param_names():
    neurolang = frontend.NeurolangDL()
    r = neurolang.new_symbol(name="r")
    x = neurolang.new_symbol(name="x")

    dataset = {(i, i * 2) for i in range(10)}
    q = neurolang.add_tuple_set(dataset, name="q")
    r[x] = q(x, x)

    @neurolang.add_symbol
    def test_fun(x: int) -> int:
        """
        HELP TEST
        """
        return 0

    assert neurolang.predicate_parameter_names("q") == ("0", "1")
    assert neurolang.predicate_parameter_names(q) == ("0", "1")
    assert neurolang.predicate_parameter_names(r) == ("x",)
    assert neurolang.symbols[r].predicate_parameter_names == ("x",)
    assert r[x].help() is not None
    assert neurolang.symbols["test_fun"].help().strip() == "HELP TEST"


def test_neurolange_dl_named_sets():
    neurolang = frontend.NeurolangDL()
    r = neurolang.new_symbol(name="r")
    s = neurolang.new_symbol(name="s")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")

    dataset = {(i, i * 2) for i in range(10)}
    q = neurolang.add_tuple_set(dataset, name="q")
    r[x] = q(x, x)
    s[x, y] = q(x, x) & (y == x)

    res = neurolang.solve_all()

    assert res["r"].columns == ("x",)
    assert res["r"].row_type == Tuple[int]
    assert res["r"].to_unnamed() == {(i,) for i, j in dataset if i == j}


def test_neurolange_dl_negation():
    neurolang = frontend.NeurolangDL()
    s = neurolang.new_symbol(name="s")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")

    dataset = {(i, i * 2) for i in range(10)}
    q = neurolang.add_tuple_set(dataset, name="q")
    s[x, y] = ~q(x, x) & q(x, y)

    res = neurolang.solve_all()

    assert res["s"].to_unnamed() == {(i, j) for i, j in dataset if i != j}


def test_neurolang_dl_datalog_code_list_symbols():
    neurolang = frontend.NeurolangDL()
    original_symbols = set(neurolang.symbols)
    neurolang.execute_datalog_program(
        """
    A(4, 5)
    A(5, 6)
    A(6, 5)
    B(x,y) :- A(x, y)
    B(x,y) :- B(x, z),A(z, y)
    C(x) :- B(x, y), (y == 5)
    D("x")
    """
    )

    assert set(neurolang.symbols) == {"A", "B", "C", "D"} | original_symbols


def test_neurolang_dl_datalog_code():
    neurolang = frontend.NeurolangDL()
    neurolang.execute_datalog_program(
        """
    A(4, 5)
    A(5, 6)
    A(6, 5)
    B(x,y) :- A(x, y)
    B(x,y) :- B(x, z),A(z, y)
    C(x) :- B(x, y), (y == 5)
    D("x")
    """
    )

    res = neurolang.solve_all()

    assert res["A"].row_type == Tuple[int, int]
    assert res["A"].to_unnamed() == {(4, 5), (5, 6), (6, 5)}
    assert res["B"].to_unnamed() == {
        (4, 5),
        (5, 6),
        (6, 5),
        (4, 6),
        (5, 5),
        (6, 6),
    }
    assert res["C"].to_unnamed() == {(4,), (5,), (6,)}
    assert res["D"].to_unnamed() == {
        ("x",),
    }


def _tracts():
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set(
        [(1, "orbital"), (2, "middle"), (3, "superior"), (4, "middle")],
        name="traverses",
    )
    neurolang.add_tuple_set([(2,), (3,)], name="temporal")
    return neurolang


def test_neurolang_dl_datalog_code_disjunction():
    neurolang = _tracts()
    res = neurolang.execute_datalog_program(
        """
    uncinate(x) :-
        (traverses(x, "orbital") | traverses(x, "middle")
         \N{LOGICAL OR} traverses(x, "inferior")),
        temporal(x)
    frontal(x) :- traverses(x, "orbital") | traverses(x, "superior")
    ans(x) :- uncinate(x) | frontal(x), ~temporal(x)
    """
    )

    assert set(res.to_unnamed()) == {(1,), (2,)}
    assert neurolang.solve_all()["uncinate"].to_unnamed() == {(2,)}


@pytest.mark.parametrize("body", [
    "r(x, t), (t == 'a' | t == 'b')",
    "r(x, t), ((t == 'a') | (t == 'b'))",
    "r(x, t), (t == 'a' | t == 'b', x > 1 | t == 'a')",
])
def test_neurolang_dl_datalog_code_disjunction_of_comparisons(body):
    """In parentheses a comparison is a disjunct of its own."""
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([(1, "a"), (2, "b"), (3, "c")], name="r")
    res = neurolang.execute_datalog_program(f"ans(x) :- {body}")
    assert set(res.to_unnamed()) == {(1,), (2,)}


@pytest.mark.parametrize("program", [
    "ans(x) :- r(x, t), (startswith('a', t) | startswith('b', t))",
    "ans(x) :- r(x, t), (startswith('a', t) | (t == 'b'))",
    "q(x) :- r(x, t), (startswith('a', t) | startswith('b', t))\n"
    "ans(x) :- q(x)",
    "q(p, x) :- (r(x, t) | s(x, t)), startswith(p, t)\n"
    "ans(x) :- q('a', x) | q('b', x)",
])
def test_neurolang_dl_datalog_code_disjunction_of_functions(program):
    """The variables of a disjunct of functions are bound outside it, or
    by the query (magic sets)."""
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([(1, "a"), (2, "b"), (3, "c")], name="r")
    neurolang.add_tuple_set([(1, "a")], name="s")
    neurolang.add_symbol(
        lambda prefix, s: s.startswith(prefix), name="startswith"
    )
    res = neurolang.execute_datalog_program(program)
    assert set(res.to_unnamed()) == {(1,), (2,)}


def test_neurolang_dl_datalog_code_disjunction_constant_query():
    neurolang = _tracts()
    res = neurolang.execute_datalog_program(
        """
    q(x, y) :- traverses(x, y), (temporal(x) | (y == "orbital"))
    ans(x) :- q(x, "middle")
    """
    )

    assert set(res.to_unnamed()) == {(2,)}


def test_neurolang_dl_datalog_code_disjunction_under_negation():
    neurolang = _tracts()
    res = neurolang.execute_datalog_program(
        """
    q(x) :- traverses(x, "orbital") | traverses(x, "superior")
    ans(x) :- traverses(x, _), ~q(x)
    """
    )

    assert set(res.to_unnamed()) == {(2,), (4,)}



def test_neurolang_dl_datalog_code_anonymous_variable_negated():
    """``~traverses(x, _)``: no label at all; ``_`` is quantified in the
    negation (and in a disjunct), not a variable of the rule."""
    neurolang = _tracts()
    neurolang.add_tuple_set([(1,), (2,), (5,)], name="streamline")
    res = neurolang.execute_datalog_program(
        """
    ans(x) :- streamline(x), ~traverses(x, _)
    """
    )
    assert set(res.to_unnamed()) == {(5,)}
    res = neurolang.execute_datalog_program(
        """
    ans(x) :- streamline(x), (temporal(x) | traverses(x, _))
    """
    )
    assert set(res.to_unnamed()) == {(1,), (2,)}


def test_neurolang_dl_datalog_code_many_negations():
    """A rule with twenty negated atoms: the answer, in a time that grows
    linearly with the negations (it doubled with each)."""
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([(i, i % 25) for i in range(100)], name="r")
    neurolang.add_tuple_set([(i, f"t{i}") for i in range(25)], name="s")
    body = ", ".join(f'~s(l, "t{i}")' for i in range(20))
    res = neurolang.execute_datalog_program(f"ans(x) :- r(x, l), {body}")
    assert set(res.to_unnamed()) == {
        (i,) for i in range(100) if i % 25 >= 20
    }


def test_neurolang_dl_datalog_code_negated_empty_nullary_relation():
    """The negation of an empty derived relation of no typed column holds:
    the difference with it was a ValueError."""
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([(1,), (2,)], name="det")
    neurolang.execute_datalog_program("ev() :- det(5)\nq(x) :- det(x), ~ev()")
    res = neurolang.solve_all()["q"]
    assert set(res.to_unnamed()) == {(1,), (2,)}

@pytest.mark.parametrize(
    "body", ['traverses(x, "orbital") | temporal(y)', 'temporal(x) | ~q(x)']
)
def test_neurolang_dl_datalog_code_unsafe_disjunct(body):
    neurolang = _tracts()
    neurolang.add_tuple_set([(1,)], name="q")
    with pytest.raises(
        Fol2DatalogTranslationException,
        match="in a positive atom of every disjunct",
    ):
        neurolang.execute_datalog_program(f"p(x) :- {body}")


def test_neurolang_dl_datalog_code_statement():
    neurolang = frontend.NeurolangDL()
    neurolang.execute_datalog_program(
        """
    A(4, 5)
    A(5, 6)
    A(6, 5)
    five := 5
    B(x,y) :- A(x, y)
    B(x,y) :- B(x, z),A(z, y)
    C(x) :- B(x, y), (y == five)
    D("x")
    """
    )

    res = neurolang.solve_all()

    assert res["A"].row_type == Tuple[int, int]
    assert res["A"].to_unnamed() == {(4, 5), (5, 6), (6, 5)}
    assert res["B"].to_unnamed() == {
        (4, 5),
        (5, 6),
        (6, 5),
        (4, 6),
        (5, 5),
        (6, 6),
    }
    assert res["C"].to_unnamed() == {(4,), (5,), (6,)}
    assert res["D"].to_unnamed() == {
        ("x",),
    }


def test_autocompletion_of_a_program_with_prob():
    neurolang = frontend.NeurolangPDL()
    res = neurolang.compute_datalog_program_for_autocompletion(
        "ans(x, u) :- PROB[p(x)] = u", "ans(x) :- "
    )

    assert "Reserved words" in res


def test_neurolang_dl_datalog_code_statement_autocompletion():
    neurolang = frontend.NeurolangDL()
    res = neurolang.compute_datalog_program_for_autocompletion(
        """
    A(4, 5)
    A(5, 6)
    A(6, 5)
    five := 5
    B(x,y) :- A(x, y)
    B(x,y) :- B(x, z),A(z, y)
    C(x) :- B(x, y), (y == five)
    D("x")
    """,
        """
    A(4, 5)
    A(5, 6)
    A(6, 5)
    five := 5
    B(x,y) :- A(x, y)
    B(x,y) :- 
    """
    )
    expected = {'Signs': {'values': {'∃', '@', '(', '...'}},
                'Numbers': {'values': {'<float>', '<integer>'}},
                'Text': {'values': set()},
                'Operators': {'values': {'¬', '~', '-'}},
                'Cmd_identifier': {'values': set()},
                'Functions': {'values': {'lambda'}},
                'Identifier_regexp': {'values': set()},
                'Reserved words': {'values': {'AGGREGATE',
                                              'EXISTS',
                                              'EXPECT',
                                              'EXPECT_NORM',
                                              'MARG',
                                              'PROB',
                                              'REL_RISK',
                                              'RESAMPLE',
                                              'SUCC',
                                              'exists'}},
                'Boleans': {'values': {'True', '⊥', 'False', '⊤'}},
                'Expression symbols': {'values': set()},
                'Python string': {'values': set()},
                'Strings': {'values': {'<cmd_identifier>',
                                       '<identifier_regexp>',
                                       '<iri>',
                                       '<text>'}},
                'commands': {'values': set()},
                'functions': {'values': set()},
                'base symbols': {'values': set()},
                'query symbols': {'values': set()}}
    assert res == expected


@pytest.mark.parametrize(
    "engine", [frontend.NeurolangDL, frontend.NeurolangPDL]
)
@pytest.mark.parametrize(
    "program, expected",
    [
        ("w := 3\nans(x) :- d(x), (x == w)", {(3,)}),
        # it holds in the whole program, also for the rules above it
        ("h(x) :- d(x), (x == w)\nw := 3\nans(x) :- h(x)", {(3,)}),
        ("a := 1\nw := a + 2\nans(x) :- d(x), (x == w)", {(3,)}),
        (
            "w := 1\nans(x) :- d(x), ~exists(y; d(y), (y > x + w))",
            {(2,), (3,)},
        ),
        ("w := 1\nans[q](x) :- d(x), (x == w)", {(1,)}),
        ("f(x) := x + 1\nans(x) :- d(x), (f(x) == 3)", {(2,)}),
        ("f(x) := x + 1\nw := f(2)\nans(x) :- d(x), (x == w)", {(3,)}),
        # the arguments of a function are not the variables of the rule
        (
            "f(x, y) := x - y\n"
            "ans(x) :- d(x), d(y), (y == 2), (f(y, x) == 1)", {(1,)},
        ),
        ("f(x) := x + 1\nans(x) :- d(x), (f(f(x)) == 3)", {(1,)}),
        ("x := 7\nf(x) := x + 1\nans(y) :- d(y), (f(y) == 3)", {(2,)}),
    ],
)
def test_a_statement_gives_a_name_its_value(engine, program, expected):
    neurolang = engine()
    neurolang.add_tuple_set([(1,), (2,), (3,)], name="d")

    assert set(neurolang.execute_datalog_program(program)) == expected


def test_a_statement_holds_in_the_programs_after_it():
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([(1,), (2,), (3,)], name="d")
    query = "ans(x) :- d(x), (x == w)"

    neurolang.execute_datalog_program("w := 3\nh(x) :- d(x), (x == w)")
    assert set(neurolang.execute_datalog_program(query)) == {(3,)}
    neurolang.execute_datalog_program("w := 2")
    assert set(neurolang.execute_datalog_program(query)) == {(2,)}
    # a rule keeps the value it was given
    assert set(neurolang.execute_datalog_program("ans(x) :- h(x)")) == {(3,)}


@pytest.mark.parametrize(
    "program, match",
    [
        ("w := v + 1", "w := ... has no value: its expression uses v,"),
        ("w := d", "w := ... has no value"),
        ("f(x) := x + v", "f := ... has no value"),
        ("d := 3", "d is a relation"),
        ("w := 3\nw := 2", "w := ... is given twice"),
    ],
)
def test_a_statement_without_a_value_is_refused(program, match):
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([(1,), (2,), (3,)], name="d")

    with pytest.raises(UnsupportedProgramError, match=match):
        neurolang.execute_datalog_program(program)


def test_neurolang_dl_datalog_code_lambda_def():
    neurolang = frontend.NeurolangDL()
    neurolang.execute_datalog_program(
        """
    A(4, 5)
    A(5, 6)
    A(6, 5)
    plus_one := lambda x: x + 1
    B(x,y) :- A(x, y)
    B(x,y) :- B(x, z),A(z, y)
    C(x) :- B(x, y), (y == plus_one(4))
    D("x")
    """
    )

    res = neurolang.solve_all()

    assert res["A"].row_type == Tuple[int, int]
    assert res["A"].to_unnamed() == {(4, 5), (5, 6), (6, 5)}
    assert res["B"].to_unnamed() == {
        (4, 5),
        (5, 6),
        (6, 5),
        (4, 6),
        (5, 5),
        (6, 6),
    }
    assert res["C"].to_unnamed() == {(4,), (5,), (6,)}
    assert res["D"].to_unnamed() == {
        ("x",),
    }


def test_neurolang_dl_datalog_code_lambda_app():
    neurolang = frontend.NeurolangDL()
    neurolang.execute_datalog_program(
        """
    A(4, 5)
    A(5, 6)
    A(6, 5)
    B(x,y) :- A(x, y)
    B(x,y) :- B(x, z),A(z, y)
    C(x) :- B(x, y), (y == (lambda x: x + 1)(4))
    D("x")
    """
    )

    res = neurolang.solve_all()

    assert res["A"].row_type == Tuple[int, int]
    assert res["A"].to_unnamed() == {(4, 5), (5, 6), (6, 5)}
    assert res["B"].to_unnamed() == {
        (4, 5),
        (5, 6),
        (6, 5),
        (4, 6),
        (5, 5),
        (6, 6),
    }
    assert res["C"].to_unnamed() == {(4,), (5,), (6,)}
    assert res["D"].to_unnamed() == {
        ("x",),
    }


def test_neurolang_dl_datalog_code_with_query():
    prog = """
        A(4, 5)
        A(5, 6)
        A(6, 5)
        B(x,y) :- A(x, y)
        B(x,y) :- B(x, z), A(z, y)
        """

    neurolang = frontend.NeurolangDL()
    res = neurolang.execute_datalog_program(
        prog + "\nans(x) :- B(x, y), (y == 5)"
    )
    assert res.to_unnamed() == {(4,), (5,), (6,)}
    assert res.row_type == Tuple[int, ]

    res = neurolang.execute_datalog_program(prog + "\nans() :- B(x, y)")
    assert res == True

    with pytest.raises(UnsupportedProgramError):
        neurolang.execute_datalog_program(
            "ans(x) :- A(x, 5)\n" + prog + "\nans(x) :- B(x, y), (y == 5)"
        )


def _voxel_engine(engine_class):
    """
    Return an *engine_class* engine with voxels, peaks and a distance.
    """
    nl = engine_class()

    @nl.add_symbol
    def euclidean(i, j, k, i1, j1, k1) -> float:
        return ((i - i1) ** 2 + (j - j1) ** 2 + (k - k1) ** 2) ** .5

    nl.add_tuple_set([(0, 0, 0), (1, 1, 1), (9, 9, 9)], name="voxel")
    nl.add_tuple_set(
        [(0, 0, 0, "s1"), (1, 1, 2, "s2")], name="peak_reported"
    )
    return nl


ENGINES = pytest.mark.parametrize(
    "engine_class", [frontend.NeurolangDL, frontend.NeurolangPDL],
    ids=["DL", "PDL"],
)


@ENGINES
def test_unbound_variables_rejected_at_definition(engine_class):
    nl = _voxel_engine(engine_class)
    with pytest.raises(exceptions.UnboundVariablesError) as exc_info:
        nl.execute_datalog_program(
            "reports_close(i, j, k, s) :- "
            "(euclidean(i, j, k, i1, j1, k1) < 2.) & voxel(i, j, k) "
            "& peak_reported(i, j, k, s)"
        )
    exc = exc_info.value
    assert exc.rule == "reports_close"
    assert exc.variables == ("i1", "j1", "k1")
    assert str(exc).startswith(
        "In reports_close: the variables i1, j1, k1 appear only in "
        "`euclidean(i, j, k, i1, j1, k1) < 2.0`"
    )
    assert "positive atom" in str(exc)
    assert "voxel(i1, j1, k1)" in exc.suggestion
    assert "normal form" not in exc.suggestion
    assert not nl.current_program


@pytest.mark.parametrize(
    "body, variables",
    [
        ("voxel(i, j, k) & (i < m)", ("m",)),
        ("voxel(i, j, k) & (i == m + 1)", ("m",)),
        ("voxel(i, j, k) & (d < 2) & (e == d + 1)", ("d", "e")),
        ("voxel(i, j, k) & ~peak_reported(i, j, k, s) & (s != 'a')",
         ("s",)),
    ],
    ids=["comparison", "equality-over-unbound", "chain", "negation"],
)
def test_unbound_variables_named_in_error(body, variables):
    nl = _voxel_engine(frontend.NeurolangDL)
    with pytest.raises(exceptions.UnboundVariablesError) as exc_info:
        nl.execute_datalog_program(f"p(i) :- {body}")
    assert exc_info.value.variables == variables
    assert ", ".join(variables) in str(exc_info.value)


def test_unbound_variables_in_aggregation_rule_rejected():
    nl = _voxel_engine(frontend.NeurolangDL)
    with pytest.raises(exceptions.UnboundVariablesError, match="i1, j1"):
        nl.execute_datalog_program(
            "n_close(i, count(s)) :- peak_reported(i, j, k, s) "
            "& (euclidean(i, j, k, i1, j1, k1) < 2.)"
        )


@ENGINES
@pytest.mark.parametrize("program", [
    "ans(s, t) :- title(s, t), ~regexp(t, 'default mode', 'i')",
    "p(s) :- title(s, t), regexp(t, 'default mode')",
])
def test_function_with_wrong_arguments_rejected(engine_class, program):
    nl = engine_class()
    nl.add_tuple_set([(1, "a default mode network")], name="title")
    with pytest.raises(WrongArgumentsInPredicateError) as exc_info:
        nl.execute_datalog_program(program)
    assert str(exc_info.value).startswith(
        "`regexp` is used with "
    )
    assert "but is the function regexp(regexp: str) -> " in str(
        exc_info.value
    )
    assert str(exc_info.value).endswith(
        ": The regions whose symbol name matches the regular expression."
    )


@pytest.mark.parametrize("head", ["ans(i)", "ans(i, m)"])
def test_unbound_variables_in_query_rejected(head):
    nl = _voxel_engine(frontend.NeurolangDL)
    with pytest.raises(exceptions.UnboundVariablesError) as exc_info:
        nl.execute_datalog_program(f"{head} :- voxel(i, j, k) & (i < m)")
    assert exc_info.value.rule is None
    assert str(exc_info.value).startswith(
        "In the query: the variable m appears only in `i < m`"
    )


@ENGINES
def test_unbound_head_variable_named_when_queried_unbound(engine_class):
    nl = _voxel_engine(engine_class)
    nl.execute_datalog_program(
        "far(i, s) :- peak_reported(i0, j, k, s) & (i0 != i)"
    )
    with pytest.raises(exceptions.UnboundVariablesError) as exc_info:
        nl.execute_datalog_program("ans(i, s) :- far(i, s)")
    assert exc_info.value.rule == "far"
    assert exc_info.value.variables == ("i",)


def test_unbound_head_variable_bound_by_query_constant():
    nl = _voxel_engine(frontend.NeurolangDL)
    res = nl.execute_datalog_program(
        """
        far(i, s) :- peak_reported(i0, j, k, s) & (i0 != i)
        ans(s) :- far(0, s)
        """
    )
    assert res.to_unnamed() == {("s2",)}


@ENGINES
def test_variable_defined_from_head_variable_bound_by_query_constant(
    engine_class
):
    """``d`` is defined from the head variable ``i``, bound by the query."""
    nl = _voxel_engine(engine_class)
    res = nl.execute_datalog_program(
        """
        near(i, s) :- peak_reported(i1, j, k, s) \
            & (d == euclidean(i, i, i, i1, j, k)) & (d < 1.5)
        ans(s) :- near(0, s)
        """
    )
    assert res.to_unnamed() == {("s1",)}


@pytest.mark.parametrize(
    "program",
    [
        "p(i) :- voxel(i, j, k) & ~peak_reported(i, j, k, s)",
        "ans(i) :- voxel(i, j, k) & ~peak_reported(i, j, k, s)",
    ],
)
def test_variables_only_in_negations_refused_when_written(program):
    nl = _voxel_engine(frontend.NeurolangDL)
    with pytest.raises(exceptions.NegativeFormulaNotSafeRangeException):
        nl.execute_datalog_program(program)


def test_variable_under_a_double_negation_is_bound():
    nl = _voxel_engine(frontend.NeurolangDL)
    res = nl.execute_datalog_program(
        "ans(s) :- ~(~peak_reported(i, j, k, s))"
    )
    assert res.to_unnamed() == {("s1",), ("s2",)}


def test_query_expression_of_a_negated_disjunction():
    nl = frontend.NeurolangDL()
    p = nl.add_tuple_set([(0,), (1,)], name="p")
    q = nl.add_tuple_set([(0,)], name="q")
    x = nl.new_symbol(name="x")
    assert nl.query((x,), ~(~p[x] | q[x])).to_unnamed() == {(1,)}


def test_head_variable_only_in_negation_refused_when_solved():
    nl = _voxel_engine(frontend.NeurolangDL)
    nl.execute_datalog_program("p(i, j, k) :- ~voxel(i, j, k)")
    with pytest.raises(exceptions.NegativeFormulaNotSafeRangeException):
        nl.execute_datalog_program("ans(i) :- p(i, j, k)")


@ENGINES
def test_functions_and_comparisons_on_bound_variables_accepted(
    engine_class
):
    nl = _voxel_engine(engine_class)
    res = nl.execute_datalog_program(
        """
        close(i, j, k, s) :- voxel(i, j, k) & peak_reported(i1, j1, k1, s) \
            & (euclidean(i, j, k, i1, j1, k1) < 2.)
        ans(i, j, k, s) :- close(i, j, k, s)
        """
    )
    assert res.to_unnamed() == {
        (0, 0, 0, "s1"), (1, 1, 1, "s1"), (1, 1, 1, "s2")
    }


@pytest.mark.parametrize(
    "rule, expected",
    [
        ("p(i, s) :- peak_reported(i0, j, k, s) & (i == i0 + 1)",
         {(1, "s1"), (2, "s2")}),
        ("p(e, s) :- peak_reported(i, j, k, s) & (e == d + 1) "
         "& (d == i * 10)", {(1, "s1"), (11, "s2")}),
        ("p(d, s) :- peak_reported(i, j, k, s) & (d == i)",
         {(0, "s1"), (1, "s2")}),
        ("p(d, s) :- peak_reported(i, j, k, s) & (d == 3)",
         {(3, "s1"), (3, "s2")}),
        ("p(i, s) :- peak_reported(i, j, k, s) & (d == euclidean(i, j, k, "
         "0, 0, 0)) & (d < 1)", {(0, "s1")}),
    ],
    ids=["expression", "chain", "variable", "constant", "function"],
)
def test_equality_defined_variables_accepted(rule, expected):
    nl = _voxel_engine(frontend.NeurolangDL)
    res = nl.execute_datalog_program(f"{rule}\nans(x, s) :- p(x, s)")
    assert res.to_unnamed() == expected


def test_neurolang_dl_aggregation():
    neurolang = frontend.NeurolangDL()
    q = neurolang.new_symbol(name="q")
    p = neurolang.new_symbol(name="p")
    r = neurolang.new_symbol(name="r")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")

    @neurolang.add_symbol
    def sum_(x):
        return sum(x)

    for i in range(10):
        q[i % 2, i] = True

    p[x, sum_(y)] = q[x, y]

    sol = neurolang.query(r(x, y), p(x, y))

    res_q = {(0, 2 + 4 + 6 + 8), (1, 1 + 3 + 5 + 7 + 9)}

    assert len(sol) == 2
    assert sol[r] == res_q
    assert sol[p] == res_q


def test_neurolang_dl_aggregation_direct_query():
    neurolang = frontend.NeurolangDL()
    q = neurolang.new_symbol(name="q")
    p = neurolang.new_symbol(name="p")
    x = neurolang.new_symbol(name="x")
    y = neurolang.new_symbol(name="y")

    @neurolang.add_symbol
    def sum_(x):
        return sum(x)

    for i in range(10):
        q[i % 2, i] = True

    p[x, sum_(y)] = q[x, y]

    sol = neurolang.query((x, y), p(x, y)).to_unnamed()

    res_q = {(0, 2 + 4 + 6 + 8), (1, 1 + 3 + 5 + 7 + 9)}

    assert sol == res_q


def test_neurolang_dl_aggregation_environment():
    neurolang = frontend.NeurolangDL()

    @neurolang.add_symbol
    def sum_(x):
        return sum(x)

    with neurolang.environment as e:
        for i in range(10):
            e.q[i % 2, i] = True

        e.p[e.x, sum_(e.y)] = e.q[e.x, e.y]
        sol = neurolang.query(e.r(e.x, e.y), e.p(e.x, e.y))

    res_q = {(0, 2 + 4 + 6 + 8), (1, 1 + 3 + 5 + 7 + 9)}

    assert len(sol) == 2
    assert sol["r"] == res_q
    assert sol["p"] == res_q


def test_neurolang_dl_aggregation_environment_direct_query():
    neurolang = frontend.NeurolangDL()

    @neurolang.add_symbol
    def sum_(x):
        return sum(x)

    with neurolang.environment as e:
        for i in range(10):
            e.q[i % 2, i] = True

        e.p[e.x, sum_(e.y)] = e.q[e.x, e.y]
        sol = neurolang.query((e.x, e.y), e.p(e.x, e.y)).to_unnamed()

    res_q = {(0, 2 + 4 + 6 + 8), (1, 1 + 3 + 5 + 7 + 9)}

    assert sol == res_q


def test_aggregation_number_of_arrivals():
    neurolang = frontend.NeurolangDL()

    @neurolang.add_symbol
    def agg_count(x) -> int:
        return len(x)

    with neurolang.environment as e:
        e.A[0, 1] = True
        e.A[1, 2] = True
        e.A[2, 3] = True
        e.reachable[e.x, e.y] = e.A[e.x, e.y]
        e.reachable[e.x, e.y] = e.reachable[e.x, e.z] & e.A[e.z, e.y]

        e.count_destinations[e.x, agg_count(e.y)] = e.reachable[e.x, e.y]

        res = neurolang.query((e.x, e.c), e.count_destinations(e.x, e.c))

    assert res.to_unnamed() == {(0, 3), (1, 2), (2, 1)}


def test_frontend_operators():
    neurolang = frontend.NeurolangDL()

    a = neurolang.new_symbol(name='a')

    b = a + 1

    assert isinstance(b, qre.Operation)
    assert b.expression.functor == exp.Constant(add)
    assert b.expression.args == (a.expression, exp.Constant(1))

    c = 1 + a

    assert isinstance(c, qre.Operation)
    assert c.expression.functor == exp.Constant(add)
    assert c.expression.args == (exp.Constant(1), a.expression)


@pytest.mark.parametrize(
    "aggregate, expected",
    [("count", {("a", 2), ("b", 1)}), ("max", {("a", 2), ("b", 5)})],
)
def test_query_with_aggregation_in_head(aggregate, expected):
    neurolang = frontend.NeurolangPDL()
    neurolang.add_tuple_set([(1, "a"), (2, "a"), (5, "b")], name="hits")
    sol = neurolang.execute_datalog_program(
        f"ans(t, {aggregate}(s)) :- hits(s, t)"
    )
    assert sol.columns == ("t", aggregate)
    assert sol.to_unnamed() == expected
    with neurolang.scope as e:
        sol = neurolang.query(
            (e.t, getattr(e, aggregate)(e.s)), e.hits(e.s, e.t)
        )
    assert sol.columns == ("t", aggregate)
    assert sol.to_unnamed() == expected


def engine_with_functions(frontend_class):
    """d2 has the groups 1, of 1 and 2, and 2, of 1 and 3."""
    neurolang = frontend_class()
    neurolang.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    neurolang.add_tuple_set([("alice", "cat"), ("bob", "dog")], name="pet")

    @neurolang.add_symbol
    def inc(x: int) -> int:
        return x + 1

    @neurolang.add_symbol
    def add_up(x: int, y: int) -> int:
        return x + y

    @neurolang.add_symbol
    def upper(s: str) -> str:
        return s.upper()

    @neurolang.add_symbol
    def first(t: Tuple[int, int]) -> int:
        return t[0]

    @neurolang.add_symbol
    def total(x: Iterable) -> int:
        return sum(x)

    @neurolang.add_symbol
    def half_sum(x: Union[Iterable, float]) -> float:
        return sum(x) / 2

    @neurolang.add_symbol
    def largest(x: np.typing.ArrayLike) -> int:
        return max(x)

    @neurolang.add_symbol
    def ends(x: Iterable) -> np.ndarray:
        return np.array([min(x), max(x)])

    @neurolang.add_symbol
    def width(ends: Any) -> int:
        return ends[1] - ends[0]

    neurolang.add_symbol(lambda x: max(x) - min(x), name="spread")
    neurolang.add_symbol(lambda x: x + 1, name="raw")
    neurolang.add_symbol(lambda x, y: x + y, name="raw_add")
    return neurolang


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
@pytest.mark.parametrize("program, expected", [
    ("ans(g, inc(x)) :- d2(g, x)", {(1, 2), (1, 3), (2, 2), (2, 4)}),
    (
        "h(inc(x), y) :- d2(x, y)\nans(x, y) :- h(x, y)",
        {(2, 1), (2, 2), (3, 1), (3, 3)},
    ),
    ("ans(g, add_up(g, x)) :- d2(g, x)", {(1, 2), (1, 3), (2, 3), (2, 5)}),
    ("ans(upper(n), k) :- pet(n, k)", {("ALICE", "cat"), ("BOB", "dog")}),
    ("ans(first((g, x))) :- d2(g, x)", {(1,), (2,)}),
    ("ans(log(x)) :- d2(g, x)", {(0.0,), (np.log(2),), (np.log(3),)}),
    ("r(1)\nr(inc(x)) :- r(x), (x < 3)\nans(x) :- r(x)", {(1,), (2,), (3,)}),
    # of a column, by its annotation or as it has none
    ("ans(g, total(x)) :- d2(g, x)", {(1, 3), (2, 4)}),
    ("ans(g, half_sum(x)) :- d2(g, x)", {(1, 1.5), (2, 2.0)}),
    ("ans(g, largest(x)) :- d2(g, x)", {(1, 2), (2, 3)}),
    (
        "e(g, ends(x)) :- d2(g, x)\nans(g, width(v)) :- e(g, v)",
        {(1, 1), (2, 2)},
    ),
    ("ans(g, spread(x)) :- d2(g, x)", {(1, 1), (2, 2)}),
    ("ans(g, x, raw(x)) :- d2(g, x)", {
        (1, 1, 2), (1, 2, 3), (2, 1, 2), (2, 3, 4)
    }),
])
def test_annotations_of_a_function_in_a_head(
    frontend_class, program, expected
):
    """A function of single values gives one for each row, not an array."""
    neurolang = engine_with_functions(frontend_class)
    sol = neurolang.execute_datalog_program(program)
    assert set(sol.to_unnamed()) == expected


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
@pytest.mark.parametrize("program, function", [
    ("ans(c) :- AGGREGATE[](d2(g, x) @ inc(x)) = c", "inc"),
    ("ans(c) :- AGGREGATE[](d2(g, x) @ log(x)) = c", "log"),
    ("ans(g, raw(x)) :- d2(g, x)", "raw"),
    ("ans(c) :- AGGREGATE[](d2(g, x) @ raw(x)) = c", "raw"),
    ("ans(g, raw_add(x, 1)) :- d2(g, x)", "raw_add"),
])
def test_function_of_single_values_applied_to_a_group_refused(
    frontend_class, program, function
):
    neurolang = engine_with_functions(frontend_class)
    with pytest.raises(
        exceptions.ForbiddenExpressionError,
        match=rf"in the body.*\(v == {function}\(x\)\)",
    ):
        neurolang.execute_datalog_program(program)


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
def test_aggregate_in_a_function_of_single_values_refused(frontend_class):
    """``max(x)`` would be that of each row, as in ``(v == inc(max(x)))``."""
    neurolang = engine_with_functions(frontend_class)
    with pytest.raises(
        exceptions.ForbiddenExpressionError, match="max is an aggregate"
    ):
        neurolang.execute_datalog_program("ans(g, inc(max(x))) :- d2(g, x)")


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
@pytest.mark.parametrize("program, aggregate", [
    ("ans(count()) :- hits(s, t)", "count"),
    ("ans(t, count()) :- hits(s, t)", "count"),
    ("ans[n](t, count(), max(s)) :- hits(s, t)", "count"),
    ("ans(count()) :- hits(s, t) | hits(s, t), (s > 1)", "count"),
    ("r(count()) :- hits(s, t)", "count"),
    ("ans(sum()) :- hits(s, t)", "sum"),
    ("ans(percentile()) :- hits(s, t)", "percentile"),
    ("ans(s) :- hits(s, t), (s > count())", "count"),
    ("ans(s, n) :- hits(s, t), (n == count())", "count"),
    ("ans(s) :- hits(s, t), ~(s > count())", "count"),
])
def test_aggregation_without_argument_refused(
    frontend_class, program, aggregate
):
    """``count()`` was 0 for every group."""
    neurolang = frontend_class()
    neurolang.add_tuple_set([(1, "a"), (2, "a"), (5, "b")], name="hits")
    with pytest.raises(
        exceptions.ForbiddenExpressionError, match=rf"{aggregate}\(x\)"
    ):
        neurolang.execute_datalog_program(program)


def test_aggregation_without_argument_in_an_expectation_refused():
    """``count()`` was 0 for every row."""
    neurolang = frontend.NeurolangPDL()
    neurolang.add_probabilistic_facts_from_tuples([(0.5, 1)], name="p")
    with pytest.raises(
        exceptions.ForbiddenExpressionError, match=r"count\(x\)"
    ):
        neurolang.execute_datalog_program(
            "ans(m) :- EXPECT[count(); p(x)] = m"
        )


def test_aggregation_of_a_tuple_in_a_condition():
    """``count`` is an aggregate, not the length of a tuple."""
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([((1, 5),)], name="tt")
    with pytest.raises(exceptions.ForbiddenExpressionError, match="AGGREGATE"):
        neurolang.execute_datalog_program("ans(m) :- tt(t), (m == count(t))")


def engine_with_pets(frontend_class):
    """alice has a cat and a dog, bob a dog; d is 1, 2 and 3."""
    neurolang = frontend_class()
    neurolang.add_tuple_set(
        [("alice", "cat"), ("alice", "dog"), ("bob", "dog")], name="pet"
    )
    neurolang.add_tuple_set([(1,), (2,), (3,)], name="d")
    return neurolang


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
@pytest.mark.parametrize("program, expected", [
    (
        "ans((n, count(k))) :- pet(n, k)",
        {(("alice", 2),), (("bob", 1),)},
    ),
    (
        "ans(n, (n, count(k))) :- pet(n, k)",
        {("alice", ("alice", 2)), ("bob", ("bob", 1))},
    ),
    ("ans((count(k), 1)) :- pet(n, k)", {((2, 1),)}),
    ("ans((x * 0, count(x))) :- d(x)", {((0, 3),)}),
    (
        "ans((n, (count(k), sum(m)))) :- pet(n, k), d(m)",
        {(("alice", (2, 12)),), (("bob", (1, 6)),)},
    ),
    (
        "ans((n, count(k))) :- pet(n, k), exists(x; d(x))",
        {(("alice", 2),), (("bob", 1),)},
    ),
    (
        "h((n, count(k))) :- pet(n, k)\nans(t) :- h(t)",
        {(("alice", 2),), (("bob", 1),)},
    ),
])
def test_aggregate_in_a_tuple_of_the_head(frontend_class, program, expected):
    """It is that of a group: ``count(k)`` was the length of each ``k``."""
    neurolang = engine_with_pets(frontend_class)
    sol = neurolang.execute_datalog_program(program)
    assert sol.to_unnamed() == expected


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
@pytest.mark.parametrize("body, aggregate", [
    ("(c == count(k))", "count"),
    ("(c == n), (count(k) > 2)", "count"),
    ("(c == n), ~(count(k) > 2)", "count"),
    ("(c == n), (n == 'bob' | count(k) > 3)", "count"),
    ("(c == n), exists(m; pet(n, m), (count(m) > 2))", "count"),
    ("(c == max(k))", "max"),
    ("(c == percentile(k, 50))", "percentile"),
    ("(c == n), d(count(k))", "count"),
])
def test_aggregate_in_a_body_refused(frontend_class, body, aggregate):
    neurolang = engine_with_pets(frontend_class)
    with pytest.raises(
        exceptions.ForbiddenExpressionError,
        match=f"^{aggregate} is an aggregate.*AGGREGATE",
    ):
        neurolang.execute_datalog_program(
            f"ans(n, c) :- pet(n, k), {body}"
        )


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
def test_symbol_named_as_an_aggregate_in_a_body(frontend_class):
    neurolang = engine_with_pets(frontend_class)
    neurolang.add_symbol(2, name="count")
    neurolang.add_symbol(lambda x: x + 1, name="max")
    sol = neurolang.execute_datalog_program("ans(x) :- d(x), (x == count)")
    assert sol.to_unnamed() == {(2,)}
    sol = neurolang.execute_datalog_program(
        "ans(x, v) :- d(x), (v == max(x))"
    )
    assert sol.to_unnamed() == {(1, 2), (2, 3), (3, 4)}
    sol = neurolang.execute_datalog_program("ans((1, max(x))) :- d(x)")
    assert sol.to_unnamed() == {((1, 2),), ((1, 3),), ((1, 4),)}


def test_function_without_argument_in_a_head():
    """One of the user, not an aggregation of the engine, is applied."""
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([(1, "a"), (2, "b")], name="hits")
    neurolang.add_symbol(lambda: 3, name="three")
    sol = neurolang.execute_datalog_program("ans(t, three()) :- hits(s, t)")
    assert sol.to_unnamed() == {("a", 3), ("b", 3)}


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
@pytest.mark.parametrize("program, expected", [
    ("ans(one, count(y)) :- d2(one, y)", {(1, 2)}),
    ("h(one, count(y)) :- d2(one, y)\nans(x, y) :- h(x, y)", {(1, 2)}),
    ("ans(one, count(y)) :- d2(one, y) | d2(y, one)", {(1, 2)}),
    ("ans(k, max(y)) :- d2(k, y)\nk := 2", {(2, 3)}),
    ("ans(k, max(y)) :- d2(k, y)\nk := 5", set()),
    ("ans(max(one)) :- d2(g, one)", {(3,)}),
    ("ans((g, count(one))) :- d2(g, one)", {((1, 2),), ((2, 2),)}),
    ("ans(percentile(one, 50)) :- d2(g, one)", {(1.5,)}),
    ("ans(g, percentile(y, 50 * one)) :- d2(g, y)", {(1, 1.5), (2, 2.)}),
])
def test_session_constant_beside_an_aggregate(
    frontend_class, program, expected
):
    """It is its value, but for the variable that is aggregated."""
    neurolang = frontend_class()
    neurolang.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    neurolang.add_symbol(1, name="one")
    sol = neurolang.execute_datalog_program(program)
    assert set(sol.to_unnamed()) == expected


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
@pytest.mark.parametrize("rule, expected", [
    ("h(w, count(y)) :- d2(w, y)", {(1, 2), (2, 2)}),
    ("h(w, y) :- d2(w, y), d2(w, z)", {(1, 1), (1, 2), (2, 1), (2, 3)}),
    ("h(x, percentile(w, 50)) :- d2(x, w)", {(1, 1.5), (2, 2.)}),
])
def test_variable_named_as_a_later_session_constant(
    frontend_class, rule, expected
):
    """A rule keeps the names it was written with as variables."""
    neurolang = frontend_class()
    neurolang.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    neurolang.execute_datalog_program(rule)
    neurolang.add_symbol(2, name="w")
    sol = neurolang.execute_datalog_program("ans(u, v) :- h(u, v)")
    assert sol.to_unnamed() == expected


def test_session_constant_beside_an_aggregate_names_its_column():
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([(1, 1), (2, 3)], name="d2")
    neurolang.add_symbol(1, name="one")
    sol = neurolang.execute_datalog_program("ans(one, count(y)) :- d2(one, y)")
    assert tuple(sol.columns) == ("one", "count")


def test_query_head_with_repeated_variable():
    neurolang = frontend.NeurolangDL()
    neurolang.add_tuple_set([(1, "a"), (2, "b")], name="hits")
    sol = neurolang.execute_datalog_program("ans(t, t) :- hits(s, t)")
    assert sol.columns == ("t", "t_1")
    assert sol.to_unnamed() == {("a", "a"), ("b", "b")}


@pytest.mark.parametrize(
    "frontend_class", [frontend.NeurolangDL, frontend.NeurolangPDL]
)
@pytest.mark.parametrize(
    "body, expected",
    [
        ("q(i1, di), v(i), (i == i1 + di)", {(1,)}),
        ("q(i1, di), (i == i1 + di), v(i)", {(1,)}),
        ("q(i1, di), v(i), (i == (i1 + di))", {(1,)}),
        ("q(i1, di), v(i), (i1 + di == i)", {(1,)}),
        ("q(i1, di), v(i), (i == i1 * 2)", {(0,)}),
        ("q(i1, di), v(i), (i == 2 + 3)", {(5,)}),
        ("q(i1, di), v(i), (i == i1 + di), (i == di * 1)", {(1,)}),
        ("q(i1, di), v(i), (i == i1 + di), (i == di * 5)", set()),
        ("q(i1, di), (i == i1 + di), (i == di * 5)", set()),
        ("q(i1, di), (i == i1 + di), (i == di * 1)", {(1,)}),
        ("q(i1, di), (i == i1 + di)", {(1,)}),
    ],
)
def test_equality_with_expression_on_bound_variable(
    frontend_class, body, expected
):
    nl = frontend_class()
    nl.add_tuple_set([(0,), (1,), (5,)], name="v")
    nl.add_tuple_set([(0, 1)], name="q")
    res = nl.execute_datalog_program(f"p(i) :- {body}\nans(i) :- p(i)")
    assert res.to_unnamed() == expected


@pytest.mark.parametrize(
    "frontend_class", [frontend.NeurolangDL, frontend.NeurolangPDL]
)
@pytest.mark.parametrize(
    "rule, expected",
    [
        ("ans(u) :- act(u, y) & (u == 'u')", {("u",)}),
        ("ans(u) :- act(u, y) & ('u' == u)", {("u",)}),
        ("ans(y) :- act(u, y) & (u == 'u')", {(1,)}),
        ("ans(u, y) :- act(u, y) & (u == 'y')", {("y", 4)}),
        ("ans(u) :- act(u, y) & other(u) & (u == 'u')", {("u",)}),
        ("ans(u, x) :- pair(u, x) & (x == 'x')", {("u", "x")}),
        ("ans(u, x) :- pair(u, x) & (u == 'x')", set()),
        ("ans(u) :- act(u, y) & ~other(u) & (u == 'u')", set()),
        ("ans(u) :- act(u, y) & ~other(u) & (u == 'y')", {("y",)}),
        ("ans(u, z) :- other(u) & (z == 'z')", {("u", "z"), ("a", "z")}),
    ],
)
def test_equality_to_a_string_constant_spelled_as_a_variable(
    frontend_class, rule, expected
):
    """GH-1086: the constant 'u' is a value, not the column of `u`."""
    nl = frontend_class()
    nl.add_tuple_set([("u", 1), ("a", 2), ("b", 3), ("y", 4)], name="act")
    nl.add_tuple_set([("u",), ("a",)], name="other")
    nl.add_tuple_set([("u", "x"), ("a", "u"), ("y", "y")], name="pair")
    res = nl.execute_datalog_program(rule)
    assert set(res.to_unnamed()) == expected


@pytest.mark.parametrize(
    "frontend_class", [frontend.NeurolangDL, frontend.NeurolangPDL]
)
def test_equality_with_expression_3d_neighbourhood(frontend_class):
    nl = frontend_class()
    grid = [(i, j, k) for i in range(4) for j in range(4) for k in range(4)]
    nl.add_tuple_set(grid, name="voxel")
    nl.add_tuple_set([(1, 1, 1, "s1"), (3, 0, 2, "s2")], name="peak_reported")
    nl.add_tuple_set([(0, 0, 0), (1, 0, 0), (0, 1, 0)], name="offset")
    res = nl.execute_datalog_program(
        "reports_close(i, j, k, s) :- peak_reported(i1, j1, k1, s), "
        "offset(di, dj, dk), (i == i1 + di), (j == j1 + dj), "
        "(k == k1 + dk), voxel(i, j, k)\n"
        "ans(i, j, k, s) :- reports_close(i, j, k, s)"
    )
    assert res.to_unnamed() == {
        (1, 1, 1, "s1"),
        (2, 1, 1, "s1"),
        (1, 2, 1, "s1"),
        (3, 0, 2, "s2"),
        (3, 1, 2, "s2"),
    }


GRID_SIDE = 60
N_PEAKS = 2000


def neighbourhood_peaks():
    """Return ``N_PEAKS`` peaks spread over the ``GRID_SIDE`` grid."""
    return [
        (
            (7 * n) % GRID_SIDE,
            (13 * n) % GRID_SIDE,
            (29 * n) % GRID_SIDE,
            n,
        )
        for n in range(N_PEAKS)
    ]


def count_neighbourhood_rows(queue):
    """
    Put in ``queue`` the rows of the one-rule neighbourhood query.

    The engine holds ``N_PEAKS`` peaks, the 27 offsets in
    ``{-1, 0, 1}`` ^ 3 and a ``GRID_SIDE`` ^ 3 voxel grid, so a cross
    product of the three relations would not finish.
    """
    nl = frontend.NeurolangPDL()
    side = range(GRID_SIDE)
    nl.add_tuple_set(
        [(i, j, k) for i in side for j in side for k in side], name="voxel"
    )
    nl.add_tuple_set(neighbourhood_peaks(), name="peak_reported")
    shifts = (-1, 0, 1)
    nl.add_tuple_set(
        [(a, b, c) for a in shifts for b in shifts for c in shifts],
        name="offset",
    )
    res = nl.execute_datalog_program(
        "reports_close(i, j, k, s) :- peak_reported(i1, j1, k1, s), "
        "offset(di, dj, dk), (i == i1 + di), (j == j1 + dj), "
        "(k == k1 + dk), voxel(i, j, k)\n"
        "ans(i, j, k, s) :- reports_close(i, j, k, s)"
    )
    queue.put(len(res))


def test_equality_with_expression_3d_neighbourhood_large_grid():
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(target=count_neighbourhood_rows, args=(queue,))
    process.start()
    process.join(timeout=60)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("the neighbourhood query did not finish in 60 s")

    def in_grid(c):
        return sum(0 <= c + d < GRID_SIDE for d in (-1, 0, 1))

    expected = sum(
        in_grid(i) * in_grid(j) * in_grid(k)
        for i, j, k, _ in neighbourhood_peaks()
    )
    assert queue.get(timeout=5) == expected


def test_neurolang_dl_attribute_access():
    neurolang = frontend.NeurolangDL()
    one_element = namedtuple("t", ("x", "y"))(1, 2)

    a = neurolang.add_tuple_set([(one_element,)], name="a")
    with neurolang.scope as e:
        e.q[e.x] = a[e.x]
        e.r[e.y] = a[e.w] & (e.y == e.w.x)
        res = neurolang.solve_all()

    q = res["q"]
    r = res["r"]
    assert len(q) == 1
    el = next(iter(q))[0]
    assert el == one_element
    assert r.to_unnamed() == {(one_element.x,)}


def test_neurolang_dl_set_destroy():
    neurolang = frontend.NeurolangDL()
    contains_ = neurolang.add_symbol(contains)

    a = neurolang.add_tuple_set([(frozenset((0, 1, 2)),)], name="a")
    with neurolang.scope as e:
        e.q[e.y] = a[e.x] & contains_(e.x, e.y)
        res = neurolang.solve_all()

    q = res["q"].to_unnamed()
    assert len(q) == 3
    assert set(q) == {(0,), (1,), (2,)}


def test_neurolang_dl_region_destroy():
    neurolang = frontend.NeurolangDL()
    contains_ = neurolang.add_symbol(contains)

    voxels1 = np.array([[1, 0, 0], [1, 1, 0]])
    voxels2 = np.array([[2, 0, 0]])

    region1 = ExplicitVBR(voxels1, np.eye(4))
    region2 = ExplicitVBR(voxels2, np.eye(4))

    regions = neurolang.add_tuple_set(
        [(region1,), (region2,)], name="regions"
    )

    with neurolang.scope as e:
        e.ans[e.v] = regions[e.r] & contains_(e.r, e.v)
        res = neurolang.solve_all()

    ans = res["ans"].to_unnamed()
    assert len(ans) == 3
    expected = {
        ((1, 0, 0),),
        ((1, 1, 0),),
        ((2, 0, 0),),
    }
    assert {tuple(tuple(v) for v in row) for row in ans} == expected


def test_neurolang_dl_region_destroy_non_region_ignored():
    neurolang = frontend.NeurolangDL()
    contains_ = neurolang.add_symbol(contains)

    numbers = neurolang.add_tuple_set(
        [(1,), (2,), (3,)], name="numbers"
    )

    with neurolang.scope as e:
        e.ans[e.v] = numbers[e.n] & contains_(e.n, e.v)
        res = neurolang.solve_all()

    ans = res["ans"].to_unnamed()
    assert len(ans) == 3
    expected = {(1,), (2,), (3,)}
    assert set(ans) == expected


def test_neurolang_dl_region_destroy_tuple_edb_column():
    neurolang = frontend.NeurolangDL()
    contains_ = neurolang.add_symbol(contains)

    numbers = neurolang.add_tuple_set(
        [("a", (1, 2, 3))], name="numbers"
    )

    with neurolang.scope as e:
        e.ans[e.l, e.v] = numbers[e.l, e.t] & contains_(e.t, e.v)
        res = neurolang.solve_all()

    ans = res["ans"].to_unnamed()
    assert len(ans) == 3
    expected = {
        ("a", 1),
        ("a", 2),
        ("a", 3),
    }
    assert set(ans) == expected


def test_neurolang_dl_region_destroy_multicolumn():
    neurolang = frontend.NeurolangDL()
    contains_ = neurolang.add_symbol(contains)

    voxels1 = np.array([[1, 0, 0], [1, 1, 0]])
    voxels2 = np.array([[2, 0, 0]])

    region1 = ExplicitVBR(voxels1, np.eye(4))
    region2 = ExplicitVBR(voxels2, np.eye(4))

    regions = neurolang.add_tuple_set(
        [("A", region1), ("B", region2)], name="regions"
    )

    with neurolang.scope as e:
        e.ans[e.l, e.v] = regions[e.l, e.r] & contains_(e.r, e.v)
        res = neurolang.solve_all()

    ans = res["ans"].to_unnamed()
    assert len(ans) == 3
    expected = {
        ("A", (1, 0, 0)),
        ("A", (1, 1, 0)),
        ("B", (2, 0, 0)),
    }
    assert {
        (row[0], tuple(row[1])) for row in ans
    } == expected


def test_neurolang_dl_region_destroy_tuple_coords():
    neurolang = frontend.NeurolangDL()
    contains_ = neurolang.add_symbol(contains)

    voxels1 = np.array([[1, 0, 0], [1, 1, 0]])
    voxels2 = np.array([[2, 0, 0]])

    region1 = ExplicitVBR(voxels1, np.eye(4))
    region2 = ExplicitVBR(voxels2, np.eye(4))

    regions = neurolang.add_tuple_set(
        [("A", region1), ("B", region2)], name="regions"
    )

    with neurolang.scope as e:
        e.ans[e.l, e.x, e.y, e.z] = regions[e.l, e.r] & contains_(e.r, (e.x, e.y, e.z))
        res = neurolang.solve_all()

    ans = res["ans"].to_unnamed()
    assert len(ans) == 3
    expected = {
        ("A", 1, 0, 0),
        ("A", 1, 1, 0),
        ("B", 2, 0, 0),
    }
    assert set(ans) == expected



SCHAEFER_INIT = """
schaefer_voxels(i, j, k, l) :- schaefer(l, r), contains(r, (i, j, k)).
schaefer_label(l) :- schaefer(l, r)
labels(l, i, j, k) :- schaefer_voxels(i, j, k, l)
"""
SCHAEFER_NAMES = {1: "17Networks_LH_A", 2: "17Networks_LH_B", 3: "17Networks_RH_C"}


def _small_atlas_regions():
    """
    Return the labelled regions of a small 3-parcel atlas image.

    Returns
    -------
    list of tuple
        ``(label, region)`` rows, as the engines load deterministic
        atlases.
    """
    import nibabel

    data = np.zeros((4, 3, 2), dtype=np.int16)
    data[0, :, 0] = 1
    data[1:3, 0, :] = 2
    data[3, 2, 1] = 3
    image = nibabel.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0]))
    regions = ExplicitVBR.from_spatial_image_labels(image, [1, 2, 3])
    return [(SCHAEFER_NAMES[k], regions[k]) for k in (1, 2, 3)], data


def test_schaefer_shaped_engine_keeps_atlas_regions():
    nl = frontend.NeurolangPDL()
    rows, data = _small_atlas_regions()
    nl.add_tuple_set(rows, name="schaefer")
    declared_type = nl.symbol_table["schaefer"].type

    nl.execute_datalog_program(SCHAEFER_INIT)

    assert nl.symbol_table["schaefer"].type == declared_type
    regions = nl.execute_datalog_program("ans(l, r) :- schaefer(l, r)")
    assert set(regions.to_unnamed()) == set(rows)
    assert all(
        isinstance(region, ExplicitVBR) for _, region in regions.to_unnamed()
    )

    expected = {
        (name, *map(int, voxel))
        for label, name in SCHAEFER_NAMES.items()
        for voxel in np.argwhere(data == label)
    }
    labels = nl.execute_datalog_program("ans(l, i, j, k) :- labels(l, i, j, k)")
    assert set(labels.to_unnamed()) == expected
    voxels = nl.execute_datalog_program(
        "ans(i, j, k, l) :- schaefer_voxels(i, j, k, l)"
    )
    assert {(l, i, j, k) for i, j, k, l in voxels.to_unnamed()} == expected
    label_names = nl.execute_datalog_program("ans(l) :- schaefer_label(l)")
    assert set(label_names.to_unnamed()) == {(name,) for name in SCHAEFER_NAMES.values()}


@pytest.mark.skip
@patch(
    "neurolang.frontend.neurosynth_utils."
    "NeuroSynthHandler.ns_region_set_from_term"
)
def test_neurosynth_region(mock_ns_regions):
    mock_ns_regions.return_value = {
        ExplicitVBR(np.array([[1, 0, 0], [1, 1, 0]]), np.eye(4))
    }
    neurolang = frontend.NeurolangDL()
    s = neurolang.load_neurosynth_term_regions(
        "gambling", 10, "gambling_regions"
    )
    res = neurolang[s]
    mock_ns_regions.assert_called()

    assert res.type == AbstractSet[Tuple[ExplicitVBR]]
    assert res.value == frozenset((t,) for t in mock_ns_regions.return_value)


def test_a_comparison_of_constants_is_kept_as_an_expression():
    """Python would compute ``2 > 1``, and ``~True`` is -2."""
    tr = qre.TranslateExpressionToFrontEndExpression(frontend.NeurolangDL())
    comparison = exp.Constant(gt)(exp.Constant(2), exp.Constant(1))

    translated = tr.walk(comparison)

    assert translated.expression == comparison
    assert (~translated).expression == exp.Constant(invert)(comparison)


def test_translate_expression_to_fronted_expression():
    qr = frontend.NeurolangDL()
    tr = qre.TranslateExpressionToFrontEndExpression(qr)

    assert tr.walk(exp.Constant(1)) == 1

    symbol_exp = exp.Symbol("a")
    symbol_fe = tr.walk(symbol_exp)
    assert symbol_fe.expression == symbol_exp
    assert symbol_fe.query_builder == tr.query_builder

    fa_exp = symbol_exp(exp.Constant(1))
    fa_fe = symbol_fe(1)
    fa_fe_tr = tr.walk(fa_exp)
    assert fa_fe_tr.expression == fa_exp
    assert fa_fe_tr == fa_fe

    fact_exp = Fact(fa_exp)
    fact_fe = tr.walk(fact_exp)
    assert fact_fe.expression == fact_exp
    assert fact_fe.consequent == fa_fe

    imp_exp = Implication(
        symbol_exp(exp.Symbol("x")), exp.Symbol("b")(exp.Symbol("x"))
    )
    imp_fe = tr.walk(imp_exp)
    assert imp_fe.expression == imp_exp
    assert imp_fe.consequent == tr.walk(imp_exp.consequent)
    assert imp_fe.antecedent == tr.walk(imp_exp.antecedent)


@pytest.mark.skip(reason="sugar needs to be updated")
def test_first_column_sugar_body_s():
    qr = frontend.NeurolangDL()
    qr.add_tuple_set({
        ('one', 1), ('two', 2)
    }, name='dd')

    with qr.scope as e:
        e.s[e.x] = (e.x == e.y) & e.dd('one', e.y)
        e.r[e.x] = (e.x == (e.dd.s['one']))
        res_all = qr.solve_all()

    assert res_all['r'] == res_all['s']


@pytest.mark.skip(reason="sugar needs to be updated")
def test_first_column_sugar_head_s():
    qr = frontend.NeurolangDL()
    qr.add_tuple_set({
        (1, 'one'), (2, 'two')
    }, name='dd')

    with qr.scope as e:
        e.r.s['one'] = e.dd('one')
        res_all = qr.solve_all()

    assert set(res_all['r']) == {('one', 1)}


def test_head_constant():
    qr = frontend.NeurolangDL()
    qr.add_tuple_set({
        (1,)
    }, name='dd')

    with qr.scope as e:
        e.r['one', e.x] = e.dd(e.x)
        res_all = qr.solve_all()

    assert set(res_all['r']) == {('one', 1)}


def test_numpy_mixin_adds_functions():
    nl = frontend.NeurolangDL()
    functions = ["exp", "log", "log10", "cos", "sin", "tan"]

    p = nl.add_tuple_set([(i,) for i in np.arange(1, 10)], name="P")

    for func in functions:
        assert exp.Symbol(func) in nl.symbol_table
        with nl.scope as e:
            e.q[e.x, e.y] = p[e.x] & (e.y == getattr(e, func)(e.x))
            res = nl.solve_all()

        assert set(res["q"]) == {
            (i, getattr(np, func)(i)) for i in np.arange(1, 10)
        }


def test_symbol_eq_user_function_extended_projection():
    """
    Regression test: `e.out_var == user_func[e.in_var]` inside a scope must
    produce an ExtendedProjection column (not a Python bool).

    Before the fix, `Symbol.__eq__` returned a plain bool in logic-programming
    mode, so the conjunction body contained True/False instead of an IR
    equality expression, and the rule was silently dropped or raised an error.
    """
    nl = frontend.NeurolangDL()

    terms = nl.add_tuple_set([("Hello",), ("World",)], name="terms")

    @nl.add_symbol
    def word_lower(name: str) -> str:
        return name.lower()

    with nl.scope as e:
        e.lower_terms[e.term, e.lower] = (
            terms[e.term] & (e.lower == word_lower[e.term])
        )
        res = nl.solve_all()

    assert set(res["lower_terms"]) == {
        ("Hello", "hello"),
        ("World", "world"),
    }


def _count(x) -> int:
    return len(x)


@pytest.mark.parametrize(
    "frontend_class", [frontend.NeurolangDL, frontend.NeurolangPDL]
)
@pytest.mark.parametrize(
    "query,expected",
    [
        ("ans(n) :- AGGREGATE[](study(s) @ count(s)) = n", {(3,)}),
        (
            "ans(t, n) :- AGGREGATE[t](mentions(s, t) @ count(s)) = n",
            {("pain", 2), ("emotion", 1)},
        ),
        # the brackets group, whatever the head has
        (
            "ans(n) :- AGGREGATE[t](mentions(s, t) @ count(s)) = n",
            {(2,), (1,)},
        ),
        (
            "q(n) :- AGGREGATE[t](mentions(s, t) @ count(s)) = n\n"
            "ans(n) :- q(n)",
            {(2,), (1,)},
        ),
        # a result that is known selects the groups
        (
            "ans(t) :- AGGREGATE[t](mentions(s, t) @ count(s)) = 1",
            {("emotion",)},
        ),
        (
            "ans(s) :- AGGREGATE[s](mentions(s, t) @ count(t)) = s",
            set(),
        ),
    ],
)
def test_aggregate_in_ans_query(frontend_class, query, expected):
    nl = frontend_class()
    if frontend_class is frontend.NeurolangDL:
        nl.add_symbol(_count, name="count")
    nl.add_tuple_set([(1,), (2,), (3,)], name="study")
    nl.add_tuple_set(
        [(1, "pain"), (2, "pain"), (1, "emotion")], name="mentions"
    )
    res = nl.execute_datalog_program(query)
    assert res is not None
    assert set(map(tuple, res.as_pandas_dataframe().values)) == expected


@pytest.mark.parametrize("query, variable", [
    ("ans(n) :- AGGREGATE[z](mentions(s, t) @ count(s)) = n", "z"),
    ("ans(t, n) :- AGGREGATE[z](mentions(s, t) @ count(s)) = n", "t"),
    ("ans(t, s, n) :- AGGREGATE[t](mentions(s, t) @ count(s)) = n", "s"),
])
def test_aggregate_refuses_variables_out_of_its_groups(query, variable):
    """A variable of the brackets is one of the body, and one of the head
    is in the brackets or is the result."""
    nl = frontend.NeurolangPDL()
    nl.add_tuple_set([(1, "pain"), (2, "pain")], name="mentions")
    with pytest.raises(
        exceptions.ForbiddenExpressionError,
        match=f"{variable} (of the head|is used inside)",
    ):
        nl.execute_datalog_program(query)


@pytest.mark.parametrize("result", ["n + 1", "1 + 2"])
def test_aggregate_refuses_a_computed_result(result):
    """The result is a variable or a constant: an expression is refused
    with the way to write it."""
    nl = frontend.NeurolangPDL()
    nl.add_tuple_set([(1, "pain"), (2, "pain")], name="mentions")
    with pytest.raises(
        exceptions.NeuroLangFrontendException, match="variable or a constant"
    ):
        nl.execute_datalog_program(
            f"ans(t) :- AGGREGATE[t](mentions(s, t) @ count(s)) = {result}"
        )


def _weighed(frontend_class=frontend.NeurolangPDL):
    nl = frontend_class()
    nl.add_tuple_set(
        [("a", 1), ("a", 2), ("b", 1), ("b", 3), ("c", 7)], name="w"
    )
    nl.add_tuple_set([("a",), ("b",)], name="r")
    nl.add_tuple_set([(1,), (2,), (3,), (4,)], name="d")
    return nl


SUMS = {"a": 3, "b": 4, "c": 7}


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
@pytest.mark.parametrize("body, holds", [
    ("AGGREGATE[g](w(g, x) @ sum(x)) = n, n > 3", lambda g, n: n > 3),
    ("r(g), AGGREGATE[g](w(g, x) @ sum(x)) = n", lambda g, n: g in "ab"),
    (
        "AGGREGATE[g](w(g, x) @ sum(x)) = n, n > 3, r(g)",
        lambda g, n: n > 3 and g in "ab",
    ),
    ("AGGREGATE[g](w(g, x) @ sum(x)) = n, ~r(g)", lambda g, n: g == "c"),
    (
        "AGGREGATE[g](w(g, x) @ sum(x)) = n, (r(g) | n == 7)",
        lambda g, n: g in "ab" or n == 7,
    ),
    # several, whose variables inside are each its own
    (
        "AGGREGATE[g](w(g, x) @ sum(x)) = n, "
        "AGGREGATE[g](w(g, x) @ count(x)) = 2",
        lambda g, n: g in "ab",
    ),
    (
        "AGGREGATE[g](w(g, x) @ sum(x)) = n, AGGREGATE[](d(x) @ max(x)) = m, "
        "(m == n)",
        lambda g, n: n == 4,
    ),
    # a group bound by the rest of the body, a variable renamed apart
    (
        "w(g, y), AGGREGATE[g](w(g, x) @ sum(x)) = n, (n == 2 * y + 1)",
        lambda g, n: g == "a",
    ),
])
def test_aggregate_is_a_conjunct(frontend_class, body, holds):
    """AGGREGATE is joined with the other conjuncts of a body, in a query
    and in a rule."""
    expected = {(g, n) for g, n in SUMS.items() if holds(g, n)}
    for program in (
        f"ans(g, n) :- {body}", f"q(g, n) :- {body}\nans(g, n) :- q(g, n)"
    ):
        result = _weighed(frontend_class).execute_datalog_program(program)
        assert set(result.to_unnamed()) == expected


@pytest.mark.parametrize("comparison, holds", [
    ("AGGREGATE[g](w(g, x) @ sum(x)) > 3", lambda n: n > 3),
    ("AGGREGATE[g](w(g, x) @ sum(x)) == 3", lambda n: n == 3),
    ("4 >= AGGREGATE[g](w(g, x) @ sum(x))", lambda n: n <= 4),
    (
        "AGGREGATE[g](w(g, x) @ sum(x)) != AGGREGATE[](d(x) @ count(x))",
        lambda n: n != 4,
    ),
    # another relation compared with
    ("d(y), AGGREGATE[g](w(g, x) @ sum(x)) == y", lambda n: n <= 4),
])
def test_aggregate_is_compared_directly(comparison, holds):
    result = _weighed().execute_datalog_program(f"ans(g) :- {comparison}")
    assert set(result.to_unnamed()) == {
        (g,) for g, n in SUMS.items() if holds(n)
    }


@pytest.mark.parametrize("bound, expected", [(1, True), (2, False)])
def test_aggregate_in_a_yes_or_no_question(bound, expected):
    assert _weighed().execute_datalog_program(
        f"ans() :- d(1), AGGREGATE[](r(g) @ count(g)) > {bound}"
    ) is expected


@pytest.mark.parametrize("query, variable", [
    ("ans(g, n) :- w(g, x), AGGREGATE[g](w(g, x) @ sum(x)) = n", "x"),
    ("ans(x) :- d(x), AGGREGATE[](d(x) @ max(x)) > x", "x"),
    ("ans(n) :- d(y), AGGREGATE[](d(x) @ sum(x * y)) = n", "y"),
    # the result of an AGGREGATE read inside another one
    (
        "ans(n) :- AGGREGATE[](d(x) @ count(x)) = n, "
        "AGGREGATE[](d(n) @ sum(n)) = m", "n",
    ),
    # aggregated, so a variable, though a constant of the program is so named
    ("x := 2\nans(g, n) :- w(g, x), AGGREGATE[g](w(g, x) @ sum(x)) = n", "x"),
    # the result has the name of a variable inside, and is read elsewhere
    ("ans(g, x) :- AGGREGATE[g](w(g, x) @ count(x)) = x, d(x)", "x"),
    ("h(g) :: x / 10 :- AGGREGATE[g](w(g, x) @ sum(x)) = n", "x"),
    ("ans(n, p) :- AGGREGATE[](d(x) @ sum(x)) = n, PROB[d(x)] = p", "x"),
])
def test_aggregate_refuses_a_variable_used_inside_and_outside(query, variable):
    with pytest.raises(
        exceptions.ForbiddenExpressionError,
        match=f"{variable} is used inside .* brackets.* rename it",
    ):
        _weighed().execute_datalog_program(query)


@pytest.mark.parametrize("query", [
    "ans(g) :- r(g), ~(AGGREGATE[g](w(g, x) @ sum(x)) > 3)",
    "ans(g) :- (r(g) | AGGREGATE[g](w(g, x) @ sum(x)) > 3)",
    "ans(g) :- r(g), exists(n; AGGREGATE[g](w(g, x) @ sum(x)) = n)",
    "ans(g) :- (r(g), AGGREGATE[g](w(g, x) @ sum(x)) = n) // r(g)",
    "ans(p) :- PROB[r(g), AGGREGATE[g](w(g, x) @ sum(x)) > 3] = p",
    "ans(m) :- AGGREGATE[](AGGREGATE[g](w(g, x) @ sum(x)) = n @ max(n)) = m",
    "q(g, m) :- AGGREGATE[g](AGGREGATE[g](w(g, x) @ sum(x)) = n @ max(n)) = m",
    "(r(g), AGGREGATE[g](w(g, x) @ sum(x)) > 3) -: h(g)",
])
def test_aggregate_out_of_a_conjunct_is_refused(query):
    with pytest.raises(
        exceptions.ForbiddenExpressionError,
        match="AGGREGATE must be a conjunct",
    ):
        _weighed().execute_datalog_program(query)


@pytest.mark.parametrize("program, expected", [
    # beside a probabilistic atom, and a PROB
    (
        "ans(g, PROB) :- p(g), AGGREGATE[g](w(g, x) @ sum(x)) > 3",
        {("b", .4)},
    ),
    (
        "ans(g, u) :- PROB[p(g)] = u, AGGREGATE[g](w(g, x) @ sum(x)) = 3",
        {("a", .5)},
    ),
    ("ans(g, n, PROB) :- p(g), AGGREGATE[g](w(g, x) @ count(x)) = n",
     {("a", 2, .5), ("b", 2, .4)}),
    # in a rule with a probabilistic head: the probability is the result
    (
        "h(g) :: n / 10 :- AGGREGATE[g](w(g, x) @ sum(x)) = n\n"
        "ans(g, PROB) :- h(g)",
        {("a", .3), ("b", .4), ("c", .7)},
    ),
    (
        "h(g) :: n / 10 :- r(g), AGGREGATE[g](w(g, x) @ sum(x)) = n\n"
        "ans(g, PROB) :- h(g)",
        {("a", .3), ("b", .4)},
    ),
    (
        "h(g) ^ n / 14 :- AGGREGATE[g](w(g, x) @ sum(x)) = n\n"
        "ans(g, PROB) :- h(g), r(g)",
        {("a", 3 / 14), ("b", 4 / 14)},
    ),
    (
        "PROB[h(g, n)] :- p(g), AGGREGATE[g](w(g, x) @ sum(x)) = n\n"
        "ans(g, n, u) :- h(g, n, u)",
        {("a", 3, .5), ("b", 4, .4)},
    ),
])
def test_aggregate_in_a_probabilistic_rule(program, expected):
    nl = _weighed()
    nl.add_probabilistic_facts_from_tuples([(.5, "a"), (.4, "b")], name="p")
    result = nl.execute_datalog_program(program)
    assert {
        tuple(round(v, 9) if isinstance(v, float) else v for v in row)
        for row in result.to_unnamed()
    } == {
        tuple(round(v, 9) if isinstance(v, float) else v for v in row)
        for row in expected
    }


@pytest.mark.parametrize("head, result", [
    ("q(g, 3)", "3"), ("q(g, three)", "three")
])
def test_a_constant_result_of_aggregate_selects(head, result):
    """Also if the head has it, and if it is a constant of the session."""
    nl = _weighed()
    nl.add_symbol(3, name="three")
    rows = nl.execute_datalog_program(
        f"{head} :- AGGREGATE[g](w(g, x) @ sum(x)) = {result}\n"
        "ans(g, n) :- q(g, n)"
    )
    assert set(rows.to_unnamed()) == {("a", 3)}


@pytest.mark.parametrize("program, expected", [
    (
        "q(g, three, n) :- AGGREGATE[g](w(g, x), x < three @ sum(x)) = n\n"
        "ans(g, y, n) :- q(g, y, n)", {("a", 3, 3), ("b", 3, 1)},
    ),
    (
        "bound := 1 + 2\n"
        "ans(g) :- AGGREGATE[g](w(g, x), x < bound @ sum(x)) >= bound",
        {("a",)},
    ),
    # in the expression aggregated too, read with a PROB
    (
        "ans(g) :- AGGREGATE[g](w(g, x), PROB[d(x)] = p @ sum(p * three)) "
        "> three",
        {("a",), ("b",)},
    ),
    (
        "ans(g, n) :- AGGREGATE[g](w(g, x), w(g, three) @ sum(x * three)) = n",
        {("b", 12)},
    ),
])
def test_a_constant_is_used_inside_and_outside_of_aggregate(program, expected):
    """It is no variable, whether of the session or of the program."""
    nl = _weighed()
    nl.add_symbol(3, name="three")
    assert set(nl.execute_datalog_program(program).to_unnamed()) == expected


def test_a_constant_of_a_module_is_used_inside_and_outside_of_aggregate(
    tmp_path
):
    """Also in the program that imports it, and in a module that does."""
    (tmp_path / "bound.dl").write_text("bound := 3")
    (tmp_path / "m.dl").write_text(
        ".import('bound.dl')\n"
        "q(g, bound) :- AGGREGATE[g](w(g, x) @ sum(x)) = bound"
    )
    result = _weighed().execute_datalog_program(
        f".import('{tmp_path / 'm.dl'}')\n"
        "p(g, bound) :- AGGREGATE[g](w(g, x) @ sum(x)) = bound\n"
        "ans(g, h) :- p(g, n), q(h, m), "
        "AGGREGATE[g](w(g, x), x < bound @ sum(x)) >= bound"
    )
    assert set(result.to_unnamed()) == {("a", "a")}


@pytest.mark.parametrize("rule, expected", [
    ("{}(g, x) :- AGGREGATE[g](w(g, x) @ sum(x)) = x", set(SUMS.items())),
    ("{}(g, y) :- AGGREGATE[g, y](w(g, x), d(y) @ max(x)) = y",
     {("a", 2), ("b", 3)}),
])
def test_the_result_of_aggregate_has_the_name_of_another_variable(
    rule, expected
):
    """Of the one aggregated, or of a group, which it selects."""
    for program in (
        rule.format("ans"), rule.format("q") + "\nans(g, n) :- q(g, n)"
    ):
        result = _weighed().execute_datalog_program(program)
        assert set(result.to_unnamed()) == expected


def test_a_rule_of_an_aggregate_alone_leaves_no_other_rule():
    nl = _weighed()
    nl.execute_datalog_program("q(n, g) :- AGGREGATE[g](w(g, x) @ sum(x)) = n")
    solution = nl.solve_all()
    assert not any(symbol.is_fresh for symbol in nl.program_ir.symbol_table)
    assert set(solution["q"].to_unnamed()) == {(n, g) for g, n in SUMS.items()}


def test_aggregate_beside_an_aggregate_of_the_head():
    """The head aggregates the results: they were not grouped by."""
    result = _weighed().execute_datalog_program(
        "q(n, count(g)) :- AGGREGATE[g](w(g, x) @ count(x)) = n\n"
        "ans(n, m) :- q(n, m)"
    )
    assert set(result.to_unnamed()) == {(2, 2), (1, 1)}


def _expression_session():
    nl = frontend.NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    nl.add_symbol(lambda x: x + 1, name="inc", type_=Callable[[int], int])
    nl.add_symbol(1, name="one")
    nl.add_symbol(2, name="two")
    return nl


@pytest.mark.parametrize("program, by_hand, expected", [
    (
        "r(g, sum(x * two)) :- d2(g, x), d2(g, two)\nans(g, n) :- r(g, n)",
        "r(g, sum(v)) :- d2(g, x), d2(g, two), (v == x * two)\n"
        "ans(g, n) :- r(g, n)",
        {(1, 6)},
    ),
    (
        "ans(x, max(a + 1)) :- d(a), d(x), (x == a)",
        "ans(x, max(v)) :- d(a), d(x), (x == a), (v == a + 1)",
        {(1, 2), (2, 3), (3, 4)},
    ),
    (
        "h(x, max(y + one)) :- d2(x, y)\nans(x, z) :- h(x, z)",
        "h(x, max(v)) :- d2(x, y), (v == y + one)\nans(x, z) :- h(x, z)",
        {(1, 3), (2, 4)},
    ),
    (
        "ans(x, max(inc(y))) :- d2(x, y)",
        "ans(x, max(v)) :- d2(x, y), (v == inc(y))",
        {(1, 3), (2, 4)},
    ),
    (
        "ans(m, n) :- AGGREGATE[m](d2(m, x) @ sum(x + m)) = n",
        "ans(m, n) :- AGGREGATE[m](d2(m, x), (v == x + m) @ sum(v)) = n",
        {(1, 5), (2, 8)},
    ),
    (
        "r(percentile(x, 100 - 50)) :- d(x)\nans(q) :- r(q)",
        "r(percentile(x, 50)) :- d(x)\nans(q) :- r(q)",
        {(2,)},
    ),
    (
        "h(x) :: percentile(y / 2, 50) :- d2(x, y)\nans(x, PROB) :- h(x)",
        "h(x) :: percentile(v, 50) :- d2(x, y), (v == y / 2)\n"
        "ans(x, PROB) :- h(x)",
        {(1, 0.75), (2, 1)},
    ),
])
def test_an_aggregate_of_an_expression(program, by_hand, expected):
    """It reads the constants of the session, its functions and ``==``."""
    for text in (program, by_hand):
        rows = _expression_session().execute_datalog_program(text)
        assert set(rows.to_unnamed()) == expected


@pytest.mark.parametrize(
    "expression", ["x - mean(x)", "x - percentile(x, 50)"]
)
def test_an_aggregate_inside_an_aggregated_expression_is_refused(expression):
    """It would be read one value at a time, and give 0."""
    with pytest.raises(exceptions.NeuroLangException):
        _expression_session().execute_datalog_program(
            f"ans(sum({expression})) :- d(x)"
        )


@pytest.mark.parametrize("frontend_class", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
def test_region_contains_constant_point(frontend_class):
    """The labels of the regions with a voxel: an atlas lookup."""
    neurolang = frontend_class()
    neurolang.add_symbol(contains, name="contains")
    region1 = ExplicitVBR(np.array([[1, 0, 0], [1, 1, 0]]), np.eye(4))
    region2 = ExplicitVBR(np.array([[2, 0, 0]]), np.eye(4))
    neurolang.add_tuple_set(
        [("A", region1), ("B", region2)], name="atlas"
    )

    res = neurolang.execute_datalog_program(
        "ans(l) :- atlas(l, r) & contains(r, (1, 1, 0))"
    )

    assert set(res.to_unnamed()) == {("A",)}


def test_a_string_constant_ending_in_a_backslash_stays_a_string():
    """A string compared in a selection is a literal of the expression the
    backend evaluates: its backslashes are escaped, else ``'z\\'`` would
    escape its closing quote and the rest of the expression be code."""
    nl = frontend.NeurolangDL()
    nl.add_tuple_set([("a\\",), ("q",)], name="r")
    nl.execute_datalog_program("q(x) :- r(x) & (x != 'z\\')\n"
                               "p(x) :- r(x) & (x != 'a\\')")
    solution = nl.solve_all()
    assert set(solution["q"].as_pandas_dataframe()["x"]) == {"a\\", "q"}
    assert set(solution["p"].as_pandas_dataframe()["x"]) == {"q"}


def test_rows_of_a_head_with_a_repeated_variable_are_not_lost():
    nl = frontend.NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="u")
    nl.add_tuple_set([("a", "b"), ("b", "a")], name="v")

    res = nl.execute_datalog_program(
        "p(y, y) :- u(y)\np(y, x) :- v(y, x)\nans(y, x) :- p(y, x)"
    )

    assert set(res) == {
        ("a", "a"), ("b", "b"), ("c", "c"), ("a", "b"), ("b", "a")
    }


@pytest.mark.parametrize(
    "program, expected",
    [
        (
            "ans(x) :- (x == y), (y == z), t(z), u(z)",
            {("a",)},
        ),
    ],
)
def test_equalities_between_variables_in_the_chase(program, expected):
    nl = frontend.NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="u")
    nl.add_tuple_set([("a",), ("d",)], name="t")
    assert set(nl.execute_datalog_program(program)) == expected


@pytest.mark.parametrize("constraint", [False, True])
@pytest.mark.parametrize(
    "program",
    [
        "p(x) :- u(x), (1 == 2)\nans(x) :- p(x), t(x)",
        "q(x) :- u(x), (x == 'a'), (1 == 2)\nans(x) :- q(x)",
        "q(x) :- u(x), u(y), (x == y), (1 == 2)\nans(x) :- q(x)",
        "q(x) :- u(x), (1 == 2)\nans(x) :- q(x)",
    ],
)
def test_a_false_condition_gives_no_row(program, constraint):
    nl = frontend.NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",)], name="u")
    nl.add_tuple_set([("a",)], name="t")
    if constraint:
        with nl.environment as e:
            nl.add_constraint(e.zz1[e.x], e.zz2[e.x])
    assert set(nl.execute_datalog_program(program)) == set()


DETERMINISTIC_USES_OF_G = [
    "ans(x, z) :- d(x), (z == g(x))",
    "ans(x) :- d(x), (z == g(x))",
    "ans(x) :- d(x), (x > g(x))",
    "ans(x) :- d(x), (x == 1 + g(x))",
    "ans(x) :- d(x), ~(x == g(x))",
    "ans(x) :- d(x), ((x == g(x)) | (x == 1))",
    "ans(x) :- d(x), ~exists(z; d(z), (z == g(x)))",
    "r(x) :- d(x), (z == g(x))\nans(x) :- r(x)",
]
PROBABILISTIC_USES_OF_G = [
    "ans(x, PROB) :- p(x), (x == g(x))",
    "ans(x, PROB) :- p(x), (z == g(x))",
    "ans(x, u) :- PROB[p(x), (x == g(x))] = u",
    "ans(m) :- EXPECT[g(x); p(x)] = m",
]


def engine_for_functions(engine):
    nl = engine()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    if engine is frontend.NeurolangPDL:
        nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.4, 2)], name="p")
    return nl


@pytest.mark.parametrize("engine, program", [
    (engine, program)
    for engine in (frontend.NeurolangDL, frontend.NeurolangPDL)
    for program in DETERMINISTIC_USES_OF_G
] + [
    (frontend.NeurolangPDL, program) for program in PROBABILISTIC_USES_OF_G
])
def test_an_undefined_function_is_named(engine, program):
    with pytest.raises(SymbolNotFoundError, match="g is not a function"):
        engine_for_functions(engine).execute_datalog_program(program)


@pytest.mark.parametrize("engine", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
@pytest.mark.parametrize("statement, error, name", [
    ("g(1)", ForbiddenExpressionError, "g"),
    ("g := 3", SymbolNotFoundError, "3"),
])
def test_a_relation_or_constant_used_as_a_function_is_told(
    engine, statement, error, name
):
    with pytest.raises(error, match=f"^{name} is not a function"):
        engine_for_functions(engine).execute_datalog_program(
            f"{statement}\nans(x) :- d(x), (z == g(x))"
        )


@pytest.mark.parametrize("engine", [
    frontend.NeurolangDL, frontend.NeurolangPDL
])
def test_a_rule_can_be_added_before_its_function(engine):
    nl = engine_for_functions(engine)
    nl.execute_datalog_program("r(x, z) :- d(x), (z == g(x))")
    assert len(nl.execute_datalog_program("ans(x) :- d(x), (x == u)")) == 3

    def g(x: int) -> int:
        return x + 1

    nl.add_symbol(g)
    assert set(nl.execute_datalog_program("ans(x, z) :- r(x, z)")) == {
        (1, 2), (2, 3), (3, 4)
    }


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(x) :- u(x), (y == 'a'), (y == 'b')", set()),
        ("ans(x) :- u(x), (y == 'a'), (y == 'a')", {("a",), ("b",)}),
        ("ans(x) :- b(x), (x == True)", {(True,)}),
    ],
)
def test_repeated_equalities_and_truth_values(program, expected):
    nl = frontend.NeurolangPDL()
    nl.add_tuple_set([("a",), ("b",)], name="u")
    nl.add_tuple_set([(True,), (False,)], name="b")
    assert set(nl.execute_datalog_program(program)) == expected


def test_comparison_with_a_boolean_constant():
    nl = frontend.NeurolangDL()
    nl.add_tuple_set([(True,), (False,)], name="b")

    res = nl.execute_datalog_program("ans(x) :- b(x), (x != True)")

    assert set(res) == {(False,)}


@pytest.mark.parametrize(
    "frontend_class", [frontend.NeurolangDL, frontend.NeurolangPDL]
)
def test_aggregate_a_variable_of_a_region_point(frontend_class):
    """A variable of the point stays in the tuple of ``contains`` when the
    rule's variables are resolved."""
    neurolang = frontend_class()
    neurolang.add_symbol(contains, name="contains")
    region1 = ExplicitVBR(np.array([[1, 0, 0], [1, 1, 0]]), np.eye(4))
    region2 = ExplicitVBR(np.array([[2, 0, 0]]), np.eye(4))
    neurolang.add_tuple_set(
        [("A", region1), ("B", region2)], name="atlas"
    )

    res = neurolang.execute_datalog_program(
        "p(l, max(i)) :- atlas(l, r), contains(r, (i, j, k))\n"
        "ans(l, i) :- p(l, i)"
    )

    assert set(res.to_unnamed()) == {("A", 1), ("B", 2)}


@pytest.mark.parametrize(
    "frontend_class", [frontend.NeurolangDL, frontend.NeurolangPDL]
)
@pytest.mark.parametrize("body, expected", [
    ("n(x, x + 1)", {1, 2}),
    ("n(x + 1, x + 1), p(x)", {3}),
    ("p(x), ~n(x, x + 1)", {3}),
    ("p(x), (n(x, x + 2) | n(x + 1, x + 1))", {3}),
    ("p(x), exists(y; n(y, x * y), (y > 1))", {1}),
    ("p(x), odd(x + 1)", {2}),
])
def test_expression_inside_an_atom(frontend_class, body, expected):
    nl = frontend_class()
    nl.add_tuple_set([(1, 2), (2, 3), (4, 4)], name="n")
    nl.add_tuple_set([(1,), (2,), (3,)], name="p")
    nl.add_symbol(
        lambda x: x % 2 == 1, name="odd", type_=Callable[[int], bool]
    )

    res = nl.execute_datalog_program(f"ans(x) :- {body}")

    assert set(res.to_unnamed()) == {(x,) for x in expected}


def test_expression_inside_an_atom_does_not_bind_its_variables():
    nl = frontend.NeurolangDL()
    nl.add_tuple_set([(1, 2), (2, 3)], name="n")

    with pytest.raises(NeuroLangException, match="x"):
        nl.execute_datalog_program("ans(x) :- n(y, x + 1)")


def test_probabilistic_query_of_a_function_of_a_constant():
    nl = frontend.NeurolangPDL()
    nl.add_tuple_set([(1, 2), (2, 3), (3, 2)], name="n")
    nl.add_symbol(lambda x: x + 1, name="f", type_=Callable[[int], int])

    res = nl.execute_datalog_program("""
    h(x, y) :- n(x, y).
    ans(x) :- h(x, f(1))
    """)

    assert set(res.to_unnamed()) == {(1,), (3,)}


@pytest.mark.parametrize("program, expected", [
    ("ans(z) :- r(x, y), (z == y + 'c')", {("ac",), ("bc",)}),
    ("ans(x) :- r(x, y), (y + 'c' == 'ac')", {(1,)}),
    ("ans(x) :- r(x, y), (y + 'c' == 'ac'), (same(x) > 0)", {(1,)}),
    ("ans(x) :- r(x, y), (x ** -1 < 0.5), (same(x) > 0)", {(4,)}),
])
def test_operations_pandas_does_not_evaluate(program, expected):
    nl = frontend.NeurolangDL()
    nl.add_tuple_set([(1, "a"), (4, "b")], name="r")
    nl.add_symbol(lambda x: x, name="same")

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == expected


@pytest.mark.parametrize("program, expected", [
    ("ans(y) :- n(x), (y == (-2) ** x)", {(4,), (-8,)}),
    ("ans(y) :- n(x), (y == (-0.5) ** x)", {(.25,), (-.125,)}),
    ("ans(x) :- n(x), ((-2) ** x > 0)", {(2,)}),
])
def test_power_of_a_negative_number(program, expected):
    nl = frontend.NeurolangDL()
    nl.add_tuple_set([(2,), (3,)], name="n")

    res = nl.execute_datalog_program(program)

    assert {tuple(row) for row in res} == expected


def test_power_of_a_negated_variable():
    nl = frontend.NeurolangDL()
    nl.add_tuple_set([(2,), (3,)], name="n")

    with nl.scope as e:
        e.q[e.y] = e.n[e.x] & (e.y == (-e.x) ** 2)
        res = nl.query((e.y,), e.q(e.y))

    assert {tuple(row) for row in res} == {(4,), (9,)}


def test_a_function_defining_a_shared_variable_sees_the_rows_left():
    """It is not computed for the rows that another atom on its argument
    drops, nor are the relations it relates multiplied."""
    nl = frontend.NeurolangDL()
    nl.add_tuple_set([(i,) for i in range(1000)], name="a")
    nl.add_tuple_set([(1,), (2,)], name="few")
    nl.add_tuple_set([(1,), (3,)], name="b")
    called_with = []

    def inverse(x):
        called_with.append(x)
        return 6 // x

    nl.add_symbol(inverse, name="inverse")

    res = nl.execute_datalog_program(
        "ans(x, z) :- a(x), few(x), b(z), "
        "(w == inverse(x)), (w == inverse(z) + 1)"
    )

    assert {tuple(row) for row in res} == {(2, 3)}
    assert sorted(set(called_with)) == [1, 2, 3]


@pytest.mark.parametrize("terms", ("x, 'a', x", "x, x, 'a'"))
def test_repeated_variable_around_a_constant(terms):
    nl = frontend.NeurolangDL()
    nl.add_tuple_set([("a", "a", "a"), ("b", "a", "c")], name="e")

    res = nl.execute_datalog_program(f"ans(x) :- e({terms})")

    assert [tuple(row) for row in res] == [("a",)]
