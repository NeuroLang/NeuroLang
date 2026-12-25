"""Tests of the solution of the ground program of recursive atoms."""

import math
import random

import pytest

from nl_expr.exceptions import UnsupportedSolverError
from nl_expr.expression_walker import add_match
from nl_expr.expressions import FunctionApplication, Symbol
from nl_expr.logic import (
    Conjunction, Disjunction, Implication, Negation, Union
)

from ..ground_circuit import (
    Evaluate, Fact, References, is_monus, solve_components
)

FACTS = 5
WORLDS = frozenset(range(2 ** FACTS))
FACT_WORLDS = [
    frozenset(w for w in WORLDS if w >> i & 1) for i in range(FACTS)
]


class MaxProduct(Evaluate):
    """The probability of the most probable derivation."""

    @add_match(Fact)
    def fact(self, fact):
        return fact.probability

    @add_match(Conjunction)
    def times(self, conjunction):
        values = [self.walk(formula) for formula in conjunction.formulas]
        return None if None in values else math.prod(values)

    @add_match(Disjunction)
    def plus(self, disjunction):
        values = [self.walk(formula) for formula in disjunction.formulas]
        kept = [value for value in values if value is not None]
        return max(kept) if kept else None


class WorldSemiring(Evaluate):
    """The set of the worlds in which a formula is true."""

    @add_match(Fact)
    def fact(self, fact):
        return FACT_WORLDS[fact.variable]

    @add_match(Conjunction, is_monus)
    def monus(self, conjunction):
        left, negation = conjunction.formulas
        left, right = self.walk(left), self.walk(negation.formula)
        return left if left is None or right is None else left - right

    @add_match(Conjunction)
    def times(self, conjunction):
        values = [self.walk(formula) for formula in conjunction.formulas]
        return None if None in values else WORLDS.intersection(*values)

    @add_match(Disjunction)
    def plus(self, disjunction):
        values = [self.walk(formula) for formula in disjunction.formulas]
        kept = [value for value in values if value is not None]
        return frozenset().union(*kept) if kept else None


class RecordedValues(dict):
    """The values of the atoms, with the evaluations that set them: an atom
    and the values of the atoms its formula refers to at the time."""

    def __init__(self, formulas):
        super().__init__()
        self.formulas, self.evaluations = formulas, []

    def __setitem__(self, key, value):
        refs = References().walk(self.formulas[key])
        self.evaluations.append((key, tuple(self.get(ref) for ref in refs)))
        super().__setitem__(key, value)


def recorded(semiring, formulas, atoms):
    """The evaluations of the atoms, in order, and the values of the roots."""
    semiring.values = RecordedValues(formulas)
    values = solve_components(PROGRAM(formulas), atoms, semiring)
    return semiring.values.evaluations, values


def ATOM(name):
    return Symbol(str(name))()


def PROGRAM(formulas):
    return Union(tuple(map(Implication, formulas, formulas.values())))


def AND(*formulas):
    return Conjunction(formulas)


def OR(*formulas):
    return Disjunction(formulas)


def MONUS(left, right):
    return Conjunction((left, Negation(right)))


def holds(formula, world, atoms):
    """Whether the formula is true in the world, if the `atoms` are."""
    if isinstance(formula, Fact):
        return bool(world >> formula.variable & 1)
    if isinstance(formula, FunctionApplication):
        return formula in atoms
    if isinstance(formula, Conjunction) and is_monus(formula):
        left, negation = formula.formulas
        return holds(left, world, atoms) and not holds(
            negation.formula, world, atoms
        )
    quantifier = all if isinstance(formula, Conjunction) else any
    return quantifier(holds(f, world, atoms) for f in formula.formulas)


def least_models(formulas):
    """The worlds in which each atom is in the least model of the ground
    program, by brute force over the worlds."""
    models = {key: set() for key in formulas}
    for world in WORLDS:
        atoms, changed = set(), True
        while changed:
            new = {
                key for key, formula in formulas.items()
                if holds(formula, world, atoms)
            }
            changed, atoms = new != atoms, new
        for key in atoms:
            models[key].add(world)
    return {key: frozenset(worlds) for key, worlds in models.items()}


def solve(formulas, atoms):
    values = solve_components(PROGRAM(formulas), atoms, WorldSemiring())
    return [value or frozenset() for value in values]


def facts(*numbers):
    return [Fact(n, .5) for n in numbers]


def test_atom_without_formula_is_false():
    (f0,) = facts(0)
    formulas = {ATOM("a"): AND(f0, ATOM("b"))}
    values = solve_components(
        PROGRAM(formulas), [ATOM("a"), ATOM("b")], WorldSemiring()
    )
    assert values == [None, None]


def test_formula_that_shares_its_parts_is_evaluated_once():
    """Each level is the conjunction or disjunction of the level below
    twice: as a tree, the formula has 2 ** 41 nodes."""
    formula = facts(0)[0]
    for level in range(40):
        formula = (AND if level % 2 else OR)(formula, formula)
    assert WorldSemiring().walk(formula) == FACT_WORLDS[0]


def test_formula_that_shares_its_parts_is_walked_once():
    """Each level is the conjunction or disjunction of the level below
    twice: as a tree, the formula has 2 ** 41 nodes."""
    a, b = ATOM("a"), ATOM("b")
    formula = b
    for level in range(40):
        formula = (AND if level % 2 else OR)(formula, formula)
    assert solve({a: formula, b: facts(0)[0]}, [a]) == [FACT_WORLDS[0]]


def random_formulas(rng, atoms=4):
    """Disjunctions of conjunctions, some of them minus a fact: the atoms
    refer to each other only in positive positions."""
    keys = [ATOM(key) for key in range(atoms)]

    def leaf():
        return rng.choice(
            facts(*range(FACTS)) + [rng.choice(keys)] * 2
        )

    def body():
        conjunction = AND(leaf(), leaf())
        if rng.random() < .3:
            return MONUS(conjunction, rng.choice(facts(*range(FACTS))))
        return conjunction

    return {
        key: OR(*(body() for _ in range(rng.randint(1, 3))))
        for key in keys
    }


@pytest.mark.parametrize("seed", range(10))
def test_solution_is_the_least_model_in_each_world(seed):
    formulas = random_formulas(random.Random(seed))
    expected = least_models(formulas)
    assert solve(formulas, list(formulas)) == [
        expected[key] for key in formulas
    ]


@pytest.mark.parametrize("seed", range(20))
def test_atom_is_evaluated_again_only_if_a_reference_changed(seed):
    formulas = random_formulas(random.Random(seed), atoms=6)
    evaluations, _ = recorded(WorldSemiring(), formulas, list(formulas))
    last = {}
    for key, references in evaluations:
        assert last.get(key) != references
        last[key] = references


def test_atoms_of_a_cycle_are_updated_after_those_they_refer_to():
    """``a`` refers to ``b`` and ``c``, ``b`` to ``c`` and ``c`` to ``a``:
    the first round updates ``c``, then ``b`` and ``a``, but not ``b`` first
    as the order of the references does."""
    f0, f1, f2 = facts(0, 1, 2)
    a, b, c = ATOM("a"), ATOM("b"), ATOM("c")
    formulas = {a: OR(f0, b, c), b: OR(f1, c), c: OR(f2, a)}
    evaluations, _ = recorded(WorldSemiring(), formulas, [a])
    assert [key for key, _ in evaluations[:3]] == [c, b, a]


def test_atoms_that_did_not_change_are_not_evaluated_again():
    """After ``b`` and ``a`` gave their values in the first round and ``b``
    its second, ``a`` does not change and ``b`` is not evaluated again."""
    f0, f1 = facts(0, 1)
    a, b = ATOM("a"), ATOM("b")
    formulas = {a: OR(f0, b), b: OR(f1, a)}
    evaluations, (value,) = recorded(WorldSemiring(), formulas, [a])
    assert [key for key, _ in evaluations] == [b, a, b, a]
    assert value == FACT_WORLDS[0] | FACT_WORLDS[1]


def test_equal_instances_of_an_atom_are_the_same_atom():
    """The program refers to its atoms through new instances, equal to
    those that it shares otherwise."""
    f0, f1 = facts(0, 1)
    shared = {name: ATOM(name) for name in "ab"}

    def solved(atom):
        formulas = {
            atom("a"): OR(f0, AND(atom("b"), f1)),
            atom("b"): OR(atom("a"), f1),
        }
        return solve(formulas, [atom("a"), atom("b")])

    a, b = shared.values()
    expected = least_models({a: OR(f0, AND(b, f1)), b: OR(a, f1)})
    assert solved(ATOM) == solved(shared.get) == list(expected.values())


def test_atom_needed_by_the_negated_formula_is_not_negated():
    """``a and not (a and f)`` is ``a and not f``: the negation does not
    make the cycle one of the negated atom."""
    f0, f1, f2 = facts(0, 1, 2)
    a = ATOM("a")
    formulas = {a: OR(f0, MONUS(AND(a, f1), AND(a, f2)))}
    assert solve(formulas, [a]) == [least_models(formulas)[a]]


@pytest.mark.parametrize("disjunction", (
    lambda a, f1, f2: OR(a),
    lambda a, f1, f2: OR(AND(a, f1), AND(f2, a)),
), ids=("one formula", "every disjunct requires it"))
def test_atom_that_every_disjunct_requires_is_not_negated(disjunction):
    """``(a and f1 or a and f2) and not (a and f2)`` is not negated in the
    cycle of ``a``: the disjunction implies `a`."""
    f0, f1, f2 = facts(0, 1, 2)
    a = ATOM("a")
    formulas = {a: OR(f0, MONUS(disjunction(a, f1, f2), AND(a, f2)))}
    assert solve(formulas, [a]) == [least_models(formulas)[a]]


def test_atom_that_a_disjunction_does_not_require_is_negated():
    """``(a or f1) and not (a and f2)`` is not ``(a or f1) and not f2``: the
    disjunction does not need `a` to be true."""
    f0, f1, f2 = facts(0, 1, 2)
    a = ATOM("a")
    formulas = {a: OR(f0, MONUS(OR(a, f1), AND(a, f2)))}
    with pytest.raises(
        UnsupportedSolverError, match="own recursive component"
    ):
        solve_components(PROGRAM(formulas), [a], WorldSemiring())


@pytest.mark.parametrize("cycle", (
    lambda f0, f1: {ATOM("a"): MONUS(f0, ATOM("a"))},
    lambda f0, f1: {
        ATOM("a"): MONUS(f0, ATOM("b")), ATOM("b"): MONUS(f1, ATOM("a"))
    },
    lambda f0, f1: {
        ATOM("a"): OR(f0, MONUS(f1, ATOM("b"))), ATOM("b"): AND(f0, ATOM("a"))
    },
), ids=("self", "even cycle", "negation behind a positive cycle"))
def test_negated_atom_in_its_own_component_is_declined(cycle):
    formulas = cycle(*facts(0, 1))
    with pytest.raises(UnsupportedSolverError):
        solve_components(PROGRAM(formulas), [ATOM("a")], WorldSemiring())


@pytest.mark.parametrize("negation_in_a_conjunction", (
    lambda f0, f1, a: AND(f1, a, Negation(a)),
    lambda f0, f1, a: AND(Negation(a), f1),
), ids=("not the second of three", "first of two"))
def test_negation_outside_a_monus_in_its_own_component_is_declined(
    negation_in_a_conjunction
):
    f0, f1 = facts(0, 1)
    a = ATOM("a")
    formulas = {a: OR(f0, negation_in_a_conjunction(f0, f1, a))}
    with pytest.raises(UnsupportedSolverError):
        solve_components(PROGRAM(formulas), [a], WorldSemiring())


def test_semiring_without_monus_is_declined():
    f0, f1 = facts(0, 1)
    with pytest.raises(UnsupportedSolverError):
        solve_components(
            PROGRAM({ATOM("a"): MONUS(f0, f1)}), [ATOM("a")], MaxProduct()
        )


def test_chain_of_atoms_longer_than_the_recursion_limit(recursion_limit):
    length = 5 * recursion_limit
    formulas = {
        ATOM(i): AND(Fact(i, .999), ATOM(i + 1)) for i in range(length - 1)
    }
    formulas[ATOM(length - 1)] = Fact(length - 1, .999)
    (value,) = solve_components(PROGRAM(formulas), [ATOM(0)], MaxProduct())
    assert value == pytest.approx(.999 ** length)
