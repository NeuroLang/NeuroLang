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

from .. import ground_circuit
from ..ground_circuit import (
    ConjoinedReferences, Evaluate, Fact, ReferredStates, References,
    is_monus, solve_components
)

FACTS = 5
WORLDS = frozenset(range(2 ** FACTS))
FACT_WORLDS = [
    frozenset(w for w in WORLDS if w >> i & 1) for i in range(FACTS)
]


class MaxProduct(Evaluate):
    """The probability of the most probable derivation: its ``plus`` is
    idempotent and absorbs ``times`` for probabilities."""

    idempotent = True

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

    idempotent = True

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


def root_worlds(root, formulas):
    """The worlds in which `root` holds in the least model, by brute force."""
    models = least_models(formulas)
    return frozenset(
        world for world in WORLDS if holds(
            root, world, {key for key in formulas if world in models[key]}
        )
    )


def test_conjoined_references_count_the_atoms_of_a_derivation():
    """A rule instance conjoins its atoms, a disjunction is one of its
    disjuncts, and the right of ``left and not right`` is not derived."""
    a, b, c = ATOM("a"), ATOM("b"), ATOM("c")
    f0, f1 = facts(0, 1)
    conjoined = ConjoinedReferences({a, b})
    assert conjoined.walk(OR(f0, AND(a, f1), AND(OR(a, b), f0))) == 1
    assert conjoined.walk(AND(f0, a, OR(b, c))) == 2
    assert conjoined.walk(MONUS(AND(a, f0), AND(b, f1))) == 1
    assert conjoined.walk(AND(c, f0)) == 0


def test_referred_states_are_the_regions_without_the_ancestors():
    """``a -> b -> c -> a`` and ``b -> d``: below `a`, `b` reaches `c` and
    `d`; below `a` and `b`, `c` reaches itself only, and `a` is False."""
    a, b, c, d = (ATOM(name) for name in "abcd")
    f0, f1 = facts(0, 1)
    formulas = {
        a: OR(f0, AND(b, f1)), b: OR(AND(c, f0), AND(d, f1)),
        c: OR(f1, AND(a, f0)), d: OR(f0, AND(b, f0)),
    }
    depends_on = {
        key: dict.fromkeys(References().walk(formula))
        for key, formula in formulas.items()
    }
    referred = ReferredStates(list(formulas), depends_on, formulas)
    bits = referred.bits
    assert referred.children((a, referred.whole)) == [
        (b, bits[b] | bits[c] | bits[d])
    ]
    assert referred.children((b, bits[b] | bits[c] | bits[d])) == [
        (c, bits[c]), (d, bits[d])
    ]
    assert referred.children((c, bits[c])) == []


def random_cyclic_formulas(rng, atoms=5, conjoined=1):
    """A fact or conjunctions of a fact and up to `conjoined` atoms, some of
    them minus a fact: the atoms refer to each other in many cycles, and
    the rules are linear for one atom."""
    keys = [ATOM(key) for key in range(atoms)]

    def body():
        conjunction = AND(
            rng.choice(facts(*range(FACTS))),
            *rng.sample(keys, rng.randint(1, conjoined))
        )
        if rng.random() < .3:
            return MONUS(conjunction, rng.choice(facts(*range(FACTS))))
        return conjunction

    return {
        key: OR(
            rng.choice(facts(*range(FACTS))),
            *(body() for _ in range(rng.randint(1, 3)))
        )
        for key in keys
    }


@pytest.mark.parametrize("seed", range(20))
def test_cycles_of_a_single_root_are_broken(seed, limit, breaking):
    """A component of linear rules that one formula refers to has the
    values of its derivations in which no atom is below itself, those of
    the least model; with no state allowed, it is solved by the
    fixpoint."""
    rng = random.Random(seed)
    formulas = random_cyclic_formulas(rng)
    root = OR(ATOM(0), AND(ATOM(rng.randrange(1, 5)), facts(0)[0]))
    expected = [root_worlds(root, formulas)]
    semiring = WorldSemiring()
    assert [
        value or frozenset() for value in
        solve_components(PROGRAM(formulas), [root], semiring)
    ] == expected
    limit("max_cycle_breaking_states", 0)
    assert solve(formulas, [root]) == expected


def test_component_of_non_linear_rules_keeps_the_fixpoint(breaking):
    """A derivation of `a` conjoins `b` and `c`, of its component: its
    states would multiply, every atom gets its value from the fixpoint."""
    f0, f1, f2 = facts(0, 1, 2)
    a, b, c = ATOM("a"), ATOM("b"), ATOM("c")
    formulas = {
        a: OR(f0, AND(b, c, f1)), b: OR(f1, AND(a, f2)), c: OR(f2, AND(a, f0))
    }
    semiring = WorldSemiring()
    assert solve_components(PROGRAM(formulas), [a], semiring) == [
        least_models(formulas)[a]
    ]
    assert set(semiring.values) == {a, b, c}


def test_component_of_a_single_root_has_values_for_its_entries_only(breaking):
    """The atoms that the root refers to have the values of their
    derivations; the others of the component, none: the atoms of the
    states have theirs."""
    f0, f1, f2 = facts(0, 1, 2)
    a, b, c = ATOM("a"), ATOM("b"), ATOM("c")
    formulas = {a: OR(f0, AND(b, f1)), b: OR(AND(a, f2), c), c: AND(a, f1)}
    semiring = WorldSemiring()
    assert solve_components(PROGRAM(formulas), [a], semiring) == [
        least_models(formulas)[a]
    ]
    assert set(semiring.values).intersection(formulas) == {a}


def ring_formulas(length, chords=()):
    """``0 -> 1 -> ... -> 0``, each atom a fact or a fact and the next, and
    the atoms that the `chords` pairs refer to also."""
    keys = [ATOM(i) for i in range(length)]
    formulas = {
        key: OR(Fact(i, .5), AND(keys[(i + 1) % length], Fact(4, .5)))
        for i, key in enumerate(keys)
    }
    for start, end in chords:
        formulas[keys[start]] = OR(
            formulas[keys[start]], AND(keys[end], Fact(3, .5))
        )
    return keys, formulas


@pytest.mark.parametrize("length", [1, 2, 4])
def test_component_that_is_a_simple_cycle_keeps_the_fixpoint(length, breaking):
    """Each atom refers to one atom of the component, so there is no path
    to choose and the states would be about as many as the atoms squared:
    every atom has its value, those of the fixpoint."""
    keys, formulas = ring_formulas(length)
    semiring = WorldSemiring()
    assert solve_components(PROGRAM(formulas), [keys[0]], semiring) == [
        least_models(formulas)[keys[0]]
    ]
    assert set(semiring.values) == set(keys)


def test_component_that_is_a_simple_cycle_with_a_chord_is_broken(breaking):
    """One atom refers to two atoms of the component: a path to choose,
    and only the entry has its value."""
    keys, formulas = ring_formulas(4, chords=[(0, 2)])
    semiring = WorldSemiring()
    assert solve_components(PROGRAM(formulas), [keys[0]], semiring) == [
        least_models(formulas)[keys[0]]
    ]
    assert set(semiring.values).intersection(keys) == {keys[0]}


def test_cycles_are_not_broken_by_default(monkeypatch):
    """With the default configuration the cycles go to the fixpoint, and no
    state is counted: every atom of the component has its value."""
    def fail(*args):
        raise AssertionError("break_cycles was called")

    monkeypatch.setattr(ground_circuit, "break_cycles", fail)
    keys, formulas = ring_formulas(4, chords=[(0, 2)])
    semiring = WorldSemiring()
    assert solve_components(PROGRAM(formulas), [keys[0]], semiring) == [
        least_models(formulas)[keys[0]]
    ]
    assert set(semiring.values) == set(keys)


def test_component_of_several_referrers_is_solved_by_the_fixpoint(breaking):
    """Two roots refer to a ring with a chord: the fixpoint gives every
    atom of the component its value."""
    keys, formulas = ring_formulas(4, chords=[(0, 2)])
    semiring = WorldSemiring()
    models = least_models(formulas)
    assert solve_components(
        PROGRAM(formulas), [keys[0], keys[1]], semiring
    ) == [models[keys[0]], models[keys[1]]]
    assert set(semiring.values) == set(keys)


def test_states_of_a_component_past_the_limit(limit):
    """A complete graph of 4 atoms has 13 states from one of them, the
    entry with all the atoms and each other atom with each set of the
    atoms but the entry that has it: one fewer allowed and the fixpoint
    is solved instead, with the same values."""
    keys = [ATOM(i) for i in range(4)]
    formulas = {
        key: OR(Fact(i, .5), *(
            AND(other, Fact(FACTS - 1, .5)) for other in keys
            if other is not key
        ))
        for i, key in enumerate(keys)
    }
    expected = [least_models(formulas)[keys[0]]]
    for allowed, entries in ((13, {keys[0]}), (12, set(keys))):
        limit("max_cycle_breaking_states", allowed)
        semiring = WorldSemiring()
        assert solve_components(
            PROGRAM(formulas), [keys[0]], semiring
        ) == expected
        assert set(semiring.values).intersection(formulas) == entries


def test_cycle_of_atoms_longer_than_the_recursion_limit(
    recursion_limit, breaking
):
    """With a chord, so that it is not a simple cycle, which keeps the
    fixpoint: only the entry has its value. Its states are about as many
    as its atoms squared, so it is only a little longer than the limit."""
    length = recursion_limit + 100
    formulas = {
        ATOM(i): OR(
            AND(Fact(i, .999), ATOM((i + 1) % length)), Fact(length, .5)
        )
        for i in range(length)
    }
    formulas[ATOM(0)] = OR(
        formulas[ATOM(0)], AND(Fact(0, .999), ATOM(length // 2))
    )
    semiring = MaxProduct()
    (value,) = solve_components(PROGRAM(formulas), [ATOM(0)], semiring)
    assert value == pytest.approx(.5)
    assert set(semiring.values).intersection(formulas) == {ATOM(0)}


class MaxPlus(Evaluate):
    """The weight of the heaviest derivation: its ``plus`` is idempotent,
    but does not absorb ``times`` for positive weights."""

    @add_match(Fact)
    def fact(self, fact):
        return fact.probability

    @add_match(Conjunction)
    def times(self, conjunction):
        values = [self.walk(formula) for formula in conjunction.formulas]
        return None if None in values else sum(values)

    @add_match(Disjunction)
    def plus(self, disjunction):
        values = [self.walk(formula) for formula in disjunction.formulas]
        kept = [value for value in values if value is not None]
        return max(kept) if kept else None


class Counting(MaxProduct):
    """The number of derivations: its ``plus`` is not idempotent."""

    idempotent = False

    @add_match(Fact)
    def fact(self, fact):
        return 1

    @add_match(Disjunction)
    def plus(self, disjunction):
        values = [self.walk(formula) for formula in disjunction.formulas]
        kept = [value for value in values if value is not None]
        return sum(kept) if kept else None


def test_semiring_that_is_not_idempotent_keeps_the_fixpoint(limit, breaking):
    """A component whose cycle can never hold: the fixpoint gives the value
    of the count, as with cycle breaking off, and has a value for each
    atom, as the fixpoint does."""
    f0, f1 = facts(0, 1)
    a, b, c = ATOM("a"), ATOM("b"), ATOM("c")
    formulas = {a: OR(f0, AND(b, c)), b: AND(a, f1)}
    results = []
    for allowed in (None, 0):
        if allowed is not None:
            limit("max_cycle_breaking_states", allowed)
        semiring = Counting()
        (value,) = solve_components(PROGRAM(formulas), [a], semiring)
        results.append((value, set(semiring.values)))
    assert results == [(1, {a, b}), (1, {a, b})]


def test_semiring_whose_plus_does_not_absorb_keeps_the_fixpoint(
    limit, breaking
):
    """The weights of the walks on a cycle never stop growing: the fixpoint
    declines it, and the component is not taken as if it had no cycle."""
    f0, f1 = facts(0, 1)
    a, b = ATOM("a"), ATOM("b")
    formulas = {a: OR(f0, AND(b, f1)), b: OR(f1, AND(a, f0))}
    for allowed in (None, 0):
        if allowed is not None:
            limit("max_cycle_breaking_states", allowed)
        with pytest.raises(UnsupportedSolverError):
            solve_components(PROGRAM(formulas), [a], MaxPlus())


def test_idempotent_semiring_has_values_for_its_entries_only(breaking):
    """The counterpart of the tests above: a semiring that sets
    `idempotent` has its cycles broken."""
    f0, f1 = facts(0, 1)
    a, b, c = ATOM("a"), ATOM("b"), ATOM("c")
    formulas = {
        a: OR(f0, AND(b, f1), AND(c, f1)), b: AND(a, f1), c: AND(a, f0)
    }
    semiring = MaxProduct()
    assert solve_components(PROGRAM(formulas), [a], semiring) == [.5]
    assert set(semiring.values) == {a}


@pytest.mark.parametrize("semiring", (Counting, MaxPlus))
def test_semiring_that_is_not_idempotent_is_declined_on_a_broken_cycle(
    semiring, breaking
):
    """A ring with a chord, whose cycles would be broken for an idempotent
    semiring: a count or a weight that grows along the cycles never
    converges, and the fixpoint declines it."""
    keys, formulas = ring_formulas(4, chords=[(0, 2)])
    with pytest.raises(UnsupportedSolverError):
        solve_components(PROGRAM(formulas), [keys[0]], semiring())
