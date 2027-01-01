"""Lifted inference for unions whose disjuncts have different tuples of a
probabilistic choice, which are mutually exclusive, checked against the
probabilities computed by enumerating every possible world."""
import itertools
import random

import pytest

from nl_expr.exceptions import UnsupportedSolverError
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    FALSE,
    Implication,
    Negation,
    Union,
    UniversalPredicate,
)
from ...relational_algebra import int2columnint_constant
from ...relational_algebra_provenance import DisjointProjection
from .. import dalvi_suciu_lift
from ..cplogic.program import CPLogicProgram
from ..expression_processing import ChoicesGivenAsserted
from ..probabilistic_ra_utils import (
    DeterministicFactSet,
    ProbabilisticChoiceSet,
    ProbabilisticFactSet,
    generate_probabilistic_symbol_table_for_query,
)
from ..query_resolution import generate_provenance_query_solver
from .test_lifted_negation import (
    answer_probabilities,
    assert_probabilities_equal,
)

ans = Symbol("ans")
C = Symbol("C")
D = Symbol("D")
Q = Symbol("Q")
R = Symbol("R")
S = Symbol("S")
x = Symbol("x")
v = Symbol("v")
a, b, c, z = (Constant(name) for name in "abcz")

C3 = {(0.2, "a"), (0.5, "b"), (0.3, "c")}
R1 = {(0.3, "a"), (0.6, "b"), (0.9, "c")}
S1 = {(0.4, "a"), (0.7, "c")}


def possible_worlds_probabilities(choices, facts, query):
    """Probability of each answer of `query`, a function from a database,
    mapping symbols to sets of tuples, to a set of answers: a tuple of
    each choice is true, and the facts are independent."""
    choices = [
        [(symbol, row[1:], row[0]) for row in rows]
        for symbol, rows in choices.items()
    ]
    facts = [
        (symbol, row[1:], row[0])
        for symbol, rows in facts.items() for row in rows
    ]
    probabilities = {}
    for chosen in itertools.product(*choices):
        for world in itertools.product((False, True), repeat=len(facts)):
            weight = 1.
            database = {symbol: set() for symbol, _, _ in facts}
            for symbol, row, probability in chosen:
                weight *= probability
                database.setdefault(symbol, set()).add(row)
            for present, (symbol, row, probability) in zip(world, facts):
                if present:
                    weight *= probability
                    database[symbol].add(row)
                else:
                    weight *= 1 - probability
            for answer in query(database):
                probabilities[answer] = probabilities.get(answer, 0) + weight
    return probabilities


def check(choices, facts, rules, query, oracle):
    cpl = CPLogicProgram()
    for symbol, rows in choices.items():
        cpl.add_probabilistic_choice_from_tuples(symbol, rows)
    for symbol, rows in facts.items():
        cpl.add_probabilistic_facts_from_tuples(symbol, rows)
    cpl.walk(Union(tuple(rules)))
    result = answer_probabilities(
        dalvi_suciu_lift.solve_succ_query(query, cpl), query
    )
    assert_probabilities_equal(
        result, possible_worlds_probabilities(choices, facts, oracle)
    )


def test_two_alternatives_of_a_choice():
    """C('a') ∨ C('b'), of probability P[C('a')] + P[C('b')]."""
    check(
        {C: C3}, {},
        [Implication(Q(), C(a)), Implication(Q(), C(b))],
        Implication(ans(), Q()),
        lambda db: {()} if db[C] & {("a",), ("b",)} else set(),
    )


def test_child_of_a_bayesian_network():
    """The marginal of a node `B` of parent `A`, each row of the
    probability table of `B` being a choice:
    (A('a') ∧ B_a(v)) ∨ (A('b') ∧ B_b(v)) ∨ (A('c') ∧ B_c(v))."""
    A, Ba, Bb, Bc, B = map(Symbol, ("A", "Ba", "Bb", "Bc", "B"))
    tables = {
        Ba: {(0.1, "t"), (0.9, "f")},
        Bb: {(0.7, "t"), (0.3, "f")},
        Bc: {(0.4, "t"), (0.6, "f")},
    }
    rules = [
        Implication(B(v), Conjunction((A(Constant(value)), table(v))))
        for value, table in zip("abc", (Ba, Bb, Bc))
    ]

    def oracle(db):
        return {
            (value,) for parent, table in zip("abc", (Ba, Bb, Bc))
            if (parent,) in db[A] for value, in db[table]
        }

    check({A: C3, **tables}, {}, rules, Implication(ans(v), B(v)), oracle)


def test_chain_of_a_bayesian_network():
    """The marginal of the last node of the chain A → B → E, whose
    disjuncts are exclusive through `A` or through a row of `B`."""
    A, Bt, Bf, Et, Ef, B, E = map(
        Symbol, ("A", "Bt", "Bf", "Et", "Ef", "B", "E")
    )
    t, f = Constant("t"), Constant("f")
    choices = {
        A: {(0.6, "t"), (0.4, "f")},
        Bt: {(0.8, "t"), (0.2, "f")},
        Bf: {(0.3, "t"), (0.7, "f")},
        Et: {(0.9, "t"), (0.1, "f")},
        Ef: {(0.25, "t"), (0.75, "f")},
    }
    rules = [
        Implication(B(v), Conjunction((A(t), Bt(v)))),
        Implication(B(v), Conjunction((A(f), Bf(v)))),
        Implication(E(v), Conjunction((B(t), Et(v)))),
        Implication(E(v), Conjunction((B(f), Ef(v)))),
    ]

    def oracle(db):
        (a_,), = db[A]
        (b_,), = db[Bt if a_ == "t" else Bf]
        return {r for r in db[Et if b_ == "t" else Ef]}

    check(choices, {}, rules, Implication(ans(v), E(v)), oracle)


def test_diamond_of_a_bayesian_network():
    """The marginal of `E` in the diamond A → B, A → D, (B, D) → E, a
    node with two parents, the choice of a row of `E` given by both."""
    A, B, D_, E = map(Symbol, ("A", "B", "D_", "E"))
    values = ("t", "f")
    choices = {A: {(0.6, "t"), (0.4, "f")}}
    rows = {}
    for i, parent in enumerate(values):
        for node in (B, D_):
            rows[node, parent] = Symbol(f"{node.name}{parent}")
            p = 0.2 + 0.3 * i + (0.1 if node == B else 0.)
            choices[rows[node, parent]] = {(p, "t"), (1 - p, "f")}
    for j, (b_, d_) in enumerate(itertools.product(values, repeat=2)):
        rows[E, b_, d_] = Symbol(f"E{b_}{d_}")
        p = 0.1 + 0.2 * j
        choices[rows[E, b_, d_]] = {(p, "t"), (1 - p, "f")}
    rules = [
        Implication(node(v), Conjunction((
            A(Constant(parent)), rows[node, parent](v)
        )))
        for node in (B, D_) for parent in values
    ] + [
        Implication(E(v), Conjunction((
            B(Constant(b_)), D_(Constant(d_)), rows[E, b_, d_](v)
        )))
        for b_, d_ in itertools.product(values, repeat=2)
    ]

    def oracle(db):
        (a_,), = db[A]
        (b_,), = db[rows[B, a_]]
        (d_,), = db[rows[D_, a_]]
        return set(db[rows[E, b_, d_]])

    check(choices, {}, rules, Implication(ans(v), E(v)), oracle)


def test_free_variable_and_independent_facts():
    """(C('a') ∧ R(x)) ∨ (C('b') ∧ S(x))."""
    check(
        {C: C3}, {R: R1, S: S1},
        [
            Implication(Q(x), Conjunction((C(a), R(x)))),
            Implication(Q(x), Conjunction((C(b), S(x)))),
        ],
        Implication(ans(x), Q(x)),
        lambda db: (
            (db[R] if ("a",) in db[C] else set()) |
            (db[S] if ("b",) in db[C] else set())
        ),
    )


def test_groups_of_disjuncts():
    """(C('a') ∧ R('a')) ∨ (C('a') ∧ S('a')) ∨ (C('b') ∧ R('b')): the
    first two disjuncts are not exclusive, and form a group."""
    check(
        {C: C3}, {R: R1, S: S1},
        [
            Implication(Q(), Conjunction((C(a), R(a)))),
            Implication(Q(), Conjunction((C(a), S(a)))),
            Implication(Q(), Conjunction((C(b), R(b)))),
        ],
        Implication(ans(), Q()),
        lambda db: {()} if (
            ("a",) in db[C] and (("a",) in db[R] or ("a",) in db[S]) or
            ("b",) in db[C] and ("b",) in db[R]
        ) else set(),
    )


def test_group_without_tuples():
    """(C('a') ∧ R('z')) ∨ C('b'), the plan of the first group having no
    tuple."""
    check(
        {C: C3}, {R: R1},
        [
            Implication(Q(), Conjunction((C(a), R(z)))),
            Implication(Q(), C(b)),
        ],
        Implication(ans(), Q()),
        lambda db: {()} if ("b",) in db[C] else set(),
    )


def test_two_column_choice():
    """(D(x, 'a') ∧ R(x)) ∨ (D(x, 'b') ∧ S(x)), the atoms of `D` being
    different tuples whatever `x`."""
    check(
        {D: {(0.1, "a", "a"), (0.2, "a", "b"), (0.3, "c", "a"),
             (0.4, "c", "b")}},
        {R: R1, S: S1},
        [
            Implication(Q(x), Conjunction((D(x, a), R(x)))),
            Implication(Q(x), Conjunction((D(x, b), S(x)))),
        ],
        Implication(ans(x), Q(x)),
        lambda db: {
            (x_,) for x_, y_ in db[D]
            if (x_,) in (db[R] if y_ == "a" else db[S])
        },
    )


@pytest.mark.parametrize("disjuncts", [
    [(C(a), R(x)), (C(b), S(x))],
    [(C(a), R(x)), (C(b), S(x)), (C(c), D(x, a))],
    [(C(a), R(x)), (C(a), S(x)), (C(b), S(x))],
])
def test_union_in_a_conjunction(monkeypatch, disjuncts):
    """A(y) ∧ ∃x ((K₁ ∨ … ∨ Kₙ) ∧ B(x)), behind two negations, is planned
    by outcome, without inclusion-exclusion."""
    monkeypatch.setattr(
        dalvi_suciu_lift, "inclusion_exclusion_conjunction", None
    )
    A, B, P, V, y = map(Symbol, "ABPVy")

    def holds(atom, value, db):
        return tuple(
            value if arg == x else arg.value for arg in atom.args
        ) in db[atom.functor]

    check(
        {
            C: C3,
            D: {(0.1, "a", "a"), (0.2, "a", "b"), (0.3, "c", "a"),
                (0.4, "c", "b")},
        },
        {A: {(0.8, 1), (0.3, 2)}, B: {(0.5, "a"), (0.4, "c")}, R: R1, S: S1},
        [
            Implication(P(x), Conjunction(disjunct)) for disjunct in disjuncts
        ] + [
            Implication(Q(), Conjunction((P(x), B(x)))),
            Implication(V(y), Conjunction((A(y), Negation(Q())))),
        ],
        Implication(ans(y), Conjunction((A(y), Negation(V(y))))),
        lambda db: db[A] if any(
            (value,) in db[B] and
            any(all(holds(atom, value, db) for atom in k) for k in disjuncts)
            for value in "abc"
        ) else set(),
    )


def symbol_table_of(choices, facts):
    return {
        symbol: set_type(
            Symbol(f"r{symbol.name}"), int2columnint_constant(0)
        )
        for symbols, set_type in (
            (choices, ProbabilisticChoiceSet), (facts, ProbabilisticFactSet)
        )
        for symbol in symbols
    }


@pytest.mark.parametrize("choices", ["CDEFGH", "CCCCCC"])
def test_outcomes_of_a_conjunction_are_not_multiplied(monkeypatch, choices):
    """The conjunction of the unions (C(a) ∧ Aᵢ(x)) ∨ (C(b) ∧ Bᵢ(x)) has
    2 ** 6 disjuncts. The unions are planned apart when their choices are
    different, and only two disjuncts are possible when it is the same."""
    choices = [Symbol(name) for name in choices]
    facts = [Symbol(f"{n}{i}") for n in "AB" for i in range(len(choices))]
    calls = []
    lift = dalvi_suciu_lift.dalvi_suciu_lift

    def counting_lift(*args):
        calls.append(args)
        return lift(*args)

    monkeypatch.setattr(dalvi_suciu_lift, "dalvi_suciu_lift", counting_lift)
    plan = dalvi_suciu_lift.dalvi_suciu_lift(
        Conjunction(tuple(
            Disjunction((
                Conjunction((choice(a), fact_a(x))),
                Conjunction((choice(b), fact_b(x))),
            ))
            for choice, fact_a, fact_b in zip(
                choices, facts, facts[len(choices):]
            )
        )),
        symbol_table_of(choices, facts)
    )
    assert dalvi_suciu_lift.is_pure_lifted_plan(plan)
    assert len(calls) < 2 ** len(choices)


def test_a_negated_conjunct_is_not_planned_apart():
    """A(x) ∧ ¬(B(a) ∧ ¬((C(a) ∧ R(x)) ∨ (C(b) ∧ S(x)))): only A(x) binds
    x in the negation, which has no plan alone."""
    A, B = map(Symbol, "AB")
    with pytest.raises(dalvi_suciu_lift.NonLiftableException):
        dalvi_suciu_lift.dalvi_suciu_lift(
            Conjunction((A(x), Negation(Conjunction((
                B(a),
                Negation(Disjunction((
                    Conjunction((C(a), R(x))), Conjunction((C(b), S(x)))
                )))
            ))))),
            symbol_table_of([C], [A, B, R, S])
        )


def test_a_universal_of_a_negation_is_not_planned_apart():
    """((C(a) ∧ R(a)) ∨ (C(b) ∧ S(a))) ∧ ∀v ¬D(v), D deterministic: the
    universal, a negation, has no plan alone."""
    symbol_table = symbol_table_of([C], [R, S])
    symbol_table[D] = DeterministicFactSet(Symbol("rD"))
    plan = dalvi_suciu_lift.dalvi_suciu_lift(
        Conjunction((
            Disjunction((
                Conjunction((C(a), R(a))), Conjunction((C(b), S(a)))
            )),
            UniversalPredicate(v, Negation(D(v)))
        )),
        symbol_table
    )
    assert dalvi_suciu_lift.is_pure_lifted_plan(plan)


def test_a_disjunct_with_a_conjunct_and_its_negation_is_dropped():
    """((C(a) ∧ R(a) ∧ ¬R(a)) ∨ (C(b) ∧ S(a))) ∧ E(a): the first disjunct
    is false."""
    E = Symbol("E")
    plan = dalvi_suciu_lift.dalvi_suciu_lift(
        Conjunction((
            Disjunction((
                Conjunction((C(a), R(a), Negation(R(a)))),
                Conjunction((C(b), S(a)))
            )),
            E(a)
        )),
        symbol_table_of([C], [R, S, E])
    )
    assert dalvi_suciu_lift.is_pure_lifted_plan(plan)


def test_a_true_conjunct_is_not_planned_apart():
    """(⊤ ∨ S(a)) ∧ (C(a) ∨ C(b)): the first conjunct, true, is not a part
    of the plan, of probability P[C(a)] + P[C(b)]."""
    cpl = CPLogicProgram()
    cpl.add_probabilistic_choice_from_tuples(C, C3)
    cpl.add_probabilistic_facts_from_tuples(S, S1)
    formula = Conjunction((
        Disjunction((Conjunction(()), S(a))), Disjunction((C(a), C(b)))
    ))
    symbol_table = generate_probabilistic_symbol_table_for_query(
        cpl, formula
    )
    plan = dalvi_suciu_lift.dalvi_suciu_lift(formula, symbol_table)
    solver = generate_provenance_query_solver(
        symbol_table, True,
        solver_class=dalvi_suciu_lift.ExtendedRAPToRAWalker
    )
    result = solver.walk(
        dalvi_suciu_lift.ReplaceAllSymbolsButConstantSets(symbol_table)
        .walk(plan)
    )
    column = result.provenance_column.value
    assert [row._asdict()[column] for row in result.relation.value] == (
        pytest.approx([.7])
    )


def test_the_plan_ends_at_the_first_group_not_lifted(monkeypatch):
    """(C(a) ∧ R(x)) ∨ (C(b) ∧ S(x)) with groups declined: one is asked."""
    asked = []
    lift = dalvi_suciu_lift.dalvi_suciu_lift

    def declined(formula, symbol_table):
        asked.append(formula)
        return dalvi_suciu_lift.NonLiftable(formula)

    monkeypatch.setattr(dalvi_suciu_lift, "dalvi_suciu_lift", declined)
    lift(
        Disjunction((
            Conjunction((C(a), R(x))), Conjunction((C(b), S(x)))
        )),
        symbol_table_of([C], [R, S])
    )
    assert len(asked) == 1


def lifts_of(formula, symbol_table, monkeypatch):
    """The formulas lifted by `dalvi_suciu_lift` of `formula`, and the
    plan."""
    lifted = []
    lift = dalvi_suciu_lift.dalvi_suciu_lift

    def counting_lift(formula, symbol_table):
        lifted.append(formula)
        return lift(formula, symbol_table)

    monkeypatch.setattr(dalvi_suciu_lift, "dalvi_suciu_lift", counting_lift)
    return lifted, counting_lift(formula, symbol_table)


def test_conjuncts_planned_apart_are_not_planned_again(monkeypatch):
    """The conjunctive normal form of ((C(a) ∧ A(x)) ∨ (C(b) ∧ B(x))) ∧
    ∃y∃w R(y) ∧ S(y, w) ∧ T(w), which has no plan, as the rules recurse on
    it: its clauses are the conjuncts planned apart, and no conjunction of
    clauses is lifted twice (the outcomes of C lift the atoms and ∃y∃w ...
    again)."""
    A, B, T, y, w = map(Symbol, "ABTyw")
    query = dalvi_suciu_lift.core.convert_ucq_to_ccq(Conjunction((
        Disjunction((Conjunction((C(a), A(x))), Conjunction((C(b), B(x))))),
        ExistentialPredicate(y, ExistentialPredicate(
            w, Conjunction((R(y), S(y, w), T(w)))
        ))
    )), transformation='CNF')
    lifted, plan = lifts_of(
        query, symbol_table_of([C], [A, B, R, S, T]), monkeypatch
    )
    assert not dalvi_suciu_lift.is_pure_lifted_plan(plan)
    assert all(
        lifted.count(formula) == 1
        for formula in lifted if isinstance(formula, Conjunction)
    )


def test_the_disjunctive_normal_form_is_made_once(monkeypatch):
    """((C(a) ∧ R(x)) ∨ (C(b) ∧ S(x))) ∧ ∃y∃w R(y) ∧ U(y, w) ∧ T(w), which
    has no plan: its disjunctive normal form, split by outcome, is the one
    the rules below use."""
    T, U, y, w = map(Symbol, "TUyw")
    query = Conjunction((
        Disjunction((Conjunction((C(a), R(x))), Conjunction((C(b), S(x))))),
        ExistentialPredicate(y, ExistentialPredicate(
            w, Conjunction((R(y), U(y, w), T(w)))
        ))
    ))
    converted = []
    convert = dalvi_suciu_lift.core.convert_ucq_to_ccq

    def counting_convert(rule, transformation='CNF'):
        converted.append((rule, transformation))
        return convert(rule, transformation)

    monkeypatch.setattr(
        dalvi_suciu_lift.core, "convert_ucq_to_ccq", counting_convert
    )
    plan = dalvi_suciu_lift.dalvi_suciu_lift(
        query, symbol_table_of([C], [R, S, T, U])
    )
    assert not dalvi_suciu_lift.is_pure_lifted_plan(plan)
    assert converted.count((query, 'DNF')) == 1


def test_disjuncts_with_the_same_tuple_are_one_group():
    """(C('a') ∧ R('a')) ∨ (C('a') ∧ S('a')) is a single group."""
    cpl = CPLogicProgram()
    cpl.add_probabilistic_choice_from_tuples(C, C3)
    cpl.add_probabilistic_facts_from_tuples(R, R1)
    cpl.add_probabilistic_facts_from_tuples(S, S1)
    symbol_table = generate_probabilistic_symbol_table_for_query(
        cpl, Conjunction((C(a), R(a), S(a)))
    )
    disjunction = Disjunction((
        Conjunction((C(a), R(a))), Conjunction((C(a), S(a)))
    ))
    plan = dalvi_suciu_lift._exclusive_disjuncts_plan(
        disjunction, symbol_table
    )
    assert plan is None
    plan = dalvi_suciu_lift._exclusive_disjuncts_plan(
        Disjunction((Conjunction((C(a), R(a))), Conjunction((C(b), S(a))))),
        symbol_table
    )
    assert isinstance(plan, DisjointProjection)


def test_negated_choice_atom_is_not_exclusive():
    """(C('a') ∧ R('a')) ∨ (¬C('b') ∧ S('a')): ¬C('b') holds with
    C('a'), the disjuncts are not exclusive and are one group, the plan
    of the union being that of the other rules."""
    cpl = CPLogicProgram()
    cpl.add_probabilistic_choice_from_tuples(C, C3)
    cpl.add_probabilistic_facts_from_tuples(R, R1)
    cpl.add_probabilistic_facts_from_tuples(S, S1)
    symbol_table = generate_probabilistic_symbol_table_for_query(
        cpl, Conjunction((C(a), R(a), S(a)))
    )
    plan = dalvi_suciu_lift._exclusive_disjuncts_plan(
        Disjunction((
            Conjunction((C(a), R(a))), Conjunction((Negation(C(b)), S(a)))
        )), symbol_table)
    assert plan is None


def test_asserted_choice_decides_its_other_atoms():
    """C(a) ∧ φ ≡ C(a) ∧ φ[⊤/C(a), ⊥/C(t̄)], t̄ with a constant other
    than that of `a`; atoms with variables only are kept."""
    walker = ChoicesGivenAsserted({C, D})
    assert walker.walk(Conjunction((
        C(a), Disjunction((Conjunction((C(b), R(x))), S(x)))
    ))) == Conjunction((C(a), S(x)))
    assert walker.walk(Conjunction((
        C(a), Disjunction((Conjunction((C(a), R(x))), S(x)))
    ))) == Conjunction((C(a), Disjunction((R(x), S(x)))))
    assert walker.walk(Conjunction((
        C(a), Disjunction((C(a), S(x)))
    ))) == C(a)
    assert walker.walk(Conjunction((C(a), Negation(C(b)), R(x)))) == \
        Conjunction((C(a), R(x)))
    assert walker.walk(Conjunction((
        D(c, b), Disjunction((D(x, a), S(x)))
    ))) == Conjunction((D(c, b), S(x)))
    kept = Conjunction((C(a), Disjunction((C(x), S(x)))))
    assert walker.walk(kept) == kept


def test_asserted_atom_decides_its_other_occurrences():
    """R(a) ∧ φ ≡ R(a) ∧ φ[⊤/R(a)]: other tuples of a relation that is
    not a choice are kept."""
    walker = ChoicesGivenAsserted(set())
    assert walker.walk(Conjunction((
        R(a), Disjunction((
            Conjunction((Negation(Conjunction((R(a), S(a)))), R(b))),
            Conjunction((Negation(R(a)), S(b))),
        ))
    ))) == Conjunction((R(a), Conjunction((Negation(S(a)), R(b)))))


def test_asserted_negated_atom_decides_its_other_occurrences():
    """¬R(a) ∧ φ ≡ ¬R(a) ∧ φ[⊥/R(a)]: a disjunct asserting R(a), here
    with a negated existential, is dropped, and one asserting ¬R(a) is
    true. A negated atom of a choice decides only itself."""
    walker = ChoicesGivenAsserted({C})
    assert walker.walk(Conjunction((
        S(a), Negation(R(a)), Disjunction((Negation(Q(a)), Negation(R(a))))
    ))) == Conjunction((S(a), Negation(R(a))))
    assert walker.walk(Conjunction((
        Negation(R(a)), Disjunction((
            Conjunction((S(b), Negation(R(a)))),
            Conjunction((R(a), Negation(ExistentialPredicate(
                x, Conjunction((S(x), Q(x)))
            )))),
        ))
    ))) == Conjunction((Negation(R(a)), S(b)))
    assert walker.walk(Conjunction((R(a), Negation(R(a)), S(x)))) == FALSE
    assert walker.walk(Conjunction((C(a), C(b), Negation(R(x))))) == FALSE
    kept = Conjunction((Negation(C(a)), Disjunction((C(b), S(a)))))
    assert walker.walk(kept) == kept


def test_event_given_a_negated_atom_it_repeats():
    """S(a) ∧ ¬R(b) ∧ E, E being (S(a) ∧ ¬Q(b)) ∨ (S(a) ∧ ¬R(b)): E is
    true given the other conjuncts, and the query is S(a) ∧ ¬R(b)."""
    E, Joint = Symbol("E"), Symbol("Joint")
    rules = [
        Implication(E(), Conjunction((S(a), Negation(Q(b))))),
        Implication(E(), Conjunction((S(a), Negation(R(b))))),
        Implication(Joint(), Conjunction((S(a), Negation(R(b)), E()))),
    ]
    check(
        {}, {Q: {(0.5, "b")}, R: {(0.4, "b")}, S: {(0.9, "a")}}, rules,
        Implication(ans(), Joint()),
        lambda db: {()} if ("a",) in db[S] and ("b",) not in db[R]
        else set(),
    )


def test_asserted_choice_in_rules():
    """C('a') ∧ ((C('b') ∧ R('a')) ∨ S('a')), the union of the rules of
    P, is C('a') ∧ S('a')."""
    P = Symbol("P")
    check(
        {C: C3}, {R: R1, S: S1},
        [
            Implication(P(), Conjunction((C(b), R(a)))),
            Implication(P(), S(a)),
            Implication(Q(), Conjunction((C(a), P()))),
        ],
        Implication(ans(), Q()),
        lambda db: {()} if ("a",) in db[C] and (
            ("b",) in db[C] and ("a",) in db[R] or ("a",) in db[S]
        ) else set(),
    )


@pytest.mark.parametrize("seed", range(20))
def test_random_unions_given_a_choice(seed):
    """Random C(u) ∧ (K₁ ∨ … ∨ Kₙ), each Kᵢ a conjunction of ground atoms
    of the choices C and D and the facts R and S, against the possible
    worlds, when the lifted solver answers it."""
    rng = random.Random(seed)
    D2 = {(0.4, "a"), (0.6, "b")}
    atoms = [C(a), C(b), C(c), D(a), D(b), R(a), R(b), S(a), S(c)]
    P = Symbol("P")
    disjuncts = [
        rng.sample(atoms, rng.randint(1, 3)) for _ in range(rng.randint(2, 4))
    ]
    asserted = rng.choice(atoms[:5])
    rules = [
        Implication(P(), Conjunction(tuple(disjunct)))
        for disjunct in disjuncts
    ] + [Implication(Q(), Conjunction((asserted, P())))]

    def holds(atom, db):
        return tuple(arg.value for arg in atom.args) in db[atom.functor]

    try:
        check(
            {C: C3, D: D2}, {R: R1, S: S1}, rules,
            Implication(ans(), Q()),
            lambda db: {()} if holds(asserted, db) and any(
                all(holds(atom, db) for atom in disjunct)
                for disjunct in disjuncts
            ) else set(),
        )
    except UnsupportedSolverError:
        pass


def test_a_union_with_different_columns_is_not_split_by_outcome():
    """C(a) ∨ (C(b) ∧ R(y)): the disjuncts do not have the same columns,
    so their plans cannot be added."""
    y = Symbol("y")
    plan = dalvi_suciu_lift.dalvi_suciu_lift(
        Disjunction((C(a), Conjunction((C(b), R(y))))),
        symbol_table_of([C], [R])
    )
    assert not isinstance(plan, DisjointProjection)


def test_a_union_of_false_disjuncts_is_left_to_the_other_rules():
    """A(y) ∧ ((C(a) ∧ C(b) ∧ R(y)) ∨ (C(b) ∧ C(c) ∧ S(y))) ∧ T(y): every
    disjunct is false, none is dropped."""
    A, T, y = Symbol("A"), Symbol("T"), Symbol("y")
    plan = dalvi_suciu_lift.dalvi_suciu_lift(
        Conjunction((
            A(y),
            Disjunction((
                Conjunction((C(a), C(b), R(y))),
                Conjunction((C(b), C(c), S(y))),
            )),
            T(y),
        )),
        symbol_table_of([C], [A, R, S, T])
    )
    assert dalvi_suciu_lift.is_pure_lifted_plan(plan)


def test_the_split_by_outcome_declined_leaves_the_other_rules(monkeypatch):
    """A(y) ∧ ∃x (((C(a) ∧ R(x)) ∨ (C(b) ∧ S(x))) ∧ T(x)) is lifted by the
    other rules when the split by outcome raises."""
    from ..dalvi_suciu_lift import core

    class Declined:
        def walk(self, expression):
            raise dalvi_suciu_lift.NonLiftableException("declined")

    monkeypatch.setattr(core, "GC", Declined())
    A, T, y = Symbol("A"), Symbol("T"), Symbol("y")
    plan = dalvi_suciu_lift.dalvi_suciu_lift(
        Conjunction((A(y), ExistentialPredicate(x, Conjunction((
            Disjunction((
                Conjunction((C(a), R(x))), Conjunction((C(b), S(x)))
            )),
            T(x),
        ))))),
        symbol_table_of([C], [A, R, S, T])
    )
    assert dalvi_suciu_lift.is_pure_lifted_plan(plan)
