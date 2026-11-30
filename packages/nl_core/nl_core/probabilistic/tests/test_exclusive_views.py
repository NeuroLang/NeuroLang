"""Intensional predicates planned as probabilistic choices of their lifted
marginals, when exclusive and independent of the rest of the query."""
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction, Implication, Negation, Union

from ..cplogic.program import CPLogicProgram
from ..exclusive_views import exclusive_views, is_exclusive
from .test_exclusive_disjuncts import check

ans = Symbol("ans")
A, B, C, D, E = (Symbol(name) for name in "ABCDE")
K, M, N, R = (Symbol(name) for name in "KMNR")
v, x = Symbol("v"), Symbol("x")
a, b = Constant("a"), Constant("b")

C2 = {(0.3, "a"), (0.7, "b")}
D2 = {(0.6, "a"), (0.4, "b")}
E2 = {(0.1, "a"), (0.9, "b")}
R2 = {(0.5, "a"), (0.2, "b")}

# A chain A -> B -> M, of tables C for A, D and E for B given A, and the
# rows of M given B.
CHAIN = [
    Implication(A(v), C(v)),
    Implication(B(v), Conjunction((A(a), D(v)))),
    Implication(B(v), Conjunction((A(b), E(v)))),
    Implication(M(v), Conjunction((B(a), C(v)))),
]


def program(rules, choices=None, facts=None):
    cpl = CPLogicProgram()
    for symbol, rows in (choices or {C: C2, D: D2, E: E2}).items():
        cpl.add_probabilistic_choice_from_tuples(symbol, rows)
    for symbol, rows in (facts or {R: R2}).items():
        cpl.add_probabilistic_facts_from_tuples(symbol, rows)
    cpl.walk(Union(tuple(rules)))
    return cpl


def test_exclusive_predicates():
    """A choice, a rule whose head variable is in a choice atom, and rules
    with atoms of the same exclusive relation with different constants
    are exclusive; a fact, a head variable in a fact only, or two rules
    not told apart are not."""
    cpl = program(CHAIN + [
        Implication(N(v), R(v)),
        Implication(K(v), Conjunction((C(x), R(v)))),
        Implication(K(v), D(v)),
    ])
    known = {}
    assert is_exclusive(C, cpl, known)
    assert is_exclusive(A, cpl, known)
    assert is_exclusive(B, cpl, known)
    assert not is_exclusive(R, cpl, known)
    assert not is_exclusive(N, cpl, known)
    assert not is_exclusive(K, cpl, known)


def test_views_of_a_chain():
    """The parent of the queried node is a view; with its grandparent
    queried too, the grandparent is, its relations being used by the rest
    through it only."""
    cpl = program(CHAIN)
    assert exclusive_views(Implication(ans(), B(a)), cpl) == {A}
    assert exclusive_views(
        Implication(ans(), Conjunction((A(a), B(b)))), cpl
    ) == {A}
    assert exclusive_views(Implication(ans(v), A(v)), cpl) == set()
    # M uses C, which A uses too: A is not independent of M's rows.
    assert exclusive_views(Implication(ans(), M(a)), cpl) == set()


def test_no_views_with_a_negation():
    """A view may have no true tuple, which the negation of a choice does
    not allow: a query with a negation has no views."""
    cpl = program(CHAIN + [Implication(N(v), Conjunction((B(v), Negation(
        R(v)
    ))))])
    assert exclusive_views(Implication(ans(), N(a)), cpl) == set()


def test_chain_by_views_is_exact():
    """N() ← B('a') ∧ R('b'), with the view A, against the possible
    worlds."""
    check(
        {C: C2, D: D2, E: E2}, {R: R2}, CHAIN[:3] + [
            Implication(N(), Conjunction((B(a), R(b)))),
        ],
        Implication(ans(), N()),
        lambda db: {()} if ("b",) in db[R] and (
            ("a",) in db[C] and ("a",) in db[D] or
            ("b",) in db[C] and ("a",) in db[E]
        ) else set(),
    )
