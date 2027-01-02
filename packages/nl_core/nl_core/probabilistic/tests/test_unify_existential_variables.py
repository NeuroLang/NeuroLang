"""
Unification of the existential variables of the disjuncts of a union of
conjunctive queries, used to find separator variables.

∃x C1 ∨ ∃y C2 ≡ ∃z (C1[z/x] ∨ C2[z/y]) only for renamings of variables
by variables that are injective within each disjunct: identifying two
variables of a disjunct, or a variable with a constant, changes the
query.
"""
import pytest

from nl_expr.exceptions import NonLiftableException
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
    Union,
    UniversalPredicate,
)
from nl_expr.logic.expression_processing import (
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import (
    MakeExistentialsImplicit,
    convert_to_pnf_with_dnf_matrix,
)
from .. import dalvi_suciu_lift, transforms
from ..cplogic.program import CPLogicProgram
from ..dalvi_suciu_lift import separators
from ..probabilistic_ra_utils import ProbabilisticFactSet
from ..transforms import unify_existential_variables

ans = Symbol("ans")
Gt = Symbol("Gt")
Lt = Symbol("Lt")
R = Symbol("R")
S = Symbol("S")
Z = Symbol("Z")
t = Symbol("t")
u = Symbol("u")
v = Symbol("v")
w = Symbol("w")
x = Symbol("x")
y = Symbol("y")


def _closed(formula):
    for variable in sorted(
        extract_logic_free_variables(formula), key=lambda s: s.name
    ):
        formula = ExistentialPredicate(variable, formula)
    return formula


def _disjuncts(query):
    matrix = MakeExistentialsImplicit().walk(
        convert_to_pnf_with_dnf_matrix(query)
    )
    if isinstance(matrix, Disjunction):
        return matrix.formulas
    return (matrix,)


def test_variables_of_a_disjunct_are_not_identified():
    """S constrains the first variable of Lt in the first disjunct and its
    second in the other: unifying both S and Lt atoms must not identify u
    and v."""
    query = Disjunction((
        _closed(Conjunction((Lt(u, v), Gt(u, v), S(u)))),
        _closed(Conjunction((Lt(w, t), Gt(w, t), S(t)))),
    ))
    for disjunct in _disjuncts(unify_existential_variables(query)):
        atoms = [a for a in extract_logic_atoms(disjunct) if a.functor == Lt]
        assert all(len(set(atom.args)) == 2 for atom in atoms), disjunct


def test_variables_are_not_replaced_by_constants():
    a = Constant("a")
    query = Disjunction((_closed(R(x, y)), R(a, a)))
    unified = unify_existential_variables(query)
    assert any(
        len(extract_logic_free_variables(atom)) == 2
        for atom in extract_logic_atoms(unified)
    ), unified


def test_union_with_shared_relations_is_not_lifted_wrongly():
    """The union of the ranked forms of ∃x, y R(x, y) ∧ R(y, x) ∧ S(x):
    its first and last disjuncts differ by the variable of S. Unifying
    their variables identified the two variables of the first disjunct,
    and the lifted probability was 0.2258 instead of 0.321584."""
    lt, gt, eq = Symbol("Rlt"), Symbol("Rgt"), Symbol("Req")
    relations = {
        lt: [(0.5, "a", "b"), (0.6, "b", "c")],
        gt: [(0.4, "a", "b"), (0.2, "b", "c")],
        eq: [(0.3, "a")],
        S: [(0.7, "a"), (0.1, "b")],
    }
    cpl_program = CPLogicProgram()
    for symbol, facts in relations.items():
        cpl_program.add_probabilistic_facts_from_tuples(symbol, facts)
    cpl_program.walk(Union((
        Implication(Z(), Conjunction((lt(x, y), gt(x, y), S(x)))),
        Implication(Z(), Conjunction((eq(x), S(x)))),
        Implication(Z(), Conjunction((lt(y, x), gt(y, x), S(x)))),
    )))
    with pytest.raises(NonLiftableException):
        dalvi_suciu_lift.solve_succ_query(
            Implication(ans(), Z()), cpl_program
        )


def test_the_steps_are_not_exponential_in_the_quantifiers(monkeypatch):
    """∀x0 ∃x1 ∀x2 ... ((R ∨ S) ∧ (R ∨ Z)) is not a union below
    existentials: it is returned as it is, and twice the quantifiers take
    at most four times the steps."""
    steps = []
    walk = transforms.RTO.walk
    monkeypatch.setattr(
        transforms.RTO, "walk", lambda e: steps.append(e) or walk(e)
    )

    def steps_of(n_quantifiers):
        steps.clear()
        variables = [Symbol(f"x{i}") for i in range(n_quantifiers)]
        query = Conjunction((
            Disjunction((R(*variables), S(*variables))),
            Disjunction((R(*variables), Z(*variables))),
        ))
        for i, variable in reversed(list(enumerate(variables))):
            quantifier = ExistentialPredicate if i % 2 else UniversalPredicate
            query = quantifier(variable, query)
        assert unify_existential_variables(query) is query
        return len(steps)

    assert 0 < steps_of(8) <= 4 * steps_of(4)


def test_a_query_without_separator_is_not_rewritten(monkeypatch):
    """∃x, y R(x, y) ∧ R(y, x) has no separator variable."""
    monkeypatch.setattr(separators, "PQD", None)
    variables, _ = dalvi_suciu_lift.find_separator_variables(
        _closed(Conjunction((R(x, y), R(y, x)))), {}
    )
    assert variables == set()


def test_the_relations_of_a_clause_are_extracted_once(monkeypatch):
    """∃x, y R(x, y) ∧ R(y, x) ∧ S(x, y), a clause of three atoms."""
    extracted = []
    extract = separators.extract_functors
    monkeypatch.setattr(
        separators, "extract_functors",
        lambda clause: extracted.append(clause) or extract(clause)
    )
    dalvi_suciu_lift.find_separator_variables(
        _closed(Conjunction((R(x, y), R(y, x), S(x, y)))),
        {symbol: ProbabilisticFactSet(symbol, "p") for symbol in (R, S)}
    )
    assert len(extracted) == 1


def test_a_query_is_put_in_prenex_form_once(monkeypatch):
    """∃x, y R(x, y) ∧ R(y, x) ∧ S(x, y), unchanged by the unification of
    its existentials: its root variables read the same prenex form."""
    query = _closed(Conjunction((R(x, y), R(y, x), S(x, y))))
    converted = []
    convert = transforms.convert_to_pnf_with_dnf_matrix
    counting = (
        lambda formula: converted.append(formula) or convert(formula)
    )
    monkeypatch.setattr(transforms, "convert_to_pnf_with_dnf_matrix", counting)
    monkeypatch.setattr(separators, "convert_to_pnf_with_dnf_matrix", counting)
    assert unify_existential_variables(query) is query
    separators.extract_probabilistic_root_variables(
        [query],
        {symbol: ProbabilisticFactSet(symbol, "p") for symbol in (R, S)}
    )
    assert converted.count(query) == 1


def test_a_constant_is_not_a_separator_variable():
    """¬S(a): separating on the constant a would give ¬S(a) again."""
    variables, _ = dalvi_suciu_lift.find_separator_variables(
        Negation(S(Constant("a"))), {S: ProbabilisticFactSet(S, "p")}
    )
    assert variables == set()


def test_an_empty_disjunct_does_not_prevent_lifting():
    """⊥ ∨ A(1) is A(1)."""
    A = Symbol("A")
    plan = dalvi_suciu_lift.dalvi_suciu_lift(
        Disjunction((Disjunction(()), A(Constant(1)))),
        {A: ProbabilisticFactSet(A, "p")},
    )
    assert dalvi_suciu_lift.is_pure_lifted_plan(plan)
