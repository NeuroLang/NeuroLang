import pytest

from nl_expr.expression_walker import ExpressionBasicEvaluator
from nl_expr.exceptions import NeuroLangException
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Union
from ..constraints_representation import (
    RightImplication,
)
from ..constraints_representation import (
    DatalogConstraintsProgram,
    reachable_code,
)
from ..expressions import Implication
from ..basic_representation import UnionOfConjunctiveQueries


class Datalog(DatalogConstraintsProgram, ExpressionBasicEvaluator):
    pass


P = Symbol("P")
Q = Symbol("Q")
x = Symbol("x")
y = Symbol("y")
z = Symbol("z")


def test_protected_word():
    dl = Datalog()
    assert "__constraints__" in dl.protected_keywords


def test_one_constraints():
    cons = RightImplication(P(y, z), Q(y, z))

    dl = Datalog()
    dl.walk(cons)

    assert dl.constraints() == Union((cons,))


def test_cero_constraints():
    imp = Implication(P(x), Q(x))

    dl = Datalog()
    dl.walk(imp)

    assert dl.constraints() == Union(())
    assert P in dl.symbol_table


def test_all_constraints():
    cons1 = RightImplication(P(y, x), Q(y, x))
    cons2 = RightImplication(P(z), Q(z))
    cons3 = RightImplication(Q(y, z), P(y, z))

    dl1 = Datalog()
    dl1.walk(cons1)
    dl1.walk(cons2)
    dl1.walk(cons3)

    dl2 = Datalog()
    dl2.walk(Union((cons1, cons2, cons3)))

    assert dl1.constraints().formulas == dl2.constraints().formulas
    assert len(dl1.constraints().formulas) == 3


def test_non_constraints():
    cons1 = Implication(P(y, x), Q(y, x))
    cons2 = Implication(Q(y, z), P(y, z))

    dl1 = Datalog()
    dl1.walk(cons1)
    dl1.walk(cons2)

    dl2 = Datalog()
    dl2.walk(Union((cons1, cons2)))

    assert dl1.constraints().formulas == dl2.constraints().formulas
    assert len(dl1.constraints().formulas) == 0
    assert P in dl1.symbol_table and P in dl2.symbol_table
    assert Q in dl1.symbol_table and Q in dl2.symbol_table


def test_mix_constraints():
    cons1 = Implication(P(y, x), Q(y, x))
    cons2 = RightImplication(P(z), Q(z))
    cons3 = RightImplication(Q(y, z), P(y, z))

    dl1 = Datalog()
    dl1.walk(cons1)
    dl1.walk(cons2)
    dl1.walk(cons3)

    dl2 = Datalog()
    dl2.walk(Union((cons1, cons2, cons3)))

    assert dl1.constraints().formulas == dl2.constraints().formulas
    assert len(dl1.constraints().formulas) == 2
    assert P in dl2.symbol_table
    assert P in dl1.symbol_table


def test_reachable_code_through_constraints():
    """The rules of the antecedent of a constraint are reachable from its
    consequent; the constraint itself is not code."""
    A, R = Symbol("A"), Symbol("R")
    rule_p = Implication(P(x), R(x))
    query = Implication(A(x), Q(x))
    dl = Datalog()
    dl.add_extensional_predicate_from_tuples(R, [("a",)])
    dl.walk(Union((rule_p, query)))
    # as load_ontology stores the constraints of a predicate
    dl.symbol_table[Q.cast(UnionOfConjunctiveQueries)] = Union((
        RightImplication(P(x), Q(x)),
    ))
    assert set(reachable_code(query, dl).formulas) == {query, rule_p}


def test_constraints_are_those_of_their_program():
    first = Datalog()
    first.walk(RightImplication(P(x), Q(x)))
    assert first.get_constraints() == {"Q": {RightImplication(P(x), Q(x))}}
    assert Datalog().get_constraints() == {}


def test_added_constraints_add_up():
    R = Symbol("R")
    first, second = RightImplication(P(x), Q(x)), RightImplication(R(x), Q(x))
    dl = Datalog()
    dl.add_constraints({"Q": [first]})
    dl.add_constraints({"Q": [second]})
    assert dl.get_constraints() == {"Q": {first, second}}
    assert set(dl.constraints().formulas) == {first, second}


def test_added_existential_rules_add_up():
    dl = Datalog()
    dl.add_existential_rules({P: ["a"]})
    dl.add_existential_rules({P: ["b"], Q: ["c"]})
    assert dl.existential_rules == {P: ("a", "b"), Q: ("c",)}
    assert Datalog().existential_rules == {}


def test_predicate_terms_of_a_predicate_only_constraints_define():
    dl = Datalog()
    dl.walk(RightImplication(P(y, z), Q(y, z)))

    assert dl.predicate_terms(Q) == (y, z)
    with pytest.raises(NeuroLangException, match="not found"):
        dl.predicate_terms(Symbol("R"))
