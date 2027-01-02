import pytest

from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
)

from ..owl import NameOntologyTerms, ResolveTypes
from ..tuples import EQ

typ, label, knows, C, D, x, k, l = map(
    Symbol, ("type", "label", "knows", "C", "D", "x", "k", "l")
)
c, d, other = map(Constant[str], ("iri:C", "iri:D", "iri:other"))


def resolver(*values):
    return ResolveTypes(
        typ, {"iri:C": "C", "iri:D": "D"}, {},
        lambda variable, body: set(values)
    )


def resolve(formula, *values):
    return resolver(*values).walk(formula)


@pytest.mark.parametrize("atom, expected", [
    (typ(x, c), C(x)), (typ(x, k), typ(x, k)), (typ(x, other), typ(x, other)),
    (knows(x, c), knows(x, c)),
])
def test_the_type_of_a_class_is_its_atom(atom, expected):
    assert resolve(atom) == expected
    assert resolve(Negation(atom)) == Negation(expected)


@pytest.mark.parametrize("atom, expected", [
    (Symbol("ex:D")(x), D(x)), (D(x), D(x)),
    (Symbol("rdf:type")(x, Constant("ex:C")), typ(x, c)),
    (typ(x, Constant("C")), typ(x, Constant("C"))),
    (knows(x, Constant("ex:C")), knows(x, Constant("ex:C"))),
])
def test_an_ontology_term_has_its_name_in_the_program(atom, expected):
    walker = NameOntologyTerms(
        {"ex:D": D, "rdf:type": typ}, "type", {"ex:C": "iri:C", "ex:D": "iri:D"}
    )
    assert walker.walk(atom) == expected
    assert walker.walk(Implication(k(x), Negation(atom))) == Implication(
        k(x), Negation(expected)
    )


def test_a_class_with_several_values_is_a_case_for_each():
    named = label(k, Constant("a"))
    case = {v: label(v, Constant("a")) for v in (c, d)}
    assert resolve(Conjunction((typ(x, k), named)), "iri:C") == Conjunction(
        (EQ(k, c), C(x), case[c])
    )
    walker, cases = resolver("iri:C", "iri:D"), Disjunction((
        Conjunction((EQ(k, c), C(x), case[c])),
        Conjunction((EQ(k, d), D(x), case[d])),
    ))
    body = Conjunction((typ(x, k), named, knows(x, l)))
    atom, other = walker.walk(body).formulas
    assert other == knows(x, l) and set(atom.args) == {x, k}
    assert walker.walk(body) == Conjunction((atom, other))  # the same rules
    assert walker.rules == {
        cases: tuple(Implication(atom, case) for case in cases.formulas)
    }


def test_a_class_that_nothing_names_stays_a_variable():
    body = Conjunction((typ(x, k), label(k, l)))
    rule = Implication(Symbol("ans")(x), ExistentialPredicate(k, body))
    assert resolve(rule, "iri:C") is rule
