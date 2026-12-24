import copy
import gc
import operator
import pickle
import weakref

from ...expression_walker import add_match
from ...expressions import Constant, Symbol
from ...type_system import Unknown
from .. import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation
)
from ..expression_processing import (
    ExtractConjunctAtoms,
    ExtractExistentialPrefix,
    ExtractFreeVariablesWalker,
    ExtractRelationalAtoms,
    extract_logic_free_variables
)

P = Symbol("P")
Q = Symbol("Q")
R = Symbol("R")
X = Symbol("X")
Y = Symbol("Y")
Z = Symbol("Z")
NE = Constant(operator.ne)


def test_free_variables_of_a_conjunction_applied_to_logic_operands():
    """``a(x) & <formula>`` of the query builder holds the formula as an
    argument of ``and_``; its quantified variables are not free."""
    conjunction = operator.and_
    assert set(extract_logic_free_variables(
        Constant(conjunction)(P(X), Conjunction((Q(X, Y),)))
    )) == {X, Y}
    assert set(extract_logic_free_variables(
        Constant(conjunction)(P(X), ExistentialPredicate(Y, Q(X, Y)))
    )) == {X}


def test_extract_conjunct_atoms():
    formula = Conjunction((
        P(X), NE(X, Y), Negation(Q(X)), ExistentialPredicate(Z, R(X, Z)),
        Disjunction((Q(Y), R(X, Y))), R(X, Y)
    ))
    assert list(ExtractConjunctAtoms().walk(formula)) == [P(X), R(X, Y)]
    assert list(ExtractConjunctAtoms().walk(P(X))) == [P(X)]


def test_extract_relational_atoms():
    formula = Conjunction((
        P(X), NE(X, Y), Negation(Q(X)), ExistentialPredicate(Z, R(X, Z))
    ))
    assert list(ExtractRelationalAtoms().walk(formula)) == [
        P(X), Q(X), R(X, Z)
    ]


def test_extract_existential_prefix():
    body = Conjunction((P(X), Q(Y), ExistentialPredicate(Z, R(X, Z))))
    formula = ExistentialPredicate(X, ExistentialPredicate(Y, body))
    variables, extracted = ExtractExistentialPrefix().walk(formula)
    assert list(variables) == [X, Y]
    assert extracted == body
    variables, extracted = ExtractExistentialPrefix().walk(body)
    assert len(variables) == 0 and extracted == body


def test_cached_free_variables_are_copied_and_keep_their_types():
    x, y = Symbol[int]("x"), Symbol("y")
    P = Symbol("P")
    expression = Conjunction((P(x), P(y)))

    first = extract_logic_free_variables(expression)
    first.add(Symbol("z"))
    second = extract_logic_free_variables(expression)
    assert list(second) == [x, y]
    assert [v.type for v in second] == [int, Unknown]

    # an equal expression, of symbols of other types
    other = Conjunction((P(Symbol[str]("x")), P(y)))
    assert other == expression
    assert [v.type for v in extract_logic_free_variables(other)] == [
        str, Unknown
    ]


def test_walkers_with_other_rules_do_not_share_the_free_variables():
    x, y = Symbol("x"), Symbol("y")
    P = Symbol("P")
    implication = Implication(P(x), P(x, y))
    assert list(extract_logic_free_variables(implication)) == [y]

    class Head(ExtractFreeVariablesWalker):
        @add_match(Implication)
        def of_the_head(self, expression):
            return self.walk(expression.consequent)

    assert list(Head().walk(implication)) == [x]
    assert list(extract_logic_free_variables(implication)) == [y]


def test_computed_once_for_each_object_and_not_pickled():
    expression, calls = Conjunction((Symbol("x"),)), []

    def count(expression):
        calls.append(expression)
        return len(calls)

    assert expression.computed_once(count) == 1
    assert expression.computed_once(count) == 1
    assert pickle.loads(pickle.dumps(expression)).computed_once(count) == 2


def test_cached_free_variables_do_not_keep_the_expression_alive():
    expression = Conjunction((Symbol("x"),))
    extract_logic_free_variables(expression)
    reference = weakref.ref(expression)
    del expression
    gc.collect()
    assert reference() is None


def test_free_variables_of_a_copy_with_other_arguments():
    x, y = Symbol("x"), Symbol("y")
    expression = Conjunction((P(x),))
    assert list(extract_logic_free_variables(expression)) == [x]

    changed = copy.copy(expression)
    changed.formulas = (P(y),)
    assert list(extract_logic_free_variables(changed)) == [y]


def test_free_variables_of_a_tuple_of_expressions():
    x, y = Symbol("x"), Symbol("y")
    sets = extract_logic_free_variables((x, y))
    assert [list(variables) for variables in sets] == [[x], [y]]
