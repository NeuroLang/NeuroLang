from nl_expr.expression_walker import ExpressionWalker
from nl_expr.expressions import FunctionApplication
from nl_expr.logic import Conjunction

from ..standard_syntax import parser
from ..syntax_preprocessing import ProbFol2DatalogMixin


class ConstraintTranslator(ProbFol2DatalogMixin, ExpressionWalker):
    pass


def translated_constraint(text):
    (constraint,) = ConstraintTranslator().walk(parser(text)).formulas
    return constraint


def names_and_args(atom):
    assert isinstance(atom, FunctionApplication)
    return atom.functor.name, tuple(arg.name for arg in atom.args)


def test_constraint_of_one_atom_has_the_atom_as_body():
    constraint = translated_constraint("(has(x, z)) -: g(x)")
    assert names_and_args(constraint.antecedent) == ("has", ("x", "z"))


def test_constraint_that_projects_has_a_body_of_the_shared_variables():
    constraint = translated_constraint("(has(x, z), (x > 1)) -: g(x)")
    name, args = names_and_args(constraint.antecedent)
    assert name.startswith("fresh") and args == ("x",)


def test_constraint_with_a_comparison_keeps_its_atoms_beside_a_rule():
    constraint = translated_constraint("(r(x, y), (x > 1)) -: c(x, y)")
    atom, rule_body = constraint.antecedent.formulas
    assert isinstance(constraint.antecedent, Conjunction)
    assert names_and_args(atom) == ("r", ("x", "y"))
    name, args = names_and_args(rule_body)
    assert name.startswith("fresh") and args == ("x",)
