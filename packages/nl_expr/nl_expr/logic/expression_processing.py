from operator import and_, invert, or_
from typing import Any

from ..exceptions import NeuroLangException
from ..expression_walker import PatternWalker, add_match
from ..expressions import (
    Constant,
    Expression,
    FunctionApplication,
    Symbol
)
from ..utils.orderedset import OrderedSet
from . import (
    FALSE,
    TRUE,
    BinaryLogicOperator,
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    LogicOperator,
    NaryLogicOperator,
    Negation,
    Quantifier,
    Union
)


class LogicSolver(PatternWalker):
    @add_match(Conjunction)
    def evaluate_conjunction(self, expression):
        unsolved_formulas = tuple()
        for formula in expression.formulas:
            solved_formula = self.walk(formula)
            if isinstance(solved_formula, Constant):
                if not bool(solved_formula.value):
                    return FALSE
            else:
                unsolved_formulas += (solved_formula,)

        if len(unsolved_formulas) == 0:
            return TRUE
        elif len(unsolved_formulas) == 1:
            return unsolved_formulas[0]
        else:
            return Conjunction(unsolved_formulas)

    @add_match(Disjunction)
    def evaluate_disjunction(self, expression):
        unsolved_formulas = tuple()
        for formula in expression.formulas:
            solved_formula = self.walk(formula)
            if isinstance(solved_formula, Constant):
                if bool(solved_formula.value):
                    return TRUE
            else:
                unsolved_formulas += (solved_formula,)

        if len(unsolved_formulas) == 0:
            return FALSE
        elif len(unsolved_formulas) == 1:
            return unsolved_formulas[0]
        else:
            return Disjunction(unsolved_formulas)

    @add_match(Negation)
    def evaluate_negation(self, expression):
        solved_formula = self.walk(expression.formula)
        if isinstance(solved_formula, Constant):
            return Constant[bool](not solved_formula.value)
        if isinstance(solved_formula, Negation):
            solved_formula = solved_formula.formula
        else:
            solved_formula = Negation(solved_formula)
        return solved_formula

    @add_match(Implication(..., TRUE))
    def evaluate_implication_true_antecedent(self, expression):
        return self.walk(expression.consequent)

    @add_match(Implication(..., FALSE))
    def evaluate_implication_false_antecedent(self, expression):
        return TRUE

    @add_match(Implication(TRUE, ...))
    def evaluate_implication_true_consequent(self, expression):
        return TRUE

    @add_match(Implication(FALSE, ...))
    def evaluate_implication_false_consequent(self, expression):
        return self.walk(Negation(expression.antecedent))

    @add_match(Implication)
    def evaluate_implication(self, expression):
        solved_antecedent = self.walk(expression.antecedent)
        if solved_antecedent is not expression.antecedent:
            return self.walk(
                Implication(expression.consequent, solved_antecedent)
            )

        solved_consequent = self.walk(expression.consequent)
        if solved_consequent is not expression.consequent:
            return self.walk(Implication(solved_consequent, solved_antecedent))

        return expression


def is_logic_function_application(function_application):
    if not isinstance(function_application.functor, Constant):
        return False
    functor_value = function_application.functor.value
    return functor_value in (and_, or_, invert)


class TranslateToLogic(PatternWalker):
    @add_match(FunctionApplication(Constant[Any](and_), ...))
    def build_conjunction(self, conjunction):
        args = tuple()
        for arg in conjunction.args:
            new_arg = self.walk(arg)
            if isinstance(new_arg, Conjunction):
                args += new_arg.formulas
            else:
                args += (new_arg,)

        return self.walk(Conjunction(args))

    @add_match(FunctionApplication(Constant[Any](or_), ...))
    def build_disjunction(self, disjunction):
        args = tuple()
        for arg in disjunction.args:
            new_arg = self.walk(arg)
            if isinstance(new_arg, Disjunction):
                args += new_arg.formulas
            else:
                args += (new_arg,)

        return self.walk(Disjunction(args))

    @add_match(FunctionApplication(Constant[Any](invert), ...))
    def build_negation(self, inversion):
        arg = self.walk(inversion.args[0])
        return self.walk(Negation(arg))

    @add_match(
        LogicOperator,
        lambda expression: any(
            isinstance(arg, FunctionApplication)
            and is_logic_function_application(arg)
            for arg in expression.unapply()
        ),
    )
    def translate_logic_operator(self, expression):
        args = expression.unapply()
        new_args = tuple()
        changed = False
        for arg in args:
            if isinstance(
                arg, FunctionApplication
            ) and is_logic_function_application(arg):
                new_arg = self.walk(arg)
            else:
                new_arg = arg

            if new_arg is not arg:
                changed = True

            new_args += (new_arg,)

        if changed:
            expression = self.walk(expression.apply(*new_args))
        return expression


class WalkLogicProgramAggregatingSets(PatternWalker):
    @add_match(Conjunction)
    def conjunction(self, expression):
        fvs = OrderedSet()
        for formula in expression.formulas:
            fvs |= self.walk(formula)
        return fvs

    @add_match(Union)
    def union(self, expression):
        return self.conjunction(expression)

    @add_match(Disjunction)
    def disjunction(self, expression):
        return self.conjunction(expression)

    @add_match(Negation)
    def negation(self, expression):
        return self.walk(expression.formula)

    @add_match(Quantifier)
    def quantifier(self, expression):
        return self.walk(expression.body)

    @add_match(NaryLogicOperator)
    def walk_nary(self, expression):
        fvs = OrderedSet()
        for arg in expression.unapply():
            fvs |= self.walk(arg)
        return fvs

    @add_match(BinaryLogicOperator)
    def walk_binary_logic_expression(self, expression):
        left, right = expression.unapply()
        new_left = self.walk(left)
        new_right = self.walk(right)
        return new_left | new_right

    @add_match(LogicOperator)
    def logic_operator(self, expression):
        fvs = OrderedSet()
        for arg in expression.unapply():
            fvs |= self.walk(arg)
        return fvs


class ExtractFreeVariablesWalker(WalkLogicProgramAggregatingSets):
    @add_match(FunctionApplication)
    def extract_variables_fa(self, expression):
        args = expression.args

        variables = OrderedSet()
        for a in args:
            if isinstance(a, Symbol):
                variables.add(a)
            elif isinstance(a, (FunctionApplication, LogicOperator)):
                variables |= self.walk(a)
            elif isinstance(a, Constant):
                pass
            else:
                raise NeuroLangException("Not a Datalog function application")
        return variables

    @add_match(Quantifier)
    def extract_variables_q(self, expression):
        return self.walk(expression.body) - expression.head._symbols

    @add_match(Implication)
    def extract_variables_s(self, expression):
        return self.walk(expression.antecedent) - self.walk(
            expression.consequent
        )

    @add_match(Symbol)
    def extract_variables_symbol(self, expression):
        return OrderedSet((expression,))

    @add_match(Constant)
    def _(self, expression):
        return OrderedSet()


def extract_logic_free_variables(expression):
    """Extract variables from expression assuming it's in logic format.

    Parameters
    ----------
    expression : Expression


    Returns
    -------
        OrderedSet
            set of all free variables in the expression.
    """
    if not isinstance(expression, Expression):  # a tuple of them
        return _free_variables(expression)
    return expression.computed_once(_free_variables).copy()


def _free_variables(expression):
    return ExtractFreeVariablesWalker().walk(expression)


class ExtractLogicPredicates(WalkLogicProgramAggregatingSets):
    @add_match(Symbol)
    def symbol(self, expression):
        return OrderedSet()

    @add_match(Constant)
    def constant(self, expression):
        return OrderedSet()

    @add_match(FunctionApplication)
    def extract_predicates_fa(self, expression):
        return OrderedSet([expression])

    @add_match(Negation)
    def negation(self, expression):
        return OrderedSet([expression])


def extract_logic_predicates(expression):
    """Extract predicates from expression
    knowing that it's in logic format, if
    predicates are negated then (not predicate)
    will be the result.ormat

    Parameters
    ----------
    expression : Expression
        expression to extract predicates from


    Returns
    -------
    OrderedSet
        set of all predicates in the expression in lexicographical
        order.

    """
    edp = ExtractLogicPredicates()
    return edp.walk(expression)


class ExtractLogicAtoms(WalkLogicProgramAggregatingSets):
    @add_match(Symbol)
    def symbol(self, expression):
        return OrderedSet()

    @add_match(Constant)
    def constant(self, expression):
        return OrderedSet()

    @add_match(FunctionApplication)
    def extract_predicates_fa(self, expression):
        return OrderedSet([expression])


def extract_logic_atoms(expression):
    """Extract atoms from expression
    knowing that it's in logic format

    Parameters
    ----------
    expression : Expression
        expression to extract predicates from


    Returns
    -------
    OrderedSet
        set of all atoms in the expression in lexicographical
        order.

    """
    edp = ExtractLogicAtoms()
    return edp.walk(expression)


class ExtractRelationalAtoms(ExtractLogicAtoms):
    """The atoms of relational symbols, not those of builtins."""

    @add_match(FunctionApplication(Constant, ...))
    def builtin(self, expression):
        return OrderedSet()


class ExtractConjunctAtoms(ExtractRelationalAtoms):
    """The atoms of relational symbols which are conjuncts of a
    conjunction, or the formula itself if it is one, not those within its
    negations, quantifiers or disjunctions."""

    @add_match(Negation)
    def negation(self, expression):
        return OrderedSet()

    @add_match(Quantifier)
    def quantifier(self, expression):
        return OrderedSet()

    @add_match(Disjunction)
    def disjunction(self, expression):
        return OrderedSet()


def extract_conjuncts(formula):
    """The conjuncts of *formula*, or itself if not a conjunction."""
    if isinstance(formula, Conjunction):
        return formula.formulas
    return (formula,)


class ExtractExistentialPrefix(PatternWalker):
    """The variables of the existential quantifiers a formula starts
    with, and their body."""

    @add_match(ExistentialPredicate)
    def existential(self, expression):
        variables, body = self.walk(expression.body)
        return OrderedSet([expression.head]) | variables, body

    @add_match(...)
    def body(self, expression):
        return OrderedSet(), expression


def has_existential_quantifiers(query):
    """Check if the logic expression has
    existentially-quantified variables

    Parameters
    ----------
    query : LogicExpression
        Logic expression to check whether existential
        quantifiers exists inside.

    Returns
    -------
    bool
        True if and only if there is an existentially-quantified variable
        in the expression.
    """
    return HasExistentialPredicates().walk(query)


class HasExistentialPredicates(PatternWalker):
    @add_match(FunctionApplication)
    def walk_function_application(self, expression):
        return False

    @add_match(ExistentialPredicate)
    def existential_predicate(self, expression):
        return True

    @add_match(NaryLogicOperator)
    def nary(self, expression):
        return any(
            self.walk(f)
            for f in expression.formulas
        )

    @add_match(LogicOperator)
    def operator(self, expression):
        return any(
            self.walk(f)
            for f in expression.unapply()
        )


def extract_functors(formula):
    """The functors of the atoms of *formula*."""
    return {atom.functor for atom in extract_logic_atoms(formula)}


def union_has_the_same_columns(formula):
    """
    Whether the disjuncts of *formula*, below its existential quantifiers,
    all have its free variables, as the relations of a union need the
    same columns: ``R(x, y) ∨ S(x)`` holds for any ``y`` when ``S(x)``
    does, which the union of their plans cannot give.
    """
    free_variables = extract_logic_free_variables(formula)
    while isinstance(formula, ExistentialPredicate):
        formula = formula.body
    if not isinstance(formula, Disjunction):
        return True
    return all(
        free_variables <= extract_logic_free_variables(disjunct)
        for disjunct in formula.formulas
    )


def have_the_same_free_variables(formulas):
    """Inclusion-exclusion is only sound when all conjuncts have the same
    free variables: the disjunctions in the expansion are otherwise
    not range-restricted and the containment test used to compute the
    Möbius weights does not apply.
    """
    free_variables = extract_logic_free_variables(formulas[0])
    return all(
        extract_logic_free_variables(formula) == free_variables
        for formula in formulas[1:]
    )


def is_existential_conjunct(formula):
    """Whether *formula* is an existential, possibly negated."""
    if isinstance(formula, Negation):
        formula = formula.formula
    return isinstance(formula, ExistentialPredicate)
