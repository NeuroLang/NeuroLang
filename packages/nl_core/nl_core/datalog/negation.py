from typing import AbstractSet, Callable, Tuple

from nl_expr.exceptions import (
    NotConjunctiveExpressionNegation,
    ProtectedKeywordError,
)
from nl_expr.expression_walker import PatternWalker, add_match
from nl_expr.expressions import (
    Constant,
    FunctionApplication,
    NeuroLangException,
    NonConstant,
    Symbol,
    is_leq_informative,
)
from nl_expr.logic import (
    FALSE,
    TRUE,
    Conjunction,
    Implication,
    Negation,
    Union,
)
from nl_expr.logic.transformations import NegationOfTruthValueMixin
from nl_expr.type_system import Unknown
from .basic_representation import (
    DatalogProgram,
    UnionOfConjunctiveQueries,
    check_head_is_a_predicate,
    facts_already_error,
    signature_error,
)
from .expression_processing import extract_logic_free_variables
from .range_restriction import (
    check_range_restriction,
    is_negated_disjunction,
    unbound_head_variables_error,
)


class NegativeFact(Implication):
    '''This class defines negative facts. They are composed of an inverted
    antecedent and False in the consequent. It is not necessary that the
    initialization parameter is inverted.'''

    def __init__(self, antecedent):
        super().__init__(Constant(False), Negation(antecedent))

    @property
    def fact(self):
        return self.antecedent

    def __repr__(self):
        return 'NegativeFact{{{} \u2190 {}}}'.format(
            repr(self.antecedent), True
        )


class DatalogProgramNegationMixin(NegationOfTruthValueMixin):
    '''Datalog solver that implements negation. Adds the possibility of
    inverted terms when checking that expressions are in conjunctive
    normal form.'''

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.negated_symbols = {}

    @add_match(
        Implication(FunctionApplication[bool](Symbol, ...), NonConstant)
    )
    def statement_intensional(self, expression):
        original_expression = expression
        consequent = self.resolve_session_symbols((), expression.consequent)
        antecedent = self.resolve_session_symbols((), expression.antecedent)
        expression = Implication(consequent, antecedent)

        check_head_is_a_predicate(
            original_expression.consequent, consequent, self.symbol_table
        )
        self._check_implication(consequent, antecedent)

        consequent_symbols = consequent._symbols - consequent.functor._symbols

        if not consequent_symbols.issubset(antecedent._symbols):
            raise unbound_head_variables_error(
                expression
            ) or NeuroLangException(
                "All variables on the consequent need to be on the antecedent"
            )
        check_range_restriction(expression, self.symbol_table)

        if consequent.functor in self.symbol_table:
            value = self.symbol_table[consequent.functor]
            self._is_previously_defined(value, consequent)
            disj = self.symbol_table[consequent.functor].formulas
            self._is_in_idb(expression, disj)

        else:
            disj = tuple()

        if expression not in disj:
            disj += (expression,)

        symbol = consequent.functor.cast(UnionOfConjunctiveQueries)
        self.symbol_table[symbol] = Union(disj)

        return original_expression

    def _check_implication(self, consequent, antecedent):
        if consequent.functor.name in self.protected_keywords:
            raise ProtectedKeywordError(
                f'symbol {consequent.functor.name} is protected'
            )

        if not is_conjunctive_negation(antecedent):
            raise NotConjunctiveExpressionNegation(
                f'Expression {antecedent} is not conjunctive'
            )

    def _is_previously_defined(self, value, consequent):
        if (
            isinstance(value, Constant) and
            is_leq_informative(value.type, AbstractSet)
        ):
            raise facts_already_error(consequent)

    def _is_in_idb(self, expression, eb):
        # a head not an application is that of probabilistic facts
        if not isinstance(eb[0].consequent, FunctionApplication):
            raise facts_already_error(expression.consequent)
        if (
            len(extract_logic_free_variables(eb[0].consequent.args)
                ) != len(expression.consequent.args)
        ):
            raise signature_error(eb[0].consequent, expression.consequent)

    @add_match(NegativeFact)
    def negative_fact(self, expression):
        fact = expression.fact.formula
        if fact.functor.name in self.protected_keywords:
            raise NeuroLangException(
                f'symbol {self.constant_set_name} is protected'
            )

        if any(not isinstance(a, Constant) for a in fact.args):
            raise NeuroLangException(
                'Facts can only have constants as arguments'
            )

        self._not_in_negated_symbol(fact)

        fact_set = self.negated_symbols[fact.functor.name]

        if isinstance(fact_set, Union):
            raise NeuroLangException(
                f'{fact.functor.name} has been previously '
                'define as intentional predicate.'
            )

        fact_set.value.add(Constant(fact.args))

        return expression

    def _not_in_negated_symbol(self, fact):
        if fact.functor.name not in self.negated_symbols:
            if fact.functor.type is Unknown:
                c = Constant(fact.args)
                set_type = c.type
            elif isinstance(fact.functor.type, Callable):
                set_type = Tuple[fact.functor.type.__args__[:-1]]
            else:
                raise NeuroLangException('Fact functor type incorrect')

            self.negated_symbols[fact.functor.name] = \
                Constant[AbstractSet[set_type]](set())


def is_conjunctive_negation(expression):
    stack = [expression]
    while stack:
        exp = stack.pop()
        if exp == TRUE or exp == FALSE:
            pass
        elif isinstance(exp, FunctionApplication):
            stack += [
                arg for arg in exp.args
                if isinstance(arg, FunctionApplication)
            ]
        elif isinstance(exp, Conjunction):
            stack += exp.formulas
        elif isinstance(exp, Negation) and not is_negated_disjunction(exp):
            stack.append(exp.formula)
        else:
            return False

    return True


class DatalogProgramNegation(DatalogProgramNegationMixin, DatalogProgram):
    pass
