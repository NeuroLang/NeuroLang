"""
Compiler for the intermediate representation of a Datalog program.
The :class:`DatalogProgram` class processes the
intermediate representation of a program and extracts
the extensional, intentional, and builtin
sets.
"""

import operator as op
from copy import copy
from itertools import tee
from types import MappingProxyType
from typing import AbstractSet, Any, Callable, Tuple
from warnings import warn

from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NotConjunctiveExpression,
    NotConjunctiveExpressionNestedPredicates,
    ProtectedKeywordError,
)
from nl_expr.expression_walker import (
    ExpressionWalker,
    PatternWalker,
    ReplaceExpressionWalker,
    add_match,
)
from nl_expr.expressions import (
    Constant,
    Expression,
    FunctionApplication,
    NeuroLangException,
    Symbol,
    TypedSymbolTableMixin,
    is_leq_informative,
)
from nl_expr.type_system import Unknown, get_args, infer_type
from .expression_processing import (
    extract_logic_free_variables,
    is_conjunctive_expression,
    is_conjunctive_expression_with_nested_predicates
)
from .expressions import (
    NULL,
    UNDEFINED,
    Fact,
    Implication,
    NullConstant,
    Undefined,
    Union,
    predicate_identity,
)
from .range_restriction import (
    check_range_restriction,
    unbound_head_variables_error,
)
from .wrapped_collections import WrappedRelationalAlgebraSet

__all__ = [
    "Implication", "Fact", "Undefined", "NullConstant",
    "UNDEFINED", "NULL", "WrappedRelationalAlgebraSet",
    "DatalogProgram", "UnionOfConjunctiveQueries"
]


class UnionOfConjunctiveQueries:
    pass


def check_head_is_a_predicate(head, walked_head, symbol_table):
    """
    Raise if the functor of the *head* of a rule or a fact, walked as
    *walked_head*, is a function of the engine (a ``function_`` or a
    ``constant_`` of the solver, as the aggregation ``count``, or a symbol
    given a callable), which a rule or a fact cannot define.
    """
    functor = walked_head.functor
    if isinstance(functor, Symbol):
        functor = symbol_table.get(functor, functor)
    if not isinstance(functor, (Symbol, Union, Constant[AbstractSet])):
        raise ForbiddenExpressionError(
            f"`{head.functor.name}` is a function of the engine or a name "
            "given a value: a rule or a fact cannot define it; give the "
            "predicate another name"
        )


def facts_already_error(consequent):
    """The error of a rule for the predicate of *consequent*, a relation."""
    name = predicate_identity(consequent.functor)
    variables = ", ".join(f"x{i}" for i in range(len(consequent.args)))
    return NeuroLangException(
        f"`{name}` already has facts, so rules cannot define it too: give "
        "the facts another name and read them in a rule, as in "
        f"`{name}({variables}) :- {name}_facts({variables}).`"
    )


def signature_error(defined, consequent):
    """
    The error of the heads *defined* and *consequent* of one predicate
    with different numbers of arguments.
    """
    return NeuroLangException(
        f"`{predicate_identity(consequent.functor)}` is defined with "
        f"different signatures: {len(defined.args)} and "
        f"{len(consequent.args)} argument(s)."
    )


def facts_with_rules(union):
    """The facts of *union* whose predicate it defines by rules too."""
    atoms = [
        formula for formula in union.formulas
        if isinstance(formula, Implication)
        and isinstance(formula.consequent, FunctionApplication)
    ]
    ruled = {
        formula.consequent.functor for formula in atoms
        if not isinstance(formula, Fact)
    }
    return tuple(
        formula for formula in atoms
        if isinstance(formula, Fact) and formula.fact.functor in ruled
    )


class DatalogProgramMixin(TypedSymbolTableMixin, PatternWalker):
    '''
    Implementation of Datalog grammar in terms of
    Intermediate Representations. No query resolution implemented.
    In the symbol table the value for a symbol `S` is implemented as:

    * If `S` is part of the extensional database, then the value of the symbol
    is a set of tuples `a` representing `S(*a)` as facts. The type of the
    symbol must be more informative than `AbstractSet[Tuple]`

    * If `S` is part of the intentional database then its value is an
    `Union` of `Implications`. For instance
    `Q(x) :- R(x, x)` and `Q(x) :- T(x)` is represented as a symbol `Q`
     with value
     `Union((Implication(Q(x), R(x, x)), Implication(Q(x), T(x))))`.
     The type of the symbol `Q` in the symbol_table will be
     `UnionOfConjunctiveQueries`.
    '''

    def __init_subclass__(cls, **kwargs):
        for c in cls.mro()[1:-1]:
            if not hasattr(c, 'protected_keywords'):
                continue
            cls.protected_keywords = (
                cls.protected_keywords |
                c.protected_keywords
            )
        super().__init_subclass__(**kwargs)

    protected_keywords = set()

    constant_equals = Constant[Callable[[Any, Any], bool]](op.eq)
    constant_contains = Constant[Callable[[Any, Any], bool]](op.contains)

    @add_match(Symbol)
    def symbol(self, expression):
        new_expression = self.symbol_table.get(expression, expression)
        if new_expression is expression:
            return expression
        elif isinstance(new_expression, (Union, Constant[AbstractSet])):
            return expression
        else:
            return new_expression

    def resolve_session_symbols(self, consequent, antecedent):
        """*antecedent* with the values of the session symbols in it; a
        variable of the head, or with the name of a function, stays."""
        head = extract_logic_free_variables(consequent)
        kept = {
            variable: Symbol[variable.type].fresh()
            for variable in extract_logic_free_variables(antecedent)
            if variable in head
            or callable(
                getattr(self.symbol_table.get(variable), "value", None)
            )
        }
        antecedent = self.walk(ReplaceExpressionWalker(kept).walk(antecedent))
        return ReplaceExpressionWalker(
            {fresh: variable for variable, fresh in kept.items()}
        ).walk(antecedent)

    @add_match(Union, facts_with_rules)
    def union_with_facts_and_rules(self, union):
        """
        Give the facts of a predicate P defined by rules too to a fresh
        extensional relation F, which a rule of P reads:
        P(c), P(x) ← φ(x) ≡ ∃F: F(c), P(x) ← F(x), P(x) ← φ(x).
        """
        facts = facts_with_rules(union)
        moved = set(facts)
        relations = {fact.fact.functor: Symbol.fresh() for fact in facts}
        rules = {}
        for fact in facts:
            head = fact.fact
            args = tuple(Symbol.fresh() for _ in head.args)
            rules.setdefault(head.functor, Implication(
                head.functor(*args), relations[head.functor](*args)
            ))
        return self.walk(Union(
            tuple(f for f in union.formulas if f not in moved)
            + tuple(
                Fact(relations[f.fact.functor](*f.fact.args)) for f in facts
            )
            + tuple(rules.values())
        ))

    @add_match(Union)
    def union_of_cq(self, expression):
        """This pattern is here to avoid
        processing the full program when one rule
        is rewritten.
        """
        for formula in expression.formulas:
            self.walk(formula)

        return expression

    @add_match(Fact(FunctionApplication(Symbol, ...)))
    def fact(self, expression):
        fact = expression.fact
        if fact.functor.name in self.protected_keywords:
            raise ProtectedKeywordError(
                f'symbol {self.constant_set_name} is protected'
            )
        check_head_is_a_predicate(fact, fact, self.symbol_table)

        if any(
            not isinstance(a, Constant)
            for a in fact.args
        ):
            raise NeuroLangException(
                'Facts can only have constants as arguments'
            )

        self._initialize_fact_set_if_needed(fact)
        fact_set = self.symbol_table[fact.functor]

        if (
            isinstance(fact_set, Union)
            or fact.functor in self.not_relations()
        ):
            raise NeuroLangException(
                f"`{fact.functor.name}` is already defined by rules, so facts "
                "cannot be added to it: write them in the program that has "
                "the rules, or give them another name."
            )

        if not self.symbol_table.is_own(fact.functor):
            # the relation of an enclosing scope stays as it is
            fact_set = self.symbol_table[fact.functor] = Constant[
                fact_set.type
            ](copy(fact_set.value), auto_infer_type=False, verify_type=False)
        fact_set.value.add(fact.args)

        return expression

    def _initialize_fact_set_if_needed(self, fact):
        if fact.functor not in self.symbol_table:
            if fact.functor.type is Unknown:
                c = Constant(fact.args)
                set_type = c.type
            elif isinstance(fact.functor.type, Callable):
                set_type = Tuple[fact.functor.type.__args__[:-1]]
            else:
                raise NeuroLangException('Fact functor type incorrect')

            self.symbol_table[fact.functor] = \
                Constant[AbstractSet[set_type]](
                    WrappedRelationalAlgebraSet(),
                    verify_type=False
                )

    @add_match(Implication(
        FunctionApplication[bool](Symbol, ...),
        Expression
    ))
    def statement_intensional(self, expression):
        original_expression = expression
        check_head_is_a_predicate(
            expression.consequent, expression.consequent, self.symbol_table
        )
        consequent = self.walk(expression.consequent)
        antecedent = self.walk(expression.antecedent)
        expression = Implication(consequent, antecedent)

        self._validate_implication_syntax(consequent, antecedent)
        check_range_restriction(expression, self.symbol_table)

        symbol = consequent.functor.cast(UnionOfConjunctiveQueries)

        if symbol in self.symbol_table:
            disj = self._new_intensional_internal_representation(consequent)
        else:
            disj = tuple()

        if expression not in disj:
            disj += (expression,)

        self.symbol_table[symbol] = Union(disj)

        return original_expression

    def _new_intensional_internal_representation(self, consequent):
        symbol = consequent.functor.cast(UnionOfConjunctiveQueries)
        value = self.symbol_table[symbol]
        if (
            isinstance(value, Constant) and
            is_leq_informative(value.type, AbstractSet)
        ):
            raise facts_already_error(consequent)
        disj = self.symbol_table[symbol].formulas

        # a head not an application is that of probabilistic facts
        if not isinstance(disj[0].consequent, FunctionApplication):
            raise facts_already_error(consequent)
        if (
            len(extract_logic_free_variables(disj[0].consequent.args)) !=
            len(consequent.args)
        ):
            raise signature_error(disj[0].consequent, consequent)

        return disj

    def _validate_implication_syntax(self, consequent, antecedent):
        if consequent.functor.name in self.protected_keywords:
            raise ProtectedKeywordError(
                f'symbol {consequent.functor} is protected'
            )

        if any(
            not isinstance(arg, (Constant, Symbol))
            for arg in consequent.args
        ):
            raise NeuroLangException(
                f'The consequent {consequent} can only be '
                'constants or symbols'
            )

        consequent_symbols = consequent._symbols - consequent.functor._symbols

        if not consequent_symbols.issubset(antecedent._symbols):
            raise unbound_head_variables_error(
                Implication(consequent, antecedent)
            ) or NeuroLangException(
                "All variables on the consequent need to be on the antecedent"
            )

        if not is_conjunctive_expression(consequent):
            raise NotConjunctiveExpression(
                f'Expression {consequent} is not conjunctive'
            )

        if not is_conjunctive_expression_with_nested_predicates(antecedent):
            raise NotConjunctiveExpressionNestedPredicates(
                f'Expression {antecedent} is not conjunctive'
            )

    @staticmethod
    def new_set(iterable=None, row_type=None, verify_row_type=False):
        return WrappedRelationalAlgebraSet(
            iterable=iterable, row_type=row_type,
            verify_row_type=verify_row_type
        )

    def intensional_database(self):
        """
        Return a read-only mapping of the rules of each predicate defined
        by rules. It is read from the symbol table once, and the same
        mapping returned, until the table changes: a query asks for it some
        75 times, each a walk of every symbol of the table and of the
        scopes enclosing it (0.3 to 0.5 s of a query on NeuroStore).
        """
        protected = frozenset(self.protected_keywords)
        return self.symbol_table.computed(
            ("intensional_database", protected),
            lambda: MappingProxyType({
                k: v for k, v
                in self.symbol_table.items()
                if (
                    k not in protected
                    and k.type is UnionOfConjunctiveQueries
                )
            })
        )

    def predicate_terms(self, predicate):
        try:
            pred_repr = self.symbol_table[predicate]
            if isinstance(pred_repr, Union):
                head_args = self._predicate_terms_intensional(pred_repr)
                return head_args
            elif is_leq_informative(pred_repr.type, AbstractSet):
                row_type = get_args(pred_repr.type)[0]
                row_len = len(get_args(row_type))
                return tuple(
                    Symbol(str(i))
                    for i in range(row_len)
                )
            else:
                raise NeuroLangException(f'Predicate {predicate} not found')
        except KeyError:
            raise NeuroLangException(f'Predicate {predicate} not found')

    def _predicate_terms_intensional(self, pred_repr):
        head_args = None
        head_identity = None
        for formula in pred_repr.formulas:
            current_identity = predicate_identity(formula.consequent.functor)
            if head_args is None:
                head_args = formula.consequent.args
                head_identity = current_identity
            elif head_identity != current_identity:
                warn(
                    'Several argument names found in the rules '
                    f'defining {head_identity}, keeping one'
                )
                break
        return head_args

    def extensional_database(self):
        """
        A read-only mapping of the relations of the symbol table but
        those of :meth:`not_relations`, filtered once while the table
        keeps the mapping of its relations, until it or a scope enclosing
        it changes: the symbols not relations are in the table too.
        """
        relations = self.symbol_table.symbols_by_type(AbstractSet)
        cached = getattr(self, "_extensional_database", None)
        if cached is None or cached[0] is not relations:
            excluded = self.not_relations()
            cached = self._extensional_database = (
                relations, MappingProxyType({
                    symbol: value for symbol, value in relations.items()
                    if symbol not in excluded
                })
            )
        return cached[1]

    def forget_removed_predicates(self):
        """Forget what the program keeps of the predicates that are no longer
        in the symbol table: here, nothing."""

    def not_relations(self):
        """The symbols of sets of the symbol table not relations."""
        return self.protected_keywords

    def builtins(self):
        return self.symbol_table.symbols_by_type(Callable)

    def add_extensional_predicate_from_tuples(
        self, symbol, iterable, type_=Unknown
    ):
        if type_ is Unknown:
            new_set = self.new_set(iterable)
            type_ = new_set.row_type
        else:
            new_set = self.new_set(iterable=iterable, row_type=type_)

        constant = Constant[AbstractSet[type_]](
            new_set,
            auto_infer_type=False,
            verify_type=False
        )
        symbol = symbol.cast(constant.type)
        self.symbol_table[symbol] = constant

    @staticmethod
    def infer_iterable_type(iterable):
        """Infer the type of iterable elements
        without modifying the iterable.

        Parameters
        ----------
        iterable : Iterable
            iterable from which to infer
            element's type

        Returns
        -------
        type, iterable
            the inferred type and the iterable.
        """
        type_ = Unknown
        if hasattr(iterable, 'fetch_one'):
            if iterable.is_empty():
                first = None
            else:
                first = iterable.fetch_one()
                if first == tuple():
                    first = None
        else:
            iterable_, iterable = tee(iterable)
            try:
                first = next(iterable_)
            except StopIteration:
                first = None
        if isinstance(first, Expression):
            type_ = first.type
        elif first is not None:
            type_ = infer_type(first)
        return type_, iterable


class DatalogProgram(DatalogProgramMixin, ExpressionWalker):
    pass
