"""
Tuples written in a rule, as sugar for the function building them and for
the ones taking them apart.

The front-ends write ``(y, 'b')`` as `tuple_literal` ``(y, 'b')``, which
`DesugarTuples` replaces before the program sees the rule. A tuple equal to
a term with a value is a pattern, and the term is taken apart, to work on its
elements: ``has_length(x, 2), y == element(x, 0), 'b' == element(x, 1)``. Only
if ``x`` has no other value is it built, ``x == as_tuple(y, 'b')``. A tuple in
an atom or in a head is first named by a variable: ``t((y, 'b'))`` is
``t(w), w == (y, 'b')``. So is any expression in an atom of a relation:
``n(x, x + 1)`` is ``n(x, w), w == x + 1``.
"""
from collections.abc import Hashable, Set
from functools import wraps
from operator import contains, eq, floordiv
from typing import Any

from nl_core.datalog.aggregation import is_builtin_aggregation_functor
from nl_core.datalog.constraints_representation import RightImplication
from nl_core.datalog.expressions import AggregationApplication, is_literal
from nl_core.datalog.range_restriction import bound_variables
from nl_expr.exceptions import (
    ForbiddenExpressionError,
    UnsupportedProgramError,
)
from nl_expr.expression_walker import (
    ExpressionWalker,
    PatternWalker,
    ReplaceExpressionWalker,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import (
    Constant,
    FunctionApplication,
    Keyword,
    Symbol,
)
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
    Union,
)
from nl_expr.logic.expression_processing import (
    ExtractRelationalAtoms,
    extract_conjuncts,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import ReplaceFreeSymbolWalker
from nl_expr.utils.various import as_tuple, tuple_literal

EQ = Constant(eq)
CONTAINS = Constant(contains)


def columnwise(function):
    """
    *function* of one value and an argument, also taking a column of the
    values, which the relational algebra then gives all at once.
    """
    @wraps(function)
    def on_values(value, argument):
        # a column: a value can be a tuple, so it has dimensions too, and
        # have a "map" that is not a method
        if callable(getattr(value, "map", None)):
            return value.map(lambda one: function(one, argument))
        return function(value, argument)

    on_values.columnwise = True
    return on_values


@columnwise
def has_length(value, length):
    """Whether *value* is a tuple of *length* elements."""
    # first, as this is asked of each value of a column
    if isinstance(value, tuple):
        return len(value) == length
    if not isinstance(value, Hashable):
        # the values of a relation are hashable: it did not keep the tuple
        raise UnsupportedProgramError(
            "The relational algebra backend in use does not store tuples: "
            "they cannot be taken apart"
        )
    return False


@columnwise
def element(value, index):
    """
    The element at *index* of the tuple *value*, or None: it can be
    computed before the rows that `has_length` refuses are dropped.
    """
    if isinstance(value, tuple) and index < len(value):
        return value[index]
    return None


BUILD_TUPLES = ReplaceExpressionWalker(
    {Constant(tuple_literal): Constant(as_tuple)}
)


def tuple_term(elements):
    """The term of the tuple of the expressions *elements*: a constant, or
    a `tuple_literal` if one of them is not."""
    if all(isinstance(e, Constant) for e in elements):
        return Constant(tuple(elements))
    return Constant(tuple_literal)(*elements)


def holds_literals(expression):
    """Whether *expression* holds tuples as they are written in a rule."""
    return any(is_literal(e) for _, e in expression_iterator(expression))


def is_sugared(formula):
    """Whether *formula* holds such tuples, or an atom an expression."""
    return holds_literals(formula) or any(
        isinstance(arg, FunctionApplication)
        for atom in ExtractRelationalAtoms().walk(formula)
        for arg in atom.args
    )


def aggregates_in_tuples(head, symbol_table):
    """The aggregates of the engine in the tuples of *head*, not a function
    of the session with the name of one."""
    return isinstance(head, FunctionApplication) and [
        e for arg in head.args if is_literal(arg)
        for _, e in expression_iterator(arg)
        if is_builtin_aggregation_functor(getattr(e, "functor", None))
        and isinstance(symbol_table.get(e.functor), Keyword)
    ]


def is_value(value):
    """Whether *value*, of a symbol, is a constant other than a relation."""
    return isinstance(value, Constant) and not isinstance(value.value, Set)


def session_values(expression, symbol_table):
    """The values of the free symbols of *expression* that are neither a
    relation nor a function: they are not variables."""
    values = {}
    for symbol in extract_logic_free_variables(expression):
        value = symbol_table.get(symbol)
        if is_value(value) and not callable(value.value):
            values[symbol] = value
    return values


def with_session_values(rule, symbol_table):
    """*rule* with the values of the session's constants in its body, where
    they are no variables, and in the terms its head computes; one that
    is an argument of the head is there by ``c == value``, but a variable
    if the head computes a term, as is the ``y`` of its ``count(y)``."""
    head = rule.consequent
    named = {arg for arg in head.args if isinstance(arg, Symbol)}
    values = session_values(
        Conjunction((head, rule.antecedent)), symbol_table
    )
    terms = [
        arg for arg in head.args if isinstance(arg, FunctionApplication)
        and isinstance(arg.functor, Symbol)  # not an operation, a tuple
    ]
    if terms:
        variables = named.union(*(term.args[:1] for term in terms))
        values = {c: v for c, v in values.items() if c not in variables}
    head = ReplaceFreeSymbolWalker(
        {c: v for c, v in values.items() if c not in named}
    ).walk(head)
    body = ReplaceFreeSymbolWalker(values).walk(rule.antecedent)
    if named & values.keys():
        body = Conjunction(extract_conjuncts(body) + tuple(
            EQ(c, values[c]) for c in named & values.keys()
        ))
    return rule.apply(head, body)


class DesugarTuples(ExpressionWalker):
    """Rewrite the tuples and the expressions of a rule, see the module."""

    def __init__(self, symbol_table):
        self.symbol_table = symbol_table

    @add_match(FunctionApplication(Constant, ...), holds_literals)
    def literal_in_operator(self, application):
        return BUILD_TUPLES.walk(application)

    @add_match(FunctionApplication(Constant, ...))
    def operator(self, application):
        # what it holds is computed, as `f(x + 1)`: it has no atoms
        return application

    @add_match(
        Implication(
            ..., FunctionApplication(Constant[Any](floordiv), ...)
        )
    )
    def conditional_rule(self, rule):
        # rewritten when it is walked by the program, as a `Condition`
        return rule

    @add_match(Implication, lambda rule: holds_literals(rule.consequent))
    def literal_in_head(self, rule):
        if aggregates_in_tuples(rule.consequent, self.symbol_table):
            return rule  # it is two rules, which the program adds
        names = {}
        head = NameLiterals(names).walk(rule.consequent)
        return self.walk(rule.apply(
            head, Conjunction((rule.antecedent, *equalities(names)))
        ))

    @add_match(Implication)
    def literal_in_rule(self, rule):
        return rule.apply(rule.consequent, self.walk(rule.antecedent))

    @add_match(FunctionApplication(Symbol, ...), is_sugared)
    def literal_in_atom(self, atom):
        return self.walk(Conjunction((atom,)))

    @add_match(Negation, is_sugared)
    def negation(self, negation):
        return Negation(self._quantified(negation.formula))

    @add_match(Disjunction, is_sugared)
    def disjunction(self, disjunction):
        return Disjunction(tuple(
            map(self._quantified, disjunction.formulas)
        ))

    @add_match(Conjunction, is_sugared)
    def conjunction(self, conjunction):
        formulas = ()
        for formula in conjunction.formulas:
            formulas += self._named(formula)
        # a variable can have the name of a relation
        symbols = {
            symbol: value for symbol, value in self.symbol_table.items()
            if is_value(value)
        }
        while pattern := next(
            (f for f in formulas if is_pattern(f, formulas, symbols)), None
        ):
            # first, to drop the other values before they are used
            formulas = taken_apart(pattern) + tuple(
                f for f in formulas if f is not pattern
            )
        return Conjunction(self.walk(formulas))

    def _named(self, formula):
        """The conjuncts of *formula*, the expressions in an atom named. A
        function is applied to them instead."""
        if not (
            isinstance(formula, FunctionApplication)
            and isinstance(formula.functor, Symbol)
        ):
            return (formula,)
        value = self.symbol_table.get(formula.functor)
        if is_value(value):
            return (value(*formula.args),)
        names = {}
        args = NameExpressions(names).walk(formula.args)
        return (formula.functor(*args), *equalities(names))

    def _quantified(self, formula):
        """*formula* rewritten, the variables this adds quantified in it."""
        # else they are variables that nothing binds in *formula*
        formula = ReplaceExpressionWalker(
            session_values(formula, self.symbol_table)
        ).walk(formula)
        walked = self.walk(formula)
        for variable in extract_logic_free_variables(
            walked
        ) - extract_logic_free_variables(formula):
            walked = ExistentialPredicate(variable, walked)
        return walked


class NameLiterals(ExpressionWalker):
    """Replace each tuple by a variable, given in *names*."""

    def __init__(self, names):
        self.names = names

    @add_match(FunctionApplication, is_literal)
    def literal(self, literal):
        return self.names.setdefault(literal, Symbol.fresh())


class NameExpressions(NameLiterals):
    """Replace each expression, a tuple too, by a variable."""

    @add_match(FunctionApplication)
    def expression(self, expression):
        return self.names.setdefault(expression, Symbol.fresh())


def is_computed(term, body):
    """Whether *term* is an expression of a variable of *body*."""
    return isinstance(term, FunctionApplication) and not (
        extract_logic_free_variables(term).isdisjoint(
            extract_logic_free_variables(body)
        )
    )


def equalities(names):
    """The equality of each variable with the expression it names."""
    return tuple(EQ(name, value) for value, name in names.items())


def sides(formula):
    """The (term, tuple) that *formula*, an equality or a ``contains`` of a
    tuple as it is written, relates; None if it is not one."""
    if not (
        isinstance(formula, FunctionApplication)
        and formula.functor in (EQ, CONTAINS)
    ):
        return None
    term, literal = formula.args
    if formula.functor == EQ and is_literal(term):
        term, literal = literal, term
    return (term, literal) if is_literal(literal) else None


def is_pattern(formula, formulas, symbol_table):
    """Whether *formula* relates a tuple to a term that the others of
    *formulas* bind: the term is taken apart, to compare its elements, and
    no tuple is built. A set is, if this binds a variable."""
    related = sides(formula)
    if related is None:
        return False
    bound = bound_variables(
        Conjunction(tuple(f for f in formulas if f is not formula)),
        symbol_table,
    )
    term, literal = map(extract_logic_free_variables, related)
    return term <= bound and (
        formula.functor == EQ or not literal <= bound
    )


def taken_apart(formula):
    """The formulas that hold when *formula*, a pattern, does."""
    term, literal = sides(formula)
    formulas = ()
    if formula.functor == CONTAINS:
        name = Symbol.fresh()
        formulas += (CONTAINS(term, name),)
        term = name
    formulas += (Constant(has_length)(term, Constant(len(literal.args))),)
    for index, item in enumerate(literal.args):
        if isinstance(item, FunctionApplication) and not is_literal(item):
            # a value to join on, computed apart
            name = Symbol.fresh()
            formulas += (EQ(name, item),)
            item = name
        formulas += (EQ(item, Constant(element)(term, Constant(index))),)
    return formulas


def aggregate_apart(rule, aggregates):
    """P((f(x), sum(y))) ← φ ≡
    P((u, v)) ← F(u, v), F(u, sum(y)) ← φ, u == f(x)."""
    head = rule.consequent
    names = {e: Symbol.fresh() for e in (*aggregates, *(
        arg for arg in head.args
        if isinstance(arg, FunctionApplication) and not is_literal(arg)
    ))}
    head = ReplaceExpressionWalker(names).walk(head)
    groups = {
        e: Symbol.fresh() for _, e in expression_iterator(head)
        if isinstance(e, FunctionApplication) and not is_literal(e)
        and e._symbols.isdisjoint(names.values())
    }
    head = ReplaceExpressionWalker(groups).walk(head)
    results = Symbol.fresh()(*extract_logic_free_variables(head))
    terms = {name: e for e, name in names.items()}
    return Union((
        rule.apply(
            results.functor(*(terms.get(v, v) for v in results.args)),
            Conjunction((rule.antecedent, *equalities(groups))),
        ),
        rule.apply(head, results),
    ))


class DesugarTuplesMixin(PatternWalker):
    """`DesugarTuples` on the rules added to a program."""

    @add_match(
        Implication,
        lambda rule: holds_literals(rule) or is_sugared(rule.antecedent),
    )
    def desugar_tuples(self, rule):
        aggregates = aggregates_in_tuples(rule.consequent, self.symbol_table)
        return self.walk(
            aggregate_apart(rule, aggregates) if aggregates
            else DesugarTuples(self.symbol_table).walk(rule)
        )

    @add_match(
        Implication(FunctionApplication, ...),
        lambda rule: any(
            is_computed(term, rule.antecedent)
            for arg in rule.consequent.args
            if isinstance(arg, AggregationApplication)
            for term in arg.args
        ) and not any(  # an aggregate inside it would read one value
            is_builtin_aggregation_functor(getattr(e, "functor", None))
            for arg in rule.consequent.args
            for _, e in expression_iterator(getattr(arg, "args", ()))
        ),
    )
    def name_aggregated_expression(self, rule):
        """P(x, sum(f(y))) ← φ ≡ P(x, sum(v)) ← φ, v == f(y)."""
        names = {}
        name = NameExpressions(names)
        head = rule.consequent
        return self.walk(rule.apply(
            head.functor(*(
                AggregationApplication(arg.functor, tuple(
                    name.walk(term) if is_computed(term, rule.antecedent)
                    else term for term in arg.args
                )) if isinstance(arg, AggregationApplication) else arg
                for arg in head.args
            )),
            Conjunction((
                *extract_conjuncts(rule.antecedent), *equalities(names)
            )),
        ))

    @add_match(RightImplication, is_sugared)
    def refuse_tuples_in_constraint(self, constraint):
        if not (holds_literals(constraint) or any(
            isinstance(arg, FunctionApplication)
            for atom in ExtractRelationalAtoms().walk(constraint)
            # a function, as `f(x + 1)`, computes its arguments
            if isinstance(atom.functor, Symbol)
            and not is_value(self.symbol_table.get(atom.functor))
            for arg in atom.args
        )):
            return super().add_logic_constraint(constraint)
        raise ForbiddenExpressionError(
            "A tuple holding variables, or an expression inside an atom, is "
            "not supported in a constraint: it is rewritten in rules and "
            "queries"
        )
