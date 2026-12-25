"""
Range restriction of Datalog rules.

A rule is *range restricted* (safe) when every variable of its body is
bound: it occurs in a positive atom, or it is defined by an equality
``x == expression`` whose expression only uses bound variables, or it is
an element of a bound set, ``contains(s, x)``. Functions, comparisons and
negated atoms only filter the values of bound variables. The named
relational algebra translation (:mod:`.translate_to_named_ra`) can only
evaluate range-restricted rules; this module finds the variables that
break the condition and builds an
:class:`~neurolang.exceptions.UnboundVariablesError` naming them.
"""

import inspect
from operator import contains, eq
from typing import AbstractSet, Tuple

from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NegativeFormulaNotSafeRangeException,
    NeuroLangException,
    SymbolNotFoundError,
    UnboundVariablesError,
    PredicateArityError,
    WrongArgumentsInPredicateError,
)
from nl_expr.expression_walker import (
    ExpressionWalker,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import Constant, FunctionApplication, Lambda, Symbol
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
    Union,
    UniversalPredicate,
)
from nl_expr.logic.expression_processing import extract_logic_free_variables
from nl_expr.logic.transformations import MoveNegationsToAtoms
from nl_expr.utils.various import TUPLE_BUILDERS

_ATOM, _DEFINITION, _FILTER = "atom", "definition", "filter"


def check_range_restriction(rule, symbol_table=None, query=False):
    """
    Raise an error if a variable of the body of *rule* can never be
    bound.

    The variables of the head of a rule can be bound by the queries using
    it: magic sets give ``x`` the value ``'a'`` in ``A(x, y) :- P(w, y),
    w != x`` for the query ``ans(y) :- A('a', y)``, and probabilistic
    solvers unfold rules into queries. They are taken as bound, as are
    the variables they define, e.g. ``sim`` in ``A(q, s) :- P(s),
    sim == f(q, s), sim > .5``, unless *rule* is a query. Rules with a fresh head
    functor are generated, by syntactic sugar or for queries, and are
    left to the translation to relational algebra, see
    :func:`unbound_variables_error`.

    Parameters
    ----------
    rule : Implication
        The rule.
    symbol_table : Mapping, optional
        Symbols of the program: functors that are callable constants in
        it are functions, other functors are predicates, and the symbols
        it defines are constants, not variables.
    query : bool
        Whether *rule* is a query.

    Raises
    ------
    UnboundVariablesError
        If a variable of the body is not bound.
    NegativeFormulaNotSafeRangeException
        If a variable of a negated literal is not bound.
    WrongArgumentsInPredicateError
        If a function of the body is applied to arguments its signature
        does not take.
    """
    symbol_table = {} if symbol_table is None else symbol_table
    for _, application in expression_iterator(rule.antecedent):
        if isinstance(application, FunctionApplication):
            _check_function_arguments(application, symbol_table)
    functor = rule.consequent.functor
    if functor.is_fresh and not query:
        return
    exempt = () if query else extract_logic_free_variables(rule.consequent)
    error = unbound_variables_error(
        rule.antecedent, symbol_table,
        rule=None if query else functor.name, query=query, exempt=exempt,
    )
    error = error or unsafe_negation_error(
        rule.antecedent, symbol_table, exempt
    )
    if error is not None:
        raise error


def unsafe_negation_error(body, symbol_table=None, exempt=()):
    """
    Return the error of a negated literal of *body* with a variable that
    the positive literals do not bind, or None if there is none; see
    :func:`unbound_variables_error` for the parameters.
    """
    symbol_table = {} if symbol_table is None else symbol_table
    literals = _classified_literals(body, symbol_table)
    bound = _bound_variables(literals, symbol_table, exempt)
    for literal, _ in literals:
        if isinstance(literal, Negation) and not (
            extract_logic_free_variables(literal) <= bound
        ):
            render = datalog_renderer()
            return NegativeFormulaNotSafeRangeException(render(literal))
    return None


def unbound_head_variables_error(rule, query=False):
    """
    Return the error naming the variables of the head of *rule* that do
    not occur in its body, as ``streamline`` in ``ans(streamline) :-
    uf(x, 'left')``, or None if there are none.

    Parameters
    ----------
    rule : Implication
        The rule, or the query if *query*.
    query : bool
        Whether *rule* is a query, for the message.

    Returns
    -------
    UnboundVariablesError or None
        The error, without occurrences, with the variables of the body as
        its example.
    """
    body = extract_logic_free_variables(rule.antecedent)
    unbound = [
        v for v in extract_logic_free_variables(rule.consequent)
        if v not in body
    ]
    if not unbound:
        return None
    render = datalog_renderer()
    functor = rule.consequent.functor
    return UnboundVariablesError(
        None if query or functor.is_fresh else functor.name,
        tuple(map(render, unbound)), (),
        ", ".join(map(render, body)) or None, query,
    )


def unbound_variables_error(
    body, symbol_table=None, rule=None, query=False, exempt=()
):
    """
    Return the error describing the unbound variables of *body*.

    Variables that only occur in negated formulas are not reported here
    but by :func:`check_range_restriction`, see
    :class:`~neurolang.exceptions.NegativeFormulaNotSafeRangeException`.

    Parameters
    ----------
    body : Expression
        The body of a rule.
    symbol_table : Mapping, optional
        See :func:`check_range_restriction`.
    rule : str, optional
        The name of the rule, for the message.
    query : bool
        Whether *body* is the body of a query, for the message.
    exempt : iterable of Symbol
        Variables that may be bound from outside *body*.

    Returns
    -------
    UnboundVariablesError or None
        None if all variables of *body* are bound.
    """
    symbol_table = {} if symbol_table is None else symbol_table
    literals = _classified_literals(body, symbol_table)
    bound = _bound_variables(literals, symbol_table, exempt)
    bound |= _negated_only_variables(literals)
    unbound = [
        v for v in extract_logic_free_variables(body) if v not in bound
    ]
    if not unbound:
        return None
    return _error(literals, unbound, rule, query)


def bound_variables(body, symbol_table):
    """The variables that *body* binds, see :func:`unbound_variables_error`."""
    literals = tuple(
        (literal, _classify(literal, symbol_table))
        for literal in _literals(body)
    )
    return _bound_variables(literals, symbol_table, ())


def binds_its_variables(body):
    """Whether *body* binds all its variables, see `bound_variables`."""
    return extract_logic_free_variables(body) <= bound_variables(body, {})


def _negated_only_variables(literals):
    """Return the variables only occurring in negated *literals*."""
    negated, other = set(), set()
    for literal, _ in literals:
        variables = extract_logic_free_variables(literal)
        (negated if isinstance(literal, Negation) else other).update(
            variables
        )
    return negated - other


def _error(literals, unbound, rule, query):
    """
    Return the error for the *unbound* variables of the classified
    *literals* of a body.
    """
    occurrences = [
        literal for literal, kind in literals
        if kind != _ATOM
        and not extract_logic_free_variables(literal).isdisjoint(unbound)
    ]
    atoms = [literal for literal, kind in literals if kind == _ATOM]
    example = _example(occurrences[:1], unbound, atoms)
    render = datalog_renderer()
    return UnboundVariablesError(
        rule, tuple(map(render, unbound)), tuple(map(render, occurrences)),
        None if example is None else render(example), query,
    )


def is_negated_disjunction(formula):
    """Whether *formula* negates a conjunction that does not bind its
    variables: it is computed as a disjunction, by De Morgan."""
    if not (
        isinstance(formula, Negation)
        and isinstance(formula.formula, Conjunction)
    ):
        return False
    return not binds_its_variables(formula.formula)


def _classified_literals(body, symbol_table):
    """The literals of *body*, each with its kind."""
    return tuple(
        (literal, _classify(literal, symbol_table))
        for literal in _literals(body)
    )


def _literals(formula):
    """Yield the literals of the conjunctions and existentials of *formula*."""
    if isinstance(formula, Conjunction):
        for subformula in formula.formulas:
            yield from _literals(subformula)
    elif isinstance(formula, ExistentialPredicate):
        yield from _literals(formula.body)
    elif is_negated_disjunction(formula) or (
        isinstance(formula, Negation) and isinstance(
            formula.formula, (Negation, Disjunction, UniversalPredicate)
        )
    ):
        yield from _literals(MoveNegationsToAtoms().walk(formula))
    else:
        yield formula


def _resolve(functor, symbol_table):
    """Return the value of *functor* in *symbol_table*, if any."""
    if isinstance(functor, Symbol):
        try:
            return symbol_table[functor]
        except KeyError:
            return None
    return functor


def resolve_function(functor, symbol_table):
    """
    Return the callable *functor* stands for, None for a predicate.
    """
    value = _resolve(functor, symbol_table)
    if isinstance(value, Lambda):
        return value
    if isinstance(value, Constant) and callable(value.value):
        return value.value
    return None


def check_predicate_arity(predicate, columns, used):
    """
    Raise `PredicateArityError` if the relation *predicate*, which has
    *columns* columns, is used with *used* arguments.

    A relation with no columns, which is empty or has none, is not checked.
    """
    if columns and columns != used:
        raise PredicateArityError(predicate, columns, used)


def predicate_arity(program, symbol):
    """
    Return the number of arguments *symbol* takes in *program*, or None.

    None stands for an unknown arity: a symbol that is not a relation of
    *program*, such as a function or a predicate not defined yet. The
    probability column of stored probabilistic facts and choices is not an
    argument of their atoms, so it is not counted.
    """
    try:
        arity = len(program.predicate_terms(symbol))
    except (NeuroLangException, AttributeError):
        return None
    probabilistic = (
        getattr(program, "pfact_pred_symbs", set())
        | getattr(program, "pchoice_pred_symbs", set())
    )
    if symbol in probabilistic and isinstance(
        program.symbol_table[symbol], Constant
    ):
        arity -= 1
    return arity or None


class CheckPredicateArities(ExpressionWalker):
    """
    Raise `PredicateArityError` for an atom whose arity is not its
    predicate's.

    The atoms of a query body or of a rule body are checked against the
    relations of *program*; rule heads and predicates of unknown arity
    (see `predicate_arity`) are not checked.
    """

    def __init__(self, program):
        self.program = program

    @add_match(Implication)
    def check_rule_body(self, rule):
        self.walk(rule.antecedent)
        return rule

    @add_match(FunctionApplication(Symbol, ...))
    def check_atom(self, atom):
        arity = predicate_arity(self.program, atom.functor)
        if arity is not None and arity != len(atom.args):
            raise PredicateArityError(
                atom.functor.name, arity, len(atom.args)
            )
        return atom


def _check_function_arguments(application, symbol_table):
    """
    Raise `WrongArgumentsInPredicateError` if *application* applies a
    Python function to arguments its signature does not take.
    """
    function = resolve_function(application.functor, symbol_table)
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return
    try:
        signature.bind(*application.args, **application.kwargs)
    except TypeError:
        functor = application.functor
        name = getattr(functor, "name", None) or next(
            (s.name for s, v in symbol_table.items() if v == functor),
            function.__name__,
        )
        doc = inspect.getdoc(function)
        purpose = f": {doc.splitlines()[0]}" if doc else ""
        raise WrongArgumentsInPredicateError(
            f"`{name}` is used with {len(application.args)} arguments but "
            f"is the function {name}{signature}{purpose}"
        ) from None


def check_functions(rules, symbol_table):
    """
    Raise an error if the body of one of the *rules* computes a value with
    what is not a function of *symbol_table*, as ``g`` in ``x == g(y)``:
    with a symbol it does not define or a constant, a `SymbolNotFoundError`.

    Unlike :func:`check_range_restriction`, it is for the rules to solve: a
    rule can be added before the functions it uses.
    """
    for rule in rules:
        for _, outer in expression_iterator(rule.antecedent):
            if not isinstance(outer, FunctionApplication):
                continue
            for value in outer.args:
                if (
                    isinstance(value, FunctionApplication)
                    and resolve_function(value.functor, symbol_table) is None
                ):
                    raise _not_a_function_error(value, symbol_table)


def _not_a_function_error(application, symbol_table):
    """The error of *application*, of what is not a function."""
    name = datalog_renderer()(application.functor)
    if application.functor in symbol_table:
        return ForbiddenExpressionError(
            f"Symbol {name} is not a function: a relation holds values, it "
            "cannot be called inside an expression. Join it in the body and "
            "use the variable of its value, e.g. score(x, v), (v > 2) "
            "instead of (score(x) > 2)"
        )
    return SymbolNotFoundError(
        f"Symbol {name} is not a function defined in the session, and "
        f"{datalog_renderer()(application)} uses it as one"
    )


def _classify(literal, symbol_table):
    """
    Return whether *literal* is an atom, a definition or a filter.

    Literals that are not function applications are taken as atoms, so
    that unknown constructs never make a rule unsafe.
    """
    if isinstance(literal, Negation):
        return _FILTER
    if not isinstance(literal, FunctionApplication):
        return _ATOM
    function = resolve_function(literal.functor, symbol_table)
    if function is None:
        return _ATOM
    if function in (eq, contains) and len(literal.args) == 2:
        return _DEFINITION
    return _FILTER


def _bound_variables(literals, symbol_table, exempt):
    """
    Return the variables bound by the classified *literals* and by
    *exempt*, and the symbols they use that are constants of
    *symbol_table*.
    """
    bound = set(exempt)
    for literal, kind in literals:
        variables = extract_logic_free_variables(literal)
        bound |= {
            v for v in variables if v in symbol_table
            # a variable can have the name of a function or a predicate
            and resolve_function(v, symbol_table) is None and not isinstance(
                symbol_table[v], (Union, Constant[AbstractSet[Tuple]])
            )
        }
        if kind == _ATOM:
            bound |= set(variables)
    definitions = [literal for literal, kind in literals if kind == _DEFINITION]
    return _close_under_definitions(bound, definitions, symbol_table)


def _close_under_definitions(bound, definitions, symbol_table):
    """
    Return *bound* with the variables the *definitions* bind, in any
    order: ``y == x + 1, x == 2 * z`` binds ``x`` then ``y`` from ``z``.
    """
    size = None
    while size != len(bound):
        size = len(bound)
        for definition in definitions:
            bound |= _defined_variables(definition, bound, symbol_table)
    return bound


def _defined_variables(definition, bound, symbol_table):
    """
    Return the variables the equality or ``contains`` *definition*
    binds once the variables in *bound* are bound.
    """
    left, right = definition.args
    if resolve_function(definition.functor, symbol_table) is contains:
        sides = ((left, right),)
    else:
        sides = ((right, left), (left, right))
    defined = set()
    for source, target in sides:
        if (
            isinstance(target, Symbol)
            and extract_logic_free_variables(source) <= bound
        ):
            defined |= set(extract_logic_free_variables(target))
    return defined


def _example(occurrences, unbound, atoms):
    """
    Return an atom that would bind the unbound variables of the first
    of *occurrences*, if any.

    The bound and unbound variables of the occurrence are paired in
    order, as in ``euclidean(i, j, k, i1, j1, k1)``, and the first atom
    over all the bound ones is copied with them replaced by their pair:
    ``voxel(i, j, k)`` gives ``voxel(i1, j1, k1)``.
    """
    replacement = _variable_pairs(occurrences, unbound)
    if not replacement:
        return None
    return next(
        (
            atom.functor(*(replacement.get(arg, arg) for arg in atom.args))
            for atom in atoms if _has_arguments(atom, replacement)
        ),
        None,
    )


def _variable_pairs(occurrences, unbound):
    """
    Return the bound variables of *occurrences* mapped in order to their
    *unbound* ones, empty if they are not as many.
    """
    variables = extract_logic_free_variables(Conjunction(occurrences))
    targets = [v for v in variables if v in unbound]
    sources = [v for v in variables if v not in unbound]
    if len(sources) != len(targets):
        return {}
    return dict(zip(sources, targets))


def _has_arguments(atom, variables):
    """Whether the atom *atom* has all *variables* as arguments."""
    return isinstance(atom, FunctionApplication) and all(
        v in atom.args for v in variables
    )


def datalog_renderer():
    """
    Return a function printing expressions as Datalog text, with the
    same names for the fresh variables of all of them.
    """
    # Imported here: the printer depends on the whole Datalog layer.
    from .pretty_printer import DatalogPrettyPrinter

    printer = DatalogPrettyPrinter()

    def render(expression):
        return printer.walk(_NameFunctions().walk(expression))

    return render


def _is_named_function(application):
    """Whether *application* applies a named Python function."""
    function = application.functor.value
    return (
        callable(function)
        and function not in TUPLE_BUILDERS
        and hasattr(function, "__name__")
        and getattr(function, "__module__", None) not in (
            "operator", "_operator"
        )
    )


class _NameFunctions(ExpressionWalker):
    """
    Replace the Python functions applied in an expression by their name,
    to print ``euclidean(i, j)`` as written rather than the constant.
    """

    @add_match(FunctionApplication(Constant, ...), _is_named_function)
    def named_function(self, application):
        return Symbol(application.functor.value.__name__)(
            *self.walk(application.args)
        )
