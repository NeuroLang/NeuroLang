"""
Translation from First Order Logic to Horn clauses.

This module defines the HornClause expression class and algorithms to translate
First Order Logic expressions to a union of Horn clauses.  Between the
algorithms here are implemented a translation from FOL sentences to an
equivalent expression in safe range normal form, how to obtain the set of range
restricted variables of an expression, how to check if the expression is safe
range and, if so, how to translate the expression to a union of horn clauses.
Furthermore the resulting horn clauses can be translated to a datalog
expression block to use in a solver. The theory behind this is mostly taken
from the chapter 4 of [1]_.

.. [1] Abiteboul, Hull, and Vianu, Foundations of Databases: The Logical Level.
"""
import operator
from functools import reduce
from typing import Callable

from ..probabilistic.expressions import PROB
from .expression_processing import is_finite_set
from .expressions import Fact, is_literal
from .negation import is_conjunctive_negation
from .range_restriction import (
    datalog_renderer,
    resolve_function,
    unbound_variables_error,
)
from nl_expr.exceptions import NeuroLangException
from nl_expr.expression_walker import (
    ChainedWalker,
    PatternWalker,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import ExpressionBlock
from nl_expr.type_system import Unknown, is_leq_informative
from nl_expr.logic import (
    FALSE,
    TRUE,
    Conjunction,
    Constant,
    Disjunction,
    ExistentialPredicate,
    FunctionApplication,
    Implication,
    LogicOperator,
    Negation,
    Quantifier,
    Symbol,
    Union,
)
from nl_expr.logic.expression_processing import (
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import (
    DesambiguateQuantifiedVariables,
    EliminateImplications,
    FreshenVariablesWhenQuantified,
    LogicExpressionWalker,
    MoveNegationsToAtoms,
    PushExistentialsDown,
    RemoveUniversalPredicates,
    SimplifyTruthValuesMixin,
    WalkLogicProgramAggregatingSets,
)


class NeuroLangTranslateToHornClauseException(NeuroLangException):
    pass


class HornClause(LogicOperator):
    """
    Expression of the form `P(X) \u2190 (Q(X) \u22C0 ... \u22C0 S(X))`
    """

    def __init__(self, head, body):
        self._validate(head, body)
        self.head = head
        self.body = body
        self._symbols = head._symbols | body._symbols

    def _validate(self, head, body):
        if not self._is_valid_as_head(head):
            raise NeuroLangException(
                f"Head must be a literal or FALSE, {head} given"
            )

        if not self._is_valid_as_body(body):
            raise NeuroLangException(
                f"Body must be a Conjunction of literals, a single"
                " literal or TRUE, {body} given"
            )

    def _is_valid_as_head(self, exp):
        return exp == FALSE or self._is_literal(exp)

    def _is_valid_as_body(self, exp):
        return (
            exp == TRUE
            or self._is_literal(exp)
            or (
                isinstance(exp, Conjunction)
                and all(self._is_literal(l) for l in exp.formulas)
            )
        )

    def _is_literal(self, exp):
        return (
            isinstance(exp, FunctionApplication)
            or isinstance(exp, Symbol)
            or isinstance(exp, Constant)
            or (
                isinstance(exp, Negation)
                and (
                    isinstance(exp.formula, FunctionApplication)
                    or isinstance(exp.formula, Symbol)
                    or isinstance(exp.formula, Constant)
                )
            )
        )

    def __repr__(self):
        r = "HornClause{"
        if self.head is not None:
            r += repr(self.head)
            if self.body is not None:
                r += " :- "
        else:
            r += "?- "

        if self.body != TRUE:
            r += repr(self.body)
        r += ".}"
        return r


class HornFact(HornClause):
    """
    Expression of the form `P(X) \u2190 TRUE`
    """

    def __init__(self, head):
        if head == FALSE:
            raise NeuroLangException("A HornFact can not have FALSE as head.")
        super().__init__(head, TRUE)

    def __repr__(self):
        r = "HornFact{"
        if self.head is not None:
            r += repr(self.head)
        r += ".}"
        return r


class MoveNegationsToAtomsOrExistentialQuantifiers(MoveNegationsToAtoms):
    @add_match(Negation(ExistentialPredicate(..., ...)))
    def negated_existential(self, negation):
        quantifier = negation.formula
        h = quantifier.head
        b = self.walk(quantifier.body)
        exp = Negation(ExistentialPredicate(h, b))
        if b != quantifier.body:
            exp = self.walk(exp)
        return exp


class SimplifyTruthValues(SimplifyTruthValuesMixin, LogicExpressionWalker):
    """The truth values ⊤ and ⊥ of a formula simplified away."""


def convert_to_srnf(e):
    """
    Convert an expression to safe range normal form.

    Safe range normal form is an equivalent expression
    but where the there are no implications or universal
    quantifiers and also the negations are only applied
    over atoms or existential quantifiers.
    """
    w = ChainedWalker(
        SimplifyTruthValues,
        DesambiguateQuantifiedVariables,
        EliminateImplications,
        PushExistentialsDown,
        RemoveUniversalPredicates,
        MoveNegationsToAtomsOrExistentialQuantifiers,
    )
    return w.walk(e)


def is_safe_range(expression):
    """
    Return true if an expression is safe range.

    This function receives an expression in safe range
    normal form and returns true if all its free variables
    are range restricted.
    """
    try:
        return extract_logic_free_variables(
            expression
        ) == range_restricted_variables(expression)
    except NeuroLangException:
        return False


def range_restricted_variables(e, symbol_table=None):
    return RangeRestrictedVariables(symbol_table).walk(e)


class RangeRestrictedVariables(WalkLogicProgramAggregatingSets):
    """
    The set of variables which are range restricted in a expression.

    The range restricted variables are defined recursively as follows:
    - For atoms: The variables occurring in the arguments.
    - For negation: The empty set.
    - For existential predicates: The restricted variables of the body without
      the head.
    - For conjunction: The union of the restricted variables of the involved
      expressions.
    - For disjunction: The intersection of the restricted variables of the
      involved expressions.

    Also, if an existentially quantified variable is not restricted in the body
    of its predicate then the expression does not have a restricted range. This
    also counts for existentials inside negations.

    With a *symbol_table*, its functions, and comparisons, restrict none.
    """

    def __init__(self, symbol_table=None):
        self.symbol_table = symbol_table

    @add_match(FunctionApplication)
    def function(self, exp):
        if self.symbol_table is not None:
            return set(_restricted_variables((exp,), self.symbol_table))
        return set([a for a in extract_logic_free_variables(exp) if isinstance(a, Symbol)])

    @add_match(Negation)
    def negation(self, exp):
        self.walk(exp.formula)
        return set()

    @add_match(Disjunction)
    def disjunction(self, exp):
        return set.intersection(*self.walk(exp.formulas))

    @add_match(Conjunction)
    def conjunction(self, exp):
        return set.union(*self.walk(exp.formulas))

    @add_match(ExistentialPredicate)
    def existential(self, exp):
        r = self.walk(exp.body)
        if exp.head in r or self.symbol_table is not None:
            return r - {exp.head}
        # This better could be a return value
        raise NeuroLangException(
            "Some quantified variable is not range restricted"
        )


def convert_srnf_to_horn_clauses(head, expression, symbol_table=None):
    """
    Converts a safe range query into an union of horn clauses.

    Given a query represented by an _answer_ head and a range restricted
    expression in safe range normal form, returns an union of horn clauses in
    which the result set given to head is equivalent. Also, it is required that
    all the variables appear free in the body.

    The algorithm is implemented using a stack of queries to process, which
    starts with the query given as parameter. In each iteration, a query is
    processed and the result is a Horn clause with a remainder of auxiliary
    queries which appear in the clause. The clause is then added to the result
    and the remainder queries are added to the stack.

    The cases where auxiliary queries are needed are the negation over an
    existential predicate and the disjunction. For the disjunction an auxiliary
    query is introduced for each formula in the disjunction, but all with the
    same head. For a negated existential another query is added because
    negation can only be applied over atoms.

    Care must be taken to ensure that the auxiliary queries are also range
    restricted. To do so, a set of the positive atoms which appear in the
    parent expressions is added alongside each query in the stack. Those
    atoms are precisely the ones that restrict the range of the variables. If
    is the case that a query is not range restricted then some of those atoms
    are added to the body of the query to ensure the range restriction. This
    restricts the result set of the auxiliary queries but does not alter the
    equivalence for the overall query because the range of those variables was
    already restricted in some of its parents. The functions of
    *symbol_table* filter variables, they do not restrict them.
    """

    symbol_table = {} if symbol_table is None else symbol_table
    if not is_safe_range(expression):
        raise NeuroLangTranslateToHornClauseException(
            "Expression is not safe range: {}. Each variable must occur "
            "in a positive atom; in a disjunction, in a positive atom of "
            "every disjunct".format(datalog_renderer()(expression))
        )
    if not extract_logic_free_variables(head) <= range_restricted_variables(expression):
        raise NeuroLangTranslateToHornClauseException(
            "Variables in head ({}) must be present in body ({})".format(
                *map(datalog_renderer(), (head, expression))
            )
        )

    stack = [(head, expression, set(), ())]
    processed = []
    # The heads of the auxiliary queries do not restrict the variables of
    # their subqueries: an auxiliary query would then depend on itself,
    # through the negation of a subquery.
    auxiliary_heads = set()
    converter = ConvertSRNFToHornClause()

    while stack:
        head, exp, restrictive_atoms, bound = stack.pop()
        body, remainder = converter.walk(exp)
        body = _restrict_variables(
            head, body, restrictive_atoms, symbol_table
        )
        # a disjunction beside this one that restricts all its variables
        # reads no other: it can restrict those that no atom does
        missing = extract_logic_free_variables(
            head
        ) - _restricted_variables(body, symbol_table)
        body = tuple(
            atom for atom in bound
            if not missing.isdisjoint(extract_logic_free_variables(atom))
        ) + body
        auxiliary_heads |= {r[0].functor for r in remainder}
        restrictive_atoms = restrictive_atoms | {
            atom for atom in _restrictive_atoms(body, symbol_table)
            if atom.functor not in auxiliary_heads
        }
        bound = tuple(
            atom for atom in body if atom in dict(remainder) and all(
                range_restricted_variables(
                    exp, symbol_table
                ).issuperset(atom.args)
                for new_head, exp in remainder if new_head == atom
            )
        )
        remainder = [r + (restrictive_atoms, bound) for r in remainder]
        processed.append(_to_horn_clause(head, body))
        stack += remainder

    return Union(tuple(reversed(processed)))


def _to_horn_clause(head, body):
    if len(body) == 0:
        r = HornFact(head)
    elif len(body) == 1:
        r = HornClause(head, body[0])
    else:
        r = HornClause(head, Conjunction(body))
    return r


def _restrict_variables(head, body, restrictive_atoms, symbol_table):
    # A variable no atom restricts is left to the queries of head,
    # which bind it, as magic sets do, or fail in the chase.
    restrictable = _restricted_variables(restrictive_atoms, symbol_table)
    variables = extract_logic_free_variables(head) & restrictable
    while not variables <= _restricted_variables(body, symbol_table):
        uv = variables - _restricted_variables(body, symbol_table)
        new_atoms = _choose_restriction_atoms(uv, restrictive_atoms, head)
        body = new_atoms + body
        # a definition, as `x == f(y)`, needs other variables
        variables |= extract_logic_free_variables(new_atoms[0]) & restrictable
    return body


def _choose_restriction_atoms(unrestricted_variables, available_atoms, head):
    x = list(unrestricted_variables)[0]
    valid_choices = [
        (a, (extract_logic_free_variables(a) - extract_logic_free_variables(head)))
        for a in available_atoms
        if x in _atom_variables(a) and a != head
    ]
    if not valid_choices:
        raise NeuroLangTranslateToHornClauseException(
            f"No valid restriction atoms found for unrestricted variables: {unrestricted_variables}"
        )
    valid_choices = sorted(
        valid_choices, key=lambda t: (t[0].functor == operator.eq, len(t[1]))
    )
    a, _variables_not_in_head = valid_choices[0]
    return (a,)


def _restricted_variables(body, symbol_table):
    r = set()
    for a in _restrictive_atoms(body, symbol_table):
        r |= _atom_variables(a)
    return r


def _restrictive_atoms(atoms, symbol_table):
    return set(a for a in atoms if _is_restriction(a, symbol_table))


def _is_restriction(atom, symbol_table):
    if isinstance(atom, FunctionApplication):
        if (
            isinstance(atom.functor, Symbol)
            and resolve_function(atom.functor, symbol_table) is not None
        ):
            return False
        if is_leq_informative(atom.functor.type, Unknown):
            return True
        elif atom.functor == operator.eq:
            return isinstance(atom.args[0], Symbol) or any(
                isinstance(a, Constant) for a in atom.args
            )
        return not is_leq_informative(atom.functor.type, Callable)
    return False


def _atom_variables(atom):
    """The variables *atom* restricts: of `x == f(y)` and `r(x, f(y))`, only
    `x`; of `r(x, (y, z))`, a pattern, the three."""
    if atom.functor == operator.eq and isinstance(atom.args[0], Symbol):
        atom = atom.args[0]
    elif isinstance(atom.functor, Symbol):
        return set().union(*map(_bound_by_argument, atom.args))
    return extract_logic_free_variables(atom)


def _bound_by_argument(term):
    """The variables an argument of an atom binds: an expression, none."""
    if isinstance(term, Symbol):
        return {term}
    if is_literal(term):
        return set().union(*map(_bound_by_argument, term.args))
    return set()


class ConvertSRNFToHornClause(PatternWalker):
    """
    Converts a expression in safe range normal form into the atoms of a horn
    clause and a list of auxiliary queries remaining to be processed.

    Equal finite sets of values, as `x = 'a' ∨ x = 'b'` and
    `y = 'a' ∨ y = 'b'`, have the same auxiliary predicate.

    See `convert_srnf_to_horn_clauses`.
    """

    def __init__(self):
        self.finite_sets = {}

    @add_match(Conjunction)
    def conjunction(self, exp):
        bodies, remainders = zip(*map(self.walk, exp.formulas))
        return (
            tuple(
                sorted(reduce(operator.add, bodies), key=self._negation_order)
            ),
            reduce(operator.add, remainders),
        )

    def _negation_order(self, exp):
        return 1 if isinstance(exp, Negation) else 0

    @add_match(Disjunction, is_finite_set)
    def finite_set(self, exp):
        constants = frozenset(
            arg for formula in exp.formulas for arg in formula.args
            if isinstance(arg, Constant)
        )
        if constants in self.finite_sets:
            predicate = self.finite_sets[constants]
            return (predicate(*extract_logic_free_variables(exp)),), []
        (head,), remainder = self.disjunction(exp)
        self.finite_sets[constants] = head.functor
        return (head,), remainder

    @add_match(Disjunction)
    def disjunction(self, exp):
        nh = self._new_head_for(exp)
        return (nh,), [(nh, f) for f in exp.formulas]

    @add_match(ExistentialPredicate)
    def existential(self, exp):
        return self.walk(exp.body)

    @add_match(Negation(FunctionApplication))
    def negated_atom(self, exp):
        return (exp,), []

    @add_match(Negation(ExistentialPredicate))
    def negated_existential(self, exp):
        nh = self._new_head_for(exp.formula)
        return (Negation(nh),), [(nh, exp.formula)]

    @add_match(FunctionApplication)
    def atom(self, exp):
        return (exp,), []

    @add_match(...)
    def unknown(self, exp):
        raise NeuroLangTranslateToHornClauseException(
            "Expression not in safe range normal form: {}".format(exp)
        )

    def _new_head_for(self, exp):
        fv = extract_logic_free_variables(exp)
        S = Symbol.fresh()
        return S(*tuple(fv))


def translate_horn_clauses_to_datalog(horn_clauses):
    """
    Straightforward translation from Horn clauses a datalog expression block.
    """
    return TranslateHornClausesToDatalog().walk(horn_clauses)


class TranslateHornClausesToDatalog(LogicExpressionWalker):
    @add_match(Union)
    def union(self, exp):
        return ExpressionBlock(self.walk(exp.formulas))

    @add_match(Quantifier)
    def quantifier(self, exp):
        return self.walk(exp.body)

    @add_match(HornFact)
    def horn_fact(self, exp):
        return Fact(exp.head)

    @add_match(HornClause)
    def horn_rule(self, exp):
        return Implication(exp.head, self.walk(exp.body))


def fol_query_to_datalog_program(head, exp, symbol_table=None):
    """
    Returns a datalog program for a given query in first order logic.

    Given a query represented by an _answer_ head and an expression in first
    order logic, converts the expression to safe range normal form and then, if
    the query is safe range, returns an ExpressionBlock with the equivalent
    program in datalog. Throw a NeuroLangTranslateToHornClauseException
    otherwise. The functions of *symbol_table* do not restrict variables.
    """
    # an empty scope has the symbols of the enclosing ones
    symbol_table = {} if symbol_table is None else symbol_table
    # a quantified variable is not the session symbol of its name
    exp = FreshenVariablesWhenQuantified(set(symbol_table)).walk(exp)
    # P(x) ← φ(x, y) ≡ P(x) ← ∃y φ(x, y): written, the quantifier is pushed
    # into the disjuncts, and y need be bound only in those that have it.
    # An aggregate reads a value once per y, so there y is not quantified.
    local_variables = set()
    if not any(
        isinstance(arg, FunctionApplication) and arg.functor != PROB
        for arg in head.args
    ):
        local_variables = (
            extract_logic_free_variables(exp)
            - extract_logic_free_variables(head)
        )
        for variable in local_variables:
            exp = ExistentialPredicate(variable, exp)
    exp = convert_to_srnf(exp)
    _check_local_variables(exp, local_variables, symbol_table)
    horn_clauses = convert_srnf_to_horn_clauses(head, exp, symbol_table)
    program = translate_horn_clauses_to_datalog(horn_clauses)
    return program


def _check_local_variables(expression, local_variables, symbol_table):
    """
    Raise an error for a variable of *local_variables* that the disjunct it
    was quantified in does not bind, as `v` in `r(w) ∨ y > v`. In a
    disjunction without free variables, a variable that not all disjuncts
    have, as `y` in `r(w) ∨ y = 'a'`, is bound only by a predicate.
    """
    for _, node in expression_iterator(expression):
        if isinstance(node, ExistentialPredicate):
            if node.head in local_variables and unbound_variables_error(
                node.body, symbol_table,
                exempt=extract_logic_free_variables(node.body) - {node.head},
            ) is not None:
                _refuse_local_variable(node.head)
        elif (
            isinstance(node, Disjunction)
            and not extract_logic_free_variables(node)
        ):
            quantified = {getattr(f, "head", None) for f in node.formulas}
            for disjunct in node.formulas:
                if (
                    isinstance(disjunct, ExistentialPredicate)
                    and disjunct.head in local_variables
                    and len(quantified) > 1
                    and all(
                        resolve_function(atom.functor, symbol_table)
                        is not None
                        for atom in extract_logic_atoms(disjunct)
                    )
                ):
                    _refuse_local_variable(disjunct.head)


def _refuse_local_variable(variable):
    raise NeuroLangTranslateToHornClauseException(
        f"Expression is not safe range: the variable {variable.name} of a "
        "disjunct must occur in a positive atom of that disjunct"
    )


class Fol2DatalogTranslationException(NeuroLangException):
    pass


class Fol2DatalogMixin(PatternWalker):
    @add_match(
        Implication, lambda imp: not is_conjunctive_negation(imp.antecedent)
    )
    def translate_implication(self, imp):
        try:
            program = fol_query_to_datalog_program(
                imp.consequent, imp.antecedent, self.symbol_table
            )
        except NeuroLangException as e:
            raise Fol2DatalogTranslationException(str(e)) from e
        return self.walk(program)
