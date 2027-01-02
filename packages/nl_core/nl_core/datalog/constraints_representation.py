"""
Compiler for the intermediate representation of a Datalog program.
The :class:`DatalogProgram` class processes the
intermediate representation of a program and extracts
the extensional, intentional, and builtin
sets and has support for constraints.
"""

from typing import Iterable, Tuple

from .expression_processing import extract_logic_atoms, iter_implications
from .basic_representation import (
    DatalogProgramMixin, check_head_is_a_predicate,
)
from nl_expr.expression_walker import (
    ExpressionWalker,
    PatternWalker,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    TRUE, Conjunction, Implication, LogicOperator, Negation, Union,
)

class RightImplication(LogicOperator):
    """
    This class defines implications to the right. They are used to define
    constraints in datalog programs. The functionality is the same as
    that of an implication, but with body and head inverted in position.
    """

    def __init__(self, antecedent, consequent):
        self.antecedent = antecedent
        self.consequent = consequent
        self._symbols = consequent._symbols | antecedent._symbols

    def __repr__(self):
        return "RightImplication{{{} \u2192 {}}}".format(
            repr(self.antecedent), repr(self.consequent)
        )


class DatalogConstraintsMixin(PatternWalker):
    """
    The constraints of a program, its existential rules, its disjointness
    axioms and the predicates of its open-world ontologies are in
    its symbol table, under ``__constraints__``, ``__existential_rules__``,
    ``__disjointness__`` and ``__open_world_predicates__``: they
    follow its scopes, as its rules and facts do.
    """

    protected_keywords = {
        "__constraints__", "__existential_rules__",
        "__disjointness__", "__open_world_predicates__",
    }

    @add_match(RightImplication)
    def add_logic_constraint(self, expression):
        check_head_is_a_predicate(
            expression.consequent, expression.consequent, self.symbol_table
        )
        expression = RightImplication(*self.resolve_session_symbols(
            TRUE, Conjunction((expression.antecedent, expression.consequent))
        ).formulas)
        sym_constraints = Symbol("__constraints__")
        if (
            isinstance(expression, RightImplication)
            and sym_constraints in self.symbol_table
        ):
            constrains = self.symbol_table[sym_constraints]
            constrains = Union((constrains.formulas + (expression,)))
            self.symbol_table[sym_constraints] = constrains
        elif isinstance(expression, RightImplication):
            self.symbol_table[sym_constraints] = Union((expression,))

        return expression

    def constraints(self):
        '''Function that returns the constraints contained
        in the Datalog program.

        Returns
        -------
        Union of formulas containing all constraints loaded into the program.
        '''
        sym_constraints = Symbol("__constraints__")
        return self.symbol_table.get(sym_constraints, Union(()))

    def predicate_terms(self, predicate):
        """The terms of the head of the first constraint of a predicate that
        no rule and no fact defines."""
        if predicate not in self.symbol_table:
            for constraint in self.constraints().formulas:
                if constraint.consequent.functor == predicate:
                    return constraint.consequent.args
        return super().predicate_terms(predicate)

    def add_constraints(self, categorized_constraints):
        '''Add constraints, organised by the functor of their consequent,
        to those of the program.

        Parameters
        ----------
        categorized_constraints : dict
            Dictionary of constraints where each key is
            the functor of the consequent of the rules
            and the values are lists of constraints with
            each rule associated to the corresponding functor.
        '''
        known = set(self.constraints().formulas)
        added = tuple(
            c for formulas in categorized_constraints.values()
            for c in formulas if c not in known
        )
        self.symbol_table[Symbol("__constraints__")] = Union(
            self.constraints().formulas + added
        )

    @property
    def categorized_constraints(self):
        '''The constraints of the program in a dictionary, where the key
        is the functor of the consequent of each of them, useful for
        XRewriter optimizations.'''
        constraints = self.symbol_table.get(Symbol("__constraints__"))
        cached = self.__dict__.get("_categorized_constraints")
        if cached is None or cached[0] is not constraints:
            categorized = {}
            for sigma in getattr(constraints, "formulas", ()):
                categorized.setdefault(
                    sigma.consequent.functor.name, set()
                ).add(sigma)
            cached = self._categorized_constraints = (
                constraints, categorized
            )
        return cached[1]

    def get_constraints(self):
        '''Returns the constraints in a dictionary, where the key is the functor
        of the consequent of each of the rules.

        Returns
        -------
        Dictionary containing all constraints loaded in the datalog program,
        indexed according to the functor of the rule consequent.
        '''
        return self.categorized_constraints

    @property
    def existential_rules(self):
        """The existential rules of the program, by entity."""
        rules = self.symbol_table.get(Symbol("__existential_rules__"))
        return {} if rules is None else dict(rules.value)

    def add_existential_rules(self, rules):
        """Add existential rules, by entity, to those of the program."""
        merged = {
            entity: tuple(entity_rules)
            for entity, entity_rules in self.existential_rules.items()
        }
        for entity, entity_rules in rules.items():
            merged[entity] = merged.get(entity, ()) + tuple(entity_rules)
        self.symbol_table[Symbol("__existential_rules__")] = Constant[Tuple](
            tuple(merged.items()), auto_infer_type=False, verify_type=False
        )

    @property
    def disjointness(self):
        """The disjointness axioms of the program, those of the disjoint
        classes and properties of its ontologies: the pairs ``(arity,
        (p, q))`` of names of predicates with ``p(x) ∧ q(x) → ⊥``."""
        return self.symbol_table.get(
            Symbol("__disjointness__"), Constant(frozenset())
        ).value

    def add_disjointness(self, axioms):
        """Add disjointness axioms to those of the program."""
        self.symbol_table[Symbol("__disjointness__")] = Constant(
            self.disjointness | frozenset(axioms),
            auto_infer_type=False, verify_type=False,
        )

    @property
    def open_world_predicates(self):
        """The predicates of the open-world ontologies of the program, with
        their arities: a negation of one of them holds of what the disjointness
        axioms entail (see ``rewrite_open_world_negations``)."""
        return dict(self.symbol_table.get(
            Symbol("__open_world_predicates__"), Constant(frozenset())
        ).value)

    def add_open_world_predicates(self, arities):
        """Add the predicates of an open-world ontology, a mapping to their
        arities, to those of the program."""
        self.symbol_table[Symbol("__open_world_predicates__")] = Constant(
            frozenset({**self.open_world_predicates, **arities}.items()),
            auto_infer_type=False, verify_type=False,
        )


def get_list_of_intensional_rules(program):
    """
    Return the list of the rules of the intensional database of ``program``.

    The constraints of ``program``, its right implications, are left out.

    Parameters
    ----------
    program : DatalogProgram
        Program from which we want to obtain the list of intensional rules.

    Returns
    -------
    list
        list of intensional rules
    """
    return [
        rule
        for exp in program.intensional_database().values()
        for rule in iter_implications(exp)
        if not isinstance(rule, RightImplication)
    ]


def open_world_negations(formula, open_world):
    """The negations in ``formula`` of a formula with a predicate of
    ``open_world``, those of the open-world ontologies of a program."""
    return [
        negation for _, negation in expression_iterator(formula)
        if isinstance(negation, Negation) and any(
            atom.functor in open_world
            for atom in extract_logic_atoms(negation.formula)
        )
    ]


def reachable_code(query, datalog):
    """Produces the code reachable by a query

    Parameters
    ----------
    query : Implication
        Rule to figure out the reachable program from
    datalog : DatalogProgram
        datalog instance containing the EDB and IDB.

    Returns
    -------
    ExpressionBlock
        Code needed to solve the query.
    """
    if not isinstance(query, Iterable):
        query = [query]

    reachable_code = []
    idb = datalog.intensional_database()
    # the constraints of a predicate are in the program's, whether or not
    # its symbol-table entry, replaced by its facts, still has them
    constraints = getattr(datalog, "categorized_constraints", {})
    to_reach = [q.consequent.functor for q in query]
    reached = set()
    seen_rules = set()
    while to_reach:
        p = to_reach.pop()
        reached.add(p)
        for rule in (
            *iter_implications(idb.get(p)),
            *constraints.get(p, ()),
        ):
            if rule in seen_rules:
                continue
            seen_rules.add(rule)
            # A constraint is not code to solve, but the predicates of
            # its antecedent are: their rules give the values it applies to.
            if not isinstance(rule, RightImplication):
                reachable_code.append(rule)
            for predicate in extract_logic_atoms(rule.antecedent):
                if predicate.functor not in reached:
                    to_reach.append(predicate.functor)

    return Union(reachable_code[::-1])

class DatalogConstraintsProgram(
    DatalogConstraintsMixin,
    DatalogProgramMixin,
    ExpressionWalker
):
    pass