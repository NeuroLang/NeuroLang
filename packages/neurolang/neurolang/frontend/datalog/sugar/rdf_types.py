"""
The classes that a formula names, as in ``rdf:type(x, k), rdfs:label(k,
'dean')``: their atoms, ``Dean(x)``, are the ones that the constraints of the
ontologies apply to.
"""
from functools import lru_cache
from operator import ne

from nl_core.datalog.constraints_representation import RightImplication
from nl_core.datalog.expression_processing import (
    EQ,
    conjunct_if_needed,
    session_values,
    with_values_in_head,
)
from nl_core.datalog.range_restriction import binds_its_variables
from nl_core.probabilistic.expressions import EventStatistic
from nl_expr.expression_walker import ExpressionWalker, add_match
from nl_expr.expressions import (
    Constant,
    FunctionApplication,
    Query,
    Symbol,
)
from nl_expr.logic import Conjunction, Disjunction, Implication
from nl_expr.logic.expression_processing import (
    extract_conjuncts,
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import ReplaceFreeSymbolWalker

NE = Constant(ne)


class ResolveTypes(ExpressionWalker):
    """
    Rewrite the atoms ``type(x, k)`` of a program whose class ``k`` is known
    as those of the class, ``C(x)``. With *type_predicate* the predicate of
    the types and *class_names* that of each class, by its IRI:

    - type(x, C) ≡ C(x);
    - φ(k) ∧ l(k) ≡ ∨_C (k = C ∧ φ(C) ∧ l(C)) ∨ (φ(k) ∧ l(k) ∧ ∧_C k ≠ C),
      for type(x, k) in φ, where l are the conjuncts with no other variable
      than k and C the classes among the *values_of* k in l, the last
      disjunct only if there are other values.

    A class that no l names stays a variable, of the types stated.
    """

    def __init__(self, type_predicate, class_names, symbol_table, values_of):
        self.type_predicate = type_predicate
        self.class_names = class_names
        self.symbol_table = symbol_table
        # the cases of a class ask again for those of the next one
        self.values_of = lru_cache(maxsize=None)(values_of)

    @add_match(Implication(FunctionApplication, ...))
    def rule(self, rule):
        """A head states a type, it does not read it; a constant of the
        session in it is there by ``c == value``."""
        head, valued = rule.consequent, with_values_in_head(
            rule, self.symbol_table
        )
        body = self.walk(valued.antecedent)
        if body is valued.antecedent:
            return rule
        named = tuple(
            EQ(arg, value) for arg, value
            in zip(head.args, valued.consequent.args)
            if isinstance(arg, Symbol) and isinstance(value, Constant)
        )
        if named:
            body = Conjunction((*extract_conjuncts(body), *named))
        return rule.apply(head, body)

    @add_match(Query)
    def query(self, query):
        return query.apply(*self.rule(Implication(*query.unapply())).unapply())

    @add_match(Implication)
    def probabilistic_rule(self, rule):
        return rule.apply(rule.consequent, self.body(rule.antecedent))

    @add_match(RightImplication)
    def constraint(self, constraint):
        return constraint.apply(
            self.body(constraint.antecedent), constraint.consequent
        )

    def body(self, body):
        """*body* with the values of the session's constants."""
        values = session_values(body, self.symbol_table)
        return self.walk(ReplaceFreeSymbolWalker(values).walk(body))

    @add_match(FunctionApplication(Symbol, (..., ...)))
    def atom(self, atom):
        x, k = atom.args
        if (
            atom.functor != self.type_predicate
            or not isinstance(k, Constant)
            or k.value not in self.class_names
        ):
            return atom
        return Symbol(self.class_names[k.value])(x)

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        # a statistic is a conjunct of its rule, not one of a case
        statistics = tuple(
            f for f in conjunction.formulas if isinstance(f, EventStatistic)
        )
        formulas = tuple(
            f for f in conjunction.formulas if f not in statistics
        )
        for formula in formulas:
            # an exists binds another variable of the same name
            free = extract_logic_free_variables(formula)
            for atom in extract_logic_atoms(formula):
                k = atom.args[-1] if atom.args else None
                if atom.functor != self.type_predicate or k not in free:
                    continue
                naming = self.naming(k, formulas)
                if atom not in naming:
                    cases = naming and self.cases(k, formulas, naming)
                    if cases:
                        return self.walk(Conjunction((*cases, *statistics)))
        return self.process_expression(conjunction)

    def naming(self, k, formulas):
        """l(k), none if it does not bind k: a type stated, as type('a', k),
        names the class only if nothing else does."""
        alone = tuple(
            f for f in formulas if extract_logic_free_variables(f) == {k}
        )
        naming = tuple(
            f for f in alone if self.type_predicate not in f._symbols
        ) or alone
        return naming if binds_its_variables(Conjunction(naming)) else ()

    def cases(self, k, formulas, naming):
        """The conjuncts for the values of k in *naming* that are classes,
        of one or the disjunction of several; none if no value is one."""
        values = self.values_of(k, conjunct_if_needed(naming))
        classes = [Constant[str](iri) for iri in sorted(
            values & self.class_names.keys()
        )]
        cases = [
            (EQ(k, c), *ReplaceFreeSymbolWalker({k: c}).walk(formulas))
            for c in classes
        ]
        if 0 < len(classes) < len(values):
            cases.append((*formulas, *(NE(k, c) for c in classes)))
        if len(cases) > 1:
            return Disjunction(tuple(map(Conjunction, cases))),
        return cases[0] if cases else ()


def cases_as_rules(rule):
    """h(x) ← φ_1 ∨ ... ∨ φ_n ≡ c(x) ← φ_i, h(x) ← c(x): the n classes of a
    label are not one formula to translate."""
    head, body = rule.unapply()
    disjunction, *others = extract_conjuncts(body)
    if (
        others or not isinstance(disjunction, Disjunction)
        or not all(isinstance(term, Symbol) for term in head.args)
    ):
        return (rule,)
    case = Symbol.fresh()(*head.args)
    return (*(Implication(case, f) for f in disjunction.formulas),
            rule.apply(head, case))
