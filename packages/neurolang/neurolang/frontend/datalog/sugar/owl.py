"""
The sugar of the ontologies: each rewriting is a mixin, and `OWLSugarMixin`
has them all. `OntologyNamesMixin` reads the IRI of a class or property, and
its name with the prefix of the files, as its name in the program.
`ResolveTypes` gives the classes that a formula names, as in
``rdf:type(x, k), rdfs:label(k, 'dean')``: their atoms, ``Dean(x)``, are the
ones that the constraints of the ontologies apply to.
"""
from functools import lru_cache
from operator import ne

from rdflib import OWL, RDFS

from nl_core.datalog.aggregation import computes_a_value
from nl_core.datalog.constraints_representation import RightImplication
from nl_core.datalog.expression_processing import (
    EQ,
    conjunct_if_needed,
    session_values,
)
from nl_core.datalog.horn_clauses import convert_to_srnf, is_safe_range
from nl_core.datalog.magic_sets import (
    order_rules_definitions_first,
    random_predicate_symbols,
)
from nl_core.datalog.range_restriction import binds_its_variables
from nl_core.datalog.wrapped_collections import OnDemandRelationalAlgebraSet
from nl_core.probabilistic.expressions import PROB, Condition, EventStatistic
from nl_expr.expression_walker import (
    ExpressionWalker,
    PatternWalker,
    ReplaceExpressionWalker,
    ReplaceSymbolWalker,
    SymbolTableGuard,
    SymbolTablePatternWalker,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import (
    Constant,
    FunctionApplication,
    Query,
    Symbol,
)
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    Implication,
    LogicOperator,
    Union,
)
from nl_expr.logic.expression_processing import (
    extract_conjuncts,
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import ReplaceFreeSymbolWalker

NE = Constant(ne)


# In the symbol table: what the ontologies loaded, by scope.
LOADED_ONTOLOGIES = Symbol("__loaded_ontologies__")


def types_relation(type_predicate, rows):
    """The symbol of the relation that the engine makes of *rows* of the
    ontologies for the types, of a private name: no listing shows it."""
    return Symbol(f"_{type_predicate}@{rows}")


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

    The disjuncts are *rules* of their own, by their disjunction. A class
    that no l names stays a variable, of the types stated and the classes
    above them, *all_types* (rdfs9 of the RDF 1.1 Semantics).
    """

    def __init__(
        self, type_predicate, all_types, class_names, symbol_table, values_of,
        probabilistic=frozenset(),
    ):
        self.type_predicate = type_predicate
        self.all_types = all_types
        self.class_names = class_names
        self.symbol_table = symbol_table
        self.probabilistic = probabilistic
        self.rules = {}
        # the cases of a class ask again for those of the next one
        self.values_of = lru_cache(maxsize=None)(values_of)

    @add_match(Implication(FunctionApplication, ...))
    def rule(self, rule):
        """A head states a type, it does not read it; a constant of the
        session in it is there by ``c == value``, but the ``y`` of
        ``count(y)``, but not that of ``PROB(y)``, is a variable."""
        head = rule.consequent
        aggregated = {
            name for arg in head.args for _, term in expression_iterator(arg)
            if isinstance(term, FunctionApplication)
            and isinstance(term.functor, Symbol) and term.functor != PROB
            and not computes_a_value(term.functor, self.symbol_table)
            for name in term.args[:1]
        }
        values = {
            name: value for name, value in session_values(
                Conjunction((head, rule.antecedent)), self.symbol_table
            ).items() if name not in aggregated
        }
        valued = ReplaceFreeSymbolWalker(values).walk(rule.antecedent)
        body = self.walk(valued)
        if body is valued:
            return rule
        named = tuple(
            EQ(c, value) for c, value in values.items() if c in head._symbols
        )
        if named and isinstance(body, Condition):
            body = body.apply(body.conditioned, Conjunction(
                (*extract_conjuncts(body.conditioning), *named)
            ))
        elif named:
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
        if atom.functor != self.type_predicate:
            return atom
        if isinstance(k, Symbol):
            # a conjunct beside it would have named k
            return self.all_types(x, k)
        if not isinstance(k, Constant) or k.value not in self.class_names:
            return atom
        return Symbol(self.class_names[k.value])(x)

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        # a statistic is a conjunct of its rule, not one of a case
        formulas = tuple(
            f for f in conjunction.formulas
            if not isinstance(f, EventStatistic)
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
                    of_k = tuple(
                        f for f in formulas
                        if k in extract_logic_free_variables(f)
                    )
                    cases = naming and self.cases(k, of_k, naming)
                    if cases:
                        others = (
                            f for f in conjunction.formulas if f not in of_k
                        )
                        return self.walk(Conjunction((*cases, *others)))
        return self.process_expression(conjunction)

    def naming(self, k, formulas):
        """l(k), none if it does not bind k: a type stated, as type('a', k),
        names the class only if nothing else does, and a probabilistic atom,
        which has no values, never. In l(k, v) ∧ (v = 'a' ∨ v = 'b'), v is
        known."""
        values = tuple(
            f for f in formulas
            if k not in f._symbols
            and len(extract_logic_free_variables(f)) == 1 and all(
                getattr(equality, "functor", None) == EQ
                for equality in getattr(f, "formulas", (f,))
            )
        )
        known = extract_logic_free_variables(Conjunction(values))
        alone = tuple(
            f for f in formulas
            if extract_logic_free_variables(f) - known == {k}
            and not f._symbols & self.probabilistic
        )
        naming = tuple(
            f for f in alone if self.type_predicate not in f._symbols
        ) or alone
        naming = naming and (*naming, *(
            f for f in values if extract_logic_free_variables(f)
            & extract_logic_free_variables(Conjunction(naming))
        ))
        return naming if binds_its_variables(Conjunction(naming)) else ()

    def cases(self, k, formulas, naming):
        """The conjuncts for the values of k in *naming* that are classes,
        of one or those of several as rules; none if no value is one."""
        values = self.values_of(k, self.walk(conjunct_if_needed(naming)))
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
            return self.as_rules(k, tuple(map(Conjunction, cases))),
        return cases[0] if cases else ()

    def as_rules(self, k, cases):
        """φ_1 ∨ ... ∨ φ_n as c(x), for rules c(x) ← φ_i: the many classes
        of a label are not one formula to translate. Not with a class other
        than *k* in them, which a conjunct beside them may name."""
        disjunction = self.walk(Disjunction(cases))
        classes = {
            atom.args[-1] for atom in extract_logic_atoms(disjunction)
            if atom.functor == self.type_predicate
        } & extract_logic_free_variables(disjunction)
        if classes - {k} or not all(
            binds_its_variables(f) and is_safe_range(convert_to_srnf(f))
            for f in disjunction.formulas
        ):
            return disjunction
        # the two counts of PROB[COUNT(...) // COUNT(...)] are of one event
        if disjunction not in self.rules:
            case = Symbol.fresh()(*extract_logic_free_variables(disjunction))
            self.rules[disjunction] = tuple(
                Implication(case, f) for f in disjunction.formulas
            )
        return self.rules[disjunction][0].consequent


class LabelsOfClasses(ExpressionWalker):
    """Replace *label* by *labels* in the atoms of a ``k`` that an atom
    ``rdf:type(x, k)`` beside them has; the ``k`` of an exists is another."""

    def __init__(self, type_predicate, label, labels):
        self.type_predicate = type_predicate
        self.label = label
        self.labels = labels

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        formulas = self.beside(conjunction.formulas)
        return self.process_expression(
            conjunction if formulas == conjunction.formulas
            else conjunction.apply(formulas)
        )

    @add_match(Condition)
    def condition(self, condition):
        parts = self.beside(condition.unapply())
        return self.process_expression(
            condition if parts == condition.unapply()
            else condition.apply(*parts)
        )

    def beside(self, formulas):
        # by another name, the free variables are not those of an exists
        free = extract_logic_free_variables(Conjunction(formulas))
        names = {v: v.fresh() for v in free}
        formulas = ReplaceFreeSymbolWalker(names).walk(formulas)
        atoms = extract_logic_atoms(Conjunction(formulas))
        classes = {
            atom.args[1] for atom in atoms
            if atom.functor == self.type_predicate
            and atom.args[1]._symbols <= set(names.values())
        }
        formulas = ReplaceExpressionWalker({
            atom: self.labels(*atom.args) for atom in atoms
            if atom.functor == self.label and atom.args[0] in classes
        }).walk(formulas)
        return ReplaceSymbolWalker(
            {fresh: v for v, fresh in names.items()}
        ).walk(formulas)


class OntologyTerms(ReplaceSymbolWalker):
    """Replace the names of predicates, and the prefixed name of the class
    of an ``rdf:type`` atom by its IRI."""

    def __init__(self, names, loaded):
        super().__init__(names)
        self.type_predicate = loaded.type_predicate
        self.iris = loaded.term_iris

    @add_match(FunctionApplication(Symbol, (..., Constant[str])))
    def type_of_class(self, atom):
        x, c = atom.args
        iri = self.iris.get(c.value, c.value)
        if atom.functor != self.type_predicate or iri == c.value:
            return self.process_expression(atom)
        return atom.apply(atom.functor, (x, Constant[str](iri)))


def with_ontology_names(expression, symbol_table):
    """*expression* with the predicates of the ontologies."""
    loaded = symbol_table.get(LOADED_ONTOLOGIES)
    if loaded is None:
        return expression
    names = loaded.value.term_names
    replacements = {
        symbol.name: Symbol(names[symbol.name])
        for symbol in expression._symbols if symbol not in symbol_table
        and names.get(symbol.name, symbol.name) != symbol.name
    }
    if not replacements and (
        loaded.value.type_predicate not in expression._symbols
    ):
        return expression
    return OntologyTerms(replacements, loaded.value).walk(expression)


@SymbolTableGuard
def has_other_ontology_names(expression, symbol_table):
    """Whether *expression* names a predicate or class of the ontologies by
    its IRI or prefixed name."""
    return with_ontology_names(expression, symbol_table) is not expression


class OntologyNamesMixin(SymbolTablePatternWalker):
    """<http://ex.org/Dean>(x) ≡ ex:Dean(x) ≡ C(x), C the predicate that the
    ontologies give to Dean, for the names that are not in the program, and
    rdf:type(x, 'ex:Dean') ≡ rdf:type(x, <http://ex.org/Dean>)."""

    @add_match(LogicOperator, has_other_ontology_names)
    def ontology_names(self, expression):
        return self.walk(with_ontology_names(expression, self.symbol_table))


class ResolveTypesMixin(PatternWalker):
    """`ResolveTypes` on the rules and constraints added to a program, with
    the ontologies of its symbol table and *values_of*, which the frontend
    that solves the program gives."""

    def walk(self, expression):
        if (
            isinstance(expression, LogicOperator)
            and has_other_ontology_names(expression, self.symbol_table)
        ):  # renamed first
            return super().walk(expression)
        # not a pattern: a guard does not see the symbol table
        if isinstance(expression, Union) and self.reads_types(expression):
            # as those of a module: the rules of what names a class first
            expression = Union(order_rules_definitions_first(
                expression.formulas, last=self.reads_types
            ))
        if not isinstance(expression, (Implication, RightImplication)):
            return super().walk(expression)
        *cases, rule = self.with_classes(expression)
        for case in cases:
            self.walk(case)
        walked = super().walk(rule)
        if LOADED_ONTOLOGIES in self.symbol_table:
            self.add_class_labels(rule)
        return walked

    def reads_types(self, expression):
        """Whether *expression* has the ``rdf:type`` of the ontologies."""
        loaded = self.symbol_table.get(LOADED_ONTOLOGIES)
        return loaded is not None and (
            loaded.value.type_predicate in expression._symbols
        )

    def with_classes(self, rule):
        """The rules of the cases of *rule*, and *rule*, as `ResolveTypes`
        gives them."""
        if not self.reads_types(rule.antecedent):
            return (rule,)
        loaded = self.symbol_table[LOADED_ONTOLOGIES]
        type_predicate = Symbol(loaded.value.type_predicate)
        all_types = types_relation(type_predicate.name, "all")
        head = getattr(rule.consequent, "functor", None)
        if head == all_types:
            return (rule,)
        if all_types not in self.symbol_table:
            self.define_all_types(type_predicate, all_types)
        class_names = loaded.value.class_names
        if head == type_predicate:
            # only those with instances that a constraint gives, which a
            # rule of rdf:type cannot read
            class_names = {
                iri: name for iri, name in class_names.items()
                if name in self.categorized_constraints
                or iri == str(OWL.Thing)
            }
        resolver = ResolveTypes(
            type_predicate, all_types, class_names, self.symbol_table,
            self.values_of, random_predicate_symbols(self),
        )
        rule = resolver.walk(self.with_class_labels(rule))
        return (*resolver.rules.values(), rule)

    def with_class_labels(self, rule):
        """*rule* with the labels of the classes that its types read: loaded
        without individuals, ``rdfs:label`` has those of the instances. The
        labels that a rule or a relation gives add to them."""
        label, labels = self.label_predicates()
        if (
            label.name not in self.categorized_constraints
            or label not in rule._symbols
        ):
            return rule
        if labels not in self.symbol_table:
            self.define_class_labels(label, labels)
        return LabelsOfClasses(
            self.symbol_table[LOADED_ONTOLOGIES].value.type_predicate,
            label, labels
        ).walk(rule)

    def label_predicates(self):
        """``rdfs:label``, and the relation of the labels of the classes,
        defined the first time that a rule reads them."""
        loaded = self.symbol_table[LOADED_ONTOLOGIES].value
        return Symbol(
            loaded.iri_names.get(str(RDFS.label))
        ), types_relation(loaded.type_predicate, "labelled")

    def define_class_labels(self, label, labels):
        """Those of the files, and those of the rules or the relation of
        *label*: a live one, which would be asked for all, is left out."""
        types = self.symbol_table[LOADED_ONTOLOGIES].value.type_predicate
        k, v, rows = Symbol.fresh(), Symbol.fresh(), Symbol.fresh()
        self.walk(Implication(
            labels(k, v), types_relation(types, "labels")(k, v)
        ))
        stated = self.symbol_table[label]
        if not isinstance(stated, Constant):
            for rule in stated.formulas:
                self.add_class_labels(rule)
        elif not isinstance(stated.value, OnDemandRelationalAlgebraSet):
            self.symbol_table[rows] = stated
            self.walk(Implication(labels(k, v), rows(k, v)))

    def add_class_labels(self, rule):
        """The rule of the labels of the classes for one of ``rdfs:label``."""
        label, labels = self.label_predicates()
        if (
            isinstance(rule, Implication) and labels in self.symbol_table
            and getattr(rule.consequent, "functor", None) == label
        ):
            self.walk(ReplaceSymbolWalker({label: labels}).walk(rule))

    def define_all_types(self, types, all_types):
        """The types of an individual and the named classes above them, the
        first time that a rule reads them."""
        x, j, k = Symbol.fresh(), Symbol.fresh(), Symbol.fresh()
        above = types_relation(types.name, "above")
        self.walk(Union((
            Implication(all_types(x, k), types(x, k)),
            Implication(all_types(x, k), Conjunction(
                (types(x, j), above(j, k))
            )),
        )))


class OWLSugarMixin(OntologyNamesMixin, ResolveTypesMixin):
    """The rewritings of this module, for the mixins of a solver."""
