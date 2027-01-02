import numbers
import typing

from ...datalog import DatalogProgram
from ...datalog.basic_representation import (
    UnionOfConjunctiveQueries,
    check_head_is_a_predicate,
)
from ...datalog.negation import DatalogProgramNegationMixin
from ...datalog.range_restriction import check_range_restriction
from nl_expr.exceptions import (
    ForbiddenDisjunctionError,
    ForbiddenExpressionError,
)
from nl_expr.expression_pattern_matching import add_match
from nl_expr.expression_walker import ExpressionWalker, PatternWalker
from nl_expr.expressions import Constant, Symbol, Unknown
from nl_expr.logic import TRUE, Conjunction, Implication, Union
from nl_expr.type_system import is_leq_informative
from ..exceptions import (
    ForbiddenConditionalQueryNoProb,
    MalformedProbabilisticTupleError,
    UnsupportedProbabilisticQueryError,
)
from ..expression_processing import (
    add_to_union,
    build_probabilistic_fact_set,
    check_probabilistic_choice_set_probabilities_sum_to_one,
    check_probabilities,
    get_within_language_prob_query_prob_term,
    group_probabilistic_facts_by_pred_symb,
    is_probabilistic_choice_fact,
    is_probabilistic_fact,
    is_within_language_prob_query,
    probabilistic_fact_tuples,
    union_contains_probabilistic_choice_facts,
    union_contains_probabilistic_facts,
)
from ..expressions import Condition, ProbabilisticFact, ProbabilisticChoice, ProbabilisticPredicate


class CPLogicMixin(PatternWalker):
    """
    Datalog extended with probabilistic facts semantics from ProbLog.

    It adds a probabilistic database which is a set of probabilistic facts.

    Probabilistic facts are stored in the symbol table of the program such that
    the key in the symbol table is the symbol of the predicate of the
    probabilsitic fact and the value is the probabilistic fact itself.
    """

    pfact_pred_symb_set_symb = Symbol("__pfact_pred_symb_set_symb__")
    pchoice_pred_symb_set_symb = Symbol("__pchoice_pred_symb_set_symb__")
    protected_keywords = {"PROB"}

    @property
    def predicate_symbols(self):
        return (
            set(self.intensional_database())
            | set(self.extensional_database())
            | set(self.pfact_pred_symbs)
            | set(self.pchoice_pred_symbs)
        )

    @property
    def probabilistic_predicate_symbols(self):
        return (
            self.pfact_pred_symbs
            | self.pchoice_pred_symbs
            | set(self.within_language_prob_queries())
        )

    @property
    def pfact_pred_symbs(self):
        return self._get_pred_symbs(self.pfact_pred_symb_set_symb)

    @property
    def pchoice_pred_symbs(self):
        return self._get_pred_symbs(self.pchoice_pred_symb_set_symb)

    def within_language_prob_queries(self):
        return {
            pred_symb: union.formulas[0]
            for pred_symb, union in self.intensional_database().items()
            if not isinstance(union, Constant)
            and is_within_language_prob_query(union.formulas[0])
            # the others are the constraints read from an ontology
            and not any(isinstance(f, Implication) for f in union.formulas[1:])
        }

    def probabilistic_facts(self):
        """Return probabilistic facts of the symbol table."""
        return {
            k: self.symbol_table[k]
            for k in self.pfact_pred_symbs
        }

    def probabilistic_choices(self):
        """Return probabilistic choices of the symbol table."""
        return {
            k: self.symbol_table[k]
            for k in self.pchoice_pred_symbs
        }

    def _get_pred_symbs(self, set_symb):
        constant = self.symbol_table.get(set_symb)
        return set() if constant is None else constant.value

    def forget_removed_predicates(self):
        """Take the predicates that are no longer in the symbol table out of
        those of probabilistic facts and choices."""
        for names in (
            self.pfact_pred_symb_set_symb, self.pchoice_pred_symb_set_symb
        ):
            known = self._get_pred_symbs(names)
            kept = {symbol for symbol in known if symbol in self.symbol_table}
            if kept != known:
                self.symbol_table[names] = Constant[typing.AbstractSet](kept)

    def not_relations(self):
        return (
            super().not_relations()
            | self.pfact_pred_symbs
            | self.pchoice_pred_symbs
        )

    def add_probabilistic_facts_from_tuples(
        self, symbol, iterable, check=True
    ):
        """
        Add probabilistic facts from tuples whose first element
        contains the probability label attached to that tuple.

        Examples
        --------
        The following

        >>> P = Symbol('P')
        >>> tuples = {(0.9, 'a'), (0.8, 'b')}
        >>> program.add_probabilistic_facts_from_tuples(P, tuples)

        adds the probabilistic facts

            P(a) : 0.9  <-  T
            P(b) : 0.8  <-  T

        to the program. Their probabilities are checked, which reads them
        all, unless `check` is false: they were already.

        """
        type_, iterable = self.infer_iterable_type(iterable)
        if self._has_no_tuples(iterable, type_):
            # a relation without rows, no longer one with probabilities
            for names in (
                self.pfact_pred_symb_set_symb, self.pchoice_pred_symb_set_symb
            ):
                if symbol in self._get_pred_symbs(names):
                    self.symbol_table[names] = Constant[typing.AbstractSet](
                        self._get_pred_symbs(names) - {symbol}
                    )
            rows = self.new_set(iterable)
            return self.add_extensional_predicate_from_tuples(
                symbol, rows.projection(*range(1, rows.arity))
            )
        self._check_iterable_prob_type(type_)
        constant = Constant[typing.AbstractSet[type_]](
            self.new_set(iterable), auto_infer_type=False, verify_type=False
        )
        if check:
            check_probabilities(symbol, constant.value)
        self._register_prob_pred_symb_set_symb(
            symbol, self.pfact_pred_symb_set_symb
        )
        symbol = symbol.cast(constant.type)
        self.symbol_table[symbol] = constant

    def add_probabilistic_choice_from_tuples(
        self, symbol, iterable, check=True
    ):
        """
        Add a probabilistic choice from a predicate symbol and a set of
        tuples where the first element is the probability label
        attached to a head predicate and the other elements are the
        constant terms of the head predicate.

        Examples
        --------
        The following

        >>> P = Symbol('P')
        >>> tuples = {(0.2, 'a'), (0.8, 'b')}
        >>> program.add_probabilistic_choice_from_tuples(P, tuples)

        adds the probabilistic choice

            P(a) : 0.2  v  P(b) : 0.8  <-  T

        to the program. `check` is that of
        `add_probabilistic_facts_from_tuples`.

        """
        type_, iterable = self.infer_iterable_type(iterable)
        if symbol in self.symbol_table:
            raise ForbiddenDisjunctionError(
                "Cannot define multiple probabilistic choices with the same "
                f"predicate symbol. Predicate symbol was: {symbol}"
            )
        # The set of a query-based choice whose rule's body is empty, or
        # was not computed since the query does not use the choice, is
        # empty and untyped: it chooses nothing, as an empty set of
        # probabilistic facts.
        if self._has_no_tuples(iterable, type_):
            return self.add_probabilistic_facts_from_tuples(symbol, iterable)
        self._check_iterable_prob_type(type_)
        ra_set = Constant[typing.AbstractSet[type_]](
            self.new_set(iterable), auto_infer_type=False, verify_type=False
        )
        if check:
            check_probabilities(symbol, ra_set.value)
        check_probabilistic_choice_set_probabilities_sum_to_one(ra_set)
        self._register_prob_pred_symb_set_symb(
            symbol, self.pchoice_pred_symb_set_symb
        )
        self.symbol_table[symbol.cast(typing.AbstractSet[ra_set.value.row_type])] = ra_set

    @staticmethod
    def _has_no_tuples(iterable, type_):
        """Whether an iterable of tuples of type *type_* is empty. The length
        of a set drops its duplicates, once for the set and its copies."""
        return type_ is Unknown or (
            hasattr(iterable, "__len__") and len(iterable) == 0
        )

    @staticmethod
    def _check_iterable_prob_type(iterable_type):
        if not (
            issubclass(iterable_type.__origin__, typing.Tuple)
            and is_leq_informative(iterable_type.__args__[0], numbers.Real)
            and iterable_type.__args__[0] is not bool
        ):
            raise MalformedProbabilisticTupleError(
                "Expected tuples to have a probability as their first element"
            )

    @staticmethod
    def _checked_fact_set(pred_symb, pfacts):
        constant = build_probabilistic_fact_set(pred_symb, pfacts)
        # probabilities can be symbols, not evaluated yet
        if is_leq_informative(
            constant.value.row_type.__args__[0], numbers.Real
        ):
            check_probabilities(pred_symb, constant.value)
        return constant

    @add_match(Union, union_contains_probabilistic_facts)
    def union_with_probabilistic_facts(self, code):
        pfacts, other_expressions = group_probabilistic_facts_by_pred_symb(
            code
        )
        # all are checked before the first is written
        written = {
            pred_symb: self._facts_written(pred_symb) for pred_symb in pfacts
        }
        for pred_symb, pfacts in pfacts.items():
            pfacts = self._with_probability_values(pfacts)
            if len(pfacts) > 1:
                constant = self._checked_fact_set(
                    pred_symb, written[pred_symb] + pfacts
                )
                self._register_prob_pred_symb_set_symb(
                    pred_symb, self.pfact_pred_symb_set_symb
                )
                self.symbol_table[pred_symb] = constant
            else:
                self.walk(pfacts[0])
        self.walk(Union(other_expressions))

    @add_match(Union, union_contains_probabilistic_choice_facts)
    def union_with_probabilistic_choice_facts(self, code):
        """The choice facts of a predicate are the alternatives of one
        choice, ``0.3 ^ P(a). 0.7 ^ P(b).``, as the tuples of
        ``add_probabilistic_choice_from_tuples``."""
        choices, other_expressions = group_probabilistic_facts_by_pred_symb(
            code, is_probabilistic_choice_fact
        )
        for pred_symb, facts in choices.items():
            head = facts[0].consequent.body
            check_head_is_a_predicate(head, head, self.symbol_table)
            self.add_probabilistic_choice_from_tuples(
                pred_symb,
                probabilistic_fact_tuples(self._with_probability_values(facts))
            )
        self.walk(Union(other_expressions))

    def _with_probability_values(self, facts):
        """The *facts*, ``w::P(a)``, with the values of the session symbols
        in their probabilities."""
        return [
            fact.apply(
                fact.consequent.apply(
                    self.walk(fact.consequent.probability),
                    fact.consequent.body,
                ),
                fact.antecedent,
            )
            for fact in facts
        ]

    def _register_prob_pred_symb_set_symb(self, pred_symb, set_symb):
        if set_symb.name not in self.protected_keywords:
            self.protected_keywords.add(set_symb.name)
        if set_symb not in self.symbol_table:
            self.symbol_table[set_symb] = Constant[typing.AbstractSet](set())
        self.symbol_table[set_symb] = Constant[typing.AbstractSet](
            self.symbol_table[set_symb].value | {pred_symb}
        )

    def _facts_written(self, pred_symb):
        """The probabilistic facts that programs gave *pred_symb*, one each;
        refuses a predicate that has a relation."""
        defined = self.symbol_table.get(pred_symb)
        if isinstance(defined, Constant[typing.AbstractSet]):
            raise ForbiddenDisjunctionError(
                "Probabilistic facts cannot be defined both from sets and "
                f"from rules: {pred_symb.name} has a relation already. To "
                "give its facts again, forget it first, with .drop "
                f"{pred_symb.name} in the REPL, or use another name; in "
                "Python, facts given within `with nl.scope:` are forgotten "
                "at its end"
            )
        return [
            fact for fact in getattr(defined, "formulas", ())
            if is_probabilistic_fact(fact)
        ]

    @add_match(Implication(ProbabilisticFact, TRUE))
    def probabilistic_fact(self, expression):
        head = expression.consequent.body
        check_head_is_a_predicate(head, head, self.symbol_table)
        pred_symb = head.functor
        facts = [
            fact for fact in self._facts_written(pred_symb)
            if fact.consequent.body == head
        ]
        self._checked_fact_set(pred_symb, facts + [expression])
        self._register_prob_pred_symb_set_symb(
            pred_symb, self.pfact_pred_symb_set_symb
        )
        if pred_symb not in self.symbol_table:
            self.symbol_table[pred_symb] = Union(tuple())
        self.symbol_table[pred_symb] = add_to_union(
            self.symbol_table[pred_symb], [expression]
        )
        return expression

    @add_match(Implication(ProbabilisticChoice, ...))
    def query_based_probabilistic_choice(self, implication):
        """
        Construct probabilistic choices from deterministic queries.

        This extends the syntax with rules such as

            Or_x P(x) : f(x) :- Q(x)

        where x is a set of variables, f(x) is an arithmetic expression
        yielding a probability between [0, 1] that may use built-ins, and where
        Q(x) is a conjunction of predicates. The sum of f(x) for all x must be
        lower than 1.

        Only deterministic antecedents are allowed. Declarativity makes it
        impossible to enforce that at declaration time. Thus, if a query-based
        probabilistic fact has a dependency on a probabilistic predicate, this
        will be discovered at query-resolution time, after the program has been
        fully declared.

        """
        head = implication.consequent.body
        check_head_is_a_predicate(head, head, self.symbol_table)
        pred_symb = head.functor.cast(UnionOfConjunctiveQueries)
        self._register_prob_pred_symb_set_symb(
            pred_symb, self.pchoice_pred_symb_set_symb
        )
        if pred_symb in self.symbol_table:
            raise ForbiddenDisjunctionError(
                "Probabilistic choice {} already defined".format(pred_symb)
            )
        self.symbol_table[pred_symb] = Union((implication,))
        return implication

    @add_match(Implication(ProbabilisticFact, ...))
    def query_based_probabilistic_fact(self, implication):
        """
        Construct probabilistic facts from deterministic queries.

        This extends the syntax with rules such as

            P(x) : f(x) :- Q(x)

        where x is a set of variables, f(x) is an arithmetic expression
        yielding a probability between [0, 1] that may use built-ins, and where
        Q(x) is a conjunction of predicates.

        Only deterministic antecedents are allowed. Declarativity makes it
        impossible to enforce that at declaration time. Thus, if a query-based
        probabilistic fact has a dependency on a probabilistic predicate, this
        will be discovered at query-resolution time, after the program has been
        fully declared.

        """
        head = implication.consequent.body
        check_head_is_a_predicate(head, head, self.symbol_table)
        pred_symb = head.functor.cast(UnionOfConjunctiveQueries)
        self._register_prob_pred_symb_set_symb(
            pred_symb, self.pfact_pred_symb_set_symb
        )
        if pred_symb in self.symbol_table:
            raise ForbiddenDisjunctionError(
                "Probabilistic predicate {} already defined".format(pred_symb)
            )
        self.symbol_table[pred_symb] = Union((implication,))
        return implication

    @add_match(Implication(ProbabilisticPredicate, ...))
    def query_based_probabilistic_predicate(self, implication):
        """
            Left for backward compatibility. Should be referred to the
            ProbabilisticFact case

        """
        return self.query_based_probabilistic_fact(implication)

    @add_match(Implication(..., Condition), is_within_language_prob_query)
    def within_language_marg_query(self, implication):
        self._validate_within_language_marg_query(implication)
        self._check_event_range_restriction(
            implication, *implication.antecedent.unapply()
        )
        check_head_is_a_predicate(
            implication.consequent, implication.consequent, self.symbol_table
        )
        pred_symb = implication.consequent.functor.cast(
            UnionOfConjunctiveQueries
        )
        if pred_symb in self.symbol_table:
            raise ForbiddenDisjunctionError(
                "Disjunctive within-language probabilistic queries "
                "are not allowed"
            )
        self.symbol_table[pred_symb] = Union((implication,))
        return implication

    @add_match(Implication(..., Condition))
    def marg_implication(self, implication):
        raise ForbiddenConditionalQueryNoProb(
            "Conditional queries which don't have PROB in "
            "the head (within-language probabilistic) "
            "are forbidden"
        )

    @add_match(Implication, is_within_language_prob_query)
    def within_language_succ_query(self, implication):
        # the session symbols holding constants, as in statement_intensional
        implication = Implication(
            implication.consequent,
            self.resolve_session_symbols(
                implication.consequent, implication.antecedent
            ),
        )
        self._validate_within_language_succ_query(implication)
        self._check_event_range_restriction(
            implication, implication.antecedent
        )
        check_head_is_a_predicate(
            implication.consequent, implication.consequent, self.symbol_table
        )
        pred_symb = implication.consequent.functor.cast(
            UnionOfConjunctiveQueries
        )
        # Check only the *local* scope for duplicates so that scoped re-walks
        # (e.g. push_scope() around a query) do not falsely report a
        # disjunction when the rule was already stored in an enclosing scope.
        local_table = getattr(self.symbol_table, '_symbols', self.symbol_table)
        if pred_symb in local_table:
            # If the existing entry is a Union, append to it (SRNF conversion
            # creates multiple Horn clauses for a single rule).
            # Skip exact duplicates that arise from ExpressionBlock re-walking
            # in build_conjunction_from_expression_block.
            existing = local_table[pred_symb]
            if isinstance(existing, Union):
                if implication in existing.formulas:
                    return implication
                raise ForbiddenDisjunctionError(
                    "Disjunctive within-language probabilistic queries "
                    "are not allowed"
                )
            raise ForbiddenDisjunctionError(
                "Disjunctive within-language probabilistic queries "
                "are not allowed"
            )
        self.symbol_table[pred_symb] = Union((implication,))
        return implication

    def _is_in_idb(self, expression, rules):
        self._check_no_probability(rules)
        super()._is_in_idb(expression, rules)

    def _new_intensional_internal_representation(self, consequent):
        rules = super()._new_intensional_internal_representation(consequent)
        self._check_no_probability(rules)
        return rules

    @staticmethod
    def _check_no_probability(rules):
        """Refuse a rule beside one with PROB in its head, as that one is
        beside a rule (see `within_language_succ_query`)."""
        if any(map(is_within_language_prob_query, rules)):
            name = rules[0].consequent.functor.name
            raise ForbiddenDisjunctionError(
                f"{name} has a rule with PROB in its head, which can only be "
                f"its one rule. Write `{name}(x, p) :- PROB[...] = p` in its "
                "place, which others can be beside"
            )

    def _check_event_range_restriction(self, implication, *event):
        # the head is PROB(...): that of the rule can be a generated one,
        # which is not checked
        prob_term = get_within_language_prob_query_prob_term(implication)
        check_range_restriction(
            Implication(prob_term, Conjunction(event)), self.symbol_table
        )

    @staticmethod
    def _validate_within_language_succ_query(implication):
        csqt_vars = set(
            arg
            for arg in implication.consequent.args
            if isinstance(arg, Symbol)
        )
        prob_term = get_within_language_prob_query_prob_term(implication)
        if not all(isinstance(arg, Symbol) for arg in prob_term.args):
            bad_vars = (
                repr(arg)
                for arg in prob_term.args
                if not isinstance(arg, Symbol)
            )
            raise ForbiddenExpressionError(
                "All terms in PROB(...) should be variables. "
                "Found these terms: {}".format(", ".join(bad_vars))
            )
        prob_vars = set(prob_term.args)
        if csqt_vars != prob_vars:
            raise ForbiddenExpressionError(
                "Variables of the set-based query and variables in the "
                "PROB(...) term should be the same variables"
            )

    @staticmethod
    def _validate_within_language_marg_query(implication):
        csqt_vars = set(
            arg
            for arg in implication.consequent.args
            if isinstance(arg, Symbol)
        )
        prob_term = get_within_language_prob_query_prob_term(implication)
        if not all(isinstance(arg, Symbol) for arg in prob_term.args):
            bad_vars = (
                repr(arg)
                for arg in prob_term.args
                if not isinstance(arg, Symbol)
            )
            raise ForbiddenExpressionError(
                "All terms in PROB(...) should be variables. "
                "Found these terms: {}".format(", ".join(bad_vars))
            )
        prob_vars = set(prob_term.args)
        if csqt_vars != prob_vars:
            raise ForbiddenExpressionError(
                "Variables of the set-based query and variables in the "
                "PROB(...) term should be the same variables"
            )


class CPLogicProgram(
    CPLogicMixin, DatalogProgramNegationMixin,
    DatalogProgram, ExpressionWalker
):
    pass
