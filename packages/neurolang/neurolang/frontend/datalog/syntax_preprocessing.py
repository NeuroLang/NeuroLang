from nl_core.datalog.expression_processing import extract_logic_free_variables
from nl_core.datalog.negation import is_conjunctive_negation
from nl_expr.expression_walker import (
    ExpressionWalker, PatternWalker, add_match,
)
from nl_expr.exceptions import ForbiddenExpressionError
from nl_expr.expressions import (
    ExpressionBlock, FunctionApplication, NeuroLangException, Query, Symbol,
)
from nl_expr.logic.expression_processing import extract_conjuncts
from nl_expr.logic import (
    Conjunction, ExistentialPredicate, Implication, Union,
)
from nl_expr.logic.transformations import ReplaceFreeSymbolWalker
from nl_core.datalog.constraints_representation import RightImplication
from nl_core.datalog.horn_clauses import (
    Fol2DatalogTranslationException,
    fol_query_to_datalog_program,
)
from nl_core.probabilistic.expressions import (
    Condition,
    Expectation,
    ProbabilityNode,
    contains_expectation,
    contains_probability,
)

from .sugar import TranslateProbability
from .sugar.tuples import session_values


class ProbFol2DatalogMixin(PatternWalker):
    """Mixin to translate first order logic expressions
    to datalog expressions, including MARG queries
    """

    @add_match(
        Implication(..., ExistentialPredicate(..., Condition)),
    )
    def strip_ep_over_condition(self, imp):
        """Strip ``ExistentialPredicate`` that wraps a ``Condition`` in the
        antecedent of an ``Implication``.

        The ``AnaphoraResolutionWalker`` lifts the existential quantifier
        (from ``a/an/every``) to wrap the ``Condition`` after cross-boundary
        resolution.  Datalog semantics already treat free variables in the
        body as existentially quantified, so the quantifier wrapper is
        unnecessary and can be removed.  The inner ``Condition`` is then
        handled naturally by downstream mixins such as
        ``rewrite_conditional_query`` or
        ``decompose_non_conjunctive_condition``.
        """
        return self.walk(Implication(
            imp.consequent, imp.antecedent.body
        ))

    @add_match(
        Implication(..., Condition),
        lambda imp: any(
            not is_conjunctive_negation(arg)
            for arg in imp.antecedent.unapply()
        ),
    )
    def decompose_non_conjunctive_condition(self, imp):
        condition = self._with_session_values(imp)
        results = []
        new_args = []
        head = extract_logic_free_variables(imp.consequent)
        for arg, other in (
            (condition.conditioned, condition.conditioning),
            (condition.conditioning, condition.conditioned),
        ):
            if is_conjunctive_negation(arg):
                new_args.append(arg)
            else:
                # the variables of arg alone are projected
                fv = extract_logic_free_variables(arg) & (
                    head | extract_logic_free_variables(other)
                )
                fresh_head = Symbol.fresh()(*tuple(fv))
                aux = fol_query_to_datalog_program(
                    fresh_head, arg, self.symbol_table
                )
                results.append(aux)
                new_args.append(fresh_head)
        new_condition = Condition(new_args[0], new_args[1])
        main_impl = self.walk(Implication(imp.consequent, new_condition))
        if results:
            return ExpressionBlock([main_impl] + results)
        return main_impl

    @add_match(
        Implication,
        lambda imp: any(
            contains_expectation(formula)
            and not isinstance(formula, Expectation)
            for formula in (
                imp.antecedent.formulas
                if isinstance(imp.antecedent, Conjunction)
                else (imp.antecedent,)
            )
        ),
    )
    def refuse_misplaced_expectation(self, imp):
        raise ForbiddenExpressionError(
            "EXPECT must be a conjunct of a rule body: it cannot be under "
            "a negation, a disjunction or an exists. Compute it in a rule "
            "of its own, m(e) :- EXPECT[x // a(x)] = e, and use m in the "
            "other rule."
        )

    @add_match(
        Implication,
        lambda imp: any(
            contains_probability(formula)
            and not isinstance(formula, ProbabilityNode)
            for formula in (
                imp.antecedent.formulas
                if isinstance(imp.antecedent, Conjunction)
                else (imp.antecedent,)
            )
        ),
    )
    def refuse_misplaced_probability(self, imp):
        raise ForbiddenExpressionError(
            "PROB, MARG and REL_RISK must be a conjunct of a rule body: they "
            "cannot be under a negation, a disjunction or an exists. Compute "
            "the probability in a rule of its own, m(x, p) :- PROB[a(x)] = p, "
            "and use m in the other rule."
        )

    @add_match(
        Implication,
        lambda imp: not isinstance(imp.antecedent, Condition)
        and not is_conjunctive_negation(imp.antecedent),
    )
    def translate_implication(self, imp):
        try:
            program = fol_query_to_datalog_program(
                imp.consequent,
                self._with_session_values(imp),
                self.symbol_table,
            )
        except NeuroLangException as e:
            raise Fol2DatalogTranslationException(str(e)) from e
        return self.walk(program)

    def _with_session_values(self, imp):
        """The body of *imp*, its constants of the session, which are no
        variables to quantify, by their values; one of the head stays."""
        head = extract_logic_free_variables(imp.consequent)
        values = session_values(imp.antecedent, self.symbol_table)
        return ReplaceFreeSymbolWalker({
            symbol: value for symbol, value in values.items()
            if symbol not in head
        }).walk(imp.antecedent)

    @add_match(RightImplication, lambda constraint: not all(
        isinstance(formula, FunctionApplication)
        and isinstance(formula.functor, Symbol)
        for formula in extract_conjuncts(constraint.antecedent)
    ))
    def constraint_body_as_rule(self, constraint):
        """A constraint whose body is not a conjunction of atoms of
        relations: φ(x, y) → c(x, z) ≡ ∃b: b(x) ← φ(x, y), b(x) → c(x, z)."""
        body = Symbol.fresh()(*(
            extract_logic_free_variables(constraint.antecedent)
            & extract_logic_free_variables(constraint.consequent)
        ))
        self.walk(Implication(body, constraint.antecedent))
        return self.walk(constraint.apply(body, constraint.consequent))


class TranslateRuleToDatalog(ProbFol2DatalogMixin, ExpressionWalker):
    """``ProbFol2DatalogMixin`` on its own, outside a program."""

    def __init__(self, symbol_table):
        self.symbol_table = symbol_table


def rule_to_datalog(rule, symbol_table, translation=TranslateRuleToDatalog):
    """
    Translate *rule*, ``head :- body`` of first order logic, to Datalog, as
    a program translates its rules: return the rule of its head and the
    rules it needs.  ``exists(...)`` and ``~exists(...)`` become rules, a
    Datalog rule is left as it is.  With the walker `TranslateProbability`
    as *translation*, ``PROB[...]`` become rules instead.
    """
    def rules(expression):
        if isinstance(expression, ExpressionBlock):
            expression = expression.expressions
        if isinstance(expression, tuple):
            return [r for e in expression for r in rules(e)]
        return [expression]

    translated = rules(translation(symbol_table).walk(rule))
    head = next(r for r in translated if r.consequent == rule.consequent)
    return head, [r for r in translated if r is not head]


def probabilities_as_rules(program, symbol_table):
    """
    The *program* with each ``PROB[...]`` of its queries, which a query
    cannot hold, a rule of its own before it, where the constants of
    *symbol_table* are values.
    """
    formulas = []
    for formula in program.formulas:
        if isinstance(formula, Query):
            rule, probabilities = rule_to_datalog(
                Implication(formula.head, formula.body), symbol_table,
                TranslateProbability,
            )
            formulas += probabilities
            formula = Query(rule.consequent, rule.antecedent)
        formulas.append(formula)
    return Union(tuple(formulas))
