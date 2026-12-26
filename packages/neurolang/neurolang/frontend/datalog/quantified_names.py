r"""
Names of a rule
===============

The variable of an ``exists`` and a variable of the same name outside of
it are two variables, but read as one. A rule that has both is warned of,
and its body shown as the engine reads it: with the outer variable quantified too,
in the smallest ``exists`` that keeps the meaning of the rule or, where
there is none, with the inner one renamed.
"""
import warnings
from itertools import count
from operator import floordiv

from nl_core.datalog.horn_clauses import head_aggregates
from nl_core.datalog.pretty_printer import DatalogPrettyPrinter
from nl_core.probabilistic.expressions import (
    Condition,
    EventStatistic,
    Expectation,
    ProbabilisticPredicate,
    ProbabilityNode,
    RelativeRisk,
)
from nl_core.relational_algebra.relational_algebra import OPERATOR_STRING
from nl_expr import expression_walker as ew
from nl_expr import expressions as ir
from nl_expr import logic
from nl_expr.logic.expression_processing import extract_logic_free_variables
from nl_expr.logic.transformations import ExtractBoundVariables

from ..resampling import RESAMPLE_MARKER


class NestedQuantifiers(ExtractBoundVariables):
    """
    Return the quantified variables of a formula, and keep in ``nested``
    those quantified again inside their quantifier.
    """

    def __init__(self):
        self.nested = set()

    @ew.add_match(ir.Constant)
    def constant(self, expression):
        return set()

    @ew.add_match(logic.Quantifier)
    def quantifier(self, expression):
        inner = self.walk(expression.body)
        if expression.head in inner:
            self.nested.add(expression.head)
        return inner | {expression.head}


class NoSmallestExists(Exception):
    """No ``exists`` of the variable keeps the meaning of the formula."""


class SmallestExists(ew.PatternWalker):
    """
    Quantify ``variable``, free in the formula walked, in the smallest
    ``exists`` that keeps the meaning of the formula. Raise
    `NoSmallestExists` where there is none: the variable is shared by the
    two sides of ``//`` or by a ``PROB`` and other atoms, counted, or
    summed by ``EXPECT``.
    """

    def __init__(self, variable):
        self.variable = variable

    def uses(self, expression):
        return self.variable in extract_logic_free_variables(expression)

    def walk_users(self, formulas):
        """*formulas*, those using the variable walked."""
        return tuple(self.walk(f) if self.uses(f) else f for f in formulas)

    def walk_only(self, expression, events):
        """
        *expression* with the variable quantified in the only one of its
        *events* that uses it.
        """
        args = expression.unapply()
        users = [arg for arg in args if self.uses(arg)]
        if len(users) != 1 or not any(users[0] is event for event in events):
            raise NoSmallestExists
        walked = self.walk(users[0])
        return expression.apply(*(
            walked if arg is users[0] else arg for arg in args
        ))

    @ew.add_match(logic.Conjunction)
    def conjunction(self, expression):
        formulas = expression.formulas
        users = [f for f in formulas if self.uses(f)]
        statistics = [isinstance(f, EventStatistic) for f in users]
        # each PROB projects its own variable; atoms share theirs
        if len(users) == 1 or all(statistics):
            return logic.Conjunction(self.walk_users(formulas))
        if any(statistics):
            raise NoSmallestExists
        joined = self.quantify(logic.Conjunction(tuple(users)))
        return logic.Conjunction(tuple(
            joined if f is users[0] else f
            for f in formulas if f is users[0] or not self.uses(f)
        ))

    @ew.add_match(logic.Disjunction)
    def disjunction(self, expression):
        return logic.Disjunction(self.walk_users(expression.formulas))

    @ew.add_match(logic.ExistentialPredicate)
    def existential(self, expression):
        return expression.apply(expression.head, self.walk(expression.body))

    @ew.add_match(Condition)
    def condition(self, expression):
        return self.walk_only(expression, expression.unapply())

    @ew.add_match(RelativeRisk)
    def relative_risk(self, expression):
        return self.walk_only(
            expression, (expression.event, expression.given)
        )

    @ew.add_match(ProbabilityNode)
    def probability(self, expression):
        # a PROB; RelativeRisk, matched above, has no "known"
        return self.walk_only(
            expression, (expression.event, expression.known)
        )

    @ew.add_match(Expectation)
    def expected(self, expression):
        # the variables of the event are summed over, not projected
        return self.walk_only(expression, (expression.known,))

    @ew.add_match(ir.Expression)
    def quantify(self, expression):
        if self.variable in NestedQuantifiers().walk(expression):
            raise NoSmallestExists
        return logic.ExistentialPredicate(self.variable, expression)


class RenameQuantified(ew.ExpressionWalker):
    """
    Rename the variable of each quantifier of ``variable`` to the next of
    ``names``.
    """

    def __init__(self, variable, names):
        self.variable = variable
        self.names = names

    @ew.add_match(logic.Quantifier)
    def quantifier(self, expression):
        head = new = expression.head
        if head == self.variable:
            # named before the body is walked: in the order of the rule
            new = ir.Symbol[head.type](next(self.names))
        body = self.walk(expression.body)
        if new != head:
            body = ew.ReplaceVariables({head: new}).walk(body)
        elif body is expression.body:
            # an ExpressionWalker walks again what was rebuilt
            return expression
        return expression.apply(new, body)


class ParsableDatalogPrinter(DatalogPrettyPrinter):
    """
    `DatalogPrettyPrinter` writing what the parser reads where it does not.
    """

    infix_symbols = OPERATOR_STRING

    @ew.add_match(ir.Symbol)
    def format_symbol(self, expression):
        if expression.is_fresh:
            # the fresh variables of a source rule are its "_"
            return "_"
        name = expression.name
        if name.isidentifier():
            return name
        # the predicates of ontologies are IRIs, or names in backticks
        return f"<{name}>" if ":" in name else f"`{name}`"

    @ew.add_match(ir.Constant[str])
    def format_string(self, expression):
        # the strings of the syntax have no escapes
        quote = '"' if "'" in expression.value else "'"
        return f"{quote}{expression.value}{quote}"

    @ew.add_match(logic.ExistentialPredicate)
    def format_exists(self, expression):
        if expression.head.is_fresh:
            # the "_" of a negation or of a disjunct
            return self.walk(expression.body)
        body = expression.body
        formulas = getattr(body, "formulas", None)
        return "exists({}; {})".format(
            self.walk(expression.head),
            ", ".join(map(self._walk_operand, formulas))
            if isinstance(body, logic.Conjunction) else self.walk(body),
        )

    @ew.add_match(logic.UniversalPredicate)
    def format_forall(self, expression):
        # the syntax has no forall
        return self.walk(logic.Negation(logic.ExistentialPredicate(
            expression.head, logic.Negation(expression.body)
        )))

    @ew.add_match(ir.FunctionApplication(RESAMPLE_MARKER, ...))
    def format_resample(self, expression):
        name, atom, replicate, *size = expression.args
        return "RESAMPLE[{}]({}) = {}".format(
            ", ".join(map(self.walk, (name, *size))),
            self.walk(atom),
            self.walk(replicate),
        )


def warn_reused_quantified_names(rule):
    """
    Warn if *rule*, an ``Implication`` or a ``RightImplication``, uses the
    name of a quantified variable outside of its quantifier, and return it.
    """
    antecedent, consequent = rule.antecedent, rule.consequent
    if getattr(getattr(antecedent, "functor", None), "value", 0) is floordiv:
        # "//" as the query builder writes it
        antecedent = Condition(*antecedent.args)
    nesting = NestedQuantifiers()
    quantified = nesting.walk(antecedent)
    if not quantified:
        return rule
    free = extract_logic_free_variables(antecedent)
    outer = (consequent,)
    if isinstance(consequent, ProbabilisticPredicate):
        outer = consequent.unapply()
        consequent = consequent.body
    used_outside = set().union(*map(extract_logic_free_variables, outer))
    if head_aggregates(consequent):
        used_outside |= free
    reused = sorted(
        quantified & (nesting.nested | used_outside | free),
        key=lambda variable: variable.name,
    )
    if not reused:
        return rule
    taken = {
        node.name for _, node in ew.expression_iterator(rule)
        if isinstance(node, ir.Symbol)
    }
    for variable in reused:
        try:
            if variable in nesting.nested | used_outside:
                raise NoSmallestExists
            antecedent = SmallestExists(variable).walk(antecedent)
        except NoSmallestExists:
            names = (f"{variable.name}{i}" for i in count(1))
            antecedent = RenameQuantified(
                variable, (name for name in names if name not in taken)
            ).walk(antecedent)
    warnings.warn(
        "The variable of an exists(...), or of a forall, and one of the "
        "same name outside of it are two variables, here "
        f"{', '.join(variable.name for variable in reused)}. "
        "The body of the rule is read as:\n    "
        f"{ParsableDatalogPrinter().walk(antecedent)}"
    )
    return rule
