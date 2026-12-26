r"""
Names of a rule
===============

The variable of an ``exists`` and a variable of the same name outside of
it are two variables, but read as one. A rule that has both is warned of,
and shown as the engine reads it: with the outer variable quantified too,
in the smallest ``exists`` that keeps the meaning of the rule or, where
there is none, with the inner one renamed.
"""
import warnings
from itertools import count

from nl_core.datalog.constraints_representation import RightImplication
from nl_core.datalog.pretty_printer import DatalogPrettyPrinter
from nl_core.probabilistic.expressions import (
    Condition,
    EventStatistic,
    Expectation,
    ProbabilisticChoice,
    ProbabilisticFact,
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


class NamesOfRules(ew.ExpressionWalker):
    """
    Collect the names that the rule walked uses for predicates, those of
    its atoms, and for variables, its other symbols.
    """

    def __init__(self):
        self.predicates = set()
        self.variables = set()
        self._in_term = False

    @ew.add_match(ir.FunctionApplication)
    def application(self, expression):
        in_term, self._in_term = self._in_term, True
        if not isinstance(expression.functor, ir.Symbol):
            self.walk(expression.functor)
        elif not in_term:
            self.predicates.add(expression.functor.name)
        for argument in expression.args:
            self.walk(argument)
        self._in_term = in_term
        return expression

    @ew.add_match(ir.Symbol)
    def symbol(self, expression):
        self.variables.add(expression.name)
        return expression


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


class SmallestExists(ew.PatternWalker):
    """
    Quantify ``variable``, free in the formula walked, in the smallest
    ``exists`` that keeps the meaning of the formula. Return None where
    there is none: the variable is shared by the two sides of ``//`` or by
    a ``PROB`` and other atoms, counted, or summed by ``EXPECT``.
    """

    def __init__(self, variable):
        self.variable = variable

    def uses(self, expression):
        return self.variable in extract_logic_free_variables(expression)

    def walk_users(self, formulas):
        """*formulas*, those using the variable walked, or None."""
        walked = tuple(
            self.walk(f) if self.uses(f) else f for f in formulas
        )
        return None if any(f is None for f in walked) else walked

    def walk_only(self, expression, events):
        """
        *expression* with the variable quantified in the only one of its
        *events* that uses it; None if it is used elsewhere too.
        """
        args = expression.unapply()
        users = [arg for arg in args if self.uses(arg)]
        if len(users) != 1 or not any(users[0] is event for event in events):
            return None
        walked = self.walk(users[0])
        if walked is None:
            return None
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
            walked = self.walk_users(formulas)
            return None if walked is None else logic.Conjunction(walked)
        if any(statistics):
            return None
        joined = self.quantify(logic.Conjunction(tuple(users)))
        if joined is None:
            return None
        return logic.Conjunction(tuple(
            joined if f is users[0] else f
            for f in formulas if f is users[0] or not self.uses(f)
        ))

    @ew.add_match(logic.Disjunction)
    def disjunction(self, expression):
        walked = self.walk_users(expression.formulas)
        return None if walked is None else logic.Disjunction(walked)

    @ew.add_match(logic.ExistentialPredicate)
    def existential(self, expression):
        body = self.walk(expression.body)
        return None if body is None else expression.apply(
            expression.head, body
        )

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
            return None
        return logic.ExistentialPredicate(self.variable, expression)


class RenameQuantified(ew.ExpressionWalker):
    """
    Rename the variable of each quantifier of ``variable`` to a name that
    is not among those ``taken``.
    """

    def __init__(self, variable, taken):
        self.variable = variable
        self.names = (
            name for name in (f"{variable.name}{i}" for i in count(1))
            if name not in taken
        )

    @ew.add_match(logic.Quantifier)
    def quantifier(self, expression):
        head = expression.head
        renamed = head == self.variable
        # named before the body is walked: in the order of the rule
        new = ir.Symbol[head.type](next(self.names)) if renamed else head
        body = self.walk(expression.body)
        if renamed:
            body = ew.ReplaceVariables({head: new}).walk(body)
        elif body is expression.body:
            # an ExpressionWalker walks again what was rebuilt
            return expression
        return expression.apply(new, body)


class ParsableDatalogPrinter(DatalogPrettyPrinter):
    """
    Print a rule in the Datalog that the parser reads, on one line: the
    ``∃x.``, ``≤``... of `DatalogPrettyPrinter` are for display only.
    """

    infix_symbols = OPERATOR_STRING

    @ew.add_match(ir.Symbol)
    def format_symbol(self, expression):
        if expression.is_fresh:
            # the fresh variables of a source rule are its "_"
            return "_"
        name = expression.name
        # "ans[name]" is the head of a named query
        if name.isidentifier() or name.endswith("]"):
            return name
        # the predicates of ontologies are IRIs, or names in backticks
        return f"<{name}>" if ":" in name else f"`{name}`"

    @ew.add_match(ir.Constant[str])
    def format_string(self, expression):
        # the strings of the syntax have no escapes
        quote = '"' if "'" in expression.value else "'"
        return f"{quote}{expression.value}{quote}"

    @ew.add_match(logic.Implication)
    def format_implication(self, expression):
        return "{} :- {}".format(
            self.walk(expression.consequent),
            self.walk(expression.antecedent),
        )

    @ew.add_match(RightImplication)
    def format_constraint(self, expression):
        # without the parentheses the parser reads a fact first
        return "({}) -: {}".format(
            self.walk(expression.antecedent),
            self.walk(expression.consequent),
        )

    @ew.add_match(ProbabilisticFact)
    def format_probabilistic_fact(self, expression):
        return self._format_probabilistic(expression, "::")

    @ew.add_match(ProbabilisticChoice)
    def format_probabilistic_choice(self, expression):
        return self._format_probabilistic(expression, "^")

    def _format_probabilistic(self, expression: ProbabilisticPredicate, op):
        return "{} {} {}".format(
            self.walk(expression.body), op, self.walk(expression.probability)
        )

    @ew.add_match(logic.Conjunction)
    def format_conjunction(self, expression):
        return ", ".join(map(self._walk_operand, expression.formulas))

    @ew.add_match(logic.Disjunction)
    def format_disjunction(self, expression):
        return " | ".join(map(self._walk_operand, expression.formulas))

    @ew.add_match(logic.Negation)
    def format_negation(self, expression):
        return f"~({self.walk(expression.formula)})"

    @ew.add_match(logic.ExistentialPredicate)
    def format_exists(self, expression):
        head, body = expression.head, expression.body
        if head.is_fresh:
            # the "_" of a negation or of a disjunct
            return self.walk(body)
        formulas = (
            body.formulas if isinstance(body, logic.Conjunction) else (body,)
        )
        return "exists({}; {})".format(
            self.walk(head), ", ".join(map(self._walk_operand, formulas))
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


def warn_reused_quantified_names(antecedent, outer, write):
    """
    Warn if a rule uses the name of a quantified variable outside of its
    quantifier.

    Parameters
    ----------
    antecedent : Expression
        the body of the rule.
    outer : Iterable[Expression]
        the rest of the rule, as its head: a variable used there cannot
        be quantified in the body.
    write : Callable[[Expression], str]
        the Datalog of the rule with a given body.
    """
    nesting = NestedQuantifiers()
    quantified = nesting.walk(antecedent)
    if not quantified:
        return
    used_outside = set().union(*map(extract_logic_free_variables, outer))
    reused = sorted(
        (
            variable for variable in quantified
            if variable in nesting.nested
            or variable in used_outside
            or variable in extract_logic_free_variables(antecedent)
        ),
        key=lambda variable: variable.name,
    )
    if not reused:
        return
    for variable in reused:
        read_as = None
        if variable not in nesting.nested and variable not in used_outside:
            read_as = SmallestExists(variable).walk(antecedent)
        if read_as is None:
            names = NamesOfRules()
            for expression in (antecedent, *outer):
                names.walk(expression)
            read_as = RenameQuantified(
                variable, names.predicates | names.variables
            ).walk(antecedent)
        antecedent = read_as
    warnings.warn(
        "The variable of an exists(...), or of a forall, and one of the "
        "same name outside of it are two variables, here "
        f"{', '.join(variable.name for variable in reused)}. "
        f"The rule is read as:\n    {write(antecedent)}"
    )


def warn_rule_reusing_names(rule):
    """
    `warn_reused_quantified_names` for *rule*, an ``Implication`` or a
    ``RightImplication``, which is returned.
    """
    consequent = rule.consequent
    warn_reused_quantified_names(
        rule.antecedent,
        consequent.unapply()
        if isinstance(consequent, ProbabilisticPredicate)
        else (consequent,),
        lambda antecedent: ParsableDatalogPrinter().walk(rule.apply(*(
            antecedent if arg is rule.antecedent else arg
            for arg in rule.unapply()
        ))),
    )
    return rule


def write_aggregate_rule(
    head, group_vars, agg_fn_call, result_var, conjunction
):
    """The Datalog of an ``AGGREGATE`` rule."""
    printer = ParsableDatalogPrinter()
    return "{} :- AGGREGATE[{}]({} @ {}) = {}".format(
        printer.walk(head),
        ", ".join(map(printer.walk, group_vars)),
        printer.walk(conjunction),
        printer.walk(agg_fn_call),
        printer.walk(result_var),
    )
