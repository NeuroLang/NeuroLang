r"""
Names of a rule
===============

The variable of an ``exists`` and a variable of the same name outside of
it are two variables, but read as one. A rule that has both is warned of,
and its body shown as the engine reads it: with the inner variable renamed.
"""
import warnings
from itertools import count
from operator import floordiv

from nl_core.datalog.pretty_printer import DatalogPrettyPrinter
from nl_core.probabilistic.expressions import (
    Condition,
    EventStatistic,
    ProbabilisticPredicate,
)
from nl_core.relational_algebra.relational_algebra import OPERATOR_STRING
from nl_expr import expression_walker as ew
from nl_expr import expressions as ir
from nl_expr import logic
from nl_expr.logic.expression_processing import extract_logic_free_variables
from nl_expr.logic.transformations import ExtractBoundVariables

from ..resampling import RESAMPLE_MARKER
from .sugar import Aggregate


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


def new_name(prefix, taken):
    """*prefix* numbered so that it is not in *taken*, and add it there."""
    name = next(
        name for i in count(1) if (name := f"{prefix}{i}") not in taken
    )
    taken.add(name)
    return name


class RenameQuantified(ew.ExpressionWalker):
    """
    Give each quantifier of one of ``variables`` a variable of its own,
    with a name that is not in ``taken``.
    """

    def __init__(self, variables, taken):
        self.variables = variables
        self.taken = taken

    @ew.add_match(logic.Quantifier)
    def quantifier(self, expression):
        head = new = expression.head
        if head in self.variables:
            # named before the body is walked: in the order of the rule
            new = ir.Symbol[head.type](new_name(head.name, self.taken))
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

    @ew.add_match(Aggregate)
    def format_aggregate(self, expression):
        *groups, function = expression.rule.consequent.args
        return "AGGREGATE[{}]({} @ {}) = {}".format(
            ", ".join(map(self.walk, groups)),
            self.walk(expression.rule.antecedent),
            self.walk(function),
            self.walk(expression.result),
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
    outer = (antecedent, consequent)
    if isinstance(consequent, ProbabilisticPredicate):
        outer = (antecedent, *consequent.unapply())
    statistics = [
        f for f in getattr(antecedent, "formulas", ())
        if isinstance(f, EventStatistic)
    ]
    # the variables grouped or aggregated by an AGGREGATE are used too
    outer += tuple(
        f.rule.consequent for f in statistics if isinstance(f, Aggregate)
    )
    reused = quantified & nesting.nested.union(
        *map(extract_logic_free_variables, outer)
    )
    if not reused:
        return rule
    taken = {
        node.name for _, node in ew.expression_iterator(rule)
        if isinstance(node, ir.Symbol)
    }
    antecedent = RenameQuantified(reused, taken).walk(antecedent)
    # PROB[a(x)] > 0.3 is read with a result, which needs a name to be shown
    antecedent = ew.ReplaceVariables({
        f.result: ir.Symbol[f.result.type](new_name("p", taken))
        for f in statistics
        if isinstance(f.result, ir.Symbol) and f.result.is_fresh
    }).walk(antecedent)
    warnings.warn(
        "The variable of an exists(...), or of a forall, and one of the "
        "same name outside of it are two variables, here "
        f"{', '.join(sorted(variable.name for variable in reused))}. "
        "The body of the rule is read as:\n    "
        f"{ParsableDatalogPrinter().walk(antecedent)}"
    )
    return rule
