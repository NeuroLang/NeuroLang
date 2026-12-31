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


class RenameQuantified(ew.ExpressionWalker):
    """
    Give each quantifier of one of ``variables`` a fresh variable, and keep
    in ``renamed`` the variable that each of these replaces.
    """

    def __init__(self, variables):
        self.variables = variables
        self.renamed = {}

    @ew.add_match(logic.Quantifier)
    def quantifier(self, expression):
        head = new = expression.head
        if head in self.variables:
            # before the body is walked: in the order of the rule
            new = head.fresh()
            self.renamed[new] = head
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

    def __init__(self, names):
        super().__init__()
        # how the fresh variables are shown, but for the "_" of the rule
        self.names = names

    @ew.add_match(ir.Symbol)
    def format_symbol(self, expression):
        if expression.is_fresh:
            return self.names.get(expression, "_")
        name = expression.name
        if name.isidentifier():
            return name
        # the predicates of ontologies are IRIs, or names in backticks
        return f"<{name}>" if ":" in name else f"`{name}`"

    @ew.add_match(logic.ExistentialPredicate)
    def format_exists(self, expression):
        if expression.head.is_fresh and expression.head not in self.names:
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


def readable_names(prefixes, taken):
    """
    A name for each variable of *prefixes*: its prefix, numbered so that no
    two are the same nor in *taken*.
    """
    names, taken = {}, set(taken)
    for variable, prefix in prefixes.items():
        name = next(
            name for i in count(1) if (name := f"{prefix}{i}") not in taken
        )
        taken.add(name)
        names[variable] = name
    return names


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
    renaming = RenameQuantified(reused)
    antecedent = renaming.walk(antecedent)
    prefixes = {new: old.name for new, old in renaming.renamed.items()}
    # PROB[a(x)] > 0.3 is read with a result, which is shown too
    prefixes.update(
        (f.result, "p") for f in statistics
        if isinstance(f.result, ir.Symbol) and f.result.is_fresh
    )
    names = readable_names(prefixes, (
        node.name for _, node in ew.expression_iterator(rule)
        if isinstance(node, ir.Symbol)
    ))
    warnings.warn(
        "The variable of an exists(...), or of a forall, and one of the "
        "same name outside of it are two variables, here "
        f"{', '.join(sorted(variable.name for variable in reused))}. "
        "The body of the rule is read as:\n    "
        f"{ParsableDatalogPrinter(names).walk(antecedent)}"
    )
    return rule
