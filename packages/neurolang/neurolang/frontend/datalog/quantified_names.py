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
from typing import Any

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
from nl_expr.exceptions import NeuroLangWarning
from nl_expr.logic.expression_processing import extract_logic_free_variables
from nl_expr.logic.transformations import FreshenVariablesWhenQuantified

from ..resampling import RESAMPLE_MARKER
from .sugar import Aggregate


class RenameQuantified(FreshenVariablesWhenQuantified, ew.ExpressionWalker):
    """
    `FreshenVariablesWhenQuantified` reaching also the quantifiers of the
    conditions and of the statistics of a rule.
    """


def quantifier_heads(expression):
    """The variable of each quantifier of *expression*, in its order."""
    return (
        node.head for _, node in ew.expression_iterator(expression)
        if isinstance(node, logic.Quantifier)
    )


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
        name = expression.name
        if expression.is_fresh:
            name = self.names.get(expression, "_")
        if name.isidentifier():
            return name
        # the predicates of ontologies are IRIs, or names in backticks: the
        # scheme of an IRI has no "_"
        scheme, colon, _ = name.partition(":")
        return f"<{name}>" if colon and "_" not in scheme else f"`{name}`"

    @ew.add_match(logic.ExistentialPredicate)
    def format_exists(self, expression):
        if expression.head.is_fresh and expression.head not in self.names:
            # the "_" of a negation or of a disjunct
            return self.walk(expression.body)
        return "exists({}; {})".format(
            self.walk(expression.head), self.walk(expression.body)
        )

    @ew.add_match(ir.FunctionApplication(ir.Constant[Any](floordiv), ...))
    def format_condition_of_the_query_builder(self, expression):
        return self.walk(Condition(*expression.args))

    @ew.add_match(Aggregate)
    def format_aggregate(self, expression):
        *groups, function = expression.rule.consequent.args
        return "AGGREGATE[{}]({} @ {}) = {}".format(
            ", ".join(map(self.walk, groups)),
            self._walk_operand(expression.rule.antecedent),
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
            ", ".join((name.value, *map(self.walk, size))),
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
    heads = list(quantifier_heads(antecedent))
    if not heads:
        return rule
    outer = (antecedent, consequent)
    if isinstance(consequent, ProbabilisticPredicate):
        outer = (antecedent, *consequent.unapply())
    # also those inside an AGGREGATE
    statistics = [
        node for _, node in ew.expression_iterator(antecedent)
        if isinstance(node, EventStatistic)
    ]
    # the variables grouped or aggregated by an AGGREGATE are used too
    outer += tuple(
        f.rule.consequent for f in statistics if isinstance(f, Aggregate)
    )
    # apart from these, and from the variables of the quantifiers around
    renamed = RenameQuantified(
        set().union(*map(extract_logic_free_variables, outer))
    ).walk(antecedent)
    # the walker keeps the shape of the formula: the quantifiers match
    prefixes = {
        new: old.name for old, new in
        zip(heads, quantifier_heads(renamed))
        if new != old
    }
    if not prefixes:
        return rule
    reused = sorted(set(prefixes.values()))
    # PROB[a(x)] > 0.3 is read with a result, which is shown too
    prefixes.update(
        (f.result, "p") for f in statistics
        if isinstance(f.result, ir.Symbol) and f.result.is_fresh
    )
    names = readable_names(prefixes, (
        node.name for _, node in ew.expression_iterator(rule)
        if isinstance(node, ir.Symbol)
    ))
    warnings.warn(NeuroLangWarning(
        "The variable of an exists(...), or of a forall, and one of the "
        "same name outside of it are two variables, here "
        f"{', '.join(reused)}.",
        reading=ParsableDatalogPrinter(names).walk(renamed),
    ))
    return rule
