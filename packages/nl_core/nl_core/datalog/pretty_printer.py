"""
Pretty-printer for NeuroLang IR expressions as human-readable Datalog text.

Strips type annotations, uses ``:-`` notation for rules/queries, and
shortens fresh variables to short names (``s₀``, ``s₁``, …).
"""

import operator as _operator

from nl_expr.expression_pattern_matching import add_match
from nl_expr.expression_walker import PatternWalker
from nl_expr.expressions import (
    Command,
    Constant,
    Expression,
    ExpressionBlock,
    FunctionApplication,
    Lambda,
    Query,
    Statement,
    Symbol,
)
from nl_expr.utils.various import TUPLE_BUILDERS
from .aggregation import BuiltinAggregationMixin
from .constraints_representation import RightImplication
from .expressions import Implication
from .magic_sets import AdornedSymbol
from nl_expr.logic import (
    TRUE,
    Conjunction,
    Disjunction,
    Negation,
    ExistentialPredicate,
    UniversalPredicate,
    Union,
)
from ..probabilistic.expressions import (
    Condition,
    Expectation,
    ProbabilisticChoice,
    ProbabilisticFact,
    Probability,
    ProbabilityOfCount,
    RelativeRisk,
)
from ..relational_algebra.relational_algebra import OPERATOR_STRING

# Binary operators that should be printed infix.
# Maps operator function → display symbol and how tightly it binds.
_INFIX_OPS = {
    _operator.eq: ("=", 0),
    _operator.ne: ("\u2260", 0),
    _operator.lt: ("<", 0),
    _operator.le: ("\u2264", 0),
    _operator.gt: (">", 0),
    _operator.ge: ("\u2265", 0),
    _operator.add: ("+", 1),
    _operator.sub: ("\u2212", 1),
    _operator.mul: ("\u00d7", 2),
    _operator.truediv: ("\u00f7", 2),
    _operator.pow: ("**", 3),
}


def _is_infix(expr) -> bool:
    return (
        isinstance(expr, FunctionApplication)
        and isinstance(expr.functor, Constant)
        and callable(expr.functor.value)
        and expr.functor.value in _INFIX_OPS
        and len(expr.args) == 2
    )


class DatalogPrettyPrinter(PatternWalker):
    """Pretty-print NeuroLang IR expressions as clean, human-readable text.

    Uses the PatternWalker pattern-matching framework to recursively format
    each expression type. Strips type annotations, uses ``:-`` notation for
    rules/queries, and renames fresh variables to short names (``s₀``, ``s₁``,
    …). Handles probabilistic ``Condition`` objects (``(A) // (B)``),
    ``ExpressionBlock``, ``Union``, and all standard FOL/Datalog constructs.

    Parameters
    ----------
    fresh_map : dict, optional
        Pre-populated mapping from original fresh names to short aliases.
    counter : list, optional
        Mutable one-element list ``[int]`` for generating fresh-variable
        aliases.

    Examples
    --------
    >>> printer = DatalogPrettyPrinter()
    >>> printer.walk(some_implication)
    'ans(X) :-\n    Pred(X)'
    """

    # how each infix operator is written
    infix_symbols = {op: symbol for op, (symbol, _) in _INFIX_OPS.items()}

    def __init__(self, fresh_map=None, counter=None):
        super().__init__()
        self._fresh_map = fresh_map if fresh_map is not None else {}
        self._counter = counter if counter is not None else [0]

    def _sym_name(self, sym: Symbol) -> str:
        if isinstance(sym, AdornedSymbol):
            return str(sym)
        if sym.is_fresh:
            if sym.name not in self._fresh_map:
                n = self._counter[0]
                if n < 10:
                    self._fresh_map[sym.name] = f"s{chr(0x2080 + n)}"
                else:
                    self._fresh_map[sym.name] = f"s{n}"
                self._counter[0] += 1
            return self._fresh_map[sym.name]
        return sym.name

    def _indent_body(self, body: str) -> str:
        return "\n".join("    " + line for line in body.split("\n"))

    @add_match(Symbol)
    def format_symbol(self, expr: Symbol) -> str:
        return self._sym_name(expr)

    @add_match(Constant)
    def format_constant(self, expr: Constant) -> str:
        v = expr.value
        if callable(v) and hasattr(v, "__qualname__"):
            return f"\u27e8{v.__qualname__}\u27e9"
        if isinstance(v, (tuple, list)):
            return self._format_arg(v)
        if isinstance(v, str) and "\n" not in v:
            # the texts of a program have no escapes
            quote = '"' if "'" in v else "'"
            return f"{quote}{v}{quote}"
        return repr(v)

    @add_match(
        FunctionApplication(BuiltinAggregationMixin.constant_count, ...)
    )
    def format_count(self, expr: FunctionApplication) -> str:
        return f"COUNT({', '.join(self._format_arg(a) for a in expr.args)})"

    @add_match(FunctionApplication(Constant, ...), _is_infix)
    def format_infix(self, expr: FunctionApplication) -> str:
        symbol = self.infix_symbols[expr.functor.value]
        binding = _INFIX_OPS[expr.functor.value][1]
        # Operators group to the left, "**" to the right, and comparisons
        # do not chain.
        bindings = max(binding, 1), binding + 1
        if expr.functor.value is _operator.pow:
            bindings = bindings[::-1]
        left, right = map(self._walk_term, expr.args, bindings)
        return f"{left} {symbol} {right}"

    def _walk_term(self, expr, binding) -> str:
        # An operand binding more loosely than *binding* is parenthesised,
        # and so is the negative base of a power: (-2) ** x.
        formatted = self.walk(expr)
        if (
            _INFIX_OPS[expr.functor.value][1] < binding if _is_infix(expr)
            else formatted.startswith("-")
            and binding > _INFIX_OPS[_operator.pow][1]
        ):
            return f"({formatted})"
        return formatted

    @add_match(
        FunctionApplication(Constant, ...),
        lambda expr: expr.functor.value in TUPLE_BUILDERS,
    )
    def format_tuple(self, expr: FunctionApplication) -> str:
        return self._format_arg(expr.args)

    @add_match(FunctionApplication)
    def format_fa(self, expr: FunctionApplication) -> str:
        args = ", ".join(self._format_arg(a) for a in expr.args)
        return f"{self.walk(expr.functor)}({args})"

    def _format_arg(self, arg):
        if isinstance(arg, tuple):
            items = ", ".join(self._format_arg(a) for a in arg)
            return f"({items})" if len(arg) != 1 else f"({items},)"
        if isinstance(arg, list):
            return "[" + ", ".join(self._format_arg(a) for a in arg) + "]"
        return self.walk(arg)

    @add_match(Lambda)
    def format_lambda(self, expr: Lambda) -> str:
        body_s = self.walk(expr.function_expression)
        args_s = ", ".join(
            self._sym_name(a) if isinstance(a, Symbol) else self.walk(a)
            for a in expr.args
        )
        return f"\u03bb({args_s}). {body_s}"

    def _walk_operand(self, expr) -> str:
        # A conjunction binds tighter than a disjunction: parenthesise a
        # disjunction within a conjunction or a disjunction.
        if isinstance(expr, Disjunction):
            return f"({self.walk(expr)})"
        return self.walk(expr)

    @add_match(Conjunction)
    def format_conjunction(self, expr: Conjunction) -> str:
        return " \u2227 ".join(self._walk_operand(f) for f in expr.formulas)

    @add_match(Disjunction)
    def format_disjunction(self, expr: Disjunction) -> str:
        return " \u2228 ".join(self._walk_operand(f) for f in expr.formulas)

    @add_match(Negation)
    def format_negation(self, expr: Negation) -> str:
        return f"\u00ac({self.walk(expr.formula)})"

    @add_match(ExistentialPredicate)
    def format_exists(self, expr: ExistentialPredicate) -> str:
        return (
            f"\u2203{self._sym_name(expr.head)}."
            f" ({self.walk(expr.body)})"
        )

    @add_match(UniversalPredicate)
    def format_forall(self, expr: UniversalPredicate) -> str:
        return (
            f"\u2200{self._sym_name(expr.head)}."
            f" ({self.walk(expr.body)})"
        )

    @add_match(Condition(FunctionApplication(
        Constant,
        (FunctionApplication(BuiltinAggregationMixin.constant_count, ...),
         Condition(..., ...))
    ), ...))
    def format_compared_counts(self, expr: Condition) -> str:
        count, other = expr.conditioned.args
        return "{} {} {}".format(
            self._format_count_over(count, expr.conditioning),
            OPERATOR_STRING[expr.conditioned.functor.value],
            self._format_count_over(*other.unapply()),
        )

    @add_match(Condition(FunctionApplication(
        Constant,
        (FunctionApplication(BuiltinAggregationMixin.constant_count, ...), ...)
    ), ...))
    def format_counted_event(self, expr: Condition) -> str:
        count, threshold = expr.conditioned.args
        return "{} {} {}".format(
            self._format_count_over(count, expr.conditioning),
            OPERATOR_STRING[expr.conditioned.functor.value],
            self.walk(threshold),
        )

    @add_match(Condition)
    def format_condition(self, expr: Condition) -> str:
        return " // ".join(
            f"({self.walk(f)})"
            if isinstance(f, (Conjunction, Disjunction)) or _is_infix(f)
            else self.walk(f)
            for f in (expr.conditioned, expr.conditioning)
        )

    def _format_event(self, event, known) -> str:
        # What is between the brackets of an event, where a disjunction
        # is written in parentheses.
        return self._walk_operand(event) + self._format_known(known)

    def _format_known(self, known) -> str:
        return "" if known == TRUE else f" // {self._walk_operand(known)}"

    def _format_count_over(self, count, event) -> str:
        return f"COUNT({self.walk(count.args[0])}; {self._walk_operand(event)})"

    @add_match(Expectation(
        FunctionApplication(BuiltinAggregationMixin.constant_count, ...),
        ..., ..., ..., ...
    ))
    def format_expected_count(self, expr: Expectation) -> str:
        return self._format_expected(
            expr, self._format_count_over(expr.function, expr.event)
        )

    @add_match(Expectation)
    def format_expectation(self, expr: Expectation) -> str:
        return self._format_expected(
            expr,
            f"{self.walk(expr.function)}; {self._walk_operand(expr.event)}",
        )

    def _format_expected(self, expr: Expectation, summed: str) -> str:
        return "EXPECT{}[{}{}] = {}".format(
            "_NORM" if expr.normalised.value else "", summed,
            self._format_known(expr.known), self.walk(expr.result),
        )

    @add_match(Probability)
    def format_probability(self, expr: Probability) -> str:
        event = self._format_event(expr.event, expr.known)
        return f"PROB[{event}] = {self.walk(expr.result)}"

    @add_match(ProbabilityOfCount)
    def format_probability_of_count(self, expr: ProbabilityOfCount) -> str:
        event = self._format_event(
            Condition(expr.count, expr.event), expr.known
        )
        return f"PROB[{event}] = {self.walk(expr.result)}"

    @add_match(RelativeRisk)
    def format_relative_risk(self, expr: RelativeRisk) -> str:
        event = self._format_event(expr.event, expr.given)
        return f"REL_RISK[{event}] = {self.walk(expr.result)}"

    @add_match(ExpressionBlock)
    def format_block(self, expr: ExpressionBlock) -> str:
        return "\n\n".join(self.walk(e) for e in expr.expressions)

    @add_match(Union)
    def format_union(self, expr: Union) -> str:
        return "\n".join(map(self.walk, expr.formulas))

    @add_match(RightImplication)
    def format_constraint(self, expr: RightImplication) -> str:
        body = self._format_body(expr.antecedent)
        return f"({body}) -: {self.walk(expr.consequent)}"

    @add_match(Statement(..., Lambda))
    def format_function_definition(self, expr: Statement) -> str:
        head = self.walk(expr.lhs(*expr.rhs.args))
        return f"{head} := {self.walk(expr.rhs.function_expression)}"

    @add_match(Statement)
    def format_statement(self, expr: Statement) -> str:
        return f"{self.walk(expr.lhs)} := {self.walk(expr.rhs)}"

    @add_match(ProbabilisticFact)
    def format_probabilistic_fact(self, expr: ProbabilisticFact) -> str:
        return f"{self.walk(expr.body)} :: {self.walk(expr.probability)}"

    @add_match(ProbabilisticChoice)
    def format_probabilistic_choice(self, expr: ProbabilisticChoice) -> str:
        return f"{self.walk(expr.body)} ^ {self.walk(expr.probability)}"

    @add_match(Implication(ProbabilisticFact, TRUE))
    def format_probabilistic_fact_alone(self, imp: Implication) -> str:
        fact = imp.consequent
        return f"{self.walk(fact.probability)}::{self.walk(fact.body)}"

    @add_match(Implication(ProbabilisticChoice, TRUE))
    def format_probabilistic_choice_alone(self, imp: Implication) -> str:
        choice = imp.consequent
        return f"{self.walk(choice.probability)} ^ {self.walk(choice.body)}"

    @add_match(Implication(..., TRUE))
    def format_fact(self, imp: Implication) -> str:
        return self.walk(imp.consequent)

    @add_match(Implication)
    def format_implication(self, imp: Implication) -> str:
        cons_s = self.walk(imp.consequent)
        ante_s = self._format_body(imp.antecedent)
        return f"{cons_s} :-\n{self._indent_body(ante_s)}"

    @add_match(Query)
    def format_query(self, expr: Query) -> str:
        head_walked = self.walk(expr.head)
        if isinstance(head_walked, tuple):
            head_s = "({})".format(", ".join(head_walked))
        else:
            head_s = head_walked
        body_s = self._format_body(expr.body)
        return f"{head_s} :-\n{self._indent_body(body_s)}"

    @add_match(Command(Symbol("document"), (Symbol, Constant, Constant), ()))
    def format_documentation(self, command: Command) -> str:
        """
        Write the documentation of a predicate as the ``%%`` block of
        Datalog: its signature, if it has arguments, then its
        description.
        """
        name, description, arguments = command.args
        lines = []
        if arguments.value:
            lines.append("{}({})".format(name.name, ", ".join(
                f"{a}: {sort}" if sort else a
                for a, sort in arguments.value
            )))
        lines.extend(description.value.split("\n"))
        return "\n".join(
            f"%% {line}" if line else "%%" for line in lines
        )

    @add_match(Command)
    def format_command(self, command: Command) -> str:
        args = [self._format_arg(a) for a in command.args]
        args += [
            f"{self._format_arg(k)}={self._format_arg(v)}"
            for k, v in command.kwargs
        ]
        return f".{self.walk(command.name)}({', '.join(args)})"

    @add_match(Expression)
    def format_default(self, expr: Expression) -> str:
        return repr(expr)

    # ── body formatting ─────────────────────────────────────

    def _format_body(self, e):
        """Format an Implication/Query body.

        Conjunctions are displayed as a comma-separated list (the standard
        Datalog convention).  Everything else is dispatched through the
        regular walker.
        """
        if isinstance(e, Conjunction):
            return ",\n".join(self._walk_operand(f) for f in e.formulas)
        return self.walk(e)
