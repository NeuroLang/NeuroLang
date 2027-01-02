from nl_expr.exceptions import NeuroLangException
from nl_expr.expressions import (
    Constant, Definition, Expression, FunctionApplication, Symbol,
)
from nl_expr.expression_pattern_matching import add_match
from nl_expr.expression_walker import PatternWalker
from nl_expr.logic import (
    TRUE,
    BinaryLogicOperator,
    Conjunction,
    Implication,
    LogicOperator,
    NaryLogicOperator,
)

PROB = Symbol("PROB")
# Adornment of the predicate of the probabilities of the conditions of a
# conditional query.
CONDITION_ADORNMENT = "cond_den"


class ProbabilisticBinaryLogicOperator(BinaryLogicOperator):
    pass


class Condition(ProbabilisticBinaryLogicOperator):
    def __init__(self, conditioned, conditioning):
        self.conditioned = conditioned
        self.conditioning = conditioning
        self._symbols = conditioned._symbols | conditioning._symbols

    def __repr__(self):
        return f"[{self.conditioned} | {self.conditioning}]"


class EventStatistic(LogicOperator):
    """
    A statistic of the answers of an *event* in the body of a rule, knowing
    *known* (``TRUE`` for none), bound to *result*: the common ancestor of
    the expectation and of the probabilities, which the parser reads from a
    body and the rewrites match.
    """


class ProbabilityNode(EventStatistic):
    """The statistics of an event that are probabilities."""


class Expectation(EventStatistic):
    """
    ``EXPECT[function; event // known] = result`` in the body of a rule:
    the expected value of *function* summed over the answers of *event*,
    knowing *known* (``TRUE`` for none); *normalised*, a boolean constant,
    for ``EXPECT_NORM``.
    """

    def __init__(self, function, event, known, normalised, result):
        self.function = function
        self.event = event
        self.known = known
        self.normalised = normalised
        self.result = result
        self._symbols = (
            function._symbols | event._symbols | known._symbols
            | result._symbols
        )

    def __repr__(self):
        return "EXPECT{}[{}; {} // {}] = {}".format(
            "_NORM" if self.normalised.value else "", self.function,
            self.event, self.known, self.result,
        )


def expectation(function, event, result, known=None, normalised=False):
    """
    The ``Expectation`` of *function* over *event*, knowing *known* if
    given, bound to *result*: what the parser and the query builder
    (:meth:`NeurolangPDL.expect`) both build.
    """
    return Expectation(
        function, event, TRUE if known is None else known,
        Constant(normalised), result,
    )


class Probability(ProbabilityNode):
    """
    ``PROB[event // known] = result`` (or ``MARG[...]``) in the body of a
    rule: the probability of *event* knowing *known* (``TRUE`` for none),
    for each value of the variables of the event that occur elsewhere in
    the rule.
    """

    def __init__(self, event, known, result):
        self.event = event
        self.known = known
        self.result = result
        self._symbols = event._symbols | known._symbols | result._symbols

    def __repr__(self):
        return f"PROB[{self.event} // {self.known}] = {self.result}"


class ProbabilityOfCount(ProbabilityNode):
    """
    ``PROB[COUNT(x; event) θ k // known] = result`` in the body of a rule:
    the probability that the number of values of x for which *event* holds,
    knowing *known*, compares to k; *count* is the comparison
    ``θ(COUNT(x), k)``. A *known* comparison of the count of the event is a
    ``Condition(θ'(COUNT(x), k'), event)``.
    """

    def __init__(self, count, event, known, result):
        self.count = count
        self.event = event
        self.known = known
        self.result = result
        self._symbols = (
            count._symbols | event._symbols | known._symbols
            | result._symbols
        )

    def __repr__(self):
        return f"PROB[{self.count}; {self.event} // {self.known}] = " \
            f"{self.result}"


class CountComparison(FunctionApplication):
    """
    ``θ(x, y)`` in the query of ``PROB[COUNT(x; a) θ COUNT(y; b) // c]``,
    ``x`` and ``y`` being the last variables of the atoms of the two counted
    events: it compares, in each world, the numbers of values of the two
    events, not the values. The other atoms of the query must hold, as what
    is known. The solvers of the probabilities read it. *functor* is one of
    the comparisons of the language and *args* the two values.
    """

    def __init__(
        self, functor, args,
        kwargs=None, validate_arguments=False, verify_type=True
    ):
        # here, as the datalog package imports this module
        from ..datalog.expression_processing import COMPARISONS

        if not (
            isinstance(functor, Constant) and functor.value in COMPARISONS
            and isinstance(args, tuple) and len(args) == 2
        ):
            raise NeuroLangException(
                f"Two counts are compared by a comparison, not {functor} "
                f"of {args}"
            )
        super().__init__(
            functor, args, kwargs, validate_arguments, verify_type
        )

    def __repr__(self):
        x, y = self.args
        return f"CountComparison[{self.functor}](COUNT({x}), COUNT({y}))"


class _FindCountComparison(PatternWalker):
    """The ``CountComparison`` among the conjuncts of the body of a rule."""

    @add_match(Implication)
    def rule(self, rule):
        return self.walk(rule.antecedent)

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        found = map(self.walk, conjunction.formulas)
        return next((f for f in found if f is not None), None)

    @add_match(CountComparison)
    def comparison(self, comparison):
        return comparison

    @add_match(Expression)
    def other(self, expression):
        return None


def count_comparison(query):
    """The ``CountComparison`` of the body of the rule *query*, or None, as
    for a query given as a bare formula."""
    return _FindCountComparison().walk(query)


class _HasExpectation(PatternWalker):
    """Walk the logic operators and the arguments of applications, not the
    contents of constants, which may be large."""

    constructs = (Expectation,)

    @add_match(NaryLogicOperator)
    def nary(self, expression):
        return any(self.walk(f) for f in expression.formulas)

    @add_match(LogicOperator)
    def operator(self, expression):
        return isinstance(expression, self.constructs) or any(
            self.walk(f) for f in expression.unapply()
        )

    @add_match(FunctionApplication)
    def application(self, expression):
        return any(self.walk(arg) for arg in expression.args)

    @add_match(Expression)
    def atom(self, expression):
        return False


def contains_expectation(expression):
    """Whether *expression* is, or holds, an ``Expectation``."""
    return _HasExpectation().walk(expression)


class RelativeRisk(ProbabilityNode):
    """
    ``REL_RISK[event // given] = result`` in the body of a rule: the
    relative risk ``P(event | given) / P(event | not given)``.
    """

    def __init__(self, event, given, result):
        self.event = event
        self.given = given
        self.result = result
        self._symbols = event._symbols | given._symbols | result._symbols

    def __repr__(self):
        return f"REL_RISK[{self.event} // {self.given}] = {self.result}"


class _HasProbability(_HasExpectation):
    constructs = (ProbabilityNode,)


def contains_probability(expression):
    """Whether *expression* is, or holds, a `ProbabilityNode`."""
    return _HasProbability().walk(expression)


class ProbabilisticPredicate(Definition):
    def __init__(self, probability, body):
        self.probability = probability
        self.body = body
        self._symbols = body._symbols | self.probability._symbols

    @property
    def functor(self):
        return self.body.functor

    @property
    def args(self):
        return self.body.args

    def __repr__(self):
        return "ProbabilisticPredicate{{{} :: {} : {}}}".format(
            self.body, self.probability, self.type
        )


class ProbabilisticChoice(ProbabilisticPredicate):
    def __repr__(self):
        return "ProbabilisticChoice{{{} :: {} : {}}}".format(
            self.body, self.probability, self.type
        )


class ProbabilisticFact(ProbabilisticPredicate):
    def __repr__(self):
        return "ProbabilisticFact{{{} :: {} : {}}}".format(
            self.body, self.probability, self.type
        )


class Grounding(Definition):
    def __init__(self, expression, relation):
        self.expression = expression
        self.relation = relation

    def __repr__(self):
        return "Grounding{{{}}}\n{}".format(
            repr(self.expression), repr(self.relation)
        )


class ProbabilisticChoiceGrounding(Grounding):
    """
    Class used to differentiate the grounding of a probabilistic
    choice from the grounding of other choices.

    """


class ProbabilisticQuery(FunctionApplication):
    pass
