from typing import AbstractSet

from ... import relational_algebra_provenance as rap
from nl_expr.expression_walker import (
    ExpressionWalker,
    PatternWalker,
    add_match,
)
from nl_expr.expressions import Constant, Symbol
from ...relational_algebra import (
    BinaryRelationalAlgebraOperation,
    ColumnStr,
    Materialise,
    NAryRelationalAlgebraOperation,
    UnaryRelationalAlgebraOperation,
)
from ..probabilistic_ra_utils import NonLiftable
from ..probabilistic_semiring_solver import (
    ProbSemiringToRelationalAlgebraSolver,
)
from ..query_resolution import certain_succ_answer


class ExtendedRAPToRAWalker(
    rap.IndependentDisjointProjectionsAndUnionMixin,
    rap.SharedRowsProjectionSolverMixin,
    rap.WeightedNaturalJoinSolverMixin,
    ProbSemiringToRelationalAlgebraSolver,
):
    pass


class ReplaceAllSymbolsButConstantSets(ExpressionWalker):
    def __init__(self, symbol_table):
        self.symbol_table = symbol_table

    @add_match(Symbol)
    def replace_symbol(self, expression):
        res = expression
        if expression in self.symbol_table:
            value = self.symbol_table[expression]
            if not isinstance(value, (Constant[AbstractSet], Materialise)):
                res = value
        return res

    @add_match(
        Constant[AbstractSet],
        lambda expression: expression.value.is_dee(),
    )
    def certain(self, expression):
        """⊤, of which a conjunction of negations is the difference."""
        return certain_succ_answer()


class SupportOfNamedProjections(ExpressionWalker):
    """
    The plan with each projection on named columns wrapped in a support.

    The projection of a provenance set sums the provenances of the tuples
    it merges. In the plan of a deterministic relation, whose provenances
    are 0 or 1, the sum would give a tuple a provenance above 1, which the
    union of provenances (the independent projection) does not support.
    """
    @add_match(rap.Support(rap.Projection))
    def projection_with_support(self, support):
        return support

    @add_match(
        rap.Projection,
        lambda projection: all(
            isinstance(attribute, Constant[ColumnStr])
            for attribute in projection.attributes
        )
    )
    def support_of_projection(self, projection):
        return rap.Support(rap.Projection(
            self.walk(projection.relation), projection.attributes
        ))


class IsPureLiftedPlan(PatternWalker):
    @add_match(NonLiftable)
    def non_liftable(self, expression):
        return False

    @add_match(NAryRelationalAlgebraOperation)
    def nary(self, expression):
        return all(
            self.walk(relation)
            for relation in expression.relations
        )

    @add_match(BinaryRelationalAlgebraOperation)
    def binary(self, expression):
        return (
            self.walk(expression.relation_left) &
            self.walk(expression.relation_right)
        )

    @add_match(UnaryRelationalAlgebraOperation)
    def unary(self, expression):
        return self.walk(expression.relation)

    @add_match(...)
    def other(self, expression):
        return True


def is_pure_lifted_plan(query):
    return IsPureLiftedPlan().walk(query)
