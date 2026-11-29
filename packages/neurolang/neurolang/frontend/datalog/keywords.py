"""
The keywords of the standard syntax that stand for a constant, registered
as `Keyword` expressions.

The grammar says which words are keywords (a terminal of the grammar is one,
and ``DATALOG_KEYWORDS`` is derived from the terminals); this module gives
each its meaning, once: the parser emits the keyword at parse time and the
rewrites match it by identity, never by the name of a symbol.
"""

from nl_core.datalog.aggregation import BuiltinAggregationMixin
from nl_expr.expressions import Keyword

# ``COUNT(x)``, the number of distinct values of x: the function of the
# aggregation ``count`` of AGGREGATE and SQUALL.
COUNT = Keyword("COUNT", BuiltinAggregationMixin.constant_count.value)
