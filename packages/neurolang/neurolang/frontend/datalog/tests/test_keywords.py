"""
``COUNT`` is the keyword of the keywords module from the parse on: no
symbol named ``COUNT`` stands for it, no marker atom is left to rename or
to read by name.
"""
import pytest

from nl_core.datalog.aggregation import BuiltinAggregationMixin
from nl_core.probabilistic.expressions import Expectation
from nl_expr.exceptions import NeuroLangFrontendException
from nl_expr.expressions import FunctionApplication, Keyword, Symbol
from nl_expr.expression_walker import ExpressionWalker

from .. import keywords
from ..standard_syntax import compiled_grammar, parser


class SymbolNames(ExpressionWalker):
    """Collect the names of the symbols of an expression."""

    def __init__(self):
        self.names = set()

    def symbol(self, symbol):
        self.names.add(symbol.name)
        return symbol


def symbol_names(expression):
    walker = SymbolNames()
    walker.walk(expression)
    return walker.names


def test_count_is_the_keyword_of_the_function_of_the_aggregation_count():
    assert keywords.COUNT is BuiltinAggregationMixin.constant_count
    assert isinstance(keywords.COUNT, Keyword)
    assert keywords.COUNT.value is BuiltinAggregationMixin.constant_count.value
    assert "COUNT" in {t.name for t in compiled_grammar().terminals}


def test_expect_count_is_the_constant_at_parse_time():
    program = parser("q(n) :- EXPECT[COUNT(x) | a(x, y)] = n")
    expectation = next(
        f for f in program.formulas[0].antecedent.formulas
        if isinstance(f, Expectation)
    )
    assert expectation.function == keywords.COUNT(Symbol("x"))
    assert expectation.function.functor is keywords.COUNT


def test_prob_count_leaves_no_symbol_named_after_the_keyword():
    program = parser("q(p) :- PROB[COUNT(x) >= 2 | a(x, y)] = p")
    names = symbol_names(program)
    assert not {"COUNT", "__COUNT__"} & names


@pytest.mark.parametrize("program", [
    "q(n) :- EXPECT[COUNT(x, y) | a(x, y)] = n",
    "q(p) :- PROB[COUNT(x, y) >= 2 | a(x, y)] = p",
])
def test_count_counts_a_single_variable(program):
    with pytest.raises(NeuroLangFrontendException, match="single variable"):
        parser(program)


def test_a_predicate_named_count_is_not_the_keyword():
    program = parser(
        "COUNT(x) :- a(x)\n"
        "q(n) :- COUNT(x), EXPECT[COUNT(y) | b(x, y)] = n"
    )
    body = program.formulas[1].antecedent.formulas
    assert body[0] == FunctionApplication(Symbol("COUNT"), (Symbol("x"),))
    assert body[1].function.functor is keywords.COUNT


def times_three(x: int) -> int:
    return 3 * x


def test_a_solver_registers_its_keyword_after_the_grammar_is_compiled():
    """A solver gives a word its meaning at run time, by a ``constant_`` of
    its own: the symbol table of its engine holds the keyword, which a
    program written in the compiled grammar evaluates."""
    from ...deterministic_frontend import (
        NeurolangDL,
        RegionFrontendDatalogSolver,
    )

    compiled_grammar()

    class WithTimesThree(RegionFrontendDatalogSolver):
        constant_times_three = Keyword("times_three", times_three)

    nl = NeurolangDL(solver_class=WithTimesThree)
    table = nl.program_ir.symbol_table
    assert table[Symbol("times_three")] is WithTimesThree.constant_times_three
    nl.add_tuple_set([(1,), (2,)], name="a")
    result = nl.execute_datalog_program(
        "ans(y) :- a(x), (y == times_three(x))"
    )
    assert set(result.as_pandas_dataframe()["y"]) == {3, 6}


def test_the_aggregation_names_are_those_of_the_engine():
    assert keywords.AGGREGATION_FUNCS == {
        "count", "sum", "max", "min", "mean", "avg", "std", "percentile"
    }
    for name in keywords.AGGREGATION_FUNCS - {"percentile"}:
        keyword = getattr(BuiltinAggregationMixin, f"constant_{name}")
        assert isinstance(keyword, Keyword) and keyword.word == name


def test_the_keyword_symbol_table_holds_the_aggregation_keywords():
    from ...probabilistic_frontend import NeurolangPDL

    table = NeurolangPDL().program_ir.symbol_table
    assert table[Symbol("count")] is BuiltinAggregationMixin.constant_count


def test_squall_aggregations_are_the_keywords_of_the_engine():
    from ..squall_syntax_lark import AGG_FUNC_MAP

    assert AGG_FUNC_MAP["count"] is BuiltinAggregationMixin.constant_count
    assert AGG_FUNC_MAP["average"] is BuiltinAggregationMixin.constant_mean
