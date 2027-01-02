"""
Set of syntactic sugar processors at the intermediate level.
"""

import operator as op
import typing
import warnings
from collections import Counter, defaultdict
from itertools import chain, combinations, product
from operator import eq, ge, gt, le, lt, mul, ne, sub, truediv
from typing import AbstractSet, Any, Callable, DefaultDict

from nl_expr import expression_walker as ew
from nl_expr import expressions as ir
from nl_core.datalog.constraints_representation import RightImplication
from nl_core.datalog.expression_processing import (
    conjunct_formulas,
    conjunction_needs_reordering,
    extract_logic_atoms,
    extract_logic_free_variables,
    is_finite_set,
    order_conjunction_by_shared_variables,
    session_values,
    with_values_in_head,
)
from nl_core.datalog.expressions import (
    AdornedSymbol,
    AggregationApplication,
)
from nl_core.probabilistic.expression_processing import (
    is_within_language_prob_query,
)
from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NeuroLangFrontendException,
    NeuroLangWarning,
    SymbolNotFoundError,
)
from nl_expr.expression_pattern_matching import NeuroLangPatternMatchingNoMatch
from nl_expr.expression_walker import (
    ReplaceExpressionWalker,
    ReplaceSymbolWalker,
)
from nl_expr.expressions import (
    Constant, FunctionApplication, Query, Statement, Symbol,
)
from nl_expr.config import config
from nl_expr.logic.expression_processing import extract_conjuncts
from nl_expr.logic import (
    TRUE,
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
    Union,
)
from nl_expr.logic.transformations import (
    CollapseConjunctionsMixin,
    standardise_apart,
)
from ..keywords import COUNT
from .tuples import with_session_values
from nl_core.probabilistic.containment import is_contained
from nl_core.probabilistic.expressions import (
    CONDITION_ADORNMENT,
    PROB,
    Condition,
    CountComparison,
    EventStatistic,
    Expectation,
    ProbabilisticFact,
    ProbabilisticChoice,
    ProbabilisticPredicate,
    ProbabilisticQuery,
    Probability,
    ProbabilityOfCount,
    RelativeRisk,
    contains_expectation,
    contains_probability,
    count_comparison,
)
from nl_core.probabilistic.transforms import add_existentials_except
from nl_expr.type_system import (
    Unknown,
    get_args,
    get_generic_type,
    is_leq_informative,
)


class Column(ir.Definition):
    def __init__(self, set_symbol, column_position):
        self.set_symbol = set_symbol
        self.column_position = column_position
        self._symbols = (
            self.set_symbol._symbols | self.column_position._symbols
        )


def _has_column_sugar(conjunction, marker):
    return any(
        isinstance(arg, marker)
        for atom in extract_logic_atoms(conjunction)
        for arg in atom.args
    )


class TranslateColumnsToAtoms(ew.PatternWalker):
    """
    Syntactic sugar to handle cases where the first column is used
    as a selector. Specifically cases such as

    >>> Implication(B(z), C(z, Column(A, 1)))

    is transformed to

    >>> Implication(B(z), Conjunction((A(fresh0, fresh1), C(z, fresh1))))

    If this syntactic sugar is on the head, then every atom that, by type
    has two arguments, but only one is used, will be replaced by the case
    where first argument is the sugared element.

    >>> Implication(Column(A, 2), B(Column(A, 2), x)))

    is transformed to

    >>> Implication(A(fresh0, fresh1, fresh2), B(fresh2, x)))
    """

    @ew.add_match(
        ir.FunctionApplication,
        lambda exp: any(isinstance(arg, Column) for arg in exp.args),
    )
    def application_column_sugar(self, expression):
        return self.walk(Conjunction((expression,)))

    @ew.add_match(Conjunction, lambda exp: _has_column_sugar(exp, Column))
    def conjunction_column_sugar(self, expression):
        (
            replacements,
            new_atoms,
        ) = self._obtain_new_atoms_and_column_replacements(expression)

        replaced_expression = ew.ReplaceExpressionWalker(replacements).walk(
            expression
        )
        new_formulas = replaced_expression.formulas + tuple(new_atoms)
        return self.walk(Conjunction(new_formulas))

    @ew.add_match(Implication, lambda exp: _has_column_sugar(exp, Column))
    def implication_column_sugar(self, expression):
        (
            replacements,
            new_atoms,
        ) = self._obtain_new_atoms_and_column_replacements(expression)

        replaced_expression = ew.ReplaceExpressionWalker(replacements).walk(
            expression
        )
        new_antecedent = conjunct_formulas(
            replaced_expression.antecedent, Conjunction(new_atoms)
        )

        return self.walk(
            Implication(replaced_expression.consequent, new_antecedent)
        )

    def _obtain_new_atoms_and_column_replacements(self, expression):
        sugared_columns = self._obtain_sugared_columns(expression)

        new_atoms = []
        replacements = {}
        for k, v in sugared_columns.items():
            k_constant = ew.ReplaceSymbolsByConstants(self.symbol_table).walk(
                k
            )
            args = (
                v.get(Column(k, ir.Constant[int](i)), ir.Symbol.fresh())
                for i in range(k_constant.value.arity)
            )
            new_atoms.append(k(*args))
            replacements.update(v)
        return replacements, tuple(new_atoms)

    def _obtain_sugared_columns(self, expression):
        sugared_columns = DefaultDict(dict)
        for atom in extract_logic_atoms(expression):
            for arg in atom.args:
                if isinstance(arg, Column):
                    sugared_columns[arg.set_symbol][arg] = ir.Symbol.fresh()
        return sugared_columns


class SelectByFirstColumn(ir.Definition):
    def __init__(self, set_symbol, selector):
        self.set_symbol = set_symbol
        self.selector = selector
        self._symbols = self.set_symbol._symbols | self.selector._symbols

    def __repr__(self):
        return f"{self.set_symbol}.{self.selector}"


class TranslateSelectByFirstColumn(ew.PatternWalker):
    """
    Syntactic sugar to handle cases where the first column is used
    as a selector. Specifically cases such as

    >>> Implication(B(z), C(z, SelectByFirstColumn(A, c)))

    is transformed to

    >>> Implication(B(z), Conjunction((A(c, fresh), C(z, fresh))))

    If this syntactic sugar is on the head, then every atom that, by type
    has two arguments, but only one is used, will be replaced by the case
    where first argument is the sugared element.

    >>> Implication(SelectByFirstColumn(A, c), Conjunction((eq(x), B(x))))

    is transformed to

    >>> Implication(A(c, fresh), Conjunction((eq(fresh, x), B(x))))
    """

    @ew.add_match(
        ir.FunctionApplication,
        lambda exp: any(
            isinstance(arg, SelectByFirstColumn) for arg in exp.args
        ),
    )
    def application_column_sugar(self, expression):
        return self.walk(Conjunction((expression,)))

    @ew.add_match(
        Conjunction, lambda exp: _has_column_sugar(exp, SelectByFirstColumn)
    )
    def conjunction_column_sugar(self, expression):
        (
            replacements,
            new_atoms,
        ) = self._obtain_new_atoms_and_select_by_first_column_replacements(
            expression
        )

        replaced_expression = ew.ReplaceExpressionWalker(replacements).walk(
            expression
        )
        new_formulas = replaced_expression.formulas + tuple(new_atoms)
        return self.walk(Conjunction(new_formulas))

    @ew.add_match(Implication(SelectByFirstColumn, ...))
    def implication_select_by_left_head(self, expression):
        consequent = expression.consequent
        head_fresh = ir.Symbol.fresh()
        new_consequent = consequent.set_symbol(consequent.selector, head_fresh)

        replacements = {consequent: new_consequent}
        for atom in extract_logic_atoms(expression.antecedent):
            if len(atom.args) == 1 and self._theoretical_arity(atom) == 2:
                replacements[atom] = atom.functor(head_fresh, atom.args[0])

        new_rule = Implication(
            new_consequent,
            ReplaceExpressionWalker(replacements).walk(expression.antecedent),
        )

        return self.walk(new_rule)

    @ew.add_match(
        Implication, lambda exp: _has_column_sugar(exp, SelectByFirstColumn)
    )
    def implication_column_sugar(self, expression):
        (
            replacements,
            new_atoms,
        ) = self._obtain_new_atoms_and_select_by_first_column_replacements(
            expression
        )

        replaced_expression = ew.ReplaceExpressionWalker(replacements).walk(
            expression
        )
        new_antecedent = conjunct_formulas(
            replaced_expression.antecedent, Conjunction(new_atoms)
        )

        return self.walk(
            Implication(replaced_expression.consequent, new_antecedent)
        )

    def _obtain_new_atoms_and_select_by_first_column_replacements(
        self, expression
    ):
        sugared_columns = DefaultDict(dict)
        for atom in extract_logic_atoms(expression):
            for arg in atom.args:
                if isinstance(arg, SelectByFirstColumn):
                    sugared_columns[arg] = ir.Symbol.fresh()

        new_atoms = []
        for k, v in sugared_columns.items():
            new_atom = k.set_symbol(k.selector, v)
            new_atoms.append(new_atom)
        return sugared_columns, tuple(new_atoms)

    def _theoretical_arity(self, atom):
        functor = atom.functor
        if isinstance(functor, ir.Symbol) and functor.type is Unknown:
            try:
                functor = self.symbol_table[functor]
            except KeyError:
                raise SymbolNotFoundError(f"Symbol {functor} not found")
        if functor.type is Unknown:
            arity = None
        elif is_leq_informative(functor.type, Callable):
            arity = len(get_args(functor.type)[0])
        elif is_leq_informative(functor.type, AbstractSet):
            arity = len(get_args(get_args(functor.type)[0]))
        else:
            arity = None
        return arity


GETATTR = ir.Constant[Callable[[Unknown, str], Unknown]](getattr)


class ConvertAttrSToSelectByColumn(ew.ExpressionWalker):
    """
    Convert terms such as P.s[c]
    or `getattr(P, s)[c]` at `SelectByFirstColumn(P, s)`.
    """

    @ew.add_match(
        FunctionApplication(
            FunctionApplication(GETATTR, (..., Constant[str]("s"))), (...,)
        )
    )
    def conversion(self, expression):
        return self.walk(
            SelectByFirstColumn(expression.functor.args[0], expression.args[0])
        )


class RecogniseSSugar(ew.PatternWalker):
    """
    Recognising datalog terms such as P.s[c]
    or `getattr(P, s)[c]`.
    """

    @ew.add_match(Constant)
    def constant(self, expression):
        return False

    @ew.add_match(Symbol)
    def symbol(self, expression):
        return False

    @ew.add_match(
        FunctionApplication(
            FunctionApplication(GETATTR, (..., Constant[str]("s"))), (...,)
        )
    )
    def s_sugar(self, expression):
        return True

    @ew.add_match(...)
    def others(self, expression):
        params = list(expression.unapply())
        while params:
            param = params.pop()
            if isinstance(param, tuple):
                params += param
            else:
                if self.walk(param):
                    return True
        return False


_RECOGNISE_S_SUGAR = RecogniseSSugar()


class TranslateSSugarToSelectByColumn(ew.PatternWalker):
    """
    Syntactic sugar to convert datalog terms P.s[c] to
    SelectByFirstColumn(P, s).
    """

    _convert_attr_s__to_SelectByColumn = ConvertAttrSToSelectByColumn()

    @ew.add_match(Implication, _RECOGNISE_S_SUGAR.walk)
    def replace_s_getattr_by_first_column(self, expression):
        new_expression = (
            TranslateSSugarToSelectByColumn
            ._convert_attr_s__to_SelectByColumn
            .walk(
                expression
            )
        )
        if new_expression is not expression:
            new_expression = self.walk(new_expression)
        return new_expression


EQ = Constant(op.eq)


class TranslateHeadConstantsToEqualities(ew.PatternWalker):
    """
    Syntactic sugar to convert datalog rules having constants
    in the head to having equalities in the body.
    """

    @ew.add_match(
        Implication,
        lambda imp: any(
            isinstance(arg, ir.Constant) for arg in imp.consequent.args
        )
        and (imp.antecedent != TRUE),
    )
    def head_constants_to_equalities(self, expression):
        new_equalities = {}
        new_args = tuple()
        for arg in expression.consequent.args:
            if isinstance(arg, ir.Constant):
                new_param = ir.Symbol.fresh()
                new_equalities[new_param] = arg
                arg = new_param
            new_args += (arg,)
        new_consequent = expression.consequent.functor(*new_args)
        new_antecedent = Conjunction(
            tuple(
                [expression.antecedent]
                + [EQ(k, v) for k, v in new_equalities.items()]
            )
        )

        new_implication = Implication(new_consequent, new_antecedent)

        return self.walk(new_implication)


def delegate_to_next_match(walker, expression, skip_action):
    """
    Re-dispatch `expression` through `walker`'s patterns, skipping `skip_action`.

    `skip_action` is the match currently executing. Lets a handler
    that decided not to transform an expression hand it to whichever
    pattern would have matched next, instead of returning it unchanged
    (which would re-trigger its own guard forever) or re-walking it
    (same problem). Shared by every mixin in this package that needs
    this "decline and fall through" behavior -- see also
    `TranslateRegionDestroy._delegate_to_next_match`'s former local
    copy in spatial.py, now using this one.
    """
    for pattern, guard, action in walker.patterns:
        if action is skip_action:
            continue
        if walker.pattern_match(pattern, expression) and (
            guard is None or walker.guard_holds(guard, expression)
        ):
            return action(walker, expression)
    raise NeuroLangPatternMatchingNoMatch(f"No match for {expression}")


class RefuseExpectationMixin(ew.PatternWalker):
    """
    Refuse an ``EXPECT``, a ``PROB`` or a ``MARG`` in the rules of an
    engine without a probabilistic layer, which has no relation to take an
    expectation or a probability of, and a constraint, which it would
    ignore.
    """

    @ew.add_match(
        Implication,
        lambda implication: contains_expectation(implication.antecedent),
    )
    def refuse_expectation(self, implication):
        raise ForbiddenExpressionError(
            "EXPECT needs probabilistic relations and this engine has "
            "none, so an expected value cannot be computed here. For plain "
            "data sum, count or average a value with AGGREGATE, e.g. "
            "ans(total) :- AGGREGATE[](item(x, v) @ sum(v)) = total."
        )

    @ew.add_match(
        Implication,
        lambda implication: contains_probability(implication.antecedent),
    )
    def refuse_probability(self, implication):
        raise ForbiddenExpressionError(
            "PROB, MARG and REL_RISK need probabilistic relations and this "
            "engine has none, so a probability cannot be computed here."
        )

    @ew.add_match(
        Implication(FunctionApplication, ...),
        lambda implication: count_comparison(implication) is not None,
    )
    def refuse_count_comparison(self, implication):
        """The rule that a comparison of two counts has become."""
        self.refuse_probability(implication)

    @ew.add_match(RightImplication)
    def refuse_constraint(self, constraint):
        raise ForbiddenExpressionError(
            "NeurolangDL does not apply constraints. Use NeurolangPDL, or, "
            "if all the variables of the consequent are in the antecedent, "
            "write a rule."
        )


def count_groups(x, event, known, outside):
    """
    The grouping variables ``g`` and the projected ones ``Y`` of
    ``COUNT(x)`` over ``event // known`` in a rule where *outside* are the
    variables occurring outside of it: ``g`` those of the event, and of
    what is known, that occur outside, ``Y`` the other variables of the
    event than ``g`` and ``x``. ``PROB[COUNT(x; event) >= k]`` and
    ``EXPECT[COUNT(x; event)]`` share it.
    """
    free = extract_logic_free_variables(event)
    known_free = (
        extract_logic_free_variables(known) if known is not None else set()
    )
    if not (isinstance(x, Symbol) and x in free) or x in outside:
        raise NeuroLangFrontendException(
            f"COUNT({x}) counts a variable of its event that does not "
            "occur elsewhere in the rule"
        )
    group = tuple(sorted(
        (free | (known_free & outside)) & outside, key=lambda v: v.name
    ))
    return group, free - set(group) - {x}


def join_known_to_counted(x, event, known, outside):
    """
    The event of ``COUNT(x)`` and what is known, sharing no projected variable.

    ``PROB`` reads a variable that both project as one, ``exists(s; a(s, x),
    c(s))`` knowing ``exists(s; c(s))``. ``COUNT(x)`` of ``a(s, x) // c(s)``
    is thus that of ``a(s, x), c(s) // c(t)``, with t a new name of s.
    """
    projected = extract_logic_free_variables(known) - outside
    if x in projected:
        raise NeuroLangFrontendException(
            f"{x.name} is counted by the event, so it cannot be in what is "
            "known: give it another name there"
        )
    if not projected & extract_logic_free_variables(event):
        return event, known
    apart = ReplaceExpressionWalker({v: Symbol.fresh() for v in projected})
    return Conjunction(
        extract_conjuncts(event) + extract_conjuncts(known)
    ), apart.walk(known)


def probability_rule(group, body, known=TRUE):
    """
    The rule ``p(g, PROB(g)) :- body // known``, the probability of *body*
    knowing *known* for each value of the variables *group*, of a fresh
    symbol ``p``: returns ``p`` and the rule. ``PROB[...]``,
    ``PROB[COUNT(x; ...) >= k]``, ``REL_RISK`` and ``EXPECT`` share it.
    """
    p = Symbol.fresh()
    if known != TRUE:
        body = Condition(body, known)
    return p, Implication(p(*group, FunctionApplication(PROB, group)), body)


def has_conjunct(node_class):
    """The guard of a rule whose body has a conjunct of *node_class*."""
    return lambda implication: any(
        isinstance(formula, node_class)
        for formula in implication.unapply()[1].formulas
    )


class NameBrackets(CollapseConjunctionsMixin, ew.ExpressionWalker):
    """
    ``PROB[a(x)] > 0.3`` is ``PROB[a(x)] = p, p > 0.3``: the parser puts a
    statistic, of a fresh result *p*, in the comparison of its value.
    """

    @ew.add_match(
        FunctionApplication(Constant, ...),
        lambda f: any(isinstance(arg, EventStatistic) for arg in f.args),
    )
    def bracket_as_value(self, comparison):
        results = {
            arg: arg.result for arg in comparison.args
            if isinstance(arg, EventStatistic)
        }
        return Conjunction((
            *results, ReplaceExpressionWalker(results).walk(comparison)
        ))


class Aggregate(EventStatistic):
    """
    ``AGGREGATE[g](a(g, x) @ f(x)) = result`` in the body of a rule: *rule*
    is ``F(g, f(x)) :- a(g, x)``, of a fresh ``F``, and `atom` ``F(g, result)``.
    """

    def __init__(self, rule, result):
        self.rule = rule
        self.result = result
        self._symbols = rule._symbols | result._symbols

    @property
    def atom(self):
        *groups, _ = self.rule.consequent.args
        return self.rule.consequent.functor(*groups, self.result)


class AggregatesAsRules(ew.ExpressionWalker):
    """
    ``P(g) :- r(g), AGGREGATE[g](a(g, x) @ sum(x)) = n`` is the rules
    ``F(g, sum(x)) :- a(g, x)`` and ``P(g) :- r(g), F(g, n)``. An ``x`` out
    of the brackets that occurs elsewhere in the rule is refused, but for a
    constant of *symbol_table*, or of the program, ``w := 3``. A rule of the
    AGGREGATE alone is a single one: ``P(g, sum(x)) :- a(g, x)``.
    """

    def __init__(self, symbol_table):
        self.symbol_table = symbol_table
        self.names = set()

    def variables(self, expression):
        return extract_logic_free_variables(expression) - self.names - (
            session_values(expression, self.symbol_table).keys()
        )

    @ew.add_match(Union)
    def program(self, program):
        # when it is only looked at, the session does not have them yet
        self.names |= {
            f.lhs for f in program.formulas if isinstance(f, Statement)
        }
        return Union(chain.from_iterable(
            f.formulas if isinstance(f, Union) else (f,)
            for f in self.walk(program.formulas)
        ))

    @ew.add_match(Implication(FunctionApplication, Conjunction((Aggregate,))))
    def rule_of_an_aggregate(self, rule):
        head, (aggregate,) = rule.consequent, rule.antecedent.formulas
        columns = dict(zip(aggregate.atom.args, aggregate.rule.consequent.args))
        if not (
            1 < len(columns) == len(aggregate.atom.args)
            and {*head.args} == {*columns} == {*self.variables(head)}
        ):
            return self.rule(rule)
        return with_session_values(Implication(
            head.functor(*map(columns.get, head.args)),
            self.walk(aggregate.rule.antecedent),
        ), self.symbol_table)

    @ew.add_match(Implication(..., Conjunction), has_conjunct(Aggregate))
    def rule(self, rule):
        head, body = rule.unapply()
        formulas = tuple(
            f.atom if isinstance(f, Aggregate) else self.walk(f)
            for f in body.formulas
        )
        rules = []
        for i, aggregate in enumerate(body.formulas):
            if isinstance(aggregate, Aggregate):
                self.walk(aggregate.rule.antecedent)  # refuses AGGREGATE
                self.refuse_shared_variables(
                    aggregate, head, formulas[:i] + formulas[i + 1:]
                )
                rules.append(
                    with_session_values(aggregate.rule, self.symbol_table)
                )
        return Union((*rules, rule.apply(head, Conjunction(formulas))))

    @ew.add_match(Query(..., Conjunction), has_conjunct(Aggregate))
    def query(self, query):
        return self.rule(query)

    @ew.add_match(Aggregate)
    def misplaced(self, aggregate):
        raise ForbiddenExpressionError(
            "AGGREGATE must be a conjunct of a rule body: it cannot be under "
            "a negation, a disjunction, an exists or //, nor in a "
            "constraint, in the brackets of PROB or in another AGGREGATE. "
            "Compute it in a rule of its own, m(g, n) :- "
            "AGGREGATE[g](a(g, x) @ count(x)) = n, and use m in the other "
            "rule."
        )

    def refuse_shared_variables(self, aggregate, head, others):
        if isinstance(head, ProbabilisticPredicate):
            head = Conjunction(head.unapply())
        *groups, function = aggregate.rule.consequent.args
        # the one aggregated is a variable, also if a constant has its name
        inside = self.variables(
            Conjunction((aggregate.rule.antecedent, function))
        )
        shared = (inside | {*function.args}) & (
            extract_logic_free_variables(Conjunction(others))
            | (extract_logic_free_variables(head) - {aggregate.result})
        ) - {*groups}
        if shared:
            names = ", ".join(sorted(v.name for v in shared))
            raise ForbiddenExpressionError(
                f"{names} is used inside the parentheses of AGGREGATE and "
                "elsewhere in the rule, but is not in its brackets: add it "
                "to the brackets, for a result for each of its values, or "
                "rename it inside AGGREGATE if it is another variable"
            )


class AnonymousVariables(ew.ExpressionWalker):
    """Name the anonymous variables of an expression alike."""

    @ew.add_match(Symbol, lambda symbol: symbol.is_fresh)
    def anonymous(self, symbol):
        return Symbol("_")


def shared_projections(formulas, outside):
    """
    The variables, none of *outside*, that several statistics of *formulas*
    project or sum, each its own, but those that statistics of one event
    share: a mean and a variance, or an event with and without a condition.
    Events are compared with their anonymous variables made equal.
    """
    events = defaultdict(set)
    for f in formulas:
        if isinstance(f, EventStatistic):
            for variable in extract_logic_free_variables(f) - outside:
                events[variable].add(AnonymousVariables().walk(f.event))
    return {v for v, shared_by in events.items() if len(shared_by) > 1}


def translate_body_nodes(walker, implication, node_class, rules_of):
    """
    The rules of *implication* whose body has conjuncts of *node_class*
    (``EXPECT``, ``PROB``...): for each, the rules ``rules_of`` gives it,
    knowing the variables that occur outside of it (in the head, its
    aggregations included, free in a conjunct of the body that is not a
    statistic, and as the result of one), and the rule with the atom
    ``rules_of`` gives in its place; walked by *walker*.
    """
    implication = with_session_values(implication, walker.symbol_table)
    head = implication.consequent
    formulas = implication.antecedent.formulas
    others = tuple(f for f in formulas if not isinstance(f, node_class))
    outside = set(extract_logic_free_variables(Conjunction((head,) + tuple(
        f for f in others if not isinstance(f, EventStatistic)
    )))) | {
        f.result
        for f in formulas
        if isinstance(f, EventStatistic) and isinstance(f.result, Symbol)
    }
    # those left in *others* are warned of when these are translated
    shared = ", ".join(sorted(v.name for v in (
        shared_projections(formulas, outside)
        - shared_projections(others, outside)
    )))
    if shared:
        rule = (
            "one rule" if head.functor.is_fresh
            else f"the rule for {head.functor.name}"
        )
        warnings.warn(
            f"Several PROB, MARG, EXPECT or REL_RISK of {rule} project "
            f"{shared}, each its own: the rule has {shared} nowhere else. "
            f"Rename {shared} in one of them, or use {shared} in the head "
            "or in another atom to join them.", NeuroLangWarning
        )
    rules, atoms = [], []
    for node in formulas:
        if isinstance(node, node_class):
            new_rules, atom = rules_of(node, outside - {node.result})
            rules += new_rules
            atoms += extract_conjuncts(atom)
    rules.append(Implication(head, Conjunction(others + tuple(atoms))))
    walked = (walker.walk(rule) for rule in rules)
    return tuple(chain.from_iterable(
        rule if isinstance(rule, tuple) else (rule,) for rule in walked
    ))


def count_terms(count):
    """
    The terms ``(c, j)`` of ``P[θ(COUNT(x), k)] = Σ c q(j)``, for *count*
    ``θ(COUNT(x), k)`` and ``q(j)`` the probability of at least ``j`` values.
    """
    _, k = count.args
    if not (isinstance(k, Constant) and isinstance(k.value, int)):
        raise NeuroLangFrontendException(
            f"COUNT is compared to an integer, not {k}"
        )
    terms = {
        ge: ((1, k.value),), gt: ((1, k.value + 1),),
        lt: ((1, 0), (-1, k.value)), le: ((1, 0), (-1, k.value + 1)),
        eq: ((1, k.value), (-1, k.value + 1)),
        ne: ((1, 0), (-1, k.value), (1, k.value + 1)),
    }[count.functor.value]
    return tuple((sign, max(j, 0)) for sign, j in terms)


def both_counts_terms(terms, known_terms):
    """The `count_terms` of two comparisons of the same count that hold
    together: ``N >= i`` and ``N >= j`` is ``N >= max(i, j)``."""
    both = Counter()
    for (c, i), (d, j) in product(terms, known_terms):
        both[max(i, j)] += c * d
    return tuple((c, j) for j, c in both.items() if c) or ((0, 0),)


def is_same_count(x, event, known_x, known, outside):
    """Whether ``COUNT(x) // event`` and ``COUNT(known_x) // known`` are
    equal in each group: the events, but for the counted variable and the
    groups projected, are contained in each other."""
    counted, known_counted = (
        add_existentials_except(e, {v, *count_groups(v, e, None, outside)[0]})
        for v, e in ((x, event), (known_x, known))
    )
    known_counted = ReplaceExpressionWalker({known_x: x}).walk(
        standardise_apart(known_counted)
    )
    # the containment test finds none under some negations
    return (x, event) == (known_x, known) or (
        is_contained(counted, known_counted)
        and is_contained(known_counted, counted)
    )


def count_rules(x, terms, known_terms, event, known, result_var, outside):
    """Rules of ``PROB[COUNT(x; event) θ k // known] = result_var``, for
    the `count_terms` of the comparison.

    With the variables of the event that occur *outside* it as the
    grouping ones g, ``q(j)`` the probability that the event holds
    for at least ``j`` values of ``x``, that of the query with ``j``
    copies of it, for pairwise different values of ``x`` and other
    variables projected in each copy::

        pa_j(g, PROB(g)) :- event(x1), ..., event(xj), x1 != x2, ...

    the result is ``q(k)``, ``q(k + 1)`` or the complements
    ``1 - q(k)``, ``1 - q(k + 1)``, ``q(k) - q(k + 1)``,
    ``1 - q(k) + q(k + 1)``, ``q(j) = 1`` for ``j <= 0``, summed by
    group over tagged terms, so that a missing ``q(j)`` is 0 and that
    equal terms are not merged. Returns the rules and the atom
    ``ex(g, result_var)`` for the body. With *known_terms*, those of a known
    comparison of the same count, the result is the ratio of the two sums.
    """
    group, projected = count_groups(x, event, known, outside)

    max_unlifted = config.getint(
        "PROBABILISTIC_SOLVER", "max_unlifted_count"
    )
    max_conjuncts = config.getint(
        "PROBABILISTIC_SOLVER", "max_count_conjuncts"
    )

    def probability(j):
        if j > max_unlifted and any(
            isinstance(f, Disjunction) and not is_finite_set(f)
            for f in extract_conjuncts(event)
        ):
            raise NeuroLangFrontendException(
                f"COUNT up to {j} values of a disjunction: the lifted "
                "solvers do not plan it, and model counting is "
                f"exponential in the count (at most {max_unlifted})"
            )
        size = j * len(extract_conjuncts(event)) + j * (j - 1) // 2
        if size > max_conjuncts:
            raise NeuroLangFrontendException(
                f"COUNT up to {j} values needs a query of {size} "
                f"conjuncts, more than the {max_conjuncts} that "
                "the lifting handles"
            )
        if j == 0:
            certain = Symbol.fresh()
            if known is None:
                return certain, Implication(certain(Constant(1.0)), TRUE)
            return probability_rule(group, known, known)
        copies, xs = [event], [x]
        for _ in range(j - 1):
            renames = {v: Symbol.fresh() for v in {x} | projected}
            copies.append(ReplaceExpressionWalker(renames).walk(event))
            xs.append(renames[x])
        body = Conjunction(tuple(chain.from_iterable(
            c.formulas if isinstance(c, Conjunction) else (c,)
            for c in copies
        )) + tuple(Constant(ne)(a, b) for a, b in combinations(xs, 2)))
        return probability_rule(
            group, body, TRUE if known is None else known
        )

    # the groups are those with a row of the event; without a group, the
    # worlds without a row count too
    first = 1 if group else 0
    probabilities = {j: probability(j) for j in {
        max(j, first) for _, j in terms + known_terms
    }}
    rules = [rule for _, rule in probabilities.values()]

    def total(terms):
        if len(terms) == 1 and terms[0][1] >= 1:
            return probabilities[terms[0][1]][0]
        weight = Symbol.fresh()
        sources = []
        for sign, j in terms:
            source = probabilities[max(j, first)][0]
            sources.append((
                (source(*group, weight),),
                Constant(mul)(Constant(float(sign)), weight) if j >= 1
                else Constant(float(sign))
            ))
        new_rules, sum_symbol = sum_rules(group, sources)
        rules.extend(new_rules)
        return sum_symbol

    if not known_terms:
        return rules, total(terms)(*group, result_var)
    ratio, n, d, r = (Symbol.fresh() for _ in range(4))
    minimum = config.getfloat(
        "PROBABILISTIC_SOLVER", "min_condition_probability"
    )
    rules.append(Implication(ratio(*group, r), Conjunction((
        total(terms)(*group, n), total(known_terms)(*group, d),
        Constant(gt)(d, Constant(minimum)),
        Constant(eq)(r, Constant(truediv)(n, d)),
    ))))
    return rules, ratio(*group, result_var)


def sum_rules(group, terms):
    """Rules of ``total(g, sum(v))``, the sum by group of the values of
    ``terms``, each a pair of body atoms and the expression of its
    value. The terms are tagged by their index, so that equal values
    are not merged, and a term without a row for a group adds 0 to it.
    Returns the rules and ``total``.
    """
    value, tag = Symbol.fresh(), Symbol.fresh()
    terms_symbol, sum_symbol = Symbol.fresh(), Symbol.fresh()
    rules = [
        Implication(
            terms_symbol(*group, tag, value),
            Conjunction(body + (
                Constant(eq)(value, expression),
                Constant(eq)(tag, Constant(index)),
            ))
        )
        for index, (body, expression) in enumerate(terms)
    ]
    rules.append(Implication(
        sum_symbol(
            *group, AggregationApplication(Symbol("sum"), (value,))
        ),
        Conjunction((terms_symbol(*group, tag, value),))
    ))
    return rules, sum_symbol


def probability_rules(probability, outside):
    """
    The rule of ``PROB[event // known] = p`` (or ``MARG``), with the
    variables ``g`` of the event, and of what is known, that occur
    *outside* it: ``pa(g, PROB(g)) :- event // known``. Returns the rule
    and the atom ``pa(g, p)``.
    """
    event, known = probability.event, probability.known
    if isinstance(event, Conjunction) and len(event.formulas) == 1:
        event = event.formulas[0]
    if isinstance(event, (
        FunctionApplication, Conjunction, Disjunction, Negation,
        ExistentialPredicate,
    )):
        variables = tuple(extract_logic_free_variables(event))
    else:
        raise NeuroLangFrontendException(
            f"PROB and MARG cannot be applied to {event}"
        )
    if known != TRUE:
        variables = tuple(
            extract_logic_free_variables(event)
            | extract_logic_free_variables(known)
        )
    elif not isinstance(event, Disjunction) and not (
        isinstance(event, Conjunction) and len(event.formulas) > 1
    ):
        event = Conjunction((event,))
    group = tuple(v for v in variables if v in outside)
    pa, rule = probability_rule(group, event, known)
    return [rule], pa(*group, probability.result)


def count_probability_rules(probability, outside):
    """The rules of ``PROB[COUNT(x; event) θ k // known] = p``, by
    `count_rules`."""
    event = probability.event
    (x,) = probability.count.args[0].args
    known = None if probability.known == TRUE else probability.known
    terms, known_terms = count_terms(probability.count), ()
    if isinstance(known, Condition):
        known_count, known_event = known.unapply()
        if not is_same_count(
            x, event, *known_count.args[0].args, known_event, outside
        ):
            raise NeuroLangFrontendException(
                "the count after // must be of the event counted before it: "
                "write the event as it is before //; that another event "
                "holds for some y, COUNT(y; b(y)) >= 1, is // exists(y; b(y)), "
                "and for two values // exists(y, z; b(y), b(z), (y != z))"
            )
        known, known_terms = None, count_terms(known_count)
        terms = both_counts_terms(terms, known_terms)
    elif known is not None:
        event, known = join_known_to_counted(x, event, known, outside)
    rules, atom = count_rules(
        x, terms, known_terms, event, known, probability.result, outside
    )
    if len(rules) == 1:  # it is a PROB, not a sum of them
        return rules, atom
    # what has probability 0 has no row, as with PROB
    return rules, Conjunction((
        atom, Constant(gt)(probability.result, Constant(0.))
    ))


def relative_risk_rules(relative_risk, outside):
    """Rules of ``REL_RISK[a // b] = result_var``, the relative risk
    ``P(a | b) / P(a | not b)``, of the node *relative_risk*.

    With the variables of the events that occur *outside* them as the
    groups g, and ``P(a and not b) = P(a) - P(a and b)``, which leaves
    no negation to lift::

        pa(g, PROB(g)) :- a      pb(g, PROB(g)) :- b
        pab(g, PROB(g)) :- a, b
        rr = P(a and b) (1 - P(b)) / ((P(a) - P(a and b)) P(b))

    PROB drops the groups of probability 0: the groups are those of
    ``pa`` joined with ``pb`` (without them the ratio is 0 / 0, or
    undefined as P(b) = 0), and ``P(a and b)`` is read as 0 where
    ``pab`` has no row, by a sum over tagged terms. No row is given
    where P(b) = 1 or P(a and not b) = 0, the ratio being undefined or
    infinite. Returns the rules and the atom ``rr(g, result_var)``.
    """
    a, b = relative_risk.event, relative_risk.given
    result_var = relative_risk.result
    free_a, free_b = (extract_logic_free_variables(e) for e in (a, b))
    if (free_a & free_b) - outside:
        raise NeuroLangFrontendException(
            "REL_RISK compares events that share no projected variable: "
            f"{sorted(v.name for v in (free_a & free_b) - outside)} "
            "must occur elsewhere in the rule, or be renamed apart"
        )
    groups = [
        tuple(sorted(free & outside, key=lambda v: v.name))
        for free in (free_a, free_b, free_a | free_b)
    ]
    group_a, group_b, group = groups

    (pa, rule_a), (pb, rule_b), (pab, rule_ab) = (
        probability_rule(group_a, Conjunction(extract_conjuncts(a))),
        probability_rule(group_b, Conjunction(extract_conjuncts(b))),
        probability_rule(
            group, Conjunction(extract_conjuncts(a) + extract_conjuncts(b))
        ),
    )
    wa, wb, wab, joint, difference, result = (
        Symbol.fresh() for _ in range(6)
    )
    rules, total = sum_rules(group, [
        ((pa(*group_a, wa), pb(*group_b, wb)), Constant(0.0)),
        ((pab(*group, wab),), wab),
    ])
    ratio = Symbol.fresh()
    rules.append(Implication(
        ratio(*group, result),
        Conjunction((
            pa(*group_a, wa), pb(*group_b, wb), total(*group, joint),
            Constant(lt)(wb, Constant(1.0)),
            Constant(eq)(difference, Constant(sub)(wa, joint)),
            Constant(gt)(difference, Constant(0.0)),
            Constant(eq)(result, Constant(truediv)(
                Constant(mul)(joint, Constant(sub)(Constant(1.0), wb)),
                Constant(mul)(difference, wb)
            )),
        ))
    ))
    return [rule_a, rule_b, rule_ab] + rules, ratio(*group, result_var)


class CountNodeRules(ew.PatternWalker):
    """
    The rules of a ``ProbabilityOfCount`` node and the atom of its result,
    *outside* being the variables that occur outside of the node.
    """

    def __init__(self, outside):
        self.outside = outside

    @ew.add_match(ProbabilityOfCount(
        FunctionApplication(..., (..., Condition)), ..., ..., ...
    ))
    def two_counts(self, probability):
        """
        Rules of ``PROB[COUNT(x; a) θ COUNT(y; b) // c] = p``, the
        probability, knowing ``c``, of the worlds where the number of values
        of ``x`` for which ``a`` holds compares to that of ``y`` for which
        ``b`` does.

        Each event is a rule of its own, and the last one compares them::

            a'(g_a, x) :- a       b'(g_b, y) :- b
            p(g, PROB(g)) :- a'(g_a, x), b'(g_b, y), θ(x, y) // c

        ``g_a`` and ``g_b`` being the variables of each that occur *outside*,
        ``g`` those and the ones of ``c``. The last rule is a conditional
        query as any other, whose event has a
        :class:`~nl_core.probabilistic.expressions.CountComparison`: the
        solvers read it, the body is not a conjunction of events, but names
        them (:mod:`nl_core.probabilistic.count_comparison`). Projecting the
        other variables of an event is the definition of a count of distinct
        values.
        As with one count, a projected variable of ``a`` that ``c`` has too is
        one: ``a`` is then ``a, c``, knowing ``c``. Returns the rules and the
        atom ``p(g, result_var)``.
        """
        first, second = probability.count.args
        second, second_event = second.unapply()
        known = probability.known
        if isinstance(known, Condition):
            raise NeuroLangFrontendException(
                "a comparison of two counts knows no count after //, but an "
                "event, as in "
                "PROB[COUNT(x; a(x)) > COUNT(y; b(y)) // c(z)] = p"
            )
        group = set(extract_logic_free_variables(known)) & self.outside
        rules, atoms, values = [], [], []
        counted = (first, probability.event), (second, second_event)
        for count, event in counted:
            (x,) = count.args
            if known != TRUE:
                # *known* keeps its names, for the other count and its part
                event, _ = join_known_to_counted(
                    x, event, known, self.outside
                )
            of_event, _ = count_groups(x, event, None, self.outside)
            group |= set(of_event)
            # each atom ends with a variable of its own, that θ names
            predicate, value = Symbol.fresh(), Symbol.fresh()
            rules.append(Implication(predicate(*of_event, x), event))
            atoms.append(predicate(*of_event, value))
            values.append(value)
        atoms.append(
            CountComparison(probability.count.functor, tuple(values))
        )
        p, rule = probability_rule(
            tuple(sorted(group, key=lambda v: v.name)),
            Conjunction(tuple(atoms)), known
        )
        atom = p(*rule.consequent.args[:-1], probability.result)
        return rules + [rule], atom

    @ew.add_match(ProbabilityOfCount)
    def count_and_integer(self, probability):
        return count_probability_rules(probability, self.outside)


class TranslateProbabilityMixin(ew.PatternWalker):
    """
    Translate a rule with ``PROB[a // c] = p`` (or ``MARG``) or
    ``PROB[COUNT(x; a) θ k // c] = p`` in its body.

    The variables ``g`` of ``a`` (and of ``c``) that occur elsewhere in the
    rule are its grouping variables, the others are projected: the rule

        P(g, p) :- B(g) & PROB[a(g, y) // c(g)] = p

    is translated to

        F(g, PROB(g)) :- a(g, y) // c(g)
        P(g, p) :- B(g) & F(g, p)

    the definition of ``PROB`` in a head. ``PROB[COUNT(x; a) θ k] = p`` is
    the sum, by group, of the probabilities that ``a`` holds for at least
    ``j`` pairwise different values of ``x`` (`count_rules`), and
    ``REL_RISK[a // b] = r`` the ratio of the probabilities of ``a``, ``b``
    and of both (`relative_risk_rules`).
    """

    @ew.add_match(Implication(..., Conjunction), has_conjunct(Probability))
    def rewrite_probability(self, implication):
        return translate_body_nodes(
            self, implication, Probability, probability_rules
        )

    @ew.add_match(
        Implication(..., Conjunction), has_conjunct(ProbabilityOfCount)
    )
    def rewrite_probability_of_count(self, implication):
        return translate_body_nodes(
            self, implication, ProbabilityOfCount,
            lambda node, outside: CountNodeRules(outside).walk(node),
        )

    @ew.add_match(Implication(..., Conjunction), has_conjunct(RelativeRisk))
    def rewrite_relative_risk(self, implication):
        return translate_body_nodes(
            self, implication, RelativeRisk, relative_risk_rules
        )


class TranslateProbability(TranslateProbabilityMixin, ew.ExpressionWalker):
    """`TranslateProbabilityMixin` on rules out of a program, with the
    constants of *symbol_table*."""

    def __init__(self, symbol_table):
        self.symbol_table = symbol_table


class TranslateExpectationMixin(ew.PatternWalker):
    """
    Translate a rule with ``EXPECT[f; a // c] = e`` in its body: the
    expected value of ``f`` summed over the answers of the event ``a``.

    The variables of ``a`` that occur elsewhere in the rule are its grouping
    variables ``g``, the others ``x`` are summed, and the expectation is
    the sum over ``x`` of ``f * p``, ``p`` the probability, knowing ``c``,
    of the answer ``(g, x)``, by linearity of the expectation. The rule

        P(g, e) :- B(g) & EXPECT[f(g, x); a(g, x)] = e

    is translated to

        F1(g, x, PROB(g, x)) :- a(g, x)
        F2(g, sum(v)) :- F1(g, x, p) & (v == f(g, x) * p)
        P(g, e) :- B(g) & F2(g, e)

    and, for ``EXPECT_NORM``, ``F2(g, sum(v), sum(p))`` is divided,
    ``e == n / d``, when ``d > 0``.

    ``EXPECT[COUNT(x; a(g, x, Y))] = e`` is
    ``EXPECT[1; exists(Y; a(g, x, Y))] = e``: the other variables ``Y`` of
    the event than ``g`` and ``x`` are projected, and the sum over ``x`` of
    the probabilities of the indicators of ``exists Y a(g, x, Y)`` is the
    expected number of ``x``, by linearity of the expectation.
    """

    @ew.add_match(Implication(..., Conjunction), has_conjunct(Expectation))
    def rewrite_expectation(self, implication):
        return translate_body_nodes(
            self, implication, Expectation, self._expectation_rules
        )

    @staticmethod
    def _expectation_rules(expectation, outside):
        f, event, known = (
            expectation.function, expectation.event, expectation.known
        )
        if isinstance(f, FunctionApplication) and f.functor is COUNT:
            if expectation.normalised.value:
                raise NeuroLangFrontendException(
                    "EXPECT_NORM[COUNT(x; event)] is 1 whenever the event "
                    "can hold: the count divided by itself. Use "
                    "EXPECT[COUNT(x; event)] for the expected number of "
                    "values of x."
                )
            event, known = join_known_to_counted(
                *f.args, event, known, outside
            )
            _, projected = count_groups(*f.args, event, known, outside)
            for y in sorted(projected, key=lambda v: v.name, reverse=True):
                event = ExistentialPredicate(y, event)
            f = Constant(1)
        variables = extract_logic_free_variables(event)
        # a group that only what is known has is a group all the same
        variables |= extract_logic_free_variables(known) & outside
        unbound = extract_logic_free_variables(f) - variables
        if contains_expectation(event) or contains_expectation(known):
            raise ForbiddenExpressionError(
                "EXPECT cannot be inside the event of another EXPECT, which "
                "must be a probabilistic query. Compute each EXPECT in a "
                "rule of its own, m(e) :- EXPECT[x; a(x)] = e, and "
                "combine their results in a rule that reads them."
            )
        if not variables:
            raise ForbiddenExpressionError(
                "The event of EXPECT has no variable to sum over: write it "
                "with the variable of the answers to sum, e.g. "
                "EXPECT[1; a(x)] = n, or use PROB[a('c')] = p for the "
                "probability of a closed event."
            )
        if unbound:
            raise ForbiddenExpressionError(
                "EXPECT sums f over the answers of its event, so the event "
                "must bind every variable of f: f uses "
                f"{', '.join(repr(v.name) for v in sorted(unbound, key=lambda v: v.name))}"
                ", which the event does not bind. Add an atom that binds "
                "it to the event, e.g. EXPECT[x + z; a(x), b(x, z)] = e."
            )
        variables = tuple(sorted(variables, key=lambda v: v.name))
        group = tuple(v for v in variables if v in outside)
        tied = ", ".join(sorted(v.name for v in (
            extract_logic_free_variables(event)
            & extract_logic_free_variables(known)
        ) - outside))
        if tied:
            warnings.warn(
                f"{tied} is summed by EXPECT and is also in what is known: "
                "each term is conditioned on its own value, and their sum is "
                "not the expected value knowing that one of them holds. For "
                "that, give the variables of what is known other names, and "
                "write its probabilistic choice in the event too.",
                NeuroLangWarning,
            )
        pa, rule = probability_rule(variables, event, known)
        ex, p, v = (Symbol.fresh() for _ in range(3))
        rules = [rule]
        weighted = Conjunction((
            pa(*variables, p), Constant(op.eq)(v, Constant(op.mul)(f, p))
        ))
        total = AggregationApplication(Symbol("sum"), (v,))
        result = expectation.result
        if not expectation.normalised.value:
            rules.append(Implication(ex(*group, total), weighted))
            return rules, ex(*group, result)
        sums, n, d = Symbol.fresh(), Symbol.fresh(), Symbol.fresh()
        rules += [
            Implication(
                sums(
                    *group, total, AggregationApplication(Symbol("sum"), (p,))
                ),
                weighted,
            ),
            Implication(
                ex(*group, result),
                Conjunction((
                    sums(*group, n, d),
                    Constant(op.gt)(d, Constant(0.)),
                    Constant(op.eq)(result, Constant(op.truediv)(n, d)),
                )),
            ),
        ]
        return rules, ex(*group, result)


class TranslateProbabilisticQueryMixin(ew.PatternWalker):

    @ew.add_match(
        Implication(..., Conjunction),
        lambda impl: order_conjunction_by_shared_variables(
            impl.antecedent.formulas
        ) != impl.antecedent.formulas,
    )
    def order_conjunction_for_join(self, impl):
        """
        Order implication-conjunction bodies to avoid cross products.

        Relational algebra plans evaluate a conjunction as a left-deep
        natural join in atom order; joining two atoms that share no
        variable first materialises their cross product.  The order is
        only changed when the current one contains such a cross product
        (see ``conjunction_needs_reordering``), so already-efficient
        conjunctions are left untouched and handled by the other rules.
        """
        return self.walk(
            impl.apply(
                impl.consequent,
                Conjunction(
                    order_conjunction_by_shared_variables(
                        impl.antecedent.formulas
                    )
                ),
            )
        )

    @ew.add_match(Implication(..., Condition(ExistentialPredicate(..., ...), ...)))
    def lift_ep_from_conditioned(self, impl):
        condition = impl.antecedent
        ep = condition.conditioned
        if ep.head in condition.conditioning._symbols:
            fresh_var = Symbol[ep.head.type].fresh()
            fresh_ep = ReplaceSymbolWalker({ep.head.name: fresh_var}).walk(ep)
            lifted_ep = fresh_ep
        else:
            lifted_ep = ep
        lifted = ExistentialPredicate(
            lifted_ep.head,
            Condition(lifted_ep.body, condition.conditioning)
        )
        return self.walk(Implication(impl.consequent, lifted))

    @ew.add_match(Implication(..., Condition(..., ExistentialPredicate(..., ...))))
    def lift_ep_from_conditioning(self, impl):
        condition = impl.antecedent
        ep = condition.conditioning
        if ep.head in condition.conditioned._symbols:
            fresh_var = Symbol[ep.head.type].fresh()
            fresh_ep = ReplaceSymbolWalker({ep.head.name: fresh_var}).walk(ep)
            lifted_ep = fresh_ep
        else:
            lifted_ep = ep
        lifted = ExistentialPredicate(
            lifted_ep.head,
            Condition(condition.conditioned, lifted_ep.body)
        )
        return self.walk(Implication(impl.consequent, lifted))

    @ew.add_match(
        Implication(
            ..., FunctionApplication(Constant[typing.Any](op.floordiv), ...)
        )
    )
    def conditional_query(self, implication):
        new_implication = Implication(
            implication.consequent, Condition(*implication.antecedent.args)
        )
        if not (
            any(
                isinstance(arg, ProbabilisticQuery)
                or (
                    get_generic_type(type(arg)) is FunctionApplication
                    and arg.functor == PROB
                )
                for arg in new_implication.consequent.args
            )
        ):
            raise ForbiddenExpressionError(
                "Missing probabilistic term in consequent's head"
            )
        if (
            sum(
                isinstance(arg, ProbabilisticQuery)
                for arg in new_implication.consequent.args
            )
            > 1
        ):
            raise ForbiddenExpressionError(
                "Can only contain one probabilistic term in consequent's head"
            )
        return self.walk(new_implication)

    @ew.add_match(
        Implication,
        lambda implication: isinstance(
            implication.consequent, FunctionApplication
        )
        and any(
            get_generic_type(type(arg)) is FunctionApplication
            and arg.functor == PROB
            for arg in implication.consequent.args
        ),
    )
    def within_language_prob_query(self, implication):
        implication = with_values_in_head(implication, self.symbol_table)
        csqt_args = tuple()
        for arg in implication.consequent.args:
            if (
                get_generic_type(type(arg)) is FunctionApplication
                and arg.functor == PROB
            ):
                arg = ProbabilisticQuery(*arg.unapply())
            csqt_args += (arg,)
        consequent = implication.consequent.functor(*csqt_args)
        return self.walk(Implication(consequent, implication.antecedent))

    @ew.add_match(
        Implication(FunctionApplication, ...),
        lambda implication: is_within_language_prob_query(implication)
        and (
            len(set(implication.consequent.args))
            < len(implication.consequent.args)
            or any(
                isinstance(arg, Constant)
                for arg in implication.consequent.args
            )
        ),
    )
    def probability_beside_a_constant(self, implication):
        return tuple(map(self.walk, self.probability_apart(implication)))

    @classmethod
    def probability_apart(cls, implication):
        """
        Translate ``P('a', x, x, PROB(x)) :- Q(x)``, whose constant is no
        variable of the event and whose ``x`` is a single one, to the
        equivalent

            F(x, PROB(x)) :- Q(x)
            P('a', x, x, p) :- F(x, p)
        """
        head = implication.consequent
        variables = Symbol.fresh()(*dict.fromkeys(
            ProbabilisticQuery(PROB, tuple(
                v for v in arg.args if not isinstance(v, Constant)
            )) if isinstance(arg, ProbabilisticQuery) else arg
            for arg in head.args if not isinstance(arg, Constant)
        ))
        p = Symbol.fresh()
        return (
            Implication(variables, implication.antecedent),
            Implication(
                cls._replace_prob_query_arg_by_var(head, p),
                cls._replace_prob_query_arg_by_var(variables, p),
            ),
        )

    @ew.add_match(
        Implication(..., Condition),
        # without PROB in the head, the program refuses it
        lambda implication: any(
            isinstance(arg, ProbabilisticQuery)
            for arg in implication.consequent.args
        ),
    )
    def rewrite_conditional_query(self, impl):
        """
        Translate an expression of the form
            P(x, y, z) :- Q(x) & R(y) // T(z)

        to its equivalent expression
            F1(x, y, z, PROB) :- Q(x) & R(y) &T(z)
            F2(z, PROB) :- T(z)
            P(x, y, z, p) :- F1(x, y, z, p1) & F2(z, p2) & (p == p1 / p2)
        """
        left = impl.antecedent.conditioned
        right = impl.antecedent.conditioning

        head_args = extract_logic_free_variables(impl.consequent)
        num_head = AdornedSymbol(
            impl.consequent.functor, "cond_num", None
        )(*impl.consequent.args)
        num_body = conjunct_formulas(left, right)
        new_num = self.walk(
            Implication(
                num_head,
                num_body,
            )
        )

        new_denum_args = extract_logic_free_variables(right) & head_args
        new_denum_prob_arg = ProbabilisticQuery(PROB, tuple(new_denum_args))
        new_denum_args.add(new_denum_prob_arg)
        denum_head = AdornedSymbol(
            impl.consequent.functor, CONDITION_ADORNMENT, None
        )(*new_denum_args)
        new_denum = self.walk(
            Implication(denum_head, right)
        )

        p = Symbol.fresh()
        p1 = Symbol.fresh()
        p2 = Symbol.fresh()
        new_impl = self.walk(
            Implication(
                self._replace_prob_query_arg_by_var(impl.consequent, p),
                Conjunction(
                    (
                        self._replace_prob_query_arg_by_var(
                            num_head, p1
                        ),
                        self._replace_prob_query_arg_by_var(
                            denum_head, p2
                        ),
                        EQ(
                            p,
                            Constant(op.truediv)(p1, p2),
                        ),
                    )
                ),
            )
        )

        return (new_num, new_denum, new_impl)

    @staticmethod
    def _replace_prob_query_arg_by_var(expr, var):
        new_args = tuple(
            arg if not isinstance(arg, ProbabilisticQuery) else var
            for arg in expr.args
        )
        return expr.functor(*new_args)


class TranslateQueryBasedProbabilisticFactMixin(ew.PatternWalker):
    """
    Translate an expression of the form

        (P @ y)(x) :- Q(x)

    to its equivalent query-based probabilistic fact

        P(x) : y :- Q(x)

    This is useful when the rule was defined at the frontend level using the
    sugar syntax `(P @ y)[x] = Q[x]`.

    """

    @ew.add_match(
        Implication(
            FunctionApplication(
                FunctionApplication(
                    Constant[Callable[[Any, Any], Any]](op.matmul),
                    ...,
                ),
                ...,
            ),
            ...,
        ),
    )
    def query_based_probfact_wannabe(self, impl):
        pred_symb, probability = impl.consequent.functor.args
        body = pred_symb(*impl.consequent.args)
        new_consequent = ProbabilisticFact(probability, body)
        return self.walk(Implication(new_consequent, impl.antecedent))

    @ew.add_match(
        Implication(
            FunctionApplication(
                FunctionApplication(
                    Constant[Callable[[Any, Any], Any]](op.xor),
                    ...,
                ),
                ...,
            ),
            ...,
        ),
    )
    def query_based_probchoice_wannabe(self, impl):
        pred_symb, probability = impl.consequent.functor.args
        body = pred_symb(*impl.consequent.args)
        new_consequent = ProbabilisticChoice(probability, body)
        return self.walk(Implication(new_consequent, impl.antecedent))
