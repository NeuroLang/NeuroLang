"""
Set of syntactic sugar processors at the intermediate level.
"""

import operator as op
import typing
from typing import AbstractSet, Any, Callable, DefaultDict

from nl_expr import expression_walker as ew
from nl_expr import expressions as ir
from nl_core.datalog.expression_processing import (
    conjunct_formulas,
    conjunction_needs_reordering,
    extract_logic_atoms,
    extract_logic_free_variables,
    order_conjunction_by_shared_variables,
)
from nl_core.datalog.expressions import (
    AdornedSymbol,
    AggregationApplication,
)
from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NeuroLangFrontendException,
    SymbolNotFoundError,
)
from nl_expr.expression_pattern_matching import NeuroLangPatternMatchingNoMatch
from nl_expr.expression_walker import (
    ReplaceExpressionWalker,
    ReplaceSymbolWalker,
)
from nl_core.utils.relational_algebra_set import count_distinct
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import TRUE, Conjunction, Implication, ExistentialPredicate
from nl_expr.logic.transformations import ExtractBoundVariables
from nl_core.probabilistic.expressions import (
    PROB,
    Condition,
    Expectation,
    ProbabilisticFact,
    ProbabilisticChoice,
    ProbabilisticQuery,
    contains_expectation,
)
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
            guard is None or guard(expression)
        ):
            return action(walker, expression)
    raise NeuroLangPatternMatchingNoMatch(f"No match for {expression}")


class RefuseExpectationMixin(ew.PatternWalker):
    """
    Refuse an ``EXPECT`` in the rules of an engine without a
    probabilistic layer, which has no relation to take an expectation of.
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


# The function of EXPECT[COUNT(x) | event], the number of values of x: the
# constant of the aggregation ``count``, as in AGGREGATE and SQUALL
COUNT = Constant(count_distinct)


def keyword_function(f):
    """The function of an EXPECT: ``COUNT`` is the constant `COUNT`."""
    if isinstance(f, FunctionApplication) and f.functor == Symbol("COUNT"):
        return COUNT(*f.args)
    return f


def count_groups(x, event, known, outside):
    """
    The grouping variables ``g`` and the projected ones ``Y`` of
    ``COUNT(x)`` over ``event // known`` in a rule where *outside* are the
    variables occurring outside of it: ``g`` those of the event, and of
    what is known, that occur outside, ``Y`` the other variables of the
    event than ``g`` and ``x``. ``PROB[COUNT(x) >= k | event]`` and
    ``EXPECT[COUNT(x) | event]`` share it.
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
    projected = free - set(group) - {x}
    if known_free & ({x} | projected):
        raise NeuroLangFrontendException(
            "the variables of what is known are those of the groups: "
            f"{sorted(v.name for v in known_free & ({x} | projected))}"
            " are projected or counted by the event"
        )
    return group, projected


def probability_rule(group, body, known=TRUE):
    """
    The rule ``p(g, PROB(g)) :- body // known``, the probability of *body*
    knowing *known* for each value of the variables *group*, of a fresh
    symbol ``p``: returns ``p`` and the rule. ``PROB[...]``,
    ``PROB[COUNT(x) >= k | ...]``, ``REL_RISK`` and ``EXPECT`` share it.
    """
    p = Symbol.fresh()
    if known != TRUE:
        body = Condition(body, known)
    return p, Implication(p(*group, FunctionApplication(PROB, group)), body)


class TranslateExpectationMixin(ew.PatternWalker):
    """
    Translate a rule with ``EXPECT[f | a // c] = e`` in its body: the
    expected value of ``f`` summed over the answers of the event ``a``.

    The variables of ``a`` that occur elsewhere in the rule are its grouping
    variables ``g``, the others ``x`` are summed, and the expectation is
    the sum over ``x`` of ``f * p``, ``p`` the probability, knowing ``c``,
    of the answer ``(g, x)``, by linearity of the expectation. The rule

        P(g, e) :- B(g) & EXPECT[f(g, x) | a(g, x)] = e

    is translated to

        F1(g, x, PROB(g, x)) :- a(g, x)
        F2(g, sum(v)) :- F1(g, x, p) & (v == f(g, x) * p)
        P(g, e) :- B(g) & F2(g, e)

    and, for ``EXPECT_NORM``, ``F2(g, sum(v), sum(p))`` is divided,
    ``e == n / d``, when ``d > 0``.

    ``EXPECT[COUNT(x) | a(g, x, Y)] = e`` is
    ``EXPECT[1 | exists(Y; a(g, x, Y))] = e``: the other variables ``Y`` of
    the event than ``g`` and ``x`` are projected, and the sum over ``x`` of
    the probabilities of the indicators of ``exists Y a(g, x, Y)`` is the
    expected number of ``x``, by linearity of the expectation.
    """

    @ew.add_match(
        Implication(..., Conjunction),
        lambda implication: any(
            isinstance(formula, Expectation)
            for formula in implication.antecedent.formulas
        ),
    )
    def rewrite_expectation(self, implication):
        head = implication.consequent
        formulas = implication.antecedent.formulas
        others = tuple(f for f in formulas if not isinstance(f, Expectation))
        outside = {
            arg
            for atom in (head,) + others
            if isinstance(atom, FunctionApplication)
            for arg in atom.args
            if isinstance(arg, Symbol)
        }
        rules, atoms = [], []
        for expectation in formulas:
            if isinstance(expectation, Expectation):
                new_rules, atom = self._expectation_rules(
                    expectation, outside - {expectation.result}
                )
                rules += new_rules
                atoms.append(atom)
        rules.append(Implication(head, Conjunction(others + tuple(atoms))))
        return tuple(self.walk(rule) for rule in rules)

    @staticmethod
    def _expectation_rules(expectation, outside):
        f, event, known = (
            expectation.function, expectation.event, expectation.known
        )
        if isinstance(f, FunctionApplication) and f.functor == COUNT:
            if len(f.args) != 1:
                raise NeuroLangFrontendException(
                    "EXPECT[COUNT(x) | event] counts the values of a single "
                    f"variable, not {f}"
                )
            if expectation.normalised.value:
                raise NeuroLangFrontendException(
                    "EXPECT_NORM[COUNT(x) | event] is 1 whenever the event "
                    "can hold: the count divided by itself. Use "
                    "EXPECT[COUNT(x) | event] for the expected number of "
                    "values of x."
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
                "rule of its own, m(e) :- EXPECT[x | a(x)] = e, and "
                "combine their results in a rule that reads them."
            )
        if not variables:
            raise ForbiddenExpressionError(
                "The event of EXPECT has no variable to sum over: write it "
                "with the variable of the answers to sum, e.g. "
                "EXPECT[1 | a(x)] = n, or use PROB[a('c')] = p for the "
                "probability of a closed event."
            )
        if unbound:
            raise ForbiddenExpressionError(
                "EXPECT sums f over the answers of its event, so the event "
                "must bind every variable of f: f uses "
                f"{', '.join(repr(v.name) for v in sorted(unbound, key=lambda v: v.name))}"
                ", which the event does not bind. Add an atom that binds "
                "it to the event, e.g. EXPECT[x + z | a(x), b(x, z)] = e."
            )
        variables = tuple(sorted(variables, key=lambda v: v.name))
        group = tuple(v for v in variables if v in outside)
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
        other_side = condition.conditioning
        other_bound = ExtractBoundVariables().walk(other_side)
        if ep.head in other_bound:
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
        other_side = condition.conditioned
        other_bound = ExtractBoundVariables().walk(other_side)
        if ep.head in other_bound:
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
        Implication(..., Condition),
        lambda implication: len(
            extract_logic_free_variables(implication.consequent)
            & extract_logic_free_variables(implication.antecedent.conditioning)
        )
        >= 0,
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
            impl.consequent.functor, "cond_den", None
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

    def _replace_prob_query_arg_by_var(self, expr, var):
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
