r"""
Query Builder Datalog
=====================
Complements QueryBuilderBase with query capabilities,
as well as Region and Neurosynth capabilities
"""
import re
import warnings
from collections import Counter, defaultdict
from nl_core.datalog.constant_restriction import restrict_to_constants_used
from nl_core.datalog.magic_sets import (
    magic_rewrite,
    order_rules_definitions_first,
)
from nl_core.datalog.transitive_closure import on_demand_closures
from nl_expr.config import config
from nl_core.datalog.range_restriction import (
    check_range_restriction,
    resolve_function,
    unbound_head_variables_error,
)
from nl_expr.exceptions import (
    ForbiddenDisjunctionError,
    ForbiddenExpressionError,
    NeuroLangWarning,
    UnsupportedProgramError,
)
from nl_expr.exceptions import UnboundVariablesError
from typing import (
    AbstractSet,
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)
from reprlib import repr as short_repr
from uuid import uuid1

import pandas as pd

from nl_expr import expression_walker as ew
from nl_expr.logic.expression_processing import (
    extract_conjuncts,
    extract_logic_atoms,
    extract_logic_free_variables,
)

from nl_core import datalog
from nl_core.datalog.aggregation import computes_a_value
from nl_expr import expressions as ir
from nl_expr import logic
from nl_core.datalog.chase import Chase
from nl_core.datalog.constraints_representation import RightImplication
from nl_core.datalog.exceptions import (
    InvalidMagicSetError,
    NewRecursionInMagicSetsRewriteError,
    NoConstantPredicateFoundError,
)
from nl_core.datalog.expression_processing import (
    EQ,
    is_value,
    remove_conjunction_duplicates,
    session_values,
    stratify,
    TranslateToDatalogSemantics,
    reachable_code,
)
from nl_core.datalog.expressions import predicate_identity
from nl_expr.logic.transformations import RemoveTrivialOperations
from nl_expr.type_system import Unknown
from nl_core.utils.relational_algebra_set import (
    NamedRelationalAlgebraFrozenSet,
    RelationalAlgebraFrozenSet,
)
from nl_core.datalog.pretty_printer import DatalogPrettyPrinter
from nl_core.probabilistic.expressions import PROB, ProbabilisticPredicate
from .resampling import uses_resampling
from .datalog.quantified_names import warn_reused_quantified_names
from .datalog.standard_syntax import (
    documentation_command,
    parser as datalog_parser,
    query_name,
)
from .query_resolution import NeuroSynthMixin, QueryBuilderBase, RegionMixin
from nl_core.datalog import DatalogProgram
from nl_core.probabilistic.expressions import Condition
from nl_core.datalog.wrapped_collections import (
    WrappedRelationalAlgebraFrozenSet,
)
from . import query_resolution_expressions as fe
from .datalog.sugar import Aggregate
from .datalog.sugar.tuples import DesugarTuples, computed_terms
from .datalog.syntax_preprocessing import (
    probabilities_as_rules, rule_to_datalog,
)
from .show_ra import (
    generated_query_symbol,
    print_deterministic_ra_plan,
    show_ra_options,
)

__all__ = ["QueryBuilderDatalog"]


class NamesOfRules(ew.ExpressionWalker):
    """
    Collect the names that the rule walked uses for predicates, those of
    its atoms, and for variables, its other symbols.
    """

    def __init__(self):
        self.predicates = set()
        self.variables = set()
        self._in_term = False

    @ew.add_match(ir.FunctionApplication)
    def application(self, expression):
        in_term, self._in_term = self._in_term, True
        if not isinstance(expression.functor, ir.Symbol):
            self.walk(expression.functor)
        elif not in_term:
            self.predicates.add(expression.functor.name)
        for argument in expression.args:
            self.walk(argument)
        self._in_term = in_term
        return expression

    @ew.add_match(ir.Symbol)
    def symbol(self, expression):
        self.variables.add(expression.name)
        return expression


def check_variable_names(formulas, program):
    """
    Refuse a rule or query of *formulas* that uses one name for both a
    predicate and a variable, or names a variable like a function of the
    engine or one registered in *program*.
    """
    for formula in formulas:
        if not isinstance(
            formula, (logic.Implication, ir.Query, RightImplication)
        ):
            continue
        names = NamesOfRules()
        names.walk(formula)
        clashes = sorted(names.variables & names.predicates)
        if clashes:
            raise ForbiddenExpressionError(
                "A rule cannot use a name for both a predicate and a "
                f"variable: rename the variable {', '.join(clashes)}."
            )
        # by its value: a function can have no Callable type
        clashes = sorted(
            name for name in names.variables
            if resolve_function(ir.Symbol(name), program.symbol_table)
            is not None
        )
        if clashes:
            raise ForbiddenExpressionError(
                "A variable cannot be named like a function: rename the "
                f"variable {', '.join(clashes)}."
            )


def warn_session_constants(rules, symbol_table):
    """
    Warn of each rule or query of *rules*, as they are written, with a name
    in its head and in its body that is a constant of *symbol_table*: it is
    no variable, but for the ``y`` of the ``count(y)`` of a head.
    """
    written = {}
    for rule in rules:
        if (
            not isinstance(rule, (logic.Implication, ir.Query))
            or isinstance(rule, datalog.Fact)
        ):
            continue
        head, body = rule.unapply()
        if isinstance(head, ProbabilisticPredicate):  # h(x) :: p as h(x, p)
            head = head.body.functor(*head.body.args, head.probability)
        if head.functor.is_fresh:  # of the query after it, with an EXPECT
            written[head.functor] = head, body
            continue
        name = head.functor.name
        for functor in body._symbols & written.keys():
            head, body = written[functor]
        values = session_values(logic.Conjunction(tuple(
            logic.Conjunction((f.atom, f.rule.antecedent))
            if isinstance(f, Aggregate) else f for f in extract_conjuncts(body)
        )), symbol_table)
        if not values:
            continue
        named = extract_logic_free_variables(head) - set().union(*(
            term.args[:1] for term in computed_terms(head, symbol_table)
            if term.functor != PROB
            and not computes_a_value(term.functor, symbol_table)
        ))
        constants = ", ".join(sorted(
            f"`{constant.name}` is the constant {short_repr(value.value)}"
            for constant, value in values.items() if constant in named
        ))
        if constants:
            warnings.warn(
                f"{constants} in the rule for {name}, not a "
                "variable: use another name for a variable.",
                NeuroLangWarning, stacklevel=3,
            )


def warn_undefined_names(rules, symbol_table):
    """
    Warn of each name without a value that a rule or query of *rules* has
    only in equalities, as ``x == ww``: a variable, which takes the value of
    the other side.
    """
    for rule in rules:
        if (
            not isinstance(rule, (logic.Implication, ir.Query, RightImplication))
            or isinstance(rule, datalog.Fact)
        ):
            continue
        terms = [term for _, term in ew.expression_iterator(rule)]
        uses = Counter(t for t in terms if isinstance(t, ir.Symbol))
        compared = defaultdict(list)
        for equality in terms:
            if getattr(equality, "functor", None) == EQ:
                for name in equality.args:
                    compared[name].append(equality)
        for name, equalities in compared.items():
            computed = any(
                isinstance(arg, ir.FunctionApplication)
                for equality in equalities for arg in equality.args
            )
            if (
                uses[name] == (1 if computed else len(equalities))
                and not name.is_fresh
                and not is_value(symbol_table.get(name))
            ):
                equality = DatalogPrettyPrinter().walk(equalities[0])
                warnings.warn(
                    f"{name.name} has no value and is only in equalities of "
                    f"the rule, as `{equality}`: it is a variable. "
                    "If a value is meant, define it, or write a text in "
                    "quotes.",
                    NeuroLangWarning, stacklevel=3,
                )


class QueryBuilderDatalog(RegionMixin, NeuroSynthMixin, QueryBuilderBase):
    """
    Complements QueryBuilderBase with query capabilities,
    as well as Region and Neurosynth capabilities
    """

    def __init__(
        self,
        program_ir: DatalogProgram,
        chase_class: Type[Chase] = Chase,
    ) -> "QueryBuilderDatalog":
        """
        Query builder with query, Region, Neurosynth capabilities

        Parameters
        ----------
        program_ir : DatalogProgram
            Datalog program's intermediate representation,
            usually blank
        chase_class : Type[Chase], optional
            used to compute deterministic solutions,
            by default Chase

        Returns
        -------
        QueryBuilderDatalog
            see description
        """
        super().__init__(program_ir, logic_programming=True)
        self.chase_class = chase_class
        self.frontend_translator = fe.TranslateExpressionToFrontEndExpression(
            self
        )
        self.translate_expression_to_datalog = TranslateToDatalogSemantics()
        self.datalog_parser = datalog_parser

    @staticmethod
    def _simplify_rewritten_rules(reachable_rules):
        """Simplify reachable rules using existing expression walkers.

        Applies RemoveTrivialOperations (unwraps single-element n-ary
        operators, removes double negation) and remove_conjunction_duplicates
        (deduplicates body predicates), then deduplicates rules.

        """
        if reachable_rules is None:
            return None

        trivial = RemoveTrivialOperations()

        def _simplify_single_rule(rule):
            try:
                rule = trivial.walk(rule)
            except Exception:
                pass
            if isinstance(rule.antecedent, logic.Conjunction):
                try:
                    deduped = remove_conjunction_duplicates(rule.antecedent)
                    if deduped is not rule.antecedent:
                        rule = logic.Implication(rule.consequent, deduped)
                except Exception:
                    pass
            return rule

        simplified = [_simplify_single_rule(rule) for rule in reachable_rules.formulas]

        seen = set()
        unique = []
        for rule in simplified:
            key = repr(rule)
            if key not in seen:
                seen.add(key)
                unique.append(rule)

        return logic.Union(tuple(unique))

    def _print_rewritten_program(
        self, query_expression, reachable_rules=None
    ):
        """
        Print the Datalog program after magic-sets rewriting, of the
        query rule *query_expression*, or of a list of them.
        """
        reachable_rules = self._simplify_rewritten_rules(reachable_rules)
        queries = (
            query_expression if isinstance(query_expression, list)
            else [query_expression]
        )

        print("── rewritten program ──")
        printer = DatalogPrettyPrinter()
        for query in queries:
            print(printer.walk(query))
        if reachable_rules is not None:
            strata, _ = stratify(reachable_rules, self.program_ir)
            query_functors = {query.consequent.functor for query in queries}
            for stratum in strata:
                for rule in stratum:
                    if rule.consequent.functor not in query_functors:
                        print(printer.walk(rule))
        print()

    def _handle_rewritten_output(
        self, query_expression, show_rewritten: bool, dry_run: bool,
        show_ra=False,
    ) -> bool:
        """Print rewritten program if requested and return True if dry-running.

        Returns True when dry_run is active and show_ra is not active
        (caller should short-circuit), False when execution should continue.
        When show_ra is True, the caller still needs to build the RA plan,
        and the rewritten program is only printed if show_rewritten is.
        *query_expression* is a query rule, or a list of the rules of
        queries solved together.
        """
        if show_rewritten or (dry_run and not show_ra):
            queries = (
                query_expression if isinstance(query_expression, list)
                else [query_expression]
            )
            reachable_rules = self._union_of_rules(
                reachable_code(query, self.program_ir) for query in queries
            )
            self._print_rewritten_program(query_expression, reachable_rules)
        return dry_run and not show_ra

    @property
    def current_program(self) -> List[fe.Expression]:
        """
        Returns the list of expressions that have currently been
        declared in the program

        Returns
        -------
        List[fe.Expression]
            see description

        Examples
        --------
        >>> p_ir = DatalogProgram()
        >>> nl = QueryBuilderDatalog(program_ir=p_ir)
        >>> nl.add_tuple_set([(1, 2), (2, 2)], name="l")
        l: typing.AbstractSet[typing.Tuple[int, int]] = [(1, 2), (2, 2)]
        >>> with nl.scope as e:
        ...     e.l2[e.x] = e.l[e.x, e.y] & (e.x == e.y)
        ...     cp = nl.current_program
        >>> cp
        [
            l2(x) ← ( l(x, y) ) ∧ ( x eq y )
        ]
        """
        cp = []
        for rules in self.program_ir.intensional_database().values():
            for rule in rules.formulas:
                cp.append(self.frontend_translator.walk(rule))
        return cp

    def _declare_implication(
        self, consequent: fe.Expression, antecedent: fe.Expression
    ) -> fe.Expression:
        """
        Creates an implication of the consequent by the antecedent
        and adds the rule to the current program:
            consequent <- antecedent

        Parameters
        ----------
        consequent : fe.Expression
            see description, will be processed to a logic form before
            creating the implication rule
        antecedent : fe.Expression
            see description, will be processed to a logic form before
            creating the implication rule

        Returns
        -------
        fe.Expression
            see description

        Examples
        --------
        >>> p_ir = DatalogProgram()
        >>> nl = QueryBuilderDatalog(program_ir=p_ir)
        >>> nl.add_tuple_set([(1, 2), (2, 2)], name="l")
        l: typing.AbstractSet[typing.Tuple[int, int]] = [(1, 2), (2, 2)]
        >>> with nl.scope as e:
        ...     nl._declare_implication(e.l2[e.x], e.l2[e.x, e.y])
        ...     cp = nl.current_program
        >>> cp
        [
            l2(x) ← l(x, y)
        ]
        """
        consequent = self.translate_expression_to_datalog.walk(
            consequent.expression
        )
        antecedent = self.translate_expression_to_datalog.walk(
            antecedent.expression
        )
        rule = DesugarTuples(self.symbol_table).walk(
            datalog.Implication(consequent, antecedent)
        )
        self.program_ir.walk(rule)
        return rule

    def add_constraint(
        self, antecedent: fe.Expression, consequent: fe.Expression
    ) -> fe.Expression:
        """
        Creates an right implication of the consequent by the antecedent
        and adds the rule to the current program:

        .. code-block:: text

            antecedent -> consequent

        Parameters
        ----------
        antecedent : fe.Expression
            see description, will be processed to a logic form before
            creating the right implication rule
        consequent : fe.Expression
            see description, will be processed to a logic form before
            creating the right implication rule

        Returns
        -------
        fe.Expression
            see description

        Examples
        --------
        >>> p_ir = DatalogProgram()
        >>> nl = QueryBuilderDatalog(program_ir=p_ir)
        >>> nl.add_tuple_set([(1, 2), (2, 2)], name="l")
        l: typing.AbstractSet[typing.Tuple[int, int]] = [(1, 2), (2, 2)]
        >>> with nl.scope as e:
        ...     nl.add_constraint(e.l2[e.x, e.y], e.l2[e.x])
        """
        consequent = self.translate_expression_to_datalog.walk(
            consequent.expression
        )
        antecedent = self.translate_expression_to_datalog.walk(
            antecedent.expression
        )
        rule = warn_reused_quantified_names(
            RightImplication(antecedent, consequent)
        )
        self.program_ir.walk(rule)
        return rule

    def execute_datalog_program(
        self, code: Union[str, ir.Expression], show_rewritten: bool = False,
        dry_run: bool = False, show_ra=False,
    ) -> Union[None, bool, RelationalAlgebraFrozenSet]:
        """
        Execute a Datalog program in classical syntax.
        If the program contains a query, in the form `ans(x) :- R(x)`,
        then this query is executed against the program and the result is
        returned. Otherwise returns None. The rules of the program stay in
        it after the query: a later rule of the same head is added to them,
        with a warning if its program has a query; run the query in
        ``with nl.scope:`` to keep its rules local to it.

        Parameters
        ----------
        code : string or Expression
            Datalog program, or the expression of a program (as the parser
            gives it).
        show_rewritten : bool
            If True, print the Datalog program after magic-sets rewriting.
        dry_run : bool
            If True, print the rewritten program and return None without
            running the chase.
        show_ra : bool or ShowRAOptions
            If True, print the named relational algebra expression
            of each rule instead of evaluating it. A
            :class:`~neurolang.frontend.show_ra.ShowRAOptions` selects
            how the plans are displayed.

        Examples
        --------
        >>> p_ir = DatalogProgram()
        >>> nl = QueryBuilderDatalog(program_ir=p_ir)
        >>> nl.add_tuple_set([(1, 2), (2, 2)], name="l")
        l: typing.AbstractSet[typing.Tuple[int, int]] = [(1, 2), (2, 2)]
        >>> prog = '''
        ...        l2(x, y) :- l(x, y), (x == y)
        ...        ans(x) :- l2(x, y)
        ...        '''
        >>> with nl.environment as e:
        ...     q = nl.execute_datalog_program(prog)
        >>> q
        ... q: typing.AbstractSet[typing.Tuple[int]] = [(2,)]
        """
        intermediate_representation = (
            code if isinstance(code, ir.Expression)
            else self.datalog_parser(code)
        )
        counts = self._rule_counts()
        # the names that a program, or a module it imports, gives a value
        # hold in all of it: they are defined before it is translated
        first = (ir.Statement, ir.Command)
        formulas = intermediate_representation.formulas
        commands = [f for f in formulas if isinstance(f, first)]
        if commands:
            # a module may read what the program defines, not yet there
            defined = NamesOfRules()
            for rule in formulas:
                if isinstance(rule, (logic.Implication, RightImplication)):
                    defined.walk(rule.consequent)
            names = "|".join(map(re.escape, defined.predicates))
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", f"Symbol (?-i:{names}) used in rule body"
                )
                self._walk_program(commands)
        warn_session_constants(formulas, self.symbol_table)
        warn_undefined_names(formulas, self.symbol_table)
        intermediate_representation = probabilities_as_rules(
            logic.Union(tuple(
                f for f in formulas if not isinstance(f, first)
            )), self.symbol_table
        )
        check_variable_names(
            intermediate_representation.formulas, self.program_ir
        )
        queries = [
            rule
            for rule in intermediate_representation.formulas
            if isinstance(rule, ir.Query)
        ]
        if len(queries) == 0:
            self._walk_program(intermediate_representation.formulas)
            return
        elif len(queries) == 1:
            # The query in Datalog, as the other rules: an exists(...) of
            # its body becomes rules, which the program gets. One that reads
            # rdf:type is added to the program as a rule.
            rule, helpers = logic.Implication(
                queries[0].head, queries[0].body
            ), ()
            if not self._reads_types(rule):
                rule, helpers = rule_to_datalog(rule, self.symbol_table)
            self._walk_program([
                rule
                for rule in intermediate_representation.formulas
                if not isinstance(rule, ir.Query)
            ])
            query = ir.Query(rule.consequent, rule.antecedent)
            self._walk_program(helpers)
            self._warn_added_rules(counts)
            return self._answer(
                *self._head_and_body(query),
                show_rewritten=show_rewritten, dry_run=dry_run,
                show_ra=show_ra,
            )[0]
        else:
            return self._execute_named_queries(
                intermediate_representation, queries, counts,
                show_rewritten=show_rewritten, dry_run=dry_run,
                show_ra=show_ra,
            )

    def _execute_named_queries(
        self, intermediate_representation, queries, counts,
        show_rewritten=False, dry_run=False, show_ra=False,
    ):
        """
        Execute the several queries of a program, ``ans[name](...) :-
        ...``, together, and return their answers by name.

        The queries are solved as one: see :meth:`_solve_queries`.
        """
        names = [query_name(q.head) for q in queries]
        if len(set(names)) < len(names):
            raise UnsupportedProgramError(
                "The queries of a program have each a name, in the form "
                "of ans[name](...) :- R(...); the name of more than one "
                "query is {}".format(
                    ", ".join(
                        sorted(n for n in set(names) if names.count(n) > 1)
                    )
                )
            )
        self._walk_program(
            [
                rule
                for rule in intermediate_representation.formulas
                if not isinstance(rule, ir.Query)
            ]
        )
        self._warn_added_rules(counts)
        heads_and_bodies = [
            (self._head_terms(head), body)
            for head, body in map(self._head_and_body, queries)
        ]
        for head, body in heads_and_bodies:
            self._check_query_head(head, body)
        if show_ra:
            # the plans are those of each query, solved apart
            answers = []
            for name, (head, body) in zip(names, heads_and_bodies):
                print(f"── {name} ──")
                answers.append(self._answer(
                    head, body, show_rewritten=show_rewritten,
                    dry_run=dry_run, show_ra=show_ra,
                )[0])
        else:
            answers = self._solve_queries(
                heads_and_bodies, show_rewritten=show_rewritten,
                dry_run=dry_run,
            )
        if answers is None:
            return None
        return dict(zip(names, answers))

    def _reads_types(self, expression):
        """Whether *expression* has the ``rdf:type`` of the ontologies."""
        return getattr(self, "_type_predicate", None) in expression._symbols

    def _head_and_body(self, query):
        """The arguments of the head of *query*, and its body, as front-end
        expressions: one that reads rdf:type, which is solved as a rule, as
        it is written."""
        query = self._expand_resamplings(query)
        walked = self.frontend_translator.walk(query)
        if self._reads_types(query.body):
            return walked.head.arguments, fe.Expression(self, query.body)
        return walked.head.arguments, walked.body

    def _solve_queries(self, queries, show_rewritten=False, dry_run=False):
        """
        Solve the *queries*, pairs of a head and a body as
        :meth:`query` takes them, together, and return their answers as
        :meth:`query` does, or None if nothing was solved.

        The queries are rewritten with magic sets, each for its own
        bindings, into the rules of a single program, which is run once:
        the predicates that queries share are computed once, for the
        bindings of all the queries that use them.
        """
        self.program_ir.symbol_table = self.symbol_table.create_scope()
        try:
            rewritten = [
                self._magic_sets_rewrite_query(head, body)
                for head, body in queries
            ]
            goals = [query for query, _ in rewritten]
            rules = self._union_of_rules(rules for _, rules in rewritten)
            if self._handle_rewritten_output(goals, show_rewritten, dry_run):
                return None
            solution = self.chase_class(
                self.program_ir, rules=self._restricted_rules(rules, goals)
            ).build_chase_solution()
            return [
                self._query_answer(head, goal, solution)
                for (head, _), goal in zip(queries, goals)
            ]
        finally:
            self.program_ir.symbol_table = self.symbol_table.enclosing_scope

    @staticmethod
    def _restricted_rules(rules, goals, readers=(), kept=()):
        """
        Return the Union of *rules* of the *goals*, the predicates read
        with constants alone computed for them (see
        :func:`~nl_core.datalog.constant_restriction.restrict_to_constants_used`):
        the vocabulary of tract queries that magic sets leave unbound.
        *readers* are other rules reading them, not restricted; the
        predicates *kept*, as those of the goals, are not restricted.
        """
        return logic.Union(restrict_to_constants_used(
            rules.formulas, readers,
            kept=(*kept, *(goal.consequent.functor for goal in goals)),
        ))

    @staticmethod
    def _union_of_rules(unions):
        """Return the rules of the *unions*, each of them once."""
        rules = dict.fromkeys(
            rule for union in unions for rule in union.formulas
        )
        return logic.Union(tuple(rules))

    def _query_answer(self, head, goal, solution):
        """Return the answer of the query *head* from the *solution*."""
        solution_set = solution.get(
            goal.consequent.functor,
            ir.Constant(WrappedRelationalAlgebraFrozenSet())
        )
        if isinstance(head, tuple):
            row_type = solution_set.value.row_type
            solution_set = NamedRelationalAlgebraFrozenSet(
                self._parameter_names(s.expression for s in head),
                solution_set.value.unwrap()
            )
            solution_set.row_type = row_type
        if not isinstance(head, tuple):
            return solution_set
        if len(head) == 0:
            return len(solution_set) > 0
        return solution_set

    def import_datalog_module(self, path):
        """
        Import the Datalog module at *path*, as ``.import("path")`` in a
        program does: its facts, rules and commands are added to the
        program, once. ``"package:path/module.dl"`` is a module shipped
        in the Python package ``package``.
        """
        self.program_ir.walk(
            ir.Command(ir.Symbol("import"), (ir.Constant(str(path)),), ())
        )

    def _rule_counts(self):
        """Return the number of rules of each predicate of the IDB."""
        return {
            symbol: len(getattr(rules, "formulas", ()))
            for symbol, rules in self.program_ir.intensional_database().items()
        }

    def _warn_added_rules(self, counts):
        """
        Warn that a query's rules were added to predicates that had
        *counts* rules: the predicate is the union of all its rules.
        """
        added = sorted({
            symbol.name for symbol, count in self._rule_counts().items()
            if counts.get(symbol, count) < count
            # the types a program states add to those of the ontologies
            and symbol.name != getattr(self, "_type_predicate", None)
        })
        if added:
            warnings.warn(
                f"{', '.join(added)} already defined: the rules of the "
                "query are added to the earlier ones, not replacing them; "
                "rename them, or run the queries in `with nl.scope:` to "
                "keep their rules local.", NeuroLangWarning, stacklevel=3,
            )

    def _walk_program(self, rules):
        """
        Add *rules* to the program; those with ``RESAMPLE`` after the
        others, as they rewrite the rules they depend on, and the rules
        over theirs last.
        """
        # the types of a rule, and of the body of a constraint, are inferred
        # from the predicates of the body
        implications = (logic.Implication, RightImplication)
        rules = [
            *order_rules_definitions_first(
                (r for r in rules if isinstance(r, implications)),
                # the rules of what names its class are all there
                last=self._reads_types,
            ),
            *(r for r in rules if not isinstance(r, implications)),
        ]
        later = {id(r) for r in rules if uses_resampling(r)}
        heads = set()
        while later:
            heads |= {r.consequent.functor for r in rules if id(r) in later}
            more = {
                id(r) for r in rules
                if id(r) not in later and isinstance(r, logic.Implication)
                and any(
                    atom.functor in heads
                    for atom in extract_logic_atoms(r.antecedent)
                )
            }
            if not more:
                break
            later |= more
        self.program_ir.walk(
            logic.Union([r for r in rules if id(r) not in later])
        )
        for rule in rules:
            if id(rule) in later:
                self.program_ir.walk(logic.Union(
                    (self._expand_resamplings(rule),)
                ))

    def _expand_resamplings(self, rule):
        if uses_resampling(rule):
            raise UnsupportedProgramError(
                "RESAMPLE needs a probabilistic program (NeurolangPDL)"
            )
        return rule

    def compute_datalog_program_for_autocompletion(
            self, code: str, autocompletion_code
    ) -> Dict:
        """
        Computes a Datalog program in classical syntax.
        Returns the next accepted tokens of the program.

        Parameters
        ----------
        code : string
            Datalog program.
        autocompletion_code : str
            Datalog program for autocompletion.

        Examples
        --------
        >>> p_ir = DatalogProgram()
        >>> nl = QueryBuilderDatalog(program_ir=p_ir)
        >>> prog_complete = '''
        ...        l2(x, y) :- l(x, y), (x == y)
        ...        ans(x) :- l2(x, y)
        ...        '''
        >>> prog = '''
        ...        l2(x, y) :- l(x, y), (x == y)
        ...        ans(x) :-
        ...        '''
        >>> with nl.environment as e:
        ...     q = nl.compute_datalog_program_for_autocompletion(prog_complete, prog)
        >>> q
        ... {
        ...     'Signs': {'@', '∃', '('}, 'Numbers': set(), 'Text': set(), 'Operators': {'¬', '~'},
        ...     'Cmd_identifier': set(), 'Functions': {'lambda'}, 'Identifier_regexp': set(),
        ...     'Reserved words': {'exists', 'EXISTS'}, 'Boleans': {'⊤', '⊥', 'False', 'True'},
        ...     'Expression symbols': set(), 'Python string': set(),
        ...     'Strings': {'<identifier regular expression>', '<command identifier>'}, 'commands': set(),
        ...     'functions': set(), 'base symbols': set(), 'query symbols': set()
        ... }
        """
        # All the following code before return is mandatory to retrieve
        # the query symbols without actually running the query
        # the rules are only looked at: their run warns of them
        with warnings.catch_warnings(action="ignore"):
            intermediate_representation = probabilities_as_rules(
                self.datalog_parser(code), self.symbol_table
            )
        queries = [
            rule
            for rule in intermediate_representation.formulas
            if isinstance(rule, ir.Query)
        ]
        if len(queries) == 1:
            self.frontend_translator.walk(queries[0])
            program = logic.Union(
                [
                    rule
                    for rule in intermediate_representation.formulas
                    if not isinstance(rule, ir.Query)
                ]
            )
            self.program_ir.walk(program)
        else:
            self.program_ir.walk(intermediate_representation)
        res = self.datalog_parser(autocompletion_code, None, None, True)
        return res

    def query(
        self, *args, show_rewritten: bool = False, dry_run: bool = False,
        show_ra=False,
    ) -> Union[bool, RelationalAlgebraFrozenSet, fe.Symbol]:
        """
        Performs an inferential query on the database.
        There are three modalities
        1. If there is only one argument, the query returns `True` or `False`
        depending on whether the query could be inferred.
        2. If there are two arguments and the first is a tuple of `fe.Symbol`,
        it returns the set of results meeting the query in the second argument.
        3. If the first argument is a predicate (e.g. `Q(x)`) it performs the
        query, adds it to the engine memory, and returns the
        corresponding symbol.
        See example for 3 modalities

        Parameters
        ----------
        show_rewritten : bool
            If True, print the Datalog program after magic-sets rewriting.
        dry_run : bool
            If True, print the rewritten program and return immediately
            without running the chase.
        show_ra : bool or ShowRAOptions
            If True, print the named relational algebra expression
            of each rule instead of evaluating it. A
            :class:`~neurolang.frontend.show_ra.ShowRAOptions` selects
            how the plans are displayed.

        Returns
        -------
        Union[bool, RelationalAlgebraFrozenSet, fe.Symbol]
            read the descrpition.

        Examples
        --------
        Note: example ran with pandas backend
        >>> p_ir = DatalogProgram()
        >>> nl = QueryBuilderDatalog(program_ir=p_ir)
        >>> nl.add_tuple_set([(1, 2), (2, 2)], name="l")
        l: typing.AbstractSet[typing.Tuple[int, int]] = [(1, 2), (2, 2)]
        >>> with nl.environment as e:
        ...     e.l2[e.x, e.y] = e.l[e.x, e.y] & (e.x == e.y)
        ...     s1 = nl.query(e.l2[e.x, e.y])
        ...     s2 = nl.query((e.x,), e.l2[e.x, e.y])
        ...     s3 = nl.query(e.l3[e.x], e.l2[e.x, e.y])
        """
        if len(args) == 1:
            predicate = args[0]
            head = tuple()
        elif len(args) == 2:
            head, predicate = args
            if (
                isinstance(head, (fe.Symbol, fe.Expression)) and
                isinstance(head.expression, ir.Symbol)
            ):
                head = (head,)
        else:
            raise ValueError("query takes 1 or 2 arguments")
        if isinstance(predicate, fe.Expression):
            atom = (
                head if isinstance(head, fe.Expression)
                else self.new_symbol()(*head)
            )
            warn_reused_quantified_names(logic.Implication(
                *self.translate_expression_to_datalog.walk(
                    (atom.expression, predicate.expression)
                )
            ))
        answer, functor_orig = self._answer(
            head, predicate, show_rewritten=show_rewritten,
            dry_run=dry_run, show_ra=show_ra,
        )
        if isinstance(head, tuple):
            return answer
        out_symbol = ir.Symbol[answer.type](functor_orig.name)
        self.add_tuple_set(answer.value, name=functor_orig.name)
        return fe.Symbol(self, out_symbol.name)

    def _answer(self, head, predicate, show_rewritten, dry_run, show_ra):
        """The answer of :meth:`query`, a boolean for an empty *head*, and
        the predicate that *head* names if it is no tuple."""
        if isinstance(head, tuple):
            head = self._head_terms(head)
        self._check_query_head(head, predicate)
        answer, functor_orig = self._execute_query(
            head, predicate, show_rewritten=show_rewritten, dry_run=dry_run,
            show_ra=show_ra,
        )
        if isinstance(head, tuple) and len(head) == 0:
            answer = not (dry_run or show_ra) and len(answer) > 0
        return answer, functor_orig

    def _head_terms(self, head):
        """Return the terms of the *head* of a query, a tuple, as front-end
        expressions, its constants, as ``'a'``, among them."""
        atom = self.new_symbol()(*head)
        return tuple(fe.Expression(self, t) for t in atom.expression.args)

    @staticmethod
    def _check_query_head(head, predicate) -> None:
        """
        Raise an :class:`~nl_expr.exceptions.UnboundVariablesError` if a
        variable of the query's *head* does not occur in its *predicate*,
        as ``streamline`` in ``ans(streamline) :- uf(x, 'left')``. A
        *predicate* that is not a front-end expression, as the condition
        of a conditional query, is left to the declaration of its rule.
        """
        if not isinstance(predicate, fe.Expression):
            return
        arguments = head.arguments if isinstance(head, fe.Operation) else head
        error = unbound_head_variables_error(logic.Implication(
            ir.Symbol.fresh()(*(a.expression for a in arguments)),
            predicate.expression,
        ), query=True)
        if error is not None:
            raise error

    def _declare_query(
        self, head: fe.Expression, predicate: fe.Expression
    ) -> logic.Implication:
        """
        Declare the query rule *head* :- *predicate*, checking that all
        its variables are bound.
        """
        try:
            query_expression = self._declare_implication(head, predicate)
            check_range_restriction(
                query_expression, self.program_ir.symbol_table, query=True
            )
        except UnboundVariablesError as error:
            raise error.located(query=True) from None
        return query_expression

    @staticmethod
    def _query_bodies(predicate):
        """The body of a query, in a tuple, or the two sides of that of a
        conditional one."""
        if isinstance(predicate, Condition):
            return tuple(side.expression for side in predicate.unapply())
        return (predicate.expression,)

    def _close_on_demand_paths(self, bodies=(), closures=None):
        """Make, in the current scope, each predicate that is the transitive
        closure of an on-demand relation that relation, read from its
        source (see :mod:`~nl_core.datalog.transitive_closure`), before
        the query of the *bodies* is rewritten and solved. The *closures*
        are those :func:`~nl_core.datalog.transitive_closure.
        on_demand_closures` gives, if already computed."""
        if closures is None:
            closures = on_demand_closures(self.program_ir, bodies)
        for symbol, closure in closures.items():
            self.program_ir.symbol_table[symbol.cast(closure.type)] = closure

    def _magic_sets_rewrite_query(
        self,
        head: Union[fe.Symbol, Tuple[fe.Expression, ...]],
        predicate: fe.Expression,
    ) -> Tuple[logic.Implication, logic.Union]:
        """Build query expression and run magic-sets rewriting.

        Returns the rewritten query expression and the reachable rules.
        If magic-sets rewriting is not applicable, returns the original
        query expression and reachable rules.

        NOTE: The caller must have already created a sub-scope on the
        symbol table via ``self.program_ir.symbol_table =
        self.symbol_table.create_scope()`` and must restore it after
        the chase or printing is complete.

        Parameters
        ----------
        head : Union[fe.Symbol, Tuple[fe.Expression, ...]]
            Query head.
        predicate : fe.Expression
            Query body.

        Returns
        -------
        Tuple[logic.Implication, logic.Union]
            Rewritten query expression and reachable rules.

        """
        if isinstance(head, fe.Operation):
            new_head = self.new_symbol()(*head.arguments)
        elif isinstance(head, tuple):
            new_head = self.new_symbol()(*head)
        else:
            raise ValueError("Wrong head syntax")
        self._close_on_demand_paths(self._query_bodies(predicate))
        query_expression = self._declare_query(new_head, predicate)

        try:
            magic_query_expression = self.magic_sets_rewrite_program(
                query_expression)
            reachable_rules = reachable_code(
                magic_query_expression, self.program_ir)
            return magic_query_expression, reachable_rules
        except InvalidMagicSetError:
            reachable_rules = reachable_code(query_expression, self.program_ir)
            return query_expression, reachable_rules

    def _execute_query(
        self,
        head: Union[fe.Symbol, Tuple[fe.Expression, ...]],
        predicate: fe.Expression,
        show_rewritten: bool = False,
        dry_run: bool = False,
        show_ra=False,
    ) -> Tuple[AbstractSet, Optional[ir.Symbol]]:
        """
        [Internal usage - documentation for developers]

        Performs an inferential query. Will return as first output
        an AbstractSet with as many elements as solutions of the
        predicate query. The AbstractSet's columns correspond to the
        expressions in the head.
        If head expressions are arguments of a functor, the latter will
        be returned as the second output, defaulted as None.

        Parameters
        ----------
        head : Union[fe.Symbol, Tuple[fe.Expression, ...]]
            see description
        predicate : fe.Expression
            see description
        show_rewritten : bool
            If True, print the Datalog program after magic-sets rewriting.
        dry_run : bool
            If True, print the rewritten program and return immediately
            without running the chase.
        show_ra : bool or ShowRAOptions
            If True, print the named relational algebra expression
            of each rule instead of evaluating it. A
            :class:`~neurolang.frontend.show_ra.ShowRAOptions` selects
            how the plans are displayed.

        Returns
        -------
        Tuple[AbstractSet, Optional[fe.Symbol]]
            see description

        Examples
        --------
        Note: example ran with pandas backend
        >>> p_ir = DatalogProgram()
        >>> nl = QueryBuilderDatalog(program_ir=p_ir)
        >>> nl.add_tuple_set([(1, 2), (2, 2)], name="l")
        l: typing.AbstractSet[typing.Tuple[int, int]] = [(1, 2), (2, 2)]
        >>> with nl.scope as e:
        ...     e.l2[e.x, e.y] = e.l[e.x, e.y] & (e.x == e.y)
        ...     s1 = nl._execute_query(tuple(), e.l2[e.x, e.y])
        ...     s2 = nl._execute_query((e.x,), e.l2[e.x, e.y])
        ...     s3 = nl._execute_query(e.l2[e.x, e.y], e.l2[e.x, e.y])
        >>> s1
        (
            C{
                Empty DataFrame
                Columns: []
                Index: [0]
                : typing.AbstractSet
            },
            None
        )
        >>> s2
        (
            C{
                    x
                0   2
                : typing.AbstractSet
            },
            None
        )
        >>> s3
        (
            C{
                    x   y
                0   2   2
                : typing.AbstractSet
            },
            S{
                l2: Unknown
            }
        )
        """
        functor_orig = None
        if isinstance(head, fe.Operation):
            functor_orig = head.expression.functor

        self.program_ir.symbol_table = self.symbol_table.create_scope()
        try:
            magic_query_expression, reachable_rules = self._magic_sets_rewrite_query(
                head, predicate
            )
            if self._handle_rewritten_output(
                magic_query_expression, show_rewritten, dry_run, show_ra
            ):
                solution_set = ir.Constant(WrappedRelationalAlgebraFrozenSet())
            elif show_ra:
                print_deterministic_ra_plan(
                    self.chase_class, self.program_ir, reachable_rules,
                    show_ra_options(show_ra),
                    generated_query_symbol(magic_query_expression),
                )
                solution_set = ir.Constant(WrappedRelationalAlgebraFrozenSet())
            else:
                solution = self.chase_class(
                    self.program_ir, rules=self._restricted_rules(
                        reachable_rules, (magic_query_expression,)
                    )
                ).build_chase_solution()

                solution_set = solution.get(
                    magic_query_expression.consequent.functor,
                    ir.Constant(WrappedRelationalAlgebraFrozenSet())
                )

                if isinstance(head, tuple):
                    row_type = solution_set.value.row_type
                    solution_set = NamedRelationalAlgebraFrozenSet(
                        self._parameter_names(s.expression for s in head),
                        solution_set.value.unwrap()
                    )
                    solution_set.row_type = row_type
        finally:
            self.program_ir.symbol_table = self.symbol_table.enclosing_scope

        return solution_set, functor_orig

    def magic_sets_rewrite_program(self, query_expression):
        try:
            goal, mr = magic_rewrite(
                query_expression.consequent, self.program_ir
            )
        except (
            NewRecursionInMagicSetsRewriteError, NoConstantPredicateFoundError
        ):
            # not seeding only binds less: it would bind nothing either,
            # and it would not undo a recursion of the rewrite's own
            raise
        except InvalidMagicSetError:
            goal, mr = magic_rewrite(
                query_expression.consequent, self.program_ir,
                seed_from_edb=False
            )
        self.program_ir.walk(mr)
        new_query_expression = self.program_ir.symbol_table[goal].formulas[0]
        return new_query_expression

    def solve_all(self) -> Dict[str, NamedRelationalAlgebraFrozenSet]:
        """
        Returns a dictionary of "predicate_name": "Content"
        for all elements in the solution of the Datalog program.

        Returns
        -------
        Dict[str, NamedRelationalAlgebraFrozenSet]
            extensional and intentional facts that have been derived
            through the current program

        Examples
        --------
        Note: example ran with pandas backend
        >>> p_ir = DatalogProgram()
        >>> nl = QueryBuilderDatalog(program_ir=p_ir)
        >>> nl.add_tuple_set([(1, 2), (2, 2)], name="l")
        l: typing.AbstractSet[typing.Tuple[int, int]] = [(1, 2), (2, 2)]
        >>> with nl.scope as e:
        ...     e.l2[e.x] = e.l[e.x, e.y] & (e.x == e.y)
        ...     solution = nl.solve_all()
        """
        solution_ir = self.chase_class(self.program_ir).build_chase_solution()
        return self._solution_to_named_sets(solution_ir)

    def _solution_to_named_sets(
        self, solution_ir
    ) -> Dict[str, NamedRelationalAlgebraFrozenSet]:
        """
        Convert a chase solution to named sets keyed by predicate name.

        Each relation is wrapped in a ``NamedRelationalAlgebraFrozenSet``
        whose columns are the predicate's parameter names.
        """
        solution = {}
        for k, v in solution_ir.items():
            solution[predicate_identity(k)] = NamedRelationalAlgebraFrozenSet(
                self.predicate_parameter_names(k),
                v.value.unwrap(),
            )
            solution[predicate_identity(k)].row_type = v.value.row_type
        return solution

    def reset_program(self) -> None:
        """Clears current symbol table"""
        self.symbol_table.clear()

    def add_tuple_set(
        self, iterable: Iterable, type_: Type = Unknown, name: str = None
    ) -> fe.Symbol:
        """
        Creates an AbstractSet fe.Symbol containing the elements specified in
        the iterable with a List[Tuple[Any, ...]] format (see examples).
        Typically used to create extensional facts from existing databases

        Parameters
        ----------
        iterable : Iterable
            typically a list of tuples of values, other formats will
            be interpreted as the latter
        type_ : Type, optional
            type of elements for the tuples, if not specified
            will be inferred from the first element, by default Unknown
        name : str, optional
            name for the AbstractSet symbol, by default None

        Returns
        -------
        fe.Symbol
            see description

        Examples
        --------
        >>> p_ir = DatalogProgram()
        >>> nl = QueryBuilderDatalog(program_ir=p_ir)
        >>> nl.add_tuple_set([(1, 2), (3, 4)], name="l1")
        l1: typing.AbstractSet[typing.Tuple[int, int]] = \
            [(1, 2), (3, 4)]
        >>> nl.add_tuple_set([[1, 2, 3], (3, 4)], name="l2")
        l2: typing.AbstractSet[typing.Tuple[int, int, float]] = \
            [(1, 2, 3.0), (3, 4, nan)]
        >>> nl.add_tuple_set((1, 2, 3), name="l3")
        l3: typing.AbstractSet[typing.Tuple[int]] = \
            [(1,), (2,), (3,)]
        """
        if name is None:
            name = str(uuid1())

        if isinstance(type_, tuple):
            type_ = Tuple[type_]
        symbol = ir.Symbol[AbstractSet[type_]](name)
        if isinstance(iterable, pd.DataFrame):
            iterable = iterable.rename(
                columns={n: i for i, n in enumerate(iterable.columns)}
            )
        self.program_ir.add_extensional_predicate_from_tuples(
            symbol, iterable, type_=type_
        )

        return fe.Symbol(self, name)

    def predicate_documentation(self) -> Dict[str, Any]:
        """
        Return the documentation of the predicates of the program, by
        name: the ``%%`` blocks of their rules and facts, a
        :class:`~neurolang.commands.PredicateDocumentation` each, with
        their ``description`` and ``arguments``, ``(name, sort)`` pairs.

        Examples
        --------
        >>> from neurolang.frontend import NeurolangDL
        >>> nl = NeurolangDL()
        >>> nl.execute_datalog_program('''
        ... %% p(x: number)
        ... %% The numbers of p.
        ... p(1)
        ... ''')
        >>> nl.predicate_documentation()["p"].arguments
        (('x', 'number'),)
        """
        documentation = getattr(
            self.program_ir, "predicate_documentation", None
        )
        return documentation() if documentation is not None else {}

    def document_predicate(
        self, name: str, description: str,
        arguments: Iterable[Tuple[str, str]] = (), replace: bool = False,
    ) -> None:
        """
        Document the predicate *name* with its *description* and its
        *arguments*, ``(name, sort)`` pairs, as a ``%%`` block before its
        rule does (see :meth:`predicate_documentation`); with *replace*,
        in place of the description it had.
        """
        self.program_ir.walk(
            documentation_command(name, description, arguments, replace)
        )

    def predicate_parameter_names(
        self, predicate_name: Union[str, fe.Symbol, fe.Expression]
    ) -> Tuple[str]:
        """
        Get the names of the parameters for the given predicate

        Parameters
        ----------
        predicate_name : Union[str, fe.Symbol, fe.Expression]
            predicate to obtain the names from

        Returns
        -------
        tuple[str]
            parameter names
        """
        predicate_name = self._get_predicate_name(predicate_name)
        return self._parameter_names(
            self.program_ir.predicate_terms(predicate_name)
        )

    def _parameter_names(self, parameters) -> Tuple[str]:
        """
        Return the column names of the head *parameters* of a rule.

        A variable gives its name and an aggregation, such as
        ``count(s)``, the name of its function, ``count``. Repeated
        names get a ``_1``, ``_2``... suffix.
        """
        parameter_names = []
        pcount = defaultdict(lambda: 0)
        for s in parameters:
            param_name = self._obtain_parameter_name(s)
            pcount[param_name] += 1
            if pcount[param_name] > 1:
                param_name = f"{param_name}_{pcount[param_name] - 1}"
            parameter_names.append(param_name)
        return tuple(parameter_names)

    def _obtain_parameter_name(self, parameter_expression):
        if hasattr(parameter_expression, "name"):
            param_name = parameter_expression.name
        elif hasattr(parameter_expression, "functor") and hasattr(
            parameter_expression.functor, "name"
        ):
            param_name = parameter_expression.functor.name
        else:
            param_name = ir.Symbol.fresh().name
        return param_name

    def _get_predicate_name(self, predicate_name):
        if isinstance(predicate_name, ir.Symbol):
            return predicate_name
        elif isinstance(predicate_name, fe.Symbol):
            predicate_name = predicate_name.neurolang_symbol
        elif isinstance(predicate_name, fe.Expression) and isinstance(
            predicate_name.expression, ir.Symbol
        ):
            predicate_name = predicate_name.expression
        elif not isinstance(predicate_name, str):
            raise ValueError(f"{predicate_name} is not a string or symbol")
        return predicate_name
