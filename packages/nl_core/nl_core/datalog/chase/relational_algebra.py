import logging
import operator
from collections import ChainMap
from functools import wraps
from typing import AbstractSet, Callable


from nl_expr.config import config
from nl_expr.exceptions import (
    ProjectionOverMissingColumnsError,
    UnboundVariablesError,
    WrongArgumentsInPredicateError,
)
from nl_expr.expressions import (
    Constant, Expression, FunctionApplication, Symbol,
)
from nl_expr.expression_walker import (
    ExpressionWalker, ReplaceSymbolWalker, add_match,
)
from nl_expr.logic.expression_processing import ExtractRelationalAtoms
from nl_expr.logic.unification import apply_substitution_arguments
from ...relational_algebra import (ColumnInt, Difference, GroupByAggregation,
                                   NaryNaturalJoin,
                                   Product, Projection,
                                   RelationalAlgebraOptimiser,
                                   PushInSelections, RelationalAlgebraSolver,
                                   Selection, eq_, str2columnstr_constant)
from ...relational_algebra.optimisers.columns import ra_columns
from ...relational_algebra.optimisers.join_ordering import (
    connected_components, flatten_joins, is_join,
)
from nl_expr.type_system import Unknown, is_leq_informative
from ...utils.relational_algebra_set import NamedRelationalAlgebraFrozenSet
from ..expression_processing import extract_logic_free_variables
from ..expressions import Conjunction, Implication
from ..instance import MapInstance
from ..range_restriction import check_predicate_arity, predicate_arity
from ..translate_to_named_ra import TranslateToNamedRAWithNaryJoins
from ..wrapped_collections import (OnDemandRelationalAlgebraSet,
                                   WrappedNamedRelationalAlgebraFrozenSet,
                                   WrappedRelationalAlgebraSet)


LOG = logging.getLogger(__name__)


invert = Constant(operator.invert)
eq = Constant(operator.eq)


def _cached_in_chase(method, maxsize=1024):
    """
    Cache *method* in the chase it is called on, as ``lru_cache`` would,
    keeping at most *maxsize* results.

    ``lru_cache`` on a method is a cache of the class, whose keys hold the
    chase: it kept every chase that ran alive, with its program and the
    relations of its query (a forked REPL session kept 0.6 GB more after
    each query decoding an image on neurosynth). A key with the chase only
    ever matched that chase, so a cache of its own finds the same.
    """
    attribute = f"_cache_{method.__name__}"

    @wraps(method)
    def cached(self, *args, **kwargs):
        cache = self.__dict__.setdefault(attribute, {})
        key = (args, tuple(sorted(kwargs.items())))
        try:
            return cache[key]
        except KeyError:
            if len(cache) >= maxsize:
                cache.clear()
            value = cache[key] = method(self, *args, **kwargs)
            return value

    return cached


class ChaseRelationalAlgebraPlusCeriMixin:
    """
    Conjunctive query solving using Ceri et al [1]_ algorithm for unnamed
    positive relational algebra.

    .. [1] S. Ceri, G. Gottlob, L. Lavazza, in Proceedings of the 12th
       International Conference on Very Large Data Bases
       (Morgan Kaufmann Publishers Inc.,
       San Francisco, CA, USA, 1986;
       http://dl.acm.org/citation.cfm?id=645913.671468), VLDB ’86, pp. 395–402.
    """
    def obtain_substitutions(self, args_to_project, rule_predicates_iterator):
        ra_code, projected_var_names = self.translate_to_ra_plus(
            args_to_project,
            rule_predicates_iterator
        )
        ra_code_opt = RelationalAlgebraOptimiser().walk(ra_code)
        if not isinstance(ra_code_opt, Constant) or len(ra_code_opt.value) > 0:
            LOG.info('About to execute RA query %s', ra_code)
            result = RelationalAlgebraSolver().walk(ra_code_opt)
        else:
            return [{}]

        substitutions = self.compute_substitutions(result, projected_var_names)

        return substitutions

    def translate_to_ra_plus(
        self,
        args_to_project,
        rule_predicates_iterator
    ):
        self.seen_vars = dict()
        self.selections = []
        self.projections = tuple()
        self.projected_var_names = dict()
        column = 0
        new_ra_expressions = tuple()
        rule_predicates_iterator = list(rule_predicates_iterator)
        for pred_ra in rule_predicates_iterator:
            ra_expression_arity = pred_ra[1].arity
            new_ra_expression = self.translate_predicate(
                pred_ra, column, args_to_project
            )
            new_ra_expressions += (new_ra_expression,)
            column += ra_expression_arity
        if len(new_ra_expressions) > 0:
            if len(new_ra_expressions) == 1:
                relation = new_ra_expressions[0]
            else:
                relation = Product(new_ra_expressions)
            for s1, s2 in self.selections:
                relation = Selection(relation, eq_(s1, s2))
            relation = Projection(relation, self.projections)
        else:
            relation = Constant[AbstractSet](self.datalog_program.new_set())
        projected_var_names = self.projected_var_names
        del self.seen_vars
        del self.selections
        del self.projections
        del self.projected_var_names
        return relation, projected_var_names

    def translate_predicate(self, pred_ra, column, args_to_project):
        predicate, ra_expression = pred_ra
        local_selections = []
        for i, arg in enumerate(predicate.args):
            c = Constant[ColumnInt](ColumnInt(column + i))
            local_column = Constant[ColumnInt](ColumnInt(i))
            self.translate_predicate_process_argument(
                arg, local_selections, local_column, c, args_to_project
            )
        new_ra_expression = Constant[AbstractSet](ra_expression)
        for s1, s2 in local_selections:
            new_ra_expression = Selection(new_ra_expression, eq_(s1, s2))
        return new_ra_expression

    def translate_predicate_process_argument(
        self, arg, local_selections, local_column,
        global_column, args_to_project
    ):
        if isinstance(arg, Constant):
            local_selections.append((local_column, arg))
        elif isinstance(arg, Symbol):
            self.translate_predicate_process_argument_symbol(
                arg, global_column, args_to_project
            )

    def translate_predicate_process_argument_symbol(
        self, arg, global_column, args_to_project
    ):
        if arg in self.seen_vars:
            self.selections.append((self.seen_vars[arg], global_column))
        else:
            if arg in args_to_project:
                self.projected_var_names[arg] = len(self.projections)
                self.projections += (global_column,)
            self.seen_vars[arg] = global_column

    def compute_substitutions(self, result, projected_var_names):
        substitutions = []
        for tuple_ in result.value:
            subs = {
                var: tuple_.value[col]
                for var, col in projected_var_names.items()
            }
            substitutions.append(subs)
        return substitutions


class NamedRelationalAlgebraOptimiser(
    PushInSelections,
    ExpressionWalker
):
    pass


class _RelationsOf(ExpressionWalker):
    """The relations an expression reads, by occurrence: its symbols and
    its constant sets, whose rows are not searched."""

    def __init__(self):
        self.relations = []

    @add_match(Symbol)
    def symbol(self, symbol):
        self.relations.append(symbol)
        return symbol

    @add_match(Constant[AbstractSet])
    def relation(self, relation):
        self.relations.append(relation)
        return relation

    @add_match(Constant)
    def constant(self, constant):
        return constant


def _relations_of(expression):
    walker = _RelationsOf()
    walker.walk(expression)
    return walker.relations


class _RelationsOrEmpty(ChainMap):
    """The relations of its mappings, the first holding them first, and
    an empty relation for a symbol of none."""

    def __missing__(self, symbol):
        return Constant[AbstractSet](
            WrappedRelationalAlgebraSet(), verify_type=False
        )


class PushToSources(ExpressionWalker):
    """
    Replace each largest part of a plan reading on-demand relations of one
    source only, two atoms at least, by the rows the source gives for it
    (:meth:`OnDemandRelationalAlgebraSet.rows_of_plan
    <..wrapped_collections.OnDemandRelationalAlgebraSet.rows_of_plan>`),
    kept in *cache* for the query. A part the source cannot ask has its
    parts asked instead; those of a join are its operands of one source
    linked by shared columns, a cross product being not asked at once.
    """

    def __init__(self, on_demand, cache, atoms):
        self.on_demand = on_demand
        self.cache = cache
        self.atoms = atoms  # of the rule body, which bind constants

    def _source(self, expression):
        """The source of the on-demand relations *expression* reads only,
        or None."""
        sources = {
            self.on_demand[r].source
            if isinstance(r, Symbol) and r in self.on_demand else None
            for r in _relations_of(expression)
        }
        return sources.pop() if len(sources) == 1 else None

    def _rows(self, expression):
        """The rows the source of *expression* gives for it, *expression*
        if it refuses it, or None."""
        source, atoms = self._source(expression), _relations_of(expression)
        if source is None or len(atoms) < 2 and not isinstance(
            expression, (GroupByAggregation, Selection)
        ):  # an atom alone is asked as it is, unless aggregated or with a
            # condition, which the source may ask (the walker refuses it)
            return None
        key = source, expression, self.atoms
        if key not in self.cache:
            self.cache[key] = self.on_demand[atoms[0]].rows_of_plan(
                expression, {s: self.on_demand[s] for s in atoms}, self.atoms
            )
        return self.cache[key]

    @add_match(Expression, is_join)
    def join(self, join):
        operands = flatten_joins(join)
        sources = [self._source(o) for o in operands]
        parts = {}
        for component in connected_components([
            set() if s is None else {(s, c) for c in ra_columns(o)}
            for s, o in zip(sources, operands)
        ]):
            plan = NaryNaturalJoin(tuple(operands[i] for i in component))
            rows = self._rows(plan)
            if rows is None:
                parts.update((i, self.walk(operands[i])) for i in component)
            elif rows == plan:  # refused: its atoms are asked one by one
                parts.update((i, operands[i]) for i in component)
            else:
                parts[component[0]] = rows
        parts = [parts[i] for i in sorted(parts)]
        if len(parts) == len(operands) and all(
            map(operator.is_, parts, operands)
        ):
            return join
        return parts[0] if len(parts) == 1 else NaryNaturalJoin(tuple(parts))

    @add_match(Difference)
    def difference(self, difference):
        rows = self._rows(difference)
        if rows is None:  # not asked at once: the rows taken away are those
            # of its atoms, not of a part of it asked with the constants
            # of its atoms (a text is then compared by value)
            left = self.walk(difference.relation_left)
            if left is difference.relation_left:
                return difference
            return Difference(left, difference.relation_right)
        return difference if rows == difference else rows

    @add_match(GroupByAggregation)
    def aggregation(self, aggregation):
        rows = self._rows(aggregation)
        if rows is not None and rows is not aggregation:
            return rows
        relation = self.walk(aggregation.relation)  # aggregated here
        if relation is aggregation.relation:
            return aggregation
        return GroupByAggregation(
            relation, aggregation.groupby, aggregation.aggregate_functions
        )

    @add_match(Expression)
    def part(self, expression):
        rows = self._rows(expression)
        return self.process_expression(expression) if rows is None else rows


class ChaseNamedRelationalAlgebraMixin:
    """
    Conjunctive query solving using the algorithm 5.4.8 from Abiteboul et al
    [1]_ algorithm for named relational algebra.

    ..[1] S. Abiteboul, R. Hull, V. Vianu, Foundations of databases
      (Addison Wesley, 1995), Addison-Wesley.

    """
    def chase_step(self, instance, rule, restriction_instance=None):
        try:
            if restriction_instance is None:
                restriction_instance = MapInstance()

            rule = self.rewrite_constants_in_consequent(rule)
            rule = self.rewrite_antecedent_equalities(rule)

            consequent = rule.consequent

            if isinstance(rule.antecedent, Conjunction):
                predicates = rule.antecedent.formulas
            else:
                predicates = (rule.antecedent,)

            if self._reads_no_rows(predicates, instance, restriction_instance):
                return MapInstance()

            substitutions = self._rule_substitutions(
                rule, predicates, instance, restriction_instance
            )

            if consequent.functor in instance:
                substitutions = self.eliminate_already_computed(
                    consequent, instance, substitutions
                )
            if consequent.functor in restriction_instance:
                substitutions = self.eliminate_already_computed(
                    consequent, restriction_instance, substitutions
                )

            return self.compute_result_set(
                rule, substitutions, instance, restriction_instance
            )
        except ProjectionOverMissingColumnsError:
            raise WrongArgumentsInPredicateError(
                "There is a predicate in the query with the "
                "wrong number of arguments."
            )

    @_cached_in_chase
    def rewrite_constants_in_consequent(self, rule):
        new_equalities = []
        new_args = tuple()
        for arg in rule.consequent.args:
            if isinstance(arg, Constant):
                fresh = Symbol[arg.type].fresh()
                new_equalities.append(eq_(fresh, arg))
                arg = fresh
            new_args += (arg,)
        if len(new_equalities) > 0:
            rule = self.rewrite_rule_consequent_constants_to_equalities(
                rule, new_args, new_equalities
            )
        return rule

    @_cached_in_chase
    def rewrite_antecedent_equalities(self, rule):
        if not isinstance(rule.antecedent, Conjunction):
            return rule

        free_variables = (
            extract_logic_free_variables(rule.antecedent) |
            extract_logic_free_variables(rule.consequent)
        )
        cont = True
        while cont:
            cont = False
            for pos, predicate in enumerate(rule.antecedent.formulas):
                if (
                    isinstance(predicate, FunctionApplication) and
                    predicate.functor == eq and
                    predicate.args[0] in free_variables and
                    predicate.args[1] in free_variables
                ):
                    equality = predicate
                    new_antecedent_preds = (
                        rule.antecedent.formulas[:pos] +
                        rule.antecedent.formulas[pos + 1:]
                    )
                    cont = len(new_antecedent_preds) > 1
                    new_antecedent = Conjunction(new_antecedent_preds)
                    rule = Implication(rule.consequent, new_antecedent)
                    if equality.args[0] != equality.args[1]:
                        rule = ReplaceSymbolWalker(
                            {equality.args[0]: equality.args[1]}
                        ).walk(rule)
        return rule

    @staticmethod
    def rewrite_rule_consequent_constants_to_equalities(
        rule, new_args, new_equalities
    ):
        consequent = rule.consequent.functor(*new_args)
        if isinstance(rule.antecedent, Conjunction):
            antecedent_formulas = rule.antecedent.formulas
        else:
            antecedent_formulas = (rule.antecedent,)
        antecedent = Conjunction(
            antecedent_formulas + tuple(new_equalities)
        )
        rule = Implication(consequent, antecedent)
        return rule

    def eliminate_already_computed(self, consequent, instance, substitutions):
        substitutions_columns = set(substitutions.columns)
        if (
            substitutions.is_empty()
            or substitutions_columns.isdisjoint(consequent.args)
            or instance[consequent.functor].value.is_empty()
        ):
            return substitutions

        args = []
        args_to_project = []
        for i, arg in enumerate(consequent.args):
            if not isinstance(arg, Symbol) or arg.name in args:
                continue
            args.append(arg.name)
            args_to_project.append(i)

        already_computed = NamedRelationalAlgebraFrozenSet(
            args,
            (
                instance[consequent.functor]
                .value.unwrap()
                .projection(*args_to_project)
            )
        )
        if substitutions_columns.symmetric_difference(args):
            already_computed = (
                already_computed
                .naturaljoin(substitutions)
                .projection(*substitutions.columns)
            )
        substitutions_unwrapped = substitutions.unwrap()
        substitutions_unwrapped = substitutions_unwrapped - already_computed

        res = WrappedNamedRelationalAlgebraFrozenSet(
            substitutions_unwrapped.columns,
            substitutions_unwrapped,
            row_type=substitutions.row_type,
            verify_row_type=False
        )

        return res

    def ra_symbol_table(self, predicates, instance, restriction_instance,
                        plan=None):
        """
        Return the symbol table the RA plan of ``predicates`` runs on.

        Relations are taken from ``instance`` merged with
        ``restriction_instance``, except for the positive predicates
        found in ``restriction_instance``, which are bound to it alone.
        Those of ``instance`` are looked up when the plan reads them, not
        copied: copying them all, at every step of the chase, cost a
        quarter of an empty step.

        A predicate whose value in the program is a constant holding an
        :class:`~..wrapped_collections.OnDemandRelationalAlgebraSet` is
        bound to the rows that set gives for the atoms reading it, kept
        by the chase for the whole query (:meth:`_on_demand_rows`), unless
        the RA *plan* no longer reads it (:meth:`_push_to_sources`).
        """
        symbol_table = _RelationsOrEmpty({}, instance)
        positive = {
            predicate.functor for predicate in predicates
            if isinstance(predicate, FunctionApplication)
        }
        used = {
            atom.functor for atom in self._relational_atoms(predicates)
        }
        # Differential evaluation: a positive body predicate is bound to the
        # delta alone, without merging it with the instance, which would
        # cost as much as the relation; the other predicates of the rule
        # (negated ones) are bound to both so that set-difference (RA
        # difference) computes correctly. A predicate the rule does not use
        # is left as it is, not even looked up: merging it would cost as
        # much as the relation, at every step of the chase, for nothing.
        for k in positive | used:
            try:
                v = restriction_instance[k]
            except KeyError:  # not a relation, or none of its tuples
                continue
            if k in positive or k not in symbol_table:
                symbol_table[k] = v
            else:
                symbol_table[k] = Constant[v.type](
                    symbol_table[k].value | v.value,
                    auto_infer_type=False, verify_type=False,
                )
        read = None
        if plan is not None and used & self._sourced_relations().keys():
            read = {r for r in _relations_of(plan) if isinstance(r, Symbol)}
        program_symbols = self.datalog_program.symbol_table
        with_constants = {  # asked first: they bind the others' variables
            atom.functor for atom in self._relational_atoms(predicates)
            if any(isinstance(arg, Constant) for arg in atom.args)
        }
        for k in sorted(used, key=lambda k: k not in with_constants):
            stored = program_symbols.get(k)
            if not (isinstance(stored, Constant) and isinstance(
                stored.value, OnDemandRelationalAlgebraSet
            )):
                continue
            if read is not None and k not in read:
                symbol_table[k] = stored  # asked with its source's others
            else:
                symbol_table[k] = self._on_demand_rows(k, stored.value, (
                    self._bound_by_others(k, predicates, symbol_table)
                ))
        return symbol_table

    def _bound_by_others(self, functor, predicates, symbol_table):
        """The relational atoms of *predicates*, with a bind join for the
        atom of the on-demand *functor* if it has no constant: the values
        of one of its variables in another positive atom of the body, of a
        relation not on demand, at most ``[CHASE] bind_rows`` of them, the
        fewest, are each the constant of an atom of *functor*, so that its
        source is asked for the rows of those values only."""
        atoms = self._relational_atoms(predicates)
        own = [atom for atom in atoms if atom.functor == functor]
        sourced = self._sourced_relations()
        if len(own) != 1 or any(
            isinstance(a, Constant) for a in own[0].args
        ) or functor in sourced and (
            self._asked_rows(functor) is not None  # its source gave them
        ):
            return atoms
        most = config.getint("CHASE", "bind_rows")
        best = None
        for other in predicates:  # positive: a negated atom binds nothing
            if other not in atoms or other.functor == functor or (
                other.functor in sourced and not any(
                    isinstance(arg, Constant) for arg in other.args
                )
            ):
                continue
            relation = symbol_table[other.functor].value
            if isinstance(relation, OnDemandRelationalAlgebraSet) or (
                relation.is_empty() or len(relation) > most
            ):  # (not asked: the plan pushed its atom to its source)
                continue
            for column, variable in enumerate(own[0].args):
                if variable not in other.args:
                    continue
                values = {value for (value,) in relation.unwrap().projection(
                    other.args.index(variable)
                )}
                if (best is None or len(values) < len(best[1])) and (
                    self.datalog_program.symbol_table[functor].value.binds(
                        values
                    )
                ):
                    best = column, values
        if best is None:
            return atoms
        column, values = best
        return tuple(a for a in atoms if a.functor != functor) + tuple(
            functor(*(
                own[0].args[:column] + (Constant(value),)
                + own[0].args[column + 1:]
            )) for value in values
        )

    def _reads_no_rows(self, predicates, instance, restriction_instance):
        """Whether a positive atom of the *predicates* of a body reads a
        relation with no rows as :meth:`ra_symbol_table` binds it: neither
        the delta nor the instance holds it (they hold no empty relation),
        and it is not on demand, or is, without constants, and its source
        gave no rows for it, asked already (:meth:`_source_rows`). The rule
        then derives nothing, and is neither translated nor solved, once
        its arities are checked as :meth:`obtain_substitutions` does."""
        if not any(
            self._no_rows(atom, instance, restriction_instance)
            for atom in predicates  # positive: a negated atom is not here
        ):
            return False
        self._check_predicate_arities(
            predicates, _RelationsOrEmpty(restriction_instance, instance)
        )
        return True

    def _no_rows(self, atom, instance, restriction_instance):
        """Whether *atom* certainly has no rows, so its rule cannot fire."""
        functor = getattr(atom, "functor", None)
        if (
            not isinstance(atom, FunctionApplication)
            or not isinstance(functor, Symbol)
            or functor in self._builtin_symbols()
            or functor in restriction_instance or functor in instance
        ):
            return False
        stored = self.datalog_program.symbol_table.get(functor)
        if not (isinstance(stored, Constant) and isinstance(
            stored.value, OnDemandRelationalAlgebraSet
        )):
            return True
        if functor not in self._sourced_relations() or any(
            isinstance(arg, Constant) for arg in atom.args
        ):
            return False
        rows = self._asked_rows(functor)
        return rows is not None and rows.value.is_empty()

    def _push_to_sources(self, ra_code, predicates):
        """*ra_code*, the plan of the *predicates*, with each part reading
        on-demand relations of one source replaced by the rows the source
        gives for it, once per query (:class:`PushToSources`)."""
        on_demand = self._sourced_relations()
        if not on_demand:
            return ra_code
        cache = self._shared_cache("pushed_rows")
        return PushToSources(
            on_demand, cache, self._relational_atoms(predicates)
        ).walk(ra_code)

    def pushed_parts(self):
        """Return ``(source, part, rows)`` for each part of the plans of
        this query its source was asked for, *rows* being the part itself
        if the source refused it."""
        return tuple(
            (source, part, rows)
            for (source, part, _), rows
            in self._shared_cache("pushed_rows").items()
        )

    def _asked_rows(self, functor):
        """The rows of the on-demand relation *functor* its source gave
        in a batch, or None if it was not asked yet."""
        source = self._sourced_relations()[functor].source
        return self._shared_cache("on_demand_batches").get(
            source, {}
        ).get(functor)

    @_cached_in_chase
    def _builtin_symbols(self):
        return self.datalog_program.builtins()

    def _shared_cache(self, name):
        """The cache *name* of the chase: in the dict the stratified chase
        set on it to share among its strata, or in a dict of its own."""
        return self.__dict__.setdefault("shared_caches", {}).setdefault(
            name, {}
        )

    @_cached_in_chase
    def _sourced_relations(self):
        """The on-demand sets of the program that have a source, by
        symbol, found once per chase."""
        return {
            k: v.value
            for k, v in self.datalog_program.symbol_table.items()
            if isinstance(v, Constant) and isinstance(
                v.value, OnDemandRelationalAlgebraSet
            ) and v.value.source is not None
        }

    def _on_demand_rows(self, functor, on_demand, atoms):
        """The rows of *on_demand*, the relation of *functor*, for the
        *atoms* of a body that read it. They are kept by the chase, and by
        the stratified chase for its strata: a query asks the source once,
        another query asks it again."""
        atoms = tuple(atom for atom in atoms if atom.functor == functor)
        cache = self._shared_cache("on_demand_rows")
        key = functor, frozenset(
            tuple(arg if isinstance(arg, Constant) else None
                  for arg in atom.args)
            for atom in atoms
        )  # the variables do not change what the source gives
        if key not in cache:
            rows = None
            if all(arg is None for args in key[1] for arg in args):
                rows = self._source_rows(on_demand.source).get(functor)
            cache[key] = on_demand.rows(atoms) if rows is None else rows
        return cache[key]

    def _source_rows(self, source):
        """The rows, by symbol, of the on-demand relations of *source* that
        the rules of the program read, without constants, asked of it at
        once the first time one of them is (:meth:`~..wrapped_collections.
        OnDemandRelationalAlgebraSet.rows_of_source`)."""
        batches = self._shared_cache("on_demand_batches")
        if source is None:
            return {}
        if source not in batches:
            idb = self.datalog_program.intensional_database()
            read = {
                atom.functor
                for union in idb.values()
                for rule in getattr(union, "formulas", ())
                for atom in self._relational_atoms((rule.antecedent,))
                if not any(isinstance(arg, Constant) for arg in atom.args)
            }
            relations = {
                k: v for k, v in self._sourced_relations().items()
                if v.source == source and k in read
            }
            batches[source] = relations and next(
                iter(relations.values())
            ).rows_of_source(relations) or {}
        return batches[source]

    def _rule_substitutions(
        self, rule, predicates, instance, restriction_instance
    ):
        """
        Return the substitutions of the *predicates* of the body of
        *rule*, naming the rule in the error if a variable is unbound.
        """
        try:
            return self.obtain_substitutions(
                predicates, instance, restriction_instance,
                columns=self._head_columns(rule),
                aggregation=self.aggregation_plan(rule),
            )
        except UnboundVariablesError as error:
            functor = rule.consequent.functor
            if error.rule is not None or functor.is_fresh:
                raise
            raise error.located(functor.name) from None

    def aggregation_plan(self, rule):
        """
        Return a function of the plan of the body of *rule* that aggregates
        its rows as its head does (a :class:`GroupByAggregation`), or None:
        a rule with no aggregation, or one computed of the substitutions
        (:meth:`compute_result_set`).
        """
        return None

    @staticmethod
    def _head_columns(rule):
        """
        Return the variables of the head of *rule*, which its substitutions
        need, or None for all those of its body.

        Projected on them, the substitutions are as many as the rows of the
        head, not as the combinations of the variables of the body; a head
        with other arguments (an aggregation's) keeps them all.
        """
        args = rule.consequent.args
        if not all(isinstance(arg, (Symbol, Constant)) for arg in args):
            return None
        return tuple(dict.fromkeys(
            arg.name for arg in args if isinstance(arg, Symbol)
        ))

    def obtain_substitutions(
        self, rule_predicates_iterator, instance, restriction_instance,
        columns=None, aggregation=None,
    ):
        """
        Return the substitutions of the conjunction of the predicates, on
        *columns* only if given (see :meth:`_head_columns`), aggregated by
        *aggregation* if given (see :meth:`aggregation_plan`), which a
        source may compute (:class:`PushToSources`).
        """
        predicates = tuple(rule_predicates_iterator)
        if len(predicates) == 0:
            return [{}]

        self._check_predicate_arities(predicates)  # before a source is asked
        ra_code = self.translate_conjunction_to_named_ra(
            Conjunction(predicates), columns
        )
        if aggregation is not None:
            ra_code = aggregation(ra_code)
        ra_code = self._push_to_sources(ra_code, predicates)
        symbol_table = self.ra_symbol_table(
            predicates, instance, restriction_instance, ra_code
        )
        self._check_predicate_arities(predicates, symbol_table)
        LOG.info('About to execute RA query %s', ra_code)
        result = RelationalAlgebraSolver(symbol_table).walk(ra_code)

        result_value = result.value
        substitutions = WrappedNamedRelationalAlgebraFrozenSet(
            result_value.columns,
            result_value
        )

        return substitutions

    @_cached_in_chase
    def _relational_atoms(self, predicates):
        return tuple(ExtractRelationalAtoms().walk(Conjunction(predicates)))

    def _check_predicate_arities(self, predicates, symbol_table=None):
        """
        Raise `WrongArgumentsInPredicateError` for a predicate used with a
        number of arguments other than the columns of its relation: that
        an on-demand relation declares (before its source is asked), or
        that of its rows in *symbol_table*.
        """
        program_symbols = self.datalog_program.symbol_table
        for atom in self._relational_atoms(predicates):
            stored = program_symbols.get(atom.functor)
            declared = (
                predicate_arity(self.datalog_program, atom.functor)
                if isinstance(stored, Constant) and isinstance(
                    stored.value, OnDemandRelationalAlgebraSet
                ) else None
            )  # the arity a live relation types its marker with
            if declared is not None:
                arity = declared
            elif symbol_table is None:
                continue
            else:
                arity = symbol_table[atom.functor].value.arity
            check_predicate_arity(atom.functor.name, arity, len(atom.args))

    @_cached_in_chase
    def translate_conjunction_to_named_ra(self, conjunction, columns=None):
        builtin_symbols = self._builtin_symbols()
        rsw = ReplaceSymbolWalker(builtin_symbols)
        conjunction = rsw.walk(conjunction)
        traslator_to_named_ra = TranslateToNamedRAWithNaryJoins()
        LOG.info(f"Translating and optimising CQ {conjunction} to RA")
        ra_code = traslator_to_named_ra.walk(conjunction)
        ra_code = self._project_on(ra_code, columns)
        ra_code = NamedRelationalAlgebraOptimiser().walk(ra_code)
        ra_code = RelationalAlgebraOptimiser().walk(ra_code)
        return ra_code

    @staticmethod
    def _project_on(ra_code, columns):
        """
        Return *ra_code* projected on *columns*, for the optimisers to
        push the projection into its joins; as it is when *columns* is None,
        empty, all its columns, or not all among them.
        """
        if not columns:
            return ra_code
        available = ra_columns(ra_code)
        kept = tuple(map(str2columnstr_constant, columns))
        # An operation may not tell all its columns (a region destroyed in
        # points): the projection is only made when it has all of the head's.
        if any(column not in available for column in kept) or \
                len(kept) == len(available):
            return ra_code
        return Projection(ra_code, kept)

    def compute_result_set(
        self, rule, substitutions, instance, restriction_instance=None
    ):
        if restriction_instance is None:
            restriction_instance = MapInstance

        if isinstance(substitutions, NamedRelationalAlgebraFrozenSet):
            new_tuples = substitutions.projection_to_unnamed(
                *(
                    arg.name for arg in rule.consequent.args
                    if arg in substitutions.columns
                )
            )
        else:
            tuples = [
                tuple(
                    a.value for a in
                    apply_substitution_arguments(
                        rule.consequent.args, substitution
                    )
                )
                for substitution in substitutions
                if len(substitutions) > 0
            ]
            new_tuples = self.datalog_program.new_set(tuples)

        return self.compute_instance_update(
            rule, new_tuples, instance, restriction_instance
        )
