r"""
Probabilistic Frontend
======================
Complements QueryBuilderDatalog class with probabilistic capabilities
1- add extensional probabilistic facts and choices
2- solve probabilistic queries
"""
import collections
import contextlib
import functools
import random
import typing
import warnings
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
    Type,
)
from types import MappingProxyType
from uuid import uuid1

import pandas as pd
from rdflib import OWL, RDFS
from nl_expr.type_system import get_args, replace_type_variable_fix_python36_37

from nl_expr import expressions as ir
from nl_core.datalog.aggregation import (
    BuiltinAggregationMixin,
    DatalogWithAggregationMixin,
    TranslateToLogicWithAggregation,
    reads_repeated_values,
)
from nl_core.datalog.chase import Chase
from nl_core.datalog.range_restriction import (
    CheckPredicateArities,
    check_predicate_arity,
)
from nl_core.datalog.constraints_representation import (
    DatalogConstraintsProgram,
    RightImplication,
    iter_implications,
    open_world_negations,
    reachable_code,
)
from nl_core.datalog.exceptions import (
    InvalidMagicSetError,
    NewRecursionInMagicSetsRewriteError,
    NoConstantPredicateFoundError,
)
from nl_expr.exceptions import SymbolNotFoundError
from nl_core.datalog.expression_processing import (
    EqualitySymbolLeftHandSideNormaliseMixin,
    InlineEqualityConstantsMixin,
    UnifyVariableEqualities,
    extract_logic_atoms,
    extract_logic_predicates,
    is_aggregation_rule,
    is_symb_to_const_equality,
)
from nl_core.datalog.magic_sets import (
    edb_with_prob_symbols, magic_rewrite, random_predicate_symbols,
    symbols_depending_on,
)
from nl_core.datalog.transitive_closure import on_demand_closures
from nl_core.datalog.pretty_printer import DatalogPrettyPrinter
from nl_core.datalog.negation import DatalogProgramNegationMixin
from nl_core.datalog.ontologies_parser import (
    OntologyParser,
    transitive_closure,
)
from nl_core.datalog.ontologies_rewriter import (
    CutRewritingWarning,
    OntologyRewriter,
    chase_rules,
    constraints_that_can_hold,
    projecting_rules,
    open_world_partners,
    rewrite_open_world_negations,
    valued_rules,
)

from nl_expr.config import config
from nl_expr.exceptions import (
    NeuroLangException,
    UnsupportedQueryError,
    UnsupportedProgramError,
)
from nl_expr.expression_walker import (
    ExpressionBasicEvaluator,
    ReplaceExpressionWalker,
    TypedSymbolTableMixin,
)
from nl_expr.expressions import Constant
from nl_expr.logic import (
    TRUE, Conjunction, Implication, Negation, Union, Symbol,
)
from nl_expr.logic.expression_processing import (
    ExtractRelationalAtoms,
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import ReplaceFreeSymbolWalker
from nl_core.probabilistic import (
    dalvi_suciu_lift,
    small_dichotomy_theorem_based_solver,
)
from nl_core.probabilistic.cplogic.program import CPLogicMixin
from nl_core.probabilistic.expressions import (
    PROB, Condition, Probability, ProbabilityOfCount, RelativeRisk,
    contains_expectation, contains_probability, expectation,
)
from .datalog.keywords import COUNT
from .datalog.standard_syntax import OPERATOR
from .resampling import (
    ResampledProgram,
    relation_sums,
    resampling_relation,
    rewrite_resample_markers,
)
from nl_core.probabilistic.expression_processing import (
    is_probabilistic_predicate_symbol,
    is_within_language_prob_query,
)
from nl_core.probabilistic.magic_sets_processing import (
    probabilistic_postprocess_magic_rules,
)
from nl_core.probabilistic.query_resolution import (
    QueryBasedProbFactToDetRule,
    compute_probabilistic_solution,
)
from nl_core.probabilistic.stratification import (
    get_list_of_intensional_rules,
    reachable_code_from_query,
    stratify_program,
)
from nl_core.probabilistic.weighted_model_counting import (
    solve_marg_query as wmc_solve_marg_query,
)
from nl_core.probabilistic.weighted_model_counting import (
    solve_succ_query as wmc_solve_succ_query,
)
from ..region_solver import RegionSolver
from nl_core.relational_algebra import (
    NamedRelationalAlgebraFrozenSet,
    RelationalAlgebraColumnStr,
)
from nl_core.datalog.wrapped_collections import (
    OnDemandRelationalAlgebraSet,
    WrappedRelationalAlgebraFrozenSet,
)
from ..commands import CommandsMixin
from nl_core.datalog.basic_representation import UnionOfConjunctiveQueries
from . import query_resolution_expressions as fe
from .datalog.sugar import (
    TranslateExpectationMixin,
    TranslateProbabilityMixin,
    TranslateProbabilisticQueryMixin,
    TranslateQueryBasedProbabilisticFactMixin,
)
from .datalog.sugar.owl import (
    LOADED_ONTOLOGIES,
    OWLSugarMixin,
    types_relation,
)
from .datalog.sugar.spatial import (
    TranslateEuclideanDistanceBoundMatrixMixin,
    TranslateRegionDestroy,
)
from .datalog.sugar.tuples import (
    DesugarTuplesMixin,
    session_values,
)
from .datalog.syntax_preprocessing import (
    ProbFol2DatalogMixin,
    probabilities_as_rules,
)
from .type_resolution import ProbabilisticTypeResolutionMixin
from .frontend_extensions import NumpyFunctionsMixin
from .query_resolution_datalog import QueryBuilderDatalog
from .show_ra import (
    ShowRAStratumSolver,
    generated_query_symbol,
    show_ra_options,
)
from .stratum_solver import (
    StratumSolver, empty_relation, with_empty_relations,
)


def _symbol_names(symbols):
    """Return the names of ``symbols``."""
    return tuple(symbol.name for symbol in symbols)


def _constraints_of(frontend):
    """The constraints of the program of ``frontend``, the object of its
    symbol table, or None: the rewritings depend on them."""
    return frontend.program_ir.symbol_table.get(Symbol("__constraints__"))


class LoadedOntologies(NamedTuple):
    """What the ontologies loaded into a program define (see
    :meth:`NeurolangPDL.load_ontology`)."""

    #: the names of the predicates they define
    predicates: FrozenSet[str] = frozenset()
    #: the name of the connector symbol of the labels of their classes
    connector: Optional[str] = None
    #: the predicate of rdf:type
    type_predicate: Optional[str] = None
    #: the predicate of each class, by its IRI and its prefixed name
    class_names: Mapping[str, str] = MappingProxyType({})
    #: those of them that the files declare
    declared_classes: Mapping[str, str] = MappingProxyType({})
    #: the predicate of each property, by its IRI
    property_names: Mapping[str, str] = MappingProxyType({})
    #: the predicate of each IRI they name, by its IRI
    iri_names: Mapping[str, str] = MappingProxyType({})
    #: the same, also by the prefixed name of the IRI
    term_names: Mapping[str, str] = MappingProxyType({})
    #: the IRI of each prefixed name, and of itself
    term_iris: Mapping[str, str] = MappingProxyType({})
    #: the IRIs of their properties declared owl:ObjectProperty
    object_properties: FrozenSet[str] = frozenset()
    #: the (individual, class IRI) of the rdf:type facts of the files
    stated_types: FrozenSet[Tuple[str, str]] = frozenset()


# The meanings of the negation of the predicates of an ontology (see
# NeurolangPDL.load_ontology), the first the default.
ONTOLOGY_NEGATIONS = ("closed", "open")
CLOSED_NEGATION, OPEN_NEGATION = ONTOLOGY_NEGATIONS
CUT_REWRITING_NEGATION_ERROR = (
    "The rewriting with the ontologies was cut ([ONTOLOGIES] "
    "max_rewritings), so the closed-world negation of a predicate that "
    "depends on {names} would be unsound: raise max_rewritings, do not "
    'negate these predicates, or, for an ontology predicate, load the '
    'ontology with negation="open".'
)


def instance_lru_cache(key_fn, maxsize=128, valid_while=None):
    """LRU cache decorator for instance methods with non-hashable arguments.

    key_fn(*args, **kwargs) must return a hashable cache key.
    The cache is stored per-instance to avoid cross-instance sharing.
    Call wrapper.cache_clear(instance) to invalidate. With
    ``valid_while``, the cache is also invalidated when
    ``valid_while(instance)`` is no longer the object it was.
    """
    def decorator(method):
        cache_attr = f'_lru_cache_{method.__name__}'

        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            stamp = None if valid_while is None else valid_while(self)
            cached = getattr(self, cache_attr, None)
            if cached is None or cached[0] is not stamp:
                cached = (stamp, collections.OrderedDict())
                setattr(self, cache_attr, cached)
            cache = cached[1]
            key = key_fn(*args, **kwargs)
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
            result = method(self, *args, **kwargs)
            cache[key] = result
            if maxsize is not None and len(cache) > maxsize:
                cache.popitem(last=False)
            return result

        def cache_clear(instance):
            setattr(instance, cache_attr, None)

        wrapper.cache_clear = cache_clear
        return wrapper
    return decorator


class RegionFrontendCPLogicSolver(
    TranslateExpectationMixin,
    TranslateProbabilityMixin,
    EqualitySymbolLeftHandSideNormaliseMixin,
    InlineEqualityConstantsMixin,
    OWLSugarMixin,
    TranslateProbabilisticQueryMixin,
    DesugarTuplesMixin,
    TranslateToLogicWithAggregation,
    TranslateQueryBasedProbabilisticFactMixin,
    TranslateEuclideanDistanceBoundMatrixMixin,
    QueryBasedProbFactToDetRule,
    ProbFol2DatalogMixin,
    ProbabilisticTypeResolutionMixin,
    TranslateRegionDestroy,
    RegionSolver,
    CommandsMixin,
    NumpyFunctionsMixin,
    CPLogicMixin,
    DatalogWithAggregationMixin,
    BuiltinAggregationMixin,
    DatalogProgramNegationMixin,
    DatalogConstraintsProgram,
    TypedSymbolTableMixin,
    ExpressionBasicEvaluator,
):
    pass


class NeurolangPDL(QueryBuilderDatalog):
    """
    Probabilistic Datalog frontend.

    Complements :class:`QueryBuilderDatalog` with probabilistic
    capabilities:

    1. add extensional probabilistic facts and choices;
    2. solve probabilistic queries.
    """

    def __init__(
        self,
        chase_class: Type[Chase] = Chase,
        probabilistic_solvers: Tuple[Callable] = (
            small_dichotomy_theorem_based_solver.solve_succ_query,
            dalvi_suciu_lift.solve_succ_query,
            wmc_solve_succ_query,
        ),
        probabilistic_marg_solvers: Tuple[Callable] = (
            small_dichotomy_theorem_based_solver.solve_marg_query,
            dalvi_suciu_lift.solve_marg_query,
            wmc_solve_marg_query,
        ),
        check_qbased_pfact_tuple_unicity=True,
        solver_class: Optional[Type] = None,
    ) -> "NeurolangPDL":
        """
        Query builder with probabilistic capabilities

        Parameters
        ----------
        chase_class : Type[Chase], optional
            used to compute deterministic solutions, by default Chase
        probabilistic_solvers : Tuple[Callable], optional
            used to compute probabilistic solutions,
            the order of the elements indicates the priority
            of usage of the solver.
            by default (lifted_solve_succ_query, wmc_solve_succ_query)

        probabilistic_marg_solvers : Tuple[Callable], optional
            used to compute probabilistic solutions,
            by default (lifted_solve_marg_query, wmc_solve_marg_query)

        check_qbased_pfact_tuple_unicity : bool, optional
            whether a rule that gives several probabilities to a tuple is an
            error, by default True. For facts and added tuples it always is.

        solver_class : Type, optional
            Custom solver class to use instead of RegionFrontendCPLogicSolver.
            Allows injecting custom mixins (e.g. with dimension_type_predicate_names
            tailored from engine YAML config).


        Returns
        -------
        NeurolangPDL
            see description
        """
        if solver_class is not None:
            solver = solver_class()
        else:
            solver = RegionFrontendCPLogicSolver()
        solver.values_of = self._values_of
        super().__init__(
            solver, chase_class=chase_class
        )
        if len(probabilistic_solvers) != len(probabilistic_marg_solvers):
            raise ValueError(
                "probabilistic solve and marg "
                "solvers should be the same length"
            )
        self.probabilistic_solvers = probabilistic_solvers
        self.probabilistic_marg_solvers = probabilistic_marg_solvers
        self.current_program_rewritten = None
        self._bridging = False
        self.check_qbased_pfact_tuple_unicity = (
            check_qbased_pfact_tuple_unicity
        )
        self.resamplings = {}
        self.resampling_options = {}
        self._resampled_versions = {}

    def load_ontology(
        self,
        paths: typing.Union[str, List[str]],
        connector_symbol_name=None,
        format=None,
        individuals=False,
        names="local",
        prefixes=None,
        labels=None,
        negation=CLOSED_NEGATION,
    ) -> None:
        """
        Loads and parses ontology stored at the specified paths, and
        store them into attributes

        Parameters
        ----------
        paths : typing.Union[str, List[str]]
            where the ontology files are stored
        connector_symbol_name : str
            name to be used in the connector_symbol.
            if None, the name is randomly generated
        format : str or list of str
            rdflib format of the files (``xml``, ``turtle``, ``nt``…),
            guessed from their extensions when None.
        individuals : bool
            also load every triple as a fact: ``s p o`` is ``p(s, o)``
            and ``s rdf:type C`` is also ``C(s)``, IRIs being the
            strings of their full IRI. The subclasses of the ontology
            apply to these facts: ``Super(x)`` holds for an instance of
            a subclass.
        names : str
            ``local`` names classes and properties by their local name
            (``Dean``, ``rdf-schema:label``); ``prefixed`` by the
            prefixes the files declare (``pv:name``, ``rdfs:label``)
            and the ``prefixes``, else by their full IRI; ``label`` by
            ``<prefix>_<label>`` in lowercase (``bfo_part_of`` for
            BFO_0000050 labelled "part of"), the prefix being that of
            their OBO identifier, else of their namespace, when it is
            an identifier no other entity has, else by their local name.
        prefixes : dict, optional
            more prefixes for ``names="prefixed"``, from prefix to
            namespace, such as ``{"cogat":
            "http://www.cognitiveatlas.org/ontology/cogat.owl#"}`` for a
            file that declares none for it.
        labels : dict or callable, optional
            more labels, from IRI to label, than the ``rdfs:label`` of
            the files, used for ``names="label"`` only; or a function
            from the IRIs of the classes and properties with no label
            in the files to such a dictionary.  A label name that
            another IRI of the session has gives the local name.
        negation : str
            what ``~P(x)`` means for a class or property ``P`` of the
            ontology: ``closed``, the default, that ``P(x)`` is not
            derived (negation as failure, as for any predicate);
            ``open``, that the ontology entails that ``P(x)`` is false,
            which only its disjoint classes and properties do: with no
            disjointness axiom on ``P`` or on its superclasses, ``~P(x)``
            holds of nothing.

        Returns
        -------
        Expression
            the new connector_symbol, to be used in
            the query program.
        """
        if negation not in ONTOLOGY_NEGATIONS:
            raise NeuroLangException(
                f"negation is one of {', '.join(ONTOLOGY_NEGATIONS)}, "
                f"not {negation!r}"
            )
        # The ontologies loaded one after the other add up: they share
        # the connector symbol, and their constraints, rules and facts
        # are added to those of the ontologies loaded before.
        loaded = self._loaded_ontologies
        connector = connector_symbol_name or loaded.connector or str(uuid1())
        self._set_loaded_ontologies(connector=connector)
        loaded = loaded.predicates
        onto = OntologyParser(
            paths, connector_symbol=self.connector_symbol.expression,
            load_format=format, individuals=individuals, names=names,
            prefixes=prefixes, labels=labels, taken=self._taken_names(),
        )
        constraints, est_knowledge, entity_rules = onto.parse_ontology()
        if individuals:
            # parsed first: a failure leaves nothing half loaded
            facts = onto.parse_individuals()
            classes = {
                *self._class_names.values(), *onto.class_names().values()
            }
            for name in facts:
                if name not in classes and name != onto.type_name():
                    self._check_not_constrained_in_enclosing_scope(name)
        self._set_loaded_ontologies(predicates=loaded | set(constraints) | {
            s.name for s in (*est_knowledge, *entity_rules)
        })
        self.program_ir.add_constraints(constraints)
        for name, expressions in constraints.items():
            symbol = Symbol(name=name).cast(UnionOfConjunctiveQueries)
            before = self.program_ir.symbol_table.get(symbol, Union(()))
            if not isinstance(before, Union):
                # the facts of an ontology loaded with individuals, or a
                # relation read on demand, already define the predicate
                continue
            self.program_ir.symbol_table[symbol] = Union(
                before.formulas + tuple(expressions)
            )
        for symbol, expressions in est_knowledge.items():
            rows = {
                tuple(arg.value for arg in exp.args) for exp in expressions
            }
            self.program_ir.add_extensional_predicate_from_tuples(
                symbol, self._loaded_rows(symbol.name, loaded) | rows
            )
        self.program_ir.add_existential_rules(onto.existential_rules)
        self.program_ir.add_disjointness(onto.disjointness)
        if negation == OPEN_NEGATION:
            # its classes and properties, declared or in its axioms
            arities = {
                Symbol(name): arity for arity, names in (
                    (1, onto.class_names()), (1, onto.class_axiom_names()),
                    (2, onto.property_names()),
                ) for name in names.values()
            }
            for arity, names in onto.disjointness:
                for name in names:
                    arities.setdefault(Symbol(name), arity)
            for constraint in (c for cs in constraints.values() for c in cs):
                for atom in extract_logic_atoms(constraint):
                    if not atom.functor.is_fresh:
                        arities.setdefault(atom.functor, len(atom.args))
            self.program_ir.add_open_world_predicates(arities)
        for symbol, expressions in entity_rules.items():
            for e in expressions:
                self.program_ir.walk(e)
        self._set_loaded_ontologies(
            type_predicate=onto.type_name(),
            class_names=MappingProxyType({**onto.with_prefixed_names({
                **onto.class_axiom_names(), **onto.class_names()
            }), **self._class_names}),
            declared_classes=MappingProxyType({
                **self._loaded_ontologies.declared_classes,
                **onto.class_names()
            }),
            property_names=MappingProxyType({
                **self._loaded_ontologies.property_names,
                **onto.property_names()
            }),
            iri_names=MappingProxyType({
                **self._loaded_ontologies.iri_names, **onto.iri_names()
            }),
            term_names=MappingProxyType({
                **onto.with_prefixed_names(onto.iri_names()),
                **self._loaded_ontologies.term_names
            }),
            term_iris=MappingProxyType({
                **onto.with_prefixed_names(
                    {iri: iri for iri in onto.iri_names()}
                ), **self._loaded_ontologies.term_iris
            }),
            object_properties=self._loaded_ontologies.object_properties
            | onto.object_properties(),
        )
        # where a class with no instance has none
        files = types_relation(self._type_predicate, "files").name
        self.add_tuple_set(self._loaded_rows(files, {files}), name=files)
        if individuals:
            classes = set(self._class_names.values())
            for name, rows in facts.items():
                if name in classes:
                    # the instances of a class are its rdf:type facts,
                    # through _type_bridges, as those the program states
                    continue
                if name == self._type_predicate:
                    self._add_stated_types(rows)
                else:
                    self._drop_constraints_of(name)
                    self.add_tuple_set(
                        self._loaded_rows(name, loaded) | set(rows),
                        name=name,
                    )
                self._set_loaded_ontologies(
                    predicates=self.ontology_predicates | {name}
                )
        self._close_relation(RDFS.subPropertyOf)
        # the named classes above each one, for the types of an individual
        self.add_tuple_set({
            (a, c) for a, c in self._close_relation(RDFS.subClassOf)
            if c in self._class_names
        }, name=types_relation(self._type_predicate, "above").name)
        # those that make their instances an owl:Thing
        self.add_tuple_set(
            {*self._class_names, str(OWL.NamedIndividual)},
            name=types_relation(self._type_predicate, "classes").name,
        )
        labels = types_relation(self._type_predicate, "labels").name
        self.add_tuple_set(
            self._loaded_rows(labels, {labels}) | onto.class_labels(),
            name=labels,
        )
        return self.connector_symbol

    def _close_relation(self, iri):
        """The rows of the property *iri* of RDFS, which is transitive, those
        that the ones of the ontologies imply added."""
        name = self._loaded_ontologies.iri_names.get(str(iri))
        rows = transitive_closure(
            self._loaded_rows(name, self.ontology_predicates)
        )
        if rows:
            self.add_tuple_set(rows, name=name)
        return rows

    def _drop_constraints_of(self, name):
        """The constraints of an ontology loaded before, which a relation
        of facts of the same name replaces in the symbol table: they stay
        in the constraints of the program."""
        symbol = Symbol(name)
        symbol_table = self.program_ir.symbol_table
        if only_constraints(symbol_table.get(symbol)):
            del symbol_table[symbol]

    def _check_not_constrained_in_enclosing_scope(self, name):
        symbol = Symbol(name)
        symbol_table = self.program_ir.symbol_table
        if (
            only_constraints(symbol_table.get(symbol))
            and symbol not in symbol_table._symbols
        ):
            raise NeuroLangException(
                f"The predicate {name} is constrained by an ontology "
                "loaded before this scope (by the engine); load this "
                "ontology there, or without individuals"
            )

    def _add_stated_types(self, rows):
        """The ``rdf:type`` facts of the files."""
        name = types_relation(self._type_predicate, "files").name
        before = self._loaded_rows(name, {name})
        self._add_types("files", before | set(rows))
        self._set_loaded_ontologies(stated_types=self._stated_types | {
            (x, c) for x, c in rows if c in self._class_names
        })

    def _add_types(self, source, rows, type_=ir.Unknown):
        """Types in a relation of their own that a rule of ``rdf:type``
        reads: the rules of a program can state more types,
        ``rdf:type(e, t) :- …``."""
        types = types_relation(self._type_predicate, source)
        self.add_tuple_set(rows, type_, types.name)
        if not self._has_types_of(source):
            x, c = Symbol.fresh(), Symbol.fresh()
            self.program_ir.walk(Union((Implication(
                Symbol(self._type_predicate)(x, c), types(x, c)
            ),)))

    def _has_types_of(self, source):
        rules = self.program_ir.symbol_table.get(Symbol(self._type_predicate))
        return rules is not None and types_relation(
            self._type_predicate, source
        ) in rules._symbols

    # What the ontologies loaded, in the symbol table: it follows its
    # scopes, as the constraints, rules and facts of the ontologies do.

    @property
    def _loaded_ontologies(self):
        loaded = self.program_ir.symbol_table.get(LOADED_ONTOLOGIES)
        return LoadedOntologies() if loaded is None else loaded.value

    def _set_loaded_ontologies(self, **changes):
        self.program_ir.symbol_table[LOADED_ONTOLOGIES] = Constant(
            self._loaded_ontologies._replace(**changes),
            auto_infer_type=False, verify_type=False,
        )

    @property
    def ontology_predicates(self):
        """The names of the predicates the loaded ontologies define."""
        return self._loaded_ontologies.predicates

    def _taken_names(self):
        """The IRI of each name of the loaded ontologies, None for the
        other symbols of the program."""
        taken = {s.name: None for s in self.program_ir.symbol_table}
        taken.update({
            name: iri for iri, name in self._loaded_ontologies.iri_names.items()
        })
        return taken

    @property
    def ontology_names(self):
        """The predicate of each class, and of each property, that the
        loaded ontologies declare, each by its IRI."""
        loaded = self._loaded_ontologies
        return loaded.declared_classes, loaded.property_names

    @property
    def ontology_object_properties(self):
        """The IRIs of the properties of the loaded ontologies declared
        ``owl:ObjectProperty``."""
        return self._loaded_ontologies.object_properties

    @property
    def connector_symbol(self):
        """The symbol of the labels of the classes of the ontologies,
        ``connector(entity, label)``, or None if none was loaded."""
        name = self._loaded_ontologies.connector
        return None if name is None else self.new_symbol(name=name)

    @property
    def _type_predicate(self):
        """The predicate of rdf:type (see _type_bridges)."""
        return self._loaded_ontologies.type_predicate

    def add_tuple_set(self, iterable, type_=ir.Unknown, name=None):
        # the types are one relation, by any of its names
        names = self._loaded_ontologies.term_names
        if name and names.get(name, name) == self._type_predicate:
            name = self._type_predicate
            if self._has_types_of("files"):
                # beside those of the files
                self._add_types("added", iterable, type_)
                return self.new_symbol(name=name)
        return super().add_tuple_set(iterable, type_, name)

    add_tuple_set.__doc__ = QueryBuilderDatalog.add_tuple_set.__doc__

    def _reads_types(self, expression):
        return super()._reads_types(
            self.program_ir.with_ontology_names(expression)
        )

    @property
    def _class_names(self):
        """The predicate of each class of the ontologies, by its IRI and
        its prefixed name."""
        return self._loaded_ontologies.class_names

    @property
    def _stated_types(self):
        """The (individual, class IRI) of the rdf:type facts of the
        files."""
        return self._loaded_ontologies.stated_types

    def _loaded_rows(self, name, loaded):
        """The rows of the relation ``name``, if one of the ``loaded``
        predicates of the ontologies, else none."""
        relation = self.program_ir.symbol_table.get(Symbol(name))
        if name not in loaded or not isinstance(relation, Constant):
            return set()
        return set(relation.value.itervalues())

    def _closed_world_rows(self, body, variables):
        """The rows of ``variables`` in ``body``, by the rules and facts of
        the program alone: the ontologies' constraints do not apply, and
        no predicate they derive, and no class, may be reached."""
        constraints = self.program_ir.constraints()
        constrained = {
            constraint.consequent.functor for constraint in constraints.formulas
        } | {
            Symbol(name) for name in self._class_names.values()
        } & constraints._symbols
        with self.scope:
            fresh = Symbol.fresh()
            self._add_resolved_rules(Implication(fresh(*variables), body))
            rule = self.program_ir.symbol_table[fresh].formulas[0]
            rules = reachable_code(rule, self.program_ir)
            reached = {
                atom.functor for r in rules.formulas
                for atom in extract_logic_atoms(r.antecedent)
            }
            if reached & constrained:
                return None
            # the classes without axioms, of the types the files state and
            # of those added from Python beside them
            added = types_relation(self._type_predicate, "added")
            self.program_ir.walk(Union(tuple(
                bridge for iri, name in self._class_names.items()
                if name in reached - self.program_ir.symbol_table.keys()
                for bridge in (
                    self._stated_bridge(iri, name),
                    *([self._type_bridge(added, iri, name)]
                      if self._has_types_of("added") else ()),
                )
            )))
            solution = self._solve_strata(rule)
            relation = solution.get(fresh)
            if relation is None:
                return set()
            return {
                tuple(row)
                for row in relation.value.unwrap()
            }

    def _add_resolved_rules(self, *rules):
        """Add to the current scope rules whose ``rdf:type`` atoms are those
        of the types stated: the classes they name were resolved before."""
        type_predicate = self._type_predicate
        self._set_loaded_ontologies(type_predicate=None)
        self.program_ir.walk(Union(rules))
        self._set_loaded_ontologies(type_predicate=type_predicate)

    def _stated_bridge(self, iri, name):
        stated = types_relation(self._type_predicate, "files")
        types = Symbol(self._type_predicate)
        symbols = self.program_ir.symbol_table
        if symbols[stated].value.is_empty() and types in symbols:
            # the files state no type: the types are those of the program
            stated = types
        return self._type_bridge(stated, iri, name)

    def _type_bridge(self, types, iri, name):
        x, k = Symbol.fresh(), Symbol.fresh()
        body = types(x, Constant[str](iri))
        if iri == str(OWL.Thing):
            classes = types_relation(self._type_predicate, "classes")
            body = Conjunction((types(x, k), classes(k)))
        return Implication(Symbol(name)(x), body)

    def _type_bridges(self, bodies):
        """
        The rules that make the instances of the classes of the
        ontologies from ``rdf:type``, RDF's meaning of it: ``C(x) :-
        rdf:type@files(x, <C>)`` for the types the files state, and, for a
        rule ``rdf:type(x, t) :- body`` of the program, ``C(x) :- body``
        with ``t`` the IRI of ``C``, or ``C(x) :- rdf:type(x, <C>)`` for a
        relation added from Python.  Only for the classes of which they
        give an instance, as the rewriting drops the rewritings over the
        others, and for those that nothing defines: they have no row.  Only
        for the classes that the rules or the ``bodies`` of the query read,
        themselves or through the constraints.  Each class takes its
        instances from the data that type them, of whatever type their
        values are.
        """
        if (
            self._type_predicate is None
            or "__constraints__" not in self.symbol_table
        ):
            return ()
        types = Symbol(self._type_predicate)
        stated = types_relation(self._type_predicate, "files")
        read = set().union(*(e._symbols for e in (*bodies, *(
            rules for rules in self.program_ir.intensional_database().values()
            if not only_constraints(rules)
        ))))
        if self.program_ir.open_world_predicates:
            # a negation of a class reads those disjoint with it
            read.update(*(names for _, names in self.program_ir.disjointness))
        # with no types, only the classes without axioms need a rule
        pending = list(read) if types in self.program_ir.symbol_table else []
        while pending:
            added = set().union(*(
                sigma.antecedent._symbols for sigma in
                self.program_ir.categorized_constraints.get(pending.pop(), ())
            )) - read
            read |= added
            pending += added
        # each individual is an owl:Thing, none is known without types
        thing = str(OWL.Thing)
        if types not in self.program_ir.symbol_table:
            read.discard(self._class_names.get(thing))
        classes = {
            iri: name for iri, name in self._class_names.items()
            if name in read
        }
        if not classes:
            return ()
        defined = {
            *self.program_ir.symbol_table,
            *self.program_ir.constraints()._symbols,
        }
        stated_classes = {thing, *(iri for _, iri in self._stated_types)}
        bridges = [
            self._stated_bridge(iri, classes[iri])
            for iri in sorted(classes)
            if iri in stated_classes or classes[iri] not in defined
        ]
        if thing in classes:
            bridges.append(self._type_bridge(types, thing, classes[thing]))
        rules = self.program_ir.symbol_table.get(types)
        if isinstance(rules, Constant):  # a relation added from Python
            self._check_constraints()
            iris = {iri for iri, in rules.value.projection(1).itervalues()}
            bridges += [
                self._type_bridge(types, iri, classes[iri])
                for iri in sorted(classes.keys() & iris)
            ]
        for rule in getattr(rules, "formulas", ()):
            if stated in rule.antecedent._symbols:
                continue
            instance, iri_term = rule.consequent.args
            if isinstance(iri_term, Constant) and iri_term.value not in classes:
                continue
            rows = self._closed_world_rows(
                rule.antecedent, tuple(
                    a for a in (instance, iri_term) if isinstance(a, Symbol)
                ),
            )
            # a constraint added after the rule can give a class it reads
            if rows is None or self.program_ir.with_classes(rule)[-1] != rule:
                raise NeuroLangException(
                    f"{self._type_predicate} is defined from a predicate the "
                    "ontology constrains: the types of the program must "
                    "come from its data"
                )
            if isinstance(iri_term, Symbol):
                iris = {row[-1] for row in rows}
            else:
                iris = {iri_term.value} if rows else set()
            for iri in sorted(classes.keys() & iris):
                bridges.append(Implication(
                    Symbol(classes[iri])(instance),
                    ReplaceExpressionWalker(
                        {iri_term: Constant[str](iri)}
                    ).walk(rule.antecedent) if isinstance(iri_term, Symbol)
                    else rule.antecedent,
                ))
        return tuple(bridges)

    def _values_of(self, variable, body):
        # it may have the name of a constant of the session
        fresh = Symbol.fresh()
        body = ReplaceFreeSymbolWalker({variable: fresh}).walk(body)
        return {
            value for value, in self._closed_world_rows(body, (fresh,))
            or ()
        }

    @property
    def current_program(self) -> List[fe.Expression]:
        """
        Returns the list of Front End Expressions that have
        currently been declared in the program, or through
        the program's constraints

        Returns
        -------
        List[fe.Expression]
            see description

        Examples
        --------
        >>> nl = NeurolangPDL()
        >>> P = nl.add_uniform_probabilistic_choice_over_set(
        ...     [("a",), ("b",), ("c",)], name="P"
        ... )
        >>> Q = nl.add_uniform_probabilistic_choice_over_set(
        ...     [("a",), ("d",), ("c",)], name="Q"
        ... )
        >>> with nl.scope as e:
        ...     e.Z[e.x, e.PROB[e.x]] = P[e.x] & Q[e.x]
        ...     cp = nl.current_program
        >>> cp
        [
            Z(x, ( PROB(x) )) ← ( P(x) ) ∧ ( Q(x) )
        ]
        """
        cp = []
        for constraint in self.program_ir.constraints().formulas:
            cp.append(self.frontend_translator.walk(constraint))
        cp += super().current_program
        return cp

    def _execute_query(
        self,
        head: typing.Union[fe.Symbol, Tuple[fe.Expression, ...]],
        predicate: fe.Expression,
        show_rewritten: bool = False,
        dry_run: bool = False,
        show_ra=False,
    ) -> Tuple[AbstractSet, Optional[ir.Symbol]]:
        """
        [Internal usage - documentation for developers]

        Performs an inferential query: will return as first output
        an AbstractSet with as many elements as solutions
        of the predicate query. AbstractSet's columns correspond to the
        expressions in the head.
        Typically, probabilities are abstracted and processed similar
        to symbols, though of different nature (see examples)
        If head expressions are arguments of a functor, the latter will
        be returned as the second output, defaulted as None

        Parameters
        ----------
        head : typing.Union[
            fe.Symbol,
            Tuple[fe.Expression, ...],
        ]
            see description
        predicate : Expression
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
        Tuple[AbstractSet, Optional[ir.Symbol]]
            see description

        Examples
        --------
        Note: example ran with pandas backend
        >>> nl = NeurolangPDL()
        >>> P = nl.add_uniform_probabilistic_choice_over_set(
        ...     [("a",), ("b",), ("c",)], name="P"
        ... )
        >>> Q = nl.add_uniform_probabilistic_choice_over_set(
        ...     [("a",), ("d",), ("c",)], name="Q"
        ... )
        >>> with nl.scope as e:
        ...     e.Z[e.x, e.PROB[e.x]] = P[e.x] & Q[e.x]
        ...     s1 = nl._execute_query(tuple(), e.Z[e.x, e.p])
        ...     s2 = nl._execute_query((e.x, ), e.Z[e.x, e.p])
        ...     s3 = nl._execute_query(e.Z[e.x, e.p], e.Z[e.x, e.p])
        >>> s1
        (
            C{
                Empty DataFrame
                Columns: []
                Index: [0, 1]
                : typing.AbstractSet
            },
            None
        )
        >>> s2
        (
            C{
                    x
                0   a
                1   c
                : typing.AbstractSet
            },
            None
        )
        >>> s3
        (
            C{
                    x   p
                0   a   0.111111
                1   c   0.111111
                : typing.AbstractSet
            },
            S{Z: Unknown}
        )
        """
        if _has_probability(head):
            return self._execute_probabilistic_head_query(
                head, predicate, show_rewritten=show_rewritten,
                dry_run=dry_run, show_ra=show_ra,
            )
        if not isinstance(predicate, Condition) and self._reads_types(
            predicate.expression
        ):
            # only a rule reads the classes it names
            return (
                self._execute_query_computing_terms if _computes_terms(head)
                else self._execute_query_through_rule
            )(head, predicate, show_rewritten, dry_run, show_ra)
        # a conditional body is solved through a rule, rewritten then
        with self._bridged(
            self._query_bodies(predicate)
        ), self._open_world_scope(
            () if isinstance(predicate, Condition) else tuple(
                Implication(atom, TRUE)
                for atom in extract_logic_atoms(predicate.expression)
            ),
            self._query_bodies(predicate),
        ):
            return self._execute_rewritten_query(
                head, predicate, show_rewritten, dry_run, show_ra
            )

    def _execute_rewritten_query(
        self, head, predicate, show_rewritten, dry_run, show_ra
    ):
        """The query of :meth:`_execute_query`, after the negations of the
        open-world ontologies are rewritten."""
        if (
            contains_expectation(predicate.expression)
            or contains_probability(predicate.expression)
            or session_values(predicate.expression, self.symbol_table)
        ):
            # an expectation, a probability or a constant of the session,
            # which only a rule rewrites
            return self._execute_query_computing_terms(
                head, predicate, show_rewritten, dry_run, show_ra
            )
        query_pred_symb = predicate.expression.functor
        query_pred_args = predicate.expression.args
        self._check_not_probabilistic(predicate.expression)

        # The probabilistic query path (below) assumes the predicate functor
        # maps to a rule entry (Union.formulas) in the program_ir symbol
        # table.  This holds when querying an IDB predicate defined by a
        # rule, but fails for:
        #   1. EDB predicates — symbol entry is a Constant (no .formulas).
        #   2. Conjunction queries (p(x), q(y)) — functor is `and_`, which
        #      is not in the symbol table at all.
        #   3. Heads computing a term, such as count(s): the path below
        #      only restricts the predicate's relation to its variables.
        # Conjunction queries, and any predicate when the program has an
        # ontology's constraints, are queried through a fresh rule defining
        # them, which takes the probabilistic path. The other cases, without
        # constraints, fall through to the base QueryBuilderDatalog
        # implementation, which creates a fresh query rule and only runs
        # the deterministic chase.
        # A predicate the ontology constrains, as ``headOf`` by
        # ``Dean(x) -> exists y. headOf(x, y)``, is queried as an EDB one:
        # its constraints are not rules to solve, they rewrite the rule.
        symbol_entry = self.program_ir.symbol_table.get(query_pred_symb, None)
        if query_pred_symb in self.program_ir.categorized_constraints:
            symbol_entry = None
        if _solved_as_query_rule(head, symbol_entry):
            is_edb = symbol_entry is None or isinstance(
                symbol_entry, ir.Constant
            )
            if is_edb and (
                "__constraints__" in self.symbol_table or (
                    symbol_entry is None and
                    self._depends_on_probabilistic_queries(predicate)
                )
            ):
                # The deterministic chase of the base implementation
                # neither solves the probabilistic queries a conjunction
                # may depend on nor applies the ontology's constraints.
                if _computes_terms(head):
                    return self._execute_query_computing_terms(
                        head, predicate, show_rewritten, dry_run, show_ra
                    )
                return self._execute_query_through_rule(
                    head, predicate, show_rewritten, dry_run, show_ra
                )
            if not is_edb and (
                _constraints_of(self) is not None
                or self._depends_on_probabilistic_queries(predicate)
            ):
                return self._execute_query_computing_terms(
                    head, predicate, show_rewritten, dry_run, show_ra
                )
            return super()._execute_query(
                head, predicate, show_rewritten=show_rewritten, dry_run=dry_run,
                show_ra=show_ra,
            )

        with self.scope:
            query, query_pred_args = self._query_rule(
                symbol_entry, predicate.expression
            )
            return self._solve_query_rule(
                head, query, query_pred_args, show_rewritten, dry_run, show_ra
            )

    @contextlib.contextmanager
    def _bridged(self, bodies=()):
        """Within a scope with the instances of the classes for the queries
        of the *bodies*, or for the solution (see :meth:`_type_bridges`)."""
        bridges = () if self._bridging else self._type_bridges(
            tuple(map(self.program_ir.with_ontology_names, bodies))
        )
        if not bridges:
            yield
            return
        self._bridging = True
        try:
            with self.scope:
                self._add_resolved_rules(*bridges)
                yield
        finally:
            self._bridging = False

    @contextlib.contextmanager
    def _open_world_scope(self, query=None, bodies=(), close=True):
        """Within a scope where the negations of open-world predicates of
        the rules ``query`` reach, or all, are rewritten, none if there
        are no such predicates (see ``_rewrite_open_world_negations``), and
        the transitive closures of on-demand relations are those relations
        (see ``_close_on_demand_paths``) unless *close* is false, as for a
        solution, which has them: *bodies* are those of the queries."""
        self._check_constraints()
        open_world = self._open_world_rules(query)
        closures = on_demand_closures(self.program_ir, bodies) if close else {}
        if not open_world and not closures:
            yield
            return
        with self.scope:
            if close:
                self._close_on_demand_paths(bodies, closures)
            while open_world:
                self._rewrite_open_world_negations(open_world)
                # the disjoint atoms these read now may reach other rules
                open_world = self._open_world_rules(query)
            yield

    def _open_world_rules(self, query=None):
        """The rules of the program with a negation of a predicate of an
        open-world ontology, among those the rules ``query`` reach, or
        all, none if it has no such ontology."""
        open_world = self.program_ir.open_world_predicates
        if not open_world:
            return ()
        rules = (
            get_list_of_intensional_rules(self.program_ir) if query is None
            else reachable_code(query, self.program_ir).formulas
        )
        return tuple(
            rule for rule in rules if not isinstance(rule, RightImplication)
            and (
                open_world_negations(rule.antecedent, open_world)
                or self._negates_open_world_formula(rule, open_world)
            )
        )

    def _negates_open_world_formula(self, rule, open_world):
        """The names of the predicates of ``open_world`` in the formulas
        ``rule`` negates, other than its atoms: the rule of a fresh
        predicate a formula is translated into (``~p(x, _)``,
        ``~(A(x) | B(x))``) is negated, in the closed world."""
        return sorted({
            atom.functor.name
            for literal in getattr(
                rule.antecedent, "formulas", (rule.antecedent,)
            )
            if isinstance(literal, Negation)
            and isinstance(getattr(literal.formula, "functor", None), Symbol)
            and literal.formula.functor.is_fresh
            for helper in iter_implications(
                self.program_ir.symbol_table.get(literal.formula.functor)
            )
            for atom in extract_logic_atoms(helper.antecedent)
            if atom.functor in open_world
        })

    def _rewrite_open_world_negations(self, rules):
        """
        Replace, in the current scope, the ``rules`` by their rewriting
        with the disjointness axioms of the open-world ontologies (see
        :func:`~nl_core.datalog.ontologies_rewriter.rewrite_open_world_negations`),
        with the rules of the auxiliary predicates they read, and an empty
        relation for each one without rules. Done before the program is
        stratified and rewritten with magic sets, these see the predicates
        the negations read.
        """
        open_world = self.program_ir.open_world_predicates
        symbol_table = self.program_ir.symbol_table
        known = self.program_ir.constraints()._symbols
        read = {
            atom.functor for rule in rules
            for atom in extract_logic_atoms(rule.antecedent)
        }
        # a disjoint predicate without facts, rules or constraints gives
        # nothing
        partners = {
            functor: tuple(
                (general, other) for general, other in pairs
                if other.functor in symbol_table or other.functor in known
            )
            for functor, pairs in self._open_world_partners().items()
            if functor in read
        }
        replaced, auxiliary_rules, empty = {}, [], []
        for rule in rules:
            negated = self._negates_open_world_formula(rule, open_world)
            if negated:
                raise NeuroLangException(
                    "The negation of a formula with "
                    f"{', '.join(negated)}, of an ontology loaded with "
                    "negation 'open', as one with an anonymous variable, "
                    "is not supported: negate atoms whose arguments are "
                    "variables of the rule or constants"
                )
            replaced[rule], aux_rules, auxiliary = (
                self._open_world_rewriting(rule, partners)
            )
            auxiliary_rules += aux_rules
            if auxiliary is not None and not aux_rules:
                empty.append(auxiliary)
        for functor in {rule.consequent.functor for rule in replaced}:
            symbol_table[functor] = Union(tuple(
                replaced.get(rule, rule)
                for rule in symbol_table[functor].formulas
            ))
        self.program_ir.walk(Union(tuple(auxiliary_rules)))
        for auxiliary in empty:
            self.program_ir.add_extensional_predicate_from_tuples(
                auxiliary.functor, empty_relation(len(auxiliary.args)).value
            )

    @instance_lru_cache(
        key_fn=lambda rule, partners: (rule, frozenset(
            other.functor for pairs in partners.values()
            for _, other in pairs
        )),
        maxsize=128, valid_while=_constraints_of,
    )
    def _open_world_rewriting(self, rule, partners):
        """The rewriting of ``rule`` with ``partners``, the same while the
        ontologies are and the predicates of the partners the program
        knows: its auxiliary predicates are then those of the rewritten
        program solved before, whose rewriting with the constraints is
        cached."""
        return rewrite_open_world_negations(
            rule, self.program_ir.open_world_predicates, partners
        )

    @instance_lru_cache(
        key_fn=lambda: None, maxsize=1, valid_while=_constraints_of
    )
    def _open_world_partners(self):
        return open_world_partners(
            self.program_ir.get_constraints(), self.program_ir.disjointness
        )

    def _query_rule(self, symbol_entry, query_atom):
        """
        Return the rule to solve for ``query_atom`` and its head's arguments.

        When the arguments of ``query_atom`` are not all distinct
        variables, the rule is a fresh one,
        ``q(v) :- query_atom`` with ``v`` the variables of ``query_atom``,
        which are returned, added to the program: magic sets then restrict
        the solved rules to the constants and repeated variables of
        ``query_atom``. Otherwise the rule is the first of
        ``symbol_entry``, the rules of the query predicate, and the
        arguments are those of ``query_atom``.
        """
        args = query_atom.args
        variables = tuple(extract_logic_free_variables(query_atom))
        if variables == args:
            return symbol_entry.formulas[0], args
        goal = ir.Symbol.fresh()
        self.program_ir.walk(Implication(goal(*variables), query_atom))
        return self.program_ir.symbol_table[goal].formulas[0], variables

    def _solve_query_rule(
        self, head, query, query_pred_args, show_rewritten, dry_run, show_ra
    ):
        """
        Solve the rule ``query`` and restrict its solution to ``head``.

        ``query_pred_args`` are the arguments of the query predicate, the
        consequent of ``query``; the other parameters and the result are
        those of :meth:`_execute_query`.
        """
        options = show_ra_options(show_ra)
        if options is not None:
            return self._show_ra_query(
                query, options, show_rewritten, dry_run,
                (self._query_head_symbols(head)[0], query_pred_args),
            )

        solved = self._solve_rewritten(query, show_rewritten, dry_run)
        if solved is None:
            return ir.Constant(WrappedRelationalAlgebraFrozenSet()), None
        solution, query_pred_symb = solved

        head_symbols, functor_orig = self._query_head_symbols(head)
        solution = self._restrict_to_query_solution(
            head_symbols, query_pred_symb, query_pred_args, solution
        )
        if functor_orig is None:
            solution = solution.value
        return solution, functor_orig

    def _solve_rewritten(self, query, show_rewritten, dry_run):
        """
        Solve ``query``, rewritten with magic sets if it can be.

        The rewritten program is printed, within the scope holding the
        magic rules it needs, when ``show_rewritten`` or ``dry_run`` is
        set. When the query cannot be rewritten, ``query`` itself is
        printed and solved. Return the solution and the symbol of the
        solved query predicate, or None for a dry run.
        """
        try:
            magic_query, magic_rules = self._magic_rewrite_query(query)
            with self.scope:
                self._add_resolved_rules(*magic_rules.formulas)
                if self._handle_rewritten_output(
                    magic_query, show_rewritten, dry_run
                ):
                    return None
                solution = self._solve(magic_query)
                return solution, magic_query.consequent.functor
        except (InvalidMagicSetError, UnsupportedProgramError, SymbolNotFoundError):
            if self._handle_rewritten_output(
                query, show_rewritten, dry_run
            ):
                return None
            return self._solve(query), query.consequent.functor

    @staticmethod
    def _check_query_head(head, predicate) -> None:
        """
        See :meth:`QueryBuilderDatalog._check_query_head`; a conditional
        body, a Condition of front-end expressions, is checked as the
        rule body '//' builds of it.
        """
        if isinstance(predicate, Condition):
            predicate = predicate.conditioned // predicate.conditioning
        QueryBuilderDatalog._check_query_head(head, predicate)

    def _execute_probabilistic_head_query(self, head, predicate, **options):
        """
        Answer a query whose head has a probability, as ``ans(x, PROB(x))``.

        Only a rule computes a probability: the query becomes the rule
        ``q(x, PROB(x)) :- predicate`` of a fresh ``q``, which is queried
        in a scope closed on return, and whose columns are named after
        the query's head.
        """
        if isinstance(predicate, Condition):
            # a conditional body reaches the query as a Condition of
            # front-end expressions; '//' builds it as a rule body
            predicate = predicate.conditioned // predicate.conditioning
        variables = tuple(self.new_symbol() for _ in head)
        with self.scope:
            rule_symbol = self.new_symbol()
            self._declare_implication(rule_symbol(*head), predicate)
            solution, _ = self._execute_query(
                variables, rule_symbol(*variables), **options
            )
        if isinstance(solution, ir.Constant):
            # nothing was solved: the rules or their plans were printed
            return solution, None
        names = self._parameter_names(h.expression for h in head)
        return solution.rename_columns(
            {v.expression.name: name for v, name in zip(variables, names)}
        ), None

    def _solve_queries(self, queries, show_rewritten=False, dry_run=False):
        """
        Solve the *queries* together, each rewritten with magic sets for
        its own bindings: the program of all of them is stratified and
        solved once, so that what they share is computed once.

        Each query is the rule ``fresh(head) :- body`` of a fresh
        predicate, as in :meth:`_execute_query_computing_terms`, so that
        heads computing terms and probabilities are solved as any other.
        See :meth:`QueryBuilderDatalog._solve_queries`.
        """
        with self.scope:
            prepared = []
            for head, body in queries:
                self._check_not_probabilistic(body.expression)
                fresh = self.new_symbol()
                self._declare_query(fresh(*head), body)
                variables = tuple(self.new_symbol() for _ in head)
                rule = self.program_ir.symbol_table[
                    fresh.expression
                ].formulas[0]
                prepared.append((head, variables, rule))
            with self._bridged(), self._open_world_scope(
                tuple(rule for _, _, rule in prepared)
            ):
                rewritten = [
                    self._rewrite_or_keep(rule) for _, _, rule in prepared
                ]
                with self.scope:
                    self._add_resolved_rules(*self._union_of_rules(
                        rules for _, rules in rewritten
                    ).formulas)
                    goals = [goal for goal, _ in rewritten]
                    if self._handle_rewritten_output(
                        goals, show_rewritten, dry_run
                    ):
                        return None
                    solution = self._solve(goals)
                return [
                    self._joint_answer(head, variables, rule, goal, solution)
                    for (head, variables, rule), (goal, _)
                    in zip(prepared, rewritten)
                ]

    def _rewrite_or_keep(self, query):
        """
        Return ``query`` rewritten with magic sets, and the magic rules it
        needs, or ``query`` itself, without rules, if it cannot be.
        """
        try:
            return self._magic_rewrite_query(query)
        except (
            InvalidMagicSetError, UnsupportedProgramError, SymbolNotFoundError
        ):
            return query, Union(())

    def _joint_answer(self, head, variables, rule, goal, solution):
        """
        Return the answer of the query *head*, whose rule is *rule*,
        rewritten as *goal*, from the *solution* of the queries.
        """
        symbols = tuple(v.expression for v in variables)
        answer = self._restrict_to_query_solution(
            symbols, goal.consequent.functor, symbols, solution
        )
        names = self._parameter_names(h.expression for h in head)
        answer = answer.value.rename_columns(
            dict(zip(answer.value.columns, names))
        )
        if len(head) == 0:
            return len(answer) > 0
        return answer

    def _depends_on_probabilistic_queries(self, predicate):
        """Whether the rules ``predicate`` depends on have probabilistic
        queries, which the deterministic chase does not solve."""
        with self.scope:
            try:
                idbs = stratify_program(
                    self._declare_fresh_rule(predicate)[1], self.program_ir
                )
            except SymbolNotFoundError:
                # Left to the base implementation, which reports it.
                return False
        return bool(idbs.get("probabilistic", Union(tuple())).formulas)

    def _check_not_probabilistic(self, atom):
        """Raise the error of a query on a probabilistic predicate."""
        functor = getattr(atom, "functor", None)
        if is_probabilistic_predicate_symbol(functor, self.program_ir):
            raise self._probabilistic_query_error(atom)

    def _probabilistic_query_error(self, atom):
        """
        Return the error of a query on the probabilistic predicate of
        ``atom``, naming the probabilistic predicates the query uses
        outside PROB[...] and writing, from the query's atoms, the
        PROB[...] queries to use instead.

        ``atom`` is the queried atom, or that of the fresh rule the query
        is solved through, whose body has the atoms of the query.
        """
        body = atom
        bodies = [atom]
        entry = self.program_ir.symbol_table.get(atom.functor, None)
        if atom.functor.is_fresh and hasattr(entry, "formulas"):
            body = entry.formulas[0].antecedent
            bodies = [
                rule.antecedent for rule in reachable_code_from_query(
                    tuple(iter_implications(entry)), self.program_ir
                ).formulas
            ] or bodies
        atoms = [
            a for antecedent in bodies
            for a in ExtractRelationalAtoms().walk(antecedent)
            if not a.functor.is_fresh
            and is_probabilistic_predicate_symbol(a.functor, self.program_ir)
        ] or [atom]
        names = list(dict.fromkeys(a.functor.name for a in atoms))
        one = len(names) == 1
        queries = list(dict.fromkeys(
            filter(None, (_prob_query((a,)) for a in atoms))
        ))
        message = (
            "Queries on probabilistic predicates are not supported: "
            f"{', '.join(names)} {'is' if one else 'are'} probabilistic. "
        )
        if queries:
            message += (
                f"To list {'its' if one else 'their'} tuples with their "
                f"probabilities, write {' or '.join(queries)}; to"
            )
        else:
            message += "To"
        message += (
            f" use {'it' if one else 'them'} in a condition, put the whole "
            "condition inside PROB[...]"
        )
        condition = _prob_query(
            body.formulas if isinstance(body, Conjunction) else ()
        )
        if condition:
            message += f", as in {condition}"
        return UnsupportedQueryError(message + ".")

    def _execute_query_through_rule(
        self, head, predicate, show_rewritten, dry_run, show_ra
    ):
        """
        Run the query of ``predicate`` through a fresh rule defining it.

        The rule ``fresh(x, ...) :- predicate``, over the free variables
        of ``predicate`` in ``head``, lives in a scope closed on return;
        querying it rewrites the program with the ontology's constraints,
        whose existentials only rewrite atoms of variables not in its head.
        """
        with self.scope:
            atom, _ = self._declare_fresh_rule(predicate, head)
            return self._execute_query(
                head, fe.Expression(self, atom),
                show_rewritten=show_rewritten, dry_run=dry_run,
                show_ra=show_ra,
            )

    def _execute_query_computing_terms(
        self, head, predicate, show_rewritten, dry_run, show_ra
    ):
        """
        Run a query whose head computes terms, such as the aggregate
        ``max(p)``, over probabilistic queries: the deterministic chase of
        the base implementation does not solve them, the rule
        ``fresh(head) :- predicate`` is solved as any other.
        """
        with self.scope:
            fresh = self.new_symbol()
            self._declare_query(fresh(*head), predicate)
            variables = tuple(self.new_symbol() for _ in head)
            solution, _ = self._execute_query(
                variables, fresh(*variables),
                show_rewritten=show_rewritten, dry_run=dry_run,
                show_ra=show_ra,
            )
        if isinstance(solution, ir.Constant):
            # Nothing was run (dry_run, show_ra).
            return solution, None
        names = self._parameter_names(h.expression for h in head)
        return solution.rename_columns(
            dict(zip(solution.columns, names))
        ), None

    def _declare_fresh_rule(self, predicate, head=None):
        """Declare, in the current scope, the rule ``fresh(x, ...) :-
        predicate`` over the free variables of ``predicate``, those in the
        query's ``head`` if given, and return its head and the rule as
        stored in the program, where a constant can replace a variable."""
        variables = extract_logic_free_variables(predicate.expression)
        if head is None:
            variables -= set(session_values(
                predicate.expression, self.program_ir.symbol_table
            ))
        else:
            variables &= set().union(*(
                h._symbols for h in self._query_head_symbols(head)[0]
            ))
        variables = tuple(sorted(variables, key=lambda symbol: symbol.name))
        atom = ir.Symbol.fresh()(*variables)
        self.program_ir.walk(Union((Implication(
            atom,
            self.translate_expression_to_datalog.walk(predicate.expression),
        ),)))
        return atom, self.program_ir.symbol_table[atom.functor].formulas[0]

    @staticmethod
    def _query_head_symbols(head):
        """
        Return the symbols of a query's head and its functor, if any.

        ``head`` is a tuple of expressions, or a predicate such as
        ``r(x, y)``, whose functor is returned (None for a tuple).
        """
        if not isinstance(head, tuple):
            # assumes head is a predicate e.g. r(x, y)
            return tuple(head.expression.args), head.expression.functor
        return tuple(t.expression for t in head), None

    def _magic_rewrite_query(self, query):
        """
        Rewrite ``query`` with magic sets.

        The rewriting is done in a scope that is closed on return, so the
        program is left unchanged. Return the rewritten query and the
        magic rules it needs.
        """
        try:
            return self._magic_rewrite_query_seeded(query, True)
        except (
            NewRecursionInMagicSetsRewriteError, NoConstantPredicateFoundError
        ):
            # not seeding only binds less: it would bind nothing either,
            # and it would not undo a recursion of the rewrite's own
            raise
        except (
            InvalidMagicSetError, UnsupportedProgramError, SymbolNotFoundError
        ):
            return self._magic_rewrite_query_seeded(query, False)

    def _magic_rewrite_query_seeded(self, query, seed_from_edb):
        """
        Rewrite ``query`` with magic sets, the literals of the extensional
        database with a constant binding variables if ``seed_from_edb``
        (see :class:`~neurolang.datalog.magic_sets.LeftToRightSIPS`).
        """
        # the constants in the head of ``query``, the first rule of its
        # predicate, do not bind the others
        head = query.consequent
        with self.scope:
            goal, magic_rules = magic_rewrite(
                head.functor(*(Symbol.fresh() for _ in head.args)),
                self.program_ir, seed_from_edb
            )
            self._add_resolved_rules(*magic_rules.formulas)
            magic_query = self.program_ir.symbol_table[goal].formulas[0]
            return probabilistic_postprocess_magic_rules(
                self.program_ir, magic_query, magic_rules
            )

    def _show_ra_query(
        self, query, options, show_rewritten, dry_run, query_atom
    ):
        """
        Print the RA plans of ``query`` instead of solving it.

        As in :meth:`_execute_query`, the plans are those of the query
        rewritten with magic sets, or of ``query`` itself when the rewritten
        query cannot be solved, followed by the restriction of the query
        predicate's relation to the query, whose head symbols and query
        predicate arguments are ``query_atom``. Errors raised while
        building the plans of ``query`` reach the caller. ``options`` is
        the :class:`~neurolang.frontend.show_ra.ShowRAOptions` of the
        display. An empty set is returned.
        """
        stratum_solver = ShowRAStratumSolver(
            self, options, generated_query_symbol(query)
        )
        try:
            magic_query, magic_rules = self._magic_rewrite_query(query)
            query_pred_symb = stratum_solver.query_predicate(
                query, magic_query
            )
            with self.scope:
                self._add_resolved_rules(*magic_rules.formulas)
                self._handle_rewritten_output(
                    magic_query, show_rewritten, dry_run, show_ra=True
                )
                solution = self._solve(
                    magic_query, stratum_solver=stratum_solver
                )
        except (InvalidMagicSetError, UnsupportedProgramError, SymbolNotFoundError):
            self._handle_rewritten_output(
                query, show_rewritten, dry_run, show_ra=True
            )
            solution = self._solve(query, stratum_solver=stratum_solver)
            query_pred_symb = query.consequent.functor
        head_symbols, query_pred_args = query_atom
        stratum_solver.print_query(
            head_symbols, query_pred_symb(*query_pred_args), solution
        )
        return ir.Constant(WrappedRelationalAlgebraFrozenSet()), None

    def solve_all(self, show_ra=False) -> Dict[str, NamedRelationalAlgebraFrozenSet]:
        """
        Returns a dictionary of "predicate_name": "Content"
        for all elements in the solution of the Datalog program.
        Typically, probabilities are abstracted and processed similar
        to symbols, though of different nature (see examples)

        Parameters
        ----------
        show_ra : bool or ShowRAOptions, optional
            If True, print the named RA expression of each rule instead
            of evaluating it, and return an empty solution. A
            :class:`~neurolang.frontend.show_ra.ShowRAOptions` selects how
            the plans are displayed.

        Returns
        -------
        Dict[str, NamedRelationalAlgebraFrozenSet]
            extensional and intentional facts that have been derived
            through the current program, optionally with probabilities

        Notes
        -----
        The rows with known values that constraints give a predicate are in
        the solution when a rule reads it: the engine applies the constraints
        the rules need.

        Examples
        --------
        Note: example ran with pandas backend
        >>> nl = NeurolangPDL()
        >>> P = nl.add_uniform_probabilistic_choice_over_set(
        ...     [("a",), ("b",), ("c",)], name="P"
        ... )
        >>> Q = nl.add_uniform_probabilistic_choice_over_set(
        ...     [("a",), ("d",), ("c",)], name="Q"
        ... )
        >>> with nl.scope as e:
        ...     e.Z[e.PROB[e.x], e.x] = P[e.x] & Q[e.x]
        ...     solution = nl.solve_all()
        """
        with self._bridged(), self._open_world_scope(close=False):
            solution_ir = self._solve(show_ra=show_ra)
            return self._solution_to_named_sets(solution_ir)

    def _solve(self, query=None, show_ra=False, stratum_solver=None):
        """
        Solve the program, restricted to ``query`` when given.

        The strata are solved by ``stratum_solver``; when it is None, a
        :class:`StratumSolver` or, if ``show_ra`` requests it, a
        :class:`~neurolang.frontend.show_ra.ShowRAStratumSolver`.
        """
        with self._rewritten_with_ontology(query) as (added, copies):
            solution = self._solve_strata(query, show_ra, stratum_solver)
        # a predicate the chase derives into, with facts or no rule, has
        # its values in its copy
        for name, copy in copies.items():
            if copy in solution:
                solution[Symbol(name)] = solution[copy]
        for symbol in added & solution.keys():
            del solution[symbol]
        return solution

    def _solve_strata(self, query=None, show_ra=False, stratum_solver=None):
        """Solve the strata of the program, restricted to ``query``."""
        idbs = stratify_program(query, self.program_ir)
        det_idb = idbs.get("deterministic", Union(tuple()))
        prob_idb = idbs.get("probabilistic", Union(tuple()))
        postprob_idb = idbs.get("post_probabilistic", Union(tuple()))
        if query is not None:
            readers, kept = prob_idb.formulas + postprob_idb.formulas, ()
            if "__constraints__" in self.symbol_table:
                # the ontology's constraints rewrite the deterministic
                # rules, which are not restricted
                kept = self.program_ir.constraints()._symbols
            det_idb = self._restricted_rules(
                det_idb,
                query if isinstance(query, (list, tuple)) else (query,),
                readers, kept,
            )
        if stratum_solver is None:
            stratum_solver = self._stratum_solver(show_ra_options(show_ra))
        solution = stratum_solver.deterministic(det_idb)
        if prob_idb.formulas:
            solution = stratum_solver.probabilistic(solution, prob_idb)
        if postprob_idb.formulas:
            solution = stratum_solver.postprobabilistic(
                solution, postprob_idb
            )
        return solution

    def _stratum_solver(self, show_ra_opts):
        """Return the stratum solver for the ShowRAOptions (or None)."""
        if show_ra_opts is None:
            return StratumSolver(self)
        return ShowRAStratumSolver(self, show_ra_opts)

    def _solve_deterministic_stratum(self, det_idb):
        '''Resolution of the deterministic stratum. In case there
        are entries in the symbol table under the key __constraints__,
        the program has been rewritten (see `_rewritten_with_ontology`)
        and the resulting stratum is assigned to the variable
        `current_program_rewritten` to provide a way to access this
        information.

        Parameters
        ----------
        det_idb : typing.Union
            union of rules composing the deterministic stratum.

        Returns
        -------
        Result obtained after resolution of the deterministic stratum
        '''
        if "__constraints__" in self.symbol_table:
            self.current_program_rewritten = det_idb
        chase = self.chase_class(self.program_ir, rules=det_idb)
        return chase.build_chase_solution()

    @contextlib.contextmanager
    def _rewritten_with_ontology(self, query=None):
        """
        Within a scope where the rules ``query`` reaches, or all, are
        replaced by their rewriting with the constraints of the ontologies,
        as ``_open_world_scope`` does for negations. The program is then
        stratified: the rewritings over probabilistic facts go to the
        probabilistic stratum, the others to the deterministic one.
        Yields the predicates the rewriting adds, those of the chased
        constraints and their copies, which are not in the solution, and
        the copies by the name of the predicate they replace.
        """
        if _constraints_of(self) is None:
            yield frozenset(), {}
            return
        rules = reachable_code_from_query(query, self.program_ir)
        holds = self._constraints_hold()
        rewriting, copies, cut_warning, cut_heads = self._rewrite_det_idb(
            rules, holds, frozenset(edb_with_prob_symbols(self.program_ir)),
        )
        by_head = collections.defaultdict(list)
        for rule in rewriting.formulas:
            by_head[rule.consequent.functor].append(rule)
        if cut_warning is not None:
            constrained = set(
                map(Symbol, self._constraints_that_can_hold(holds))
            )
            sigmas = tuple(
                sigma for sigmas in self._constraints_that_can_hold(holds)
                .values() for sigma in sigmas
            )
            affected = symbols_depending_on(rules.formulas + sigmas, cut_heads)
            if any(
                atom.functor in affected
                for rule in rules.formulas
                for atom in extract_logic_atoms(rule.antecedent)
            ):
                warnings.warn(cut_warning, CutRewritingWarning)
            negated = affected & {
                atom.functor
                for rule in rules.formulas
                for negation in open_world_negations(
                    rule.antecedent, affected
                )
                for atom in extract_logic_atoms(negation.formula)
            }
            if negated:
                raise UnsupportedQueryError(
                    CUT_REWRITING_NEGATION_ERROR.format(names=", ".join(sorted(
                        symbol.name for symbol in constrained
                        if negated & symbols_depending_on(
                            rules.formulas, {symbol}
                        )
                    )))
                )
        with self.scope:
            for head, head_rules in by_head.items():
                self.program_ir.symbol_table[
                    head.cast(UnionOfConjunctiveQueries)
                ] = Union(tuple(head_rules))
            # a predicate whose rewriting is dead has no rule: it is empty
            dead = {
                atom.functor: len(atom.args)
                for rule in rewriting.formulas
                for atom in extract_logic_atoms(rule.antecedent)
                if isinstance(atom.functor, Symbol)
                and atom.functor.is_fresh
                and atom.functor not in self.program_ir.symbol_table
                and atom.functor not in by_head
            }
            for functor, arity in dead.items():
                self.program_ir.add_extensional_predicate_from_tuples(
                    functor, empty_relation(arity).value
                )
            yield frozenset(
                symbol for symbol in (by_head.keys() | dead.keys()) - {
                    rule.consequent.functor for rule in rules.formulas
                }
                if symbol.is_fresh
            ), copies

    def _check_constraints(self):
        """Refuse a constraint, written or read from an ontology, with a
        probabilistic predicate."""
        program = self.program_ir
        constraints = _constraints_of(self)
        if constraints is None or not (
            program.pfact_pred_symbs or program.pchoice_pred_symbs
        ):
            return
        constrained = {
            atom.functor
            for atom in constraints.computed_once(extract_logic_atoms)
        } | {
            Symbol(name) for _, names in program.disjointness for name in names
        }
        if self._type_predicate is not None:  # it gives those of the classes
            constrained.add(Symbol(self._type_predicate))
        found = constrained & random_predicate_symbols(program)
        if found:
            # a fresh one is a part of a body
            names = sorted(s.name for s in found if not s.is_fresh)
            raise UnsupportedProgramError(
                "Constraints only have deterministic predicates, and these "
                f"are probabilistic: {', '.join(names) or 'a part of a body'}."
                " Write a rule instead of the constraint, as `c(x) :- p(x)`, "
                "or give the probabilistic facts another name. In the REPL, "
                ".drop forgets facts and rules, .clear also constraints and "
                "ontologies."
            )

    def _constraints_hold(self):
        """The predicates of the constraints that have facts or rules."""
        symbol_table = self.program_ir.symbol_table
        return frozenset(
            symbol for symbol in {
                atom.functor
                for constraint in self.program_ir.constraints().formulas
                for atom in extract_logic_atoms(constraint)
            }
            if not only_constraints(symbol_table.get(symbol, Union(())))
        )

    def _solve_probabilistic_stratum(self, solution, prob_idb):
        CheckPredicateArities(self.program_ir).walk(prob_idb)
        pfact_edb = self.program_ir.probabilistic_facts()
        pchoice_edb = self.program_ir.probabilistic_choices()
        det_solution = with_empty_relations(
            solution, prob_idb, self.program_ir
        )
        prob_solution = compute_probabilistic_solution(
            det_solution,
            pfact_edb,
            pchoice_edb,
            prob_idb,
            tuple(
                zip(
                    self.probabilistic_solvers,
                    self.probabilistic_marg_solvers,
                )
            ),
            self.check_qbased_pfact_tuple_unicity,
            self.program_ir.builtins(),
        )

        wlq_symbs = set(
            rule.consequent.functor
            for rule in prob_idb.formulas
            if is_within_language_prob_query(rule)
        )
        solution.update(
            {
                pred_symb: relation
                for pred_symb, relation in prob_solution.items()
                if pred_symb in wlq_symbs
            }
        )
        return solution

    def _build_postprobabilistic_solver(self, solution, postprob_idb):
        """
        Build the solver of the post-probabilistic deterministic stratum.

        The relations of ``solution`` become extensional predicates, with
        the empty ones the rules use (a probabilistic query without answer
        is not in the solution, and the rules reading it, an aggregation
        among them, need it to be stratified), the builtins of the program
        and its relations read on demand are copied, and the rules of
        ``postprob_idb`` are added.
        """
        solver = RegionFrontendCPLogicSolver()
        on_demand = {
            symbol: stored
            for symbol, stored in self.program_ir.extensional_database(
            ).items()
            if isinstance(stored.value, OnDemandRelationalAlgebraSet)
        }
        for psymb, relation in with_empty_relations(
            {**dict(solution.items()), **on_demand}, postprob_idb,
            self.program_ir
        ).items():
            if psymb in on_demand:
                continue
            solver.add_extensional_predicate_from_tuples(
                psymb,
                relation.value,
            )
        for builtin_symb in self.program_ir.builtins():
            solver.symbol_table[builtin_symb] = self.program_ir.symbol_table[
                builtin_symb
            ]
        for symbol, stored in on_demand.items():
            solver.symbol_table[symbol] = stored
        solver.walk(postprob_idb)
        return solver

    def _solve_postprobabilistic_deterministic_stratum(
        self, solution, postprob_idb, make_chase=None
    ):
        """
        Solve the post-probabilistic deterministic stratum.

        The rules of ``postprob_idb`` are run over ``solution`` by the
        chases ``make_chase(program, rules)`` returns, by default chases
        of the engine's chase class.
        """
        if make_chase is None:
            def make_chase(program, rules):
                return self.chase_class(program, rules=rules)
        solver = self._build_postprobabilistic_solver(solution, postprob_idb)
        chase = make_chase(solver, postprob_idb)
        solution = chase.build_chase_solution()
        return solution

    @staticmethod
    def _restrict_to_query_solution(
        head_symbols, pred_symb, pred_args, solution
    ):
        """
        Based on a solution instance and a query predicate symbol and args,
        retrieve the relation whose columns correspond to symbols in the head
        of the query.
        """
        # return an empty set when empty solution (reported in GH481)
        if pred_symb not in solution:
            return ir.Constant[AbstractSet](
                NamedRelationalAlgebraFrozenSet(
                    _symbol_names(head_symbols), []
                )
            )
        query_solution = solution[pred_symb].value.unwrap()
        query_row_type = solution[pred_symb].value.row_type
        check_predicate_arity(
            pred_symb.name, query_solution.arity, len(pred_args)
        )
        constant_selection = {
            i: c.value for i, c in enumerate(pred_args)
            if isinstance(c, ir.Constant)
        }
        if constant_selection:
            query_solution = query_solution.selection(constant_selection)
        if len(pred_args) == len(head_symbols):
            cols = list(
                arg.name if isinstance(arg, ir.Symbol) else symb.name
                for arg, symb in zip(pred_args, head_symbols)
            )
        else:
            cols = list(
                arg.name if isinstance(arg, ir.Symbol)
                else ir.Symbol.fresh().name
                for arg in pred_args
            )
        query_solution = NamedRelationalAlgebraFrozenSet(cols, query_solution)
        query_solution = query_solution.projection(
            *(symb.name for symb in head_symbols)
        )
        type_args = get_args(query_row_type)
        proj_row_type = tuple(
            type_args[cols.index(symb.name)] for symb in head_symbols
        )
        query_solution.row_type = replace_type_variable_fix_python36_37(
            query_row_type, proj_row_type
        )
        return ir.Constant[AbstractSet](query_solution)

    @instance_lru_cache(
        key_fn=lambda det_idb, holds, stored: (
            frozenset(det_idb.formulas), holds, stored,
            config.getint("ONTOLOGIES", "max_rewritings"),
        ),
        maxsize=32, valid_while=_constraints_of,
    )
    def _rewrite_det_idb(self, det_idb, holds, stored):
        """Xrewrite det_idb against ontology constraints, LRU-cached per instance.
        Only the constraints whose antecedent can hold, from their
        predicates ``holds`` with facts or rules, are used. ``stored`` are
        the predicates with facts, which the chased constraints cannot
        derive into (see ``chase_rules``).

        Returns the rewriting, the copies of ``chase_rules``, and the
        warning of its cut, if any, and the heads of the cut rewriting,
        cached with it so that every query using it warns.

        Only the Xrewrite step is cached: EDB added after load_ontology()
        remains visible.
        Cache is invalidated when the constraints change (an ontology is
        loaded, a scope is popped).
        """
        return self._rewrite_program_with_ontology(det_idb, holds, stored)

    @instance_lru_cache(
        key_fn=lambda holds: holds, maxsize=4, valid_while=_constraints_of
    )
    def _constraints_that_can_hold(self, holds):
        return constraints_that_can_hold(
            self.program_ir.get_constraints(), holds
        )

    @instance_lru_cache(
        key_fn=lambda holds: (holds, config.getint(
            "ONTOLOGIES", "max_rewritings"
        )),
        maxsize=4, valid_while=_constraints_of
    )
    def _projecting_rewritings(self, holds):
        """The rewritings of the projecting constraints that can hold, the
        same for every query, which can have values, the predicates
        with values with them, and the warning if they were cut."""
        constraints = self._constraints_that_can_hold(holds)
        rewriter = OntologyRewriter(
            Union(projecting_rules(constraints)), constraints, chased=True
        )
        rules, valued, _ = valued_rules(
            constraints, holds, rewriter.Xrewrite()
        )
        return tuple(rules), frozenset(valued), rewriter.cut_warning

    @staticmethod
    def _unify_variable_equalities(rule):
        """``rule`` with the variables it equates unified, as XRewrite takes
        an equality for an occurrence of its variables; a rule equating a
        variable to a constant is kept, as equating it to two constants
        unifies to a ⊥ body, which XRewrite cannot read."""
        if any(
            is_symb_to_const_equality(predicate)
            for predicate in extract_logic_predicates(rule.antecedent)
        ):
            return rule
        return UnifyVariableEqualities().walk(rule)

    def _rewrite_program_with_ontology(
        self, deterministic_program, holds, stored
    ):
        """Xrewrite with the constraints that can hold, those without
        existential variables only on values they introduce, after unifying
        the variables that the rules equate; the chase applies the latter,
        as rules, to the named values, with the rewritings of those that
        project a variable out. Returns the rewriting, the copies of
        ``chase_rules``, the warning of the cut, if any, and the heads of the
        cut rewriting."""
        constraints = self._constraints_that_can_hold(holds)
        carries = {}
        rewriter = OntologyRewriter(
            Union(sum((
                _split_aggregation(
                    self._unify_variable_equalities(rule), constraints,
                    carries
                )
                for written in deterministic_program.formulas
                # a probabilistic query is the only rule of its predicate
                for rule in (
                    TranslateProbabilisticQueryMixin.probability_apart(written)
                    if written.consequent.functor in constraints
                    and is_within_language_prob_query(written) else (written,)
                )
            ), ())),
            constraints, chased=True, holds=holds, carries=carries,
        )
        rewrite = rewriter.Xrewrite()
        if deterministic_program._symbols & random_predicate_symbols(
            self.program_ir
        ):
            # the time of a probability can grow fast with its event's rules;
            # those of the program stay, to be checked
            rewrite = {
                *rewriter.query.formulas, *rewriter.without_contained(rewrite)
            }
        projecting, valued, projecting_cut = self._projecting_rewritings(holds)
        cut_heads = set()
        if rewriter.cut_warning:
            cut_heads |= {r.consequent.functor for r in rewriter.query.formulas}
        if projecting_cut:
            cut_heads |= {
                r.consequent.functor for r in projecting_rules(constraints)
            }
        rules, copies = chase_rules(
            constraints, valued, tuple(rewrite) + projecting, stored
        )
        return (
            Union(_without_unbound(rules, carries)), copies,
            rewriter.cut_warning or projecting_cut, frozenset(cut_heads),
        )

    def add_probabilistic_facts_from_tuples(
        self,
        iterable: Iterable[Tuple[Any, ...]],
        type_: Type = ir.Unknown,
        name: Optional[str] = None,
    ) -> fe.Symbol:
        """
        Add probabilistic facts from tuples whose first element
        contains the probability label attached to that tuple.
        In the tuple (p, a, b, ...), p is the float probability
        of tuple (a, b, ...) to be True in any possible world.

        Note that each tuple from the iterable is independent
        from the others, meaning that multiple tuples can be True
        in the same possible world, contrary to a probabilistic choice.
        See example for details.

        Warnings
        --------
        Typing for the iterable is improper, true -but yet unsupported
        in Python typing- typing should be Iterable[Tuple[float, Any, ...]]
        See examples

        Parameters
        ----------
        iterable : Iterable[Tuple[Any, ...]]
            the first float number represents the probability
            of the tuple constituted of the remaining elements
        type_ : Type, optional
            type for resulting AbstractSet if None will be inferred
            from the data, by default ir.Unknown
        name : Optional[str], optional
            name for the resulting fe.Symbol, if None
            will be fresh, by default None

        Returns
        -------
        fe.Symbol
            see description

        Examples
        --------
        >>> nl = NeurolangPDL()
        >>> p = [(0.8, 'a', 'b'), (0.7, 'b', 'c')]
        >>> nl.add_probabilistic_facts_from_tuples(p, name="P")
        P: typing.AbstractSet[typing.Tuple[float, str]] = \
            [(0.8, 'a', 'b'), (0.7, 'b', 'c')]

        Adds the probabilistic facts:
            P((a, b)) : 0.8  <-  T
            P((b, c)) : 0.7  <-  T
        """
        return self._add_probabilistic_tuples(
            iterable,
            type_,
            name,
            self.program_ir.add_probabilistic_facts_from_tuples,
        )

    def add_probabilistic_choice_from_tuples(
        self,
        iterable: Iterable[Tuple[Any, ...]],
        type_: Type = ir.Unknown,
        name: Optional[str] = None,
    ) -> fe.Symbol:
        """
        Add probabilistic choice from tuples whose first element
        contains the probability label attached to that tuple.
        In the tuple (p, a, b, ...), p is the float probability
        of tuple (a, b, ...) to be True and all remaining tuples to
        be False in any possible world.

        Note that, contrary to a list of probabilistic facts, this represents
        a choice among possible values for the predicate, meaning that tuples
        in the set are mutually exclusive.
        See example for details.

        Warnings
        --------
        Typing for the iterable is improper, true -but yet unsupported-
        typing should be Iterable[Tuple[float, Any, ...]]
        See examples

        Parameters
        ----------
        iterable : Iterable[Tuple[Any, ...]]
            the first float number represents the probability
            of the tuple constituted of the remaining elements
            Note that the float probabilities must sum to 1.
        type_ : Type, optional
            type for resulting AbstractSet if None will be inferred
            from the data, by default ir.Unknown
        name : Optional[str], optional
            name for the resulting fe.Symbol, if None
            will be fresh, by default None

        Returns
        -------
        fe.Symbol
            see description

        Raises
        ------
        DistributionDoesNotSumToOneError
            if float probabilities do not sum to 1.

        Examples
        --------
        >>> nl = NeurolangPDL()
        >>> p = [(0.8, 'a', 'b'), (0.2, 'b', 'c')]
        >>> nl.add_probabilistic_choice_from_tuples(p, name="P")
        P: typing.AbstractSet[typing.Tuple[float, str, str]] = \
            [(0.8, 'a', 'b'), (0.2, 'b', 'c')]

        Adds the probabilistic choice:
            P((a, b)) : 0.8  v  P((b, c)) : 0.2  <-  T
        """
        return self._add_probabilistic_tuples(
            iterable,
            type_,
            name,
            self.program_ir.add_probabilistic_choice_from_tuples,
        )

    def _add_probabilistic_tuples(
        self, iterable, type_, name, solver_add_method
    ):
        if isinstance(iterable, pd.DataFrame):
            # a set, whose rows (not column names) give the type
            iterable = self.program_ir.new_set(iterable.rename(
                columns={n: i for i, n in enumerate(iterable.columns)}
            ))
        if name is None:
            name = str(uuid1())
        if isinstance(type_, tuple):
            type_ = Tuple[type_]
        symbol = ir.Symbol[AbstractSet[type_]](name)
        solver_add_method(symbol, iterable)
        return fe.Symbol(self, name)

    def add_resampling(
        self,
        name: str,
        choice: str,
        n: int = 1000,
        scheme: str = "bayesian",
        seed: int = 0,
        size: Optional[int] = None,
    ) -> Optional[fe.Symbol]:
        """
        Add *n* replicates of the probabilistic choice *choice*, resampling
        its outcomes, for confidence intervals on the probabilities over it
        and on the measures derived from them.

        The resampling is the relation ``name(b, c..., w)``: in replicate
        ``b`` the outcome ``c`` has ``w`` times its probability in the
        choice.  ``RESAMPLE[name](pred(x)) = b`` in a rule body is then
        ``pred(x)`` computed on replicate ``b``; every query over the same
        resampling sees the same replicates.

        Parameters
        ----------
        name : str
            name of the resampling relation.
        choice : str
            name of a probabilistic choice of the program.
        n : int, optional
            number of replicates, at least 1, by default 1000.
        scheme : str, optional
            ``"bayesian"`` (Dirichlet weights, the Bayesian bootstrap),
            ``"multinomial"`` (the classical bootstrap), ``"poisson"`` or
            ``"subsample"`` (``size`` outcomes drawn without replacement,
            the others weighted 0: the permutation null of a set of
            ``size`` outcomes), by default ``"bayesian"``.
        seed : int, optional
            seed of the random draws, by default 0.
        size : int, optional
            number of outcomes of a subsample, between 1 and the number of
            outcomes of the choice; only for the ``"subsample"`` scheme.
            Without one, the resampling is a template, whose options are
            kept in :attr:`resampling_options` and whose relation is
            drawn by ``RESAMPLE[name, size]``.  Each size kept is an
            ``n × N`` relation (``N`` the number of outcomes of the
            choice), which stays for the life of the engine.

        Returns
        -------
        fe.Symbol or None
            the resampling relation, None for a template.

        Examples
        --------
        >>> nl = NeurolangPDL()
        >>> nl.add_tuple_set([('a', 'x'), ('b', 'x')], name="R")
        >>> nl.add_uniform_probabilistic_choice_over_set(
        ...     [('a',), ('b',)], name="C"
        ... )
        >>> nl.add_resampling("boot", "C", n=200)
        >>> nl.execute_datalog_program('''
        ... p(y, PROB) :- R(c, y) & C(c)
        ... p_rep(b, y, p) :- RESAMPLE[boot](p(y, p)) = b
        ... ans(y, percentile(p, 2.5), percentile(p, 97.5)) :- p_rep(b, y, p)
        ... ''')
        """
        choice_symbol = ir.Symbol(choice)
        choices = self.program_ir.probabilistic_choices()
        if choice_symbol not in choices:
            raise ValueError(f"{choice} is not a probabilistic choice")
        if n < 1:
            raise ValueError(f"A resampling needs replicates, not n={n}")
        options = {"choice": choice, "n": n, "scheme": scheme, "seed": seed}
        # Whatever its new scheme, a redeclaration drops the sizes drawn
        # for the old template.
        for sized in [
            k for k in self.resamplings if k.startswith(f"{name}[")
        ]:
            del self.resamplings[sized]
            del self.resampling_options[sized]
            self._resampled_versions.pop(sized, None)
        self._resampled_versions.pop(name, None)
        if scheme == "subsample" and size is None:
            self.resamplings.pop(name, None)
            self.resampling_options[name] = options
            return None
        rows = choices[choice_symbol].value.as_pandas_dataframe()

        def compute():
            return resampling_relation(rows, n, scheme, seed, size)

        # The replicates follow from the choice and the draws only: a
        # program may keep them (``derived_tables``, an engine's build), as
        # it keeps the pairs of a Euclidean bound.
        derived = getattr(self.program_ir, "derived_tables", None)
        relation = compute() if derived is None else derived(
            "resampling", [rows],
            (n, scheme, seed) if size is None else (n, scheme, seed, size),
            compute,
        )
        symbol = self.add_tuple_set(relation, name=name)
        self.resampling_options[name] = options
        self.resamplings[name] = choice_symbol, relation_sums(relation, n)
        return symbol

    def _expand_resamplings(self, rule):
        """*rule* with its ``RESAMPLE`` atoms rewritten over the replicates,
        adding the rewritten rules they depend on to the program."""
        programs = {}

        def resampled_predicate(name, functor, size=None):
            if name.name not in self.resampling_options:
                raise ValueError(f"{name.name} is not a resampling")
            options = self.resampling_options[name.name]
            if size is not None:
                if options["scheme"] != "subsample":
                    raise ValueError(
                        f"RESAMPLE[{name.name}, {size.value}]: a size is "
                        f"for a subsample, not for {options['scheme']!r}"
                    )
                sized = f"{name.name}[{size.value}]"
                if (
                    sized not in self.resamplings
                    or ir.Symbol(sized) not in self.program_ir.symbol_table
                ):
                    self.add_resampling(
                        sized, **{**options, "size": size.value}
                    )
                name = ir.Symbol(sized)
            elif name.name not in self.resamplings:
                raise ValueError(
                    f"{name.name} is a template of subsamples: it needs a "
                    f"size, as RESAMPLE[{name.name}, n_T]"
                )
            if name not in programs:
                choice, sums = self.resamplings[name.name]
                arity = len(
                    self.program_ir.probabilistic_choices()[choice]
                    .value.columns
                ) - 1
                programs[name] = ResampledProgram(
                    self.program_ir.intensional_database(),
                    name, choice, name, sums, arity,
                    self._resampled_versions.setdefault(name.name, {}),
                )
            return programs[name].predicate(functor)

        rule = rewrite_resample_markers(rule, resampled_predicate)
        for program in programs.values():
            self.program_ir.walk(Union(program.rules))
        return rule

    def expect(
        self,
        function: Any,
        event: fe.Expression,
        result: fe.Expression,
        known: Optional[fe.Expression] = None,
        normalised: bool = False,
    ) -> fe.Expression:
        """
        The expected value *result* of *function* summed over the answers
        of the probabilistic *event*, as a conjunct of a rule's body:
        ``EXPECT[function; event // known] = result`` of the Datalog
        syntax, ``EXPECT_NORM`` when *normalised*.

        The variables of *event* that occur elsewhere in the rule, in its
        head or free in another conjunct, are grouped, one expectation per
        group; the others are summed. *result* is a column only if the head
        lists it.

        Parameters
        ----------
        function : Any
            deterministic expression of the variables of *event* (an
            expression of the query builder), or a constant
        event : fe.Expression
            the probabilistic query: atoms and comparisons joined by ``&``,
            ``|`` and ``~``, with ``nl.exists`` for a variable that is not
            summed
        result : fe.Expression
            the symbol bound to the expected value
        known : Optional[fe.Expression], optional
            what is known, ``event // known`` of ``PROB``, by default None
        normalised : bool, optional
            divide by the sum of the probabilities of the answers

        Returns
        -------
        fe.Expression
            a body formula

        Examples
        --------
        >>> nl = NeurolangPDL()
        >>> _ = nl.add_probabilistic_choice_from_tuples(
        ...     [(0.2, 1), (0.3, 2), (0.5, 4)], name="roll"
        ... )
        >>> with nl.scope as e:
        ...     e.expected[e.m] = nl.expect(e.x, e.roll[e.x], e.m)
        ...     nl.solve_all()["expected"].as_pandas_dataframe().round(3)
             m
        0  2.8
        """
        return self._body_node(expectation(
            function.expression if isinstance(function, fe.Expression)
            else ir.Constant(function),
            event.expression, result.expression,
            None if known is None else known.expression, normalised,
        ))

    def _body_node(self, node):
        # a rule body is a conjunction, which the engine rewrites
        return fe.Expression(self, Conjunction((node,)))

    @staticmethod
    def _known(known):
        return TRUE if known is None else known.expression

    def prob(
        self,
        event: fe.Expression,
        result: fe.Expression,
        known: Optional[fe.Expression] = None,
    ) -> fe.Expression:
        """
        The probability *result* of the probabilistic *event*, knowing
        *known*, as a conjunct of a rule's body: ``PROB[event // known] =
        result`` of the Datalog syntax. The variables of *event* that occur
        elsewhere in the rule are grouped, the others projected; the head is
        the one written.

        Examples
        --------
        >>> nl = NeurolangPDL()
        >>> _ = nl.add_probabilistic_facts_from_tuples(
        ...     [(0.2, 1), (0.5, 2)], name="seen"
        ... )
        >>> with nl.scope as e:
        ...     e.any_seen[e.p] = nl.prob(e.seen[e.x], e.p)
        ...     nl.solve_all()["any_seen"].as_pandas_dataframe().round(3)
             p
        0  0.6
        """
        return self._body_node(Probability(
            event.expression, self._known(known), result.expression
        ))

    def prob_count(
        self,
        variable: fe.Expression,
        comparison: str,
        threshold: int,
        event: fe.Expression,
        result: fe.Expression,
        known: Optional[fe.Expression] = None,
    ) -> fe.Expression:
        """
        The probability *result* that the number of values of *variable*
        for which *event* holds compares (``">="``, ``"<"``...) to
        *threshold*: ``PROB[COUNT(variable; event) comparison threshold //
        known] = result`` of the Datalog syntax.

        Examples
        --------
        >>> nl = NeurolangPDL()
        >>> _ = nl.add_probabilistic_facts_from_tuples(
        ...     [(0.5, 1), (0.5, 2)], name="seen"
        ... )
        >>> with nl.scope as e:
        ...     e.both[e.p] = nl.prob_count(e.x, ">=", 2, e.seen[e.x], e.p)
        ...     nl.solve_all()["both"].as_pandas_dataframe().round(3)
              p
        0  0.25
        """
        count = ir.Constant(OPERATOR[comparison])(
            COUNT(variable.expression), ir.Constant(threshold)
        )
        return self._body_node(ProbabilityOfCount(
            count, event.expression, self._known(known), result.expression
        ))

    def rel_risk(
        self,
        event: fe.Expression,
        given: fe.Expression,
        result: fe.Expression,
    ) -> fe.Expression:
        """
        The relative risk *result*, ``P(event | given) / P(event | not
        given)``: ``REL_RISK[event // given] = result`` of the Datalog
        syntax.
        """
        return self._body_node(RelativeRisk(
            event.expression, given.expression, result.expression
        ))

    def add_uniform_probabilistic_choice_over_set(
        self,
        iterable: Iterable[Tuple[Any, ...]],
        type_: Type = ir.Unknown,
        name: Optional[str] = None,
    ) -> fe.Symbol:
        """
        Add uniform probabilistic choice over values in the iterable.

        Every tuple in the iterable will be assigned the same probability to
        be True, with all remaining tuples False, in any possible world.

        Note that, contrary to a list of probabilistic facts, this represents
        a choice among possible values for the predicate, meaning that tuples
        in the set are mutually exclusive.

        See example for details.

        Parameters
        ----------
        iterable : Iterable[Tuple[Any, ...]]
            typically List[Tuple[Any, ...]], other types of Iterable
            will be cast as lists
        type_ : Type, optional
            type for resulting AbstractSet if None will be inferred
            from the data, by default ir.Unknown
        name : Optional[str], optional
            name for the resulting fe.Symbol, if None
            will be fresh, by default None

        Returns
        -------
        fe.Symbol
            see description

        Examples
        --------
        >>> nl = NeurolangPDL()
        >>> p = [('a',), ('b',)]
        >>> nl.add_uniform_probabilistic_choice_over_set(p, name="P")
        P: typing.AbstractSet[typing.Tuple[float, str]] = \
            [(0.5, 'a'), (0.5, 'b')]

        Adds the probabilistic choice:
            P(a) : 0.5  v  P(b) : 0.5  <-  T
        """
        if name is None:
            name = str(uuid1())
        if isinstance(type_, tuple):
            type_ = Tuple[type_]
        if isinstance(iterable, pd.DataFrame):
            iterable = iterable.rename(
                columns={n: i for i, n in enumerate(iterable.columns)}
            )
            arity = len(iterable.columns)
        else:
            arity = len(next(iter(iterable)))
        symbol = ir.Symbol[AbstractSet[type_]](name)
        columns = tuple(ir.Symbol.fresh().name for _ in range(arity))
        ra_set = NamedRelationalAlgebraFrozenSet(columns, iterable)
        prob_col = ir.Symbol.fresh().name
        probability = 1 / len(ra_set)
        projections = collections.OrderedDict()
        projections[prob_col] = probability
        for col in columns:
            projections[col] = RelationalAlgebraColumnStr(col)
        ra_set = ra_set.extended_projection(projections)
        self.program_ir.add_probabilistic_choice_from_tuples(
            symbol,
            ra_set.projection_to_unnamed(*projections.keys())
        )
        return fe.Symbol(self, name)

    def k_fold_assign(
        self,
        iterable: Iterable[Tuple[Any, ...]],
        k: int = 10,
        shuffle: bool = True,
        seed: Optional[int] = None,
        name: Optional[str] = None,
    ) -> Tuple[fe.Symbol, fe.Symbol]:
        """
        Assign the tuples of ``iterable`` to ``k`` cross-validation folds.

        Each distinct tuple is put in exactly one fold, and the sizes of
        the folds differ by at most one. Two deterministic relations are
        added: ``{name}_assign``, holding each tuple with its fold id
        appended, and ``{name}_fold_id``, holding the fold ids
        ``0, ..., k - 1``. Since the fold is just another column, the
        training and test sets of all folds are obtained in a single
        query, without looping over folds:

        >>> assign, fold_id = nl.k_fold_assign(studies, k=5, seed=0)
        >>> with nl.scope as e:
        ...     e.train[e.f, e.s] = (
        ...         fold_id[e.f] & assign[e.s, e.g] & (e.g != e.f)
        ...     )
        ...     e.test[e.f, e.s] = assign[e.s, e.f]

        Parameters
        ----------
        iterable : Iterable[Tuple[Any, ...]]
            tuples to assign to folds, as for ``add_tuple_set``.
            Repeated tuples are assigned once.
        k : int, optional
            number of folds, between 2 and the number of distinct tuples,
            by default 10.
        shuffle : bool, optional
            whether to shuffle the tuples before assigning them to folds,
            by default True. Otherwise tuples are assigned to folds in a
            round-robin fashion, in the order of ``iterable``.
        seed : Optional[int], optional
            seed of the shuffle. The same tuples and seed always give the
            same folds, whatever the order of ``iterable``.
            By default None, which gives different folds on each call.
        name : Optional[str], optional
            prefix of the names of the two relations, by default None,
            in which case a unique name is generated.

        Returns
        -------
        Tuple[fe.Symbol, fe.Symbol]
            the symbols of the ``{name}_assign`` and ``{name}_fold_id``
            relations.

        Raises
        ------
        ValueError
            if ``k`` is less than 2 or more than the number of tuples.

        """
        if name is None:
            name = str(uuid1())
        if isinstance(iterable, pd.DataFrame):
            iterable = iterable.itertuples(index=False, name=None)
        items = list(dict.fromkeys(
            tuple(item) if isinstance(item, (tuple, list)) else (item,)
            for item in iterable
        ))
        if not 2 <= k <= len(items):
            raise ValueError(
                f"k={k} must be between 2 and the number of tuples, "
                f"{len(items)}"
            )
        if shuffle:
            items.sort()
            random.Random(seed).shuffle(items)
        assign = self.add_tuple_set(
            [item + (i % k,) for i, item in enumerate(items)],
            name=f"{name}_assign",
        )
        fold_id = self.add_tuple_set(
            [(i,) for i in range(k)], name=f"{name}_fold_id"
        )
        return assign, fold_id



def _prob_query(atoms):
    """
    Return the query ``ans(x, ..., p) :- PROB[atoms] = p`` of the free
    variables ``x, ...`` of ``atoms`` in Datalog, or None if it cannot be
    written: no atoms, or atoms not of named predicates over variables and
    constants of the query.
    """
    printable = all(
        isinstance(a, ir.FunctionApplication)
        and isinstance(a.functor, ir.Symbol) and not a.functor.is_fresh
        and all(
            isinstance(arg, ir.Constant)
            or (isinstance(arg, ir.Symbol) and not arg.is_fresh)
            for arg in a.args
        )
        for a in atoms
    )
    if not atoms or not printable:
        return None
    printer = DatalogPrettyPrinter()
    variables = [
        v.name for v in extract_logic_free_variables(Conjunction(tuple(atoms)))
    ]
    p = "probability" if "p" in variables else "p"
    return (
        f"`ans({', '.join(variables + [p])}) :- "
        f"PROB[{', '.join(printer.walk(a) for a in atoms)}] = {p}`"
    )


def _has_probability(head) -> bool:
    """Return whether the query *head*, a tuple, has a ``PROB(…)``."""
    return isinstance(head, tuple) and any(
        getattr(getattr(h, "expression", None), "functor", None) == PROB
        for h in head
    )


def _split_aggregation(rule, constraints, carries):
    """``H(sum(x)) :- B`` (or a within-language ``H(x, PROB(x)) :- B``)
    as ``H(sum(x)) :- b(x, y)`` and ``b(x, y) :- B`` when ``B`` has a
    predicate the ``constraints`` derive: the aggregate is then over the
    union of the rewritings of ``B``. It reads a value per binding of the
    variables ``y`` that ``H`` lacks: ``carries`` gets the number of the
    others, ``x``. A probability needs no ``y``, nor an aggregate that
    ignores repeated values."""
    if not (
        is_aggregation_rule(rule) or is_within_language_prob_query(rule)
    ) or not any(
        getattr(atom.functor, "name", None) in constraints
        for atom in extract_logic_atoms(rule.antecedent)
    ):
        return (rule,)
    variables = extract_logic_free_variables(rule.antecedent)
    in_head = variables & rule.consequent._symbols
    body = ir.Symbol.fresh()(*sorted(
        variables if reads_repeated_values(rule) else in_head,
        key=lambda symbol: (symbol not in in_head, symbol.name)
    ))
    carries[body.functor] = len(in_head)
    return (
        Implication(rule.consequent, body),
        Implication(body, rule.antecedent),
    )


def _without_unbound(rules, carries):
    """The ``rules`` without the arguments of the predicates of ``carries``
    that a rule of theirs does not bind: an unnamed value there."""
    unbound = {
        (rule.consequent.functor, i) for rule in rules
        if rule.consequent.functor in carries
        for i, arg in enumerate(rule.consequent.args)
        if not arg._symbols <= extract_logic_free_variables(rule.antecedent)
    }

    def bound(atom):
        if getattr(atom, "functor", None) not in carries:
            return atom
        return atom.functor(*(
            arg for i, arg in enumerate(atom.args)
            if (atom.functor, i) not in unbound
        ))

    return tuple(
        rule.apply(bound(rule.consequent), bound(rule.antecedent))
        for rule in rules
    )


def only_constraints(entry):
    """Whether the symbol-table ``entry`` is a union of constraints only."""
    return isinstance(entry, Union) and all(
        isinstance(rule, RightImplication) for rule in entry.formulas
    )


def _solved_as_query_rule(head, symbol_entry) -> bool:
    """
    Return whether a query is solved as a rule of its own.

    It is when its predicate is not defined by rules (*symbol_entry* is
    not a union of rules) or when its *head* computes a term other than
    a probability, such as the aggregate ``count(s)``.
    """
    if not hasattr(symbol_entry, "formulas"):
        return True
    return _computes_terms(head)


def _computes_terms(head) -> bool:
    """Whether the query's *head* computes a term other than a probability,
    such as the aggregate ``count(s)``, or has a constant or a repeated
    variable."""
    return isinstance(head, tuple) and (
        len({h.expression for h in head}) < len(head) or any(
            isinstance(h.expression, ir.Constant)
            or isinstance(h.expression, ir.FunctionApplication)
            and h.expression.functor != PROB
            for h in head
        )
    )
