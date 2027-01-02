import datetime
import decimal
import re
import warnings
from collections import defaultdict
from functools import cached_property
from itertools import combinations
from pathlib import Path

import rdflib
from rdflib import BNode, Literal, URIRef
from rdflib.util import guess_format
from rdflib.extras.infixowl import EnumeratedClass
from rdflib.namespace import OWL, RDF, RDFS, SKOS, XSD

from nl_expr.config import config
from nl_expr.exceptions import NeuroLangNotImplementedError
from nl_expr.expressions import (
    Constant,
    FunctionApplication,
    Symbol,
    sure_is_not_pattern,
)
from nl_expr.logic import Conjunction, Implication, Negation
from .constraints_representation import RightImplication


NAMING_STYLES = ("local", "prefixed", "label")
# The identifiers of the Datalog grammar (``CMD_IDENTIFIER`` of the
# standard syntax, which nl_core cannot import).
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The local name of an OBO entity (``BFO_0000050``): its prefix, digits.
OBO_LOCAL_NAME = re.compile(r"([A-Za-z]+)_[0-9]+")
# The language of the labels preferred, after the untagged ones.
PREFERRED_LANGUAGE = "en"
# The namespaces whose terms are named by their prefix and local name.
BUILT_IN_NAMESPACES = tuple(str(ns) for ns in (RDF, RDFS, OWL))
# The annotation properties of OWL 2.  A triple ``C p v`` of a class with
# ``p`` in the vocabulary of rdf, rdfs and owl, and not one of these, as
# ``C owl:disjointWith D``, or of a declared object or datatype property,
# says nothing of the instances of ``C``.
ANNOTATION_PROPERTIES = frozenset((
    RDFS.label, RDFS.comment, RDFS.seeAlso, RDFS.isDefinedBy,
    OWL.versionInfo, OWL.priorVersion, OWL.backwardCompatibleWith,
    OWL.incompatibleWith, OWL.deprecated,
))
# The types of a property that make it an object or a datatype property: a
# triple ``C p v`` with such a ``p`` is not an annotation of ``C``.
ASSERTION_PROPERTY_TYPES = (
    OWL.ObjectProperty, OWL.DatatypeProperty, OWL.TransitiveProperty,
    OWL.SymmetricProperty, OWL.AsymmetricProperty, OWL.ReflexiveProperty,
    OWL.IrreflexiveProperty, OWL.FunctionalProperty,
    OWL.InverseFunctionalProperty,
)
# The cardinality restrictions of OWL, qualified or not, which Datalog cannot
# express.
CARDINALITIES = frozenset((
    OWL.cardinality, OWL.minCardinality, OWL.maxCardinality,
    OWL.qualifiedCardinality, OWL.minQualifiedCardinality,
    OWL.maxQualifiedCardinality,
))


def transitive_closure(pairs):
    """The pairs (a, c) with a path of *pairs* from a to c."""
    above = defaultdict(set)
    for a, b in pairs:
        above[a].add(b)
    for reached in list(above.values()):
        pending = list(reached)
        while pending:
            new = above.get(pending.pop(), set()) - reached
            reached |= new
            pending += new
    return {(a, c) for a, reached in above.items() for c in reached}


def is_datatype(term):
    """Whether *term* is a datatype (``xsd:integer``, ``rdfs:Literal``),
    whose values are literals, not individuals."""
    return term == RDFS.Literal or str(term).startswith(str(XSD))


def _property_chain(q, chain, x, y, z):
    """The constraint of ``q owl:propertyChainAxiom (p1 ... pn)``: ``q`` is
    implied by ``p1(x, y1) ∧ ... ∧ pn(y(n-1), z)``, the ``y`` being fresh
    variables."""
    ends = (x, *(Symbol.fresh() for _ in chain[1:]), z)
    atoms = tuple(p(a, b) for p, a, b in zip(chain, ends, ends[1:]))
    return [(atoms[0] if len(atoms) == 1 else Conjunction(atoms), q(x, z))]


# The constraints ``(antecedent, consequent)`` of ``p axiom q``, or of
# ``p rdf:type axiom``, over the variables x, y, z; for a property chain,
# ``q`` is the list of the properties of the chain.
PROPERTY_AXIOMS = {
    RDFS.subPropertyOf: lambda p, q, x, y, z: [(p(x, y), q(x, y))],
    OWL.equivalentProperty: lambda p, q, x, y, z: [
        (p(x, y), q(x, y)), (q(x, y), p(x, y))
    ],
    OWL.inverseOf: lambda p, q, x, y, z: [
        (p(x, y), q(y, x)), (q(y, x), p(x, y))
    ],
    RDFS.domain: lambda p, q, x, y, z: [(p(x, y), q(x))],
    RDFS.range: lambda p, q, x, y, z: [(p(x, y), q(y))],
    OWL.SymmetricProperty: lambda p, q, x, y, z: [(p(x, y), p(y, x))],
    OWL.TransitiveProperty: lambda p, q, x, y, z: [
        (Conjunction((p(x, y), p(y, z))), p(x, z))
    ],
    OWL.propertyChainAxiom: _property_chain,
}
# The number of arguments of the atoms of the classes, or properties, that
# an axiom ``p axiom q`` declares disjoint, and that the members of an
# axiom ``a rdf:type axiom ; owl:members (p q ...)`` are pairwise.
DISJOINTNESS_AXIOMS = {OWL.disjointWith: 1, OWL.propertyDisjointWith: 2}
ALL_DISJOINT_AXIOMS = {
    OWL.AllDisjointClasses: 1, OWL.AllDisjointProperties: 2,
}
# The axioms between classes.
CLASS_AXIOMS = (
    RDFS.subClassOf, OWL.equivalentClass, OWL.disjointWith, OWL.complementOf,
)
# The properties of an axiom whose value is a class, or a list of them.
CLASS_VALUED = (
    RDFS.domain, RDFS.range, OWL.someValuesFrom, OWL.allValuesFrom,
    OWL.intersectionOf / (RDF.rest * "*") / RDF.first,
)
# The types of the properties of an ontology.
PROPERTY_TYPES = (
    RDF.Property, OWL.ObjectProperty, OWL.DatatypeProperty,
    OWL.AnnotationProperty,
)
NOT_IMPLEMENTED_LEFT_EXPRESSION = (
    "Not implemented yet: subClassOf with a class expression on the left "
    "that is not an ELI expression, or owl:Thing"
)
NOT_IMPLEMENTED_BOTH_EXPRESSIONS = (
    "Not implemented yet: subClassOf whose two sides are class expressions"
)

NOT_IMPLEMENTED_HAS_KEY = "Not implemented yet: owl:hasKey"
NOT_IMPLEMENTED_SAME_AS = "Not implemented yet: equal individuals (owl:sameAs)"
NOT_IMPLEMENTED_DATATYPE_FILLER = (
    "Not implemented yet: a datatype as the filler of someValuesFrom, read "
    "as the existence of a value of the property"
)
NAME_COLLISION = (
    "{count} IRIs have a local name another one has ({iris}, ...): they are "
    "named by their label name, else their full IRI"
)
COLLISIONS_SHOWN = 5
#: the structural relation of the (class, lowercase label) of the label rules
CLASS_LABEL = "class_label"

_PREFIXED_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*:[A-Za-z_][A-Za-z0-9_-]*\Z")


class OntologyParser:
    """
    This class is in charge of generating the rules that can be derived
    from an ontology, both at entity and constraint levels.

    *paths* are the files (or file objects) of the ontology, read in
    *load_format*, an rdflib format or a list of them, guessed from the
    file extensions when None (RDF/XML by default). *names* is how
    classes and properties are named: ``local`` (``Dean``,
    ``rdf-schema:label``) or ``prefixed`` (``pv:Employee``, from the
    prefixes the files declare and the *prefixes*, a dictionary from
    prefix to namespace, else the full IRI) or ``label``
    (``bfo_part_of`` for BFO_0000050 labelled "part of": the prefix of
    its OBO identifier, else the one of its namespace, and its label,
    in lowercase, for a predicate whose name no other entity has and is
    not in *taken*, else ``local``; the values stay ``local``; the terms
    of rdf, rdfs and owl are named by their prefix and local name:
    ``rdfs_label``). The label is the one of *labels* first, then an
    untagged one, one in English, the smallest. *labels* is a function
    from the IRIs of the classes and properties with no ``rdfs:label``
    in the files to a dictionary from IRI to label, called once when
    the first name is needed, or such a dictionary; used for naming
    only. *taken* is a dictionary from name to IRI (None for a name that
    is no ontology's) of the names already used: an IRI keeps its name,
    and ``label`` does not give it to another IRI.

    With *individuals*, every triple is also a fact (see
    :meth:`parse_individuals`) and the annotations of classes are facts
    about the classes rather than constraints on their instances.
    """

    def __init__(
        self, paths, connector_symbol=None, load_format=None,
        individuals=False, names="local", prefixes=None, labels=None,
        taken=None,
    ):
        if names not in NAMING_STYLES:
            raise ValueError(
                f"names must be one of {', '.join(NAMING_STYLES)}"
            )
        self.structural_knowledge_namespace = (
            config.get_structural_knowledge_namespace()
        )
        self.individuals = individuals
        self.names = names
        self.labels = labels or {}
        self.taken = taken or {}
        if not isinstance(paths, (list, tuple)):
            paths = [paths]
        if load_format is None or isinstance(load_format, str):
            load_format = [
                load_format or _guess_format(path) for path in paths
            ]
        self._load_ontology(paths, load_format)
        for prefix, namespace in (prefixes or {}).items():
            self.rdfGraph.bind(prefix, namespace, override=True)

        if connector_symbol is None:
            self.connector_symbol = Symbol.fresh()
        else:
            self.connector_symbol = connector_symbol

        self.parsed_constraints = {}
        self.estructural_knowledge = {}
        self.existential_rules = {}
        self.entity_rules = {}
        self.disjointness = set()
        self._names = {}
        self._warned = set()

    def _load_ontology(self, paths, load_format):
        rdfGraph = rdflib.Graph()
        for counter, path in enumerate(paths):
            if isinstance(path, Path):
                path = str(path)
            rdfGraph.parse(path, format=load_format[counter])

        self.rdfGraph = rdfGraph

    def parse_ontology(self):
        """
        Main function to be called for ontology processing.

        Returns
        -------
        Two dictionaries. One with constraints, for example, rules derived
        from restrictions of type someValuesFrom. The other one, with the
        implications derived from the rest of the ontological information,
        for example, the label property. Both dictionaries index lists of
        rules using the rule consequent functor.
        """
        self._parse_classes()
        if not self.individuals:
            self._parse_headers()
        self._parse_properties()
        self._parse_disjointness()
        self._parse_related_individuals()
        self._warn_collisions()
        if (None, OWL.sameAs, None) in self.rdfGraph:
            warnings.warn(f"{NOT_IMPLEMENTED_SAME_AS}, not applied; " + (
                f"join with their relation, `{self._parse_name(OWL.sameAs)}`"
                if self.individuals else "individuals=True loads them"
            ))

        return (
            self.parsed_constraints,
            self.estructural_knowledge,
            self.entity_rules,
        )

    def _parse_classes(self):
        """This method obtains all the classes present in the ontology and
        iterates over them, parsing them according to the properties
        that compose them.
        """
        all_classes = self._get_all_classes()
        for class_name in all_classes | self._axiom_classes():

            for entity, prop, value in self.rdfGraph.triples(
                (class_name, None, None)
            ):

                if prop == RDF.type and value == OWL.Class:
                    # The triple used to index the class must be skipped.
                    continue

                elif prop == RDFS.subClassOf:
                    self._parseSubClass(entity, value)

                elif prop == OWL.equivalentClass:
                    self._parseEquivalentClass(entity, prop, value)

                elif prop == EnumeratedClass:
                    self._parseEnumeratedClass(entity, prop, value)

                elif prop == OWL.hasKey:
                    warnings.warn(NOT_IMPLEMENTED_HAS_KEY)

                elif self.individuals or class_name not in all_classes:
                    # Annotations of the class: facts about the class,
                    # which parse_individuals reads with all the triples.
                    continue

                else:
                    if not isinstance(value, BNode):
                        self._parse_property(entity, prop, value)
                    else:
                        raise NeuroLangNotImplementedError

        self._parse_class_expression_inclusions()

    def _parse_headers(self):
        """The IRIs of the ontologies the files declare, ``owl:Ontology``
        in the facts, when the individuals are not loaded: with them
        parse_individuals states them, blank nodes included."""
        with sure_is_not_pattern():
            header = Symbol(self._parse_name(OWL.Ontology))
            self._categorize_structural_knowledge([
                FunctionApplication[bool](
                    header, (Constant[str](term_value(iri)),),
                    verify_type=False
                )
                for iri in self.rdfGraph.subjects(RDF.type, OWL.Ontology)
                if not isinstance(iri, BNode)
            ])

    def _parse_properties(self):
        """Constraints of the property axioms (see ``PROPERTY_AXIOMS``)
        between named properties and classes, and of the property chains of
        named properties; the others are dropped."""
        for p, axiom, q in self.rdfGraph:
            if axiom == RDF.type:
                axiom = q
            if axiom not in PROPERTY_AXIOMS or (
                axiom == RDFS.range and is_datatype(q)
            ) or (
                axiom in (RDFS.domain, RDFS.range)
                and self._is_annotation_property(p)
            ):
                continue
            chain = axiom == OWL.propertyChainAxiom
            objects = list(self.rdfGraph.items(q)) if chain else [q]
            if isinstance(p, BNode) or any(
                isinstance(o, BNode) for o in objects
            ):
                warnings.warn(f"Not implemented yet: {axiom} on a BNode")
                continue
            if not objects:
                continue
            p = Symbol(self._parse_name(p))
            q = [Symbol(self._parse_name(o)) for o in objects]
            q = q if chain else q[0]
            x, y, z = Symbol.fresh(), Symbol.fresh(), Symbol.fresh()
            self._categorize_constraints([
                RightImplication(antecedent, consequent)
                for antecedent, consequent in PROPERTY_AXIOMS[axiom](
                    p, q, x, y, z
                )
            ])

    def _parse_disjointness(self):
        """The disjointness axioms (see ``DISJOINTNESS_AXIOMS``) between
        named classes and properties, in ``disjointness``."""
        graph = self.rdfGraph
        pairs = [
            (arity, (p, q)) for axiom, arity in DISJOINTNESS_AXIOMS.items()
            for p, q in graph.subject_objects(axiom)
        ] + [
            (arity, pair) for kind, arity in ALL_DISJOINT_AXIOMS.items()
            for axiom in graph.subjects(RDF.type, kind)
            for members in graph.objects(axiom, OWL.members)
            for pair in combinations(graph.items(members), 2)
        ]
        for arity, pair in pairs:
            if any(isinstance(term, BNode) for term in pair):
                warnings.warn("Not implemented yet: disjointness on a BNode")
            else:
                self._add_disjointness(arity, *pair)

    def _add_disjointness(self, arity, p, q):
        """Declare the predicates of *arity* arguments named by *p* and
        *q* disjoint: ``p(x) ∧ q(x) → ⊥``."""
        names = sorted((self._parse_name(p), self._parse_name(q)))
        self.disjointness.add((arity, tuple(names)))

    def type_name(self):
        """The name of the predicate of ``rdf:type`` (see *names*)."""
        return self._parse_name(RDF.type)

    def class_names(self):
        """The name of the predicate of each class, by its IRI."""
        return {
            str(iri): self._parse_name(iri) for iri in self._get_all_classes()
        }

    def class_axiom_names(self):
        """The name of the predicate of each named class of an axiom, read
        or not, by its IRI: a class the file does not declare is one of the
        ontology all the same, and ``owl:Thing`` of each one."""
        return {str(c): self._parse_name(c) for c in self._axiom_classes()}

    def _axiom_classes(self):
        """``owl:Thing``, the named classes of the axioms between classes
        (``CLASS_AXIOMS``) and those that others have as a value."""
        graph = self.rdfGraph
        return {OWL.Thing} | {
            iri for axiom in CLASS_AXIOMS
            for pair in graph.subject_objects(axiom) for iri in pair
            if not isinstance(iri, BNode)
        } | {
            iri for axiom in CLASS_VALUED for iri in graph.objects(None, axiom)
            if not isinstance(iri, BNode) and not is_datatype(iri)
        }

    def class_labels(self):
        """The IRI of each class with each of its labels, and those without
        a type: another file can declare the class, or only an axiom name
        it."""
        classes = set(self._get_all_classes())
        return {
            (str(iri), self._value_name(label))
            for iri, label in self.rdfGraph.subject_objects(RDFS.label)
            if iri in classes or not isinstance(iri, BNode)
            and (iri, RDF.type, None) not in self.rdfGraph
        }

    def property_names(self):
        """The name of the predicate of each property, by its IRI."""
        return {
            str(iri): self._parse_name(iri)
            for iri in self._get_all_properties()
        }

    def _get_all_properties(self):
        """The URIs of the properties of the ontology."""
        return [
            iri for kind in PROPERTY_TYPES for iri in self._iris_of(kind)
        ]

    def object_properties(self):
        """The IRIs of the properties declared ``owl:ObjectProperty``,
        whose values are IRIs, never literals."""
        return frozenset(
            str(iri) for iri in self._iris_of(OWL.ObjectProperty)
        )

    def _iris_of(self, kind):
        """The IRIs (not blank nodes) of type *kind*."""
        return [
            iri for iri in self.rdfGraph.subjects(RDF.type, kind)
            if not isinstance(iri, BNode)
        ]

    def _get_all_classes(self):
        """
        Function in charge of obtaining all the classes of the ontology
        to iterate through at the time of parsing.

        Returns
        -------
        A set of URIs representing the classes that compose the ontology.
        """
        classes = set()
        for s, _, _ in self.rdfGraph.triples((None, RDF.type, OWL.Class)):
            if not isinstance(s, BNode):
                classes.add(s)
        for s, _, _ in self.rdfGraph.triples((None, RDF.type, RDFS.Class)):
            if not isinstance(s, BNode):
                classes.add(s)

        return classes

    def _get_all_named_individual(self):
        individuals = set()
        for s, _, _ in self.rdfGraph.triples(
            (None, RDF.type, OWL.NamedIndividual)
        ):
            individuals.add(s)

        return individuals

    def _parse_related_individuals(self):
        _all_individuals = self._get_all_named_individual()

        for individual_name in list(_all_individuals):
            for entity, prop, value in self.rdfGraph.triples(
                (individual_name, None, None)
            ):

                if prop == RDF.type and value == OWL.NamedIndividual:
                    # The triple used to index the individual must be skipped.
                    continue

                if prop == SKOS.related:
                    self._parse_individual_related(entity, prop, value)

    def _parseSubClass(self, entity, val):
        """Function in charge of identifying the type of constraint to be
        parsed. It parses subclasses, restrictions and intersections of
        any number of members, which are parsed in turn.

        Parameters
        ----------
        entity : URIRef
            entity to be parsed.

        value : URIRef or BNode
            value associated with the entity.
        """
        res = []
        if isinstance(val, BNode):
            bnode_triples = list(self.rdfGraph.triples((val, None, None)))
            restriction_dic = {b: c for _, b, c in bnode_triples}
            if OWL.Restriction in restriction_dic.values():
                res = self._parse_restriction(entity, restriction_dic)
                self._categorize_constraints(res)
            elif OWL.intersectionOf in restriction_dic.keys():
                # A ⊑ B ⊓ C ⊓ ... is A ⊑ B, A ⊑ C, ...
                for member in self.rdfGraph.items(
                    restriction_dic[OWL.intersectionOf]
                ):
                    self._parseSubClass(entity, member)

            elif OWL.unionOf in restriction_dic.keys():
                warnings.warn("Not implemented yet: unionOf")
            elif OWL.complementOf in restriction_dic.keys():
                complement = restriction_dic[OWL.complementOf]
                if isinstance(complement, BNode):
                    warnings.warn("Not implemented yet: complementOf")
                else:
                    self._add_disjointness(1, entity, complement)
            else:
                warnings.warn(
                    f"Not implemented yet: the class expression {val}"
                )
        else:
            ant = Symbol(self._parse_name(entity))
            cons = Symbol(self._parse_name(val))
            x = Symbol.fresh()
            imp = RightImplication(
                FunctionApplication[bool](
                    ant,
                    (x,),
                    verify_type=False
                ),
                FunctionApplication[bool](
                    cons,
                    (x,),
                    verify_type=False
                )
            )
            self._categorize_constraints([imp])

            nl_subclassof = Symbol(
                self.structural_knowledge_namespace + "subClassOf"
            )
            est = FunctionApplication[bool](
                nl_subclassof,
                (
                    Constant[str](ant.name, verify_type=False),
                    Constant[str](cons.name, verify_type=False)
                ),
                verify_type=False
            )
            self._categorize_structural_knowledge([est])

    def _parse_name(self, obj):
        """Function that transforms the names of the entities of the ontology
        while preserving the namespace to avoid conflicts.

        Example: the URI `http://www.w3.org/2004/02/skos/core#altLabel`
        becomes `core:altLabel`.


        Parameters
        ----------
        obj : URIRef
            entity to be renamed.

        Returns
        -------
        String with the new name associated to the entity.
        """
        name = (
            self._earlier_names.get(str(obj)) or self._label_names.get(obj)
            or self._local_names.get(obj) or self._value_name(obj)
        )
        if isinstance(obj, URIRef):
            self._names[obj] = name
        return name

    @cached_property
    def _iris_by_value_name(self):
        """The IRIs of the graph, by their ``_value_name``."""
        by_name = defaultdict(set)
        for triple in self.rdfGraph:
            for iri in triple:
                if isinstance(iri, URIRef):
                    by_name[self._value_name(iri)].add(iri)
        return by_name

    @cached_property
    def _earlier_names(self):
        """The name of each IRI that an ontology loaded before named."""
        return {iri: name for name, iri in self.taken.items() if iri}

    @cached_property
    def _local_names(self):
        """The full IRI, as name, of each IRI whose local name another IRI
        of the graph, or of the ontologies loaded before, has, with a
        warning."""
        if self.names == "prefixed":
            return {}
        colliding = {
            iri for name, iris in self._iris_by_value_name.items()
            for iri in iris
            if str(iri) not in self._earlier_names and (
                len(iris) > 1 or self.taken.get(name) is not None
            )
        }
        return {iri: str(iri) for iri in colliding}

    def _warn_collisions(self):
        """Warn of the IRIs named by their full IRI that were not yet."""
        new = {
            iri for iri in self._names if iri in self._local_names
        } - self._warned
        if new:
            self._warned |= new
            warnings.warn(NAME_COLLISION.format(
                count=len(new),
                iris=", ".join(sorted(map(str, new))[:COLLISIONS_SHOWN]),
            ))

    def iri_names(self):
        """The name of each IRI named as a predicate, by its IRI."""
        return {str(iri): name for iri, name in self._names.items()}

    def with_prefixed_names(self, names):
        """*names*, by IRI, and by the name of the ``prefixed`` style."""
        return {**{
            self._prefixed_name(URIRef(iri)): name
            for iri, name in names.items()
        }, **names}

    def _is_annotation_property(self, iri):
        """Whether *iri* is an annotation property of OWL 2 or declared
        ``owl:AnnotationProperty``."""
        return iri in ANNOTATION_PROPERTIES or (
            iri, RDF.type, OWL.AnnotationProperty
        ) in self.rdfGraph

    def _value_name(self, obj):
        """The name of *obj* as a value or in a ``neurolang:`` name: the
        prefixed one with ``prefixed``, else the local one, never its
        label."""
        if isinstance(obj, Literal):
            return str(obj)

        if self.names == "prefixed":
            return self._prefixed_name(obj)

        obj_split = obj.split("#")
        if len(obj_split) == 2:
            name = obj_split[1]
            namespace = obj_split[0].split("/")[-1]
            if namespace + ":" == self.structural_knowledge_namespace:
                raise Warning(
                    f"The ontology namespace {namespace} matches the one\n"
                    f"used by neurolang to define structural knowledge. It is\n"
                    f"recommended to change the latter using the"
                    f"set_structural_knowledge_namespace method in\n"
                    f"the configuration module to avoid unwanted behavior.\n"
                )
            if name[0] != "" and namespace != "":
                res = namespace + ":" + name
            else:
                res = name
        else:
            obj_split = obj.split("/")
            res = obj_split[-1]

        return res

    @cached_property
    def _label_names(self):
        """The name ``prefix_label`` of each entity with ``label``, for
        the entities whose name no other entity has, as label name or as
        local name, and is not taken."""
        if self.names != "label":
            return {}
        labels = defaultdict(list)
        for entity, label in self.rdfGraph.subject_objects(RDFS.label):
            if isinstance(entity, URIRef) and isinstance(label, Literal):
                labels[entity].append(label)
        for entity in labels:
            labels[entity].sort(key=self._label_rank)
        missing = [
            str(iri) for iri in (
                *self._get_all_classes(), *self._get_all_properties()
            ) if iri not in labels
        ]
        fetched = self.labels
        if callable(fetched):
            fetched = fetched(missing) if missing else {}
        entities = set().union(*self._iris_by_value_name.values())
        first = {}
        for entity in entities.union(map(URIRef, fetched), labels):
            candidates = [
                *([fetched[str(entity)]] if str(entity) in fetched else []),
                *labels.get(entity, ()),
            ]
            built_in = str(entity).startswith(BUILT_IN_NAMESPACES)
            if not candidates and not built_in:
                continue
            for label in candidates or [""]:
                name = self._label_identifier(entity, str(label))
                if name is not None:
                    first[entity] = name
                    break
        by_name = defaultdict(set)
        for entity, name in first.items():
            by_name[name].add(entity)
        return {
            entity: name for entity, name in first.items()
            if len(by_name[name] | self._iris_by_value_name.get(name, set()))
            == 1
            and self.taken.get(name, str(entity)) == str(entity)
        }

    @staticmethod
    def _label_rank(label):
        """The order of the labels: untagged, English, then the others, by
        their text."""
        language = label.language
        return (
            language is not None,
            language is not None
            and language.split("-")[0].lower() != PREFERRED_LANGUAGE,
            str(label),
        )

    def _label_identifier(self, entity, label):
        """The lowercase ``prefix_label`` of *entity*, the label with its
        non-word characters as ``_``, or None if it has no prefix or is
        not an identifier of the Datalog grammar."""
        obo = OBO_LOCAL_NAME.fullmatch(re.split("[#/]", entity)[-1])
        if obo:
            prefix = obo.group(1)
        else:
            try:
                prefix, _, local = (
                    self.rdfGraph.namespace_manager.compute_qname(
                        entity, generate=False
                    )
                )
            except (KeyError, ValueError):
                return None
            if str(entity).startswith(BUILT_IN_NAMESPACES):
                label = local
        word = re.sub(r"\W+", "_", label).strip("_")
        name = f"{prefix}_{word}".lower()
        if prefix and word and IDENTIFIER.fullmatch(name):
            return name
        return None

    def _prefixed_name(self, iri):
        """
        Return ``prefix:local`` for *iri*, from the declared prefixes.

        The full IRI is returned when no prefix is declared for it, or
        when the local name is not a name.
        """
        try:
            prefix, _, local = self.rdfGraph.namespace_manager.compute_qname(
                iri, generate=False
            )
        except Exception:
            return str(iri)
        name = f"{prefix}:{local}"
        if prefix and _PREFIXED_NAME.match(name):
            return name
        return str(iri)

    def parse_individuals(self):
        """
        Return the facts of all the triples of the ontology, by predicate.

        A triple ``s p o`` is the fact ``p(s, o)``, the predicate being
        named after the property (see *names*); ``s rdf:type C`` is also
        the fact ``C(s)``. IRIs are the strings of their full IRI, blank
        nodes ``_:id`` and literals their Python value: numbers, strings
        (without their language tag), booleans, and dates and times as
        ISO strings. A column holding values of several types holds their
        strings, and one of integers and floats holds floats.

        Returns
        -------
        A dictionary from predicate names to sets of tuples.
        """
        facts = defaultdict(set)
        for subject, prop, value in self.rdfGraph:
            facts[self._parse_name(prop)].add(
                (term_value(subject), term_value(value))
            )
            if prop == RDF.type and isinstance(value, URIRef):
                facts[self._parse_name(value)].add((term_value(subject),))
        self._warn_collisions()
        return {
            name: uniform_columns(rows, name) for name, rows in facts.items()
        }

    def _parse_restriction(self, entity, restriction_dic):
        """Method for the identification of the type of restriction.
        Each of the possible available restrictions has its own
        method in charge of information parsing.

        Parameters
        ----------
        entity : URIRef
            entity to be parsed.

        restriction_dic : dict
            dictionary containing the information of the constraint
            to be processed.

        Returns
        -------
        A list of rules that compose the parsed constraint.

        """
        cons = []
        prop = restriction_dic[OWL.onProperty]

        if OWL.someValuesFrom in restriction_dic.keys():
            node = restriction_dic[OWL.someValuesFrom]
            if isinstance(node, BNode):
                node = self._solve_BNode(node)
            else:
                node = [node]
            cons = self._parse_someValuesFrom(entity, prop, node)

        elif OWL.allValuesFrom in restriction_dic.keys():
            node = restriction_dic[OWL.allValuesFrom]
            if isinstance(node, BNode):
                node = self._solve_BNode(node)
            else:
                node = [node]
            cons = self._parse_allValuesFrom(entity, prop, node)

        elif OWL.hasValue in restriction_dic.keys():
            node = restriction_dic[OWL.hasValue]
            if isinstance(node, BNode):
                # not a named individual
                warnings.warn("Not implemented yet: hasValue on a BNode")
            else:
                cons = self._parse_hasValue(entity, prop, [node])

        elif restriction_dic.keys() & CARDINALITIES:
            warnings.warn(
                "cardinality constraints cannot\n"
                "be implemented in Datalog syntax"
            )
        else:
            warnings.warn(
                "Not implemented yet: the restriction "
                f"{sorted(map(str, restriction_dic.keys()))}"
            )

        return cons

    def _parse_someValuesFrom(self, entity, prop, nodes):
        """After the restriction is identified as of type `someValuesFrom`,
        this function is in charge of parsing the information and returning it
        in the form of rules that our Datalog program can interpret.

        Parameters
        ----------
        entity : URIRef
            entity to be parsed.

        prop : URIRef
            properties associated with the entity.

        nodes : list
            list of the values associated with the entity and the property.
        """
        constraints = []
        with sure_is_not_pattern():
            support_prop = Symbol.fresh()
            x = Symbol.fresh()
            y = Symbol.fresh()
            onProp = Symbol(self._parse_name(prop))
            entity = Symbol(self._parse_name(entity))
            support_prop_x_y = FunctionApplication[bool](
                support_prop,
                (x, y),
                verify_type=False
            )
            entity_x = FunctionApplication[bool](
                entity,
                (x,),
                verify_type=False
            )
            for value in nodes:
                if is_datatype(value):
                    warnings.warn(NOT_IMPLEMENTED_DATATYPE_FILLER)
                    continue
                value = self._parse_name(value)
                value_y = FunctionApplication[bool](
                    Symbol(value), (y,), verify_type=False
                )
                exists_imp = RightImplication(support_prop_x_y, value_y)
                constraints.append(exists_imp)
            on_prop_x_y = FunctionApplication[bool](
                onProp,
                (x, y),
                verify_type=False
            )
            prop_imp = RightImplication(support_prop_x_y, on_prop_x_y)
            ext_rule = RightImplication(entity_x, support_prop_x_y)
            self._add_existential_rule(entity_x, ext_rule)

            constraints.append(ext_rule)
            constraints.append(prop_imp)

        return constraints

    def _parse_allValuesFrom(self, entity, prop, nodes):
        """After the restriction is identified as of type `allValuesFrom`,
        this function is in charge of parsing the information and returning it
        in the form of rules that our Datalog program can interpret.

        Parameters
        ----------
        entity : URIRef
            entity to be parsed.

        prop : URIRef
            properties associated with the entity.

        nodes : list
            list of the values associated with the entity and the property.
        """
        constraints = []
        x = Symbol.fresh()
        y = Symbol.fresh()
        ant = Symbol(self._parse_name(entity))
        onProp = Symbol(self._parse_name(prop))
        conj = Conjunction((ant(x), onProp(x, y)))
        for value in nodes:
            value = self._parse_name(value)
            constraints.append(RightImplication(conj, Symbol(value)(y)))

        return constraints

    def _parse_hasValue(self, entity, prop, nodes):
        """After the constraint is identified as of type `hasValue`,
        this function is in charge of parsing the information and returning it
        in the form of rules that our Datalog program can interpret.

        Parameters
        ----------
        entity : URIRef
            entity to be parsed.

        prop : URIRef
            properties associated with the entity.

        nodes : list
            list of the values associated with the entity and the property.
        """
        x = Symbol.fresh()
        ent = Symbol(self._parse_name(entity))
        onProp = Symbol(self._parse_name(prop))
        return [
            RightImplication(
                ent(x), onProp(x, self._value_constant(prop, nodes[0]))
            )
        ]

    def _value_constant(self, prop, value):
        """The constant of the individual or literal *value* of a
        ``hasValue`` of *prop*: with individuals, as they are named (see
        :func:`term_value`) and of the type of the column of the facts of
        *prop*, else a literal as its Python value; a boolean as its
        lexical form."""
        if self.individuals or isinstance(value, Literal):
            value = term_value(value)
        else:
            value = self._value_name(value)
        if self.individuals:
            column = [term_value(o) for o in self.rdfGraph.objects(None, prop)]
            convert = _column_type([*column, value])
            value = convert(value) if convert else value
        if isinstance(value, bool):
            value = str(value).lower()
        return Constant[type(value)](value, verify_type=False)

    def _solve_BNode(self, initial_node):
        """Named members of an ``owl:intersectionOf`` filler; none, with a
        warning, for any other class expression.

        Parameters
        ----------
        initial_node : BNode
            the class expression of the filler.

        Returns
        -------
        list
            The named members of the intersection.
         """
        graph = self.rdfGraph
        for list_node in graph.objects(initial_node, OWL.intersectionOf):
            members = list(graph.items(list_node))
            if any(isinstance(m, BNode) for m in members):
                warnings.warn(
                    "Not implemented yet: a class expression in an "
                    "intersection"
                )
            return [m for m in members if not isinstance(m, BNode)]
        warnings.warn(f"Not implemented yet: the filler {initial_node}")
        return []

    def _parse_property(self, entity, prop, value):
        """Any rule that is not a restriction or a derivation on
        classes(as the case of subClassOf or EnumeratedClass) is a
        property that defines a field inside the entity with its
        corresponding information. For example, the properties
        label, altLabel, definition, etc.

        This function is in charge of parsing that information; a property
        of rdf, rdfs or owl that is no annotation, or declared
        ``owl:ObjectProperty`` or ``owl:DatatypeProperty``, gives only a fact.

        Parameters
        ----------
        entity : URIRef
            entity to be parsed.

        prop : URIRef
            properties associated with the entity.

        nodes : URIRef
            value associated with the entity and the property.
        """
        with sure_is_not_pattern():
            entity = Symbol(self._parse_name(entity))
            entity_name = Constant[str](
                self._value_name(value), verify_type=False
            )
            prop_name = self._value_name(prop).split(":")[-1]
            neurolang_prop = Symbol(
                self.structural_knowledge_namespace + prop_name
            )
            est = FunctionApplication[bool](
                neurolang_prop,
                (
                    Constant[str](entity.name, verify_type=False),
                    entity_name
                ),
                verify_type=False
            )
            self._categorize_structural_knowledge([est])

            if prop not in ANNOTATION_PROPERTIES and (
                str(prop).startswith(BUILT_IN_NAMESPACES)
                or any((prop, RDF.type, kind) in self.rdfGraph
                       for kind in ASSERTION_PROPERTY_TYPES)
            ):
                return

            x = Symbol.fresh()
            ant = FunctionApplication[bool](
                entity, (x,), verify_type=False
            )
            label = Symbol(self._parse_name(prop))
            con = FunctionApplication[bool](
                label,
                (x, entity_name),
                verify_type=False
            )

            self._categorize_constraints([RightImplication(ant, con)])

            if prop == RDFS.label:
                x = Symbol.fresh()
                name = Constant[str](entity.name, verify_type=False)
                lower = Constant[str](
                    self._value_name(value).lower(), verify_type=False
                )
                # the names of the classes with this label are not instances
                # of the class: they are the entities of the connector's facts
                class_label = Symbol(
                    self.structural_knowledge_namespace + CLASS_LABEL
                )
                connector = self.connector_symbol
                self._categorize_structural_knowledge([
                    FunctionApplication[bool](
                        class_label, (name, lower), verify_type=False
                    ),
                    # so that dependency_matrix can resolve the connector
                    FunctionApplication[bool](
                        connector, (name, lower), verify_type=False
                    ),
                ])
                self._add_rules([Implication(
                    FunctionApplication[bool](
                        entity, (x,), verify_type=False
                    ),
                    Conjunction((
                        FunctionApplication[bool](
                            connector, (x, lower), verify_type=False
                        ),
                        Negation(FunctionApplication[bool](
                            class_label, (x, lower), verify_type=False
                        )),
                    ))
                )])

    def _parse_individual_related(self, entity, prop, value):
        entity = Symbol(self._parse_name(entity))
        entity_name = Constant[str](self._value_name(value), verify_type=False)
        label = Symbol(self._parse_name(prop))

        prop_name = self._value_name(prop).split(":")[-1]
        neurolang_prop = Symbol(
            self.structural_knowledge_namespace + prop_name
        )
        est = FunctionApplication[bool](
            neurolang_prop,
            (
                Constant[str](entity.name, verify_type=False),
                entity_name
            ),
            verify_type=False
        )
        self._categorize_structural_knowledge([est])

    def _parseEnumeratedClass(self, entity, prop, value):
        warnings.warn("Not implemented yet: EnumeratedClass")

    def _parseEquivalentClass(self, entity, prop, value):
        """``C ≡ E`` is ``C ⊑ E`` and ``E ⊑ C``, the latter if *value*
        is a named class or an ELI class expression (see
        :meth:`_eli_atoms`); else only ``C ⊑ E`` is read."""
        self._parseSubClass(entity, value)
        if not isinstance(value, BNode):
            self._parseSubClass(value, entity)
            return
        if not self._parse_eli_subclass(value, entity):
            warnings.warn(
                "Not implemented yet: equivalentClass with a class "
                "expression that is not an ELI expression, or owl:Thing"
            )

    def _parse_eli_subclass(self, expression, entity):
        """``E ⊑ C`` for the ELI class expression *expression* and the
        named class *entity*. Returns False, with nothing read, if
        *expression* is not an ELI expression or is ``owl:Thing``."""
        x = Symbol.fresh()
        atoms = self._eli_atoms(expression, x)
        if not atoms:
            return False
        antecedent = atoms[0] if len(atoms) == 1 else Conjunction(
            tuple(atoms)
        )
        self._categorize_constraints([RightImplication(
            antecedent, Symbol(self._parse_name(entity))(x)
        )])
        return True

    def _parse_class_expression_inclusions(self):
        """The inclusions ``E ⊑ C`` whose left side is a class expression
        (a blank node), which no named class holds."""
        for expression, _, entity in self.rdfGraph.triples(
            (None, RDFS.subClassOf, None)
        ):
            if not isinstance(expression, BNode):
                continue
            if isinstance(entity, BNode):
                warnings.warn(NOT_IMPLEMENTED_BOTH_EXPRESSIONS)
            elif not self._parse_eli_subclass(expression, entity):
                warnings.warn(NOT_IMPLEMENTED_LEFT_EXPRESSION)

    def _eli_atoms(self, expression, x):
        """The atoms, over the variable *x* and fresh ones, whose
        conjunction holds of *x* if it is an instance of *expression*, an
        ELI class expression (no atom for ``owl:Thing``), or None if it
        is not one: a named class, an ``owl:intersectionOf`` of ELI
        expressions, ``∃p.E``
        (``owl:someValuesFrom`` with E an ELI expression, p a named
        property) or ``owl:hasValue`` of a named individual.
        """
        graph = self.rdfGraph
        if expression == OWL.Thing:
            return []
        if not isinstance(expression, BNode):
            return [Symbol(self._parse_name(expression))(x)]
        for members in graph.objects(expression, OWL.intersectionOf):
            atoms = [
                self._eli_atoms(member, x)
                for member in graph.items(members)
            ]
            if None in atoms:
                return None
            return sum(atoms, [])
        prop = graph.value(expression, OWL.onProperty)
        if prop is None or isinstance(prop, BNode):
            return None
        onProp = Symbol(self._parse_name(prop))
        for filler in graph.objects(expression, OWL.someValuesFrom):
            y = Symbol.fresh()
            atoms = self._eli_atoms(filler, y)
            return None if atoms is None else [onProp(x, y)] + atoms
        for value in graph.objects(expression, OWL.hasValue):
            if not isinstance(value, BNode):
                return [onProp(x, self._value_constant(prop, value))]
        return None

    def _categorize_constraints(self, formulas):
        for sigma in formulas:
            sigma_functor = sigma.consequent.functor.name
            if sigma_functor in self.parsed_constraints:
                cons_set = self.parsed_constraints[sigma_functor]
                cons_set.add(sigma)
                self.parsed_constraints[sigma_functor] = cons_set
            else:
                self.parsed_constraints[sigma_functor] = set([sigma])

    def _categorize_structural_knowledge(self, formulas):
        for sigma in formulas:
            sigma_functor = sigma.functor
            if sigma_functor in self.estructural_knowledge:
                cons_set = self.estructural_knowledge[sigma_functor]
                cons_set.add(sigma)
                self.estructural_knowledge[sigma_functor] = cons_set
            else:
                self.estructural_knowledge[sigma_functor] = set([sigma])

    def _add_existential_rule(self, entity, rule):
        if entity not in self.existential_rules:
            self.existential_rules[entity] = [rule]
        else:
            rules = self.existential_rules[entity]
            rules.append(rule)
            self.existential_rules[entity] = rules

    def _add_rules(self, expressions):
        for exp in expressions:
            exp_functor = exp.consequent.functor
            if exp_functor in self.entity_rules:
                cons_set = self.entity_rules[exp_functor]
                cons_set.add(exp)
                self.entity_rules[exp_functor] = cons_set
            else:
                self.entity_rules[exp_functor] = set([exp])


def _guess_format(path) -> str:
    """Return the rdflib format of the file at *path*, RDF/XML by default."""
    if isinstance(path, (str, Path)):
        return guess_format(str(path)) or "xml"
    return "xml"


def term_value(term):
    """Return the Python value of an RDF *term* (see parse_individuals)."""
    if isinstance(term, BNode):
        return f"_:{term}"
    if isinstance(term, Literal):
        value = term.toPython()
        if isinstance(value, Literal):
            return str(value)
        if isinstance(value, decimal.Decimal):
            return float(value)
        if isinstance(value, (datetime.date, datetime.time)):
            return value.isoformat()
        if isinstance(value, (bool, int, float, str)):
            return value
        return str(value)
    return str(term)


def _column_type(values):
    """Return the type the values of a column are converted to."""
    types = {type(value) for value in values}
    if len(types) == 1:
        return None
    if types <= {int, float}:
        return float
    return str


def uniform_columns(rows, relation) -> set:
    """Return *rows*, those of the relation named *relation*, with the
    values of each column of a single type; warn, naming the relation and
    the column, for each column converted to text (numbers of two types
    are converted to floats without a warning)."""
    rows = list(rows)
    if not rows:
        return set()
    converters = [
        _column_type([row[i] for row in rows]) for i in range(len(rows[0]))
    ]
    if not any(converters):
        return set(rows)
    for column, convert in enumerate(converters):
        if convert is str:
            warnings.warn(
                f"column {column} of {relation} has values "
                "of different types: they are read as text"
            )
    return {
        tuple(
            convert(value) if convert else value
            for convert, value in zip(converters, row)
        )
        for row in rows
    }
