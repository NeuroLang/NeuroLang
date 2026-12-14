
import io
import re
import warnings
from typing import Callable
from nl_expr.logic import Implication

import pytest

from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import Conjunction
from ..constraints_representation import RightImplication
from ..ontologies_parser import (
    NOT_EQUAL,
    NOT_IMPLEMENTED_BOTH_EXPRESSIONS,
    NOT_IMPLEMENTED_DATATYPE_FILLER,
    NOT_IMPLEMENTED_HAS_KEY,
    NOT_IMPLEMENTED_LEFT_EXPRESSION,
    OntologyParser,
)


def test_1():
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
        xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <Ontology>
            <versionInfo>0.3.1</versionInfo>
        </Ontology>

        <owl:Class rdf:ID="AdministrativeStaff">
            <rdfs:label>administrative staff worker</rdfs:label>
            <rdfs:subClassOf rdf:resource="#Employee"/>
        </owl:Class>

        <owl:Class rdf:ID="Article">
            <rdfs:label>article</rdfs:label>
            <rdfs:subClassOf rdf:resource="#Publication"/>
        </owl:Class>

        <owl:Class rdf:ID="AssistantProfessor">
            <rdfs:label>assistant professor</rdfs:label>
            <rdfs:subClassOf rdf:resource="#Professor"/>
        </owl:Class>

        <owl:Class rdf:ID="AssociateProfessor">
            <rdfs:label>associate professor</rdfs:label>
            <rdfs:subClassOf rdf:resource="#Professor"/>
        </owl:Class>

        <owl:Class rdf:ID="Book">
            <rdfs:label>book</rdfs:label>
            <rdfs:subClassOf rdf:resource="#Publication"/>
        </owl:Class>
    </rdf:RDF>'''

    x = Symbol.fresh()
    Employee = Symbol('Employee')
    AdministrativeStaff = Symbol('AdministrativeStaff')
    Publication = Symbol('Publication')
    Article = Symbol('Article')
    Professor = Symbol('Professor')
    AssistantProfessor = Symbol('AssistantProfessor')
    AssociateProfessor = Symbol('AssociateProfessor')
    Book = Symbol('Book')

    label = Symbol('rdf-schema:label')

    imp1 = RightImplication(AdministrativeStaff(x), Employee(x))
    imp2 = RightImplication(Article(x), Publication(x))
    imp3 = RightImplication(AssistantProfessor(x), Professor(x))
    imp4 = RightImplication(AssociateProfessor(x), Professor(x))
    imp5 = RightImplication(Book(x), Publication(x))


    imp_label1 = RightImplication(AdministrativeStaff(x), label(x, Constant('administrative staff worker')))
    imp_label2 = RightImplication(AssistantProfessor(x), label(x, Constant('assistant professor')))
    imp_label3 = RightImplication(AssociateProfessor(x), label(x, Constant('associate professor')))
    imp_label4 = RightImplication(Book(x), label(x, Constant('book')))
    imp_label5 = RightImplication(Article(x), label(x, Constant('article')))

    onto = OntologyParser(io.StringIO(owl))
    constraints, _, _ = onto.parse_ontology()

    assert set(constraints.keys()) == set(['Employee', 'Publication', 'Professor', 'rdf-schema:label'])

    AdminConstraint = constraints['Employee']
    assert len(AdminConstraint) == 1 and isinstance(AdminConstraint, set)
    AdminConstraint = next(iter(AdminConstraint))
    assert isinstance(AdminConstraint, RightImplication)
    assert len(AdminConstraint.antecedent.args) == 1
    assert len(AdminConstraint.consequent.args) == 1
    assert AdminConstraint.antecedent.args[0] == AdminConstraint.consequent.args[0]
    assert AdminConstraint.antecedent.functor == imp1.antecedent.functor
    assert AdminConstraint.consequent.functor == imp1.consequent.functor

    PublicationConstraint = constraints['Publication']
    assert len(PublicationConstraint) == 2 and isinstance(PublicationConstraint, set)
    for pc in PublicationConstraint:
        assert isinstance(pc, RightImplication)
        assert len(pc.antecedent.args) == 1
        assert len(pc.consequent.args) == 1
        assert pc.antecedent.args[0] == pc.consequent.args[0]
        if pc.antecedent.functor == Article:
            assert pc.antecedent.functor == imp2.antecedent.functor
            assert pc.consequent.functor == imp2.consequent.functor
        elif pc.antecedent.functor == Book:
            assert pc.antecedent.functor == imp5.antecedent.functor
            assert pc.consequent.functor == imp5.consequent.functor
        else:
            assert False

    ProfessorConstraint = constraints['Professor']
    assert len(ProfessorConstraint) == 2 and isinstance(ProfessorConstraint, set)
    for pc in ProfessorConstraint:
        assert isinstance(pc, RightImplication)
        assert len(pc.antecedent.args) == 1
        assert len(pc.consequent.args) == 1
        assert pc.antecedent.args[0] == pc.consequent.args[0]
        if pc.antecedent.functor == AssistantProfessor:
            assert pc.antecedent.functor == imp3.antecedent.functor
            assert pc.consequent.functor == imp3.consequent.functor
        elif pc.antecedent.functor == AssociateProfessor:
            assert pc.antecedent.functor == imp4.antecedent.functor
            assert pc.consequent.functor == imp4.consequent.functor
        else:
            assert False

    Labels = constraints['rdf-schema:label']
    assert len(Labels) == 5 and isinstance(Labels, set)
    for l in Labels:
        assert isinstance(l, RightImplication)
        assert len(l.antecedent.args) == 1
        assert len(l.consequent.args) == 2
        assert l.antecedent.args[0] == l.consequent.args[0]
        assert isinstance(l.consequent.args[1], Constant)
        assert l.consequent.functor == label
        if l.antecedent.functor == AdministrativeStaff:
            assert l.consequent.args[1] == imp_label1.consequent.args[1]
        elif l.antecedent.functor == AssistantProfessor:
            assert l.consequent.args[1] == imp_label2.consequent.args[1]
        elif l.antecedent.functor == AssociateProfessor:
            assert l.consequent.args[1] == imp_label3.consequent.args[1]
        elif l.antecedent.functor == Book:
            assert l.consequent.args[1] == imp_label4.consequent.args[1]
        elif l.antecedent.functor == Article:
            assert l.consequent.args[1] == imp_label5.consequent.args[1]
        else:
            assert False

def test_2():
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
        xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <Ontology>
            <versionInfo>0.3.1</versionInfo>
        </Ontology>

        <owl:Class rdf:ID="ClericalStaff">
            <rdfs:label>clerical staff worker</rdfs:label>
            <rdfs:subClassOf rdf:resource="#AdministrativeStaff"/>
        </owl:Class>

        <owl:Class rdf:ID="College">
            <rdfs:label>school</rdfs:label>
            <rdfs:subClassOf rdf:resource="#Organization"/>
        </owl:Class>

        <owl:Class rdf:ID="ConferencePaper">
            <rdfs:label>conference paper</rdfs:label>
            <rdfs:subClassOf rdf:resource="#Article"/>
        </owl:Class>

        <owl:Class rdf:ID="Course">
            <rdfs:label>teaching course</rdfs:label>
            <rdfs:subClassOf rdf:resource="#Work"/>
        </owl:Class>
    </rdf:RDF>'''

    x = Symbol('x')
    ClericalStaff = Symbol('ClericalStaff')
    AdministrativeStaff = Symbol('AdministrativeStaff')
    College = Symbol('College')
    Organization = Symbol('Organization')
    ConferencePaper = Symbol('ConferencePaper')
    Article = Symbol('Article')
    Course = Symbol('Course')
    Work = Symbol('Work')
    label = Symbol('rdf-schema:label')

    imp1 = RightImplication(ClericalStaff(x), AdministrativeStaff(x))
    imp2 = RightImplication(College(x), Organization(x))
    imp3 = RightImplication(ConferencePaper(x), Article(x))
    imp4 = RightImplication(Course(x), Work(x))

    imp_label1 = RightImplication(ClericalStaff(x), label(x, Constant('clerical staff worker')))
    imp_label2 = RightImplication(College(x), label(x, Constant('school')),)
    imp_label3 = RightImplication(ConferencePaper(x), label(x, Constant('conference paper')))
    imp_label4 = RightImplication(Course(x), label(x, Constant('teaching course')))

    onto = OntologyParser(io.StringIO(owl))
    constraints, _, _ = onto.parse_ontology()

    assert set(constraints.keys()) == set(['AdministrativeStaff', 'Organization', 'Article', 'Work', 'rdf-schema:label'])

    AdminConstraint = constraints['AdministrativeStaff']
    assert len(AdminConstraint) == 1 and isinstance(AdminConstraint, set)
    AdminConstraint = next(iter(AdminConstraint))
    assert isinstance(AdminConstraint, RightImplication)
    assert len(AdminConstraint.antecedent.args) == 1
    assert len(AdminConstraint.consequent.args) == 1
    assert AdminConstraint.antecedent.args[0] == AdminConstraint.consequent.args[0]
    assert AdminConstraint.antecedent.functor == imp1.antecedent.functor
    assert AdminConstraint.consequent.functor == imp1.consequent.functor

    OrganizationConstraint = constraints['Organization']
    assert len(OrganizationConstraint) == 1 and isinstance(OrganizationConstraint, set)
    OrganizationConstraint = next(iter(OrganizationConstraint))
    assert isinstance(OrganizationConstraint, RightImplication)
    assert len(OrganizationConstraint.antecedent.args) == 1
    assert len(OrganizationConstraint.consequent.args) == 1
    assert OrganizationConstraint.antecedent.args[0] == OrganizationConstraint.consequent.args[0]
    assert OrganizationConstraint.antecedent.functor == imp2.antecedent.functor
    assert OrganizationConstraint.consequent.functor == imp2.consequent.functor

    ArticleConstraint = constraints['Article']
    assert len(ArticleConstraint) == 1 and isinstance(ArticleConstraint, set)
    ArticleConstraint = next(iter(ArticleConstraint))
    assert isinstance(ArticleConstraint, RightImplication)
    assert len(ArticleConstraint.antecedent.args) == 1
    assert len(ArticleConstraint.consequent.args) == 1
    assert ArticleConstraint.antecedent.args[0] == ArticleConstraint.consequent.args[0]
    assert ArticleConstraint.antecedent.functor == imp3.antecedent.functor
    assert ArticleConstraint.consequent.functor == imp3.consequent.functor

    WorkConstraint = constraints['Work']
    assert len(WorkConstraint) == 1 and isinstance(WorkConstraint, set)
    WorkConstraint = next(iter(WorkConstraint))
    assert isinstance(WorkConstraint, RightImplication)
    assert len(WorkConstraint.antecedent.args) == 1
    assert len(WorkConstraint.consequent.args) == 1
    assert WorkConstraint.antecedent.args[0] == WorkConstraint.consequent.args[0]
    assert WorkConstraint.antecedent.functor == imp4.antecedent.functor
    assert WorkConstraint.consequent.functor == imp4.consequent.functor


    Labels = constraints['rdf-schema:label']
    assert len(Labels) == 4 and isinstance(Labels, set)
    for l in Labels:
        assert isinstance(l, RightImplication)
        assert len(l.antecedent.args) == 1
        assert len(l.consequent.args) == 2
        assert l.antecedent.args[0] == l.consequent.args[0]
        assert isinstance(l.consequent.args[1], Constant)
        assert l.consequent.functor == label
        if l.antecedent.functor == ClericalStaff:
            assert l.consequent.args[1] == imp_label1.consequent.args[1]
        elif l.antecedent.functor == College:
            assert l.consequent.args[1] == imp_label2.consequent.args[1]
        elif l.antecedent.functor == ConferencePaper:
            assert l.consequent.args[1] == imp_label3.consequent.args[1]
        elif l.antecedent.functor == Course:
            assert l.consequent.args[1] == imp_label4.consequent.args[1]
        else:
            assert False


def test_3():
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
        xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <Ontology>
            <versionInfo>0.3.1</versionInfo>
        </Ontology>

        <owl:Class rdf:ID="Chair">
            <rdfs:label>chair</rdfs:label>
            <rdfs:subClassOf>
                <owl:Class>
                    <owl:intersectionOf rdf:parseType="Collection">
                        <owl:Class rdf:about="#Person" />
                        <owl:Restriction>
                            <owl:onProperty rdf:resource="#headOf" />
                            <owl:someValuesFrom>
                                <owl:Class rdf:about="#Department" />
                            </owl:someValuesFrom>
                        </owl:Restriction>
                    </owl:intersectionOf>
                </owl:Class>
            </rdfs:subClassOf>
            <rdfs:subClassOf rdf:resource="#Professor" />
        </owl:Class>
    </rdf:RDF>'''

    Professor = Symbol('Professor')
    Chair = Symbol('Chair')
    headOf = Symbol('headOf')
    Department = Symbol('Department')
    Person = Symbol('Person')

    label = Symbol('rdf-schema:label')

    onto = OntologyParser(io.StringIO(owl))
    constraints, _, _ = onto.parse_ontology()

    for c in constraints:
        if c.startswith('fresh'):
            support_rule = next(iter(constraints[c]))
            supportChair = support_rule.consequent.functor
            x = support_rule.consequent.args[0]
            y = support_rule.consequent.args[1]
            break

    assert set(constraints.keys()) == set(['Person', 'headOf', 'Department', 'Professor', 'rdf-schema:label', c])

    imp1 = RightImplication(Chair(x), Person(x))
    imp2 = RightImplication(Chair(x), supportChair(x, y))
    imp3 = RightImplication(supportChair(x, y), headOf(x, y))
    imp4 = RightImplication(supportChair(x, y), Department(y))
    imp5 = RightImplication(Chair(x), Professor(x),)

    imp_label = RightImplication(Chair(x), label(x, Constant('chair')))

    PersonConstraint = constraints['Person']
    assert len(PersonConstraint) == 1 and isinstance(PersonConstraint, set)
    PersonConstraint = next(iter(PersonConstraint))
    assert isinstance(PersonConstraint, RightImplication)
    assert len(PersonConstraint.antecedent.args) == 1
    assert len(PersonConstraint.consequent.args) == 1
    assert PersonConstraint.antecedent.args[0] == PersonConstraint.consequent.args[0]
    assert PersonConstraint.antecedent.functor == imp1.antecedent.functor
    assert PersonConstraint.consequent.functor == imp1.consequent.functor

    SupportConstraint = constraints[c]
    assert len(SupportConstraint) == 1 and isinstance(SupportConstraint, set)
    SupportConstraint = next(iter(SupportConstraint))
    assert isinstance(SupportConstraint, RightImplication)
    assert len(SupportConstraint.antecedent.args) == 1
    assert len(SupportConstraint.consequent.args) == 2
    assert SupportConstraint.antecedent.args[0] == SupportConstraint.consequent.args[0]
    assert SupportConstraint.antecedent.functor == imp2.antecedent.functor
    assert SupportConstraint.consequent.functor == imp2.consequent.functor

    headOfConstraint = constraints['headOf']
    assert len(headOfConstraint) == 1 and isinstance(headOfConstraint, set)
    headOfConstraint = next(iter(headOfConstraint))
    assert isinstance(headOfConstraint, RightImplication)
    assert len(headOfConstraint.antecedent.args) == 2
    assert len(headOfConstraint.consequent.args) == 2
    assert headOfConstraint.antecedent.args == headOfConstraint.consequent.args
    assert headOfConstraint.antecedent.functor == imp3.antecedent.functor
    assert headOfConstraint.consequent.functor == imp3.consequent.functor

    DepartmentConstraint = constraints['Department']
    assert len(DepartmentConstraint) == 1 and isinstance(DepartmentConstraint, set)
    DepartmentConstraint = next(iter(DepartmentConstraint))
    assert isinstance(DepartmentConstraint, RightImplication)
    assert len(DepartmentConstraint.antecedent.args) == 2
    assert len(DepartmentConstraint.consequent.args) == 1
    assert DepartmentConstraint.antecedent.args[1] == DepartmentConstraint.consequent.args[0]
    assert DepartmentConstraint.antecedent.functor == imp4.antecedent.functor
    assert DepartmentConstraint.consequent.functor == imp4.consequent.functor

    ProfessorConstraint = constraints['Professor']
    assert len(ProfessorConstraint) == 1 and isinstance(ProfessorConstraint, set)
    ProfessorConstraint = next(iter(ProfessorConstraint))
    assert isinstance(ProfessorConstraint, RightImplication)
    assert len(ProfessorConstraint.antecedent.args) == 1
    assert len(ProfessorConstraint.consequent.args) == 1
    assert ProfessorConstraint.antecedent.args[0] == ProfessorConstraint.consequent.args[0]
    assert ProfessorConstraint.antecedent.functor == imp5.antecedent.functor
    assert ProfessorConstraint.consequent.functor == imp5.consequent.functor

    Labels = constraints['rdf-schema:label']
    assert len(Labels) == 1 and isinstance(Labels, set)
    l = Labels.pop()
    assert isinstance(l, RightImplication)
    assert len(l.antecedent.args) == 1
    assert len(l.consequent.args) == 2
    assert l.antecedent.args[0] == l.consequent.args[0]
    assert isinstance(l.consequent.args[1], Constant)
    assert l.consequent.functor == label
    if l.antecedent.functor == Chair:
        assert l.consequent.args[1] == imp_label.consequent.args[1]
    else:
        assert False


def test_entity_rules():
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
        xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <Ontology>
            <versionInfo>0.3.1</versionInfo>
        </Ontology>
        <owl:Class rdf:ID="Chair">
            <rdfs:label>chair</rdfs:label>
            <rdfs:subClassOf>
                <owl:Class>
                    <owl:intersectionOf rdf:parseType="Collection">
                        <owl:Class rdf:about="#Person" />
                        <owl:Restriction>
                            <owl:onProperty rdf:resource="#headOf" />
                            <owl:someValuesFrom>
                                <owl:Class rdf:about="#Department" />
                            </owl:someValuesFrom>
                        </owl:Restriction>
                    </owl:intersectionOf>
                </owl:Class>
            </rdfs:subClassOf>
            <rdfs:subClassOf rdf:resource="#Professor" />
        </owl:Class>
    </rdf:RDF>'''

    entity = Symbol('Entity')
    onto = OntologyParser(io.StringIO(owl), connector_symbol=entity)
    _, _, entity_rules = onto.parse_ontology()

    chair = Symbol('Chair')
    keys = entity_rules.keys()
    assert len(keys) == 1
    assert chair in keys

    rule = entity_rules[chair]
    assert len(rule) == 1
    rule = rule.pop()
    assert isinstance(rule, Implication)
    assert rule.consequent.functor == chair
    assert len(rule.consequent.args) == 1 and rule.consequent.args[0].is_fresh

    fresh_var = rule.consequent.args[0]
    # the name of the class is no instance of it
    assert rule == Implication(chair(fresh_var), Conjunction((
        entity(fresh_var, Constant('chair')),
        NOT_EQUAL(fresh_var, Constant('Chair')),
    )))


KNOWLEDGE_GRAPH = """
@prefix pv: <http://ld.company.org/prod-vocab/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix ex: <http://example.org/> .

pv:Employee a owl:Class ; rdfs:label "Employee"@en .
pv:Manager a owl:Class ; rdfs:subClassOf pv:Employee ; rdfs:label "Manager" .
ex:e1 a pv:Employee ; pv:name "Ann"@en ; pv:age 31 ;
    pv:hired "2020-01-02"^^xsd:date ; pv:price [ pv:amount 2.5 ] .
ex:m1 a pv:Manager ; pv:name "Bob" ; pv:age 40.5 ;
    pv:manages ex:e1 .
<http://other.org/thing> <http://other.org/rel> "x" .
"""


def _knowledge_graph_parser():
    return OntologyParser(
        io.StringIO(KNOWLEDGE_GRAPH), load_format="turtle",
        individuals=True, names="prefixed",
    )


def test_individuals_are_facts_named_by_prefix():
    parser = _knowledge_graph_parser()
    parser.parse_ontology()
    facts = parser.parse_individuals()
    assert facts["pv:name"] == {
        ("http://example.org/e1", "Ann"), ("http://example.org/m1", "Bob"),
    }
    assert facts["pv:Manager"] == {("http://example.org/m1",)}
    assert ("http://example.org/m1", "http://ld.company.org/prod-vocab/Manager") \
        in facts["rdf:type"]
    assert facts["pv:manages"] == {
        ("http://example.org/m1", "http://example.org/e1")
    }
    assert facts["pv:hired"] == {("http://example.org/e1", "2020-01-02")}
    assert facts["pv:age"] == {
        ("http://example.org/e1", 31.0), ("http://example.org/m1", 40.5)
    }
    (price,) = facts["pv:price"]
    assert price[1].startswith("_:")
    assert facts["pv:amount"] == {(price[1], 2.5)}
    assert facts["http://other.org/rel"] == {("http://other.org/thing", "x")}
    assert ("http://ld.company.org/prod-vocab/Employee", "Employee") \
        in facts["rdfs:label"]


def test_individuals_keep_subclasses_as_constraints_only():
    parser = _knowledge_graph_parser()
    constraints, _, entity_rules = parser.parse_ontology()
    assert set(constraints) == {"pv:Employee"}
    assert entity_rules == {}


def test_ontology_format_is_guessed_from_the_extension(tmp_path):
    path = tmp_path / "graph.ttl"
    path.write_text(KNOWLEDGE_GRAPH)
    parser = OntologyParser(
        [path, str(path)], individuals=True, names="prefixed"
    )
    assert ("http://example.org/m1",) in parser.parse_individuals()[
        "pv:Manager"
    ]


PROPERTY_AXIOMS = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix : <http://ex.org/> .
:headOf rdfs:subPropertyOf :worksFor ; rdfs:domain :Person ;
    owl:inverseOf :headedBy ; owl:equivalentProperty :leads .
:worksFor rdfs:range :Org .
:knows a owl:SymmetricProperty, owl:TransitiveProperty .
:age rdfs:range xsd:integer .
:p rdfs:range [ owl:unionOf ( :A :B ) ] .
"""


def _shapes(constraints):
    """The constraints as strings over the variables x, y, z, u, v, w,
    named in the order of their first occurrence."""
    shapes = set()
    for sigmas in constraints.values():
        for sigma in sigmas:
            names = {}
            text = []
            for atom in (
                getattr(sigma.antecedent, "formulas", None)
                or (sigma.antecedent,)
            ) + (sigma.consequent,):
                for a in atom.args:
                    if a not in names:
                        names[a] = "xyzuvw"[len(names)]
                args = ", ".join(names[a] for a in atom.args)
                text.append(f"{atom.functor.name}({args})")
            shapes.add(" & ".join(text[:-1]) + " -> " + text[-1])
    return shapes


def test_property_axioms_are_constraints():
    """Each property axiom gives its constraints; a datatype range and a
    range that is a class expression give none."""
    import pytest

    parser = OntologyParser(
        io.StringIO(PROPERTY_AXIOMS), load_format="turtle"
    )
    with pytest.warns(UserWarning, match="BNode"):
        constraints, _, _ = parser.parse_ontology()
    assert _shapes(constraints) == {
        "headOf(x, y) -> worksFor(x, y)",
        "headOf(x, y) -> Person(x)",
        "headOf(x, y) -> headedBy(y, x)",
        "headedBy(x, y) -> headOf(y, x)",
        "headOf(x, y) -> leads(x, y)",
        "leads(x, y) -> headOf(x, y)",
        "worksFor(x, y) -> Org(y)",
        "knows(x, y) -> knows(y, x)",
        "knows(x, y) & knows(y, z) -> knows(x, z)",
    }


DISJOINTNESS_AXIOMS = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
:A owl:disjointWith :B .
[] a owl:AllDisjointClasses ; owl:members ( :C :D :E ) .
:F a owl:Class ; rdfs:subClassOf [ owl:complementOf :G ] .
:H a owl:Class ;
    rdfs:subClassOf [ owl:complementOf [ owl:unionOf ( :A :B ) ] ] .
:p owl:propertyDisjointWith :q .
[] a owl:AllDisjointProperties ; owl:members ( :r :s ) .
:A owl:disjointWith [ owl:unionOf ( :C :D ) ] .
"""


def test_disjointness_axioms_are_recorded():
    """Each pair of disjoint named classes, or properties, is recorded
    once; a class expression is warned about."""
    import pytest

    parser = OntologyParser(
        io.StringIO(DISJOINTNESS_AXIOMS), load_format="turtle"
    )
    with pytest.warns(UserWarning, match="complementOf|BNode"):
        parser.parse_ontology()
    assert parser.disjointness == {
        (1, tuple(pair)) for pair in ("AB", "CD", "CE", "DE", "FG")
    } | {(2, tuple(pair)) for pair in ("pq", "rs")}


def test_object_properties_are_the_iris_declared_so():
    graph = """
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix ex: <http://example.org/> .
ex:worksFor a owl:ObjectProperty .
ex:age a owl:DatatypeProperty .
[] a owl:ObjectProperty .
"""
    parser = OntologyParser(io.StringIO(graph), load_format="turtle")
    assert parser.object_properties() == {"http://example.org/worksFor"}


EX_NS = "http://example.org/"
OBO_NS = "http://purl.obolibrary.org/obo/"
LABEL_NAMES_TTL = """
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix obo: <http://purl.obolibrary.org/obo/> .
@prefix ex: <http://example.org/> .
"""


def _label_parser(text, **kwargs):
    return OntologyParser(
        io.StringIO(LABEL_NAMES_TTL + text), load_format="turtle",
        names="label", **kwargs
    )


def test_names_label_is_the_prefix_of_an_obo_id_and_the_label():
    parser = _label_parser("""
obo:BFO_0000050 a owl:ObjectProperty ; rdfs:label "part of" .
obo:UBERON_0001871 a owl:Class ; rdfs:label "temporal lobe" .
obo:EMAPA_18797 a owl:Class ; rdfs:label "Temporal Lobe" .
obo:UBERON_3 a owl:Class .
""")
    assert parser.property_names() == {
        f"{OBO_NS}BFO_0000050": "bfo_part_of"
    }
    assert parser.class_names() == {
        f"{OBO_NS}UBERON_0001871": "uberon_temporal_lobe",
        f"{OBO_NS}EMAPA_18797": "emapa_temporal_lobe",
        f"{OBO_NS}UBERON_3": "UBERON_3",
    }


def test_names_label_uses_the_prefix_of_the_namespace_otherwise():
    parser = _label_parser("""
rdfs:label a owl:DatatypeProperty ; rdfs:label "label" .
ex:Zed a owl:Class ; rdfs:label "the Zed" .
""")
    assert parser.property_names() == {
        "http://www.w3.org/2000/01/rdf-schema#label": "rdfs_label"
    }
    assert parser.class_names() == {f"{EX_NS}Zed": "ex_the_zed"}


def test_a_label_name_of_another_entity_falls_back_to_the_local_name():
    parser = _label_parser("""
obo:UBERON_1 a owl:Class ; rdfs:label "lobe" .
obo:UBERON_2 a owl:Class ; rdfs:label "Lobe" .
ex:Zed a owl:Class ; rdfs:label "other" .
ex:ex_other a owl:Class .
""")
    assert set(parser.class_names().values()) == {
        "UBERON_1", "UBERON_2", "Zed", "ex_other"
    }


def test_a_label_name_is_an_ascii_identifier():
    parser = _label_parser("""
obo:A_1 a owl:Class ; rdfs:label "café" .
obo:B_1 a owl:Class ; rdfs:label "" .
obo:C_1 a owl:Class ; rdfs:label "tagged"@fr, "untagged", "another" .
""")
    assert set(parser.class_names().values()) == {
        "A_1", "B_1", "c_another"
    }


def test_the_labels_mapping_names_without_labels_in_the_file():
    parser = _label_parser(
        "obo:BFO_0000050 a owl:ObjectProperty .",
        labels={f"{OBO_NS}BFO_0000050": "part of"},
    )
    assert set(parser.property_names().values()) == {"bfo_part_of"}


def test_names_label_keeps_the_values_of_the_annotations():
    parser = _label_parser("""
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
ex:i1 a owl:NamedIndividual ; skos:related ex:Lobe2 .
ex:Lobe2 a owl:Class ; rdfs:label "other lobe" .
""", individuals=True)
    _, knowledge, _ = parser.parse_ontology()
    assert parser.class_names() == {f"{EX_NS}Lobe2": "ex_other_lobe"}
    text = repr(knowledge)
    assert "'Lobe2'" in text and "other_lobe" not in text


def test_a_name_taken_by_another_iri_keeps_the_local_name():
    text = 'obo:UBERON_2 a owl:Class ; rdfs:label "Lobe" .'
    taken = {"uberon_lobe": f"{OBO_NS}UBERON_1"}
    assert _label_parser(text, taken=taken).class_names() == {
        f"{OBO_NS}UBERON_2": "UBERON_2"
    }
    taken = {"uberon_lobe": f"{OBO_NS}UBERON_2"}
    assert _label_parser(text, taken=taken).class_names() == {
        f"{OBO_NS}UBERON_2": "uberon_lobe"
    }
    assert _label_parser(text, taken={"uberon_lobe": None}).class_names() == {
        f"{OBO_NS}UBERON_2": "UBERON_2"
    }


def test_the_labels_function_is_called_once_for_the_unlabelled_only():
    calls = []

    def labels(iris):
        calls.append(sorted(iris))
        return {iri: "fetched" for iri in iris}

    parser = _label_parser("""
obo:UBERON_1 a owl:Class ; rdfs:label "in graph" .
obo:UBERON_2 a owl:Class .
obo:BFO_0000050 a owl:ObjectProperty .
""", labels=labels)
    assert parser.class_names() == {
        f"{OBO_NS}UBERON_1": "uberon_in_graph",
        f"{OBO_NS}UBERON_2": "uberon_fetched",
    }
    assert parser.property_names() == {
        f"{OBO_NS}BFO_0000050": "bfo_fetched"
    }
    assert calls == [[f"{OBO_NS}BFO_0000050", f"{OBO_NS}UBERON_2"]]


def test_the_label_order_is_given_untagged_english_smallest():
    def names(text, **kwargs):
        return set(_label_parser(
            "obo:A_1 a owl:Class ; " + text, **kwargs
        ).class_names().values())

    assert names('rdfs:label "z", "a"@fr, "b"@en .') == {"a_z"}
    assert names('rdfs:label "z"@fr, "b"@en-GB, "a"@de .') == {"a_b"}
    assert names('rdfs:label "z"@fr, "a"@de .') == {"a_a"}
    assert names('rdfs:label "graph" .', labels={
        f"{OBO_NS}A_1": "endpoint"
    }) == {"a_endpoint"}


def test_the_terms_of_rdf_rdfs_and_owl_are_named_by_prefix_and_local_name():
    parser = _label_parser("""
rdfs:label a owl:DatatypeProperty .
ex:Zed a owl:Class ; rdfs:label "zed" ; ex:p ex:Zed .
""")
    assert set(parser.property_names().values()) == {"rdfs_label"}
    assert parser.type_name() == "rdf_type"
    assert parser.class_names() == {f"{EX_NS}Zed": "ex_zed"}


def test_a_subclass_axiom_between_labelled_classes_uses_the_names():
    parser = _label_parser("""
obo:UBERON_1 a owl:Class ; rdfs:label "lobe" .
obo:UBERON_2 a owl:Class ; rdfs:label "temporal lobe" ;
    rdfs:subClassOf obo:UBERON_1 .
""")
    constraints, _, _ = parser.parse_ontology()
    assert any(
        "uberon_temporal_lobe(x) -> uberon_lobe(x)" in shape
        for shape in _shapes(constraints)
    )


TURTLE_PREFIXES = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
"""


def _parse_turtle(text, warning=None):
    """The constraints of the ontology ``text``, which must warn
    with a message matching ``warning`` if given."""
    parser = OntologyParser(
        io.StringIO(TURTLE_PREFIXES + text), load_format="turtle"
    )
    if warning is None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return parser.parse_ontology()[0]
    with pytest.warns(UserWarning, match=warning):
        return parser.parse_ontology()[0]


def _shapes_without_support(constraints):
    """The ``_shapes`` of ``constraints`` with the names of the fresh
    predicates of an existential restriction replaced by ``aux``."""
    return {
        re.sub(r"fresh_\w+?\(", "aux(", shape)
        for shape in _shapes(constraints)
    }


@pytest.mark.parametrize("cardinality", [
    "cardinality", "minCardinality", "maxCardinality",
    "qualifiedCardinality", "minQualifiedCardinality",
    "maxQualifiedCardinality",
])
def test_a_cardinality_restriction_is_dropped_with_a_warning(cardinality):
    """Every cardinality restriction, qualified or not, is dropped with a
    warning, not an error."""
    on_class = " owl:onClass :B ;" if "ualified" in cardinality else ""
    constraints = _parse_turtle(
        ":A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;"
        f" owl:onProperty :p ;{on_class} owl:{cardinality} 1 ] .",
        warning="cardinality",
    )
    assert _shapes(constraints) == set()


def test_an_intersection_in_the_filler_gives_a_constraint_per_member():
    constraints = _parse_turtle(
        ":A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;"
        " owl:onProperty :p ; owl:someValuesFrom [ a owl:Class ;"
        " owl:intersectionOf ( :B :C ) ] ] ."
        ":D a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;"
        " owl:onProperty :q ; owl:allValuesFrom [ a owl:Class ;"
        " owl:intersectionOf ( :B :C ) ] ] ."
    )
    assert _shapes_without_support(constraints) == {
        "A(x) -> aux(x, y)", "aux(x, y) -> p(x, y)",
        "aux(x, y) -> B(y)", "aux(x, y) -> C(y)",
        "D(x) & q(x, y) -> B(y)", "D(x) & q(x, y) -> C(y)",
    }


ELI_PARENT = (
    ":Parent a owl:Class ; owl:equivalentClass [ a owl:Class ;"
    " owl:intersectionOf ( :Person [ a owl:Restriction ;"
    " owl:onProperty :hasChild ; owl:someValuesFrom :Person ] ) ] ."
)


def test_equivalent_class_of_a_named_class_is_two_subclass_axioms():
    constraints = _parse_turtle(
        ":A a owl:Class ; owl:equivalentClass :B . :B a owl:Class ."
    )
    assert _shapes(constraints) == {"A(x) -> B(x)", "B(x) -> A(x)"}


def test_equivalent_class_of_an_eli_expression():
    """``Parent ≡ Person ⊓ ∃hasChild.Person`` is ``Parent ⊑ Person``,
    ``Parent ⊑ ∃hasChild.Person`` and the rule
    ``Person(x) ∧ hasChild(x, y) ∧ Person(y) → Parent(x)``."""
    constraints = _parse_turtle(ELI_PARENT)
    assert _shapes_without_support(constraints) == {
        "Parent(x) -> Person(x)",
        "Parent(x) -> aux(x, y)", "aux(x, y) -> hasChild(x, y)",
        "aux(x, y) -> Person(y)",
        "Person(x) & hasChild(x, y) & Person(y) -> Parent(x)",
    }


def test_equivalent_class_with_a_class_expression_that_is_not_eli_is_half_read():
    """``A ≡ B ⊔ C`` is dropped, and ``A ≡ B ⊓ ∀p.C`` is read as
    ``A ⊑ B ⊓ ∀p.C`` only, with one warning."""
    assert not _shapes(_parse_turtle(
        ":A a owl:Class ; owl:equivalentClass [ owl:unionOf ( :B :C ) ] .",
        warning="equivalentClass|unionOf",
    ))
    constraints = _parse_turtle(
        ":D a owl:Class ; owl:equivalentClass [ owl:intersectionOf"
        " ( :B [ a owl:Restriction ; owl:onProperty :p ;"
        " owl:allValuesFrom :C ] ) ] .",
        warning="Not implemented",
    )
    assert _shapes(constraints) == {
        "D(x) -> B(x)", "D(x) & p(x, y) -> C(y)",
    }


def test_a_class_expression_on_the_left_of_a_subclass_axiom():
    """``∃S.T ⊑ U`` and ``∃S.(T ⊓ ∃R.V) ⊑ W`` are rules."""
    constraints = _parse_turtle(
        "[ a owl:Restriction ; owl:onProperty :S ;"
        " owl:someValuesFrom :T ] rdfs:subClassOf :U ."
        "[ a owl:Restriction ; owl:onProperty :S ;"
        " owl:someValuesFrom [ owl:intersectionOf ( :T"
        " [ a owl:Restriction ; owl:onProperty :R ;"
        " owl:someValuesFrom :V ] ) ] ] rdfs:subClassOf :W ."
    )
    assert _shapes(constraints) == {
        "S(x, y) & T(y) -> U(x)",
        "S(x, y) & T(y) & R(y, z) & V(z) -> W(x)",
    }


def test_a_non_eli_class_expression_on_the_left_of_a_subclass_axiom_warns():
    constraints = _parse_turtle(
        "[ owl:unionOf ( :B :C ) ] rdfs:subClassOf :U .",
        warning=re.escape(NOT_IMPLEMENTED_LEFT_EXPRESSION),
    )
    assert not _shapes(constraints)


def test_a_class_expression_on_both_sides_of_a_subclass_axiom_warns():
    constraints = _parse_turtle(
        "[ a owl:Restriction ; owl:onProperty :S ; owl:someValuesFrom :T ]"
        " rdfs:subClassOf [ owl:intersectionOf ( :U [ a owl:Restriction ;"
        " owl:onProperty :R ; owl:someValuesFrom :V ] ) ] .",
        warning=re.escape(NOT_IMPLEMENTED_BOTH_EXPRESSIONS),
    )
    assert not _shapes(constraints)


def test_owl_thing_in_an_eli_expression_is_no_atom():
    constraints = _parse_turtle(
        ":B a owl:Class ; owl:equivalentClass [ a owl:Restriction ;"
        " owl:onProperty :p ; owl:someValuesFrom owl:Thing ] ."
    )
    assert "p(x, y) -> B(x)" in _shapes_without_support(constraints)


def test_property_chain_axioms_are_rules():
    """``q owl:propertyChainAxiom (p1 ... pn)`` is
    ``p1(x, y1) ∧ ... ∧ pn(y(n-1), z) → q(x, z)``; a chain of one property
    is a sub-property axiom; an anonymous property or an empty chain
    gives none."""
    constraints = _parse_turtle(
        ":hasUncle owl:propertyChainAxiom ( :hasParent :hasBrother ) ."
        ":r owl:propertyChainAxiom ( :a :b :c ) ."
        ":s owl:propertyChainAxiom ( :a ) .",
    )
    assert _shapes(constraints) == {
        "hasParent(x, y) & hasBrother(y, z) -> hasUncle(x, z)",
        "a(x, y) & b(y, z) & c(z, u) -> r(x, u)",
        "a(x, y) -> s(x, y)",
    }
    constraints = _parse_turtle(
        ":q owl:propertyChainAxiom ( :a [ owl:inverseOf :b ] ) ."
        ":t owl:propertyChainAxiom () .",
        warning="BNode",
    )
    assert constraints == {}


CLASS_TRIPLES = """
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix ex: <http://ex.org/> .
ex:B a owl:Class .
skos:definition a owl:AnnotationProperty .
ex:custom a owl:AnnotationProperty .
ex:A a owl:Class , rdfs:Class ; owl:disjointWith ex:B ; rdfs:label "a" ;
    rdfs:comment "an A" ; owl:deprecated true ; skos:definition "def" ;
    ex:custom "c" .
"""


def test_class_triples_are_constraints_only_if_not_vocabulary():
    """The annotation properties of OWL 2 and the declared ones give ``A(x) → p(x, v)``, while ``A owl:disjointWith B`` and
    ``A a rdfs:Class`` stay facts about the class; the facts are all there."""
    parser = OntologyParser(
        io.StringIO(TURTLE_PREFIXES + CLASS_TRIPLES),
        load_format="turtle", names="prefixed",
        prefixes={"skos": "http://www.w3.org/2004/02/skos/core#"},
    )
    constraints, structural, _ = parser.parse_ontology()
    assert set(constraints) == {
        "rdfs:label", "rdfs:comment", "owl:deprecated", "skos:definition",
        "ex:custom",
    }
    assert _shapes(constraints) >= {"ex:A(x) -> rdfs:label(x, y)"}
    assert "owl:disjointWith" not in constraints
    assert parser.type_name() not in constraints
    facts = {
        (f.functor.name, *(a.value for a in f.args))
        for facts in structural.values() for f in facts
    }
    assert {s.name for s in structural} >= {
        "neurolang:label", "neurolang:comment", "neurolang:deprecated",
        "neurolang:definition", "neurolang:custom",
    }
    assert ("neurolang:disjointWith", "ex:A", "ex:B") in facts
    assert ("neurolang:type", "ex:A", "rdfs:Class") in facts


def test_an_unknown_restriction_is_dropped_with_a_warning():
    constraints = _parse_turtle(
        ":A a owl:Class ; owl:equivalentClass [ a owl:Restriction ;"
        " owl:onProperty :p ; owl:hasSelf true ] .",
        warning="Not implemented yet",
    )
    assert not _shapes(constraints)


XSD_PREFIX = "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> ."


def _parse(turtle, **kwargs):
    parser = OntologyParser(
        io.StringIO(TURTLE_PREFIXES + XSD_PREFIX + turtle),
        load_format="turtle", **kwargs
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = parser.parse_ontology()
    return result, [str(w.message) for w in caught]


def test_label_rule_excludes_the_names_of_the_classes_of_the_label():
    (_, _, rules), _ = _parse(
        ':A a owl:Class ; rdfs:label "Region" . '
        ':B a owl:Class ; rdfs:label "region" . '
        ':C a owl:Class ; rdfs:label "other" .'
    )
    excluded = {}
    for functor, rule in rules.items():
        (rule,) = rule
        excluded[functor.name] = {
            atom.args[1].value for atom in rule.antecedent.formulas
            if atom.functor == NOT_EQUAL
        }
    assert excluded == {"A": {"A", "B"}, "B": {"A", "B"}, "C": {"C"}}


def test_datatype_properties_and_object_properties_are_not_annotations():
    (constraints, _, _), _ = _parse(
        ":r a owl:ObjectProperty . :d a owl:DatatypeProperty . "
        ":a a owl:AnnotationProperty . "
        ":A a owl:Class ; :r :B ; :d 3 ; :a 4 ; :u 5 ."
    )
    assert set(constraints) == {"a"}


def test_domain_of_an_annotation_property_is_no_constraint():
    (constraints, _, _), _ = _parse(
        ":a a owl:AnnotationProperty ; rdfs:domain :D ; rdfs:range :E . "
        ":p a owl:ObjectProperty ; rdfs:domain :D ."
    )
    assert _shapes(constraints) == {"p(x, y) -> D(x)"}


def test_classes_with_the_same_local_name_are_named_by_their_iri():
    ttl = (
        ":Dean a owl:Class . "
        "<http://other.org/Dean> a owl:Class ; rdfs:subClassOf :Dean2 . "
        ":Dean2 a owl:Class ."
    )
    parser = OntologyParser(
        io.StringIO(TURTLE_PREFIXES + ttl), load_format="turtle"
    )
    with pytest.warns(UserWarning, match="same local name"):
        names = parser.class_names()
    assert names["http://ex.org/Dean"] == "http://ex.org/Dean"
    assert names["http://other.org/Dean"] == "http://other.org/Dean"
    assert names["http://ex.org/Dean2"] == "Dean2"


def test_has_value_names_an_individual_as_individuals_are_named():
    ttl = (
        ":C a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; "
        "owl:onProperty :p ; owl:hasValue :b ] , [ a owl:Restriction ; "
        "owl:onProperty :age ; owl:hasValue 30 ] ."
    )
    values = {}
    for individuals in (False, True):
        (constraints, _, _), _ = _parse(ttl, individuals=individuals)
        values[individuals] = {
            name: next(iter(sigmas)).consequent.args[1]
            for name, sigmas in constraints.items()
        }
    assert values[False]["p"] == Constant("b")
    assert values[True]["p"] == Constant("http://ex.org/b")
    assert values[False]["age"] == values[True]["age"] == Constant(30)


def test_a_datatype_filler_is_no_class():
    (constraints, _, _), caught = _parse(
        ":C a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; "
        "owl:onProperty :d ; owl:someValuesFrom xsd:integer ] ."
    )
    assert caught == [NOT_IMPLEMENTED_DATATYPE_FILLER]
    # only the existence of a value of d is read
    assert "d" in constraints
    assert "integer" not in {
        atom.functor.name for sigmas in constraints.values()
        for sigma in sigmas for atom in (sigma.antecedent, sigma.consequent)
    }


@pytest.mark.parametrize("individuals", [False, True])
def test_has_key_is_dropped_with_a_warning(individuals):
    (constraints, _, _), caught = _parse(
        ":C a owl:Class ; owl:hasKey ( :p ) . :p a owl:ObjectProperty .",
        individuals=individuals,
    )
    assert caught == [NOT_IMPLEMENTED_HAS_KEY]
    assert constraints == {}
