
import io
import re
import warnings
from typing import Callable

import pytest
from nl_expr.logic import Implication

from nl_expr.expressions import Constant, Symbol
from ..constraints_representation import RightImplication
from ..ontologies_parser import OntologyParser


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
    assert rule == Implication(chair(fresh_var), entity(fresh_var, Constant('chair')))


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
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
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


def test_a_cardinality_restriction_is_dropped_with_a_warning():
    """``owl:cardinality`` is dropped as ``minCardinality`` and
    ``maxCardinality`` are, not an error."""
    constraints = _parse_turtle(
        ":A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;"
        " owl:onProperty :p ; owl:cardinality 1 ] .",
        warning="cardinality",
    )
    assert _shapes(constraints) == set()


def test_union_in_the_filler_of_a_some_values_from_is_not_an_intersection():
    """``A ⊑ ∃p.(B ⊔ C)`` entails ``A ⊑ ∃p.⊤`` only, not ``∃p.B`` and
    ``∃p.C``."""
    constraints = _parse_turtle(
        ":A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;"
        " owl:onProperty :p ; owl:someValuesFrom [ a owl:Class ;"
        " owl:unionOf ( :B :C ) ] ] .",
        warning="unionOf",
    )
    assert _shapes_without_support(constraints) == {
        "A(x) -> aux(x, y)", "aux(x, y) -> p(x, y)",
    }


def test_union_in_the_filler_of_an_all_values_from_gives_no_constraint():
    constraints = _parse_turtle(
        ":A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;"
        " owl:onProperty :p ; owl:allValuesFrom [ a owl:Class ;"
        " owl:unionOf ( :B :C ) ] ] .",
        warning="unionOf",
    )
    assert constraints == {}


def test_a_blank_node_value_of_a_has_value_gives_no_constraint():
    constraints = _parse_turtle(
        ":A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;"
        " owl:onProperty :p ; owl:hasValue [ a :B ] ] .",
        warning="hasValue",
    )
    assert constraints == {}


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


def test_equivalent_class_of_eli_expressions_in_any_order():
    """Nested intersections and restrictions, the restriction first; the
    nested filler is read in the rule only."""
    constraints = _parse_turtle(
        ":A a owl:Class ; owl:equivalentClass [ owl:intersectionOf ("
        " [ a owl:Restriction ; owl:onProperty :q ; owl:someValuesFrom"
        " [ a owl:Restriction ; owl:onProperty :r ; owl:someValuesFrom :D ] ]"
        " :B [ owl:intersectionOf ( :C [ a owl:Restriction ;"
        " owl:onProperty :p ; owl:hasValue :v ] ) ] ) ] .",
        warning="filler",
    )
    shapes = _shapes_without_support(constraints)
    assert (
        "q(x, y) & r(y, z) & D(z) & B(x) & C(x) & p(x, u) -> A(x)" in shapes
    )
    assert {"A(x) -> B(x)", "A(x) -> C(x)", "A(x) -> p(x, y)"} <= shapes


def test_equivalent_class_with_a_class_expression_that_is_not_eli_is_half_read():
    """``A ≡ B ⊔ C`` is dropped, and ``A ≡ B ⊓ ∀p.C`` is read as
    ``A ⊑ B ⊓ ∀p.C`` only."""
    constraints = _parse_turtle(
        ":A a owl:Class ; owl:equivalentClass [ owl:unionOf ( :B :C ) ] ."
        ":D a owl:Class ; owl:equivalentClass [ owl:intersectionOf ( :B"
        " [ a owl:Restriction ; owl:onProperty :p ; owl:allValuesFrom :C ]"
        " ) ] .",
        warning="equivalentClass|unionOf",
    )
    assert _shapes(constraints) == {
        "D(x) -> B(x)", "D(x) & p(x, y) -> C(y)",
    }


def test_intersection_on_the_right_of_a_subclass_axiom_in_any_order():
    constraints = _parse_turtle(
        ":A a owl:Class ; rdfs:subClassOf [ owl:intersectionOf ("
        " [ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :B ]"
        " :C [ a owl:Restriction ; owl:onProperty :q ;"
        " owl:someValuesFrom :D ] :E ) ] ."
    )
    shapes = _shapes_without_support(constraints)
    assert {
        "A(x) -> C(x)", "A(x) -> E(x)",
        "aux(x, y) -> p(x, y)", "aux(x, y) -> B(y)",
        "aux(x, y) -> q(x, y)", "aux(x, y) -> D(y)",
    } <= shapes
    # each restriction has its own support predicate
    supports = {
        sigma.consequent.functor.name
        for sigmas in constraints.values() for sigma in sigmas
        if sigma.antecedent.functor.name == "A"
        and sigma.consequent.functor.name.startswith("fresh")
    }
    assert len(supports) == 2


def test_a_class_expression_on_the_left_of_a_subclass_axiom():
    """``∃p.A ⊑ B`` and ``A ⊓ ∃p.C ⊑ B`` are the rules
    ``p(x, y) ∧ A(y) → B(x)`` and ``A(x) ∧ p(x, y) ∧ C(y) → B(x)``; an
    expression on both sides, or a union, is warned about."""
    constraints = _parse_turtle(
        "[ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :A ]"
        " rdfs:subClassOf :B ."
        "[ owl:intersectionOf ( :A [ a owl:Restriction ;"
        " owl:onProperty :p ; owl:someValuesFrom :C ] ) ]"
        " rdfs:subClassOf :D ."
        "[ owl:unionOf ( :A :C ) ] rdfs:subClassOf :E ."
        "[ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :A ]"
        " rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :q ;"
        " owl:someValuesFrom :A ] .",
        warning="Not implemented",
    )
    assert _shapes(constraints) == {
        "p(x, y) & A(y) -> B(x)",
        "A(x) & p(x, y) & C(y) -> D(x)",
    }


def test_a_class_expression_equivalent_to_a_named_class():
    constraints = _parse_turtle(
        "[ a owl:Restriction ; owl:onProperty :p ; owl:hasValue :v ]"
        " owl:equivalentClass :B ."
    )
    shapes = _shapes(constraints)
    assert "B(x) -> p(x, y)" in shapes
    assert "p(x, y) -> B(x)" in shapes


def test_owl_thing_in_an_eli_expression_is_no_atom():
    constraints = _parse_turtle(
        "[ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom"
        " owl:Thing ] rdfs:subClassOf :B ."
    )
    assert _shapes(constraints) == {"p(x, y) -> B(x)"}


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
ex:A a owl:Class , rdfs:Class ; owl:disjointWith ex:B ; rdfs:label "a" ;
    rdfs:comment "an A" ; owl:deprecated true ; skos:definition "def" ;
    ex:custom "c" .
"""


def _class_triples_parser():
    return OntologyParser(
        io.StringIO(TURTLE_PREFIXES + CLASS_TRIPLES),
        load_format="turtle", names="prefixed",
        prefixes={"skos": "http://www.w3.org/2004/02/skos/core#"},
    )


def test_annotations_of_a_class_are_constraints_on_its_instances():
    """The annotation properties of OWL 2 and those outside rdf, rdfs and
    owl give ``A(x) → p(x, v)``; the structural facts are all there."""
    parser = _class_triples_parser()
    constraints, structural, _ = parser.parse_ontology()
    assert set(constraints) == {
        "rdfs:label", "rdfs:comment", "owl:deprecated", "skos:definition",
        "ex:custom",
    }
    assert _shapes(constraints) >= {"ex:A(x) -> rdfs:label(x, y)"}
    assert {s.name for s in structural} >= {
        "neurolang:label", "neurolang:comment", "neurolang:deprecated",
        "neurolang:definition", "neurolang:custom",
    }


def test_the_vocabulary_of_rdf_and_owl_on_a_class_is_no_instance_constraint():
    """``A owl:disjointWith B`` and ``A a rdfs:Class`` do not entail
    ``owl:disjointWith(x, 'B')`` or ``rdf:type(x, 'rdfs:Class')`` of the
    instances of ``A``; they stay as facts about the class."""
    parser = _class_triples_parser()
    constraints, structural, _ = parser.parse_ontology()
    assert "owl:disjointWith" not in constraints
    assert parser.type_name() not in constraints
    facts = {
        (f.functor.name, *(a.value for a in f.args))
        for facts in structural.values() for f in facts
    }
    assert ("neurolang:disjointWith", "ex:A", "ex:B") in facts
    assert ("neurolang:type", "ex:A", "rdfs:Class") in facts
    assert parser.disjointness == {(1, ("ex:A", "ex:B"))}


UNKNOWN_RESTRICTIONS = [
    "[ a owl:Restriction ; owl:onProperty :p ; owl:hasSelf true ]",
    "[ a owl:Restriction ; owl:onProperty :p ; "
    "owl:qualifiedCardinality 1 ; owl:onClass :B ]",
    "[ a owl:Restriction ; owl:onProperty :p ; "
    "owl:minQualifiedCardinality 1 ; owl:onClass :B ]",
    "[ a owl:Restriction ; owl:onProperty :p ; "
    "owl:maxQualifiedCardinality 1 ; owl:onClass :B ]",
]


@pytest.mark.parametrize("restriction", UNKNOWN_RESTRICTIONS)
@pytest.mark.parametrize("axiom", ["owl:equivalentClass", "rdfs:subClassOf"])
def test_an_unknown_restriction_is_dropped_with_a_warning(
    restriction, axiom
):
    constraints = _parse_turtle(
        f":A a owl:Class ; {axiom} {restriction} .",
        warning="Not implemented yet",
    )
    assert not _shapes(constraints)


def test_a_restriction_without_its_type_is_read():
    constraints = _parse_turtle(
        ":A a owl:Class ; rdfs:subClassOf "
        "[ owl:onProperty :p ; owl:someValuesFrom :B ] ."
    )
    assert constraints


def test_a_non_eli_equivalent_class_warns_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        OntologyParser(
            io.StringIO(
                TURTLE_PREFIXES
                + ":A a owl:Class ; owl:equivalentClass "
                "[ owl:unionOf (:B :C) ] ."
            ),
            load_format="turtle",
        ).parse_ontology()
    assert len([w for w in caught if "Not implemented" in str(w.message)]) == 1


def test_a_cycle_of_blank_nodes_is_not_an_eli_expression():
    constraints = _parse_turtle(
        ":A a owl:Class ; owl:equivalentClass _:a . "
        "_:a owl:intersectionOf ( _:b ) . "
        "_:b owl:intersectionOf ( _:a ) .",
        warning="Not implemented yet",
    )
    assert not _shapes(constraints)


@pytest.mark.parametrize("axiom", [
    "owl:disjointUnionOf (:B :C)", "owl:hasKey (:p)",
    "owl:disjointWith [ owl:unionOf (:B :C) ]",
])
def test_a_class_axiom_with_a_blank_node_is_skipped_with_a_warning(axiom):
    constraints = _parse_turtle(
        f":A a owl:Class ; {axiom} .", warning="Not implemented yet"
    )
    assert not _shapes(constraints)
