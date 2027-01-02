"""Ontologies loaded into a frontend: the parser's tests are in
``neurolang/datalog/tests/test_ontologies_parser.py``."""

import io
import re
import warnings

import pytest
from typing import AbstractSet, Callable, Tuple
from nl_core.datalog.wrapped_collections import WrappedRelationalAlgebraSet
from nl_expr.logic import Conjunction, Implication, Union

from nl_expr.exceptions import (
    UnsupportedProgramError,
    NegativeFormulaNotSafeRangeException,
    NeuroLangException,
    SymbolNotFoundError,
)
from nl_core.datalog.ontologies_rewriter import CutRewritingWarning
from nl_expr.config import config
from nl_expr.expressions import Constant, Symbol
from nl_core.probabilistic.exceptions import (
    ForbiddenConditionalQueryNoProb,
    UnsupportedQueryError,
)
from nl_core.datalog.ontologies_parser import (
    NAME_COLLISION, NOT_IMPLEMENTED_DATATYPE_FILLER, NOT_IMPLEMENTED_HAS_KEY,
    NOT_IMPLEMENTED_SAME_AS,
)
from ...frontend import NeurolangPDL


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



def test_open_world_example():
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
        xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <Ontology>
            <versionInfo>0.3.1</versionInfo>
        </Ontology>

        <owl:Class rdf:ID="Dean">
            <rdfs:label>dean</rdfs:label>
            <rdfs:subClassOf>
                <owl:Class>
                    <owl:intersectionOf rdf:parseType="Collection">
                        <owl:Class rdf:about="#Person" />
                        <owl:Restriction>
                            <owl:onProperty rdf:resource="#headOf" />
                            <owl:someValuesFrom>
                                <owl:Class rdf:about="#College" />
                            </owl:someValuesFrom>
                        </owl:Restriction>
                    </owl:intersectionOf>
                </owl:Class>
            </rdfs:subClassOf>
            <rdfs:subClassOf rdf:resource="#Professor" />
        </owl:Class>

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

    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(owl))

    nl.add_tuple_set([('Juan',), ('Manuel',)], name='Dean')
    nl.add_tuple_set([('Miguel',), ('Alberto',)], name='Chair')
    nl.add_tuple_set([('College A',), ('College B',)], name='College')
    nl.add_tuple_set([('Department A',), ('Department B',)], name='Department')

    with nl.scope as e:
        e.answer[e.a] = (
            e.headOf[e.a, e.b] &
            e.College[e.b]
        )

        f_term = nl.solve_all()

    res = f_term['answer'].as_pandas_dataframe().values
    assert (res == [['Juan'], ['Manuel']]).all()


def test_retrieve_property():
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
        xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <Ontology>
            <versionInfo>0.3.1</versionInfo>
        </Ontology>

        <owl:Class rdf:ID="Dean">
            <rdfs:label>dean</rdfs:label>
            <rdfs:subClassOf>
                <owl:Class>
                    <owl:intersectionOf rdf:parseType="Collection">
                        <owl:Class rdf:about="#Person" />
                        <owl:Restriction>
                            <owl:onProperty rdf:resource="#headOf" />
                            <owl:someValuesFrom>
                                <owl:Class rdf:about="#College" />
                            </owl:someValuesFrom>
                        </owl:Restriction>
                    </owl:intersectionOf>
                </owl:Class>
            </rdfs:subClassOf>
            <rdfs:subClassOf rdf:resource="#Professor" />
        </owl:Class>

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

    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(owl))

    nl.add_tuple_set([('Juan',), ('Manuel',)], name='Dean')
    nl.add_tuple_set([('Miguel',), ('Alberto',)], name='Chair')
    nl.add_tuple_set([('College A',), ('College B',)], name='College')
    nl.add_tuple_set([('Department A',), ('Department B',)], name='Department')

    label = nl.new_symbol(name='rdf-schema:label')

    with nl.scope as e:
        e.answer[e.a] = (
            label[e.a, 'dean']
        )

        f_term = nl.solve_all()

    res = f_term['answer'].as_pandas_dataframe().values
    assert (res == [['Juan'], ['Manuel']]).all()


def test_retrieve_subclass():
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
        xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <Ontology>
            <versionInfo>0.3.1</versionInfo>
        </Ontology>

        <owl:Class rdf:ID="Dean">
            <rdfs:label>dean</rdfs:label>
            <rdfs:subClassOf>
                <owl:Class>
                    <owl:intersectionOf rdf:parseType="Collection">
                        <owl:Class rdf:about="#Person" />
                        <owl:Restriction>
                            <owl:onProperty rdf:resource="#headOf" />
                            <owl:someValuesFrom>
                                <owl:Class rdf:about="#College" />
                            </owl:someValuesFrom>
                        </owl:Restriction>
                    </owl:intersectionOf>
                </owl:Class>
            </rdfs:subClassOf>
            <rdfs:subClassOf rdf:resource="#Professor" />
        </owl:Class>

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

    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(owl))

    nl.add_tuple_set([('Juan',), ('Manuel',)], name='Dean')
    nl.add_tuple_set([('Miguel',), ('Alberto',)], name='Chair')
    nl.add_tuple_set([('College A',), ('College B',)], name='College')
    nl.add_tuple_set([('Department A',), ('Department B',)], name='Department')

    with nl.scope as e:
        e.answer[e.a] = (
            e.Professor[e.a]
        )

        f_term = nl.solve_all()

    res = f_term['answer'].as_pandas_dataframe().values
    assert ['Miguel'] in res
    assert ['Alberto'] in res
    assert ['Juan'] in res
    assert ['Manuel'] in res
    assert len(res) == 4


def test_knowledge_subclassof():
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

    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(owl))

    subClassOf = nl.new_symbol(name='neurolang:subClassOf')
    with nl.scope as e:
        e.answer[e.a] = (
            subClassOf[e.a, 'Professor']
        )

        f_term = nl.query((e.a,), e.answer(e.a))

    res = f_term.as_pandas_dataframe().values
    assert (res == [['Chair']]).all()


def test_knowledge_property():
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

    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(owl))

    label = nl.new_symbol(name='neurolang:label')
    with nl.scope as e:
        e.answer[e.a] = (
            label[e.a, 'chair']
        )

        f_term = nl.query((e.a,), e.answer[e.a])

    res = f_term.as_pandas_dataframe().values
    assert (res == [['Chair']]).all()


def test_entity_rules_inclusion():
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

    nl = NeurolangPDL()

    entity = nl.load_ontology(io.StringIO(owl), connector_symbol_name='Entity')

    chair = Symbol('Chair')
    assert chair in nl.symbol_table

    assert len(nl.symbol_table[chair].formulas) == 1
    rule = nl.symbol_table[chair].formulas[0]

    assert isinstance(rule, Implication)
    assert rule.consequent.functor == chair
    assert len(rule.consequent.args) == 1 and rule.consequent.args[0].is_fresh



def test_a_query_has_the_label_rules_of_the_classes_it_reads():
    nl, _ = _load_soundness(
        ":A a owl:Class ; rdfs:label 'a' ; rdfs:subClassOf :B . "
        ":B a owl:Class ; rdfs:label 'b' . :C a owl:Class ; rdfs:label 'c' .",
        {"fact": [("x",)]}, connector_symbol_name="entity",
    )
    nl.add_tuple_set([("x", "a"), ("y", "b"), ("z", "c")], name="entity")
    for query, answer, classes in [
        ("ans(x) :- fact(x)", {("x",)}, set()),
        ("ans(x) :- B(x)", {("x",), ("y",)}, {"A", "B"}),
    ]:
        assert set(nl.execute_datalog_program(query)) == answer
        assert {
            rule.consequent.functor.name
            for rule in nl.current_program_rewritten.formulas
        } & {"A", "B", "C"} == classes


def test_connector_edb_populated_for_word_lower():
    """
    Regression test: loading an ontology should populate the connector
    symbol's EDB with (entity_name, lower_label) tuples so that queries
    like ``e.term == word_lower[e.onto_term]`` (which compile to an
    ExtendedProjection) can find matching rows via the connector.

    Before the fix, ``_parse_property`` created entity rules that used
    the connector symbol in their body but never inserted corresponding
    EDB facts for that symbol, causing ``lower_terms`` to return empty.
    """
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
             xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
             xmlns:owl="http://www.w3.org/2002/07/owl#">
        <owl:Class rdf:about="http://example.org/Cognition">
            <rdfs:label>Cognition</rdfs:label>
        </owl:Class>
        <owl:Class rdf:about="http://example.org/Memory">
            <rdfs:label>Memory</rdfs:label>
        </owl:Class>
    </rdf:RDF>'''

    nl = NeurolangPDL()
    connector = nl.load_ontology(io.StringIO(owl))

    word_lower = nl.add_symbol(
        lambda x: x.lower(),
        name='word_lower',
        type_=Callable[[str], str],
    )

    with nl.scope as e:
        e.ontology_terms[e.term, e.onto_term] = connector(e.onto_term, e.term)
        e.lower_terms[e.term, e.onto_term] = (
            e.ontology_terms(e.term, e.onto_term)
            & (e.term == word_lower[e.onto_term])
        )
        result = nl.query(
            (e.term, e.onto_term), e.lower_terms(e.term, e.onto_term)
        )

    df = result.as_pandas_dataframe()
    rows = set(zip(df['term'], df['onto_term']))
    assert ('cognition', 'Cognition') in rows
    assert ('memory', 'Memory') in rows
    assert ('cognition', 'Cognition') in rows
    assert ('memory', 'Memory') in rows


def test_load_individuals_with_subclass_reasoning():
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(KNOWLEDGE_GRAPH), format="turtle", individuals=True,
        names="prefixed",
    )
    employees = nl.execute_datalog_program("ans(e) :- pv:Employee(e)")
    assert set(employees) == {
        ("http://example.org/e1",), ("http://example.org/m1",)
    }
    names = nl.execute_datalog_program(
        "ans(n) :- pv:Employee(e), pv:name(e, n), (n != 'Ann')"
    )
    assert set(names) == {("Bob",)}
    managed = nl.execute_datalog_program(
        "ans(n) :- pv:manages(<http://example.org/m1>, e), pv:name(e, n)"
    )
    assert set(managed) == {("Ann",)}
    assert not any(
        getattr(s, "name", "").startswith("fresh") for s in nl.symbol_table
    )


def test_ontology_predicates_are_recorded():
    nl = NeurolangPDL()
    nl.add_tuple_set([("a", 1)], name="table")
    assert nl.ontology_predicates == set()
    nl.load_ontology(
        io.StringIO(KNOWLEDGE_GRAPH), format="turtle", individuals=True,
        names="prefixed",
    )
    assert {"pv:Employee", "pv:name", "pv:manages"} <= nl.ontology_predicates
    assert "table" not in nl.ontology_predicates


def test_negation_beside_a_class_with_subclasses():
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(KNOWLEDGE_GRAPH), format="turtle", individuals=True,
        names="prefixed",
    )
    unmanaged = nl.execute_datalog_program(
        "managed(x) :- pv:manages(m, x)\n"
        "ans(e) :- pv:Employee(e), ~managed(e)"
    )
    assert set(unmanaged) == {("http://example.org/m1",)}


def test_query_a_property_the_ontology_only_constrains():
    """``headOf`` has a constraint, no rule and no fact: it is queried as
    an EDB predicate, not by magic sets, which found no rule to adorn. A
    Dean heads something, so is an answer when ``b`` is projected out,
    once there are Deans."""
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <owl:Class rdf:ID="Dean">
            <rdfs:subClassOf>
                <owl:Restriction>
                    <owl:onProperty rdf:resource="#headOf" />
                    <owl:someValuesFrom rdf:resource="#College" />
                </owl:Restriction>
            </rdfs:subClassOf>
        </owl:Class>
    </rdf:RDF>'''
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(owl))
    assert not set(nl.execute_datalog_program("ans(a) :- headOf(a, b)"))
    nl.add_tuple_set([('Juan',)], name='Dean')
    with nl.scope as e:
        e.answer[e.a, e.b] = e.headOf[e.a, e.b]
        expected = set(nl.solve_all().get('answer', ()))

    res = nl.execute_datalog_program("ans(a, b) :- headOf(a, b)")
    assert set(res) == expected
    res = nl.execute_datalog_program("ans(a) :- headOf(a, b)")
    assert set(res) == {('Juan',)}
    assert nl.execute_datalog_program("ans() :- headOf(a, b)")
    res = nl.execute_datalog_program("ans(count(a)) :- headOf(a, b)")
    assert set(res) == {(1,)}
    # b is distinguished by the head's term: the constraint does not apply.
    res = nl.execute_datalog_program("ans(count(b)) :- headOf(a, b)")
    assert set(res) == set()
    # the same projection written with exists, in the query's own rule
    res = nl.execute_datalog_program("ans(a) :- exists(b; headOf(a, b))")
    assert set(res) == {('Juan',)}
    res = nl.execute_datalog_program(
        "ans(a) :- Dean(a), exists(b; headOf(a, b))")
    assert set(res) == {('Juan',)}


DEAN_DEPT_UNIT = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
:Dean a owl:Class ; rdfs:subClassOf [
    a owl:Restriction ; owl:onProperty :headOf ; owl:someValuesFrom :Dept
] .
:Dept a owl:Class ; rdfs:subClassOf :Unit .
:Unit a owl:Class .
"""


def test_full_rule_on_the_value_an_existential_introduces():
    """``Dept ⊑ Unit`` is applied by the chase to named departments and by
    the rewriting to the unnamed one each Dean heads."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(DEAN_DEPT_UNIT), format="turtle")
    nl.add_tuple_set([('Juan',)], name='Dean')
    nl.add_tuple_set([('Ana', 'Physics')], name='headOf')
    nl.add_tuple_set([('Physics',)], name='Dept')
    res = nl.execute_datalog_program("ans(x) :- headOf(x, y), Unit(y)")
    assert set(res) == {('Juan',), ('Ana',)}
    res = nl.execute_datalog_program("ans(x, y) :- headOf(x, y), Unit(y)")
    assert set(res) == {('Ana', 'Physics')}
    assert set(nl.execute_datalog_program("ans(y) :- Unit(y)")) == {
        ('Physics',)
    }
    # The count is over the union of the rewritings of its body.
    res = nl.execute_datalog_program("ans(count(x)) :- headOf(x, y)")
    assert set(res) == {(2,)}
    res = nl.execute_datalog_program(
        "ans(x, w) :- headOf(x, y), Unit(y), headOf(w, z), Unit(z)"
    )
    names = ('Ana', 'Juan')
    assert set(res) == {(a, b) for a in names for b in names}


def _dean_dept_unit():
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(DEAN_DEPT_UNIT), format="turtle")
    return nl


def _probabilities(nl, query):
    return {
        row[:-1]: pytest.approx(row[-1])
        for row in nl.execute_datalog_program(query)
    }


def test_equality_of_variables_does_not_block_an_existential_constraint():
    """``(y == z)`` is the query ``headOf(x, y), Unit(y)``: Juan heads a
    Unit although no tuple says so."""
    nl = _dean_dept_unit()
    nl.add_tuple_set([('Juan',)], name='Dean')
    nl.add_tuple_set([('Ana', 'Physics')], name='headOf')
    nl.add_tuple_set([('Physics',)], name='Dept')
    res = nl.execute_datalog_program(
        "ans(x) :- headOf(x, y), Unit(z), (y == z)"
    )
    assert set(res) == {('Ana',), ('Juan',)}


def test_probabilistic_query_on_the_value_an_existential_introduces():
    """A PROB query is rewritten with the constraints as the deterministic
    stratum is: the Dean Juan heads a Unit although no tuple says so."""
    nl = _dean_dept_unit()
    nl.add_tuple_set([('Juan',)], name='Dean')
    nl.add_probabilistic_facts_from_tuples([(0.2, 'Juan')], name='sel')
    assert _probabilities(
        nl, "ans(x, PROB(x)) :- headOf(x, y), Unit(y), sel(x)"
    ) == {('Juan',): 0.2}


def test_probabilistic_query_disjunction_of_rewritings():
    """The rewritings ``Dean(x)`` and ``headOf(x, y), Dept(y)`` overlap:
    the probability of Ana, in both, is that of ``sel``."""
    nl = _dean_dept_unit()
    nl.add_tuple_set([('Ana',)], name='Dean')
    nl.add_tuple_set([('Ana', 'Physics'), ('Bob', 'Physics')], name='headOf')
    nl.add_tuple_set([('Physics',)], name='Dept')
    nl.add_probabilistic_facts_from_tuples(
        [(0.7, 'Ana'), (0.4, 'Bob')], name='sel'
    )
    assert _probabilities(
        nl, "ans(x, PROB(x)) :- headOf(x, y), Unit(y), sel(x)"
    ) == {('Ana',): 0.7, ('Bob',): 0.4}


@pytest.mark.parametrize("program", [
    "0.5::p(1)\n(p(x)) -: c(x)",
    "(p(x)) -: c(x)\n0.5::p(1)",
    "0.5 ^ p(1)\n0.5 ^ p(2)\n(p(x)) -: c(x)",
    "p(x) :: 0.5 :- d(x)\n(p(x)) -: has(x, z)",
    "(h(x)) -: c(x)\nh(x) :- d(x), p(x)\n0.5::p(1)",
    "0.5::p(1)\n(d(x)) -: p(x)",
    "0.5::p(1)\n(d(x), ~p(x)) -: c(x)",
    "0.5::p(1)\n(d2(x, y), exists(z; d2(y, z), p(z))) -: c(x)",
])
@pytest.mark.parametrize("query", [
    "ans(x, PROB) :- c(x)", "ans(x) :- d(x)",
    "h2(x) :- c(x)\nans[a](x) :- d(x)\nans[b](x) :- h2(x)",
])
def test_a_constraint_with_a_probabilistic_predicate(program, query):
    """No query is answered."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_tuple_set([(1, 2), (2, 1)], name="d2")
    nl.execute_datalog_program(program)
    with pytest.raises(UnsupportedProgramError, match="only have determin"):
        nl.execute_datalog_program(query)
    with pytest.raises(UnsupportedProgramError, match="only have determin"):
        nl.solve_all()


@pytest.mark.parametrize("program, expected", [
    ("(d(x)) -: c(x)\nans(x, PROB) :- pn(x), c(x)", {(1, .5), (2, .4)}),
    ("(d(x)) -: c(x)\nc(x) :- e(x)\nans(x, PROB) :- c(x), pn(x)",
     {(1, .5), (2, .4)}),
    # the result of a probabilistic query is certain
    ("w(x, PROB) :- pn(x)\nr(x) :- w(x, v), (v > 0.45)\n(r(x)) -: c(x)\n"
     "ans(x) :- c(x)", {(1,)}),
    ("(d(x), PROB[pn(x)] = v, (v > 0.45)) -: c(x)\nans(x) :- c(x)", {(1,)}),
    # a variable, not the predicate
    ("(d(pn)) -: c(pn)\nans(x, PROB) :- pn(x), c(x)", {(1, .5), (2, .4)}),
])
def test_a_constraint_beside_probabilistic_predicates(program, expected):
    answer = pdl_with_facts().execute_datalog_program(program)
    assert set(answer) == expected


def test_a_constraint_with_a_probabilistic_predicate_in_python():
    nl = pdl_with_facts()
    with nl.scope as e:
        nl.add_constraint(e.pn[e.x], e.c[e.x])
        with pytest.raises(UnsupportedProgramError, match="probabilistic: pn"):
            nl.query((e.x,), e.d[e.x])
    with nl.environment as e:
        assert nl.query((e.x,), e.d[e.x])


def test_an_ontology_after_a_probabilistic_query_on_its_predicate():
    """The result of ``PROB`` is certain."""
    nl = pdl_with_facts()
    nl.execute_datalog_program("value(x, PROB) :- pn(x)")
    nl.load_ontology(io.StringIO("""
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :score a owl:DatatypeProperty ; rdfs:subPropertyOf :value .
    """), format="turtle")
    answer = nl.execute_datalog_program("ans(x, v) :- value(x, v)")
    assert set(answer) == {(1, .5), (2, .4)}
    nl.add_tuple_set([(3, 1.)], name="score")
    answer = nl.execute_datalog_program("ans(x, v) :- value(x, v)")
    assert set(answer) == {(1, .5), (2, .4), (3, 1.)}


def test_a_probabilistic_rule_for_the_types_of_an_ontology():
    """The instances of its classes are read from ``rdf:type``."""
    nl = pdl_with_facts()
    nl.load_ontology(io.StringIO("""
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :B a owl:Class ; rdfs:subClassOf :C .
    :b a :B .
    """), format="turtle", individuals=True, names="prefixed",
        prefixes={"ex": "http://ex.org/"})
    nl.execute_datalog_program("rdf:type(x, <http://ex.org/B>) :- pn(x)")
    with pytest.raises(UnsupportedProgramError, match="only have determin"):
        nl.execute_datalog_program("ans(x) :- ex:C(x)")


@pytest.mark.parametrize("name", ["Dean", "headOf", "Dept", "Unit"])
def test_an_ontology_with_a_probabilistic_predicate(name):
    nl = _dean_dept_unit()
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "a", "b") if name == "headOf" else (.5, "a")], name=name
    )
    with pytest.raises(UnsupportedProgramError, match=f"listic: {name}"):
        nl.execute_datalog_program("ans(x, PROB) :- Unit(x)")


def test_negated_class_without_values_in_probabilistic_query():
    """``~Unit(x)`` holds when ``Unit`` has no values, as without the
    ontology."""
    nl = _dean_dept_unit()
    nl.add_tuple_set([('Ana',), ('Juan',), ('Zed',)], name='Person')
    nl.add_probabilistic_facts_from_tuples([(0.7, 'Juan')], name='sel')
    assert _probabilities(
        nl, "ans(x, PROB(x)) :- sel(x), ~Unit(x)"
    ) == {('Juan',): 0.7}
    assert set(nl.execute_datalog_program(
        "ans(count(x)) :- Person(x), ~Unit(x)"
    )) == {(3,)}


def test_probabilistic_query_through_a_rule_reading_an_ontology_class():
    """A rule over probabilistic facts and ``Unit``, which the ontology
    derives, is typed probabilistic and solved by the PROB query."""
    nl = _dean_dept_unit()
    nl.add_tuple_set([('Juan',)], name='Dean')
    nl.add_probabilistic_facts_from_tuples([(0.7, 'Juan')], name='sel')
    nl.execute_datalog_program("q(x) :- headOf(x, y), Unit(y), sel(x)")
    assert _probabilities(nl, "ans(x, PROB(x)) :- q(x)") == {('Juan',): 0.7}
    with pytest.raises(UnsupportedQueryError, match="q is probabilistic"):
        nl.execute_datalog_program("ans(x) :- q(x)")


def test_conditional_probabilistic_query_on_an_ontology_class():
    """The probability of ``Unit(y), Open(y)`` given ``Funded(y)`` is that
    of ``Open(y)``, not that of the conjunction."""
    nl = _dean_dept_unit()
    nl.add_tuple_set([('Physics',), ('Maths',)], name='Dept')
    nl.add_probabilistic_facts_from_tuples(
        [(0.3, 'Physics'), (0.6, 'Maths'), (0.6, 'Lab')], name='Open'
    )
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, 'Physics'), (0.25, 'Maths'), (0.5, 'Lab')], name='Funded'
    )
    assert _probabilities(
        nl, "ans(y, PROB(y)) :- (Unit(y) & Open(y)) // Funded(y)"
    ) == {('Maths',): 0.6, ('Physics',): 0.3}


def test_probabilistic_query_on_a_transitive_property():
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :partOf a owl:TransitiveProperty .
    """), format="turtle")
    nl.add_tuple_set([('a', 'b'), ('b', 'c')], name='partOf')
    nl.add_probabilistic_facts_from_tuples([(0.5, 'c')], name='sel')
    assert _probabilities(
        nl, "ans(x, y, PROB(x, y)) :- partOf(x, y), sel(y)"
    ) == {('b', 'c'): 0.5, ('a', 'c'): 0.5}


def test_negation_and_solve_all_over_chased_constraints():
    """Negation is closed world over the derived facts, a negated atom
    does not stop the rewriting, and the predicates the chase adds stay
    out of the solution."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(DEAN_DEPT_UNIT), format="turtle")
    nl.add_tuple_set([('Juan',)], name='Dean')
    nl.add_tuple_set([('Ana', 'Physics')], name='headOf')
    nl.add_tuple_set([('Physics',)], name='Dept')
    nl.add_tuple_set([('Physics',), ('Bio',), ('Juan',)], name='thing')
    res = nl.execute_datalog_program("ans(y) :- thing(y), ~Unit(y)")
    assert set(res) == {('Bio',), ('Juan',)}
    res = nl.execute_datalog_program("ans(x) :- headOf(x, y), ~thing(x)")
    assert set(res) == {('Ana',)}
    nl.execute_datalog_program(
        "leads(x) :- headOf(x, y), Unit(y)\n"
        "c(count(x)) :- headOf(x, y)"
    )
    solution = nl.solve_all()
    assert not any(name.startswith('fresh') for name in solution)
    assert set(solution['leads']) == {('Ana',), ('Juan',)}
    assert set(solution['c']) == {(2,)}


@pytest.mark.parametrize("program, solved", [
    ("(d(x)) -: c(x)\nk(x) :- c(x)", {"c": {(1,), (2,)}, "k": {(1,), (2,)}}),
    ("(d(x)) -: has(x, 'a')\nk(x) :- has(x, y)",
     {"has": {(1, 'a'), (2, 'a')}, "k": {(1,), (2,)}}),
])
def test_solve_all_gives_the_predicates_of_the_constraints(program, solved):
    """A predicate that only constraints define is solved when a rule
    reads it."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.execute_datalog_program(program)
    solution = nl.solve_all()
    assert {k: set(solution[k]) for k in solved} == solved


def test_intersection_class_holds_on_named_values():
    """``Chair ⊑ Person ⊓ ∃headOf.Department`` gives ``Chair ⊑ Person``,
    which the chase applies before ``Person ⊑ Agent``."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :Chair a owl:Class ; rdfs:subClassOf [ a owl:Class ; owl:intersectionOf (
        :Person
        [ a owl:Restriction ; owl:onProperty :headOf ;
          owl:someValuesFrom :Department ]
    ) ] .
    :Person a owl:Class ; rdfs:subClassOf :Agent .
    """), format="turtle")
    nl.add_tuple_set([('Miguel',)], name='Chair')
    assert set(nl.execute_datalog_program("ans(x) :- Agent(x)")) == {
        ('Miguel',)
    }
    assert set(nl.execute_datalog_program(
        "ans(x) :- headOf(x, y), Department(y)"
    )) == {('Miguel',)}


def test_a_union_in_a_filler_entails_neither_of_its_classes():
    """``A ⊑ ∃p.(B ⊔ C)`` entails that ``A`` has a ``p``, but neither that
    its value is a ``B`` nor a ``C``; the same for ``H ⊑ ∀q.(B ⊔ C)``."""
    nl = NeurolangPDL()
    with pytest.warns(UserWarning, match="the filler"):
        nl.load_ontology(io.StringIO("""
        @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix : <http://ex.org/> .
        :A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
            owl:onProperty :p ; owl:someValuesFrom
            [ owl:unionOf ( :B :C ) ] ] .
        :H a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
            owl:onProperty :q ; owl:allValuesFrom
            [ owl:unionOf ( :B :C ) ] ] .
        :B a owl:Class . :C a owl:Class .
        """), format="turtle")
    nl.add_tuple_set([('a',)], name='A')
    nl.add_tuple_set([('z',)], name='B')
    nl.add_tuple_set([('z',)], name='C')
    nl.add_tuple_set([('h',)], name='H')
    nl.add_tuple_set([('h', 'v')], name='q')

    def answers(query):
        return set(nl.execute_datalog_program(query))

    assert answers("ans(x) :- p(x, y)") == {('a',)}
    assert answers("ans(x) :- p(x, y), B(y)") == set()
    assert answers("ans(x) :- p(x, y), C(y)") == set()
    assert answers("ans(v) :- q(x, v), B(v)") == set()


EQUIVALENT_PARENT = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
:Parent a owl:Class ; owl:equivalentClass [ a owl:Class ;
    owl:intersectionOf ( :Adult [ a owl:Restriction ;
        owl:onProperty :hasChild ; owl:someValuesFrom :Child ] ) ] .
:Adult a owl:Class . :Child a owl:Class .
"""


def test_equivalent_class_of_an_eli_expression_is_entailed_both_ways():
    """``Parent ≡ Adult ⊓ ∃hasChild.Child``: an Adult with a Child is a
    Parent, a Parent an Adult with a Child."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(EQUIVALENT_PARENT), format="turtle")
    nl.add_tuple_set([('ann',), ('bob',), ('cy',)], name='Adult')
    nl.add_tuple_set([('dan',)], name='Child')
    nl.add_tuple_set([('ann', 'dan'), ('bob', 'cy')], name='hasChild')
    nl.add_tuple_set([('dora',)], name='Parent')
    assert _answers(nl, "ans(x) :- Parent(x)") == {('ann',), ('dora',)}
    assert _answers(nl, "ans(x) :- hasChild(x, y), Child(y)") == {
        ('ann',), ('dora',)
    }


@pytest.mark.xfail(
    strict=True,
    reason="a rule of three atoms from an unnamed value to a named one is "
    "outside the completeness fragment of doc/ontologies.rst",
)
def test_an_eli_rule_on_the_value_an_existential_introduces_is_not_found():
    """``Dean ⊑ Adult ⊓ ∃hasChild.Child`` makes a Dean a Parent through an
    unnamed child: a rule of three atoms from an unnamed value to a named
    one, outside the completeness fragment of doc/ontologies.rst."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(EQUIVALENT_PARENT + """
    :Dean a owl:Class ; rdfs:subClassOf :Adult , [ a owl:Restriction ;
        owl:onProperty :hasChild ; owl:someValuesFrom :Child ] .
    """), format="turtle")
    nl.add_tuple_set([('juan',)], name='Dean')
    assert _answers(nl, "ans(x) :- Adult(x)") == {('juan',)}
    assert _answers(nl, "ans(x) :- hasChild(x, y), Child(y)") == {('juan',)}
    assert _answers(nl, "ans(x) :- Parent(x)") == {('juan',)}


def test_a_class_expression_on_the_left_of_a_subclass_axiom_is_entailed():
    """``∃S.T ⊑ U``: an element with an S-successor in T is a U."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    [ a owl:Restriction ; owl:onProperty :S ; owl:someValuesFrom :T ]
        rdfs:subClassOf :U .
    """), format="turtle")
    nl.add_tuple_set([('a1', 'b0')], name='S')
    nl.add_tuple_set([('b0',)], name='T')
    nl.add_tuple_set([('a0',)], name='U')
    assert _answers(nl, "ans(x) :- U(x)") == {('a0',), ('a1',)}


@pytest.mark.xfail(
    strict=True,
    reason="a rule of two atoms from an unnamed value to a named one is "
    "outside the completeness fragment of doc/ontologies.rst",
)
def test_a_class_expression_rule_on_the_value_an_existential_introduces():
    """``A ⊑ ∃S.T`` and ``∃S.T ⊑ U`` make an A a U through the unnamed
    value of S."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :A rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :S ;
        owl:someValuesFrom :T ] .
    [ a owl:Restriction ; owl:onProperty :S ; owl:someValuesFrom :T ]
        rdfs:subClassOf :U .
    """), format="turtle")
    nl.add_tuple_set([('a',)], name='A')
    assert _answers(nl, "ans(x) :- U(x)") == {('a',)}


@pytest.mark.xfail(
    strict=True,
    reason="a constraint that is only chased, as C ⊑ ∀p.C, is not applied "
    "to unnamed values: outside the completeness fragment of "
    "doc/ontologies.rst",
)
def test_an_only_chased_rule_is_not_applied_to_unnamed_values():
    """``C ⊑ ∀p.C`` and ``A ⊑ ∃p.B``: an A with a C is a p-successor in
    B and C, through an unnamed value the chase does not see."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :C rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :p ;
        owl:allValuesFrom :C ] .
    :A rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :p ;
        owl:someValuesFrom :B ] .
    """), format="turtle")
    nl.add_tuple_set([('a',)], name='A')
    nl.add_tuple_set([('a',)], name='C')
    assert _answers(nl, "ans(x) :- p(x, y), B(y), C(y)") == {('a',)}


def test_a_recursive_class_expression_rule_is_only_chased():
    """``∃S.U ⊑ U`` has a rewriting that never ends: it is applied on the
    named values only."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    [ a owl:Restriction ; owl:onProperty :S ; owl:someValuesFrom :U ]
        rdfs:subClassOf :U .
    """), format="turtle")
    nl.add_tuple_set([('a', 'b'), ('b', 'c')], name='S')
    nl.add_tuple_set([('c',)], name='U')
    assert _answers(nl, "ans(x) :- S(x, y), U(y)") == {('a',), ('b',)}


def test_a_contained_rewriting_is_not_kept_so_an_equivalent_class_ends():
    """``A ≡ B ⊓ ∃p.C`` rewrites ``B`` to ``A`` to ``B, p, C`` to ...;
    each is contained in a rewriting found, so the rewriting ends
    without being cut."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :A a owl:Class ; owl:equivalentClass [ owl:intersectionOf ( :B
        [ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :C ]
    ) ] .
    """), format="turtle")
    nl.add_tuple_set([('a', 'b'), ('a', 'd')], name='r')
    nl.add_tuple_set([('b',), ('d',)], name='B')
    nl.add_tuple_set([('b', 'c')], name='p')
    nl.add_tuple_set([('c',)], name='C')
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _answers(nl, "ans(x) :- r(x, y), B(y)") == {('a',)}


def test_intersection_on_the_right_of_a_subclass_axiom_is_entailed():
    """Three members, the restrictions first and last."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :A a owl:Class ; rdfs:subClassOf [ owl:intersectionOf (
        [ a owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :B ]
        :C :D
        [ a owl:Restriction ; owl:onProperty :q ; owl:someValuesFrom :E ]
    ) ] .
    """), format="turtle")
    nl.add_tuple_set([('a',)], name='A')
    assert _answers(nl, "ans(x) :- C(x), D(x)") == {('a',)}
    assert _answers(nl, "ans(x) :- p(x, y), B(y)") == {('a',)}
    assert _answers(nl, "ans(x) :- q(x, y), E(y)") == {('a',)}
    assert _answers(nl, "ans(x) :- p(x, y), E(y)") == set()
    assert _answers(nl, "ans(x) :- p(x, y), q(x, y)") == set()


def test_property_chain_is_entailed_on_individuals():
    """``hasParent ∘ hasBrother ⊑ hasUncle``."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :hasUncle a owl:ObjectProperty ;
        owl:propertyChainAxiom ( :hasParent :hasBrother ) .
    """), format="turtle")
    nl.add_tuple_set(
        [('ann', 'bob'), ('bob', 'cy'), ('dan', 'ann')], name='hasParent'
    )
    nl.add_tuple_set([('bob', 'ed'), ('cy', 'flo')], name='hasBrother')
    assert _answers(nl, "ans(x, y) :- hasUncle(x, y)") == {
        ('ann', 'ed'), ('bob', 'flo')
    }
    assert _answers(nl, "ans(x) :- hasUncle(x, y), hasBrother(y, z)") == set()


def test_query_over_a_high_class_instance_ends():
    """A chain of 60 classes, each ``Ci ⊑ ∀p.Ci+1``, with an instance of
    the top: the full rules go to the chase, so the rewriting of ``p(x, y)``
    does not descend the hierarchy."""
    n = 60
    ttl = "".join(
        f":C{i} a owl:Class ; rdfs:subClassOf :C{i + 1} , [ a owl:Restriction"
        f" ; owl:onProperty :p ; owl:allValuesFrom :C{i + 1} ] , [ a "
        f"owl:Restriction ; owl:onProperty :p ; owl:someValuesFrom :C{i} ] .\n"
        for i in range(n)
    )
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix : <http://ex.org/> .\n" + ttl
    ), format="turtle")
    nl.add_tuple_set([('a',)], name='C0')
    assert set(nl.execute_datalog_program("ans(x) :- p(x, y)")) == {('a',)}
    assert set(nl.execute_datalog_program(f"ans(x) :- C{n}(x)")) == {('a',)}


def _random_horn_ontology(rng, n_classes=4, props=("p", "r")):
    """Axioms ``(kind, C, p, D)``: ``sub`` C ⊑ D, ``some`` C ⊑ ∃p.D,
    ``all`` C ⊑ ∀p.D, ``and`` C ⊑ B ⊓ ∃r.D with B as ``p``. The rules
    without existentials go from a class to one of higher index, so are
    not recursive: with recursive ones, Xrewrite need not end."""
    classes = [f"C{i}" for i in range(n_classes)]
    axioms = set()
    for _ in range(rng.randint(2, 6)):
        kind = rng.choice(("sub", "some", "all", "and"))
        c, d = sorted(rng.sample(classes, 2))
        if kind == "some":
            c, d = rng.choice(classes), rng.choice(classes)
        p = rng.choice(props)
        if kind == "and":
            c, p = sorted(rng.sample(classes, 2))
        axioms.add((kind, c, None if kind == "sub" else p, d))
    return classes, sorted(axioms, key=str)


PROPERTY_TURTLE = {
    "subp": ":{p} rdfs:subPropertyOf :{d} .",
    "eqp": ":{p} owl:equivalentProperty :{d} .",
    "inv": ":{p} owl:inverseOf :{d} .",
    "dom": ":{p} rdfs:domain :{d} .",
    "rng": ":{p} rdfs:range :{d} .",
    "sym": ":{p} a owl:SymmetricProperty .",
    "trans": ":{p} a owl:TransitiveProperty .",
}


def _random_property_axioms(rng, classes, props=("p", "r"), kinds=None):
    """1 to 3 property axioms ``(kind, None, p, d)``, ``d`` a property or,
    for ``dom`` and ``rng``, a class."""
    axioms = set()
    for _ in range(rng.randint(1, 3)):
        kind = rng.choice(kinds or sorted(PROPERTY_TURTLE))
        p, q = rng.sample(props, 2)
        d = rng.choice(classes) if kind in ("dom", "rng") else q
        axioms.add((kind, None, p, None if kind in ("sym", "trans") else d))
    return axioms


def _signature(axioms):
    """The predicates of the ``axioms``, some with no entailed tuple."""
    return {q for _, c, p, d in axioms for q in (c, p, d) if q} | {
        "r" for k, *_ in axioms if k == "and"
    }


def _property_consequences(kind, p, d, facts):
    """The facts a property axiom derives from the binary ``facts``."""
    pairs = {f[1:] for f in facts if f[0] == p and len(f) == 3}
    if kind == "subp":
        return {(d, s, o) for s, o in pairs}
    if kind == "eqp":
        return {(d, s, o) for s, o in pairs} | {
            (p,) + f[1:] for f in facts if f[0] == d and len(f) == 3
        }
    if kind == "inv":
        return {(d, o, s) for s, o in pairs} | {
            (p, f[2], f[1]) for f in facts if f[0] == d and len(f) == 3
        }
    if kind == "dom":
        return {(d, s) for s, _ in pairs}
    if kind == "rng":
        return {(d, o) for _, o in pairs}
    if kind == "sym":
        return {(p, o, s) for s, o in pairs}
    return {(p, s, u) for s, o in pairs for o2, u in pairs if o == o2}


def _turtle(axioms):
    lines = [
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
        "@prefix : <http://ex.org/> .",
    ]
    for kind, c, p, d in axioms:
        if kind in PROPERTY_TURTLE:
            lines.append(PROPERTY_TURTLE[kind].format(p=p, d=d))
            continue
        if kind == "sub":
            sup = f":{d}"
        elif kind == "and":
            sup = (
                f"[ a owl:Class ; owl:intersectionOf ( :{p} [ a "
                f"owl:Restriction ; owl:onProperty :r ; owl:someValuesFrom "
                f":{d} ] ) ]"
            )
        else:
            values = "someValuesFrom" if kind == "some" else "allValuesFrom"
            sup = (
                f"[ a owl:Restriction ; owl:onProperty :{p} ; "
                f"owl:{values} :{d} ]"
            )
        lines.append(f":{c} a owl:Class ; rdfs:subClassOf {sup} .")
    return "\n".join(lines)


def _certain_answers(axioms, facts, head, body, depth=6):
    """Chase ``facts`` with labelled nulls up to ``depth``
    nulls deep, match ``body`` and keep the answers without nulls."""
    facts = set(facts)
    depths = {}
    while True:
        new = set()
        for kind, c, p, d in axioms:
            if kind in PROPERTY_TURTLE:
                new |= _property_consequences(kind, p, d, facts)
            for f in facts:
                if f[0] != c:
                    continue
                t = f[1]
                if kind == "sub":
                    new.add((d, t))
                elif kind == "all":
                    new |= {(d, g[2]) for g in facts if g[:2] == (p, t)}
                elif kind == "has":
                    new.add((p, t, d))
                elif depths.get(t, 0) < depth:
                    if kind == "and":
                        new.add((p, t))
                    null = ("null", kind, c, p, d, t)
                    depths[null] = depths.get(t, 0) + 1
                    prop = "r" if kind == "and" else p
                    new |= {(prop, t, null), (d, null)}
        if new <= facts:
            break
        facts |= new

    def match(atoms, sub):
        if not atoms:
            yield sub
            return
        functor, *args = atoms[0]
        for f in facts:
            if f[0] != functor or len(f) != len(atoms[0]):
                continue
            s = dict(sub)
            if all(s.setdefault(a, v) == v for a, v in zip(args, f[1:])):
                yield from match(atoms[1:], s)

    return {
        tuple(s[v] for v in head) for s in match(body, {})
        if not any(isinstance(s[v], tuple) for v in head)
    }


def test_certain_answers_on_random_horn_ontologies():
    """NeuroLang's answers are the certain answers, computed by a chase
    with labelled nulls, on random ontologies, data and queries."""
    import random

    rng = random.Random(0)
    constants = ("a", "b", "c")
    for _ in range(40):
        classes, axioms = _random_horn_ontology(rng)
        facts = {(rng.choice(classes), rng.choice(constants))
                 for _ in range(rng.randint(1, 3))}
        facts |= {(rng.choice(("p", "r")),) + tuple(rng.sample(constants, 2))
                  for _ in range(rng.randint(0, 3))}
        predicates = {f[0] for f in facts} | _signature(axioms)
        nl = NeurolangPDL()
        nl.load_ontology(io.StringIO(_turtle(axioms)), format="turtle")
        for name in {f[0] for f in facts}:
            nl.add_tuple_set(
                [f[1:] for f in facts if f[0] == name], name=name
            )
        for _ in range(3):
            body = []
            for _ in range(rng.randint(1, 3)):
                name = rng.choice(sorted(predicates))
                arity = 2 if name in ("p", "r") else 1
                body.append((name,) + tuple(rng.choices("xyz", k=arity)))
            variables = sorted({v for atom in body for v in atom[1:]})
            head = rng.sample(variables, rng.randint(1, len(variables)))
            program = "ans({}) :- {}".format(", ".join(head), ", ".join(
                f"{a[0]}({', '.join(a[1:])})" for a in body
            ))
            expected = _certain_answers(axioms, facts, head, body)
            res = set(nl.execute_datalog_program(program))
            assert res == expected, (axioms, facts, program)


def test_certain_answers_with_property_axioms():
    """As above, with 1 to 3 property axioms: the answers are the certain
    ones, and only sound with a transitive property."""
    import random

    rng = random.Random(1)
    constants = ("a", "b", "c")
    for case in range(24):
        classes, axioms = _random_horn_ontology(rng)
        axioms = sorted(
            set(axioms) | _random_property_axioms(rng, classes), key=str
        )
        facts = {(rng.choice(classes), rng.choice(constants))
                 for _ in range(rng.randint(1, 3))}
        facts |= {(rng.choice(("p", "r")),) + tuple(rng.sample(constants, 2))
                  for _ in range(rng.randint(0, 3))}
        predicates = {f[0] for f in facts} | _signature(axioms)
        nl = NeurolangPDL()
        nl.load_ontology(io.StringIO(_turtle(axioms)), format="turtle")
        for name in {f[0] for f in facts}:
            nl.add_tuple_set(
                [f[1:] for f in facts if f[0] == name], name=name
            )
        for _ in range(2):
            body = []
            for _ in range(rng.randint(1, 2)):
                name = rng.choice(sorted(predicates))
                arity = 2 if name in ("p", "r") else 1
                body.append((name,) + tuple(rng.choices("xyz", k=arity)))
            variables = sorted({v for atom in body for v in atom[1:]})
            head = rng.sample(variables, rng.randint(1, len(variables)))
            program = "ans({}) :- {}".format(", ".join(head), ", ".join(
                f"{a[0]}({', '.join(a[1:])})" for a in body
            ))
            expected = _certain_answers(axioms, facts, head, body, depth=4)
            res = {tuple(r) for r in nl.execute_datalog_program(program)}
            if any(a[0] == "trans" for a in axioms):
                assert res <= expected, (axioms, facts, program)
            else:
                assert res == expected, (axioms, facts, program)


def test_has_value_binds_the_variable_in_all_the_query():
    """Rewriting ``p(x, w)`` with ``C0(x) → p(x, 'v')`` binds ``w`` to
    ``'v'`` in all of the query, so ``C0(w)`` is ``C0('v')``, false."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO("""
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :C0 a owl:Class ; rdfs:subClassOf [
        a owl:Restriction ; owl:onProperty :p ; owl:hasValue :v
    ] .
    """), format="turtle")
    nl.add_tuple_set([('a',)], name='C0')
    assert set(nl.execute_datalog_program("ans(x, w) :- p(x, w)")) == {
        ('a', 'v')
    }
    assert not set(nl.execute_datalog_program(
        "ans(x) :- p(x, w), C0(w)"
    ))


def _deans(axioms):
    """(I) with the property ``axioms``, Juan a Dean, Ana head of Physics
    and Physics head of Lab."""
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(DEAN_DEPT_UNIT + axioms), format="turtle"
    )
    nl.add_tuple_set([('Juan',)], name='Dean')
    nl.add_tuple_set([('Ana', 'Physics'), ('Physics', 'Lab')], name='headOf')
    return nl


def _answers(nl, query):
    return {tuple(row) for row in nl.execute_datalog_program(query)}


def test_predicate_only_in_constraint_bodies_answers_empty():
    """``Dean`` and ``leads`` are in the signature but nothing entails a
    tuple of theirs: their certain answers are empty. ``headOf``, derived
    from ``leads``, has its answers once ``leads`` has facts."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(
        DEAN_DEPT_UNIT + ":leads rdfs:subPropertyOf :headOf ."
    ), format="turtle")
    nl.add_tuple_set([('Ana', 'Physics')], name='headOf')
    assert _answers(nl, "ans(x) :- Dean(x)") == set()
    assert _answers(nl, "ans(x, y) :- leads(x, y), headOf(x, y)") == set()
    assert _answers(nl, "ans(x) :- headOf(x, y)") == {('Ana',)}
    nl.execute_datalog_program("lead(x) :- leads(x, y)")
    assert 'lead' not in nl.solve_all()
    nl.add_tuple_set([('Eva', 'Lab')], name='leads')
    nl.add_tuple_set([('Juan',)], name='Dean')
    assert _answers(nl, "ans(x) :- leads(x, y)") == {('Eva',)}
    assert _answers(nl, "ans(x) :- headOf(x, y)") == {
        ('Ana',), ('Eva',), ('Juan',)
    }


def test_sub_property_and_range_on_the_value_an_existential_introduces():
    nl = _deans(":headOf rdfs:subPropertyOf :worksFor .\n"
                ":worksFor rdfs:range :Org .")
    assert _answers(nl, "ans(x) :- worksFor(x, y), Org(y)") == {
        ('Ana',), ('Juan',), ('Physics',)
    }
    assert _answers(nl, "ans(y) :- Org(y)") == {('Physics',), ('Lab',)}
    assert _answers(nl, "ans(x, y) :- worksFor(x, y)") == {
        ('Ana', 'Physics'), ('Physics', 'Lab')
    }


def test_domain_holds_of_a_named_value_through_an_unnamed_one():
    """``headOf(x, y) → Manager(x)`` derives ``Manager('Juan')`` from the
    unnamed department Juan heads."""
    nl = _deans(":headOf rdfs:domain :Manager .")
    assert _answers(nl, "ans(x) :- Manager(x)") == {
        ('Ana',), ('Juan',), ('Physics',)
    }


def test_domain_fact_through_an_unnamed_value_is_chased():
    """The rewritings of ``headOf(x, y) → Manager(x)`` are chased, so the
    full constraints apply to ``Manager('Juan')``: ``Manager ⊑ Person``,
    and ``Manager ⊑ ∃runs.Team`` with ``runs``'s domain ``Lead``. Eva, a
    Manager by a fact, keeps it."""
    nl = _deans(
        ":headOf rdfs:domain :Manager .\n"
        ":Manager a owl:Class ; rdfs:subClassOf :Person , [ a "
        "owl:Restriction ; owl:onProperty :runs ; owl:someValuesFrom :Team"
        " ] .\n:runs rdfs:domain :Lead ."
    )
    nl.add_tuple_set([('Eva',)], name='Manager')
    named = {('Ana',), ('Juan',), ('Physics',), ('Eva',)}
    assert _answers(nl, "ans(x) :- Manager(x)") == named
    assert _answers(nl, "ans(x) :- Person(x)") == named
    assert _answers(nl, "ans(x) :- Lead(x)") == named


def test_a_rewriting_into_its_own_head_is_left_out():
    """``∃y a(y) ∧ ∃x s(x)``, as ``r(w, v)`` needs, is rewritten into
    itself and ``s(x)``: without facts of ``r`` and ``a``, it was a
    recursion without a first case."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,)], name='s')
    assert _answers(nl, """
        (r(x, y)) -: a(y)
        (a(y), s(x)) -: r(w, v)
        ans(x) :- a(x)
    """) == set()


def test_all_values_through_an_inverse_is_not_found():
    """``Dept ⊑ ∀headedBy.Boss`` with ``headedBy`` the inverse of
    ``headOf`` makes Juan a Boss through his unnamed department: a rule of
    two atoms from an unnamed value to a named one, outside the
    completeness fragment of doc/ontologies.rst."""
    nl = _deans(
        ":headedBy owl:inverseOf :headOf .\n:Dept rdfs:subClassOf [ a "
        "owl:Restriction ; owl:onProperty :headedBy ; owl:allValuesFrom "
        ":Boss ] ."
    )
    assert _answers(nl, "ans(x) :- Boss(x)") == set()


def test_inverse_and_symmetric_properties_on_an_unnamed_value():
    nl = _deans(":headedBy owl:inverseOf :headOf ; rdfs:range :Boss .")
    assert _answers(nl, "ans(x) :- headedBy(y, x)") == {
        ('Ana',), ('Juan',), ('Physics',)
    }
    assert _answers(nl, "ans(x) :- Boss(x)") == {
        ('Ana',), ('Juan',), ('Physics',)
    }
    assert _answers(nl, "ans(x, y) :- headedBy(x, y)") == {
        ('Physics', 'Ana'), ('Lab', 'Physics')
    }
    nl = _deans(":headOf a owl:SymmetricProperty ; rdfs:range :R .")
    assert _answers(nl, "ans(x) :- headOf(y, x)") == {
        ('Ana',), ('Juan',), ('Physics',), ('Lab',)
    }
    assert _answers(nl, "ans(x) :- R(x)") == {
        ('Ana',), ('Juan',), ('Physics',), ('Lab',)
    }
    nl = _deans(":headOf owl:equivalentProperty :leads .")
    assert _answers(nl, "ans(x) :- leads(x, y)") == {
        ('Ana',), ('Juan',), ('Physics',)
    }


def test_dead_rewritings_with_property_axioms_keep_a_shared_unnamed_value():
    """A shared variable reaches the existential position of an atom through
    an inverse, a sub-property or a range, so the rewritings that join on
    the unnamed value are not dropped as dead."""
    nl = _deans(":headedBy owl:inverseOf :headOf .\n"
                ":headOf rdfs:subPropertyOf :worksFor .\n"
                ":worksFor rdfs:range :Org .")
    assert _answers(nl, "ans(x) :- headedBy(y, x), Org(y)") == {
        ('Ana',), ('Juan',), ('Physics',)
    }
    assert _answers(nl, "ans(x) :- worksFor(x, y), headedBy(y, z)") == {
        ('Ana',), ('Juan',), ('Physics',)
    }


def test_transitive_property_is_chased():
    """Transitivity is a Datalog rule of the chase, never a rewriting
    step, which would not end. It is not applied through unnamed values:
    with symmetry, ``headOf('Juan', 'Juan')`` holds through Juan's unnamed
    department, and is not found."""
    nl = _deans(":headOf a owl:TransitiveProperty .")
    assert _answers(nl, "ans(x, y) :- headOf(x, y)") == {
        ('Ana', 'Physics'), ('Physics', 'Lab'), ('Ana', 'Lab')
    }
    assert _answers(nl, "ans(x) :- headOf(x, y)") == {
        ('Ana',), ('Juan',), ('Physics',)
    }
    nl = _deans(":headOf a owl:TransitiveProperty, owl:SymmetricProperty .")
    assert _answers(nl, "ans(x) :- headOf(x, x)") == {
        ('Ana',), ('Physics',), ('Lab',)
    }


CONTRAST_MEASURES = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix c: <http://www.cognitiveatlas.org/ontology/cogat.owl#> .
c:K a owl:Class ; rdfs:subClassOf [
    a owl:Restriction ; owl:onProperty c:measures ; owl:someValuesFrom c:WM
] .
c:WM a owl:Class ; rdfs:subClassOf c:CC .
c:CC a owl:Class .
"""


def _contrast_measures():
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(CONTRAST_MEASURES), format="turtle", individuals=True,
        names="prefixed",
    )
    nl.add_tuple_set([("s1",)], name="two_back")
    return nl


@pytest.mark.parametrize(
    "program, expected",
    [
        ("(d(x)) -: has(x, z)\n(has(x, z)) -: g(x)\nans(x) :- g(x)",
         {(1,), (2,), (3,)}),
        ("(d(x)) -: has(x, z)\n(has(x, z), d(x)) -: g(x)\nans(x) :- g(x)",
         {(1,), (2,), (3,)}),
        ("(d(x)) -: has(x, z)\n"
         "(has(x, z), (x > 1)) -: g(x, z)\n"
         "ans(x) :- g(x, z)",
         {(2,), (3,)}),
        ("(d(x)) -: has(x, z)\n(has(x, z), (x > 1)) -: g(x)\nans(x) :- g(x)",
         {(2,), (3,)}),
        ("(d(x)) -: has(x, z)\n"
         "(has(x, z), (z > 1)) -: g(x, z)\n"
         "ans(x) :- g(x, z)",
         set()),
        ("(d2(x, z), (z > 1)) -: g(x, z)\nans(x, z) :- g(x, z)",
         {(1, 2), (2, 3)}),
        ("(d(x)) -: has(x, z)\n"
         "(has(x, z), ~e(x), (x > 1)) -: g(x, z)\n"
         "ans(x) :- g(x, z)",
         {(2,), (3,)}),
        ("(d(x)) -: has(x, z)\n"
         "(has(x, z), (e(x) | (x > 2))) -: g(x, z)\n"
         "ans(x) :- g(x, z)",
         {(3,)}),
        ("(d(x) | e(x)) -: c(x)\nans(x) :- c(x)",
         {(1,), (2,), (3,), (5,)}),
        ("(~e(x), d(x)) -: c(x)\nans(x) :- c(x)",
         {(1,), (2,), (3,)}),
        ("(exists(y; d2(x, y))) -: c(x)\nans(x) :- c(x)",
         {(1,), (2,)}),
        ("(d2(x, y)) -: q(x, y)\n"
         "(q(x, y), q(y, z)) -: q(x, z)\n"
         "ans(x, y) :- q(x, y)",
         {(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)}),
        ("(d(x)) -: has(x, z)\n"
         "(has(x, z)) -: has2(z, x)\n"
         "(has2(z, x)) -: g(x)\n"
         "ans(x) :- g(x)",
         {(1,), (2,), (3,)}),
        ("(d2(x, y)) -: has(y, w)\nans(y) :- d(y), has(y, u)",
         {(1,), (2,), (3,)}),
        ("(d2(x, y)) -: has(y, w)\n(has(x, y)) -: g(x)\nans(x) :- g(x)",
         {(1,), (2,), (3,)}),
        ("(d(x)) -: has(x, z)\n"
         "(has(x, y), has(y, z)) -: has(x, z)\n"
         "ans(x) :- has(x, z)",
         {(1,), (2,), (3,)}),
        ("(e(z)) -: r(z, z)\n"
         "(r(x, z)) -: has(z, z)\n"
         "(has(x, y)) -: r(x, y)\n"
         "ans(y, z) :- r(z, y)",
         {(5, 5)}),
        ("(d(x)) -: has(x, z)\n"
         "(has(x, z), (x > 1)) -: g(x)\n"
         "ans(x, PROB) :- g(x), pn(x)",
         {(2, 0.4)}),
        ("(d(x)) -: t(x, z, z)\nans(x) :- t(x, y, y)",
         {(1,), (2,), (3,)}),
        ("(d(x)) -: t(z, x, z)\nans(x) :- t(y, x, y)",
         {(1,), (2,), (3,)}),
        ("(d(x)) -: t(x, z, z)\nans(x, v) :- t(x, y, y), t(v, y, y)",
         {(1, 1), (2, 2), (3, 3)}),
        ("(d(x)) -: t(x, z, z)\nans(x) :- t(x, y, u), t(x, u, y)",
         {(1,), (2,), (3,)}),
        ("(d(x)) -: t(x, z, z)\n(t(x, y, y)) -: c(x)\nans(x) :- c(x)",
         {(1,), (2,), (3,)}),
        ("(d(x)) -: t(x, z, z)\n"
         "(t(x, y, w)) -: k(x, y)\n(t(x, y, w)) -: l(x, w)\n"
         "ans(x) :- k(x, y), l(x, y)",
         {(1,), (2,), (3,)}),
        ("(d(x)) -: t(x, z, z)\nans(count(x)) :- t(x, y, y)", {(3,)}),
    ],
)
def test_a_constraint_after_a_constraint(program, expected):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(5,)], name="e")
    nl.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    nl.add_probabilistic_facts_from_tuples([(0.5, 1), (0.4, 2)], name="pn")
    assert set(nl.execute_datalog_program(program)) == expected


@pytest.mark.parametrize(
    "program",
    [
        "(d(x)) -: t(x, y, z)\nans(x) :- t(x, y, y)",
        "(d(x)) -: t(x, z, z)\nans(x) :- t(x, y, y), d(y)",
        "(d(x)) -: t(x, z, z)\nans(x, y) :- t(x, y, y)",
        "(d(x)) -: t(x, z, z)\nans(x) :- t(x, 1, 1)",
        "(d(x)) -: t(x, z, z)\nans(x) :- t(x, y, w), (y != w)",
        "(d(x)) -: t(x, z, 1)\nans(x) :- t(x, y, y)",
    ],
)
def test_no_row_of_a_repeated_unnamed_value(program):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    assert set(nl.execute_datalog_program(program)) == set()


@pytest.mark.parametrize(
    "rule, query, expected",
    [
        ("q((1, x)) :- r(z, y), d(x)", "ans(t) :- q(t)",
         {((1, 1),), ((1, 2),), ((1, 3),)}),
        ("q((1, x)) :- r(x, y)", "ans(t) :- q(t)",
         {((1, 1),), ((1, 2),), ((1, 3),)}),
        ("q((1, x), (x, 2)) :- r(x, y), d(x)", "ans(t, u) :- q(t, u)",
         {((1, 1), (1, 2)), ((1, 2), (2, 2)), ((1, 3), (3, 2))}),
        ("q((1, (x, 2))) :- r(z, y), d(x)", "ans(t) :- q(t)",
         {((1, (1, 2)),), ((1, (2, 2)),), ((1, (3, 2)),)}),
        ("q((1, x), count(z)) :- r(z, y), d(x)", "ans(t, c) :- q(t, c)",
         {((1, 1), 3), ((1, 2), 3), ((1, 3), 3)}),
        ("q((1, x)) :- r(z, y), d(x)", "ans(x) :- q((1, x))",
         {(1,), (2,), (3,)}),
        ("q((x, y)) :- r(x, y), d(x)", "ans(t) :- q(t)", set()),
    ],
)
def test_a_tuple_in_the_head_of_a_rule_over_a_constraint(
    rule, query, expected
):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    program = f"(d(x)) -: r(x, w)\n{rule}\n{query}"
    assert set(nl.execute_datalog_program(program)) == expected


@pytest.mark.parametrize("query, expected", [
    ("ans(x) :- r(x, y), r(v, 8)", {(1,), (2,), (3,), (7,), (9,)}),
    ("ans(x) :- r(x, y), r(v, w), d(w)", {(1,), (2,), (3,), (7,), (9,)}),
    ("ans(x) :- r(x, y), r(x, 8)", {(9,)}),
])
def test_each_atom_of_a_predicate_is_rewritten(query, expected):
    """``r(v, 8)`` needs a named value: ``(d(x)) -: r(x, z)`` does not
    rewrite it, and rewrites ``r(x, y)``."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(9, 8), (7, 1)], name="r")
    assert _answers(nl, "(d(x)) -: r(x, z)\n" + query) == expected


def test_a_variable_of_the_query_named_as_a_renamed_one():
    """The step on the second atom renames ``x`` to ``x2``."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,)], name="d")
    nl.add_tuple_set([(5, 5)], name="r")
    nl.add_tuple_set([(5,)], name="e")
    assert set(nl.execute_datalog_program(
        "(d(x)) -: r(x, z)\nans(u, v, x2) :- r(u, y), r(v, w), e(x2)"
    )) == {(u, v, 5) for u in (1, 2, 5) for v in (1, 2, 5)}


def test_a_variable_of_a_constraint_named_as_a_renamed_one():
    """The first step renames ``x`` to ``x1``, a variable of the constraint."""
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 2), (3, 4)], name="t")
    assert set(nl.execute_datalog_program(
        "(t(x, x1)) -: g(x, x1, z)\nans(u, v) :- g(u, v, y)"
    )) == {(1, 2), (3, 4)}


def test_constraints_apply_to_the_instances_a_rule_derives():
    """``c:K(s) :- two_back(s)`` makes ``s1`` a ``c:K``, which measures
    some ``c:WM``, a ``c:CC``: the rule is solved with the query, in the
    same program or an earlier one."""
    queries = {
        "ans(s) :- c:measures(s, c)": {("s1",)},
        "ans(s) :- c:measures(s, c), c:CC(c)": {("s1",)},
        "ans(s, c) :- c:measures(s, c), c:CC(c)": set(),
    }
    nl = _contrast_measures()
    for query, expected in queries.items():
        with nl.scope:
            assert set(nl.execute_datalog_program(
                "c:K(s) :- two_back(s)\n" + query
            )) == expected, query
    nl = _contrast_measures()
    nl.execute_datalog_program("mid(s) :- two_back(s)\nc:K(s) :- mid(s)")
    for query, expected in queries.items():
        assert set(nl.execute_datalog_program(query)) == expected, query
    assert nl.execute_datalog_program("ans() :- c:measures('s1', c)")
    assert not nl.execute_datalog_program("ans() :- c:measures('s2', c)")


def test_full_constraints_apply_to_the_instances_a_rule_derives():
    nl = _contrast_measures()
    nl.add_tuple_set([("w",)], name="f")
    assert set(nl.execute_datalog_program(
        "c:WM(x) :- f(x)\nans(x) :- c:CC(x)"
    )) == {("w",)}


def test_a_class_named_by_its_iri():
    """Without a prefix for their namespace, the classes and properties
    are named by their IRI, written ``<iri>`` as the functor of an atom;
    ``prefixes`` names them with a prefix."""
    cogat = "http://www.cognitiveatlas.org/ontology/cogat.owl#"
    ttl = re.sub(
        r"\bc:(\w+)", f"<{cogat}\\1>",
        CONTRAST_MEASURES.replace(f"@prefix c: <{cogat}> .", ""),
    )
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(ttl), format="turtle", individuals=True,
        names="prefixed",
    )
    nl.add_tuple_set([("s1",)], name="two_back")
    assert set(nl.execute_datalog_program(
        f"<{cogat}K>(s) :- two_back(s)\n"
        f"ans(s) :- <{cogat}measures>(s, c), <{cogat}CC>(c)"
    )) == {("s1",)}
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(ttl), format="turtle", individuals=True,
        names="prefixed", prefixes={"cogat": cogat},
    )
    nl.add_tuple_set([("s1",)], name="two_back")
    assert set(nl.execute_datalog_program(
        "cogat:K(s) :- two_back(s)\n"
        "ans(s) :- cogat:measures(s, c), cogat:CC(c)"
    )) == {("s1",)}


CONTRAST_OF_A_TASK = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix c: <http://www.cognitiveatlas.org/ontology/cogat.owl#> .
c:Cond a owl:Class ; rdfs:subClassOf [
    a owl:Restriction ; owl:onProperty c:part_of ; owl:someValuesFrom c:T
] .
c:T a owl:Class ; rdfs:subClassOf [
    a owl:Restriction ; owl:onProperty c:has_contrast ;
    owl:someValuesFrom c:K
] .
c:K a owl:Class ; rdfs:subClassOf [
    a owl:Restriction ; owl:onProperty c:measures ; owl:someValuesFrom c:WM
] .
c:WM a owl:Class ; rdfs:subClassOf c:CC .
c:CC a owl:Class .
"""


def test_a_chain_of_existentials_to_what_a_task_measures():
    """The Cognitive Atlas's condition, part of a task, which has a
    contrast that measures a concept: the condition itself measures
    nothing (an N-back condition is not its contrast)."""
    for program in ("", "c:Cond(s) :- d(s)\n"):
        nl = NeurolangPDL()
        nl.load_ontology(
            io.StringIO(CONTRAST_OF_A_TASK), format="turtle",
            individuals=True, names="prefixed",
        )
        nl.add_tuple_set([("s1",)], name="d" if program else "c:Cond")
        assert set(nl.execute_datalog_program(
            program + "ans(s) :- c:part_of(s, t), c:has_contrast(t, k), "
            "c:measures(k, c), c:CC(c)"
        )) == {("s1",)}
        assert not set(nl.execute_datalog_program(
            program + "ans(s) :- c:measures(s, c)"
        ))


DEANS_WITH_LABELS = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
:Dean a owl:Class ; rdfs:label "dean" ; rdfs:subClassOf :Professor , [
    a owl:Restriction ; owl:onProperty :headOf ; owl:someValuesFrom :Unit ] .
:Professor a owl:Class ; rdfs:label "professor" .
:Unit a owl:Class ; rdfs:label "unit" .
:Juan a :Dean .
"""
TYPED_BY_LABEL = "rdf:type(p, c) :- staff(p, n), rdfs:label(c, n)\n"


def _labelled_deans(more=""):
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(DEANS_WITH_LABELS + more), format="turtle",
        individuals=True, names="prefixed", prefixes={"ex": "http://ex.org/"},
    )
    nl.add_tuple_set([("Ana", "dean"), ("Luis", "professor")], name="staff")
    return nl


def _rows(nl, program):
    with nl.scope:
        return set(nl.execute_datalog_program(program))


def test_rdf_type_rules_make_instances_of_the_classes():
    """``rdf:type(x, C)`` makes ``x`` an instance of ``C``, as RDF says,
    for the types a rule states as for those of the file: the subclass
    and the existential axioms apply to both."""
    nl = _labelled_deans()
    juan = "http://ex.org/Juan"
    assert _rows(nl, "ans(x) :- ex:Dean(x)") == {(juan,)}
    assert _rows(nl, TYPED_BY_LABEL + "ans(x) :- ex:Dean(x)") == {
        (juan,), ("Ana",)}
    assert _rows(nl, TYPED_BY_LABEL + "ans(x) :- ex:Professor(x)") == {
        (juan,), ("Ana",), ("Luis",)}
    assert _rows(
        nl, TYPED_BY_LABEL + "ans(x) :- exists(y; ex:headOf(x, y))"
    ) == {(juan,), ("Ana",)}
    # the program's rules are those of its query: the file's types stay
    assert _rows(nl, "ans(x) :- ex:Dean(x)") == {(juan,)}


def test_rdf_type_in_a_question_names_the_class_by_its_label():
    """``rdf:type(y, k)``, ``k`` fixed by its label, applies to the unnamed
    unit a dean heads; a label of no class gives no answer."""
    nl = _labelled_deans()
    heads = "ans(x) :- exists(y, k; ex:headOf(x, y), rdf:type(y, k), "
    assert _rows(nl, TYPED_BY_LABEL + heads + "rdfs:label(k, 'unit'))") == {
        ("http://ex.org/Juan",), ("Ana",)}
    assert _rows(nl, heads + "rdfs:label(k, 'nothing'))") == set()


def test_the_classes_of_two_labels_in_one_exists():
    nl = _labelled_deans("""
        :Dean rdfs:label "person" . :Professor rdfs:label "person" .""")
    assert _rows(nl, TYPED_BY_LABEL + (
        "ans(x) :- exists(n; staff(x, n), rdf:type(x, k), rdf:type(x, l)), "
        "rdfs:label(k, 'person'), rdfs:label(l, 'professor')"
    )) == {("Ana",), ("Luis",)}


@pytest.mark.parametrize("body, head, expected", [
    ("rdfs:label(k, 'professor'), rdfs:label(k, l)", "x, l", "professor"),
    ("rdfs:label(k, l), rdfs:label(k, 'professor')", "x, l", "professor"),
    ("rdfs:label(k, 'professor'), ~rdfs:label(k, 'unit'), rdfs:label(k, l)",
     "x, l", "professor"),
    ("rdfs:label(k, 'professor'), rdfs:subClassOf(j, k)", "x, j",
     "http://ex.org/Dean"),
    # no atom names the class: each one stated, and those above it
    ("rdfs:label(k, l)", "x, l", None),
])
def test_the_label_of_a_class_beside_its_type(body, head, expected):
    """Another atom with the class, as its label, does not lose the
    instances of the subclasses of the class a label names."""
    nl = _labelled_deans()
    rows = _rows(nl, TYPED_BY_LABEL + f"ans({head}) :- rdf:type(x, k), {body}")
    juan = "http://ex.org/Juan"
    if expected is None:
        expected = {("Ana", "dean"), ("Luis", "professor"), (juan, "dean"),
                    ("Ana", "professor"), (juan, "professor")}
    else:
        expected = {(x, expected) for x in ("Ana", "Luis", juan)}
    assert rows == expected


@pytest.mark.parametrize("negation", ["closed", "open"])
@pytest.mark.parametrize("facts, expected", [
    ("", set()), ("ex:Course('Logic')\n", {("Logic", "course")}),
])
def test_the_type_of_a_class_without_axioms(facts, expected, negation):
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(DEANS_WITH_LABELS.split(":Dean a")[0]
                    + ':Course a owl:Class ; rdfs:label "course" .'),
        format="turtle", individuals=True, names="prefixed",
        prefixes={"ex": "http://ex.org/"}, negation=negation,
    )
    query = "rdf:type(x, k), rdfs:label(k, 'course')"
    assert _rows(
        nl, f"{facts}ans(x, l) :- {query}, rdfs:label(k, l)"
    ) == expected
    assert _rows(nl, f"{facts}ans(x) :- {query}") == {(x,) for x, _ in expected}


@pytest.mark.parametrize("before, program", [
    ("r(x) :- rdf:type(x, k), rdfs:label(k, 'unit')", "ex:Unit('MIND')"),
    ("", "ex:Unit(x) :- rdf:type(x, k), rdfs:label(k, 'dean')\n"
         "r(x) :- rdf:type(x, k), rdfs:label(k, 'unit')"),
])
def test_the_type_of_a_class_defined_after_it_is_read(before, program):
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(DEANS_WITH_LABELS.replace("owl:someValuesFrom :Unit",
                                              "owl:someValuesFrom :Dean")),
        format="turtle", individuals=True, names="prefixed",
        prefixes={"ex": "http://ex.org/"},
    )
    if before:
        nl.execute_datalog_program(before)
    assert _rows(nl, f"{program}\nans(x) :- r(x)") == {
        ("MIND" if before else "http://ex.org/Juan",)
    }


@pytest.mark.parametrize("body, expected", [
    ("rdf:type(y, k)", {"Ana", "Luis", "http://ex.org/Juan"}),
    ("staff(y, n), ~rdf:type(y, k)", set()),
])
def test_two_types_of_one_class_have_the_same_instances(body, expected):
    rows = _rows(_labelled_deans(), TYPED_BY_LABEL + (
        "ans(y) :- rdf:type(x, k), rdfs:label(k, 'professor'), " + body
    ))
    assert rows == {(y,) for y in expected}


@pytest.mark.parametrize("body, expected", [
    ("exists(y, k; ex:headOf(x, y), rdf:type(y, k), rdfs:label(k, 'unit'))",
     2),
    ("rdf:type(x, k), rdfs:label(k, 'professor'), exists(n; staff(x, n))", 2),
    # a rule for each class that `k` names
    ("rdf:type(x, k), (rdfs:label(k, 'dean') | rdfs:label(k, 'unit'))", 2),
])
def test_rdf_type_beside_an_exists_in_an_aggregate(body, expected):
    """The class is found also in the rule that projects the ``exists``."""
    for program in (
        f"ans(count(x)) :- {body}", f"r(count(x)) :- {body}\nans(n) :- r(n)"
    ):
        assert _rows(_labelled_deans(), TYPED_BY_LABEL + program) == {
            (expected,)
        }


def test_an_aggregate_of_probabilities_beside_rdf_type():
    nl = _labelled_deans()
    nl.add_probabilistic_facts_from_tuples([(.5, "Ana")], name="funded")
    assert _rows(nl, TYPED_BY_LABEL + (
        "ans(sum(p)) :- PROB[funded(x)] = p, rdf:type(x, k), "
        "rdfs:label(k, 'professor')"
    )) == {(.5,)}


@pytest.mark.parametrize("program, expected", [
    ("ans(sum(m)) :- EXPECT[1; fund(x)] = m, rdf:type(x, k), "
     "rdfs:label(k, 'professor'), exists(n; staff(x, n))", {(.5,)}),
    ("ans(x, m) :- EXPECT[1; fund(x)] = m, rdf:type(x, k), "
     "rdfs:label(k, 'professor')",
     {("http://ex.org/Juan", .4), ("Ana", .5)}),
])
def test_an_expectation_beside_rdf_type(program, expected):
    nl = _labelled_deans()
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "Ana"), (.4, "http://ex.org/Juan")], name="fund"
    )
    assert _rows(nl, TYPED_BY_LABEL + program) == expected


COURSE = ':Course a owl:Class ; rdfs:label "course" .'
JUAN = "http://ex.org/Juan"


@pytest.mark.parametrize("name, body, expected", [
    ("Course", "ex:Course(x)", set()),
    ("Dean", "rdf:type(x, k), rdfs:label(k, 'dean')", {(JUAN,), ("Ana",)}),
])
def test_named_queries_read_the_instances_of_the_classes(
    name, body, expected
):
    answers = _labelled_deans(COURSE).execute_datalog_program(
        TYPED_BY_LABEL + f"ans[Professor](x) :- ex:Professor(x)\n"
        f"ans[{name}](x) :- {body}"
    )
    assert {k: set(v) for k, v in answers.items()} == {
        "Professor": {(JUAN,), ("Ana",), ("Luis",)}, name: expected
    }


@pytest.mark.parametrize("body, expected", [
    ("ex:Professor(x)", {(JUAN,), ("Ana",), ("Luis",)}),
    ("staff(x, n), ~ex:Dean(x)", {("Luis",)}),
    ("staff(x, n), ~ex:Course(x)", {("Ana",), ("Luis",)}),
])
def test_solve_all_has_the_instances_that_a_rule_reads(body, expected):
    nl = _labelled_deans(COURSE)
    nl.execute_datalog_program(TYPED_BY_LABEL + f"r(x) :- {body}")
    assert set(nl.solve_all()["r"]) == expected


def test_solve_all_has_no_class_that_no_rule_reads():
    nl = _labelled_deans()
    nl.execute_datalog_program(TYPED_BY_LABEL + "r(x) :- ex:Dean(x)")
    solution = nl.solve_all()
    assert "ex:Dean" in solution and "ex:Professor" not in solution


@pytest.mark.parametrize("name, expected", [
    ("Course", set()), ("Dean", {("Ana", .5)}),
])
def test_a_class_is_given(name, expected):
    nl = _labelled_deans(COURSE)
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "Ana"), (.4, "Luis")], name="fund"
    )
    assert _rows(
        nl, TYPED_BY_LABEL + f"ans(x, PROB) :- fund(x) // ex:{name}(x)"
    ) == expected


PROFESSOR = "rdf:type(x, k), rdfs:label(k, 'professor')"
DEAN = "rdf:type(x, k), rdfs:label(k, 'dean')"
PEOPLE = {(JUAN,), ("Ana",), ("Luis",)}


@pytest.mark.parametrize("body, expected", [
    ("rdf:type(x, <http://ex.org/Professor>)", PEOPLE),
    ("rdf:type(x, 'http://ex.org/Professor')", PEOPLE),
    (f"staff(x, n), rdf:type({JUAN!r}, <http://ex.org/Professor>)",
     {("Ana",), ("Luis",)}),
    (f"{DEAN}, rdf:type(x, j), rdfs:label(j, 'professor')",
     {(JUAN,), ("Ana",)}),
    ("rdf:type(x, k), (rdfs:label(k, 'course') | rdfs:label(k, 'professor'))",
     PEOPLE),
    (f"{PROFESSOR}, (rdfs:label(k, n) | staff(x, n))", PEOPLE),
    (f"(({PROFESSOR}) | staff(x, 'dean'))", PEOPLE),
    ("(rdf:type(x, k) | staff(x, k)), rdfs:label(k, 'professor')", PEOPLE),
    # a comparison gives the label, and nothing more
    ("rdf:type(x, k), rdfs:label(k, l), (l == 'professor')", PEOPLE),
    ("exists(l; rdfs:label(k, l), rdf:type(x, k), ('professor' == l))",
     PEOPLE),
    ("rdf:type(x, k), rdfs:label(k, l), (l == 'course')", set()),
    ("rdf:type(x, k), rdfs:label(k, l), (l == 'course' | l == 'professor')",
     PEOPLE),
    ("rdf:type(x, k), rdfs:label(k, l), (l == n), staff(x, n)",
     {("Ana",), ("Luis",)}),
    ("exists(l, k; rdf:type(x, k), rdfs:label(k, l), "
     "(l == 'professor'), (l == 'dean'))", set()),
    ("exists(k; rdf:type(x, k), rdfs:label(k, l)), (l == 'professor')",
     PEOPLE),
    ("rdf:type(x, k), (k == <http://ex.org/Professor>), (x == 'Ana')",
     {("Ana",)}),
    ("rdf:type(x, k), rdfs:label(k, 'course')", set()),
    ("rdf:type(x, k), rdfs:label(k, 'nothing')", set()),
    (f"staff(x, n), ~exists(k; {PROFESSOR})", set()),
    (f"staff(x, n), ~exists(k; {DEAN})", {("Luis",)}),
    ("staff(x, n), ~exists(k; rdf:type(x, k), "
     "(rdfs:label(k, 'professor') | rdfs:label(k, 'course')))", set()),
    ("staff(x, n), ~rdf:type(x, <http://ex.org/Professor>)", set()),
    # the k of the exists is another one
    (f"{PROFESSOR}, ~exists(k; {DEAN})", {("Luis",)}),
    ("rdfs:label(k, 'dean'), exists(k; rdf:type(x, k)), staff(x, n)",
     {("Ana",), ("Luis",)}),
    (f"(staff(x, 'dean') | staff(x, 'professor')), ~exists(k; {DEAN})",
     {("Luis",)}),
    # only staff(x, n), beside the cases of k, binds x in each of them
    ("staff(x, n), (~rdf:type(x, k) | staff(x, 'unit')), "
     "(rdfs:label(k, 'dean') | rdfs:label(k, 'professor'))", {("Luis",)}),
    ("staff(x, n), rdf:type(x, k), rdf:type(x, (k, 1))", set()),
    ("AGGREGATE[](rdf:type(y, k), rdfs:label(k, 'professor') @ count(y)) = x",
     {(3,)}),
    # no atom names j: the types stated
    (f"{PROFESSOR}, rdf:type(x, j), rdfs:label(j, n), staff(x, n)",
     {("Ana",), ("Luis",)}),
])
def test_the_class_that_rdf_type_names_in_a_body(body, expected):
    nl = _labelled_deans(COURSE)
    for program in (f"ans(x) :- {body}", f"r(x) :- {body}\nans(x) :- r(x)"):
        assert _rows(nl, TYPED_BY_LABEL + program) == expected


@pytest.mark.parametrize("rules", [
    "sel(k) :- rdfs:label(k, 'professor'), r(y)",
    "sel(k) :- rdfs:label(k, 'dean')\n"
    "sel(k) :- rdfs:label(k, 'professor'), r(y)",
])
def test_a_class_that_its_own_members_name_is_refused(rules):
    """Its name is not known before them."""
    with pytest.raises(SymbolNotFoundError, match="r$"):
        _rows(_labelled_deans(), f"{TYPED_BY_LABEL}{rules}\n"
              "r(x) :- rdf:type(x, k), sel(k)\nans(x) :- r(x)")


def test_the_class_that_rdf_type_names_in_a_module(tmp_path):
    (tmp_path / "module.dl").write_text(
        "r(x) :- rdf:type(x, k), sel(k)\nsel(k) :- rdfs:label(k, 'professor')"
    )
    nl = _labelled_deans()
    nl.execute_datalog_program(TYPED_BY_LABEL)
    nl.import_datalog_module(tmp_path / "module.dl")
    assert _rows(nl, "ans(x) :- r(x)") == PEOPLE
    (tmp_path / "own.dl").write_text(
        "sel(k) :- rdfs:label(k, 'dean')\n"
        "sel(k) :- rdfs:label(k, 'professor'), s(y)\n"
        "s(x) :- rdf:type(x, k), sel(k)"
    )
    with pytest.raises(NeuroLangException, match="not found s$"):
        nl.import_datalog_module(tmp_path / "own.dl")


@pytest.mark.parametrize("program, expected", [
    ("ans(x) :- rdf:type(x, k)", PEOPLE),
    (f"ans(x) :- exists(k; {DEAN})", {(JUAN,), ("Ana",)}),
    (f"ans(x) :- staff(x, n), ~exists(k; {DEAN})", {("Luis",)}),
    ("ans(x) :- staff(x, n), exists(k; rdf:type(x, k))",
     {("Ana",), ("Luis",)}),
    ("ans(count(k)) :- rdf:type(x, k), staff(x, n)", {(2,)}),
    ("ans(k, count(x)) :- rdf:type(x, k)", {("http://ex.org/Professor", 3)}),
    ("(rdf:type(x, k)) -: leads(x, k)\nans(x) :- leads(x, y)", PEOPLE),
    ("r(x) :- rdf:type(x, k)\nans(count(x)) :- r(x)", {(3,)}),
    ("ans((x, count(k))) :- rdf:type(x, k), staff(x, n)",
     {(("Ana", 2),), (("Luis", 1),)}),
    ("ans(x, total(k)) :- rdf:type(x, k), staff(x, n)",
     {("Ana", 2), ("Luis", 1)}),
    ("ans(shout(k), count(x)) :- rdf:type(x, k)",
     {("http://ex.org/Professor!", 3)}),
])
def test_the_class_that_rdf_type_names_by_a_constant(program, expected):
    """It is no constant in an exists nor in a count of its name."""
    def shout(text: str) -> str:
        return f"{text}!"

    nl = _labelled_deans()
    nl.add_symbol(len, name="total")
    nl.add_symbol(shout, name="shout")
    assert _rows(
        nl,
        f"k := <http://ex.org/Professor>\n{TYPED_BY_LABEL}{program}"
    ) == expected


FUNDED = {(JUAN, .4), ("Ana", .5), ("Luis", .2)}
SURE = {(JUAN, 1.), ("Ana", 1.), ("Luis", 1.)}


@pytest.mark.parametrize("program, expected", [
    (f"ans(x, w) :- PROB[fund(x), {PROFESSOR}] = w", FUNDED),
    (f"ans(x, w) :- PROB[fund(x) // {PROFESSOR}] = w", FUNDED),
    (f"ans(x, w) :- PROB[{PROFESSOR} // fund(x)] = w", SURE),
    (f"ans(x, w) :- {PROFESSOR}, PROB[fund(x)] = w", FUNDED),
    (f"ans(x, w) :- MARG[fund(x) // {PROFESSOR}] = w", FUNDED),
    (f"ans(w) :- PROB[exists(x, k; fund(x), {PROFESSOR})] = w", {(.76,)}),
    (f"ans(w) :- EXPECT[COUNT(x; fund(x), {PROFESSOR})] = w", {(1.1,)}),
    (f"ans(x, PROB) :- fund(x) // ({PROFESSOR})", FUNDED),
    (f"ans(x, PROB) :- fund(x), (ex:Unit(x) | ({PROFESSOR}))", FUNDED),
    (f"ans(x, PROB) :- ({PROFESSOR}) // fund(x)", SURE),
    (f"f(x) :: 1. :- {PROFESSOR}\nans(x, PROB) :- f(x)", SURE),
    (f"f(x) :: w :- {PROFESSOR}, (w == 1.)\nans(x, PROB) :- f(x)", SURE),
    ("c(<http://ex.org/Dean>)\nc(<http://ex.org/Professor>)\n"
     "f(x) :: w :- rdf:type(x, k), c(k), (w == 1.)\nans(x, PROB) :- f(x)",
     SURE),
    ("k := <http://ex.org/Professor>\nans(x, k, PROB) :- fund(x) // "
     "rdf:type(x, k)", {(x, "http://ex.org/Professor", w) for x, w in FUNDED}),
    # PROB(k, x) is no aggregate of k
    ("k := <http://ex.org/Professor>\nans(k, x, PROB) :- fund(x), "
     "rdf:type(x, k)", {("http://ex.org/Professor", x, w) for x, w in FUNDED}),
])
def test_the_class_that_rdf_type_names_in_a_probability(program, expected):
    nl = _labelled_deans()
    nl.add_probabilistic_facts_from_tuples(
        [(p, x) for x, p in FUNDED], name="fund"
    )
    assert {
        (*x, round(w, 6)) for *x, w in _rows(nl, TYPED_BY_LABEL + program)
    } == expected


def test_the_class_that_rdf_type_names_beside_a_probabilistic_atom():
    nl = _labelled_deans()
    nl.add_probabilistic_facts_from_tuples([(.5, "a")], name="guess")
    with pytest.raises(UnsupportedQueryError):
        nl.execute_datalog_program(
            f"{TYPED_BY_LABEL}ans(x) :- {PROFESSOR}, ~guess(k)"
        )


@pytest.mark.parametrize("guess", ["guess(k, v), (v == 'a')", "guess(k, 'a')"])
def test_the_class_that_its_label_names_beside_a_probabilistic_atom(guess):
    nl = _labelled_deans()
    nl.add_probabilistic_facts_from_tuples(
        [(.5, "http://ex.org/Professor", "a")], name="guess"
    )
    assert _rows(nl, TYPED_BY_LABEL + (
        f"ans(x, PROB) :- {PROFESSOR}, {guess}"
    )) == {(x, .5) for x, in PEOPLE}


def test_the_class_that_rdf_type_names_in_a_constraint():
    assert _rows(
        _labelled_deans(), TYPED_BY_LABEL + f"({PROFESSOR}) -: leads(x)\n"
        "ans(x) :- leads(x)"
    ) == PEOPLE


@pytest.mark.parametrize("label, expected", [
    ("professor", PEOPLE), ("course", set()), ("person", PEOPLE),
])
def test_a_class_named_by_its_label_in_python(label, expected):
    nl = _labelled_deans(COURSE + """
        :Dean rdfs:label "person" . :Professor rdfs:label "person" .""")
    nl.execute_datalog_program(TYPED_BY_LABEL)
    nl.add_tuple_set([("Ana", 1)], name="funds")
    with nl.environment as e:
        body = e["rdf:type"](e.x, e.k) & e["rdfs:label"](e.k, label)
        rules = len(nl.current_program)
        assert set(nl.query((e.x,), body)) == expected
        assert len(nl.current_program) == rules
        e.r[e.x] = body
        assert set(nl.query((e.x,), e.r(e.x))) == expected
        nl.add_constraint(body, e.leads(e.x))
        assert set(nl.query((e.x,), e.leads(e.x))) == expected
        # the variables of a disjunct alone are not of the query
        for body in (body | e.funds(e.x, e.y), e.funds(e.x, e.y) | body):
            assert set(nl.query((e.x,), body)) == expected | {("Ana",)}


def test_a_class_named_by_a_comparison_in_python():
    nl = _labelled_deans()
    nl.execute_datalog_program(TYPED_BY_LABEL)
    with nl.environment as e:
        body = e["rdf:type"](e.x, e.k) & e["rdfs:label"](e.k, e.l) & (
            e.l == "professor"
        )
        assert set(nl.query((e.x,), body)) == PEOPLE
        assert set(nl.query(e.out(e.x), body).value) == PEOPLE


def test_a_class_read_by_its_type_has_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _rows(_labelled_deans(), f"ans(x) :- {DEAN}") == {(JUAN,)}


def test_the_class_that_a_later_rule_of_rdf_type_names():
    assert _rows(
        _labelled_deans(), TYPED_BY_LABEL + "h(x) :- rdf:type(x, k), sel(k)\n"
        f"sel(k) :- {DEAN}\nans(x) :- h(x)"
    ) == {(JUAN,), ("Ana",)}


def test_the_class_that_rdf_type_names_is_counted():
    """It is a value as another, not the text of its IRI."""
    assert _rows(
        _labelled_deans(), TYPED_BY_LABEL
        + "ans(x, count(k)) :- rdf:type(x, k), rdfs:label(k, 'professor')"
    ) == {("http://ex.org/Juan", 1), ("Ana", 1), ("Luis", 1)}


def test_rdf_type_and_a_session_constant_in_an_aggregate():
    nl = _labelled_deans()
    nl.add_tuple_set([("Ana", 3), ("Luis", 4)], name="age")
    nl.add_symbol(2, name="two")
    assert _rows(
        nl, TYPED_BY_LABEL + "r(sum(a * two)) :- rdf:type(x, k), "
        "rdfs:label(k, 'professor'), exists(n; staff(x, n)), age(x, a)\n"
        "ans(n) :- r(n)"
    ) == {(14,)}


def test_rdf_type_and_a_session_constant_in_a_condition():
    nl = _labelled_deans()
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "Ana"), (0.4, "Luis")], name="ill"
    )
    nl.add_tuple_set([(1, "Ana"), (2, "Luis")], name="e")
    nl.add_symbol(1, name="one")
    assert _rows(
        nl, TYPED_BY_LABEL + "h(x, PROB) :- ill(x) // (rdf:type(x, k), "
        "rdfs:label(k, 'professor'), ~exists(y; e(y, x), (y > one)))\n"
        "ans(x) :- h(x, u)"
    ) == {("Ana",)}


def test_rdf_type_from_a_predicate_the_ontology_constrains_is_refused():
    nl = _labelled_deans()
    with pytest.raises(NeuroLangException, match="ontology constrains"):
        _rows(nl, "rdf:type(x, <http://ex.org/Unit>) :- ex:Dean(x)\n"
                  "ans(x) :- ex:Unit(x)")


def test_rdf_type_from_a_class_that_a_later_constraint_derives_is_refused():
    nl = _labelled_deans()
    nl.execute_datalog_program(
        "rdf:type(x, <http://ex.org/Unit>) :- rdf:type(x, <http://ex.org/Dean>)"
    )
    assert _rows(nl, "ans(x) :- ex:Unit(x)") == {(JUAN,)}
    with pytest.raises(NeuroLangException, match="ontology constrains"):
        _rows(nl, "(staff(x, n)) -: ex:Dean(x)\nans(x) :- ex:Unit(x)")


@pytest.mark.parametrize("types", [
    "rdf:type(x, <http://ex.org/Dean>) :- w(x, v)",
    "rdf:type(x, k) :- w(x, v), (k == <http://ex.org/Dean>)",
    "rdf:type(x, k) :- w(x, v), of(v, k)",
])
@pytest.mark.parametrize("query", [
    "ans(x) :- ex:Professor(x)",
    "ans(x) :- rdf:type(x, <http://ex.org/Professor>)",
    "ans(x) :- rdf:type(x, k), rdfs:label(k, 'professor')",
])
def test_a_type_from_the_result_of_a_probability(types, query):
    nl = _labelled_deans()
    nl.add_probabilistic_facts_from_tuples([(.5, "Eva")], name="chosen")
    nl.add_tuple_set([(.5, "http://ex.org/Dean")], name="of")
    people = _rows(nl, query)
    assert _rows(
        nl, f"w(x, PROB) :- chosen(x)\n{types}\n{query}"
    ) == people | {("Eva",)}


@pytest.mark.parametrize("program, more", [
    ("rdf:type(x, <http://ex.org/Dean>) :- staff(x, n), ~ex:Lone(x)",
     {("Ana",), ("Luis",)}),
    ("rdf:type(x, <http://ex.org/Dean>) :- ex:Lone(x)",
     {("http://ex.org/Zoe",)}),
    # another class has a type from a relation that is not there yet
    ("rdf:type(x, <http://ex.org/Lone>) :- later(x)", set()),
])
def test_a_type_beside_a_class_without_axioms(program, more):
    nl = _labelled_deans(":Lone a owl:Class . :Zoe a :Lone .")
    query = "ans(x) :- ex:Professor(x)"
    people = _rows(nl, query)
    assert _rows(nl, f"{program}\n{query}") == people | more


def test_a_type_stated_between_two_queries_is_seen():
    nl = _labelled_deans()
    assert _rows(nl, "ans(x) :- ex:Dean(x)") == {("http://ex.org/Juan",)}
    nl.execute_datalog_program(TYPED_BY_LABEL)
    assert _rows(nl, "ans(x) :- ex:Dean(x)") == {
        ("http://ex.org/Juan",), ("Ana",)}


def test_rdf_type_in_a_rule_of_the_program_names_the_class():
    """A rule of the program, not only the query's, finds the class of
    ``rdf:type(y, k)`` by its label, as a condition of the query does."""
    nl = _labelled_deans()
    assert _rows(nl, TYPED_BY_LABEL + (
        "heads_a_unit(x) :- exists(y, k; ex:headOf(x, y), rdf:type(y, k), "
        "rdfs:label(k, 'unit'))\nans(x) :- heads_a_unit(x)"
    )) == {("http://ex.org/Juan",), ("Ana",)}


def test_a_rule_reading_a_constant_relation_is_rewritten():
    """A rule whose body reads a constant relation of strings goes through
    the rewriting of the ontology's constraints, in a deterministic and in
    a probabilistic query."""
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
        xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <owl:Class rdf:ID="Dean">
            <rdfs:subClassOf rdf:resource="#Person" />
        </owl:Class>
    </rdf:RDF>'''
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(owl))
    nl.add_tuple_set(
        [("ann", "xterm"), ("bob", "yterm"), ("cid", "zterm")], name="label"
    )
    nl.add_tuple_set([("ann",), ("cid",)], name="Person")
    nl.add_tuple_set([("xterm",), ("yterm",)], name="selected")
    terms = Constant[AbstractSet[Tuple[str]]](
        WrappedRelationalAlgebraSet(
            [("xterm",), ("zterm",)] + [(f"term{i}",) for i in range(20)]
        ),
        verify_type=False,
    )
    label, person, r = Symbol("label"), Symbol("Person"), Symbol("r")
    a, t = Symbol("a"), Symbol("t")
    nl.program_ir.walk(Implication(
        r(a, t), Conjunction((label(a, t), person(a), terms(t)))
    ))

    with nl.scope as e:
        e.ans[e.a] = e.r[e.a, e.t]
        res = nl.query((e.a,), e.ans[e.a])
    assert set(res) == {("ann",), ("cid",)}

    with nl.scope as e:
        e.p[e.a, e.PROB[e.a]] = e.r[e.a, e.t] // e.selected[e.t]
        res = nl.query((e.a, e.q), e.p[e.a, e.q])
    assert set(res) == {("ann", 1.0)}


def test_rules_reading_two_constant_relations_are_rewritten_apart():
    """Two rules differing in the middle rows of a constant relation, the
    same in its printed form, are two rewritings: the second query does
    not get the first one's."""
    owl = '''<?xml version="1.0"?>
    <rdf:RDF xmlns="http://www.w3.org/2002/07/owl#"
        xmlns:owl="http://www.w3.org/2002/07/owl#"
        xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <owl:Class rdf:ID="Dean">
            <rdfs:subClassOf rdf:resource="#Person" />
        </owl:Class>
    </rdf:RDF>'''
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(owl))
    nl.add_tuple_set([(f"p{i}", f"t{i}") for i in range(100)], name="label")
    nl.add_tuple_set([(f"p{i}",) for i in range(100)], name="Person")
    label, person, r = Symbol("label"), Symbol("Person"), Symbol("r")
    a, t = Symbol("a"), Symbol("t")
    for left_out in ("p50", "p51"):
        terms = Constant[AbstractSet[Tuple[str]]](
            WrappedRelationalAlgebraSet([
                (f"t{i}",) for i in range(100) if f"p{i}" != left_out
            ]),
            verify_type=False,
        )
        with nl.scope:
            nl.program_ir.walk(Implication(
                r(a, t), Conjunction((label(a, t), person(a), terms(t)))
            ))
            with nl.scope as e:
                e.ans[e.a] = e.r[e.a, e.t]
                res = {x for x, in nl.query((e.a,), e.ans[e.a])}
        assert left_out not in res and len(res) == 99
FIRST_ONTOLOGY = """
@prefix ex: <http://example.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

ex:Employee a owl:Class ; rdfs:label "Employee" .
ex:Manager a owl:Class ; rdfs:label "Manager" ;
    rdfs:subClassOf ex:Employee , [
        a owl:Restriction ; owl:onProperty ex:manages ;
        owl:someValuesFrom ex:Employee ] .
ex:m1 a ex:Manager ; ex:name "Bob" .
"""

SECOND_ONTOLOGY = """
@prefix ex: <http://example.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

ex:Intern a owl:Class ; rdfs:label "Intern" ;
    rdfs:subClassOf ex:Employee , [
        a owl:Restriction ; owl:onProperty ex:mentor ;
        owl:someValuesFrom ex:Manager ] .
ex:i1 a ex:Intern ; ex:name "Ann" .
"""

TWO_ONTOLOGY_QUERIES = {
    "employees": "ans(e) :- Employee(e)",
    "names": "ans(n) :- Employee(e), name(e, n)",
    "managers": "ans(e) :- Manager(e), manages(e, x)",
    "mentored": "ans(e) :- mentor(e, m), manages(m, x)",
}


def _two_ontology_answers(nl, individuals):
    if individuals:
        return {
            key: set(nl.execute_datalog_program(query))
            for key, query in TWO_ONTOLOGY_QUERIES.items()
        }
    # Without individuals, the labels of the classes are those of the
    # connector symbol.
    with nl.scope as e:
        e.labels[e.label] = nl.connector_symbol(e.entity, e.label)
        return {
            "labels": {
                row[0] for row in nl.query((e.label,), e.labels(e.label))
            }
        }


EXPECTED_ANSWERS = {
    True: {
        "employees": {
            ("http://example.org/m1",), ("http://example.org/i1",)
        },
        "names": {("Bob",), ("Ann",)},
        "managers": {("http://example.org/m1",)},
        "mentored": {("http://example.org/i1",)},
    },
    False: {"labels": {"employee", "manager", "intern"}},
}


@pytest.mark.parametrize("individuals", [False, True])
def test_ontologies_loaded_one_after_the_other_add_up(individuals):
    """Each ontology a program loads adds its constraints, facts and
    labels to those of the ontologies it loaded before, as if they had
    been loaded together."""
    together = NeurolangPDL()
    together.load_ontology(
        [io.StringIO(FIRST_ONTOLOGY), io.StringIO(SECOND_ONTOLOGY)],
        format=["turtle", "turtle"], individuals=individuals,
    )
    assert (
        _two_ontology_answers(together, individuals)
        == EXPECTED_ANSWERS[individuals]
    )
    one_after_the_other = NeurolangPDL()
    for ontology in (FIRST_ONTOLOGY, SECOND_ONTOLOGY):
        one_after_the_other.load_ontology(
            io.StringIO(ontology), format="turtle", individuals=individuals
        )
    assert (
        _two_ontology_answers(one_after_the_other, individuals)
        == EXPECTED_ANSWERS[individuals]
    )



@pytest.mark.parametrize("individuals_first", [False, True])
def test_ontologies_of_both_modes_share_a_predicate(individuals_first):
    """The label is a constraint on the instances of the classes of an
    ontology loaded without individuals, and the facts about the classes
    of one loaded with them: loaded in a program in either order, the
    label is a relation of facts, not rules."""
    loads = [(FIRST_ONTOLOGY, False), (SECOND_ONTOLOGY, True)]
    nl = NeurolangPDL()
    for ontology, individuals in loads[::-1 if individuals_first else 1]:
        nl.load_ontology(
            io.StringIO(ontology), format="turtle", individuals=individuals
        )
    assert all(
        isinstance(rules, Union)
        for rules in nl.program_ir.intensional_database().values()
    )
    assert set(nl.execute_datalog_program("ans(n) :- name(e, n)")) == {
        ("Ann",)
    }
    labels = [
        rule for rule in nl.program_ir.constraints().formulas
        if rule.consequent.functor.name.endswith("label")
    ]
    assert labels


def test_a_predicate_constrained_in_an_enclosing_scope_gets_no_facts():
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(FIRST_ONTOLOGY), format="turtle")
    with nl.scope:
        before = nl.ontology_predicates
        with pytest.raises(NeuroLangException, match="loaded before"):
            nl.load_ontology(
                io.StringIO(SECOND_ONTOLOGY), format="turtle",
                individuals=True,
            )
        assert nl.ontology_predicates == before
        assert not {"Intern", "mentor"} & nl.ontology_predicates


@pytest.mark.parametrize("individuals", [False, True])
def test_the_headers_of_the_ontologies_are_facts(individuals):
    """The IRI of each ontology the files declare is a fact of
    owl:Ontology, whether the individuals are loaded or not, and the
    headers of the ontologies loaded one after the other add up."""
    nl = NeurolangPDL()
    for iri, ontology in (
        ("http://example.org/first", FIRST_ONTOLOGY),
        ("http://example.org/second", SECOND_ONTOLOGY),
    ):
        nl.load_ontology(
            io.StringIO(
                f"<{iri}> a <http://www.w3.org/2002/07/owl#Ontology> .\n"
                + ontology
            ),
            format="turtle", individuals=individuals,
        )
    assert set(nl.execute_datalog_program("ans(o) :- owl:Ontology(o)")) == {
        ("http://example.org/first",), ("http://example.org/second",)
    }


def test_an_ontology_loaded_in_a_scope_goes_with_it():
    """An ontology loaded in a scope, as in a session of the REPL, is
    gone, constraints and all, when the scope is popped; loaded again,
    it answers as the first time."""
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(FIRST_ONTOLOGY), format="turtle", individuals=True
    )

    def state():
        # mentor, of the second ontology only, is not a predicate of the
        # first.
        return (
            {
                key: set(nl.execute_datalog_program(query))
                for key, query in TWO_ONTOLOGY_QUERIES.items()
                if key != "mentored"
            },
            dict(nl.program_ir.get_constraints()),
            nl.program_ir.existential_rules,
            nl.ontology_predicates,
        )

    before = state()
    for _ in range(2):
        nl.program_ir.push_scope()
        nl.load_ontology(
            io.StringIO(SECOND_ONTOLOGY), format="turtle", individuals=True
        )
        assert _two_ontology_answers(nl, True) == EXPECTED_ANSWERS[True]
        nl.program_ir.pop_scope()
        assert state() == before


DISJOINT_ONTOLOGY = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
:Person a owl:Class .
:Student a owl:Class ; rdfs:subClassOf :Person .
:Staff a owl:Class ; rdfs:subClassOf :Person ; owl:disjointWith :Student .
:Professor a owl:Class ; rdfs:subClassOf :Staff .
:PhDStudent a owl:Class ; rdfs:subClassOf :Student .
:Course a owl:Class ; owl:disjointWith :Person .
:teaches a owl:ObjectProperty ; rdfs:domain :Staff ;
    owl:propertyDisjointWith :attends .
:attends a owl:ObjectProperty .
:lecturer a owl:ObjectProperty ; rdfs:subPropertyOf :teaches ;
    rdfs:range :Course .
:mentor a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty :advises ; owl:someValuesFrom :Student ] .
"""


def _disjoint_nl(negation):
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(DISJOINT_ONTOLOGY), format="turtle", negation=negation
    )
    nl.add_tuple_set(
        [("ann",), ("bob",), ("cid",), ("dan",), ("eve",)], name="name"
    )
    nl.add_tuple_set([("ann",)], name="Staff")
    nl.add_tuple_set([("bob",)], name="Professor")
    nl.add_tuple_set([("cid",)], name="PhDStudent")
    nl.add_tuple_set([("eve", "logic")], name="lecturer")
    return nl


@pytest.fixture
def disjoint_nl():
    return _disjoint_nl("open")


def _individuals(nl, query):
    return {row[0] for row in nl.execute_datalog_program(query)}


def test_negation_of_an_ontology_is_closed_by_default():
    """Without ``negation``, ``~`` is negation as failure: dan, whom the
    facts say nothing of, is not a Student."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(DISJOINT_ONTOLOGY), format="turtle")
    nl.add_tuple_set([("ann",), ("dan",)], name="name")
    nl.add_tuple_set([("ann",)], name="Staff")
    assert _individuals(nl, "ans(x) :- name(x), ~Student(x)") == {
        "ann", "dan"
    }
    assert _individuals(
        _disjoint_nl("closed"), "ans(x) :- name(x), ~Student(x)"
    ) == {"ann", "bob", "dan", "eve"}


def test_closed_negation_of_a_ground_atom():
    """A body of one negated literal, ``~Student('dan')``, holds when
    nothing says dan is a Student."""
    nl = _disjoint_nl("closed")
    assert nl.execute_datalog_program("ans() :- ~Student('dan')")
    assert not nl.execute_datalog_program("ans() :- ~Student('cid')")


def test_open_negation_of_a_disjoint_class(disjoint_nl):
    """Staff is disjoint with Student: ann is certainly not a Student, nor
    bob, a Professor, nor eve, a lecturer and so Staff; the facts say
    nothing of dan."""
    assert _individuals(
        disjoint_nl, "ans(x) :- name(x), ~Student(x)"
    ) == {"ann", "bob", "eve"}


def test_open_negation_through_superclasses(disjoint_nl):
    """PhDStudent ⊑ Student and Professor ⊑ Staff: a Professor is
    certainly not a PhDStudent, a PhDStudent certainly not a Professor,
    and nobody is certainly a non-Person but the course."""
    assert _individuals(
        disjoint_nl, "ans(x) :- name(x), ~PhDStudent(x)"
    ) == {"ann", "bob", "eve"}
    assert _individuals(
        disjoint_nl, "ans(x) :- name(x), ~Professor(x)"
    ) == {"cid"}
    disjoint_nl.add_tuple_set([("logic",)], name="thing")
    assert _individuals(
        disjoint_nl, "ans(x) :- thing(x), ~Person(x)"
    ) == {"logic"}


def test_open_negation_of_a_disjoint_property(disjoint_nl):
    """teaches and attends are disjoint, lecturer ⊑ teaches, and the
    domain of teaches, Staff, is disjoint with Student."""
    disjoint_nl.add_tuple_set(
        [("eve", "logic"), ("cid", "logic"), ("dan", "logic")], name="pair"
    )
    assert set(disjoint_nl.execute_datalog_program(
        "ans(x, y) :- pair(x, y), ~attends(x, y)"
    )) == {("eve", "logic")}
    assert set(disjoint_nl.execute_datalog_program(
        "ans(x, y) :- pair(x, y), ~teaches(x, y)"
    )) == {("cid", "logic")}


def test_open_negation_without_axiom_has_no_row(disjoint_nl):
    """No axiom makes anybody disjoint with mentor: no row, where the
    same program under ``closed`` answers everybody; a rule with no row
    is read as any other."""
    query = "ans(x) :- name(x), ~mentor(x)"
    assert _individuals(disjoint_nl, query) == set()
    assert _individuals(_disjoint_nl("closed"), query) == {
        "ann", "bob", "cid", "dan", "eve"
    }
    disjoint_nl.execute_datalog_program("free(x) :- name(x), ~mentor(x)")
    assert _individuals(disjoint_nl, "ans(x) :- name(x), free(x)") == set()


def test_open_negation_partner_defined_by_a_rule(disjoint_nl):
    """The disjoint atoms are rewritten with the ontology as any atom: a
    Student derived by a rule counts."""
    disjoint_nl.add_tuple_set([("dan",)], name="enrolled")
    disjoint_nl.execute_datalog_program("Student(x) :- enrolled(x)")
    assert _individuals(
        disjoint_nl, "ans(x) :- name(x), ~Staff(x)"
    ) == {"cid", "dan"}


def test_open_and_closed_negations_in_one_body(disjoint_nl):
    """In one body, the negation of a stored relation, and of a rule on
    an ontology predicate, are closed world; that of the ontology
    predicate is open world."""
    disjoint_nl.add_tuple_set([("bob",)], name="retired")
    assert _individuals(
        disjoint_nl, "ans(x) :- name(x), ~retired(x), ~Student(x)"
    ) == {"ann", "eve"}
    disjoint_nl.execute_datalog_program("learner(x) :- Student(x)")
    assert _individuals(
        disjoint_nl, "ans(x) :- name(x), ~learner(x)"
    ) == {"ann", "bob", "dan", "eve"}


LEAD = "(name(x), ~Student(x)) -: lead(x)\n"


@pytest.mark.parametrize(
    "program, opened, closed",
    [
        (LEAD + "ans(x) :- lead(x)", "ann bob eve", "ann bob dan eve"),
        (LEAD + "h(x) :- lead(x)\nans(x) :- h(x)",
         "ann bob eve", "ann bob dan eve"),
        (LEAD + "(lead(x)) -: boss(x, z)\nans(x) :- boss(x, y)",
         "ann bob eve", "ann bob dan eve"),
        ("(name(x), ~mentor(x)) -: lead(x)\nans(x) :- lead(x)",
         "", "ann bob cid dan eve"),
        ("(name(x), ~Student(x), ~Staff(x)) -: lead(x)\nans(x) :- lead(x)",
         "", "dan"),
        ("(name(x), ~Student(x), ~retired(x)) -: lead(x)\n"
         "ans(x) :- lead(x)", "ann eve", "ann dan eve"),
        (LEAD + "ans(x) :- name(x), ~lead(x)", "cid dan", "cid"),
    ],
)
def test_open_negation_in_a_constraint(program, opened, closed):
    """The negation in the body of a constraint is read as in a rule."""
    for negation, rows in (("open", opened), ("closed", closed)):
        nl = _disjoint_nl(negation)
        nl.add_tuple_set([("bob",)], name="retired")
        assert _individuals(nl, program) == set(rows.split())


def test_open_negation_in_a_constraint_of_a_property(disjoint_nl):
    disjoint_nl.add_tuple_set(
        [("eve", "logic"), ("cid", "logic"), ("dan", "logic")], name="pair"
    )
    assert set(disjoint_nl.execute_datalog_program(
        "(pair(x, y), ~attends(x, y)) -: lead(x, y)\n"
        "ans(x, y) :- lead(x, y)"
    )) == {("eve", "logic")}


@pytest.mark.parametrize(
    "staff", ["(name(x), ~Course(x)) -: Staff(x)",
              "Staff(x) :- name(x), ~Course(x)"]
)
def test_open_negation_reached_through_a_disjoint_class(staff):
    """``~Student(x)`` reads Staff, whose own negation is open too: dan
    is not known to be no Course, so nor to be Staff."""
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(DISJOINT_ONTOLOGY), format="turtle", negation="open"
    )
    nl.add_tuple_set([("ann",), ("dan",)], name="name")
    nl.add_tuple_set([("ann",)], name="Professor")
    assert _individuals(
        nl, f"{staff}\nans(x) :- name(x), ~Student(x)"
    ) == {"ann"}


@pytest.mark.parametrize("negation", [
    "~(Student(x), retired(x))", "~~Student(x)",
])
def test_open_negation_of_a_formula_in_a_constraint_is_refused(
    disjoint_nl, negation
):
    disjoint_nl.add_tuple_set([("bob",)], name="retired")
    with pytest.raises(NeuroLangException, match="applies to an atom"):
        disjoint_nl.execute_datalog_program(
            f"(name(x), {negation}) -: lead(x)\nans(x) :- lead(x)"
        )


AXIOMS_ONTOLOGY = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
:F a owl:Class ; rdfs:subClassOf [ owl:complementOf :G ] .
:G a owl:Class .
[] a owl:AllDisjointClasses ; owl:members ( :C :D :E ) .
[] a owl:AllDisjointProperties ; owl:members ( :r :s :t ) .
:u owl:inverseOf :r .
:v rdfs:range :D .
"""


def _axioms_nl(negation="open"):
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(AXIOMS_ONTOLOGY), format="turtle", negation=negation
    )
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="name")
    for facts, name in (
        ([("a",)], "F"), ([("b",)], "G"), ([("a",)], "C"), ([("b",)], "D"),
        ([("c",)], "E"), ([("a", "b")], "r"), ([("b", "c")], "s"),
    ):
        nl.add_tuple_set(facts, name=name)
    return nl


def test_open_negation_through_complement_of_a_named_class():
    """F ⊑ ¬G: a is an F, so certainly not a G, and b is a G, so
    certainly not an F."""
    nl = _axioms_nl()
    assert _individuals(nl, "ans(x) :- name(x), ~G(x)") == {"a"}
    assert _individuals(nl, "ans(x) :- name(x), ~F(x)") == {"b"}


def test_open_negation_through_all_disjoint_classes():
    """C, D and E are pairwise disjoint: a is a C, b a D, c an E."""
    nl = _axioms_nl()
    assert _individuals(nl, "ans(x) :- name(x), ~D(x)") == {"a", "c"}
    assert _individuals(nl, "ans(x) :- name(x), ~C(x)") == {"b", "c"}


def test_open_negation_through_all_disjoint_properties():
    """r, s and t are pairwise disjoint: r(a, b) and s(b, c) hold."""
    nl = _axioms_nl()
    nl.add_tuple_set([("a", "b"), ("b", "c"), ("c", "a")], name="pair")
    assert set(nl.execute_datalog_program(
        "ans(x, y) :- pair(x, y), ~s(x, y)"
    )) == {("a", "b")}
    assert set(nl.execute_datalog_program(
        "ans(x, y) :- pair(x, y), ~t(x, y)"
    )) == {("a", "b"), ("b", "c")}


def test_open_negation_through_inverse_and_range():
    """u is the inverse of r, disjoint with s: u(b, a) entails r(a, b),
    so ~s(a, b), and nothing about ~s(c, b); v has range D, disjoint
    with C: v(c, a) makes a a D, so certainly not a C."""
    nl = _axioms_nl()
    nl.add_tuple_set([("b", "a")], name="u")
    nl.add_tuple_set([("c", "a")], name="v")
    nl.add_tuple_set([("a", "b"), ("c", "b")], name="pair")
    assert set(nl.execute_datalog_program(
        "ans(x, y) :- pair(x, y), ~s(x, y)"
    )) == {("a", "b")}
    assert _individuals(nl, "ans(x) :- name(x), ~C(x)") == {"a", "b", "c"}


def test_open_negation_of_an_ontology_loaded_in_a_scope():
    """The open-world ontology goes away with the scope that loaded it."""
    nl = NeurolangPDL()
    with nl.scope:
        nl.load_ontology(
            io.StringIO(AXIOMS_ONTOLOGY), format="turtle", negation="open"
        )
        assert nl.program_ir.open_world_predicates
        assert nl.program_ir.disjointness
    assert not nl.program_ir.open_world_predicates
    assert not nl.program_ir.disjointness


ANIMALS_ONTOLOGY = """
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
:Cat a owl:Class ; owl:disjointWith :Dog .
:Dog a owl:Class .
"""


def test_two_ontologies_with_different_negations(disjoint_nl):
    """The negation of a class of the closed ontology is negation as
    failure, that of a class of the open one is entailed."""
    disjoint_nl.load_ontology(io.StringIO(ANIMALS_ONTOLOGY), format="turtle")
    disjoint_nl.add_tuple_set([("ann",)], name="Cat")
    disjoint_nl.add_tuple_set([("bob",)], name="Dog")
    assert _individuals(disjoint_nl, "ans(x) :- name(x), ~Dog(x)") == {
        "ann", "cid", "dan", "eve"
    }
    assert _individuals(
        disjoint_nl, "ans(x) :- name(x), ~Dog(x), ~Student(x)"
    ) == {"ann", "eve"}
    zoo = NeurolangPDL()
    zoo.load_ontology(
        io.StringIO(ANIMALS_ONTOLOGY), format="turtle", negation="open"
    )
    zoo.add_tuple_set([("ann",), ("bob",), ("cid",)], name="name")
    zoo.add_tuple_set([("ann",)], name="Cat")
    zoo.add_tuple_set([("bob",)], name="Dog")
    assert _individuals(zoo, "ans(x) :- name(x), ~Dog(x)") == {"ann"}


def test_open_negation_with_existentials(disjoint_nl):
    """A mentor advises some Student, who is certainly not Staff even
    without a name: the existential is rewritten with the disjoint atom
    the negation is replaced by."""
    disjoint_nl.add_tuple_set([("fay",)], name="mentor")
    assert set(disjoint_nl.execute_datalog_program(
        "ans(x) :- mentor(x), advises(x, y), ~Staff(y)"
    )) == {("fay",)}


def test_open_negation_unsafe_or_of_a_formula(disjoint_nl):
    """As with ``~`` closed world, a variable must occur in a positive
    atom, though the disjoint atoms would bind it. A ground negation is a
    query of its own. The negation of a formula, as one with an anonymous
    variable, is refused, its rule being closed world, and so is a wrong
    arity."""
    closed = _disjoint_nl("closed")
    for nl in (disjoint_nl, closed):
        with pytest.raises(
            NegativeFormulaNotSafeRangeException, match="not safe range"
        ):
            nl.execute_datalog_program("ans(x) :- ~Student(x)")
    assert disjoint_nl.execute_datalog_program("ans() :- ~Student('ann')")
    assert not disjoint_nl.execute_datalog_program(
        "ans() :- ~Student('dan')"
    )
    with pytest.raises(NeuroLangException, match="attends.*not supported"):
        disjoint_nl.execute_datalog_program(
            "ans(x) :- name(x), ~attends(x, _)"
        )
    with pytest.raises(NeuroLangException, match="has 1 arguments, not 2"):
        disjoint_nl.execute_datalog_program(
            "ans(x) :- name(x), ~Student(x, x)"
        )


def test_open_negation_in_a_probabilistic_rule(disjoint_nl):
    """The negation is rewritten before the program is stratified: in a
    probabilistic rule, or in a deterministic one it reads, as closed."""
    closed = _disjoint_nl("closed")
    for nl in (disjoint_nl, closed):
        nl.add_probabilistic_facts_from_tuples(
            [(0.5, "ann"), (0.5, "dan")], name="funded"
        )
    expected = {"open": {("ann", 0.5)}, "closed": {
        ("ann", 0.5), ("dan", 0.5)
    }}
    for negation, nl in (("open", disjoint_nl), ("closed", closed)):
        assert set(nl.execute_datalog_program(
            "ans(x, PROB(x)) :- funded(x), ~Student(x)"
        )) == expected[negation]
        assert set(nl.execute_datalog_program(
            "ns(x) :- name(x), ~Student(x)\n"
            "ans(x, PROB(x)) :- funded(x), ns(x)"
        )) == expected[negation]


@pytest.mark.parametrize("negation", ["open", "closed"])
def test_a_probabilistic_class_with_a_disjoint_one(negation):
    """Disjointness is a constraint, ``A(x) ∧ B(x) → ⊥``."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(
        ANIMALS_ONTOLOGY.replace("Cat", "A").replace("Dog", "B")
    ), format="turtle", negation=negation)
    nl.add_probabilistic_facts_from_tuples([(0.5, "b")], name="B")
    with pytest.raises(UnsupportedProgramError, match="probabilistic: B"):
        nl.execute_datalog_program("ans(x, PROB) :- B(x)")


def test_open_negation_is_one_atom_of_an_aggregation(disjoint_nl):
    """Student is disjoint with Staff and, as a Person, with Course: the
    negation is one atom of the rule, which counts ann, a Staff and a
    Course, once."""
    closed = _disjoint_nl("closed")
    for nl in (disjoint_nl, closed):
        nl.add_tuple_set([("ann",)], name="Course")
    query = "ans(count(x)) :- name(x), ~Student(x)"
    assert set(disjoint_nl.execute_datalog_program(query)) == {(3,)}
    assert set(closed.execute_datalog_program(query)) == {(4,)}


def test_open_negation_of_a_class_only_in_axioms():
    """C, never declared a class, is one of the ontology, a superclass of
    A: nothing is certainly not a C, where the closed world answers all
    but the C."""
    ontology = """
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :A a owl:Class ; rdfs:subClassOf :C ; owl:disjointWith :B .
    """
    for negation, expected in (("open", set()), ("closed", {"b", "c"})):
        nl = NeurolangPDL()
        nl.load_ontology(
            io.StringIO(ontology), format="turtle", negation=negation
        )
        nl.add_tuple_set([("a",), ("b",), ("c",)], name="name")
        nl.add_tuple_set([("a",)], name="C")
        nl.add_tuple_set([("b",)], name="B")
        assert _individuals(nl, "ans(x) :- name(x), ~C(x)") == expected


def test_open_negation_of_an_undeclared_subclass():
    """A, never declared, is the subject of a subclass axiom: it is one of
    the ontology all the same, and only the D are certainly not an A, where
    the closed world answers all but the A."""
    ontology = """
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :A rdfs:subClassOf :C . :C owl:disjointWith :D .
    """
    for negation, expected in (("open", {"c"}), ("closed", {"b", "c"})):
        nl = NeurolangPDL()
        nl.load_ontology(
            io.StringIO(ontology), format="turtle", negation=negation
        )
        nl.add_tuple_set([("a",), ("b",), ("c",)], name="name")
        nl.add_tuple_set([("a",)], name="A")
        nl.add_tuple_set([("b",)], name="C")
        nl.add_tuple_set([("c",)], name="D")
        assert _individuals(nl, "ans(x) :- name(x), ~A(x)") == expected


def test_open_negation_only_of_the_rules_a_query_reaches(disjoint_nl):
    """A refused rule stays out of the queries that do not reach it; a
    negated comparison stays as it is."""
    disjoint_nl.execute_datalog_program(
        "bad(x) :- name(x), ~attends(x, _)\n"
        "worse(x) :- name(x), ~Student(x, x)"
    )
    assert _individuals(
        disjoint_nl, "ans(x) :- name(x), ~(x == 'ann'), ~Student(x)"
    ) == {"bob", "eve"}
    with pytest.raises(NeuroLangException, match="not supported"):
        disjoint_nl.execute_datalog_program("ans(x) :- bad(x)")


def test_open_negation_of_two_partners_in_a_probabilistic_query():
    """A is disjoint with B and C: ~A(x) is their union, as the rules of a
    predicate reading both."""
    ontology = ANIMALS_ONTOLOGY.replace("Cat", "A").replace(
        ":Dog a owl:Class .", ":B a owl:Class . :A owl:disjointWith :C ."
    ).replace("Dog", "B")
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(ontology), format="turtle", negation="open")
    nl.add_tuple_set([("a",), ("b",), ("c",)], name="name")
    nl.add_tuple_set([("c",)], name="C")
    nl.add_tuple_set([("b",), ("c",)], name="B")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "a"), (0.5, "b"), (0.25, "c")], name="funded"
    )
    expected = {("b", 0.5), ("c", 0.25)}
    assert set(nl.execute_datalog_program(
        "ans(x, PROB(x)) :- funded(x), ~A(x)"
    )) == expected
    assert set(nl.execute_datalog_program(
        "either(x) :- B(x)\neither(x) :- C(x)\n"
        "ans(x, PROB(x)) :- funded(x), either(x)"
    )) == expected


def test_open_negation_through_an_existential_and_a_domain():
    """A ⊑ ∃p.B, the domain of p is D, disjoint with E: an E is certainly
    not an A."""
    ontology = """
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix : <http://ex.org/> .
    :A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
        owl:onProperty :p ; owl:someValuesFrom :B ] .
    :p a owl:ObjectProperty ; rdfs:domain :D .
    :D a owl:Class ; owl:disjointWith :E .
    """
    for negation, expected in (("open", {"c"}), ("closed", {"b", "c"})):
        nl = NeurolangPDL()
        nl.load_ontology(
            io.StringIO(ontology), format="turtle", negation=negation
        )
        nl.add_tuple_set([("a",), ("b",), ("c",)], name="name")
        nl.add_tuple_set([("a",)], name="A")
        nl.add_tuple_set([("c",)], name="E")
        assert _individuals(nl, "ans(x) :- name(x), ~A(x)") == expected


def test_open_ontology_reads_the_disjointness_of_a_closed_one():
    """Cat is disjoint with Dog in a closed ontology: an open one that
    declares Cat reads it, as the constraints of the closed one."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(ANIMALS_ONTOLOGY), format="turtle")
    nl.add_tuple_set([("ann",), ("bob",), ("cid",)], name="name")
    nl.add_tuple_set([("ann",)], name="Cat")
    nl.add_tuple_set([("bob",)], name="Dog")
    query = "ans(x) :- name(x), ~Cat(x)"
    assert _individuals(nl, query) == {"bob", "cid"}
    nl.load_ontology(io.StringIO(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<http://ex.org/Cat> a owl:Class ."
    ), format="turtle", negation="open")
    assert _individuals(nl, query) == {"bob"}


def test_negation_of_an_ontology_is_closed_or_open():
    nl = NeurolangPDL()
    with pytest.raises(NeuroLangException, match="closed, open"):
        nl.load_ontology(
            io.StringIO(DISJOINT_ONTOLOGY), format="turtle",
            negation="certain",
        )
    assert not nl.ontology_predicates




def test_disjointness_of_an_ontology_follows_its_scope():
    """The disjointness axioms of an ontology loaded in a scope go with it."""
    nl = NeurolangPDL()
    with nl.scope:
        nl.load_ontology(
            io.StringIO(
                "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
                "@prefix : <http://ex.org/> .\n"
                ":A a owl:Class ; owl:disjointWith :B .\n"
            ),
            format="turtle",
        )
        assert nl.program_ir.disjointness == {(1, ("A", "B"))}
    assert not nl.program_ir.disjointness


LABELLED_OBO = """
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix obo: <http://purl.obolibrary.org/obo/> .
"""


def test_names_label_over_two_loads_keeps_the_names_apart():
    nl = NeurolangPDL()
    first = LABELLED_OBO + 'obo:UBERON_1 a owl:Class ; rdfs:label "lobe" .'
    second = LABELLED_OBO + 'obo:UBERON_2 a owl:Class ; rdfs:label "Lobe" .'
    nl.load_ontology(io.StringIO(first), format="turtle", names="label")
    nl.load_ontology(io.StringIO(second), format="turtle", names="label")
    assert {"uberon_lobe", "UBERON_2"} <= nl.ontology_predicates
    nl.load_ontology(io.StringIO(first), format="turtle", names="label")
    classes, _ = nl.ontology_names
    assert classes == {
        "http://purl.obolibrary.org/obo/UBERON_1": "uberon_lobe",
        "http://purl.obolibrary.org/obo/UBERON_2": "UBERON_2",
    }


def test_names_label_subclass_instance_through_the_parent_name():
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(LABELLED_OBO + """
@prefix ex: <http://example.org/> .
obo:UBERON_1 a owl:Class ; rdfs:label "lobe" .
obo:UBERON_2 a owl:Class ; rdfs:label "temporal lobe" ;
    rdfs:subClassOf obo:UBERON_1 .
ex:a a obo:UBERON_2 .
"""), format="turtle", names="label", individuals=True)
    answer = nl.execute_datalog_program("ans(x) :- uberon_lobe(x)")
    assert set(answer) == {("http://example.org/a",)}


def test_probabilistic_query_on_a_union_nested_in_a_conjunction():
    """``S(x, y), U(x)`` with ``U(x) :- S(x, y), T(y)`` is the #P-hard H1
    query, solved exactly by the WMC fallback."""
    nl = NeurolangPDL()
    nl.execute_datalog_program("U(x) :- V(x)\nU(x) :- S(x, y), T(y)")
    nl.add_probabilistic_facts_from_tuples([(0.31, 'a', 'b')], name='S')
    nl.add_probabilistic_facts_from_tuples([(0.42, 'b')], name='T')
    nl.add_probabilistic_facts_from_tuples([(0.48, 'a'), (0.5, 'c')], name='V')
    assert _probabilities(nl, "ans(PROB) :- S(x, y), U(x)") == {
        (): pytest.approx(0.216504)
    }


CUT_ONTOLOGY = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix : <http://ex.org/> .
:C0 a owl:Class ; rdfs:subClassOf [ a owl:Restriction ;
    owl:onProperty :s ; owl:someValuesFrom :C1 ] .
:C1 a owl:Class . :C2 a owl:Class .
:r owl:equivalentProperty :s .
:r owl:propertyChainAxiom ( :p :s ) .
:s rdfs:domain :C2 .
:A a owl:Class . :B a owl:Class . :A rdfs:subClassOf :B .
"""


@pytest.fixture
def cut_nl(monkeypatch):
    """An ontology whose rewriting does not end, cut at 10 queries."""
    monkeypatch.setitem(config["ONTOLOGIES"], "max_rewritings", "10")
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(CUT_ONTOLOGY), format="turtle")
    nl.add_tuple_set([("a",)], name="C0")
    nl.add_tuple_set([("n1",)], name="A")
    nl.add_tuple_set([("n1", "a"), ("n2", "n1")], name="p")
    nl.add_tuple_set([("a",), ("n1",), ("n2",)], name="node")
    return nl


def test_a_cut_rewriting_warns_at_every_query(cut_nl):
    answers = []
    for _ in range(2):
        with pytest.warns(CutRewritingWarning, match="was cut"):
            answers.append(cut_nl.execute_datalog_program("ans(x) :- C2(x)"))
    first, second = (
        set(answer.as_pandas_dataframe().iloc[:, 0]) for answer in answers
    )
    assert first == second


def test_the_limit_of_a_cut_rewriting_can_be_raised(cut_nl, monkeypatch):
    with pytest.warns(CutRewritingWarning, match="after 10 queries"):
        cut_nl.execute_datalog_program("ans(x) :- C2(x)")
    monkeypatch.setitem(config["ONTOLOGIES"], "max_rewritings", "20")
    with pytest.warns(CutRewritingWarning, match="after 20 queries"):
        cut_nl.execute_datalog_program("ans(x) :- C2(x)")


def test_a_negated_cut_rewriting_is_an_error(cut_nl):
    with pytest.warns(CutRewritingWarning, match="was cut"):
        with pytest.raises(UnsupportedQueryError, match="C2"):
            cut_nl.execute_datalog_program("ans(x) :- node(x), ~C2(x)")


def test_a_negation_in_a_rule_of_a_cut_rewriting_is_an_error(cut_nl):
    with pytest.warns(CutRewritingWarning, match="was cut"):
        with pytest.raises(UnsupportedQueryError, match="C2"):
            cut_nl.execute_datalog_program(
                "N(x) :- node(x), ~C2(x)\nans(x) :- N(x)"
            )


def test_the_negation_of_a_predicate_the_ontologies_do_not_reach(cut_nl):
    res = cut_nl.execute_datalog_program(
        "R(x) :- node(x), p(x, y)\nans(x) :- node(x), ~R(x), ~B(x)"
    )
    assert set(res.as_pandas_dataframe().iloc[:, 0]) == {"a"}


def test_the_negation_of_a_predicate_of_an_uncut_rewriting(cut_nl):
    """Only the projecting rewriting is cut, which B does not depend on."""
    res = cut_nl.execute_datalog_program("ans(x) :- node(x), ~B(x)")
    assert set(res.as_pandas_dataframe().iloc[:, 0]) == {"a", "n2"}


def test_the_error_names_the_ontology_predicates(cut_nl):
    with pytest.warns(CutRewritingWarning, match="was cut"):
        with pytest.raises(UnsupportedQueryError, match="C2") as error:
            cut_nl.execute_datalog_program(
                "Q(x) :- C2(x)\nans(x) :- node(x), ~Q(x)"
            )
    assert "^b_" not in str(error.value)


def test_aggregate_over_a_rule_applies_the_ontology():
    nl = _dean_dept_unit()
    nl.add_tuple_set([("Juan",)], name="Dean")
    nl.add_tuple_set([("Ana", "Physics")], name="headOf")
    rule = "leads(x) :- headOf(x, y)\n"
    assert set(nl.execute_datalog_program(rule + "ans(x) :- leads(x)")) == {
        ("Ana",), ("Juan",)
    }
    assert set(
        nl.execute_datalog_program(rule + "ans(count(x)) :- leads(x)")
    ) == {(2,)}


def test_rule_behind_a_constraint_of_a_predicate_with_facts():
    """``Staff`` is reached only through ``Professor ⊑ Staff ⊑ Person``, and
    ``Person`` has facts: the rule of ``Staff`` still applies."""
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(DISJOINT_ONTOLOGY), format="turtle")
    nl.add_tuple_set([("bob",)], name="Professor")
    nl.add_tuple_set([("eve",)], name="employee")
    nl.add_tuple_set([("zed",)], name="Person")
    nl.execute_datalog_program("Staff(x) :- employee(x)")
    answer = nl.execute_datalog_program("ans(x) :- Person(x)")
    assert set(answer) == {("bob",), ("eve",), ("zed",)}


def pdl_with_facts():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(5,)], name="e")
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, 1), (0.4, 2)], name="pn"
    )
    return nl


@pytest.mark.parametrize(
    "program, expected",
    [
        ("ans(x) :- c(x)", {(1,), (2,), (3,), (5,)}),
        ("ans(count(x)) :- c(x)", {(4,)}),
        ("k(x) :- c(x)\nans(x) :- k(x)", {(1,), (2,), (3,), (5,)}),
        ("ans(1) :- c(2)", {(1,)}),
        ("ans(x) :- d(x), ~c(x)", set()),
    ],
)
def test_a_constraint_and_a_rule_of_one_predicate(program, expected):
    nl = pdl_with_facts()
    answer = nl.execute_datalog_program(
        "(d(x)) -: c(x)\nc(x) :- e(x)\n" + program
    )
    assert set(answer) == expected


@pytest.mark.parametrize(
    "program, expected",
    [
        ("(d(x)) -: c(x)\nans(sum(x)) :- c(x), lab(g, x)",
         {(4,)}),
        ("c(x) :- d(x)\nans(sum(x)) :- c(x), lab(g, x)",
         {(4,)}),
        ("(d(x)) -: c(x)\nans(x, count(g)) :- c(x), lab(g, x)",
         {(1, 2), (2, 1)}),
        ("(d(x)) -: c(x)\nans(sum(x)) :- c(x), exists(g; lab(g, x))",
         {(3,)}),
        ("(d(x)) -: c(x)\nans(max(x)) :- c(x), ~e(x)",
         {(3,)}),
        ("(d(x)) -: has(x, z)\nans(sum(x)) :- has(x, z)",
         {(6,)}),
        ("(d(x)) -: has(x, z)\nans(sum(x)) :- has(x, z), lab(g, x)",
         {(4,)}),
        ("(d(x)) -: has(x, z)\nans(count(x)) :- has(x, z), has(x, w)",
         {(3,)}),
        ("(d(x)) -: has(x, z)\n"
         "(has(x, z)) -: has2(z, x)\n"
         "ans(sum(x)) :- has2(z, x)",
         {(6,)}),
        ("(d(x)) -: has(x, z)\n"
         "(has(x, z)) -: has2(z, x)\n"
         "ans(sum(x)) :- has2(z, x), lab(g, x)",
         {(4,)}),
        ("(d2(x, y)) -: q(x, y)\nans(sum(x)) :- q(x, y)",
         {(6,)}),
        ("(d2(x, y)) -: q(x, y)\nans(sum(x)) :- d(x), q(x, y), lab(g, y)",
         {(7,)}),
        ("(d(x)) -: d2(x, z)\nans(sum(x)) :- d2(x, z)",
         {(6,)}),
        ("(d(x)) -: c(x)\n(c(x)) -: d2(x, 7)\nans(sum(x)) :- d2(x, y)",
         {(12,)}),
        ("(d(x)) -: has(x, z)\nans(sum(x * 2)) :- has(x, z), lab(g, x)",
         {(8,)}),
        ("(d(x)) -: r(x, w)\n(d2(x, y)) -: r(x, y)\n"
         "ans(sum(y + u)) :- r(y, u)",
         {(13,)}),
        ("(d(x)) -: r(x, w)\n(d2(x, y)) -: r(x, y)\n"
         "ans(x, max(y + u)) :- r(x, w), r(y, u)",
         {(1, 5), (2, 5), (3, 5)}),
        ("(d(x)) -: r(x, w)\n(d2(x, y)) -: r(x, y)\n"
         "ans(x) :- r(x, w), r(y, u), (y + u > 2)",
         {(1,), (2,), (3,)}),
        ("(e(x)) -: has(x, 3)\nans(max(x + y)) :- has(x, y), (y + y > 1)",
         {(8,)}),
        ("(e(x)) -: has(x, 3)\nans(max(x + y)) :- has(x, y), (y + y > 6)",
         set()),
    ],
)
def test_an_aggregate_reads_a_row_of_a_constraint_once_per_binding(
    program, expected
):
    nl = NeurolangPDL()
    nl.add_tuple_set([(1,), (2,), (3,)], name="d")
    nl.add_tuple_set([(5,)], name="e")
    nl.add_tuple_set([(1, 1), (1, 2), (2, 1), (2, 3)], name="d2")
    nl.add_tuple_set([("a", 1), ("b", 1), ("b", 2)], name="lab")
    assert set(nl.execute_datalog_program(program)) == expected


def test_an_aggregate_reads_a_named_value_found_through_an_unnamed_one():
    """``grantedBy`` goes through the unnamed unit of a Dean to ``:lab``,
    which only the rewriting finds."""
    nl = _deans("""
        :partOf a owl:ObjectProperty .
        :Unit rdfs:subClassOf [
            a owl:Restriction ; owl:onProperty :partOf ; owl:hasValue :lab ] .
        :grantedBy a owl:ObjectProperty ;
            owl:propertyChainAxiom ( :headOf :partOf ) .
    """)
    nl.add_tuple_set([("Physics",)], name="Dept")
    nl.add_tuple_set([("Juan", 10), ("Ana", 10)], name="grant")
    assert _answers(
        nl, "ans(sum(n)) :- grantedBy(x, y), grant(x, n)"
    ) == {(20,)}


@pytest.mark.parametrize("with_facts", [True, False])
def test_solve_all_has_what_is_chased_into_a_predicate(with_facts):
    nl = NeurolangPDL()
    nl.load_ontology(io.StringIO(DEAN_DEPT_UNIT + """
:headOf rdfs:domain :Manager .
:Manager a owl:Class .
"""), format="turtle")
    nl.add_tuple_set([("Juan",)], name="Dean")
    nl.add_tuple_set([("Ana", "Physics")], name="headOf")
    expected = {("Ana",), ("Juan",)}
    if with_facts:
        nl.add_tuple_set([("Eva",)], name="Manager")
        expected.add(("Eva",))
    answer = nl.execute_datalog_program("ans(x) :- Manager(x)")
    solution = nl.solve_all()
    assert set(solution["Manager"]) == set(answer) == expected


TERM = "term(c, n) :- rdfs:label(c, n)\n"
HEADS_A_UNIT = "rdf:type(u, k), term(k, 'unit')"


TYPED_BY_TERM = "rdf:type(p, c) :- staff(p, n), term(c, n)\n"


@pytest.mark.parametrize("typed_in_program", [False, True])
@pytest.mark.parametrize("program", [
    TERM + f"ans(p) :- staff(p, n), exists(u, k; ex:headOf(p, u), "
    f"{HEADS_A_UNIT})",
    TERM + f"h(p) :- staff(p, n), ex:headOf(p, u), {HEADS_A_UNIT}\n"
    "ans(p) :- h(p)",
])
def test_rules_of_a_program_type_the_classes_it_names(
    program, typed_in_program
):
    nl = _labelled_deans()
    if typed_in_program:
        program = TYPED_BY_TERM + program
    else:
        nl.execute_datalog_program(TYPED_BY_TERM)
    assert _rows(nl, program) == {("Ana",)}


@pytest.mark.xfail(strict=True, reason="solve_all does not rewrite")
def test_solve_all_has_what_the_rewriting_gives_a_predicate_with_facts():
    nl = _dean_dept_unit()
    nl.add_tuple_set([("Physics",)], name="Dept")
    nl.add_tuple_set([("Bio",)], name="Unit")
    answer = nl.execute_datalog_program("ans(x) :- Unit(x)")
    assert set(nl.solve_all()["Unit"]) == set(answer) == {
        ("Bio",), ("Physics",)
    }


def test_a_variable_equal_to_two_constants_holds_of_no_value():
    """``(y == 'Physics') & (y == 'Chem')`` never holds: the equalities of
    a disjunct are not unified into one of its constants."""
    nl = _dean_dept_unit()
    nl.add_tuple_set(
        [('Ana', 'Physics'), ('Bob', 'Chem'), ('Eve', 'Bio')], name='headOf'
    )
    nl.add_tuple_set([('Bio',)], name='Lab')
    res = nl.execute_datalog_program(
        "ans(x) :- headOf(x, y), "
        "(((y == 'Physics') & (y == 'Chem')) | Lab(y))"
    )
    assert set(res) == {('Eve',)}


SOUNDNESS_PREFIXES = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix : <http://ex.org/> .
"""

LOCAL_TYPE = "22-rdf-syntax-ns:type"


def _load_soundness(ttls, facts=None, **kwargs):
    """A frontend with the ontologies *ttls*, loaded one after the other,
    and the *facts*, and the warnings of the loads."""
    nl = NeurolangPDL()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for ttl in [ttls] if isinstance(ttls, str) else ttls:
            nl.load_ontology(
                io.StringIO(SOUNDNESS_PREFIXES + ttl), format="turtle",
                **kwargs
            )
    for name, rows in (facts or {}).items():
        nl.add_tuple_set(rows, name=name)
    return nl, [str(w.message) for w in caught]


def _soundness_answers(ttls, query, facts=None, **kwargs):
    """The answers of *query* on the ontologies *ttls* and the *facts*."""
    nl, _ = _load_soundness(ttls, facts, **kwargs)
    result = nl.execute_datalog_program(query)
    return set() if result is None else set(result)


def test_the_name_of_a_labelled_class_is_no_instance():
    ttl = (
        ":A a owl:Class ; rdfs:label 'Thing A' ; rdfs:subClassOf :B . "
        ":B a owl:Class . "
        ":C a owl:Class ; rdfs:label 'region' . "
        ":D a owl:Class ; rdfs:label 'Region' ."
    )
    facts = {"B": [("z",)]}
    assert _soundness_answers(ttl, "ans(x) :- B(x)", facts) == {("z",)}
    assert _soundness_answers(ttl, "ans(x) :- D(x)", {"C": [("c",)]}) == set()


def test_the_name_of_a_labelled_class_is_no_instance_in_a_later_load():
    ttls = (
        ":Brain a owl:Class ; rdfs:label 'brain' ; rdfs:subClassOf :B . "
        ":B a owl:Class .",
        "<http://o2.org/Encephalon> a owl:Class ; rdfs:label 'brain' .",
    )
    assert _soundness_answers(ttls, "ans(x) :- Brain(x)") == set()
    assert _soundness_answers(ttls, "ans(x) :- B(x)") == set()


def test_classes_with_the_same_local_name_stay_apart():
    ttl = (
        ":Dean a owl:Class . "
        "<http://other.org/Dean> a owl:Class ; rdfs:subClassOf :Criminal . "
        ":Criminal a owl:Class ."
    )
    facts = {"Dean": [("juan",)], "Criminal": [("k",)]}
    _, caught = _load_soundness(ttl)
    assert caught == [NAME_COLLISION.format(
        count=1, iris="http://other.org/Dean"
    )]
    assert _soundness_answers(ttl, "ans(x) :- Criminal(x)", facts) == {("k",)}


def test_an_undeclared_iri_and_a_declared_one_stay_apart():
    ttl = (
        ":X a owl:Class ; rdfs:subClassOf <http://other.org/Dean> . "
        ":Dean a owl:Class ; rdfs:subClassOf :Criminal . "
        ":Criminal a owl:Class ."
    )
    facts = {"X": [("x1",)]}
    assert _soundness_answers(ttl, "ans(x) :- Criminal(x)", facts) == set()


@pytest.mark.parametrize("names", ["local", "label"])
def test_unlabelled_classes_stay_apart(names):
    ttl = (
        ":Dean a owl:Class ; rdfs:subClassOf :Criminal . "
        "<http://other.org/Dean> a owl:Class . :Criminal a owl:Class ."
    )
    facts = {"Dean": [("k",)], "http://other.org/Dean": [("k",)]}
    assert _soundness_answers(
        ttl, "ans(x) :- Criminal(x)", facts, names=names
    ) == set()


def test_classes_with_the_same_local_name_stay_apart_in_a_later_load():
    ttls = (
        ":Dean a owl:Class .",
        "<http://other.org/Dean> a owl:Class ; rdfs:subClassOf :Criminal . "
        ":Criminal a owl:Class .",
    )
    facts = {"Dean": [("juan",)]}
    assert _soundness_answers(ttls, "ans(x) :- Criminal(x)", facts) == set()


def test_an_undeclared_iri_of_an_earlier_load_stays_apart():
    ttls = (
        ":X a owl:Class ; rdfs:subClassOf <http://other.org/Dean> .",
        "<http://o2.org/Dean> a owl:Class ; "
        "rdfs:subClassOf <http://o2.org/Criminal> . "
        "<http://o2.org/Criminal> a owl:Class .",
    )
    facts = {"X": [("x1",)]}
    assert _soundness_answers(ttls, "ans(x) :- Criminal(x)", facts) == set()


def test_an_iri_keeps_the_name_an_earlier_load_gave_it():
    ttls = (
        ":Dean a owl:Class .",
        ":Dean a owl:Class ; rdfs:subClassOf :Criminal . "
        ":Criminal a owl:Class . <http://other.org/Dean> a owl:Class .",
    )
    facts = {"Dean": [("juan",)]}
    assert _soundness_answers(ttls, "ans(x) :- Criminal(x)", facts) == {
        ("juan",)
    }


@pytest.mark.parametrize("styles, name, type_name", [
    (("prefixed", "local"), "ex:Professor", "rdf:type"),
    (("local", "prefixed"), "Professor", f"`{LOCAL_TYPE}`"),
    (("local", "label"), "Professor", f"`{LOCAL_TYPE}`"),
    (("label", "local"), "ex_professor", "rdf_type"),
])
def test_an_iri_keeps_its_name_in_a_later_load_of_another_style(
    styles, name, type_name
):
    ttls = (
        ":Dean a owl:Class ; rdfs:subClassOf :Professor . "
        ":Professor a owl:Class ; rdfs:label 'Professor' . "
        ":Juan a :Dean . :Zoe a :Professor .",
        ":Chair a owl:Class ; rdfs:subClassOf :Professor . "
        ":Professor a owl:Class ; rdfs:label 'Professor' . :Bea a :Chair .",
    )
    nl = NeurolangPDL()
    for ttl, names in zip(ttls, styles):
        nl.load_ontology(
            io.StringIO(
                SOUNDNESS_PREFIXES + "@prefix ex: <http://ex.org/> . " + ttl
            ), format="turtle", individuals=True, names=names,
        )
    everyone = {(f"http://ex.org/{x}",) for x in ("Juan", "Zoe", "Bea")}
    assert set(nl.execute_datalog_program(f"ans(x) :- {name}(x)")) == everyone
    assert set(nl.execute_datalog_program(
        f"ans(x) :- {type_name}(x, 'http://ex.org/Professor')"
    )) == everyone


def test_the_types_of_a_class_the_files_only_use_in_an_axiom():
    ttl = ":Dept a owl:Class ; rdfs:subClassOf :Unit . :mind a :Dept ."
    nl, _ = _load_soundness(ttl, individuals=True)
    unit = "http://ex.org/Unit"
    for query in (
        "ans(x) :- `{t}`(x, '{c}')", "ans(x) :- `{t}`(x, k), (k == '{c}')"
    ):
        assert set(nl.execute_datalog_program(
            query.format(t=LOCAL_TYPE, c=unit)
        )) == {("http://ex.org/mind",)}
    assert unit not in nl.ontology_names[0]


@pytest.mark.parametrize("ttl, name", [
    (":Lab rdfs:subClassOf :Dept . :mind a :Lab .", "Dept"),
    (":Lab owl:equivalentClass :Dept . :mind a :Lab .", "Dept"),
    (":hosts rdfs:domain :Dept . :mind :hosts :x .", "Dept"),
    (":hosts rdfs:range :Dept . :x :hosts :mind .", "Dept"),
    (":Lab rdfs:subClassOf [ a owl:Class ; "
     "owl:intersectionOf ( :Unit :Dept ) ] . :mind a :Lab .", "Dept"),
])
def test_an_axiom_of_a_class_the_files_do_not_declare_applies(ttl, name):
    nl, _ = _load_soundness(ttl, individuals=True)
    for query in (
        f"ans(x) :- {name}(x)",
        f"ans(x) :- `{LOCAL_TYPE}`(x, 'http://ex.org/{name}')",
    ):
        assert set(nl.execute_datalog_program(query)) == {
            ("http://ex.org/mind",)
        }


def test_types_from_a_relation_that_a_constraint_reads():
    """Only what a constraint derives cannot state a type."""
    program = (
        f"`{LOCAL_TYPE}`(x, k) :- mine(x, k)\n"
        "ans(x) :- Professor(x)"
    )
    rows = {"mine": [("zoe", "http://ex.org/Dean")]}
    assert _soundness_answers(
        TYPED_TTL, f"(mine(x, k)) -: vip(x)\n{program}", rows
    ) == {("zoe",)}
    with pytest.raises(NeuroLangException, match="constrains"):
        _soundness_answers(
            TYPED_TTL, f"(other(x, k)) -: mine(x, k)\n{program}", rows
        )


TYPED_TTL = (
    ":Dean a owl:Class ; rdfs:subClassOf :Professor . "
    ":Professor a owl:Class . :Empty a owl:Class . :juan a :Dean ."
)


@pytest.mark.parametrize("individuals", [False, True])
@pytest.mark.parametrize("program", [
    "ans(x) :- Professor(x)",
    f"ans(x) :- `{LOCAL_TYPE}`(x, 'http://ex.org/Professor')",
])
@pytest.mark.parametrize("name", [LOCAL_TYPE, "mine"])
def test_types_of_a_relation_or_a_rule(name, program, individuals):
    """``rdf:type`` of a relation added from Python, or of a rule, with or
    without the individuals of the files."""
    rows = {name: [("zoe", "http://ex.org/Dean")]}
    if name == "mine":
        program = f"`{LOCAL_TYPE}`(x, k) :- mine(x, k)\n{program}"
    juan = {("http://ex.org/juan",)} if individuals else set()
    assert _soundness_answers(
        TYPED_TTL, program, rows, individuals=individuals
    ) == {("zoe",)} | juan


@pytest.mark.parametrize("individuals", [False, True])
@pytest.mark.parametrize("program", [
    "ans(x) :- Empty(x)",
    f"ans(x) :- `{LOCAL_TYPE}`(x, 'http://ex.org/Empty')",
    f"(new(x)) -: Empty2(x)\nans(x) :- `{LOCAL_TYPE}`(x, k),"
    " (k == 'http://ex.org/Empty')",
])
def test_a_class_with_no_instance_has_no_row(program, individuals):
    """It was an unknown symbol without the individuals."""
    assert _soundness_answers(
        TYPED_TTL, program, {"new": ["zoe"]}, individuals=individuals
    ) == set()


@pytest.mark.parametrize("individuals", [False, True])
def test_a_class_has_no_row_where_the_files_type_nothing(individuals):
    """Not even a class, in these files."""
    assert _soundness_answers(
        ":A owl:disjointWith :B . :x :p :y .", "ans(x) :- A(x)",
        individuals=individuals
    ) == set()


def test_a_rule_of_the_types_denies_a_class_with_no_instance():
    """The class has no instance in the files, which were loaded."""
    assert _soundness_answers(
        ":Dean a owl:Class ; rdfs:subClassOf :Professor . :Solo a owl:Class .",
        f"`{LOCAL_TYPE}`(x, 'http://ex.org/Dean') :- new(x), ~Solo(x)\n"
        "ans(x) :- Professor(x)",
        {"new": ["zoe"]}, individuals=True
    ) == {("zoe",)}


def test_types_added_before_a_load_without_the_individuals():
    nl = NeurolangPDL()
    nl.add_tuple_set([("zoe", "http://ex.org/Dean")], name=LOCAL_TYPE)
    nl.load_ontology(
        io.StringIO(SOUNDNESS_PREFIXES + TYPED_TTL), format="turtle"
    )
    program = (
        f"`{LOCAL_TYPE}`('bob', 'http://ex.org/Dean')\n"
        "ans(x) :- Professor(x)"
    )
    assert set(nl.execute_datalog_program(program)) == {("zoe",), ("bob",)}


@pytest.mark.parametrize("atom", [
    f"`{LOCAL_TYPE}`(x, k)", f"`{LOCAL_TYPE}`(x, 'http://ex.org/Emty')",
    f"`{LOCAL_TYPE}`(x, 'http://www.w3.org/2002/07/owl#Thing')",
])
def test_types_that_are_not_loaded_are_unknown(atom):
    """They need the individuals, and ``Emty`` is no class."""
    with pytest.raises(SymbolNotFoundError):
        _soundness_answers(TYPED_TTL, f"ans(x) :- {atom}")


def test_the_types_added_from_python_are_beside_those_of_the_files():
    """``rdf:type(x, k)`` lost those of the files."""
    nl, _ = _load_soundness(TYPED_TTL, individuals=True)
    for added in ("eva", "zoe"):  # the second replaces the first
        nl.add_tuple_set([(added, "http://ex.org/Dean")], name=LOCAL_TYPE)
    answer = set(nl.execute_datalog_program(
        f"ans(x, k) :- `{LOCAL_TYPE}`(x, k)"
    ))
    assert answer >= {
        (x, k) for x in ("http://ex.org/juan", "zoe")
        for k in ("http://ex.org/Dean", "http://ex.org/Professor")
    }
    assert "eva" not in {x for x, _ in answer}


def test_types_added_from_python_after_the_types_are_deleted():
    nl, _ = _load_soundness(TYPED_TTL, individuals=True)
    for added in ("eva", "zoe"):
        nl.add_tuple_set([(added, "http://ex.org/Dean")], name=LOCAL_TYPE)
        if added == "eva":
            nl.del_symbol(LOCAL_TYPE)
    assert ("zoe",) in set(nl.execute_datalog_program("ans(x) :- Professor(x)"))


def test_a_rule_of_the_types_reads_a_class_of_types_added_from_python():
    """``Solo`` has no axiom, and its only instance is of Python."""
    assert ("max",) in _soundness_answers(
        TYPED_TTL + " :Solo a owl:Class .",
        f"`{LOCAL_TYPE}`(x, 'http://ex.org/Dean') :- Solo(x)\n"
        "ans(x) :- Professor(x)",
        {LOCAL_TYPE: [("max", "http://ex.org/Solo")]}, individuals=True
    )


@pytest.mark.parametrize("individuals", [False, True])
def test_a_probabilistic_relation_of_the_types_is_refused(individuals):
    nl, _ = _load_soundness(TYPED_TTL, individuals=individuals)
    nl.add_probabilistic_facts_from_tuples(
        [(0.5, "zoe", "http://ex.org/Dean")], name=LOCAL_TYPE
    )
    with pytest.raises(UnsupportedProgramError, match=LOCAL_TYPE):
        nl.execute_datalog_program("ans(x, PROB) :- Professor(x)")


EX_TTL = f"@prefix ex: <http://ex.org/> . {TYPED_TTL} :ana a :Professor ."


@pytest.mark.parametrize("names", ["local", "prefixed", "label"])
@pytest.mark.parametrize("program, answer", [
    ("ans(x) :- <http://ex.org/Professor>(x)", {"juan", "ana"}),
    ("ans(x) :- ex:Professor(x), ~<http://ex.org/Dean>(x)", {"ana"}),
    ("ans(x) :- rdf:type(x, 'ex:Professor')", {"juan", "ana"}),
    ("ans(x) :- rdf:type(x, k), (k == 'ex:Professor')", {"juan", "ana"}),
    ("ans(x) :- rdf:type(x, k), (k == 'ex:Dean' | k == 'ex:Professor')",
     {"juan", "ana"}),
    ("rdf:type(x, 'ex:Dean') :- new(x)\nans(x) :- ex:Professor(x)",
     {"juan", "ana", "zoe"}),
    ("(new(x)) -: ex:Dean(x)\nans(x) :- ex:Professor(x)",
     {"juan", "ana", "zoe"}),
])
def test_a_term_is_named_by_its_iri_or_with_its_prefix(program, answer, names):
    facts = {"new": [("http://ex.org/zoe",)]}
    assert _soundness_answers(
        EX_TTL, program, facts, individuals=True, names=names
    ) == {(f"http://ex.org/{x}",) for x in answer}


@pytest.mark.parametrize("names", ["local", "prefixed", "label"])
def test_the_types_of_any_name_are_read_by_a_rule(names):
    ttl = (
        "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> . "
        ":Guest a owl:Class . :Vip a owl:Class ; rdfs:subClassOf "
        ":Guest . :Host a owl:Class ; rdfs:subClassOf "
        "[ a owl:Restriction ; owl:onProperty :knows ; "
        "owl:someValuesFrom owl:Thing ] . :knows a owl:ObjectProperty . "
        ":ana a :Guest ; :knows :eve . :eve a :Vip , :Host ; :knows :ana ."
    )
    query = (
        "ans(x) :- <http://ex.org/knows>(x, y), "
        "rdf:type(x, <http://ex.org/Guest>)"
    )
    assert _soundness_answers(
        ttl, query, individuals=True, names=names
    ) == {("http://ex.org/ana",), ("http://ex.org/eve",)}


@pytest.mark.parametrize("individuals", [False, True])
@pytest.mark.parametrize("query", ["ans", "ans[a]"])
def test_a_class_beside_its_label_in_a_relation(query, individuals):
    """The rules that magic sets write have their types resolved: a class
    that they read is not looked up again."""
    dean, professor = "http://ex.org/Dean", "http://ex.org/Professor"
    program = f"{query}(x, k) :- cl(k, l), rdf:type(x, k), new(x)"
    if query == "ans[a]":
        program += "\nans[b](k) :- cl(k, 'dean')"
    nl, _ = _load_soundness(EX_TTL, {
        "cl": [(dean, "dean"), (professor, "professor")], "new": [("zoe",)],
    }, individuals=individuals)
    nl.add_tuple_set([("zoe", dean)], name="rdf:type")
    answer = nl.execute_datalog_program(program)
    if query == "ans[a]":
        answer = answer["a"]
    assert set(answer) == {("zoe", dean)} | (
        {("zoe", professor)} if individuals else set()
    )


@pytest.mark.parametrize("names", ["local", "prefixed", "label"])
def test_the_types_added_from_python_with_their_prefixed_name(names):
    facts = {"rdf:type": [("zoe", "http://ex.org/Dean")]}
    for program in (
        "ans(x) :- ex:Professor(x)", "ans(x) :- rdf:type(x, 'ex:Professor')"
    ):
        assert _soundness_answers(EX_TTL, program, facts, names=names) == {
            ("zoe",)
        }


@pytest.mark.parametrize("program", [
    "rdf:type(x, 'ex:Dean') :- new(x)\nans(k) :- rdf:type('zoe', k)",
    "rdf:type(x, 'ex:Empty') :- new(x)\n"
    "rdf:type(x, 'ex:Dean') :- rdf:type(x, 'ex:Empty')\n"
    "ans(k) :- rdf:type('zoe', k), (k != <http://ex.org/Empty>)",
    "rdf:type(x, <http://ex.org/Dean>) :- new(x)\n"
    "ans(k) :- rdf:type('zoe', k)",
])
def test_a_type_stated_with_a_prefix_is_that_of_its_iri(program):
    assert _soundness_answers(EX_TTL, program, {"new": [("zoe",)]}) == {
        ("http://ex.org/Dean",)
    }


@pytest.mark.parametrize("names", ["local", "prefixed", "label"])
def test_a_module_names_the_class_in_a_later_rule(names, tmp_path):
    module = tmp_path / "types.nl"
    module.write_text(
        "dean(x) :- rdf:type(x, k), named(k)\nnamed(k) :- term(k, 'dean')\n"
    )
    assert _soundness_answers(
        EX_TTL, f".import('{module}')\nans(x) :- dean(x)",
        {"term": [("http://ex.org/Dean", "dean")]},
        individuals=True, names=names,
    ) == {("http://ex.org/juan",)}


def test_a_query_written_in_python_names_a_class_with_its_prefix():
    nl, _ = _load_soundness(EX_TTL, individuals=True)
    x, professor, dean = (
        nl.new_symbol(name=name) for name in ("x", "ex:Professor", "ex:Dean")
    )
    assert set(nl.query((x,), professor(x) & ~dean(x))) == {
        ("http://ex.org/ana",)
    }


def test_a_predicate_of_the_program_keeps_a_name_with_a_prefix():
    nl, _ = _load_soundness(EX_TTL, {"ex:Dean": [("mine",)]}, individuals=True)
    assert set(nl.execute_datalog_program("ans(x) :- ex:Dean(x)")) == {
        ("mine",)
    }
    with pytest.raises(SymbolNotFoundError):
        nl.execute_datalog_program("ans(x) :- ex_professor(x)")


HIERARCHY_TTL = (
    "@prefix ex: <http://ex.org/> . "
    ":Dean a owl:Class ; rdfs:subClassOf :Professor , _:some . "
    ":Professor a owl:Class ; rdfs:subClassOf :Person . "
    ":Person a owl:Class . :Course a owl:Class . "
    ":A a owl:Class ; rdfs:subClassOf :B . "
    ":B a owl:Class ; rdfs:subClassOf :A . "
    "_:some a owl:Restriction ; owl:onProperty :heads ; "
    "owl:someValuesFrom :Course . :heads a owl:ObjectProperty ; "
    "rdfs:subPropertyOf :worksFor . :worksFor a owl:ObjectProperty ; "
    "rdfs:subPropertyOf :knows . :knows a owl:ObjectProperty . "
    ":juan a :Dean . :zoe a :Professor . :logic a :Course ."
)


@pytest.mark.parametrize("query, answer", [
    # transitive and not reflexive, but in a cycle, as rdfs:subClassOf+
    ("ans(k) :- rdfs:subClassOf(<http://ex.org/Dean>, k), "
     "rdf:type(k, owl:Class)", {("Professor",), ("Person",)}),
    ("ans(k) :- rdfs:subClassOf(k, <http://ex.org/Person>)",
     {("Professor",), ("Dean",)}),
    ("ans(k) :- rdfs:subClassOf(<http://ex.org/A>, k)", {("A",), ("B",)}),
    ("ans(k) :- rdfs:subPropertyOf(<http://ex.org/heads>, k)",
     {("worksFor",), ("knows",)}),
    ("ans(k) :- rdf:type(<http://ex.org/juan>, k)",
     {("Dean",), ("Professor",), ("Person",)}),
    ("ans(x, k) :- rdf:type(x, k), (x == <http://ex.org/zoe>)",
     {("zoe", "Professor"), ("zoe", "Person")}),
    ("ans(x) :- rdf:type(<http://ex.org/zoe>, k), rdf:type(x, k)",
     {("zoe",), ("juan",)}),
    ("ans(x) :- rdf:type(x, <http://ex.org/Dean>), "
     "~exists(k; rdf:type(x, k), rdfs:subClassOf(k, <http://ex.org/Person>))",
     set()),
    # the most specific
    ("ans(k) :- rdf:type(<http://ex.org/juan>, k), ~exists(j; "
     "rdf:type(<http://ex.org/juan>, j), rdfs:subClassOf(j, k))",
     {("Dean",)}),
])
def test_the_superclasses_stated_and_implied(query, answer):
    query = query.replace(
        "owl:Class", "<http://www.w3.org/2002/07/owl#Class>"
    )
    assert _soundness_answers(
        HIERARCHY_TTL, query, individuals=True, names="prefixed"
    ) == {tuple(f"http://ex.org/{x}" for x in row) for row in answer}


def test_the_superclasses_of_a_later_load_and_of_the_types_of_a_program():
    ttls = (
        ":Dean a owl:Class ; rdfs:subClassOf :Professor .",
        ":Professor a owl:Class ; rdfs:subClassOf :Person .",
    )
    program = (
        "rdf:type(x, <http://ex.org/Dean>) :- new(x)\n"
        "ans(k) :- rdf:type(x, k), new(x)"
    )
    assert _soundness_answers(
        ttls, program, {"new": [("ana",)]}, individuals=True, names="prefixed"
    ) == {(f"http://ex.org/{x}",) for x in ("Dean", "Professor", "Person")}


THINGS_TTL = HIERARCHY_TTL + (
    ":ana a owl:NamedIndividual . :eva a owl:Thing . :juan :knows :leo ."
)
THINGS = {"juan", "zoe", "logic", "ana", "eva"}


@pytest.mark.parametrize("names", ["local", "prefixed", "label"])
@pytest.mark.parametrize("body, answer", [
    ("rdf:type(x, owl:Thing)", THINGS),
    ("rdf:type(x, 'owl:Thing')", THINGS),
    ("rdf:type(x, k), (k == owl:Thing)", THINGS),
    ("rdf:type(x, k), (k == owl:Thing | k == <http://ex.org/Dean>)", THINGS),
    ("owl:Thing(x)", THINGS),
    ("rdf:type(x, owl:Thing), ~rdf:type(x, <http://ex.org/Person>)",
     {"logic", "ana", "eva"}),
    ("exists(y; <http://ex.org/knows>(x, y)), ~rdf:type(x, owl:Thing)",
     set()),
])
def test_each_individual_with_a_type_is_a_thing(body, answer, names):
    body = body.replace(
        "owl:Thing)", "<http://www.w3.org/2002/07/owl#Thing>)"
    ).replace("owl:Thing |", "<http://www.w3.org/2002/07/owl#Thing> |")
    assert _soundness_answers(
        THINGS_TTL, f"ans(x) :- {body}", individuals=True, names=names
    ) == {(f"http://ex.org/{x}",) for x in answer}


@pytest.mark.parametrize("program", [
    "rdf:type(x, <http://ex.org/Dean>) :- new(x)\nans(x) :- owl:Thing(x)",
    "(new(x)) -: owl:Thing(x)\nans(x) :- owl:Thing(x)",
    # the things of the files
    "rdf:type(x, <http://ex.org/Dean>) :- owl:Thing(x) | new(x)\n"
    "ans(x) :- ex:Professor(x)",
])
def test_the_things_of_a_program_with_types(program):
    facts = {"new": [("http://ex.org/mia",)]}
    assert _soundness_answers(
        EX_TTL, program, facts, individuals=True
    ) == {(f"http://ex.org/{x}",) for x in ("mia", "juan", "ana")}


LABELLED_TTL = (
    ":Dean a owl:Class ; rdfs:label 'dean' ; rdfs:subClassOf :Professor . "
    ":Professor a owl:Class ; rdfs:label 'professor' , 'prof' ."
)


@pytest.mark.parametrize("names", ["local", "prefixed", "label"])
@pytest.mark.parametrize("before", [
    "", ":Course a owl:Class ; rdfs:label 'course' . :logic a :Course ."
])
@pytest.mark.parametrize("query, answer", [
    ("ans(x) :- rdf:type(x, k), rdfs:label(k, 'professor')", {("mia",)}),
    ("ans(x, l) :- rdf:type(x, k), rdfs:label(k, 'prof'), rdfs:label(k, l)",
     {("mia", "professor"), ("mia", "prof")}),
    ("ans(x) :- new(x), ~exists(k; rdf:type(x, k), rdfs:label(k, 'dean'))",
     set()),
])
def test_a_class_is_named_by_its_label_without_individuals(
    query, answer, before, names
):
    nl = NeurolangPDL()
    for ttl in (before, LABELLED_TTL):
        nl.load_ontology(
            io.StringIO(SOUNDNESS_PREFIXES + ttl), format="turtle",
            individuals=ttl == before, names=names,
        )
    nl.add_tuple_set([("mia",)], name="new")
    program = f"rdf:type(x, <http://ex.org/Dean>) :- new(x)\n{query}"
    assert set(nl.execute_datalog_program(program)) == answer


@pytest.mark.parametrize("names", ["local", "prefixed", "label"])
@pytest.mark.parametrize("program", [
    "rdfs:label(k, l) :- nick(k, l)\n"
    "ans(x, l) :- rdf:type(x, k), rdfs:label(k, l)",
    "rdfs:label(k, l) :- nick(k, l)\n"
    "ans(x, l) :- rdf:type(x, k), rdfs:label(k, 'boss'), rdfs:label(k, l)",
])
def test_a_rule_adds_labels_to_those_of_the_classes(program, names):
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(SOUNDNESS_PREFIXES + LABELLED_TTL), format="turtle",
        names=names,
    )
    nl.add_tuple_set([("mia",)], name="new")
    nl.add_tuple_set([("http://ex.org/Dean", "boss")], name="nick")
    assert set(nl.execute_datalog_program(
        f"rdf:type(x, <http://ex.org/Dean>) :- new(x)\n{program}"
    )) >= {("mia", "dean"), ("mia", "boss")}


@pytest.mark.parametrize("programs, answer", [
    # a label rule that reads a type that is no class of the files
    (["rdfs:label(k, l) :- rdf:type(k, <http://www.w3.org/2002/07/owl#Class>)"
      ", nick(k, l)", "ans(x, k) :- rdf:type(x, k)"],
     {("mia", "http://ex.org/Dean")}),
    # a label rule after the rule that reads the labels
    (["q(x, l) :- rdf:type(x, k), rdfs:label(k, l)",
      "rdfs:label(k, l) :- nick(k, l)", "ans(x, l) :- q(x, l)"],
     {("mia", "dean"), ("mia", "boss")}),
    # the k of the exists is another one
    (["ans(k, l) :- new(k), rdfs:label(k, l),"
      " (exists(k; rdf:type(x, k), x == 'mia') | nick(k, l))"],
     {("mia", "dean")}),
])
def test_the_labels_of_the_classes_in_other_rules(programs, answer):
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(SOUNDNESS_PREFIXES + LABELLED_TTL), format="turtle",
    )
    nl.add_tuple_set([("mia",)], name="new")
    nl.add_tuple_set([("http://ex.org/Dean", "boss")], name="nick")
    nl.execute_datalog_program("rdf:type(x, <http://ex.org/Dean>) :- new(x)")
    for program in programs:
        result = nl.execute_datalog_program(program)
    assert set(result) >= answer


@pytest.mark.parametrize("files", [
    [":Dean a owl:Class ; rdfs:label 'dean' ; rdfs:subClassOf :Unit . "
     ":Unit rdfs:label 'unit' ."],
    [":Dean a owl:Class ; rdfs:label 'dean' ; rdfs:subClassOf :Unit .",
     ":Unit rdfs:label 'unit' ."],
])
def test_the_label_of_a_class_that_its_file_does_not_declare(files):
    nl = NeurolangPDL()
    for ttl in files:
        nl.load_ontology(
            io.StringIO(SOUNDNESS_PREFIXES + ttl), format="turtle",
        )
    nl.add_tuple_set([("mia",)], name="new")
    assert set(nl.execute_datalog_program(
        "rdf:type(x, <http://ex.org/Dean>) :- new(x)\n"
        "ans(x) :- rdf:type(x, k), rdfs:label(k, 'unit')"
    )) == {("mia",)}


def test_the_label_of_a_class_is_kept_by_a_load_without_individuals():
    """Also that of a class that the files do not declare."""
    nl = NeurolangPDL()
    for ttl, individuals in (
        (":Lab rdfs:label 'lab' . :q a :Lab .", True), (LABELLED_TTL, False)
    ):
        nl.load_ontology(
            io.StringIO(SOUNDNESS_PREFIXES + ttl), format="turtle",
            individuals=individuals,
        )
    assert set(nl.execute_datalog_program(
        "ans(x, l) :- rdf:type(x, k), rdfs:label(k, l)"
    )) == {("http://ex.org/q", "lab")}


@pytest.mark.parametrize("program, answer", [
    ("ans(k, l) :- new(k), rdfs:label(k, l),"
     " ~exists(x, k; rdf:type(x, k), rdfs:label(k, 'prof'), x == 'zoe')",
     {("mia", "dean")}),
    ("ans(k, x) :- new(k), exists(l; rdfs:label(k, l)),"
     " exists(k; rdf:type(x, k), rdfs:label(k, 'dean'))", {("mia", "mia")}),
])
def test_the_labels_of_an_individual_beside_an_exists_with_types(
    program, answer
):
    """The ``k`` of the ``exists`` is another one."""
    nl = NeurolangPDL()
    nl.load_ontology(
        io.StringIO(SOUNDNESS_PREFIXES + LABELLED_TTL), format="turtle",
    )
    nl.add_tuple_set([("mia",)], name="new")
    assert set(nl.execute_datalog_program(
        f"rdf:type(x, <http://ex.org/Dean>) :- new(x)\n{program}"
    )) >= answer


def test_an_instance_of_a_constraint_alone_is_not_listed_as_a_thing():
    nl, _ = _load_soundness(EX_TTL, {"new": ["mia"], "all": ["mia", "zoe"]})
    nl.add_tuple_set([("zoe", "http://ex.org/Dean")], name="rdf:type")
    assert set(nl.execute_datalog_program(
        "(new(x)) -: ex:Dean(x)\nans(x) :- all(x), owl:Thing(x)"
    )) == {("zoe",)}


def test_the_version_iri_of_an_ontology_is_no_collision():
    ttl = (
        "<http://ex.org/o> a owl:Ontology ; "
        "owl:versionIRI <http://ex.org/1/o> . :A a owl:Class ."
    )
    _, caught = _load_soundness(ttl)
    assert caught == []


def test_assertions_on_a_class_are_not_constraints_on_declared_properties():
    ttl = (
        ":reportsTo a owl:ObjectProperty . :Dean a owl:Class ; "
        ":reportsTo :Rector ; :curator 'bob' . "
        ":curator a owl:AnnotationProperty ; rdfs:domain :Curated . "
        ":Curated a owl:Class ."
    )
    facts = {
        "Dean": [("juan",)], "reportsTo": [("ana", "bob")],
        "Curated": [("z",)],
    }
    assert _soundness_answers(
        ttl, "ans(x) :- reportsTo(x, y)", facts
    ) == {("ana",)}
    assert _soundness_answers(ttl, "ans(x) :- Curated(x)", facts) == {("z",)}
    assert _soundness_answers(
        ttl, "ans(x) :- curator(x, y)", facts
    ) == {("juan",)}


def test_has_value_individual_is_named_as_individuals_are():
    ttl = (
        ":p a owl:ObjectProperty . :B a owl:Class . :C a owl:Class ; "
        "rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :p ; "
        "owl:hasValue :b ] . :c a :C . :b a :B ."
    )
    assert _soundness_answers(
        ttl, "ans(x) :- p(x, y), B(y)", individuals=True
    ) == {("http://ex.org/c",)}


def test_has_value_literal_keeps_its_python_value():
    ttl = (
        ":age a owl:DatatypeProperty . :C a owl:Class ; "
        "rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :age ; "
        "owl:hasValue 30 ] . :c a :C . :d :age 30 ."
    )
    assert _soundness_answers(
        ttl, "ans(x) :- age(x, 30)", individuals=True
    ) == {("http://ex.org/c",), ("http://ex.org/d",)}
    ttl = (
        ":age a owl:DatatypeProperty . :C a owl:Class ; owl:equivalentClass "
        "[ a owl:Restriction ; owl:onProperty :age ; owl:hasValue 30 ] ."
    )
    facts = {"age": [("d", 30)], "C": [("z",)]}
    assert _soundness_answers(ttl, "ans(x) :- C(x)", facts) == {
        ("d",), ("z",)
    }


def test_has_value_literal_of_a_class_is_its_name():
    ttl = (
        ":age a owl:DatatypeProperty . :C a owl:Class ; "
        "rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :age ; "
        "owl:hasValue true ] ."
    )
    facts = {"C": [("c",)]}
    assert _soundness_answers(ttl, "ans(x, y) :- age(x, y)", facts) == {
        ("c", "true")
    }


def test_has_value_literal_of_a_property_with_mixed_values():
    ttl = (
        ":age a owl:DatatypeProperty . :C a owl:Class ; "
        "rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :age ; "
        "owl:hasValue 30 ] . :c a :C . :d :age 30 . :e :age 'old' ."
    )
    assert _soundness_answers(
        ttl, "ans(x, y) :- age(x, y)", individuals=True
    ) == {
        ("http://ex.org/c", "30"), ("http://ex.org/d", "30"),
        ("http://ex.org/e", "old"),
    }


def test_datatype_filler_of_some_values_from_is_no_class():
    ttl = (
        ":d a owl:DatatypeProperty . :C a owl:Class ; "
        "rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :d ; "
        "owl:someValuesFrom xsd:integer ] ."
    )
    nl, caught = _load_soundness(ttl, {"C": [("c",)]})
    assert NOT_IMPLEMENTED_DATATYPE_FILLER in caught
    assert "XMLSchema:integer" not in nl.ontology_predicates


@pytest.mark.parametrize("individuals", [False, True])
def test_has_key_is_dropped_with_a_warning(individuals):
    ttl = (
        ":C a owl:Class ; owl:hasKey ( :p ) . :p a owl:ObjectProperty . "
        ":z a :C ."
    )
    nl, caught = _load_soundness(ttl, individuals=individuals)
    assert NOT_IMPLEMENTED_HAS_KEY in caught
    if not individuals:
        nl.add_tuple_set([("z",)], name="C")
    result = nl.execute_datalog_program("ans(x) :- C(x)")
    assert set(result) == {
        ("http://ex.org/z",) if individuals else ("z",)
    }


@pytest.mark.parametrize("names, name", [
    ("prefixed", "owl:sameAs"), ("label", "owl_sameas"),
    # named by its IRI, as another IRI has its local name
    ("local", "http://www.w3.org/2002/07/owl#sameAs"),
])
def test_same_as_is_not_applied_with_a_warning(names, name):
    ttl = (
        ":Dean a owl:Class . :juan a :Dean ; owl:sameAs :jj ; "
        "<http://other.org/owl#sameAs> :k ."
    )
    nl, caught = _load_soundness(ttl, individuals=True, names=names)
    assert [w for w in caught if NOT_IMPLEMENTED_SAME_AS in w] == [
        f"{NOT_IMPLEMENTED_SAME_AS}, not applied; join with their relation, "
        f"`{name}`"
    ]
    assert set(nl.execute_datalog_program(f"ans(x, y) :- `{name}`(x, y)")) == {
        ("http://ex.org/juan", "http://ex.org/jj")
    }


@pytest.mark.parametrize("triple, expected", [
    ("", []),
    (":juan owl:sameAs :jj .", [
        f"{NOT_IMPLEMENTED_SAME_AS}, not applied; individuals=True loads them"
    ]),
])
def test_same_as_warns_only_when_in_the_files(triple, expected):
    ttl = ":Dean a owl:Class . :juan a :Dean . " + triple
    _, caught = _load_soundness(ttl, individuals=False)
    assert caught == expected


TYPED_CONDITION = (
    "staff(x, n) // rdf:type(x, <http://ex.org/Professor>)"
)


@pytest.mark.parametrize("program", [
    f"ans(x) :- {TYPED_CONDITION}",
    f"ans[a](x) :- {TYPED_CONDITION}\nans[b](x) :- staff(x, n)",
])
def test_a_conditional_query_on_rdf_type_without_prob_is_refused(program):
    nl = _labelled_deans()
    with pytest.raises(
        ForbiddenConditionalQueryNoProb, match="PROB in the head"
    ):
        nl.execute_datalog_program(TYPED_BY_LABEL + program)


def test_a_conditional_query_on_rdf_type_with_prob():
    nl = _labelled_deans()
    expected = {("Ana", 1.0), ("Luis", 1.0)}
    alone = f"ans(x, PROB) :- {TYPED_CONDITION}"
    assert _rows(nl, TYPED_BY_LABEL + alone) == expected
    with nl.scope:
        answers = nl.execute_datalog_program(
            TYPED_BY_LABEL + f"ans[a](x, PROB) :- {TYPED_CONDITION}\n"
            "ans[b](x) :- staff(x, n)"
        )
    assert set(answers["a"]) == expected
