import re
from operator import add, eq, gt, lt, mul, pow, sub, truediv

import pytest


from nl_expr.expression_walker import ExpressionWalker
from nl_expr.logic import Disjunction, ExistentialPredicate
from nl_expr.logic.transformations import RemoveTrivialOperationsMixin

from nl_core.datalog import Conjunction, Fact, Implication, Negation, Union
from nl_core.datalog.range_restriction import datalog_renderer
from nl_expr.expressions import (
    Command,
    Constant,
    FunctionApplication,
    Lambda,
    Query,
    Statement,
    Symbol,
)
from nl_expr.exceptions import (
    NeuroLangFrontendException,
    NeuroLangException,
    ParserError,
    UnexpectedTokenError,
)
from nl_expr.utils.various import as_tuple
from nl_core.probabilistic.expressions import (
    PROB,
    Condition,
    ProbabilisticChoice,
    ProbabilisticFact,
)
from ..pretty_printer import DatalogPrettyPrinter
from .. import standard_syntax
from ..standard_syntax import ExternalSymbol, parser
from .test_prob_body_parser import parse_translated


def test_rule_head_starting_with_a_constant():
    res = parser("A('x', y) :- B(y)")
    assert res == Union((
        Implication(
            Symbol('A')(Constant('x'), Symbol('y')),
            Conjunction((Symbol('B')(Symbol('y')),)),
        ),
    ))


def test_fact_with_a_variable_is_an_error():
    with pytest.raises(NeuroLangException, match=r"A\(x\) is read as a fact"):
        parser('A(x)')


def test_facts():
    res = parser('A(3)')
    assert res == Union((Fact(Symbol('A')(Constant(3))),))

    res = parser('A("x")')
    assert res == Union((Fact(Symbol('A')(Constant('x'))),))

    res = parser("A('x', 3)")
    assert res == Union((Fact(Symbol('A')(Constant('x'), Constant(3))),))

    res = parser(
        'A("x", 3)\n'
        '`http://uri#test-fact`("x")\n'
        'ans():-A(x, y)'
    )
    assert res == Union((
        Fact(Symbol('A')(Constant('x'), Constant(3))),
        Fact(Symbol('http://uri#test-fact')(Constant('x'))),
        Query(
            Symbol('ans')(),
            Conjunction((
                Symbol('A')(Symbol('x'), Symbol('y')),
            ))
        )
    ))


def test_rules():
    A = Symbol('A')
    B = Symbol('B')
    C = Symbol('C')
    f = Symbol('f')
    x = Symbol('x')
    y = Symbol('y')
    z = Symbol('z')
    res = parser('A(x):-B(x, y), C(3, z)')
    assert res == Union((
        Implication(A(x), Conjunction((B(x, y), C(Constant(3), z)))),
    ))

    res = parser('A(x):-~B(x)')
    assert res == Union((
        Implication(A(x), Conjunction((Negation(B(x)),))),
    ))

    res = parser('A(x):-B(x, ...)')
    fresh_arg = res.formulas[0].antecedent.formulas[0].args[1]
    assert isinstance(fresh_arg, Symbol)
    assert res == Union((
        Implication(A(x), Conjunction((B(x, fresh_arg),))),
    ))

    res = parser('A(x):-B(x, y), C(3, z), (z == 4)')
    assert res == Union((
        Implication(
            A(x),
            Conjunction((
                B(x, y), C(Constant(3), z), Constant(eq)(z, Constant(4))
            ))
        ),
    ))

    res = parser('A(x):-B(x + 5 * 2, y), C(3, z), (z == 4)')
    assert res == Union((
        Implication(
            A(x),
            Conjunction((
                B(
                    Constant(add)(
                        x,
                        Constant(mul)(Constant(5), Constant(2))),
                    y
                ),
                C(Constant(3), z), Constant(eq)(z, Constant(4))
            ))
        ),
    ))

    res = parser('A(x):-B(x / 2, y), C(3, z), (z == 4)')
    assert res == Union((
        Implication(
            A(x),
            Conjunction((
                B(
                    Constant(truediv)(x, Constant(2)),
                    y
                ),
                C(Constant(3), z), Constant(eq)(z, Constant(4))
            ))
        ),
    ))

    res = parser('A(x):-B(f(x), y), C(3, z), (z == 4)')
    assert res == Union((
        Implication(
            A(x),
            Conjunction((
                B(f(x), y),
                C(Constant(3), z), Constant(eq)(z, Constant(4))
            ))
        ),
    ))

    res = parser('A(x):-B(x + (-5), "a")')
    assert res == Union((
        Implication(
            A(x),
            Conjunction((
                B(
                    Constant(add)(x, Constant(-5)),
                    Constant("a")
                ),
            ))
        ),
    ))

    res = parser('A(x):-B(x - 5 * 2, @y ** -2)')
    assert res == Union((
        Implication(
            A(x),
            Conjunction((
                B(
                    Constant(sub)(
                        x,
                        Constant(mul)(Constant(5), Constant(2))
                    ),
                    Constant(pow)(ExternalSymbol('y'), Constant(-2))
                ),
            ))
        ),
    ))


def test_aggregation():
    A = Symbol('A')
    B = Symbol('B')
    f = Symbol('f')
    x = Symbol('x')
    y = Symbol('y')
    res = parser('A(x, f(y)):-B(x, y)')
    expected_result = Union((
        Implication(
            A(x, FunctionApplication(f, (y,))),
            Conjunction((B(x, y),))
        ),
    ))
    assert res == expected_result


def test_iri_constants():
    res = parser(
        "q(x) :- `http://ld.company.org/prod-vocab/name`(x, "
        "<http://ld.company.org/prod-instances/prod-cat-Sensor>)"
    )
    name = Symbol("http://ld.company.org/prod-vocab/name")
    x = Symbol("x")
    sensor = Constant("http://ld.company.org/prod-instances/prod-cat-Sensor")
    assert res == Union((Implication(Symbol("q")(x), Conjunction((
        name(x, sensor),
    ))),))


def test_iri_as_the_functor_of_an_atom():
    """``<iri>(…)`` is the atom of the predicate named by the IRI, in a
    head, a body and a negation; as an argument it stays a value."""
    res = parser(
        "<http://x.org/c#K>(s) :- <http://x.org/c#m>(s, <http://x.org/a>),"
        " ~<http://x.org/c#N>(s)"
    )
    s = Symbol("s")
    assert res == Union((Implication(Symbol("http://x.org/c#K")(s), Conjunction((
        Symbol("http://x.org/c#m")(s, Constant("http://x.org/a")),
        Negation(Symbol("http://x.org/c#N")(s)),
    ))),))


def test_iri_with_parentheses_and_percent_is_not_a_comment():
    res = parser(
        "q(x) :- p(x, <http://dbpedia.org/resource/Python_(language)%20>)"
        " % a comment"
    )
    x = Symbol("x")
    iri = Constant("http://dbpedia.org/resource/Python_(language)%20")
    assert res == Union((Implication(Symbol("q")(x), Conjunction((
        Symbol("p")(x, iri),
    ))),))


@pytest.mark.parametrize("text, value", [
    ("'EUR-2'", "EUR-2"),
    ("'lh_G_front.inf'", "lh_G_front.inf"),
    ("\"it's\"", "it's"),
    ("'say \"hi\"'", 'say "hi"'),
    ("'a, b (c) % d'", "a, b (c) % d"),
])
def test_strings_hold_any_character_but_their_quote(text, value):
    x = Symbol("x")
    res = parser(f"q(x) :- p(x, {text})")
    assert res == Union((Implication(Symbol("q")(x), Conjunction((
        Symbol("p")(x, Constant(value)),
    ))),))


def test_prefixed_predicate_names():
    x, n = Symbol("x"), Symbol("n")
    res = parser("q(n) :- pv:name(x, n), rdfs:label (x, n)")
    assert res == Union((Implication(Symbol("q")(n), Conjunction((
        Symbol("pv:name")(x, n), Symbol("rdfs:label")(x, n),
    ))),))


def test_prefixed_names_leave_lambdas_and_rules_alone():
    x, y = Symbol("x"), Symbol("y")
    res = parser("q(x):-p(x)")
    assert res == Union((Implication(Symbol("q")(x), Conjunction((
        Symbol("p")(x),
    ))),))
    res = parser("f(x) := lambda y:y")
    assert isinstance(res.formulas[0], Statement)


def test_uri():
    from rdflib import RDFS

    label = Symbol(name=str(RDFS.label))
    regional_part = Symbol(
        name='http://sig.biostr.washington.edu/fma3.0#regional_part_of'
    )
    x = Symbol('x')
    y = Symbol('y')

    res = parser(f'`{str(label.name)}`(x):-`{str(regional_part.name)}`(x, y)')
    expected_result = Union((
        Implication(
            label(x),
            Conjunction((regional_part(x, y),))
        ),
    ))

    assert res == expected_result


def test_probabilistic_fact():
    A = Symbol('A')
    p = Symbol('p')
    res = parser('p::A(3)')
    assert res == Union((
        Implication(
            ProbabilisticFact(p, A(Constant(3.))),
            Constant(True)
        ),
    ))

    res = parser('0.8::A("a b", 3)')
    assert res == Union((
        Implication(
            ProbabilisticFact(
                Constant(0.8),
                A(Constant("a b"), Constant(3.))
            ),
            Constant(True)
        ),
    ))

    exp = Symbol("exp")
    d = Symbol("d")
    x = Symbol("x")
    B = Symbol("B")
    res = parser("B(x) :: exp(-d / 5.0) :- A(x, d) , (d < 0.8)")
    expected = Union(
        (
            Implication(
                ProbabilisticFact(
                    FunctionApplication(
                        exp,
                        (
                            Constant(truediv)(
                                Constant(mul)(Constant(-1), d), Constant(5.0)
                            ),
                        ),
                    ),
                    B(x),
                ),
                Conjunction((A(x, d), Constant(lt)(d, Constant(0.8)))),
            ),
        )
    )
    assert res == expected


# ── Probabilistic choice syntax (^ and :~:) ──────────────────────────────────


def test_probabilistic_choice_fact_caret():
    A = Symbol('A')
    p = Symbol('p')
    res = parser('p ^ A(3)')
    assert res == Union((
        Implication(
            ProbabilisticChoice(p, A(Constant(3.))),
            Constant(True),
        ),
    ))


def test_probabilistic_choice_fact_tilde():
    A = Symbol('A')
    res = parser('0.8 :~: A("a b", 3)')
    assert res == Union((
        Implication(
            ProbabilisticChoice(
                Constant(0.8),
                A(Constant("a b"), Constant(3.)),
            ),
            Constant(True),
        ),
    ))


def test_probabilistic_choice_rule_caret():
    B = Symbol("B")
    A = Symbol("A")
    x = Symbol("x")
    d = Symbol("d")
    exp = Symbol("exp")
    res = parser("B(x) ^ exp(-d / 5.0) :- A(x, d)")
    expected = Union((
        Implication(
            ProbabilisticChoice(
                FunctionApplication(
                    exp,
                    (Constant(truediv)(
                        Constant(mul)(Constant(-1), d), Constant(5.0)
                    ),),
                ),
                B(x),
            ),
            Conjunction((A(x, d),)),
        ),
    ))
    assert res == expected


def test_probabilistic_choice_rule_tilde():
    B = Symbol("B")
    x = Symbol("x")
    res = parser("B(x) :~: 0.3 :- A(x)")
    expected = Union((
        Implication(
            ProbabilisticChoice(Constant(0.3), B(x)),
            Conjunction((Symbol("A")(x),)),
        ),
    ))
    assert res == expected


def test_condition():
    A = Symbol('A')
    B = Symbol('B')
    C = Symbol('C')
    x = Symbol('x')
    res = parser('C(x) :- A(x) // B(x)')

    expected = Union((
        Implication(
            C(x),
            Condition(A(x), B(x))
        ),
    ))

    assert res == expected

    res = parser('C(x) :- (A(x), B(x)) // B(x)')

    expected = Union((
        Implication(
            C(x),
            Condition(Conjunction((A(x), B(x))), B(x))
        ),
    ))

    assert res == expected

    res = parser('C(x) :- A(x) // (A(x), B(x))')

    expected = Union((
        Implication(
            C(x),
            Condition(A(x), Conjunction((A(x), B(x))))
        ),
    ))

    assert res == expected


def test_existential():
    A = Symbol("A")
    B = Symbol("B")
    C = Symbol("C")
    x = Symbol("x")
    s1 = Symbol("s1")
    s2 = Symbol("s2")

    res = parser("C(x) :- B(x), exists(s1; A(s1))")
    expected = Union(
        (
            Implication(
                C(x), Conjunction((B(x), ExistentialPredicate(s1, A(s1))))
            ),
        )
    )
    assert res == expected

    res = parser("C(x) :- B(x), ∃(s1 st A(s1))")
    assert res == expected

    res = parser("C(x) :- B(x), exists(s1, s2; A(s1), A(s2))")

    expected = Union(
        (
            Implication(
                C(x),
                Conjunction(
                    (
                        B(x),
                        ExistentialPredicate(
                            s2,
                            ExistentialPredicate(
                                s1, Conjunction((A(s1), A(s2)))
                            ),
                        ),
                    )
                ),
            ),
        )
    )

    assert res == expected

    # try :
    #     res = parser("C(x) :- B(x), exists(s1; )")
    # except UnexpectedToken as e:
    #     raise UnexpectedTokenError from e
    with pytest.raises(UnexpectedTokenError):
        res = parser("C(x) :- B(x), exists(s1; )")


@pytest.mark.parametrize("bare, in_parentheses", [
    ("a(z) | b(z)", "(a(z) | b(z))"),
    ("a(z) \N{LOGICAL OR} b(z)", "(a(z) | b(z))"),
    ("a(z), b(z) | c(z)", "((a(z), b(z)) | c(z))"),
    ("a(z) | b(z), c(z)", "(a(z) | (b(z), c(z)))"),
    ("a(z) | z > 3", "(a(z) | (z > 3))"),
    ("a(z) & b(z)", "a(z), b(z)"),
])
def test_an_existential_body_reads_as_a_rule_body(bare, in_parentheses):
    """, binds tighter than |, and no parentheses are needed around it."""
    rule = "C(p) :- PROB[~exists(z; {})] = p"
    assert parser(rule.format(bare)) == parser(rule.format(in_parentheses))


def test_an_existential_with_st_reads_a_disjunction_without_parentheses():
    rule = "C(x) :- B(x), ~exists(z st {})"
    assert parser(rule.format("a(z) | b(z)")) == parser(
        rule.format("(a(z) | b(z))")
    )


def test_existential_body_keeps_negations_and_nested_existentials():
    A = Symbol("A")
    B = Symbol("B")
    C = Symbol("C")
    x = Symbol("x")
    y = Symbol("y")
    z = Symbol("z")

    res = parser("C(x) :- B(x), ~exists(y; A(x, y), ~B(y))")
    expected = Union((
        Implication(
            C(x),
            Conjunction((
                B(x),
                Negation(ExistentialPredicate(
                    y, Conjunction((A(x, y), Negation(B(y))))
                )),
            ))
        ),
    ))
    assert res == expected

    res = parser("C(x) :- B(x), exists(y; A(x, y), exists(z; A(y, z)))")
    expected = Union((
        Implication(
            C(x),
            Conjunction((
                B(x),
                ExistentialPredicate(
                    y,
                    Conjunction((
                        A(x, y), ExistentialPredicate(z, A(y, z))
                    ))
                ),
            ))
        ),
    ))
    assert res == expected

    res = parser("C(x) :- B(x), exists(y; ~A(x, y))")
    expected = Union((
        Implication(
            C(x),
            Conjunction((
                B(x), ExistentialPredicate(y, Negation(A(x, y)))
            ))
        ),
    ))
    assert res == expected


def test_query():
    ans = Symbol("ans")
    B = Symbol("B")
    C = Symbol("C")
    x = Symbol("x")
    y = Symbol("y")
    res = parser("ans(x) :- B(x, y), C(3, y)")
    assert res == Union(
        (Query(ans(x), Conjunction((B(x, y), C(Constant(3), y)))),)
    )


def test_prob_implicit():
    B = Symbol("B")
    C = Symbol("C")
    x = Symbol("x")
    y = Symbol("y")
    res = parser("B(x, PROB, y) :- C(x, y)")
    assert res == Union(
        (Implication(B(x, PROB(x, y), y), Conjunction((C(x, y),))),)
    )


def test_prob_explicit():
    B = Symbol("B")
    C = Symbol("C")
    x = Symbol("x")
    y = Symbol("y")
    res = parser("B(x, PROB(x, y), y) :- C(x, y)")
    assert res == Union(
        (Implication(B(x, PROB(x, y), y), Conjunction((C(x, y),))),)
    )



def test_prob_implicit_in_query():
    """``ans(x, PROB, y)`` is ``ans(x, PROB(x, y), y)``, as for a rule."""
    ans = Symbol("ans")
    C = Symbol("C")
    x = Symbol("x")
    y = Symbol("y")
    res = parser("ans(x, PROB, y) :- C(x, y)")
    assert res == Union(
        (Query(ans(x, PROB(x, y), y), Conjunction((C(x, y),))),)
    )


def test_prob_implicit_in_conditional_query():
    ans = Symbol("ans")
    B = Symbol("B")
    C = Symbol("C")
    x = Symbol("x")
    res = parser("ans(x, PROB) :- B(x) // C(x)")
    assert res.formulas[0].head == ans(x, PROB(x))
    assert res.formulas[0].body == Condition(B(x), C(x))

def test_lambda_definition():
    c = Symbol("c")
    x = Symbol("x")

    res = parser("c := lambda x: x + 1")
    expression = Lambda((x,), FunctionApplication(
        Constant(add), (x, Constant[int](1))
    ))
    expected = Union((
        Statement(c, expression),
    ))
    assert expected == res


def test_lambda_definition_statement():
    c = Symbol("c")
    x = Symbol("x")
    y = Symbol("y")

    res = parser("c(x, y) := x + y")
    expression = Lambda((x, y), FunctionApplication(
        Constant(add), (x, y)
    ))
    expected = Union((
        Statement(c, expression),
    ))
    assert expected == res


def test_lambda_application():
    c = Symbol("c")
    x = Symbol("x")

    res = parser("c := (lambda x: x + 1)(2)")
    expression = FunctionApplication(
        Lambda((x,), FunctionApplication(
            Constant(add), (x, Constant[int](1))
        )),
        (Constant[int](2),)
    )
    expected = Union((
        Statement(c, expression),
    ))
    assert expected == res


def test_command_syntax():
    res = parser('.load_csv(A, "http://myweb/file.csv", B)')
    expected = Union(
        (
            Command(
                Symbol("load_csv"),
                (Symbol("A"), Constant("http://myweb/file.csv"), Symbol("B")),
                (),
            ),
        )
    )
    assert res == expected

    res = parser('.load_csv("http://myweb/file.csv")')
    expected = Union(
        (
            Command(
                Symbol("load_csv"), (Constant("http://myweb/file.csv"),), ()
            ),
        )
    )
    assert res == expected

    res = parser(".load_csv()")
    expected = Union((Command(Symbol("load_csv"), (), ()),))
    assert res == expected

    res = parser('.load_csv(sep=",")')
    expected = Union(
        (Command("load_csv", (), ((Symbol("sep"), Constant(",")),)),)
    )
    assert res == expected

    res = parser('.load_csv(sep=",", header=None, index_col=0)')
    expected = Union(
        (
            Command(
                "load_csv",
                (),
                (
                    (Symbol("sep"), Constant(",")),
                    (Symbol("header"), Symbol("None")),
                    (Symbol("index_col"), Constant(0)),
                ),
            ),
        )
    )
    assert res == expected

    res = parser('.load_csv(A, "http://myweb/file.csv", sep=",", header=None)')
    expected = Union(
        (
            Command(
                "load_csv",
                (Symbol("A"), "http://myweb/file.csv"),
                (
                    (Symbol("sep"), Constant(",")),
                    (Symbol("header"), Symbol("None")),
                ),
            ),
        )
    )
    assert res == expected


# ── New syntax: Aggregation in rule head ─────────────────────────────────────

from nl_core.datalog.expressions import AggregationApplication  # noqa: E402


def test_head_aggregation_in_query():
    """ans(x, count(y)):-body(x, y) → Query with AggregationApplication."""
    res = parser("ans(x, count(y)):-body(x, y)")
    ans = Symbol("ans")
    body = Symbol("body")
    x = Symbol("x")
    y = Symbol("y")

    expected = Union((
        Query(
            ans(x, AggregationApplication(Symbol("count"), (y,))),
            Conjunction((body(x, y),)),
        ),
    ))
    assert res == expected


def test_head_aggregation_in_rule():
    """Non-ans head with aggregation → Implication with AggregationApplication."""
    res = parser("result(x, count(y)):-body(x, y)")
    result = Symbol("result")
    body = Symbol("body")
    x = Symbol("x")
    y = Symbol("y")

    expected = Union((
        Implication(
            result(x, AggregationApplication(Symbol("count"), (y,))),
            Conjunction((body(x, y),)),
        ),
    ))
    assert res == expected


def test_head_aggregation_multiple():
    """Multiple aggregation functions in head args."""
    res = parser("ans(x, count(y), sum(z)):-body(x, y, z)")
    ans = Symbol("ans")
    body = Symbol("body")
    x = Symbol("x")
    y = Symbol("y")
    z = Symbol("z")

    expected = Union((
        Query(
            ans(
                x,
                AggregationApplication(Symbol("count"), (y,)),
                AggregationApplication(Symbol("sum"), (z,)),
            ),
            Conjunction((body(x, y, z),)),
        ),
    ))
    assert res == expected


def test_head_aggregation_mean_std():
    """Mean and std aggregation functions are recognised."""
    res = parser("ans(x, mean(y), std(z)):-body(x, y, z)")

    q = res.formulas[0]
    assert isinstance(q, Query)
    args = q.head.args
    assert isinstance(args[1], AggregationApplication)
    assert args[1].functor == Symbol("mean")
    assert isinstance(args[2], AggregationApplication)
    assert args[2].functor == Symbol("std")


# ── New syntax: PROB head rule ───────────────────────────────────────────────

def test_prob_head_rule_simple():
    """PROB[pred(x)]:-body(x) → Implication with pred as head."""
    res = parser("PROB[p(x)]:-body(x)")
    p = Symbol("p")
    body = Symbol("body")
    x = Symbol("x")

    expected = Union((
        Implication(
            p(x, FunctionApplication(PROB, (x,))),
            Conjunction((body(x),)),
        ),
    ))
    assert res == expected


def test_prob_head_rule_conditional():
    """PROB[pred(x)]:-body(x)//cond(x) → Implication with Condition."""
    res = parser("PROB[p(x)]:-a(x) // b(x)")
    p = Symbol("p")
    a = Symbol("a")
    b = Symbol("b")
    x = Symbol("x")

    expected = Union((
        Implication(
            p(x, FunctionApplication(PROB, (x,))),
            Condition(a(x), b(x)),
        ),
    ))
    assert res == expected


# ── New syntax: PROB body predicate ──────────────────────────────────────────

def test_prob_body_simple():
    """ans(x, p):-PROB[pred(x)]=p desugars to fresh(x, PROB(x)):-pred(x), ans(x,p):-fresh(x,p)."""
    ans = Symbol("ans")
    pred = Symbol("pred")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-PROB[pred(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Conjunction((pred(x),)),
        ),
        Query(
            ans(x, p),
            Conjunction((fresh(x, p),)),
        ),
    ))
    assert res == expected


def test_prob_body_with_filter():
    """ans(x, p):-filter(x) & PROB[pred(x)]=p → fresh rule + query with filter."""
    ans = Symbol("ans")
    filter_ = Symbol("filter")
    pred = Symbol("pred")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-filter(x) & PROB[pred(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Conjunction((pred(x),)),
        ),
        Query(
            ans(x, p),
            Conjunction((filter_(x), fresh(x, p))),
        ),
    ))
    assert res == expected


def test_prob_body_conditional():
    """ans(x, p):-PROB[pred(x) // cond(x)]=p → cond_body added to fresh rule body."""
    ans = Symbol("ans")
    pred = Symbol("pred")
    cond = Symbol("cond")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-PROB[pred(x) // cond(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Condition(pred(x), Conjunction((cond(x),))),
        ),
        Query(
            ans(x, p),
            Conjunction((fresh(x, p),)),
        ),
    ))
    assert res == expected


def test_prob_body_conditional_with_filter():
    """ans(x, p):-filter(x) & PROB[pred(x) // cond(x)]=p → filter + conditional PROB."""
    ans = Symbol("ans")
    filter_ = Symbol("filter")
    pred = Symbol("pred")
    cond = Symbol("cond")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-filter(x) & PROB[pred(x) // cond(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Condition(pred(x), Conjunction((cond(x),))),
        ),
        Query(
            ans(x, p),
            Conjunction((filter_(x), fresh(x, p))),
        ),
    ))
    assert res == expected


# ── New syntax: MARG body predicate ──────────────────────────────────────────

def test_marg_body_simple():
    """ans(x, p):-MARG[pred(x)]=p is the PROB of pred(x), by x."""
    ans = Symbol("ans")
    pred = Symbol("pred")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-MARG[pred(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Conjunction((pred(x),)),
        ),
        Query(
            ans(x, p),
            Conjunction((fresh(x, p),)),
        ),
    ))
    assert res == expected


def test_marg_body_conjunction():
    """ans(x, y, p):-MARG[pred1(x) & pred2(y)]=p → fresh extracts union of vars."""
    ans = Symbol("ans")
    pred1 = Symbol("pred1")
    pred2 = Symbol("pred2")
    x = Symbol("x")
    y = Symbol("y")
    p = Symbol("p")
    res = parse_translated("ans(x, y, p):-MARG[pred1(x) & pred2(y)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, y, FunctionApplication(PROB, (x, y))),
            Conjunction((pred1(x), pred2(y))),
        ),
        Query(
            ans(x, y, p),
            Conjunction((fresh(x, y, p),)),
        ),
    ))
    assert res == expected


def test_marg_body_with_filter():
    """ans(x, p):-filter(x) & MARG[pred(x)]=p → mixed query with fresh rule."""
    ans = Symbol("ans")
    filter_ = Symbol("filter")
    pred = Symbol("pred")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-filter(x) & MARG[pred(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Conjunction((pred(x),)),
        ),
        Query(
            ans(x, p),
            Conjunction((filter_(x), fresh(x, p))),
        ),
    ))
    assert res == expected


def test_marg_body_conditional():
    """ans(x, p):-MARG[pred(x) // cond(x)]=p → cond_body added to fresh rule body."""
    ans = Symbol("ans")
    pred = Symbol("pred")
    cond = Symbol("cond")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-MARG[pred(x) // cond(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Condition(pred(x), Conjunction((cond(x),))),
        ),
        Query(
            ans(x, p),
            Conjunction((fresh(x, p),)),
        ),
    ))
    assert res == expected


def test_marg_body_conditional_with_filter():
    """ans(x, p):-filter(x) & MARG[pred(x) // cond(x)]=p → filter + conditional MARG."""
    ans = Symbol("ans")
    filter_ = Symbol("filter")
    pred = Symbol("pred")
    cond = Symbol("cond")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-filter(x) & MARG[pred(x) // cond(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Condition(pred(x), Conjunction((cond(x),))),
        ),
        Query(
            ans(x, p),
            Conjunction((filter_(x), fresh(x, p))),
        ),
    ))
    assert res == expected


# ── | is a disjunction, // the only conditioning separator ─────────────────

@pytest.mark.parametrize("operator", ["PROB", "MARG"])
def test_body_pipe_is_a_disjunction_not_a_condition(operator):
    """PROB[(pred(x) | cond(x))] = p is the probability of the disjunction
    pred(x) | cond(x); a condition is written PROB[pred(x) // cond(x)]."""
    pred = Symbol("pred")
    cond = Symbol("cond")
    x = Symbol("x")
    res = parse_translated(f"ans(x, p):-{operator}[(pred(x) | cond(x))]=p")

    fml = res.formulas[0]
    assert isinstance(fml, Implication)
    assert fml.antecedent == Disjunction((pred(x), cond(x)))


@pytest.mark.parametrize("program", [
    "ans(p) :- PROB[a(x) {bar} b(x)] = p",
    "ans(p) :- PROB[a(x), b(x) {bar} (b(x), c(x))] = p",
    "ans(p) :- PROB[a(x) // b(x) {bar} c(x)] = p",
    "ans(p) :- PROB[COUNT(x; a(x) {bar} b(x)) >= 2] = p",
    "ans(p) :- PROB[COUNT(x; a(x)) >= 2 // b(x) {bar} c(x)] = p",
    "ans(p) :- MARG[a(x) {bar} b(x)] = p",
    "ans(e) :- EXPECT[x; a(x) {bar} b(x)] = e",
    "ans(e) :- EXPECT_NORM[x; a(x) // b(x) {bar} c(x)] = e",
    "ans(r) :- REL_RISK[a(1) {bar} b(1) // c(1)] = r",
    "PROB[a(x) // b(x) {bar} c(x)] :- d(x)",
    "MARG[a(x) {bar} b(x)] :- d(x)",
    "PROB[a(x) {bar} b(x)] :- d(x)",
    "PROB[a(x) {bar} b(x) // c(x)] :- d(x)",
    "ans(r) :- REL_RISK[a(x) {bar} b(x)] = r",
])
@pytest.mark.parametrize("bar", ["|", "\N{LOGICAL OR}"])
def test_a_disjunction_in_brackets_needs_parentheses(program, bar):
    """A bare | in PROB[...] could be read as 'given', which is //."""
    code = program.format(bar=bar)
    with pytest.raises(ParserError, match=r"PROB\[\(a\(x\) \| b") as error:
        parser(code)
    assert (error.value.line, error.value.column) == (1, code.rindex(bar) + 1)


@pytest.mark.parametrize("program", [
    "ans(e) :- EXPECT[x {bar} a(x)] = e",
    "ans(e) :- EXPECT_NORM[x {bar} a(x) // b(x)] = e",
    "ans(e) :- EXPECT[COUNT(x {bar} a(x, y))] = e",
    "ans(p) :- PROB[COUNT(x {bar} a(x)) >= 2] = p",
])
@pytest.mark.parametrize("bar", ["|", "\N{LOGICAL OR}"])
def test_the_event_of_a_value_or_a_count_does_not_follow_a_bar(program, bar):
    """It follows a semicolon, as in EXPECT[x; a(x)]: | is only a
    disjunction."""
    code = program.format(bar=bar)
    with pytest.raises(UnexpectedTokenError) as error:
        parser(code)
    cause = error.value.__cause__
    assert (cause.line, cause.column) == (1, code.index(bar) + 1)
    assert "SEMICOLON" in cause.expected


@pytest.mark.parametrize("program, form", [
    ("ans(e) :- EXPECT[x // a(x)] = e", "EXPECT[x; a(x) // b(y)] = e"),
    ("ans(e) :- EXPECT_NORM[x // a(x) // b(y)] = e",
     "EXPECT[x; a(x) // b(y)] = e"),
    ("ans(e) :- EXPECT[COUNT(x) // a(x)] = e",
     "EXPECT[COUNT(x; a(x)) // b(y)] = e"),
    ("ans(e) :- EXPECT[COUNT(x) // a(x) // b(y)] = e",
     "EXPECT[COUNT(x; a(x)) // b(y)] = e"),
    ("ans(p) :- PROB[COUNT(x) >= 2 // a(x)] = p",
     "PROB[COUNT(x; a(x)) >= 2 // b(y)] = p"),
    ("ans(p) :- PROB[2 <= COUNT(x) // a(x) // b(y)] = p",
     "PROB[COUNT(x; a(x)) >= 2 // b(y)] = p"),
    ("ans(p) :- PROB[COUNT(x) >= 3 // a(x) // COUNT(x) >= 1 // a(x)] = p",
     "PROB[COUNT(x; a(x)) >= 2 // b(y)] = p"),
    ("ans(p) :- PROB[COUNT(x) >= 2; a(x)] = p",
     "PROB[COUNT(x; a(x)) >= 2 // b(y)] = p"),
    ("ans(e) :- EXPECT[COUNT(x); a(x)] = e",
     "EXPECT[COUNT(x; a(x)) // b(y)] = e"),
])
def test_an_event_after_the_separator_is_refused(program, form):
    """// is always followed by what is known: the event would be read as
    such."""
    with pytest.raises(NeuroLangFrontendException, match=re.escape(form)):
        parser(program)


@pytest.mark.parametrize("rule", [
    "ans(PROB * 2) :- p(x)",
    "ans(x, 1 - PROB) :- p(x) // q(x)",
    "ans(x, PROB, PROB) :- p(x)",
    "h(x, PROB * 2) :- p(x) | q(x)",
    "ans(max(PROB)) :- p(x)",
    "ans(x, PROB * u) :- PROB[p(x)] = u",
])
def test_a_value_computed_from_the_prob_of_a_head_is_refused(rule):
    """The error says to compute it in the body, not that PROB is unbound."""
    with pytest.raises(ParserError, match=r"PROB\[p\(x\)\] = u") as error:
        parser(f"a(x) :- b(x)\n{rule}")
    assert (error.value.line, error.value.column) == (2, rule.index(":-") + 1)


def test_a_variable_named_prob_may_be_computed_with():
    PROB_ = Symbol("PROB")
    h, d, x = Symbol("h"), Symbol("d"), Symbol("x")
    assert parser("h(x, max(PROB)) :- d(x, PROB)") == Union((Implication(
        h(x, AggregationApplication(Symbol("max"), (PROB_,))),
        Conjunction((d(x, PROB_),)),
    ),))


def test_disjunction():
    A = Symbol('A')
    B = Symbol('B')
    C = Symbol('C')
    x = Symbol('x')
    expected = Union((Implication(C(x), Disjunction((A(x), B(x)))),))

    assert parser('C(x) :- A(x) | B(x)') == expected
    assert parser('C(x) :- A(x) \N{LOGICAL OR} B(x)') == expected
    assert parser('C(x) :- (A(x) | B(x))') == expected
    assert parser('ans(x) :- A(x) | B(x)') == Union((
        Query(Symbol('ans')(x), Disjunction((A(x), B(x)))),
    ))


def test_disjunction_conjunction_binds_tighter():
    A = Symbol('A')
    B = Symbol('B')
    C = Symbol('C')
    D = Symbol('D')
    x = Symbol('x')

    res = parser('C(x) :- A(x), B(x) | D(x)')
    assert res == Union((Implication(
        C(x), Disjunction((Conjunction((A(x), B(x))), D(x)))
    ),))

    res = parser('C(x) :- (A(x) | B(x)), D(x)')
    assert res == Union((Implication(
        C(x), Conjunction((Disjunction((A(x), B(x))), D(x)))
    ),))

    res = parser('C(x) :- (A(x), B(x)), D(x)')
    assert res == Union((Implication(
        C(x), Conjunction((A(x), B(x), D(x)))
    ),))


def test_disjunction_of_negations_comparisons_and_disjunctions():
    A = Symbol('A')
    B = Symbol('B')
    C = Symbol('C')
    D = Symbol('D')
    E = Symbol('E')
    x = Symbol('x')
    res = parser(
        'C(x) :- A(x), '
        '(~B(x) | (x < 3) | (D(x) \N{LOGICAL OR} ~(E(x))) | (D(x), E(x)))'
    )

    assert res == Union((Implication(
        C(x),
        Conjunction((
            A(x),
            Disjunction((
                Negation(B(x)),
                Constant(lt)(x, Constant(3)),
                Disjunction((D(x), Negation(E(x)))),
                Conjunction((D(x), E(x))),
            )),
        )),
    ),))


def test_negation_sign():
    A = Symbol('A')
    B = Symbol('B')
    C = Symbol('C')
    x = Symbol('x')
    expected = Union((
        Implication(C(x), Conjunction((A(x), Negation(B(x))))),
    ))

    assert parser('C(x) :- A(x), \N{NOT SIGN}B(x)') == expected
    assert parser('C(x) :- A(x), \N{NOT SIGN}(B(x))') == expected


class _WithoutTrivialOperations(
    RemoveTrivialOperationsMixin, ExpressionWalker
):
    """(φ) is φ, also where the parser reads it as ⋀(φ)."""


@pytest.mark.parametrize("comparison", [
    "x > 1", "x != y", "x - y > 1", "x == y - z - 1", "x - 1 == y",
    "x * y + z <= 0", "f(x) >= y", "x == 'a'", "'a' == x",
])
@pytest.mark.parametrize("body", [
    "a(x, y, z), {}", "{}, a(x, y, z)", "a(x, y, z) & {}",
    "a(x, y, z), exists(w; b(w), {})",
])
def test_comparison_without_parentheses(body, comparison):
    bare, parenthesised = (
        _WithoutTrivialOperations().walk(parser("c(x) :- " + body.format(c)))
        for c in (comparison, f"({comparison})")
    )

    assert bare == parenthesised


def test_disjunction_conditioned():
    A = Symbol('A')
    B = Symbol('B')
    C = Symbol('C')
    D = Symbol('D')
    x = Symbol('x')
    res = parser('C(x) :- (A(x) | B(x)) // D(x)')

    assert res == Union((Implication(
        C(x), Condition(Disjunction((A(x), B(x))), D(x))
    ),))


def test_disjunction_in_a_condition_needs_parentheses():
    with pytest.raises(UnexpectedTokenError):
        parser('C(x) :- A(x) | B(x) // D(x)')


@pytest.mark.parametrize("body", [
    "PROB[a(x)] = p",
    "MARG[a(x), b(x) // c(x)] = p",
    "PROB[(a(x) | b(x)) // (c(y) | d(y))] = p",
    "PROB[event] = p",
    *(
        f"PROB[COUNT(x; (a(x) | b(x))) {comparison} 2 // c(y)] = p"
        for comparison in ("==", "!=", "<", "<=", ">", ">=")
    ),
    "PROB[COUNT(x; a(x)) >= 2 // COUNT(x; a(x)) == 1] = p",
    "REL_RISK[(a(x) | b(x)) // c(y), d(y)] = p",
    "EXPECT[COUNT(x; a(x))] = p",
])
def test_events_pretty_printer_round_trip(body):
    program = parser(f"q(p) :- {body}")

    printed = DatalogPrettyPrinter().walk(program.formulas[0])

    assert parser(printed) == program


@pytest.mark.parametrize("comparison, swapped", [
    ("<", ">"), ("<=", ">="), (">", "<"), (">=", "<="), ("==", "=="),
    ("!=", "!="),
])
@pytest.mark.parametrize("body", [
    "PROB[{}] = p",
    "PROB[{} // c(y)] = p",
    "PROB[COUNT(x; a(x)) >= 2 // {}] = p",
])
def test_count_on_either_side_of_the_comparison(body, comparison, swapped):
    assert parser("q(p) :- " + body.format(f"2 {comparison} COUNT(x; a(x))")) == (
        parser("q(p) :- " + body.format(f"COUNT(x; a(x)) {swapped} 2"))
    )


@pytest.mark.parametrize("term, printed", [
    ("x * (x - 1)", "x \u00d7 (x \u2212 1)"),
    ("x - (x - 1) - 1", "x \u2212 (x \u2212 1) \u2212 1"),
    ("(x + 1) / x + x ** 2", "(x + 1) \u00f7 x + x ** 2"),
    ("(x ** 2) ** (x ** 2)", "(x ** 2) ** x ** 2"),
    ("(-2) ** x", "(-2) ** x"),
    ("(x, x - 1)", "(x, x \u2212 1)"),
])
def test_terms_are_printed_as_they_are_read(term, printed):
    rule = parser(f"ans(y) :- t(x), y == {term}.").formulas[0]

    assert DatalogPrettyPrinter().walk(rule).endswith(f"y = {printed}")
    assert datalog_renderer()(rule).endswith(f"y = {printed}")


def _minus(expression):
    return Constant(mul)(Constant(-1), expression)


@pytest.mark.parametrize("term, expected", [
    ("-x ** 2", _minus(Constant(pow)(Symbol("x"), Constant(2)))),
    ("-2 ** x", _minus(Constant(pow)(Constant(2), Symbol("x")))),
    ("x ** 3 ** 2", Constant(pow)(
        Symbol("x"), Constant(pow)(Constant(3), Constant(2))
    )),
    ("2 ** -x ** 2", Constant(pow)(
        Constant(2), _minus(Constant(pow)(Symbol("x"), Constant(2)))
    )),
    ("-(x + 1)", _minus(Constant(add)(Symbol("x"), Constant(1)))),
])
def test_powers_and_minus_group_as_in_python(term, expected):
    rule = parser(f"q(x) :- t({term})").formulas[0]

    assert rule.antecedent == Conjunction((Symbol("t")(expected),))


@pytest.mark.parametrize("term", [
    "-x ** 2", "(-x) ** 2", "(-2) ** x", "x ** 3 ** 2", "(x ** 3) ** 2",
    "2 ** -1", "-(x + 1)",
])
def test_powers_pretty_printer_round_trip(term):
    program = parser(f"q(y) :- t(x), y == {term}")

    printed = DatalogPrettyPrinter().walk(program.formulas[0])

    # the printer writes its operators for reading
    typed = printed.translate(str.maketrans({
        "=": "==", "\u00d7": "*", "\u2212": "-"
    }))
    assert parser(typed) == program


def _clause(head, *body):
    return Union((Implication(head, Conjunction(body)),))


_p, _q, _t, _x = Symbol("p"), Symbol("q"), Symbol("t"), Symbol("x")


@pytest.mark.parametrize("program, expected", [
    ("p(-1).", Union((Fact(_p(Constant(-1))),))),
    ("q(x) :- t(x, -1).", _clause(_q(_x), _t(_x, Constant(-1)))),
    ("q(x) :- t(x), x > -1.", _clause(
        _q(_x), _t(_x), Constant(gt)(_x, Constant(-1))
    )),
    ("q(x) :- t(x), x > -1.5.", _clause(
        _q(_x), _t(_x), Constant(gt)(_x, Constant(-1.5))
    )),
    ("q((-1, 2)).", Union((
        Fact(_q(Constant((Constant(-1), Constant(2))))),
    ))),
    ("0.5::p(-1, -2.5).", Union((Implication(
        ProbabilisticFact(Constant(0.5), _p(Constant(-1), Constant(-2.5))),
        Constant(True),
    ),))),
    ("0.5 ^ p(-1, -2.5).", Union((Implication(
        ProbabilisticChoice(Constant(0.5), _p(Constant(-1), Constant(-2.5))),
        Constant(True),
    ),))),
    ("p(x, -1) ^ 0.5 :- t(x).", _clause(
        ProbabilisticChoice(Constant(0.5), _p(_x, Constant(-1))), _t(_x)
    )),
])
def test_negative_number_is_a_constant(program, expected):
    assert parser(program) == expected


def test_built_tuple_is_printed_as_a_tuple():
    built = Constant(as_tuple)(Symbol("x"), Symbol("y"))

    assert DatalogPrettyPrinter().walk(built) == "(x, y)"
    assert datalog_renderer()(built) == "(x, y)"


def test_disjunction_pretty_printer_round_trip():
    program = parser(
        'C(x) :- A(x), (B(x, "a") | ~D(x) | (D(x), E(x, 1)))\n'
        'F(x) :- A(x) | ~B(x, "b"), (E(x, 2) | E(x, 3))\n'
        'ans(x) :- (A(x) | (B(x, "a") | D(x))), E(x, 1)\n'
        'G(x) :- (A(x) | B(x, "a")) // D(x)\n'
    )
    printed = "\n".join(
        DatalogPrettyPrinter().walk(rule) for rule in program.formulas
    )

    assert parser(printed) == program


@pytest.mark.parametrize("operator", ["PROB", "MARG"])
def test_body_conditional_in_parentheses(operator):
    """PROB[(a, (x < y)) // (b, c)] = p is PROB[a, (x < y) // b, c] = p, as
    (a, (x < y)) // (b, c) is a rule's condition."""
    bare = parse_translated(
        f"ans(x, y, p):-{operator}[a(x, s), a(y, s), (x < y) "
        "// b(s), c(s)]=p"
    )
    for program in (
        f"ans(x, y, p):-{operator}[(a(x, s), a(y, s), (x < y)) "
        "// (b(s), c(s))]=p",
        f"ans(x, y, p):-{operator}[(a(x, s), a(y, s), (x < y)) "
        "// b(s), c(s)]=p",
        f"ans(x, y, p):-{operator}[a(x, s), a(y, s), (x < y) "
        "// (b(s), c(s))]=p",
    ):
        res = parse_translated(program)
        assert res.formulas[0].antecedent == bare.formulas[0].antecedent


@pytest.mark.parametrize("head", [
    "MARG[h(x)]",
    "MARG[h(x), g(x)]",
    "MARG[h(x) // q(x)]",
    "MARG[(h(x), g(x)) // (q(x), r(x))]",
    "PROB[h(x) // q(x)]",
    "PROB[h(x), g(x) // q(x)]",
    "SUCC[h(x)]",
    "PROB[h(x), g(x)]",
    "PROB[(h(x) | g(x))]",
    "PROB[~h(x)]",
    "PROB[exists(y; h(y))]",
    "PROB[x > 1]",
    "PROB[True]",
    "PROB[PROB[h(x)] = u]",
])
@pytest.mark.parametrize("body", ["p(x)", "p(x) // q(x)"])
def test_only_the_prob_of_an_atom_is_accepted_in_a_head(head, body):
    """The error says what to write, at the // of the head or its :-."""
    rule = f"{head} :- {body}"
    with pytest.raises(ParserError) as error:
        parser(f"a(x) :- b(x)\n{rule}")
    assert "PROB[h(x)] :- p(x)" in str(error.value)
    assert "h(x, PROB(x)) :- p(x) // q(x)" in str(error.value)
    column = rule.index("//" if "//" in head else ":-") + 1
    assert (error.value.line, error.value.column) == (2, column)


def test_several_atoms_in_a_head_are_refused_with_one_rule_each():
    with pytest.raises(ParserError, match="one rule for each atom"):
        parser("MARG[h(x), g(x)] :- p(x)")


def test_the_atom_of_a_prob_head_may_be_in_parentheses():
    assert parser("PROB[(h(x))] :- p(x)") == parser("PROB[h(x)] :- p(x)")


# ── Negation and Existential inside PROB body ─────────────────────────────────

def test_prob_body_negation():
    """ans(x, p):-PROB[~pred(x)]=p — Negation inside PROB body."""
    ans = Symbol("ans")
    pred = Symbol("pred")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-PROB[~pred(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Conjunction((Negation(pred(x)),)),
        ),
        Query(
            ans(x, p),
            Conjunction((fresh(x, p),)),
        ),
    ))
    assert res == expected


def test_prob_body_negation_conditional():
    """ans(x, p):-PROB[~pred(x) // cond(x)]=p — Negation with conditioning."""
    ans = Symbol("ans")
    pred = Symbol("pred")
    cond = Symbol("cond")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-PROB[~pred(x) // cond(x)]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Condition(Negation(pred(x)), Conjunction((cond(x),))),
        ),
        Query(
            ans(x, p),
            Conjunction((fresh(x, p),)),
        ),
    ))
    assert res == expected


def test_prob_body_existential():
    """ans(x, p):-PROB[exists(Y; pred(x, Y))]=p — Existential inside PROB body."""
    ans = Symbol("ans")
    pred = Symbol("pred")
    x = Symbol("x")
    p = Symbol("p")
    res = parse_translated("ans(x, p):-PROB[exists(Y; pred(x, Y))]=p")

    fresh = res.formulas[0].consequent.functor
    assert fresh.is_fresh

    # ExistentialPredicate(head=Y, body=pred(x, Y))
    expected = Union((
        Implication(
            fresh(x, FunctionApplication(PROB, (x,))),
            Conjunction((
                ExistentialPredicate(Symbol("Y"), pred(x, Symbol("Y"))),
            )),
        ),
        Query(
            ans(x, p),
            Conjunction((fresh(x, p),)),
        ),
    ))
    assert res == expected


# ── New syntax: SUCC body predicate (no-op) ──────────────────────────────────

def test_succ_body_noop():
    """SUCC[...]=p is treated as a no-op (removed from body)."""
    ans = Symbol("ans")
    x = Symbol("x")
    res = parser("ans(x):-SUCC[anything]=p")
    expected = Union((
        Query(ans(x), Constant(True)),
    ))
    assert res == expected


def test_succ_body_with_filter():
    """SUCC with other atoms: SUCC is removed, rest stays."""
    ans = Symbol("ans")
    filter_ = Symbol("filter")
    x = Symbol("x")
    p = Symbol("p")
    res = parser("ans(x, p):-filter(x) & SUCC[anything]=p")
    expected = Union((
        Query(
            ans(x, p),
            Conjunction((filter_(x),)),
        ),
    ))
    assert res == expected


# ── Preprocessing: % comments ────────────────────────────────────────────────

def test_percent_comment_stripping():
    """% comments are stripped before parsing."""
    ans = Symbol("ans")
    body = Symbol("body")
    x = Symbol("x")
    res = parser("ans(x):-body(x) % this is a comment")
    expected = Union((
        Query(
            ans(x),
            Conjunction((body(x),)),
        ),
    ))
    assert res == expected


@pytest.mark.parametrize("comment", [
    "", " % a comment", " % an unbalanced ` backtick", "% `c%d`(2)",
])
def test_percent_in_a_name_in_backticks_is_not_a_comment(comment):
    res = parser("`a%b`(1)" + comment)
    assert res == Union((Fact(Symbol("a%b")(Constant(1))),))


def test_backtick_in_a_string_does_not_quote_a_percent():
    res = parser("a('`', 1) % the ` is of no name")
    assert res == Union((Fact(Symbol("a")(Constant("`"), Constant(1))),))


def test_percent_comment_full_line():
    """Full-line % comments are stripped."""
    ans = Symbol("ans")
    body = Symbol("body")
    x = Symbol("x")
    res = parser("% full line comment\nans(x):-body(x)")
    expected = Union((
        Query(
            ans(x),
            Conjunction((body(x),)),
        ),
    ))
    assert res == expected


# ── Preprocessing: trailing dots ─────────────────────────────────────────────

def test_trailing_dot_stripping():
    """Prolog-style trailing dots are stripped before parsing."""
    ans = Symbol("ans")
    body = Symbol("body")
    x = Symbol("x")
    res = parser("ans(x):-body(x).")
    expected = Union((
        Query(
            ans(x),
            Conjunction((body(x),)),
        ),
    ))
    assert res == expected


# ── Wildcard: _ ──────────────────────────────────────────────────────────────

def test_underscore_wildcard():
    """_ is treated as an anonymous wildcard (fresh Symbol like ...)."""
    res = parser("A(x):-B(x, _)")
    fresh_arg = res.formulas[0].antecedent.formulas[0].args[1]
    assert isinstance(fresh_arg, Symbol)
    assert res == Union((
        Implication(
            Symbol("A")(Symbol("x")),
            Conjunction((Symbol("B")(Symbol("x"), fresh_arg),)),
        ),
    ))



def test_underscore_in_a_negation_or_a_disjunct_is_quantified_there():
    """``~B(x, _)`` is ``~∃y B(x, y)``, and a disjunct ``D(x, _)`` is
    ``∃y D(x, y)``: the anonymous variable is not a variable of the rule,
    which would make it unsafe."""
    x = Symbol("x")
    res = parser("A(x) :- C(x), ~B(x, _)").formulas[0].antecedent
    negation = res.formulas[1]
    assert isinstance(negation, Negation)
    exists = negation.formula
    assert isinstance(exists, ExistentialPredicate)
    assert exists.body == Symbol("B")(x, exists.head)

    res = parser("A(x) :- C(x), (B(x) | D(x, _))").formulas[0].antecedent
    disjunction = res.formulas[1]
    assert disjunction.formulas[0] == Symbol("B")(x)
    exists = disjunction.formulas[1]
    assert isinstance(exists, ExistentialPredicate)
    assert exists.body == Symbol("D")(x, exists.head)

    res = parser("A(x) :- B(x, _)").formulas[0].antecedent
    assert not isinstance(res.formulas[0], ExistentialPredicate)

# ── AGGREGATE body syntax ──────────────────────────────────────────────────────

def test_agg_body_simple():
    """
    AGGREGATE[group](body @ count(var)) = result
    → Implication with AggregationApplication in head args.
    """
    res = parse_translated(
        "study_count(r, c) :-"
        " AGGREGATE[r](reported_activation(s, x, y, z)"
        " & voxel_in_region(x, y, z, r) @ count(s)) = c"
    )
    fml = res.formulas[0]
    assert isinstance(fml, Implication)
    head_args = fml.consequent.args
    assert len(head_args) == 2
    assert head_args[0] == Symbol("r")
    assert isinstance(head_args[1], AggregationApplication)
    assert head_args[1].functor == Symbol("count")
    assert head_args[1].args == (Symbol("s"),)
    assert isinstance(fml.antecedent, Conjunction)
    assert len(fml.antecedent.formulas) == 2


def test_agg_body_empty_group():
    """AGGREGATE[()] — empty group desugars into fresh predicate + main rule."""
    res = parse_translated("avg_w(m) :- AGGREGATE[()](weights(w) @ mean(w)) = m")
    assert len(res.formulas) == 2
    fresh_fml = res.formulas[0]
    main_fml = res.formulas[1]
    assert isinstance(fresh_fml, Implication)
    assert isinstance(main_fml, Implication)
    fresh_args = fresh_fml.consequent.args
    assert len(fresh_args) == 1
    assert fresh_args[0] == AggregationApplication(
        Symbol("mean"), (Symbol("w"),)
    )


def test_agg_body_single_predicate():
    """AGGREGATE with a single body atom (no conjunction), empty group."""
    res = parse_translated("max_v(m) :- AGGREGATE[()](value(v) @ max(v)) = m")
    assert len(res.formulas) == 2
    fresh_fml = res.formulas[0]
    assert isinstance(fresh_fml, Implication)
    fresh_args = fresh_fml.consequent.args
    assert len(fresh_args) == 1
    assert fresh_args[0] == AggregationApplication(
        Symbol("max"), (Symbol("v"),)
    )
    assert isinstance(fresh_fml.antecedent, Conjunction)
    assert len(fresh_fml.antecedent.formulas) == 1


def test_agg_body_mixed_disjunction_refused():
    """AGGREGATE body does NOT support disjunction (;) —parser-level restriction."""
    with pytest.raises(Exception):
        parser(
            "bad(r, c) :-"
            " AGGREGATE[r](p(r) ; q(r) @ count(s)) = c"
        )


# ── CHOICE statement ────────────────────────────────────────────────────────────
# CHOICE syntax ({ }) is not yet implemented — tests removed pending
# the grammar+lexer changes required to support curly-brace terminals.


@pytest.fixture
def fresh_grammar(tmp_path, monkeypatch):
    """Compile the grammar again, with its cache file in ``tmp_path``."""
    from nl_expr.config import config

    monkeypatch.setitem(config["PARSER"], "grammar_cache_dir", str(tmp_path))
    monkeypatch.setitem(config["PARSER"], "grammar_cache", "True")
    standard_syntax.compiled_grammar.cache_clear()
    yield tmp_path
    standard_syntax.compiled_grammar.cache_clear()


def test_grammar_cache_is_written_then_loaded(fresh_grammar):
    code = "A(x, PROB) :- B(x, y) & ~C(y)\n%% doc\nE(x) :- F(x)"
    expected = parser(code)
    cache = fresh_grammar / "datalog_grammar.lark"
    assert cache.exists()
    assert list(fresh_grammar.iterdir()) == [cache]

    standard_syntax.compiled_grammar.cache_clear()
    loaded = standard_syntax.compiled_grammar()
    assert loaded.options.propagate_positions
    assert parser(code) == expected
    with pytest.raises(NeuroLangException):
        parser("A(x :- B(x)")


def test_grammar_cache_off(fresh_grammar):
    from nl_expr.config import config

    config["PARSER"]["grammar_cache"] = "False"
    parser("A(x) :- B(x)")
    assert list(fresh_grammar.iterdir()) == []


def test_grammar_cache_ignores_a_directory_others_can_write(fresh_grammar):
    fresh_grammar.chmod(0o777)
    assert standard_syntax._grammar_cache_file() is None
    parser("A(x) :- B(x)")
    assert list(fresh_grammar.iterdir()) == []


@pytest.mark.parametrize("program", [
    "(d(x)) -: c(x)",
    "(d(x), (x > 1)) -: has(x, z)",
    "0.3::p('a')",
    "0.3 ^ p('a')\n0.7 ^ p('b')",
    "h(x) ^ w :- d(x, w)",
    "p('a', 3)\nq(x) :- p(x, y)",
    r"p('a\b', 'x\\d')",
    "c := 3",
    "f(x) := x + 1",
    "h(x) :: w :- d(x, w)",
    "ans(x, PROB) :- p(x) // q(x)",
])
def test_a_printed_program_is_read_back(program):
    parsed = parser(program)
    assert parser(DatalogPrettyPrinter().walk(parsed)) == parsed
