"""Programs of several queries, ``ans[name](...) :- ...``, solved together."""
import pytest

from nl_expr.exceptions import (
    ForbiddenExpressionError,
    NeuroLangException,
)
from nl_core.probabilistic.exceptions import ForbiddenConditionalQueryNoProb

from ...frontend import NeurolangDL
from ...frontend.probabilistic_frontend import NeurolangPDL

PATHS = """
path(x, y) :- edge(x, y)
path(x, y) :- path(x, z), edge(z, y)
"""


def rows(answer):
    """Return the sorted rows of an answer."""
    return sorted(map(tuple, answer.as_pandas_dataframe().values.tolist()))


@pytest.fixture(params=[NeurolangDL, NeurolangPDL])
def nl(request):
    nl = request.param()
    nl.add_tuple_set([(1, 2), (2, 3), (3, 4), (4, 5)], name="edge")
    return nl


@pytest.fixture
def pdl():
    nl = NeurolangPDL()
    nl.add_tuple_set([(1, 2), (2, 3), (3, 4), (4, 5)], name="edge")
    nl.add_probabilistic_facts_from_tuples(
        [(0.3, 1), (0.6, 2), (0.9, 3)], name="P"
    )
    return nl


class TestSeveralQueries:
    def test_the_answers_by_name(self, nl):
        answers = nl.execute_datalog_program(PATHS + """
            ans[from1](y) :- path(1, y)
            ans[from3](y) :- path(3, y)
            ans[direct](x, y) :- path(x, y), edge(x, y)
        """)
        assert list(answers) == ["from1", "from3", "direct"]
        assert rows(answers["from1"]) == [(2,), (3,), (4,), (5,)]
        assert rows(answers["from3"]) == [(4,), (5,)]
        assert rows(answers["direct"]) == [(1, 2), (2, 3), (3, 4), (4, 5)]
        assert answers["from1"].columns == ("y",)

    def test_a_query_alone_is_not_a_dict(self, nl):
        answer = nl.execute_datalog_program(
            PATHS + "ans[from3](y) :- path(3, y)"
        )
        assert rows(answer) == [(4,), (5,)]

    def test_the_unnamed_query_is_named_ans(self, nl):
        answers = nl.execute_datalog_program(PATHS + """
            ans(y) :- path(4, y)
            ans[from3](y) :- path(3, y)
        """)
        assert list(answers) == ["ans", "from3"]
        assert rows(answers["ans"]) == [(5,)]

    @pytest.mark.parametrize("queries", [
        "ans[a](x) :- edge(x, y)\nans[a](y) :- edge(x, y)",
        "ans(x) :- edge(x, y)\nans(y) :- edge(x, y)",
    ])
    def test_two_queries_cannot_share_a_name(self, nl, queries):
        with pytest.raises(NeuroLangException, match="more than one query"):
            nl.execute_datalog_program(queries)

    def test_the_rules_of_the_program_are_kept(self, nl):
        nl.execute_datalog_program(PATHS + """
            ans[a](y) :- path(1, y)
            ans[b](y) :- path(2, y)
        """)
        answer = nl.execute_datalog_program("ans(y) :- path(3, y)")
        assert rows(answer) == [(4,), (5,)]

    def test_an_unbound_variable_is_reported(self, nl):
        with pytest.raises(
            NeuroLangException, match="consequent|nbound|of the head"
        ):
            nl.execute_datalog_program(
                "ans[a](x) :- edge(x, y)\nans[b](z) :- edge(x, y)"
            )

    @pytest.mark.parametrize("option", ["show_rewritten", "dry_run"])
    def test_the_rewritten_program_of_all_the_queries(
        self, nl, capsys, option
    ):
        answers = nl.execute_datalog_program(PATHS + """
            ans[from1](y) :- path(1, y)
            ans[from3](y) :- path(3, y)
        """, **{option: True})
        out = capsys.readouterr().out
        assert out.count("── rewritten program ──") == 1
        assert out.count("magic_path^bf_0(") >= 2
        assert (answers is None) == (option == "dry_run")

    def test_the_plans_are_those_of_each_query(self, nl, capsys):
        nl.execute_datalog_program(PATHS + """
            ans[from1](y) :- path(1, y)
            ans[from3](y) :- path(3, y)
        """, show_ra=True)
        out = capsys.readouterr().out
        assert "── from1 ──" in out and "── from3 ──" in out

    def test_boolean_queries(self, nl):
        answers = nl.execute_datalog_program(
            "ans[some]() :- edge(x, 2)\nans[none]() :- edge(x, 1)"
        )
        assert answers == {"some": True, "none": False}


class TestSharing:
    """The queries are solved as one: what they share is computed once."""

    def test_one_chase_computes_the_shared_predicate_once(
        self, nl, monkeypatch
    ):
        chases = []
        build = nl.chase_class.build_chase_solution

        def counting(chase, *args, **kwargs):
            chases.append(chase)
            return build(chase, *args, **kwargs)

        monkeypatch.setattr(nl.chase_class, "build_chase_solution", counting)
        nl.execute_datalog_program(PATHS + """
            ans[from1](y) :- path(1, y)
            ans[from3](y) :- path(3, y)
        """)
        assert len(chases) == 1

    def test_the_rules_of_a_shared_predicate_are_not_repeated(
        self, nl, monkeypatch
    ):
        """Both queries bind the first argument of path: its two rules are
        rewritten once, with the bindings of both queries as seeds."""
        unions = []
        union_of_rules = type(nl)._union_of_rules

        def recording(unions_of_rules):
            union = union_of_rules(unions_of_rules)
            unions.append(union)
            return union

        monkeypatch.setattr(
            type(nl), "_union_of_rules", staticmethod(recording)
        )
        nl.execute_datalog_program(PATHS + """
            ans[from1](y) :- path(1, y)
            ans[from3](y) :- path(3, y)
        """)
        (union,) = unions
        names = [rule.consequent.functor.name for rule in union.formulas]
        assert sum(name.startswith("path^") for name in names) == 2
        assert sum(name.startswith("magic_path^") for name in names) == 2

    def test_each_query_keeps_the_bindings_of_its_own(self, nl):
        """With the magic seeds of all the queries, a query still gets only
        the answers of its own bindings."""
        answers = nl.execute_datalog_program(PATHS + """
            ans[a](y) :- path(1, y), edge(y, 3)
            ans[b](y) :- path(3, y)
        """)
        assert rows(answers["a"]) == [(2,)]
        assert rows(answers["b"]) == [(4,), (5,)]


QUERIES = {
    "from1": "ans(y) :- path(1, y)",
    "from3": "ans(y) :- path(3, y)",
    "all": "ans(x, y) :- path(x, y)",
    "count": "ans(x, count(y)) :- path(x, y)",
    "yes": "ans() :- path(1, 5)",
}


@pytest.mark.parametrize("names", [
    ["from1", "from3"], ["from1", "all"], ["count", "from3", "yes"],
    ["from1", "from3", "all", "count", "yes"],
])
def test_together_as_alone(nl, names):
    """Solved together, each query has the answer it has alone."""
    alone = {
        name: nl.execute_datalog_program(PATHS + QUERIES[name])
        for name in names
    }
    together = nl.execute_datalog_program(PATHS + "\n".join(
        QUERIES[name].replace("ans(", f"ans[{name}](") for name in names
    ))
    for name in names:
        if isinstance(alone[name], bool):
            assert together[name] is alone[name]
        else:
            assert rows(together[name]) == rows(alone[name])
            assert together[name].columns == alone[name].columns


def test_aggregates_over_predicates_that_other_queries_bind(nl):
    """A query binding a predicate does not restrict the aggregate another
    query computes over it."""
    program = PATHS + "cnt(x, count(y)) :- path(x, y)\n"
    queries = {
        "all": "ans(x, n) :- cnt(x, n)",
        "one": "ans(n) :- cnt(1, n)",
        "path": "ans(y) :- path(1, y)",
        "reach": "ans(n) :- cnt(x, n), path(x, 5)",
    }
    alone = {}
    for name, query in queries.items():
        with nl.scope:
            alone[name] = rows(nl.execute_datalog_program(program + query))
    with nl.scope:
        together = nl.execute_datalog_program(program + "\n".join(
            query.replace("ans(", f"ans[{name}](")
            for name, query in queries.items()
        ))
    assert {name: rows(a) for name, a in together.items()} == alone


class TestProbabilistic:
    PROGRAM = PATHS + """
        Q(x, PROB(x)) :- P(x), edge(x, y)
        R(x, PROB(x)) :- P(x), path(x, 4)
    """

    def test_probabilities_by_query(self, pdl):
        answers = pdl.execute_datalog_program(self.PROGRAM + """
            ans[q](x, p) :- Q(x, p)
            ans[r](x, p) :- R(x, p)
            ans[from3](y) :- path(3, y)
        """)
        assert rows(answers["q"]) == [(1, 0.3), (2, 0.6), (3, 0.9)]
        assert rows(answers["r"]) == [(1, 0.3), (2, 0.6), (3, 0.9)]
        assert rows(answers["from3"]) == [(4,), (5,)]

    def test_together_as_alone(self, pdl):
        alone = {
            "q": pdl.execute_datalog_program(
                self.PROGRAM + "ans(x, p) :- Q(x, p), (x > 1)"
            ),
            "n": pdl.execute_datalog_program(
                self.PROGRAM + "ans(x, count(y)) :- path(x, y)"
            ),
        }
        together = pdl.execute_datalog_program(self.PROGRAM + """
            ans[q](x, p) :- Q(x, p), (x > 1)
            ans[n](x, count(y)) :- path(x, y)
        """)
        assert rows(together["q"]) == rows(alone["q"])
        assert rows(together["n"]) == rows(alone["n"])

    def test_the_probability_of_a_query_head(self, pdl):
        answers = pdl.execute_datalog_program("""
            ans[p](x, PROB(x)) :- P(x), edge(x, y)
            ans[e](x) :- edge(x, 3)
        """)
        assert rows(answers["p"]) == [(1, 0.3), (2, 0.6), (3, 0.9)]
        assert rows(answers["e"]) == [(2,)]

    @pytest.mark.parametrize("body", [
        "P(x)",
        "P(x) // edge(x, y)",
    ])
    def test_the_probability_of_a_probabilistic_predicate(self, pdl, body):
        answers = pdl.execute_datalog_program(f"""
            ans[p](x, PROB) :- {body}
            ans[e](x) :- edge(x, 3)
        """)
        assert rows(answers["p"]) == [(1, 0.3), (2, 0.6), (3, 0.9)]
        assert rows(answers["e"]) == [(2,)]

    @pytest.mark.parametrize("program", [
        "ans(x) :- P(x) // edge(x, y)",
        "ans() :- P(x) // edge(x, y)",
        "ans(x) :- edge(x, y) // edge(y, z)",
        "ans[a](x) :- P(x) // edge(x, y)\nans[b](x) :- edge(x, y)",
    ])
    def test_a_conditional_query_without_prob_is_refused(
        self, pdl, program
    ):
        with pytest.raises(
            ForbiddenExpressionError, match="Missing probabilistic term"
        ):
            pdl.execute_datalog_program(program)

    @pytest.mark.parametrize("head", ["q(x)", "q(x) :: 0.5"])
    def test_a_conditional_rule_without_prob_is_refused(self, pdl, head):
        with pytest.raises(
            ForbiddenConditionalQueryNoProb, match="PROB in the head"
        ):
            pdl.execute_datalog_program(f"""
                {head} :- P(x) // edge(x, y)
                ans(x) :- edge(x, y)
            """)

    def test_a_query_on_a_probabilistic_predicate_is_refused(self, pdl):
        from nl_expr.exceptions import UnsupportedQueryError

        with pytest.raises(UnsupportedQueryError):
            pdl.execute_datalog_program(
                "ans[a](x) :- P(x)\nans[b](x) :- edge(x, y)"
            )

    @pytest.mark.parametrize("body", [
        "P(x)",
        "P(x), edge(x, y)",
        "edge(x, y), P(y)",
        "P(x) | edge(x, x)",
        "edge(x, y), ~P(x)",
        "edge(x, y), exists(z; P(z), edge(x, z))",
        "D(x)",
        "D(x), edge(x, y)",
    ])
    @pytest.mark.parametrize("names", [("a",), ("a", "z")])
    def test_a_body_with_a_probabilistic_atom_is_refused(
        self, pdl, body, names
    ):
        from nl_expr.exceptions import UnsupportedQueryError

        queries = {"a": f"ans[a](x) :- {body}", "z": "ans[z](x) :- edge(x, y)"}
        with pytest.raises(UnsupportedQueryError, match="probabilistic predicates"):
            pdl.execute_datalog_program(
                "D(x) :- P(x)\n" + "\n".join(queries[n] for n in names)
            )

    @pytest.mark.parametrize("body", [
        "edge(x, y)",
        "edge(x, y), ~edge(y, x)",
        "edge(x, y) | edge(y, x)",
        "exists(y; edge(x, y))",
        "edge(x, y), PROB[P(x)] = p",
        "edge(x, y), PROB[P(x), P(y)] = p",
        "edge(x, y), EXPECT[1; P(x)] = p",
        "Q(x, p)",
        "Q(x, p), ~edge(x, x)",
        "edge(x, y) | Q(x, p), edge(x, y)",
        "Above(x)",
        "edge(x, y), ~Above(x)",
        "edge(x, y), ~exists(z; edge(y, z))",
    ])
    def test_a_named_query_as_alone(self, pdl, body):
        rules = (
            "Q(x, PROB(x)) :- P(x), edge(x, y)\n"
            "Above(x) :- Q(x, p), (p > 0.5)\n"
        )
        alone = pdl.execute_datalog_program(rules + f"ans(x) :- {body}")
        together = pdl.execute_datalog_program(
            rules + f"ans[a](x) :- {body}\nans[z](x) :- edge(x, y)"
        )
        assert rows(together["a"]) == rows(alone)

    @pytest.mark.parametrize("head, body", [
        ("", "edge(x, 2)"),
        ("", "edge(x, y) | edge(y, x)"),
        ("count(y)", "edge(x, y)"),
    ])
    def test_a_named_head_without_variables_as_alone(self, pdl, head, body):
        alone = pdl.execute_datalog_program(f"ans({head}) :- {body}")
        together = pdl.execute_datalog_program(
            f"ans[a]({head}) :- {body}\nans[z](x) :- edge(x, y)"
        )
        if head:
            assert rows(together["a"]) == rows(alone)
        else:
            assert together["a"] is alone


def test_a_variable_of_exists_named_as_a_session_constant(nl):
    nl.add_symbol(3, name="k")
    answers = nl.execute_datalog_program("""
        ans[last](y) :- edge(x, y), ~exists(k; edge(y, k))
        ans[all](y) :- edge(x, y)
    """)
    assert rows(answers["last"]) == [(5,)]
