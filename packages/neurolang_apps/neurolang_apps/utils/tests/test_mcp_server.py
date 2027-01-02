"""Tests of the MCP server of the REPL (``neurolang-query --mcp``)."""

import asyncio
import json
import os
import re
import warnings

import pytest

pytest.importorskip("rich")
pytest.importorskip("httpx")
pytest.importorskip("mcp")

from neurolang.frontend import NeurolangPDL  # noqa: E402
from neurolang_apps.utils.cli import main  # noqa: E402
from neurolang_apps.utils.llm import AssistantConfig  # noqa: E402
from neurolang_apps.utils.llm import validation  # noqa: E402
from neurolang_apps.utils.mcp_server import McpSession, server  # noqa: E402
from neurolang_apps.utils.tui import nifti  # noqa: E402


def _engine():
    nl = NeurolangPDL()
    nl.add_tuple_set(
        [("alice", 3), ("bob", 5), ("carol", 7)], name="person"
    )
    return nl


def _pets():
    """The engine of the people, and the pets of someone not among them."""
    nl = _engine()
    nl.add_tuple_set([("zed", "cat")], name="pet")
    return nl


def _owners():
    """The engine of the people, and the pet of one of them."""
    nl = _engine()
    nl.add_tuple_set([("alice", "cat")], name="pet")
    return nl


OWNERS = (
    "owner(n) :- pet(n, k), person(n, a)\n"
    "ans(n, k) :- owner(n), pet(n, k)"
)


def _client(session, *calls):
    """
    Return the tools of the server of *session* as a client has them, and
    the result of each of the *calls*, (name, arguments), of its tools.
    """
    from mcp import Client

    async def run():
        async with Client(server(session)) as client:
            tools = (await client.list_tools()).tools
            return tools, [
                await client.call_tool(name, arguments)
                for name, arguments in calls
            ]

    return asyncio.run(run())


def _said(result):
    """The text of the *result* of a tool."""
    return result.content[0].text


@pytest.fixture
def session(tmp_path):
    return McpSession("", _engine, results_dir=tmp_path)


class TestToolMetadata:
    @staticmethod
    def _tools(session):
        tools, _ = _client(session)
        return {tool.name: tool for tool in tools}

    def test_each_tool_has_a_title(self, session):
        assert all(tool.title for tool in self._tools(session).values())

    @pytest.fixture
    def confined(self, monkeypatch, tmp_path):
        """Confine the session: no unconfined, any-address or endpoints."""
        from neurolang.confine import (
            ANY_ADDRESS_ENV, CONFINE_ENV, ENDPOINTS_ENV,
        )

        monkeypatch.setenv(CONFINE_ENV, str(tmp_path))
        for name in (ANY_ADDRESS_ENV, ENDPOINTS_ENV):
            monkeypatch.delenv(name, raising=False)

    def test_a_lookup_tool_is_read_only_and_closed(self, session, confined):
        hints = self._tools(session)["run_query"].annotations
        assert hints.read_only_hint and not hints.open_world_hint

    def test_final_answer_only_adds(self, session, confined):
        hints = self._tools(session)["final_answer"].annotations
        assert not hints.read_only_hint and not hints.destructive_hint
        assert not hints.open_world_hint

    def test_repl_is_open_world_unless_confined(
        self, session, confined, monkeypatch
    ):
        from neurolang.confine import (
            ANY_ADDRESS_ENV, CONFINE_ENV, ENDPOINTS_ENV,
        )

        tools = self._tools(session)
        assert not tools["repl"].annotations.read_only_hint
        assert tools["repl"].annotations.destructive_hint
        assert not tools["repl"].annotations.open_world_hint
        assert not tools["run_query"].annotations.open_world_hint
        monkeypatch.setenv(ANY_ADDRESS_ENV, "1")
        assert self._tools(session)["repl"].annotations.open_world_hint
        monkeypatch.delenv(ANY_ADDRESS_ENV)
        monkeypatch.setenv(ENDPOINTS_ENV, "https://example.org/sparql")
        tools = self._tools(session)
        assert tools["repl"].annotations.open_world_hint
        assert tools["run_query"].annotations.open_world_hint
        assert tools["final_answer"].annotations.open_world_hint
        assert not tools["status"].annotations.open_world_hint
        monkeypatch.delenv(ENDPOINTS_ENV)
        monkeypatch.delenv(CONFINE_ENV)
        assert self._tools(session)["repl"].annotations.open_world_hint

    def test_the_rows_of_repl_cannot_be_negative(self, session):
        schema = self._tools(session)["repl"].input_schema
        assert schema["properties"]["max_rows"]["minimum"] == 0

    def test_final_answer_requires_its_query(self, session):
        tool = self._tools(session)["final_answer"]
        assert "query" in tool.input_schema["required"]

    def test_the_server_tells_its_version(self, session):
        assert server(session).version


class TestRepl:
    def test_a_query_gives_its_rows_tab_separated(self, session):
        result = session.repl("ans(n, a) :- person(n, a), (a > 4)")
        text = _said(result)
        assert "n\ta\nbob\t5\ncarol\t7" in text
        assert not text.startswith("FAILED")
        assert not result.is_error

    def test_no_rows_when_asked_for_none(self, session):
        text = _said(session.repl("ans(n, a) :- person(n, a)", max_rows=0))
        assert "bob" not in text

    def test_the_rules_stay_in_the_session(self, session):
        session.repl("older(n) :- person(n, a), (a > 4)")
        assert "bob\ncarol" in _said(session.repl("ans(n) :- older(n)"))

    def test_a_long_result_is_cut_and_says_how_to_have_it_all(self, session):
        text = _said(session.repl("ans(n) :- person(n, a)", max_rows=2))
        assert "(2 of 3 rows: `.save PATH` writes them all)" in text
        rows = text.split("\nn\n")[1].splitlines()[:-1]
        assert len(rows) == 2

    def test_a_failed_statement_says_so(self, session):
        result = session.repl("ans(n) :- person(n, a), (a >)")
        text = _said(result)
        assert result.is_error
        assert result.structured_content is None
        assert text.startswith("FAILED")
        assert "parse error" in text

    def test_dot_commands_run(self, session):
        assert ".save" in _said(session.repl(".help"))

    def test_the_initial_program_runs_first(self):
        session = McpSession(
            "", _engine, "young(n) :- person(n, a), (a < 4)"
        )
        assert "alice" in _said(session.repl("ans(n) :- young(n)"))

    def test_an_engine_that_fails_to_build_tells_why_to_each_tool(self):
        def build():
            raise FileNotFoundError("no data in ~/neurolang_data")

        _, results = _client(
            McpSession("", build),
            ("repl", {"text": "ans(n) :- person(n, a)"}),
            ("check_query", {"query": "ans(n) :- person(n, a)"}),
        )
        for result in results:
            assert result.is_error
            assert result.content[0].text.endswith(
                "The engine could not be built: FileNotFoundError: no data "
                "in ~/neurolang_data"
            )


class TestAssistantTools:
    def test_check_query_tells_the_error(self, session):
        assert "The query is valid" in _said(session.call(
            "check_query", query="ans(n) :- person(n, a)"
        ))
        assert "fails" in _said(session.call("check_query", query="ans(n) :-"))

    def test_a_failed_check_is_an_error_with_its_problems(self, session):
        ok = session.call("check_query", query="ans(n) :- person(n, a)")
        assert not ok.is_error and ok.structured_content is None
        result = session.call("check_query", query="ans(n) :- persons(n, a)")
        assert result.is_error
        [problem] = result.structured_content["problems"]
        assert "persons" in problem["message"]
        assert set(problem) == {"message", "line", "column"}
        assert _said(result).startswith("The query fails:")

    def test_a_repeated_failed_check_is_an_error_again(self, session):
        for _ in range(2):
            result = session.call("check_query", query="ans(n) :-")
            assert result.is_error
            assert result.structured_content["problems"]

    def test_a_syntax_error_is_placed_in_the_query(self, session):
        result = session.call("check_query", query="ans(n) :- person(n, a),\n")
        [problem] = result.structured_content["problems"]
        assert problem["line"] >= 1 and problem["column"] >= 1
        assert "person(n, a)" not in problem["message"]

    def test_a_query_that_cannot_run_is_an_error(self, session):
        assert session.call("run_query", query="ans(n) :-").is_error
        assert not session.call(
            "run_query", query="ans(n) :- person(n, 5)"
        ).is_error

    def test_a_query_failing_the_check_is_an_error_with_problems(
        self, session
    ):
        result = session.call("run_query", query="ans(n) :- persons(n, a)")
        assert result.is_error
        [problem] = result.structured_content["problems"]
        assert "persons" in problem["message"]

    def test_search_values_finds_a_relation_loaded_in_the_session(
        self, session, tmp_path
    ):
        path = tmp_path / "pets.csv"
        path.write_text("name,pet\nalice,zebrafish\n")
        session.repl(f".load {path}")
        assert "zebrafish" in _said(session.call(
            "search_values", pattern="zebra", predicate=None, column=None
        ))

    def test_describe_predicate_shows_its_rows(self, session):
        result = session.call("describe_predicate", name="person")
        assert "alice" in _said(result)

    def test_the_tools_know_the_rules_of_the_session(self, session):
        session.repl("older(n) :- person(n, a), (a > 4)")
        assert "older(" in _said(session.call("list_predicates"))
        result = session.call("describe_predicate", name="older")
        assert "carol" in _said(result)

    def test_ask_gives_the_instructions_syntax_and_examples(self):
        text = McpSession("neurosynth", _engine).ask("working memory")
        assert "final_answer" in text and "comments" in text
        assert "Datalog" in text and "# How to answer on this engine" in text
        assert "Call list_predicates" in text and "- person(" not in text
        assert "# Question\nworking memory" in text

    def test_the_tools_work_without_ask(self, session):
        assert "bob" in _said(session.call(
            "run_query", query="ans(n) :- person(n, 5)"
        ))


class TestInspect:
    def test_it_points_to_the_atom_that_empties_the_join(self, tmp_path):
        session = McpSession("", _pets, results_dir=tmp_path)
        result = session.inspect("ans(n, k) :- person(n, a), pet(n, k)")
        assert not result.is_error
        [rule] = result.structured_content["rules"]
        assert rule["rows"] == 0
        assert rule["empty_at"] == "pet(n, k)"
        assert (rule["prefix_rows"], rule["shared"]) == (3, ["n"])
        assert "empty at pet(n, k)" in _said(result)

    def test_it_counts_the_rows_of_each_rule_in_order(self, tmp_path):
        session = McpSession("", _pets, results_dir=tmp_path)
        result = session.inspect(
            "young(n) :- person(n, a), (a < 4)\n"
            "ans(n, k) :- young(n), pet(n, k)"
        )
        young, answer = result.structured_content["rules"]
        assert (young["rule"], young["rows"]) == (1, 1)
        assert (answer["rule"], answer["rows"]) == (2, 0)
        assert answer["empty_at"] == "pet(n, k)"
        assert answer["prefix_rows"] == 1

    def test_a_query_with_rows_has_nothing_that_empties_it(self, session):
        result = session.inspect("ans(n) :- person(n, a), (a > 4)")
        [rule] = result.structured_content["rules"]
        assert rule["rows"] == 2
        assert rule["empty_at"] is None and rule["shared"] == []

    def test_a_filter_emptying_the_rule_is_said(self, session):
        result = session.inspect("ans(n) :- person(n, a), (a > 40)")
        assert "no atom empties it, so a comparison" in _said(result)
        assert result.structured_content["rules"][0]["empty_at"] is None

    def test_a_fact_is_not_analysed(self, session):
        result = session.inspect(
            "person('dan', 9).\nans(n) :- person(n, 9)"
        )
        assert "rule 1: not analysed" in _said(result)
        fact, rule = result.structured_content["rules"]
        assert (fact["rule"], fact["rows"], rule["rule"]) == (1, None, 2)

    def test_the_probes_are_those_of_the_limits(self, tmp_path):
        session = McpSession(
            "", _pets, results_dir=tmp_path, limits={"inspect_probes": 1},
        )
        result = session.inspect("ans(n, k) :- person(n, a), pet(n, k)")
        assert "the probes ran out" in _said(result)
        [rule] = result.structured_content["rules"]
        assert rule["rows"] == 0 and rule["empty_at"] is None

    def test_the_probes_stop_with_the_budget(self, tmp_path):
        session = McpSession(
            "", _pets, results_dir=tmp_path, limits={"probe_budget": 0.0},
        )
        result = session.inspect("ans(n, k) :- person(n, a), pet(n, k)")
        assert result.is_error
        assert "not counted (the time ran out)" in _said(result)

    def test_checking_leaves_no_observation_of_the_model(self, session):
        session.inspect("ans(n) :- person(n, a)")
        assert "You already called" not in session.call(
            "check_query", query="ans(n) :- person(n, a)"
        ).content[0].text

    def test_a_query_failing_its_check_is_an_error(self, session):
        result = session.inspect("ans(n) :- persons(n, a)")
        assert result.is_error
        assert result.structured_content["problems"]

    def test_the_client_has_the_rules_as_structured_content(self, tmp_path):
        session = McpSession("", _pets, results_dir=tmp_path)
        _, [result] = _client(session, (
            "inspect", {"query": "ans(n, k) :- person(n, a), pet(n, k)"}
        ))
        assert result.structured_content["rules"][0]["empty_at"] == (
            "pet(n, k)"
        )


def test_inspect_counts_the_rows_of_an_aggregating_query(tmp_path):
    def pets():
        nl = _engine()
        nl.add_tuple_set(
            [("zed", "cat"), ("alice", "dog"), ("alice", "fish")],
            name="pet",
        )
        return nl

    session = McpSession("", pets, results_dir=tmp_path)
    result = session.inspect("ans(n, count(k)) :- person(n, a), pet(n, k)")
    assert result.structured_content["rules"][0]["rows"] == 1


def test_inspect_does_not_count_the_rule_of_an_aggregation_itself(session):
    result = session.inspect(
        "ans(c) :- AGGREGATE[a](person(n, a) @ count(n)) = c"
    )
    [rule] = result.structured_content["rules"]
    assert (rule["rule"], rule["rows"]) == (1, 1)


def test_inspect_cuts_a_query_with_a_probability(tmp_path):
    def engine():
        nl = _engine()
        nl.add_probabilistic_facts_from_tuples([(.5, "bob")], name="ill")
        return nl

    result = McpSession("", engine, results_dir=tmp_path).inspect(
        "ans(n, p) :- PROB[ill(n)] = p, person(n, 99)"
    )
    assert result.structured_content["rules"][-1]["empty_at"] == (
        "person(n, 99)"
    )


def test_inspect_and_why_read_the_values_of_the_program(tmp_path):
    def engine():
        nl = _engine()
        nl.add_probabilistic_facts_from_tuples(
            [(.5, "alice"), (.4, "bob")], name="ill"
        )
        nl.add_symbol(2, name="limit")
        return nl

    session = McpSession("", engine, results_dir=tmp_path)
    query = "limit := 4\nans(n) :- person(n, a), (a > limit)"
    [rule] = session.inspect(query).structured_content["rules"]
    assert rule["rows"] == 2
    assert session.why(query, ["alice"]).is_error
    # the session keeps its own
    query = "ans(n) :- person(n, a), (a > limit)"
    assert not session.why(query, ["alice"]).is_error
    query = "least := 2\nans(p) :- PROB[COUNT(n; ill(n)) >= least] = p"
    [rule] = session.inspect(query).structured_content["rules"]
    assert rule["rows"] == 1
    assert "(probabilistic)" in _said(session.why(query, [0.2]))
    module = tmp_path / "m.dl"
    module.write_text("one := 1\n")
    query = f'.import("{module}")\nleast := one + 1\n{query.splitlines()[1]}'
    [rule] = session.inspect(query).structured_content["rules"]
    assert rule["rows"] == 1


def test_inspect_probes_with_the_rules_and_the_atoms_of_a_prefix(tmp_path):
    session = McpSession("", _pets, results_dir=tmp_path)
    result = session.inspect(
        "older(n) :- person(n, a), (a > 4)\n"
        "ans(n, k) :- older(n), person(n, _), pet(n, k)"
    )
    older, answer = result.structured_content["rules"]
    assert older["rows"] == 2
    assert (answer["rows"], answer["empty_at"]) == (0, "pet(n, k)")
    assert answer["prefix_rows"] == 2 and answer["shared"] == ["n"]


def _cycle():
    """The engine of an edge from c to itself, and of a hop from a to c."""
    nl = NeurolangPDL()
    nl.add_tuple_set([("c", "c")], name="edge")
    nl.add_tuple_set([("a", "c")], name="hop")
    return nl


class TestWhy:
    def test_a_row_through_two_rules_has_facts_as_leaves(self, tmp_path):
        session = McpSession("", _owners, results_dir=tmp_path)
        result = session.why(OWNERS, ["alice", "cat"])
        assert not result.is_error
        assert result.structured_content is None
        assert _said(result).splitlines() == [
            "ans('alice', 'cat')  rule 2",
            "  owner('alice')  rule 1",
            "    pet('alice', 'cat')  fact",
            "    person('alice', 3)  fact",
            "  pet('alice', 'cat')  fact",
        ]

    @pytest.mark.parametrize("pet", [("alice", "cat"), ("alice", "dog")])
    @pytest.mark.parametrize("query", [
        "ans(t) :- pairs(t, n)",
        "named(t) :- pairs(t, n)\nans((n, k)) :- named((n, k))",
    ])
    def test_a_row_built_through_a_tuple(self, tmp_path, query, pet):
        def pets():
            nl = _engine()
            nl.add_tuple_set([("alice", "cat"), ("alice", "dog")], name="pet")
            return nl

        session = McpSession("", pets, results_dir=tmp_path)
        said = _said(session.why(
            f"pairs((n, k), n) :- pet(n, k)\n{query}", [pet]
        ))
        assert said.splitlines()[-1].strip() == f"pet{pet}  fact"

    def test_comparisons_and_negations_are_leaves(self, session):
        result = session.why(
            "old(n) :- person(n, a), (a > 4), ~person(n, 3)\n"
            "ans(n) :- old(n)", ["bob"],
        )
        lines = _said(result).splitlines()
        assert [line.split("  ")[-1] for line in lines[2:]] == [
            "fact", "builtin", "negation",
        ]
        [negation] = [line for line in lines if "no person" in line]
        depth = [
            len(line) - len(line.lstrip()) for line in (lines[1], negation)
        ]
        assert depth[0] < depth[1]

    def test_an_aggregation_is_not_expanded(self, session):
        result = session.why(
            "n_people(count(n)) :- person(n, a)\nans(c) :- n_people(c)", [3],
        )
        assert "count(n) = 3  aggregate" in _said(result)
        result = session.why("ans(count(n)) :- PROB[person(n, a)] = p", [3])
        assert "count(n) = 3  aggregate" in _said(result)

    @pytest.mark.parametrize("query, row, said", [
        ("ans(n, c) :- AGGREGATE[n](pet(n, k) @ count(k)) = c", ["alice", 1], [
            "ans('alice', 1)  rule 1",
            "  count(k) = 1  aggregate",
        ]),
        ("ans(c) :- AGGREGATE[](pet(n, k) @ count(k)) = c", [2], [
            "ans(2)  rule 1", "  count(k) = 2  aggregate",
        ]),
        ("ans(n) :- AGGREGATE[n](pet(n, k) @ count(k)) = 1", ["alice"], [
            "ans('alice')  rule 1",
            "  count(k) = 1  aggregate",
        ]),
        ("c(m) :- AGGREGATE[n](pet(n, k) @ count(k)) = m\n"
         "ans(m) :- c(m), (m > 0)", [1], [
            "ans(1)  rule 2", "  c(1)  rule 1",
            "    count(k) = 1  aggregate",
            "  1 > 0  builtin",
        ]),
    ])
    def test_an_aggregation_is_told_as_the_user_wrote_it(
        self, tmp_path, query, row, said
    ):
        def pets():
            nl = _owners()
            nl.add_tuple_set([("alice", "cat"), ("zed", "dog")], name="pet")
            return nl

        session = McpSession("", pets, results_dir=tmp_path)
        assert _said(session.why(query, row)).splitlines() == said

    @pytest.mark.parametrize("row, said", [
        (["bob", 5], "person('bob', 5)"),
        (["alice", 3], "person('alice', 3)"),
        (["bob", 1], "count(k) = 1  aggregate"),
        (["alice", 1], "count(k) = 1  aggregate"),
    ])
    def test_a_row_is_explained_by_the_rule_that_gives_it(
        self, tmp_path, row, said
    ):
        def people():
            nl = _engine()
            nl.add_tuple_set([("alice", "cat"), ("bob", "dog")], name="pet")
            return nl

        session = McpSession("", people, results_dir=tmp_path)
        result = session.why(
            "c(n, count(k)) :- pet(n, k)\nc(n, a) :- person(n, a)\n"
            "ans(n, a) :- c(n, a)", row,
        )
        assert said in _said(result)
        assert ("aggregate" in said) == ("aggregate" in _said(result))

    def test_a_single_aggregating_rule_costs_no_probe_more(
        self, tmp_path, monkeypatch
    ):
        probes = []
        in_child = validation.in_child
        monkeypatch.setattr(
            validation, "in_child",
            lambda *args: probes.append(1) or in_child(*args),
        )
        session = McpSession("", _owners, results_dir=tmp_path)
        session.why(
            "c(n, count(k)) :- pet(n, k)\nans(n, a) :- c(n, a)",
            ["alice", 1],
        )
        assert len(probes) == 2

    def test_an_aggregate_not_in_the_result_is_an_error(self, tmp_path):
        session = McpSession("", _owners, results_dir=tmp_path)
        for query, row in (
            ("ans(count(n)) :- person(n, a)", [42]),
            ("ans(n, count(k)) :- pet(n, k)", ["bob", 999]),
        ):
            result = session.why(query, row)
            assert result.is_error
            assert "not in the result" in _said(result)
        assert not session.why("ans(count(n)) :- person(n, a)", [3]).is_error
        assert not session.why(
            "ans(n, count(k)) :- pet(n, k)", ["alice", 1]
        ).is_error

    def test_a_row_not_in_the_result_is_an_error(self, tmp_path):
        session = McpSession("", _owners, results_dir=tmp_path)
        result = session.why(OWNERS, ["bob", "cat"])
        assert result.is_error
        assert "not in the result" in _said(result)

    def test_the_values_of_the_row_are_typed(self, session):
        query = "ans(n, a) :- person(n, a)"
        assert not session.why(query, ["bob", 5]).is_error
        assert session.why(query, ["bob", "5"]).is_error
        [why] = [t for t in _client(session)[0] if t.name == "why"]
        assert "TSV" not in why.description

    def test_a_row_of_the_wrong_width_is_an_error(self, tmp_path):
        session = McpSession("", _owners, results_dir=tmp_path)
        result = session.why(OWNERS, ["alice"])
        assert result.is_error
        assert "2 columns" in _said(result)

    def test_the_depth_marks_what_is_not_expanded(self, tmp_path):
        session = McpSession(
            "", _owners, results_dir=tmp_path, limits={"why_depth": 1}
        )
        result = session.why(OWNERS, ["alice", "cat"])
        assert not result.is_error
        assert "depth limit" in _said(result)

    def test_the_probes_stop_with_the_budget(self, tmp_path):
        session = McpSession(
            "", _owners, results_dir=tmp_path,
            limits={"probe_budget": 0.0},
        )
        result = session.why(OWNERS, ["alice", "cat"])
        assert result.is_error
        assert "the time ran out" in _said(result)

    def test_a_recursive_rule_through_the_row_itself_is_skipped(
        self, tmp_path
    ):
        # The only witness of the second rule for reach(a, c) is z = c,
        # whose body has reach(a, c) again: it gives way to the third.
        session = McpSession("", _cycle, results_dir=tmp_path)
        result = session.why(
            "reach(x, y) :- edge(x, y)\n"
            "reach(x, y) :- reach(x, z), edge(z, y)\n"
            "reach(x, y) :- hop(x, y)\n"
            "ans(x, y) :- reach(x, y)", ["a", "c"],
        )
        assert not result.is_error
        assert _said(result).splitlines() == [
            "ans('a', 'c')  rule 4",
            "  reach('a', 'c')  rule 3",
            "    hop('a', 'c')  fact",
        ]

    def test_a_probabilistic_atom_is_unexplored(self, tmp_path):
        def engine():
            nl = NeurolangPDL()
            nl.add_probabilistic_facts_from_tuples(
                [(0.5, "alice")], name="reliable"
            )
            nl.add_tuple_set([("alice", 3)], name="person")
            return nl

        session = McpSession("", engine, results_dir=tmp_path)
        result = session.why(
            "ans(n, p) :- PROB[reliable(n)] = p", ["alice", 0.5]
        )
        assert "… (probabilistic)" in _said(result)
        result = session.why(
            "ans(n, p) :- PROB[reliable(n)] = p, person(n, a)", ["alice", 0.5]
        )
        assert not result.is_error
        assert "person('alice', 3)  fact" in _said(result)


class TestServer:
    def test_it_offers_the_tools(self, session):
        tools, [result] = _client(
            session, ("repl", {"text": "ans(n) :- person(n, 5)"})
        )
        assert {tool.name for tool in tools} == {
            "ask", "repl", "list_predicates", "describe_predicate",
            "search_values", "check_query", "run_query", "final_answer",
            "list_answers", "status", "examples", "inspect", "why",
        }
        assert not result.is_error
        assert "bob" in result.content[0].text
        assert all(tool.output_schema is None for tool in tools)
        assert result.structured_content is None


@pytest.mark.parametrize("flag", [["-i"], ["--ask", "which?"]])
def test_mcp_cannot_be_used_with_another_mode(flag, capsys):
    with pytest.raises(SystemExit):
        main(["--mcp", *flag, "--engine", "neurosynth"])
    assert "--mcp cannot be used with" in capsys.readouterr().err


OLDER = "older(n) :- person(n, a), (a > 4)\nans(n) :- older(n)"


def _answer(
    session, query=OLDER, comments=("over 4", "the older"),
    question="who is over 4?",
):
    return session.final_answer(
        query, "Who is over 4.", list(comments), question
    )


class TestFinalAnswer:
    def test_a_comment_per_rule_or_rejected_before_running(self, session):
        result = _answer(session, comments=["one"])
        assert result.is_error
        text = _said(result)
        assert "2 rules and 1 comments" in text
        assert "1. older(n) :- person(n, a), (a > 4)\n2. ans(n) :-" in text
        assert not session.answers

    def test_an_accepted_answer_gives_all_it_has(self, session, tmp_path):
        session.ask("who is over 4?")
        result = _answer(session)
        assert not result.is_error
        text = _said(result)
        assert text.startswith(
            "## Answer a1: who is over 4?\n\nWho is over 4."
        )
        assert "### Query\n```datalog\n% over 4\nolder(n) :- person(n, a), " \
            "(a > 4)\n% the older\nans(n) :- older(n)\n```" in text
        assert "### Result (2 rows)\n| n |\n|---|\n| bob |\n| carol |" in text
        assert "### Files\n- [Rows (CSV)](file://" in text
        assert result.structured_content["markdown"] == text
        assert set(result.structured_content) == {
            "id", "markdown", "links", "rows",
        }
        assert result.structured_content["rows"] == {"ans": 2}
        links = result.structured_content["links"]
        assert {"query", "rows", "graph"} <= set(links)
        folder = next(tmp_path.glob("*/a1"))
        assert "% over 4" in (folder / "query.dl").read_text()
        assert "bob" in (folder / "rows.csv").read_text()
        assert links["rows"] == (folder / "rows.csv").resolve().as_uri()

    def test_a_failed_run_keeps_no_answer_and_no_earlier_rows(
        self, session, tmp_path, monkeypatch
    ):
        from neurolang_apps.utils.tui.web import WebRepl

        class Failed:
            html, tables, failed = "it broke", [], True

        session.repl("ans(n) :- person(n, 5)")  # rows of an earlier query
        seen = []

        def submit(repl, text):
            seen.append((repl, repl.max_rows, repl.app.agent_run))
            return Failed()

        monkeypatch.setattr(WebRepl, "submit", submit)
        result = _answer(session)
        assert result.is_error
        assert "it broke" in _said(result)
        # what was set to run the answer is set back
        [(repl, rows, shown)] = seen
        assert rows == session.limits["answer_rows"]
        assert shown.program != "ans(n) :- person(n, 5)"
        assert repl.max_rows == session.limits["max_rows"]
        assert repl.app.agent_run.program == "ans(n) :- person(n, 5)"
        assert not session.answers
        assert not list(tmp_path.glob("*/a1/rows.csv"))
        assert not list(tmp_path.glob("*/index.html"))

    def test_no_rows_is_rejected_once(self, session):
        query = "ans(n) :- person(n, a), (a > 40)"
        first = session.final_answer(query, "None.", ["none"], "who is 40?")
        assert "gives no rows" in _said(first)
        assert first.is_error
        second = session.final_answer(query, "None.", ["none"], "who is 40?")
        assert _said(second).startswith("## Answer a1")

    def test_an_accepted_answer_is_shown_not_run_again(self, session):
        repl = session.session()
        submit, said = repl.submit, []

        def recorded(text):
            reply = submit(text)
            said.append(reply.html)
            return reply

        repl.submit = recorded
        _answer(session)
        assert "not run again" in said[-1]

    def test_the_question_is_required(self, session):
        tools, _ = _client(session)
        tool = next(tool for tool in tools if tool.name == "final_answer")
        assert "question" in tool.input_schema["required"]

    def test_each_answer_has_its_id(self, session):
        _answer(session)
        result = session.final_answer(
            "ans(n) :- person(n, 3)", "Who is 3.", ["three"], "who is 3?"
        )
        assert result.structured_content["id"] == "a2"
        assert set(session.answers) == {"a1", "a2"}


class TestAskBrief:
    def test_an_ask_gives_the_whole_prompt(self, session):
        assert "# Datalog syntax" in session.ask("who is over 4?")
        assert "# Datalog syntax" in session.ask("who is under 4?")

    def test_brief_gives_only_the_examples_and_the_task(self, session):
        first = session.ask("who is over 4?")
        brief = session.ask("who is under 4?", brief=True)
        assert "# Datalog syntax" not in brief
        assert brief.startswith("The instructions, the syntax and the ")
        assert brief.endswith("# Question\nwho is under 4?")
        assert len(brief) < len(first) / 2

    def test_brief_does_not_need_an_earlier_ask(self, session):
        assert session.ask("who?", brief=True).endswith("# Question\nwho?")


class TestRefine:
    def test_an_answer_is_refined_from_its_query_and_rows(self, session):
        session.ask("who is over 4?")
        _answer(session)
        text = session.ask("and over 6?", refine="a1")
        assert "# Previous question\nwho is over 4?" in text
        assert "% over 4\nolder(n)" in text
        assert "bob" in text.split("# What happened when it ran")[1]
        assert "# New question\nand over 6?" in text

    def test_last_is_the_query_the_user_ran_after(self, session):
        session.ask("who is over 4?")
        _answer(session)
        session.repl("ans(n) :- person(n, a), (a > 6)")
        text = session.ask("and their ages?", refine="last")
        assert "(a > 6)" in text.split("# What happened")[0]

    def test_an_unknown_answer_is_told(self, session):
        from mcp.server.mcpserver.exceptions import ToolError

        with pytest.raises(ToolError, match="No answer 'a9'"):
            session.ask("and?", refine="a9")


TINY_ENGINE = """\
engines:
  tiny:
    sorts:
      study: {columns: [study_id], type: int}
      voxel: {columns: [i, j, k], type: int, space: voxel}
      value: {columns: [v], type: float}
    predicates:
      reports: {arguments: [study, voxel]}
      weight: {arguments: [voxel, value]}
"""


def test_an_answer_of_voxels_has_its_glass_brain_and_viewer(
    monkeypatch, tmp_path
):
    import nibabel as nib
    import numpy as np
    from neurolang_apps.utils import engine_registry

    engines = tmp_path / "engines.yaml"
    engines.write_text(TINY_ENGINE)
    monkeypatch.setattr(engine_registry, "ENGINES_YAML", engines)

    def build():
        nl = NeurolangPDL()
        nl.template = nib.Nifti1Image(
            np.ones((4, 4, 4), dtype=np.uint8), np.diag([2.0, 2, 2, 1])
        )
        nl.add_tuple_set(
            [(1, 2, 3, 0.25), (0, 0, 0, 0.5), (2, 2, 2, 0.75)],
            name="weight",
        )
        return nl

    session = McpSession("tiny", build, results_dir=tmp_path / "results")
    session.ask("Which voxels have a weight?")
    result = session.final_answer(
        "ans(i, j, k, v) :- weight(i, j, k, v)", "The weights.",
        ["the weight of each voxel"], "Which voxels have a weight?",
    )
    images = [c for c in result.content if c.type == "image"]
    assert len(images) == 1 and images[0].mime_type == "image/png"
    links = result.structured_content["links"]
    assert list(links) == [
        "viewer", "glass-brain", "result", "rows", "graph", "query", "index",
    ]
    assert result.content[0].text.split("\n\n")[1] == (
        f"**[Open the interactive viewer]({links['viewer']})**"
    )
    assert "| 0 | 0 | 0 | 0.5 |" in result.content[0].text
    resources = [c for c in result.content if c.type == "resource_link"]
    assert [(c.uri, c.title, c.mime_type) for c in resources[:3]] == [
        (links["viewer"], "a1: interactive viewer", "text/html"),
        (links["glass-brain"], "a1: glass brain (PNG)", "image/png"),
        (links["result"], "a1: NIfTI image", "application/gzip"),
    ]
    folder = next((tmp_path / "results").glob("*/a1"))
    assert (folder / "result.nii.gz").exists()
    assert (folder / "glass-brain.png").read_bytes()[:4] == b"\x89PNG"
    assert links["glass-brain"].endswith("a1/glass-brain.png")
    assert "| 2 | 2 | 2 | 0.75 |" in result.content[0].text.split(
        "by v, highest first")[1].splitlines()[3]
    assert "<html" in (folder / "view.html").read_text().lower()
    # the glass brain of the index opens the viewer, which is its first link
    index = (folder.parent / "index.html").read_text()
    hrefs = re.findall(r'href="([^"]+)"', index)
    assert hrefs[0] == "a1/view.html" and hrefs.count("a1/view.html") == 2
    assert re.search(
        r'<a [^>]*href="a1/view.html"[^>]*><img [^>]*src="a1/glass-brain.png"'
        r'[^>]*alt="[^"]+"', index
    )
    assert "Interactive viewer" in index
    heading = "a1: Which voxels have a weight?"
    assert f"<h1>{heading}</h1>" in (folder / "graph.html").read_text()
    assert heading in (folder / "view.html").read_text()
    assert (folder / "query.dl").read_text().startswith(
        f"% {heading}\n% The weights.\n% the weight of each voxel\n"
    )

    def failing(*args, **kwargs):
        raise ValueError("no glass brain")

    monkeypatch.setattr(nifti, "render_png", failing)
    result = session.final_answer(
        "ans(i, j, k, v) :- weight(i, j, k, v), (v > 0.3)", "Above 0.3.",
        ["the weights above 0.3"], "Which weights are above 0.3?",
    )
    assert result.structured_content["id"] == "a2"
    assert not [c for c in result.content if c.type == "image"]


def test_the_index_links_the_files_of_each_answer_in_order(session):
    _answer(session)
    result = _answer(session)
    page = (session.store.root / "index.html").read_text()
    assert result.structured_content["id"] == "a2"
    for ident in ("a1", "a2"):
        rows, query = f"{ident}/rows.csv", f"{ident}/query.dl"
        assert 0 < page.index(rows) < page.index(query)


def test_the_assistant_settings_need_no_provider(tmp_path):
    from neurolang_apps.utils.mcp_server import assistant_settings

    path = tmp_path / "llm.yaml"
    path.write_text("assistant:\n  query_memory_mb: 16000\n")
    assert assistant_settings(path).query_memory_mb == 16000
    assert assistant_settings(tmp_path / "none.yaml").query_memory_mb == (
        AssistantConfig().query_memory_mb
    )


def test_the_client_gets_text_images_and_structured_content(session):
    _, [result] = _client(session, ("final_answer", {
        "query": "ans(n) :- person(n, 5)", "explanation": "Bob.",
        "comments": ["the person of 5"], "question": "who is 5?",
    }))
    assert not result.is_error
    assert "bob" in result.content[0].text
    assert result.structured_content["id"] == "a1"


def test_a_lazy_engine_is_built_at_the_first_call(tmp_path):
    built = []

    def build():
        built.append(True)
        return _engine()

    session = McpSession("", build, results_dir=tmp_path, lazy=True)
    assert not built
    assert "bob" in _said(session.repl("ans(n) :- person(n, 5)"))
    assert built == [True]
    session.repl("ans(n) :- person(n, 3)")
    assert built == [True]


def test_the_log_tells_the_build_and_each_call(session, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="neurolang_apps.mcp"):
        _client(
            session,
            ("run_query", {"query": "ans(n) :- person(n, 5)"}),
            ("final_answer", {
                "query": "ans(n) :- person(n, 5)", "explanation": "Bob.",
                "comments": ["the person of 5"], "question": "who is 5?",
            }),
            ("final_answer", {
                "query": "ans(n) :- person(n, 5)", "explanation": "Bob.",
                "comments": [], "question": "who is 5?",
            }),
        )
    lines = [record.getMessage() for record in caplog.records]
    assert any(line.startswith("engine : built in") for line in lines)
    assert any(
        line.startswith("run_query query=ans(n) :- person(n, 5) -> ")
        for line in lines
    )
    assert any(
        "final_answer" in line and "-> accepted a1 (ans: 1 rows; 0 images)"
        in line for line in lines
    )
    assert any(
        "-> The answer is rejected: the query has 1 rules and 0 comments"
        in line for line in lines
    )


def test_an_answer_ends_with_the_references_of_neurolang(tmp_path):
    session = McpSession("neurosynth", _engine, results_dir=tmp_path)
    result = _answer(session)
    text = result.content[0].text
    references = text.split("### How to cite NeuroLang\n")[1].splitlines()
    assert [line[:16] for line in references] == [
        "1. Zanitti GE, S", "2. Iovene V, Zan",
    ]
    assert "Yarkoni" not in text  # the data's sources: .credits


def test_the_engine_is_built_with_its_text_embeddings_loaded(monkeypatch):
    """A query's forked process uses the model loaded before it: on macOS
    it could not load it (SIGABRT, similar_study)."""
    from types import SimpleNamespace

    from neurolang_apps.utils import engine_registry, mcp_server
    from neurolang_apps.utils import text_embeddings

    loaded = []
    nl = SimpleNamespace(text_embedding_indexes={"studies": object()})
    monkeypatch.setattr(
        engine_registry, "build_engine", lambda *args, **kwargs: nl
    )
    monkeypatch.setattr(text_embeddings, "preload", loaded.append)
    args = SimpleNamespace(
        engine="neurosynth", data_dir="d", resolution=2.0,
        no_engine_cache=False,
    )
    assert mcp_server.build_engine(args) is nl
    assert loaded == [nl]


class TestConfined:
    @pytest.fixture
    def confined(self, monkeypatch, tmp_path):
        from neurolang.confine import CONFINE_ENV

        data = tmp_path / "data"
        data.mkdir()
        monkeypatch.setenv(CONFINE_ENV, str(data))
        return McpSession("", _engine, results_dir=tmp_path / "results")

    def test_a_file_outside_the_data_is_not_read(self, confined, tmp_path):
        path = tmp_path / "private.csv"
        path.write_text("k,v\napi_key,secret\n")
        text = _said(confined.repl(f".load {path} private"))
        assert text.startswith("FAILED") and "secret" not in text

    def test_no_file_is_written(self, confined, tmp_path):
        confined.repl("ans(n) :- person(n, a)")
        result = confined.repl(f".save {tmp_path / 'out.csv'}")
        assert _said(result).startswith("FAILED")
        assert not (tmp_path / "out.csv").exists()

    def test_the_answers_files_are_written(self, confined, tmp_path):
        result = _answer(confined)
        assert result.structured_content["id"] == "a1"
        assert next((tmp_path / "results").glob("*/a1/rows.csv")).exists()


@pytest.mark.parametrize("command", [
    ".llm reload", ".ask which?", ".explain", ".llm which?",
])
def test_the_servers_own_assistant_is_refused(session, command):
    text = _said(session.repl(f"ans(n) :- person(n, a)\n{command}"))
    assert text.startswith("FAILED")
    assert "you are the assistant" in text


def test_the_session_is_confined_unless_unconfined(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from neurolang.confine import CONFINE_ENV
    from neurolang_apps.utils.mcp_server import confine

    monkeypatch.setenv(CONFINE_ENV, "")  # restored after the test
    monkeypatch.delenv(CONFINE_ENV)
    args = SimpleNamespace(
        unconfined=True, data_dir=tmp_path / "d", results_dir=tmp_path / "r"
    )
    assert confine(args) is None and CONFINE_ENV not in os.environ
    args.unconfined = False
    roots = confine(args)
    assert roots == [(tmp_path / "d").resolve(), (tmp_path / "r").resolve()]
    assert os.environ[CONFINE_ENV].split(os.pathsep) == list(map(str, roots))


class TestLimits:
    def test_a_repl_query_runs_within_the_limits(self, tmp_path, monkeypatch):
        from neurolang_apps.utils import mcp_server
        from neurolang_apps.utils.llm.validation import Preview

        calls = []

        def stopped(nl, text, language, rows, engine, timeout, memory, cells):
            calls.append((text, timeout, memory, cells))
            return Preview(False, "The query ran for more than 7 s and was "
                           "stopped: restrict it.")

        monkeypatch.setattr(mcp_server, "run_preview", stopped)
        session = McpSession(
            "", _engine, results_dir=tmp_path,
            config=AssistantConfig(query_timeout=7, query_memory_mb=99),
            limits={"max_cells": 1234},
        )
        text = _said(session.repl("ans(n) :- person(n, a)"))
        assert text.startswith("FAILED") and "was stopped" in text
        assert calls == [("ans(n) :- person(n, a)", 7, 99, 1234)]
        text = _said(
            session.repl("older(n) :- person(n, a), (a > 4)\n.predicates")
        )
        assert "older" in text and len(calls) == 1  # no query: no preview

    def test_a_repl_query_is_shown_not_run_again(self, session):
        text = _said(session.repl("ans(n) :- person(n, a), (a > 4)"))
        assert "not run again" in text and "bob\ncarol" in text

    def test_the_rows_of_repl_are_capped(self, tmp_path):
        def build():
            nl = _engine()
            nl.add_tuple_set([(i,) for i in range(600)], name="number")
            return nl

        session = McpSession(
            "", build, results_dir=tmp_path, limits={"max_repl_rows": 5}
        )
        text = _said(session.repl("ans(i) :- number(i)", max_rows=10_000))
        assert "(5 of 600 rows" in text

    def test_an_answer_too_large_to_keep_is_refused(self, session):
        session.limits["max_cells"] = 1
        result = _answer(session)
        assert "too large to show here" in result.content[0].text
        assert not session.answers


@pytest.mark.parametrize("given, built", [([], 2.0), (["-r", "1"], 1.0)])
def test_the_engine_of_mcp_is_on_a_grid_of_2_mm(given, built, monkeypatch):
    from neurolang_apps.utils import mcp_server

    seen = []
    monkeypatch.setattr(
        mcp_server, "main", lambda args, program: seen.append(args.resolution)
    )
    main(["--mcp", "--engine", "neurosynth", *given])
    assert seen == [built]


def test_the_answers_of_old_sessions_are_removed(tmp_path):
    import time

    from neurolang_apps.utils.mcp_server import ResultStore

    old, recent = tmp_path / "20261001-120000-0a1b2c3d", (
        tmp_path / "20261117-120000-0a1b2c3d"
    )
    mine = tmp_path / "notes"
    for folder in (old, recent, mine):
        folder.mkdir()
    week_ago = time.time() - 8 * 86400
    for folder in (old, mine):
        os.utime(folder, (week_ago, week_ago))
    ResultStore(tmp_path, keep_days=0)
    assert old.exists()
    ResultStore(tmp_path, keep_days=7)
    assert not old.exists() and recent.exists() and mine.exists()


def test_the_files_of_the_server_are_its_users_only(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from neurolang.confine import CONFINE_ENV
    from neurolang_apps.utils import mcp_server

    monkeypatch.setenv(CONFINE_ENV, "")
    log = tmp_path / "mcp.log"
    monkeypatch.setattr(
        mcp_server, "McpSession", lambda *a, **k: SimpleNamespace()
    )
    monkeypatch.setattr(
        mcp_server, "server",
        lambda session: SimpleNamespace(run=lambda transport: None),
    )
    args = SimpleNamespace(
        unconfined=True, data_dir=tmp_path, results_dir=tmp_path,
        log=str(log), build_on_first_call=True, keep_results=7, engine="",
        limits={},
    )
    umask = os.umask(0o022)
    try:
        mcp_server.main(args)
        assert os.umask(0o022) == 0o077
    finally:
        os.umask(umask)
        for handler in list(mcp_server.log.handlers):
            mcp_server.log.removeHandler(handler)
            handler.close()
        mcp_server.log.propagate = True
        mcp_server.log.setLevel(0)
    assert oct(log.stat().st_mode & 0o777) == "0o600"


def test_a_cancelled_call_stops_the_query_it_runs(monkeypatch):
    import threading

    import anyio
    from neurolang_apps.utils import mcp_server

    freed = threading.Event()

    def stop_queries():  # the query's process killed: the call returns
        freed.set()
        return 1

    monkeypatch.setattr(mcp_server.validation, "stop_queries", stop_queries)

    async def call():
        with anyio.move_on_after(0.2) as scope:
            await mcp_server.logged("run_query", {}, lambda: freed.wait(5))
        return scope.cancelled_caught

    assert anyio.run(call)
    assert freed.wait(1)


def test_stop_queries_stops_a_running_query(forking, monkeypatch):
    import threading
    import time

    import neurolang_apps
    from neurolang_apps.utils.llm import validation

    monkeypatch.setattr(neurolang_apps, "BLAS_FORK_SAFE", True)
    raised = []

    def run():
        try:
            validation.in_child(lambda: time.sleep(30), 60, None)
        except validation.QueryStopped:
            raised.append(True)

    thread = threading.Thread(target=run)
    start = time.monotonic()
    thread.start()
    while not validation.RUNNING and time.monotonic() - start < 10:
        time.sleep(0.05)
    assert validation.stop_queries() == 1
    thread.join(10)
    assert raised == [True] and time.monotonic() - start < 10
    assert not validation.RUNNING and not validation.STOPPED


def test_a_markdown_cell_is_short_and_one_line():
    from neurolang_apps.utils.mcp_server import markdown_cell

    assert markdown_cell(0.123456789) == "0.1235"
    assert markdown_cell("a|b\nc") == "a\\|b c"
    assert markdown_cell(None) == "" and markdown_cell(7) == "7"


class TestHttp:
    HEADERS = {
        "content-type": "application/json",
        "accept": "application/json, text/event-stream",
        "host": "repl.example.org", "mcp-protocol-version": "2025-06-18",
    }

    def _rpc(self, bridge, method, params=None):
        import json

        status, headers, body = bridge.call(
            "POST", "/mcp", self.HEADERS, json.dumps({
                "jsonrpc": "2.0", "id": 1, "method": method,
                "params": params or {},
            }).encode(),
        )
        return status, json.loads(body)

    def test_the_http_app_answers_through_the_bridge(self, session):
        from neurolang_apps.utils.mcp_server import HttpBridge, http_app

        bridge = HttpBridge(http_app(session))
        status, answer = self._rpc(bridge, "initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        })
        assert status == 200 and "NeuroLang" in (
            answer["result"]["instructions"]
        )
        status, answer = self._rpc(bridge, "tools/call", {
            "name": "run_query",
            "arguments": {"query": "ans(n) :- person(n, 5)"},
        })
        assert status == 200
        assert "bob" in answer["result"]["content"][0]["text"]

    def test_links_under_a_base_url(self, tmp_path):
        from neurolang_apps.utils.mcp_server import ResultStore

        store = ResultStore(tmp_path, token_bytes=16,
                            base_url="https://repl.example.org/mcp/files/")
        assert len(store.root.name.rsplit("-", 1)[1]) == 32
        path = store.folder("a1") / "view.html"
        path.write_text("x")
        assert store.link(path) == (
            "https://repl.example.org/mcp/files/"
            f"{store.root.name}/a1/view.html"
        )


def _floats():
    nl = _engine()
    nl.add_tuple_set([("a", 0.2), ("b", 0.9), ("c", 0.5)], name="score")
    return nl


class TestUsability:
    def test_a_result_is_ordered_by_its_value(self, tmp_path):
        session = McpSession("", _floats, results_dir=tmp_path)
        text = session.final_answer(
            "ans(n, v) :- score(n, v)", "Scores.", ["each score"],
            "what are the scores?",
        ).content[0].text
        assert "### Result (3 rows, by v, highest first)\n| n | v |\n" \
            "|---|---|\n| b | 0.9 |\n| c | 0.5 |\n| a | 0.2 |" in text

    def test_the_answers_have_an_index_and_records(self, session, tmp_path):
        session.ask("who is over 4?")
        result = _answer(session)
        index = result.structured_content["links"]["index"]
        page = next(tmp_path.glob("*/index.html"))
        assert index == page.resolve().as_uri()
        assert "who is over 4?" in page.read_text()
        assert 'href="a1/rows.csv"' in page.read_text()
        # a page for a phone, in the language it is in, its answer first
        text = page.read_text()
        assert re.search(r"<html[^>]* lang=", text) and "viewport" in text
        assert text.index("who is over 4?") < text.index("Who is over 4.") \
            < text.index('href="a1/rows.csv"')
        # what it gave, as a table, and its query, folded
        assert "the query gave 2 rows" in text
        assert re.findall(r"<td[^>]*>([^<]*)</td>", text) == ["bob", "carol"]
        assert "% over 4\nolder(n)" in text
        record = json.loads(next(tmp_path.glob("*/a1/answer.json"))
                            .read_text())
        assert record["question"] == "who is over 4?"

    def test_the_index_shows_the_rows_as_a_table(self, tmp_path):
        session = McpSession("", _floats, results_dir=tmp_path)
        session.limits["answer_rows"] = 2
        session.final_answer(
            "ans(n, v) :- score(n, v)", "Scores <b>.", ["each <score>"],
            "what are the scores?",
        )
        text = next(tmp_path.glob("*/index.html")).read_text()
        assert "the query gave 3 rows, the first 2" in text
        assert re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', text) == [
            "n", "v"
        ]
        # as the answer shows them: to 4 digits, the highest first
        assert re.findall(r"<td[^>]*>([^<]*)</td>", text) == [
            "b", "0.9", "c", "0.5"
        ]
        assert "<b>" not in text and "Scores &lt;b&gt;." in text
        assert "<score>" not in text

    def test_the_index_tells_what_a_query_without_rows_gave(self, tmp_path):
        session = McpSession("", _engine, results_dir=tmp_path)
        query = "ans(n) :- person(n, a), (a > 40)"
        assert _answer(session, query, ["over 40"]).is_error
        assert not _answer(session, query, ["over 40"]).is_error  # asked again
        text = next(tmp_path.glob("*/index.html")).read_text()
        assert "<table" not in text and "The query ran and gave no rows." in text

    def test_the_index_leaves_out_what_an_answer_lacks(self, tmp_path):
        session = McpSession("", _engine, results_dir=tmp_path)
        session.final_answer(OLDER, "", ["over 4", "the older"], "")
        text = next(tmp_path.glob("*/index.html")).read_text()
        assert '<p class="answer">' not in text
        assert "(no question)" in text and "Show the query" in text
        session.answers["a1"].commented = ""
        from neurolang_apps.utils.mcp_server import index_page
        assert "Show the query" not in index_page([*session.answers.values()])

    def test_the_files_of_the_index_are_quoted(self, tmp_path):
        from neurolang_apps.utils.mcp_server import Answer, index_page

        answer = Answer("a1", "q", "ans(x)", "ans(x)", "e", "", [], {
            "rows-a b&c": "file:///x/a1/rows-a%20b%26c.csv",
        })
        page = index_page([answer])
        assert re.findall(r'href="([^"]+)"', page) == [
            "a1/rows-a%20b%26c.csv"
        ]

    def test_an_earlier_sessions_answer_is_listed_and_refined(self, tmp_path):
        first = McpSession("", _engine, results_dir=tmp_path)
        first.ask("who is over 4?")
        _answer(first)
        later = McpSession("", _engine, results_dir=tmp_path)
        listed = later.list_answers()
        ident = f"{first.store.root.name}/a1"
        assert f"`{ident}`: who is over 4?" in listed
        text = later.ask("and over 6?", refine=ident)
        assert "# Previous question\nwho is over 4?" in text

    def test_status_tells_the_engine_and_the_confinement(self, session):
        session.about = {"Grid": "2.0 mm"}
        session.session()
        text = session.status()
        assert "built" in text and "Grid: 2.0 mm" in text
        assert "Statements: not confined" in text

    def test_examples_give_topics_then_questions(self):
        session = McpSession("neurosynth", _engine)
        topics = session.examples()
        assert topics.startswith("Topics of the example questions")
        topic = topics.splitlines()[1][2:].rsplit(" (", 1)[0]
        assert session.examples(topic).startswith("- ")
        assert "No topic 'nope'" in session.examples("nope")


def test_the_mcp_options_come_from_their_file(monkeypatch, tmp_path, capsys):
    config = tmp_path / "mcp.yaml"
    config.write_text("resolution: 1.0\nlog: ~/mcp.log\n"
                      "allow_dir: [/data/maps]\n")
    monkeypatch.setenv("NEUROLANG_MCP_CONFIG", str(config))
    main(["--mcp", "--engine", "neurostore", "--print-mcp-command"])
    command = capsys.readouterr().out
    assert command.startswith("claude mcp add --scope user neurolang -- ")
    assert "--engine neurostore" in command and "--resolution 1.0" in command
    home = os.path.expanduser("~")
    assert f"--data-dir {home}/neurolang_data" in command
    assert f"--log {home}/mcp.log" in command
    assert "--allow-dir /data/maps" in command
    config.write_text("nope: 1\n")
    with pytest.raises(SystemExit):
        main(["--mcp", "--print-mcp-command"])


def test_the_mcp_limits_come_from_their_file(monkeypatch, tmp_path):
    from neurolang_apps.utils import mcp_server
    from neurolang_apps.utils.llm.config import DEFAULTS

    config = tmp_path / "mcp.yaml"
    config.write_text("max_repl_rows: 100\nkeep_results: 3\n")
    monkeypatch.setenv("NEUROLANG_MCP_CONFIG", str(config))
    served = []
    monkeypatch.setattr(
        mcp_server, "main", lambda args, program="": served.append(args)
    )
    main(["--mcp", "--engine", "neurostore"])
    [args] = served
    assert args.limits == {"max_repl_rows": 100} and args.keep_results == 3
    session = McpSession(
        "", _engine, results_dir=tmp_path, limits=args.limits
    )
    assert session.limits["max_repl_rows"] == 100
    assert session.limits["max_rows"] == DEFAULTS["mcp"]["max_rows"]


def test_the_limits_given_are_over_the_defaults(tmp_path):
    session = McpSession(
        "", _engine, results_dir=tmp_path, limits={"max_rows": 5}
    )
    assert session.limits["max_rows"] == 5
    assert session.limits.keys() == McpSession(
        "", _engine, results_dir=tmp_path
    ).limits.keys()


def test_print_mcp_command_does_not_need_httpx(monkeypatch, capsys):
    import sys

    monkeypatch.setitem(sys.modules, "httpx", None)
    for name in list(sys.modules):
        if name.startswith("neurolang_apps.utils.llm"):
            monkeypatch.delitem(sys.modules, name)
    main(["--mcp", "--engine", "neurostore", "--print-mcp-command"])
    assert capsys.readouterr().out.startswith("claude mcp add")


def test_a_long_output_is_cut_within_its_limit_telling_how_to_narrow_it(
    tmp_path
):
    from neurolang_apps.utils.mcp_server import NARROW

    limit = len(NARROW) + 100
    session = McpSession(
        "", _engine, results_dir=tmp_path,
        limits={"max_output_chars": limit},
    )
    for text in (
        _said(session.repl(".help")),
        _said(session.call("list_predicates")),
    ):
        assert "more characters" in text
        assert text.endswith(NARROW)
        assert len(text) <= limit
    full = McpSession("", _engine, results_dir=tmp_path)
    assert "more characters" not in _said(full.call("list_predicates"))


def test_an_allowed_folder_is_read_confined(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from neurolang.confine import CONFINE_ENV
    from neurolang_apps.utils.mcp_server import confine

    monkeypatch.setenv(CONFINE_ENV, "")
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "pets.csv").write_text("name,pet\nalice,zebrafish\n")
    confine(SimpleNamespace(
        unconfined=False, data_dir=tmp_path / "d",
        results_dir=tmp_path / "r", allow_dir=[str(maps)],
    ))
    session = McpSession("", _engine, results_dir=tmp_path / "r")
    assert "zebrafish" in _said(session.repl(
        f".load {maps / 'pets.csv'} pets\nans(n, p) :- pets(n, p)"
    ))
    text = _said(session.repl(f".load {tmp_path / 'outside.csv'} x"))
    assert text.startswith("FAILED") and "--allow-dir" in text


def test_a_variable_projected_in_several_brackets_is_noted_once(tmp_path):
    def engine():
        nl = _engine()
        for name in ("seen", "found"):
            nl.add_probabilistic_facts_from_tuples([(0.5, 1)], name=name)
        return nl

    session = McpSession("", engine, results_dir=tmp_path)
    query = "ans(u, v) :- PROB[seen(x)] = u, PROB[found(x)] = v"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        text = _said(session.call("run_query", query=query))
        session.inspect(query)
        session.why(query, [0.5, 0.5])
    assert [w for w in caught if "each its own" in str(w.message)] == []
    assert text.count("project x, each its own") == 1
