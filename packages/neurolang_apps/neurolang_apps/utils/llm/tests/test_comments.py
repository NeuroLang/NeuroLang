"""Tests of the comment line explaining each rule of the query."""

import json

import pytest

from ..agent import ReactAgent
from ..comments import (
    comment_rules,
    comment_text,
    commented_query,
    description,
    parse_comments,
    parse_sentences,
    rule_name,
    rule_starts,
    split_rules,
)
from ..validation import check_query
from .fakes import ScriptedClient, assistant_config, provider

QUERY = """\
pain(s) :- mentions(s, 'pain')
counts(t, count(s)) :- mentions(s, t),
    pain(s)
ans(t, n) :- counts(t, n)"""


def test_split_datalog_rules():
    rules = split_rules(QUERY)
    assert rules == [
        "pain(s) :- mentions(s, 'pain')",
        "counts(t, count(s)) :- mentions(s, t),\n    pain(s)",
        "ans(t, n) :- counts(t, n)",
    ]


def test_split_datalog_rules_open_brackets_and_comments():
    query = (
        "% an old comment\n"
        "p(x) :- q(x, (\n  1))\n"
        "ans(x) :- p(x), (x == 'a, b :-')"
    )
    assert split_rules(query) == [
        "p(x) :- q(x, (\n  1))", "ans(x) :- p(x), (x == 'a, b :-')",
    ]


def test_parse_comments():
    text = '```json\n["The studies mentioning pain", "Count %"]\n```'
    assert parse_comments(text, 2) == [
        "The studies mentioning pain", "Count",
    ]
    with pytest.raises(ValueError, match="2 strings"):
        parse_comments('["one"]', 2)
    with pytest.raises(ValueError, match="no JSON list"):
        parse_comments("Sure!", 1)


def test_commented_query_runs(nl):
    rules = split_rules(QUERY)
    commented = commented_query(rules, ["pain studies", "", "the answer"])
    assert commented.splitlines()[0] == "% pain studies"
    assert "% \n" not in commented
    assert check_query(nl, commented, "datalog").ok


PAIN = "ans(s) :- mentions(s, 'pain')"
FINAL = "Action: final_answer\nAction Input: " + json.dumps(
    {"query": PAIN, "explanation": "x"}
)


def _react(nl, replies, **options):
    steps = []
    react = ReactAgent(
        nl, provider(), assistant_config(comment_rules=True, **options),
        "datalog", client=ScriptedClient(replies), on_step=steps.append,
    )
    return react, steps


def test_the_accepted_query_is_commented(nl):
    react, steps = _react(nl, [FINAL, '["The studies mentioning pain"]'])
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN
    assert result.commented == f"% The studies mentioning pain\n{PAIN}"
    assert result.calls == 2
    assert steps[-1].action == "comment_rules"
    request = react.client.requests[-1]["messages"]
    assert "1. " + PAIN in request[1]["content"]
    assert "Which studies mention pain?" in request[1]["content"]


def test_a_reply_without_comments_keeps_the_query(nl):
    react, steps = _react(nl, [FINAL, "The query finds the studies."])
    result = react.run("Which studies mention pain?")
    assert result.valid and result.query == PAIN
    assert result.commented == ""
    assert "No comments" in steps[-1].observation


def test_no_comments_without_a_valid_query(nl):
    react, _ = _react(nl, ["I do not know."], max_steps=1)
    result = react.run("Which studies mention pain?")
    assert not result.valid and len(react.client.requests) == 1


def test_split_rules_pairs_each_rule_with_the_comments_above_it():
    query = (
        "% about p\n% more\np(x) :- q(x, (\n  1))\n"
        "ans(x) :-\n% inside the rule\n    p(x)"
    )
    assert split_rules(query, comments=True) == [
        (["% about p", "% more"], "p(x) :- q(x, (\n  1))"),
        ([], "ans(x) :-\n    p(x)"),
    ]
    assert split_rules(query) == [
        "p(x) :- q(x, (\n  1))", "ans(x) :-\n    p(x)",
    ]


def test_rule_name_is_the_predicate_of_the_head():
    assert rule_name("ans(x) :- p(x)") == "ans"
    assert rule_name("`my_pred`(x) :- p(x)") == "my_pred"
    assert rule_name("p(x) :: 0.5 :- q(x)") == "p"


def test_parse_sentences():
    text = (
        '```json\n[{"sentence": " Pain\\n studies. ", "rules": [1, 2]}]'
        "\n```"
    )
    assert parse_sentences(text, 2) == [("Pain studies.", [1, 2])]
    for bad in (
        '[{"sentence": "x", "rules": [3]}]',
        '[{"sentence": "x", "rules": [0]}]',
        '[{"sentence": "x", "rules": ["1"]}]',
        '[{"sentence": " ", "rules": [1]}]',
        '[{"sentence": "x"}]', '["x"]', "[]", "Sure!", "[{",
    ):
        with pytest.raises(ValueError):
            parse_sentences(bad, 2)


def test_commented_rules_are_not_asked_again():
    asked = []

    def complete(messages):
        asked.append(messages)
        return type("Reply", (), {"text": '["new"]'})

    query = "% mine\np(x) :- q(x)\nans(x) :- p(x)"
    notes = comment_rules(complete, "?", query)
    assert comment_text(query, notes) == (
        "% mine\np(x) :- q(x)\n% new\nans(x) :- p(x)"
    )
    assert "1. ans(x)" in asked[0][-1]["content"]
    asked.clear()
    commented = comment_text(query, notes)
    notes = comment_rules(complete, "?", commented)
    assert not asked and comment_text(commented, notes) == commented


def test_the_comments_are_asked_for_the_general_idea_first():
    asked = []

    def complete(messages):
        asked.append(messages)
        return type("Reply", (), {"text": json.dumps(["a"] * len(rules))})

    rules = ["p(x) :- q(x)", "ans(x) :- p(x)"]
    comment_rules(complete, "Which?", "\n".join(rules), "Idea.")
    system, user = asked[0][0]["content"], asked[0][-1]["content"]
    assert "general idea" in system
    assert user.index("Idea.") < user.index("1. p(x)")
    rules = rules[:1]
    comment_rules(complete, "Which?", rules[0])
    assert "General idea" not in asked[1][-1]["content"]


TEXT = (
    "% header\n% about p\np(x) :- q(x)\n\nans(x) :-\n   % pick\n"
    "   p(x)\n% TODO later\n% old(x) :- foo(x)"
)


def test_comment_text_adds_only_the_missing_notes_in_the_text():
    def complete(messages):
        return type("Reply", (), {"text": '["the answer"]'})

    notes = comment_rules(complete, "?", TEXT)
    commented = comment_text(TEXT, notes)
    lines = commented.splitlines()
    assert [n for n in lines if n not in TEXT.splitlines()] == [
        "% the answer"
    ]
    assert lines.index("% the answer") + 1 == lines.index("ans(x) :-")
    assert [n for n in lines if n != "% the answer"] == TEXT.splitlines()
    notes = comment_rules(complete, "?", commented)
    assert comment_text(commented, notes) == commented


def test_a_commented_out_rule_is_no_description_of_the_next_rule():
    asked = []

    def complete(messages):
        asked.append(messages)
        return type("Reply", (), {"text": '["new"]'})

    query = "% old(x) :- foo(x)\nans(x) :- p(x)"
    notes = comment_rules(complete, "?", query)
    assert asked and comment_text(query, notes) == (
        "% old(x) :- foo(x)\n% new\nans(x) :- p(x)"
    )


def test_a_long_comment_is_cut_at_a_word_with_an_ellipsis():
    long = " ".join(["word"] * 200)
    (cut,) = parse_comments(json.dumps([long]), 1)
    assert cut.endswith("\N{HORIZONTAL ELLIPSIS}") and len(cut) <= 401
    assert cut[:-1].split() == ["word"] * len(cut[:-1].split())
    assert parse_comments('["short"]', 1) == ["short"]


@pytest.mark.parametrize("ending", [
    ",", ":-", "\N{LEFTWARDS ARROW}", "&", "|", "\N{LOGICAL AND}",
    "\N{LOGICAL OR}",
])
def test_a_line_ending_with_a_connective_continues_the_rule(ending):
    assert split_rules(f"p(x) {ending}\nb(x)\nq(x) :- b(x)") == [
        f"p(x) {ending}\nb(x)", "q(x) :- b(x)",
    ]


def test_an_indented_line_does_not_continue_the_rule_above_it():
    # as tui/statements.py splits: a rule ends where its brackets and
    # connectives do, whatever the next line's indentation
    query = "  p(x) :- b(x)\n  q(x) :- b(x)\n  r(x) :- q(x),\n  b(x)"
    assert split_rules(query) == [
        "  p(x) :- b(x)", "  q(x) :- b(x)", "  r(x) :- q(x),\n  b(x)",
    ]
    assert rule_starts(query) == [0, 1, 2]


@pytest.mark.parametrize("neck", [":-", "\N{LEFTWARDS ARROW}"])
def test_a_commented_out_rule_of_either_neck_is_no_description(neck):
    assert description([f"% old(x) {neck} foo(x)", "% a note"]) == ["% a note"]


def test_a_reply_followed_by_text_with_brackets_is_parsed():
    reply = '[{"sentence": "x", "rules": [1]}]\nSee [1] and [2].'
    assert parse_sentences(reply, 1) == [("x", [1])]
    assert parse_comments('Here: ["a"] [done]', 1) == ["a"]
