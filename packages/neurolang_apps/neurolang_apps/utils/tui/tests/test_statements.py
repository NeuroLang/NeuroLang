"""Tests for the splitting of the REPL input into statements."""

import pytest

pytest.importorskip("prompt_toolkit")
pytest.importorskip("rich")

from neurolang_apps.utils.tui.statements import (  # noqa: E402
    is_complete,
    split_statements,
)


@pytest.mark.parametrize("text, complete", [
    ("ans(x) :- P(x)", True),
    ("ans(x) :-", False),
    ("ans(x) :- P(x),", False),
    ("ans(x) :- P(x", False),
    ("ans(x) :- P(x, ')')", True),
    ("ans(x) :- P(x, '(')", True),
    (".help", True),
    ("", True),
    ("ans(x) :-  % the head", False),
    ("ans(x) :- P(x)  % all of P", True),
])
def test_is_complete(text, complete):
    assert is_complete(text) is complete


def test_split_statements_multi_line_and_commands():
    lines = [
        "ans(x) :-\n", "    P(x),\n", "    Q(x)\n", ".more\n", "\n",
        "a(x) :- P(x)\n", "ans(x) :- a(x)\n",
    ]
    assert list(split_statements(lines)) == [
        "ans(x) :-\n    P(x),\n    Q(x)", ".more", "a(x) :- P(x)",
        "ans(x) :- a(x)",
    ]


def test_split_statements_blank_line_ends_incomplete_statement():
    lines = ["ans(x) :- P(x\n", "\n", ".quit\n"]
    assert list(split_statements(lines)) == [
        "ans(x) :- P(x", ".quit",
    ]


def test_split_at_commands_keeps_programs_whole():
    from neurolang_apps.utils.tui.statements import split_at_commands

    text = (
        "a(x) :- b(x)\nc(x) :- a(x)\n\n.sort x\n  .head 5\n"
        "ans(x) :-\n  c(x)"
    )
    assert split_at_commands(text) == [
        "a(x) :- b(x)\nc(x) :- a(x)", ".sort x", ".head 5",
        "ans(x) :-\n  c(x)",
    ]
    assert split_at_commands("ans(x) :- P(x)") == ["ans(x) :- P(x)"]


def test_split_statements_skips_comment_lines():
    """A ``%`` comment line between statements is no statement; within a
    statement of several lines, it stays in it, for the parser."""
    lines = [
        "% the rules\n", "a(x) :- P(x)\n", "  % the head\n", ".head 5\n",
        "ans(x) :-\n", "% inside\n", "  a(x)\n",
    ]
    assert list(split_statements(lines)) == [
        "a(x) :- P(x)", ".head 5", "ans(x) :-\n% inside\n  a(x)",
    ]


def test_split_at_commands_drops_comment_only_programs():
    from neurolang_apps.utils.tui.statements import split_at_commands

    text = (
        "% the rules\na(x) :- b(x)\n% sort\n.sort x\n% page\n.head 5\n"
        "ans(x) :- a(x)\n% view\n.view"
    )
    assert split_at_commands(text) == [
        "% the rules\na(x) :- b(x)\n% sort", ".sort x", ".head 5",
        "ans(x) :- a(x)\n% view", ".view",
    ]


def test_describe_keeps_the_lines_under_it_up_to_the_next_command():
    from neurolang_apps.utils.tui.statements import split_at_commands

    text = ".describe\n% note\nans(x) :- p(x)\n\n.quit\nq(x) :- p(x)"
    # the argument stops at the next dot-command, which runs as ever
    assert split_at_commands(text) == [
        ".describe \n% note\nans(x) :- p(x)", ".quit", "q(x) :- p(x)",
    ]
    assert split_at_commands(".head 5\n" + text)[:2] == [
        ".head 5", ".describe \n% note\nans(x) :- p(x)",
    ]
    assert split_at_commands(".describe\n.quit") == [".describe", ".quit"]
    assert split_at_commands(".describe") == [".describe"]
    again = split_at_commands(".describe \n% note\nans(x) :- p(x)")
    assert again == [".describe \n% note\nans(x) :- p(x)"]
