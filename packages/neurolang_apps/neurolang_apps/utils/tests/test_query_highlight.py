"""Tests of the syntax highlighting of queries."""

import io

import pytest

from neurolang.frontend.datalog.standard_syntax import strip_comment
from neurolang_apps.utils import query_highlight
from neurolang_apps.utils.query_highlight import ansi, highlight, tokens


def kinds(line):
    return [(kind, text) for kind, text in tokens(line) if kind]


def test_datalog_tokens():
    assert kinds("ans(s, p) :- PROB[a(s)] = p, (p > 0.5), ~b(s, 'x')") == [
        ("keyword", "ans"), ("operator", ":-"), ("keyword", "PROB"),
        ("predicate", "a"), ("operator", "="), ("operator", ">"),
        ("number", "0.5"), ("operator", "~"), ("predicate", "b"),
        ("string", "'x'"),
    ]


def test_comments():
    assert kinds("% the studies (all) of 'pain'") == [
        ("comment", "% the studies (all) of 'pain'"),
    ]
    assert kinds("a(s, '50%') % note") == [
        ("predicate", "a"), ("string", "'50%'"), ("comment", "% note"),
    ]


@pytest.mark.parametrize("line, said", [
    ("d(x, 'a%b') % 'c'", [("predicate", "d"), ("string", "'a%b'")]),
    ("`a%b`(x) % `c`", [("predicate", "`a%b`")]),
    ("d(x), `ans`(x)", [("predicate", "d"), ("predicate", "`ans`")]),
    ("<http://a.org/b%20c>(x) % c", [("predicate", "<http://a.org/b%20c>")]),
    ("d(x, <http://a.org/b%20c>)", [("predicate", "d")]),
    ("d(x), `a % c", [("predicate", "d")]),
    ("p(x), (x < 3) % c", [
        ("predicate", "p"), ("operator", "<"), ("number", "3"),
    ]),
])
def test_a_percent_starts_a_comment_where_the_parser_reads_one(line, said):
    comment = line[len(strip_comment(line)):]
    assert kinds(line) == said + ([("comment", comment)] if comment else [])


def test_ansi_keeps_the_lines():
    text = ansi("q(s) :- study(s)\nans(s) :- q(s)")
    assert text.count("\n") == 1
    assert "\033[34mq\033[0m(s) \033[1;34m:-\033[0m" in text
    assert "\033[" not in highlight("ans(s) :- q(s)", "datalog",
                                    io.StringIO())


def test_colour_only_on_a_terminal(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    assert query_highlight.use_color(Terminal())
    assert not query_highlight.use_color(io.StringIO())
    monkeypatch.setenv("NO_COLOR", "1")
    assert not query_highlight.use_color(Terminal())
