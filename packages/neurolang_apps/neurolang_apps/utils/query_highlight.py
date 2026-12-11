"""
Syntax highlighting of Datalog queries.

:func:`tokens` splits a line of a query into fragments of the kinds
``comment``, ``keyword``, ``operator``, ``predicate``, ``string`` and
``number`` (or ``""`` for the rest): a ``%`` outside a string starts a
comment, to the end of the line. The grammar's keywords (``PROB``,
``AGGREGATE``…), its operators (``:-``, ``~``, ``//``, comparisons…, and
those of the logic notation, ``←``, ``∧``, ``∨``…) and the predicates
applied to arguments are highlighted, the probabilistic facts and choices
(:func:`probabilistic_kinds`) as ``fact`` and ``choice``; strings and
numbers are highlighted too.

The REPL styles the fragments as it edits a line, and :func:`highlight`
colours a query with ANSI codes for a terminal.
"""

import os
import re

from neurolang.frontend.datalog.standard_syntax import compiled_grammar

_TOKEN = re.compile(
    r"""(?P<string>"[^"]*"?|'[^']*'?)"""
    r"|(?P<comment>%.*)"
    r"|(?P<number>\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
    r"|(?P<word>[A-Za-z_][A-Za-z0-9_]*)(?P<call>\s*\()?"
    r"|(?P<operator>:~:|:-|::|:=|-:|//|==|<=|>=|!=|\*\*|[^\w\s])"
)

_KEYWORD = re.compile(r"[A-Za-z][A-Za-z_]+|a")
_ALTERNATIVES = re.compile(r"\(\?:([^()]+)\)")


def terminal_words(pattern) -> list:
    """
    Return the keywords a terminal *pattern* of the grammar matches.

    A string pattern gives its word, a regular expression made of
    alternatives, as ``(?:True|⊤)``, gives each of them that is a word;
    other patterns, and punctuation, give none.
    """
    if pattern.type == "str":
        candidates = [pattern.value]
    else:
        match = _ALTERNATIVES.fullmatch(pattern.value)
        candidates = match.group(1).split("|") if match else []
    return [word for word in candidates if _KEYWORD.fullmatch(word)]


# The keywords of the Datalog grammar: the words of its terminals.
DATALOG_KEYWORDS = frozenset(
    word
    for terminal in compiled_grammar().terminals
    for word in terminal_words(terminal.pattern)
)

# The operators of the Datalog grammar that are highlighted.
DATALOG_OPERATORS = frozenset({
    ":-", "\N{LEFTWARDS ARROW}", "-:", "\N{RIGHTWARDS ARROW}", "~",
    "\N{NOT SIGN}", "//", "|", "::", ":~:", "^", ":=", "==", "!=", "<",
    "<=", ">", ">=", "=", "&", "\N{LOGICAL AND}", "\N{THERE EXISTS}",
    "\N{LOGICAL OR}", "\N{FOR ALL}", "\N{NOT EQUAL TO}",
    "\N{LESS-THAN OR EQUAL TO}", "\N{GREATER-THAN OR EQUAL TO}",
})

# The ANSI colours of the kinds of fragments, readable on light and dark
# terminals, as the REPL shows them.
ANSI = {
    "comment": "3;37",
    "keyword": "1;35",
    "operator": "1;34",
    "predicate": "34",
    "string": "32",
    "number": "36",
    "fact": "33",
    "choice": "1;31",
}


def word_sets() -> dict:
    """
    Return the words and operators the highlighting knows, as lists of
    strings for a page to highlight as the terminal does (the REPL in the
    browser, ``doc/_static/repl/highlight.js``).
    """
    return {
        "datalog_keywords": sorted(DATALOG_KEYWORDS),
        "datalog_operators": sorted(DATALOG_OPERATORS),
    }


def probabilistic_kinds(program) -> dict:
    """
    Return the kinds of the probabilistic predicates of *program*.

    They map the names of its probabilistic facts to ``fact`` and of its
    probabilistic choices to ``choice``.
    """
    kinds = {
        symbol.name: "fact"
        for symbol in getattr(program, "pfact_pred_symbs", ())
    }
    kinds.update(
        (symbol.name, "choice")
        for symbol in getattr(program, "pchoice_pred_symbs", ())
    )
    return kinds


def _word_kind(word: str, call: bool, kinds) -> str:
    """
    Return the kind of *word*, followed by ``(`` if *call*.

    A predicate has its kind in *kinds*, if it is there.
    """
    if word in DATALOG_KEYWORDS:
        return "keyword"
    return kinds.get(word, "predicate") if call else ""


def _fragments(match, kinds):
    """Yield the ``(kind, text)`` fragments of a token *match*."""
    kind = match.lastgroup
    if kind == "call":
        word = match.group("word")
        yield _word_kind(word, True, kinds), word
        yield "", match.group("call")
    elif kind == "word":
        yield _word_kind(match.group(0), False, kinds), match.group(0)
    elif kind == "operator":
        operator = match.group(0)
        highlighted = operator in DATALOG_OPERATORS
        yield ("operator" if highlighted else ""), operator
    else:
        yield kind, match.group(0)


def tokens(line: str, kinds=None):
    """
    Yield the ``(kind, text)`` fragments of a *line* of a query.

    The predicates of *kinds* (:func:`probabilistic_kinds`) are of their
    kind there.
    """
    end = 0
    for match in _TOKEN.finditer(line):
        if match.start() > end:
            yield "", line[end:match.start()]
        yield from _fragments(match, kinds or {})
        end = match.end()
    if end < len(line):
        yield "", line[end:]


def ansi(text: str, language: str = "datalog", kinds=None) -> str:
    """Return the query *text* in *language* with ANSI colours."""
    lines = []
    for line in text.split("\n"):
        lines.append("".join(
            f"\033[{ANSI[kind]}m{fragment}\033[0m" if kind else fragment
            for kind, fragment in tokens(line, kinds)
        ))
    return "\n".join(lines)


def use_color(stream) -> bool:
    """Whether to colour what is written on *stream*: a terminal."""
    if os.environ.get("NO_COLOR"):
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def highlight(text: str, language: str, stream, kinds=None) -> str:
    """Return the query *text* coloured if *stream* is a terminal."""
    return ansi(text, language, kinds) if use_color(stream) else text
