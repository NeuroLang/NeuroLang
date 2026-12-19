"""
A comment line explaining each rule of the assistant's query.

Once the agent has an accepted query, :func:`comment_rules` asks the
model, in one more request, for a line explaining each of its rules
(:func:`split_rules`), and :func:`comment_text` writes the query with
each line as a comment above its rule, unchanged otherwise: ``% ...`` in
Datalog, whose parser ignores them, so that the commented query runs as
it is. The model only writes the comments; the query is the one that was
checked.
"""

import json
import re

from .config import DEFAULTS

# The characters closing each bracket, to tell where a rule ends.
_CLOSING = {"(": ")", "[": "]", "{": "}"}
_HEAD = re.compile(r"`?([^`(\s:]+)`?\s*\(")
_STRING = re.compile(r"\"[^\"]*\"|'[^']*'")

# The longest comment kept, in characters (defaults.yaml's ``comments``).
MAX_COMMENT = DEFAULTS["comments"]["max_chars"]
# and the most words of one, as the assistant is told.
MAX_WORDS = DEFAULTS["comments"]["max_words"]

COMMENT_INSTRUCTIONS = """\
You explain NeuroLang queries to neuroscientists. You are given the \
question, the general idea of the query when known, and its rules, \
numbered. Write, for each rule, a short narrative of one or two \
sentences (at most {words} words), in terms of the question and not of the \
syntax, so that read in order the narratives tell the query as a story: \
the first starts "First", each next one says what it takes from the \
rule before it ("Then", "Next", "Finally"), and the last one says what \
the answer holds. Name what the rule uses, a threshold, a term, a \
relation, as it writes it, so that the reader finds it in the rule. Say \
only what the rule says: do not guess what a name, a value or a \
comparison stands for, and do not restate the previous rule. Reply with \
a JSON list of exactly {count} strings, in the order of the rules, and \
nothing else."""

SENTENCE_INSTRUCTIONS = """\
The query's rules are numbered. Reply with a JSON list, and nothing \
else, of objects {"sentence": "...", "rules": [1, 2]}: each sentence of \
your description, with the numbers of the rules it talks about."""


def _depth(text: str) -> int:
    """Return how many brackets of *text*, outside strings, are open."""
    depth = 0
    for char in _STRING.sub("", text):
        if char in _CLOSING:
            depth += 1
        elif char in _CLOSING.values():
            depth -= 1
    return depth


def _scan(query: str) -> list:
    """Return ``(above, rule, start)`` for each rule of *query*: the ``%``
    lines just above it, the rule, and the index of its first line."""
    from ..tui.statements import DATALOG_CONTINUATIONS

    rules, current, above, start = [], [], [], 0
    for index, line in enumerate(query.splitlines()):
        if not line.strip():
            continue
        text = "\n".join(current)
        if current and _depth(text) <= 0 and not text.endswith(
            DATALOG_CONTINUATIONS
        ):
            rules.append((above, text, start))
            current, above = [], []
        if line.strip().startswith("%"):
            if not current:
                above.append(line.strip())
            continue
        if not current:
            start = index
        current.append(line.rstrip())
    if current:
        rules.append((above, "\n".join(current), start))
    return rules


def split_rules(query: str, comments: bool = False) -> list:
    """
    Return the rules of the Datalog *query*, as they are written.

    A rule ends at the end of a line whose brackets are closed, which does
    not end with one of ``DATALOG_CONTINUATIONS`` of ``tui/statements.py``
    (``,``, ``:-``, ``←``...), as the REPL's statements end; its comment
    lines are left out, or, with *comments*, each rule is
    ``(lines, rule)``, the ``%`` lines just above it, as written.
    """
    rules = [(above, rule) for above, rule, _ in _scan(query)]
    return rules if comments else [rule for _, rule in rules]


def rule_starts(query: str) -> list:
    """Return the index of the first line of each rule of *query*, as
    :func:`split_rules` splits it."""
    return [start for _, _, start in _scan(query)]


def description(above: list) -> list:
    """Return the comment lines *above* a rule that describe it: not a
    commented-out rule (``% old(x) :- foo(x)``, or with ``←``)."""
    from ..tui.statements import DATALOG_CONTINUATIONS

    arrows = DATALOG_CONTINUATIONS[1:3]  # ":-" and "←", the neck of a rule
    return [
        line for line in above if not any(arrow in line for arrow in arrows)
    ]


def rule_name(rule: str) -> str:
    """Return the predicate a *rule* defines, as the page's ``rules()``
    names it: the one before the first bracket of its head."""
    found = _HEAD.match(rule.strip())
    return found.group(1) if found else ""


def comment_messages(question: str, rules: list, idea: str = "") -> list:
    """Return the request asking for a comment on each of the *rules*,
    each on how it contributes to the general *idea* of the query."""
    numbered = "\n".join(
        f"{n}. {rule}" for n, rule in enumerate(rules, start=1)
    )
    return [
        {"role": "system", "content": COMMENT_INSTRUCTIONS.format(
            count=len(rules), words=MAX_WORDS
        )},
        {"role": "user", "content": f"Question: {question}\n\n" + (
            f"General idea of the query: {idea}\n\n" if idea else ""
        ) + numbered},
    ]


def numbered_rules(blocks: list) -> str:
    """Return the *blocks* (rules, with their comment lines), numbered."""
    return "\n".join(f"{n}. {block}" for n, block in enumerate(blocks, 1))


def _json_list(text: str):
    """Return the JSON value of the model's reply *text*: all of it, its
    code fence left out, else the first JSON list in it, whatever
    follows. A :class:`ValueError` tells there is none."""
    unfenced = re.sub(r"^```\w*\s*|\s*```$", "", text.strip())
    try:
        return json.loads(unfenced)
    except ValueError:
        start = unfenced.find("[")
        if start < 0:
            raise ValueError("The reply holds no JSON list.") from None
        return json.JSONDecoder().raw_decode(unfenced, start)[0]


def parse_sentences(text: str, count: int) -> list:
    """
    Return the sentences of the model's reply *text*, as
    ``(sentence, [rule numbers])``, with *count* rules.

    The reply is a JSON list, possibly in a code fence, of objects with a
    non-empty ``sentence`` and the ``rules`` it talks about, each in
    ``1..count``. A :class:`ValueError` tells the reply is not such.
    """
    items = _json_list(text)
    if not isinstance(items, list) or not items:
        raise ValueError("The reply holds no sentence.")
    sentences = []
    for item in items:
        sentence = item.get("sentence") if isinstance(item, dict) else None
        numbers = item.get("rules") if isinstance(item, dict) else None
        if not (isinstance(sentence, str) and sentence.strip()
                and isinstance(numbers, list) and all(
                    type(n) is int and 1 <= n <= count for n in numbers)):
            raise ValueError("A sentence or its rule numbers are invalid.")
        sentences.append((" ".join(sentence.split()), numbers))
    return sentences


def parse_comments(text: str, count: int) -> list:
    """
    Return the *count* comments of the model's reply *text*.

    The reply is a JSON list of strings, possibly in a code fence; each
    comment is kept to one line of at most :data:`MAX_COMMENT`
    characters. A :class:`ValueError` tells the reply is not such a
    list.
    """
    comments = _json_list(text)
    if not (
        isinstance(comments, list) and len(comments) == count
        and all(isinstance(c, str) for c in comments)
    ):
        raise ValueError(f"The reply is not a list of {count} strings.")
    return [_cut(" ".join(c.replace("%", " ").split())) for c in comments]


def _cut(comment: str) -> str:
    """Return *comment*, cut at the last space before MAX_COMMENT
    characters, with an ellipsis, if it is longer."""
    if len(comment) <= MAX_COMMENT:
        return comment
    return comment[:MAX_COMMENT].rsplit(" ", 1)[0] + "\N{HORIZONTAL ELLIPSIS}"


def commented_query(rules: list, comments: list) -> str:
    """Return the *rules*, each under its comment line, ``% ...``."""
    return "\n".join(
        f"% {comment}\n{rule}" if comment else rule
        for rule, comment in zip(rules, comments)
    )


def comment_text(query: str, notes: list) -> str:
    """Return *query* with each of the *notes*, one per rule (empty for
    none), as a ``% note`` line above the first line of its rule; every
    other line, blank or comment, is left as it is."""
    lines = query.splitlines()
    for start, note in reversed(list(zip(rule_starts(query), notes))):
        if note:
            lines.insert(start, f"% {note}")
    return "\n".join(lines)


def comment_rules(complete, question: str, query: str, idea: str = ""):
    """
    Return a comment on each rule of *query*, from the model, as a list
    with one note per rule, in order.

    The rules that have a comment line of their own keep it, with no note
    to add (``""``): the model is asked for the others only, and not at all
    if there are none. *complete* sends a list of messages to the model and
    returns its reply; the notes tell how each rule contributes to the
    general *idea* of the query, if given. A :class:`ValueError` tells the
    reply holds no comment per rule.
    """
    found = split_rules(query, comments=True)
    if not found:
        raise ValueError("The query has no rule.")
    missing = [
        n for n, (above, _) in enumerate(found) if not description(above)
    ]
    notes = [""] * len(found)
    if not missing:
        return notes
    reply = complete(comment_messages(
        question, [found[n][1] for n in missing], idea
    ))
    for n, note in zip(missing, parse_comments(reply.text, len(missing))):
        notes[n] = note
    return notes
