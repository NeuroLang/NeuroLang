"""
The prompts of the LLM query assistant.

The system prompt tells the model the target language with a short
reference of its syntax, the predicates of the engine and the examples
most similar to the question. The ReAct agent's tools are described
once (:data:`TOOLS`), sent to the provider as native tools or written
in the prompt for the text protocol.
"""

import json

LANGUAGE_NAMES = {"datalog": "Datalog"}

DATALOG_REFERENCE = """\
NeuroLang Datalog: a program is a sequence of rules `head :- body`, one
per line; the query is the rule whose head is `ans(...)`.
- The variables of `ans` name the columns of the answer: name them after
  what they hold, `ans(region, probability)`, not `ans(l, p)`. A
  column computed in a head (an aggregation, a percentile) has no name:
  compute it in a rule of its own, which `ans` reads with named
  variables.
- Several answers are named queries, `ans[name](...)`, one per kind of
  rows: `ans[parcels](parcel) :- ...` and
  `ans[concepts](concept, probability) :- ...`.
- Variables are lower-case identifiers; numbers are written as is.
- In a rule, a variable cannot have the name of one of its predicates:
  `ans(s) :- study(s)`, not `ans(study) :- study(study)`.
- {strings}.
- The body is a conjunction separated by `,`: `ans(s) :-
  study(s), mentions(s, 'pain')`. Disjunction with `|`, looser than
  `,`: `ans(s) :- (mentions(s, 'pain') | mentions(s, 'ache')),
  study(s)`. Inside `PROB[...]`, `EXPECT[...]` or `REL_RISK[...]` it
  goes in parentheses: `PROB[(a(x) | b(x))] = p`.
- Negation: `~mentions(s, 'pain')`; its variables must be bound by a
  positive atom of the body.
- Comparisons and arithmetic are body atoms: `w > 0.1`, `c != 0`,
  `bf == a / b` binds bf. After `~` they go in parentheses: `~(w > 0.1)`.
- Functions are called as predicates: `startswith('lh', n)`.
- `.import('dir/module.dl')`, a line of its own, adds the rules of a
  Datalog module; `'package:module.dl'` is one of a Python package.
- A yes/no question is a query without variables: `ans() :- body`.
- When the question names the kind of its answers (a country, a book),
  restrict them with their class:
  `ans(country) :- located(x, country), Country(country)`.
- The largest (or smallest) by a value: compare with the max (min),
  `top(m) :- AGGREGATE[](value(x, v) @ max(v)) = m` and
  `ans(item) :- value(item, m), top(m)`.
- Only for the k largest with k > 1, rank by counting the larger values
  among the candidates of the question (never a whole large relation):
  `larger(x, y) :- value(x, v), value(y, w), (w > v)`,
  `rank(x, r) :- AGGREGATE[x](larger(x, y) @ count(y)) = r`, keep
  `(r < k)`, and add the largest, which no value beats.
- Aggregation, in a rule of its own that the query then reads, over a
  single atom (define a conjunction in a rule first), grouped by the
  variables other than the aggregated one:
  `term_count(t, n) :- AGGREGATE[t](mentions(s, t) @ count(s)) = n` and
  `ans(term, studies) :- term_count(term, studies)`; without group
  `AGGREGATE[](study(s) @ count(s)) = n` (count, sum, max, min, mean).
- Probabilities over probabilistic relations (e.g. a probabilistic
  choice). A probabilistic relation cannot be queried as plain data: to
  see its rows, query them with their probabilities,
  `ans(term, probability) :-
  PROB[mentioned_term(term)] = probability`, conditional
  `PROB[a(x) // b(x)] = p`; a probability can be compared like any value:
  `ans(term, bf) :- bayes_factor(term, bf), (bf > 3.16)`.
- PROB, MARG, EXPECT, EXPECT_NORM and REL_RISK are written alike, with
  `//` as their only separator: `PROB[a // b]`, `MARG[a // b]`,
  `PROB[COUNT(x) >= k // a // b]`, `EXPECT[f // a // b]`,
  `EXPECT_NORM[f // a // b]`, `REL_RISK[a // b]`, where `a` is the event
  and `b` what is known, optional except in REL_RISK. Never write `|` as
  "given": it is only a disjunction, in parentheses,
  `EXPECT[1 // (a(x) | b(x))]`.
- An expected number or value over a probabilistic relation:
  `ans(n) :- EXPECT[1 // term_association(s, t)] = n` sums the value
  before `//` over the answers of the event, each weighted by its
  probability: the sum is over ALL the named variables of the event that
  are not in the answer, so project the ones that must not be summed with
  `exists(d; ...)` or write them `_` (`EXPECT[1 // a(x, _)]` counts x).
  To count the distinct values of x (the expected
  number of x), write `EXPECT[COUNT(x) // a(x, y)] = n`: the other
  variables are projected, as `EXPECT[1 // exists(y; a(x, y))]`, whereas
  `EXPECT[1 // a(x, y)]` counts the (x, y) pairs; x occurs nowhere else
  in the rule, and there is no `EXPECT_NORM[COUNT(...)]`. The value uses
  only variables the event binds: write `EXPECT[v // a(x), score(x, v)]`,
  never `EXPECT[score(x) // a(x)]`. A conditional is
  `EXPECT[f(x) // a(x) // b(y)] = e`, and
  `EXPECT_NORM[...]` is the mean knowing the event (it divides by the
  sum of the probabilities). Over a plain relation every tuple has
  probability 1, so it is the plain sum; it replaces a sum over a PROB
  rule.
  It must be a plain conjunct of a rule body: not under `~`, `|` or
  `exists`, not inside PROB, MARG, AGGREGATE or another EXPECT; put it
  in a rule of its own and use that rule's result.
- The probability of a count of uncertain tuples (probabilistic facts,
  not the choice of a study, whose count you take before the
  probability): `ans(label, p) :- PROB[COUNT(s) >= 3 //
  schaefer400_covered(label, s)] = p` is the probability that at least 3
  studies cover a region; the comparison is any of >=, >, ==, !=, <, <=,
  the number an integer (at most about 19), and the counted variable
  occurs nowhere else in the rule.
- How much more likely a is given b than given not b:
  `ans(r, rr) :- REL_RISK[a(r, x) // b(r, y)] = rr` is P(a | b) / P(a | not b)
  per `r`; use it instead of dividing two PROB results or writing
  `PROB[a // ~b]`. The events share no variable that is projected: write
  `exists(x; ...)` with different names for each.
- What these constructs compute, in probabilities only: `PROB[a // b] = p`
  is P(a and b) / P(b), `MARG[a] = p` is the same probability, written
  with a conjunction in the brackets; `EXPECT[f // a(x)]` is
  sum_x f(x) P[a(x)], the variables that occur elsewhere being groups and
  `_` projected; `EXPECT_NORM` is sum_x f(x) P[a(x)] / sum_x P[a(x)];
  `EXPECT[COUNT(x) // a(x, y)]` is sum_x P[exists y a(x, y)];
  `PROB[COUNT(x) θ k // a(x)]` is the probability that the number of
  distinct x for which a holds satisfies θ k (`COUNT(x) >= 1` is
  P[exists x a(x)]), and after `//` can come a count of the same event,
  `PROB[COUNT(x) >= 3 // a(x) // COUNT(x) >= 1 // a(x)]`;
  `REL_RISK[a // b]` is P(a | b) / P(a | not b) =
  P(a and b) (1 - P(b)) / ((P(a) - P(a and b)) P(b)). Still write the
  construct, never this arithmetic over PROB results: the engine lifts the
  construct exactly.
- Distances: `(euclidean(i, j, k, 74, 130, 52) < 6)` keeps the points
  within 6 of a point; between the points of two relations it is fast
  only when both are stored relations, not rules.
- A Bayes factor of a term T for a region R, over the choice of a study,
  is `REL_RISK[T(s) // R(s2)] = bf`, each event with its own study
  variable: P(T | R) / P(T | not R).
"""

RESTRICTED_STRINGS = (
    "Strings are in single quotes ('pain') and hold only letters, digits\n"
    "  and spaces"
)
RDF_STRINGS = (
    "Strings are in single quotes ('pain') and hold any character but\n"
    "  the quote. An IRI is written <http://example.org/a>, and a\n"
    "  predicate named prefix:local is written as is: pv:name(e, n)"
)


def rdf_syntax() -> bool:
    """Whether the Datalog grammar has IRIs and prefixed names."""
    from neurolang.frontend.datalog import standard_syntax
    return "IRI :" in standard_syntax.GRAMMAR


def datalog_reference() -> str:
    """Return the Datalog reference, for the grammar installed."""
    strings = RDF_STRINGS if rdf_syntax() else RESTRICTED_STRINGS
    return DATALOG_REFERENCE.replace("{strings}", strings)


def reference(language: str) -> str:
    """Return the syntax reference of *language*."""
    return datalog_reference()

SCHEMA_NOTE = """\
Each predicate is listed with its columns, in order: write a variable or
a constant for each column, e.g. reports(s, i, j, k), mentions(s, 'pain')."""

ROLE = """\
You translate questions on neuroimaging data into queries of NeuroLang,
a probabilistic logic programming language. Answer in {language} only,
use only the predicates listed below, with their exact names and number
of columns, and write string constants as the engine stores them."""

ICL_INSTRUCTIONS = """\
Answer with the {language} program in a fenced code block (```{fence}),
followed by one sentence explaining what it computes. If the question
cannot be answered with these predicates, say so instead of writing a
query."""

REACT_INSTRUCTIONS = """\
Work in steps:
1. Find how the entities and values the question names are stored:
   search_values with a word of the question shows the facts holding it,
   in every stored relation.
2. Write the query with these constants and the classes of the answers
   the question names, and run it with run_query: check that it gives
   the kind of rows the question asks for, and correct it otherwise.
   Name an entity that has a label by its label, through the predicate
   of its labels, never by its identifier or IRI, and return the labels
   of the answers: the reader checks the query by reading it. A
   predicate with an opaque name (BFO_0000050) is explained by its
   description: write its label in a `%` comment at the end of the
   line, after the last atom of that line.
3. As soon as run_query shows the right rows, call final_answer with
   its explanation only: the query you ran last is the answer (give
   `query` only to answer with another one). Return what the question asks for and, as answers of
   their own, the entities it names that the answer is computed over
   (the regions at the ends of a tract, the parcels of a network): one
   named answer per kind of rows (`ans[name](...)`)."""

TEXT_PROTOCOL = """\
You can call these tools:
{tools}

To call a tool, write exactly:
Thought: <your reasoning, briefly>
Action: <the tool's name>
Action Input: <a JSON object with its arguments>
and stop there: its result is given back to you as `Observation: ...`.
Call one tool at a time, e.g.
Thought: I need how the person named Ann is stored.
Action: search_values
Action Input: {{"pattern": "Ann"}}
and to answer:
Action: final_answer
Action Input: {{"explanation": "..."}}
which answers with the query you ran last."""

TOOLS = [
    {
        "name": "list_predicates",
        "description": "List the predicates of the engine with their "
        "columns, description and size.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "describe_predicate",
        "description": "Describe a predicate and show a few of its rows.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "search_values",
        "description": "Find the stored facts with a value containing a "
        "word, ignoring case: use it to write constants as they are "
        "stored, and names rather than identifiers. All the stored "
        "relations are searched, or only the predicate given (and its "
        "column, by name or number).",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "predicate": {"type": "string"},
                "column": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "check_query",
        "description": "Parse the query and check it against the engine "
        "without running it; returns the error to correct, if any.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "run_query",
        "description": "Run the query and show its number of rows and its "
        "first rows.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "final_answer",
        "description": "Give a one-sentence explanation of what the final "
        "query computes.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "explanation": {"type": "string"},
            },
            "required": ["explanation"],
        },
    },
]


def tool_lines(tools=TOOLS) -> str:
    """Return the description of *tools* for the text protocol."""
    lines = []
    for tool in tools:
        arguments = ", ".join(tool["parameters"].get("properties", {}))
        lines.append(f"- {tool['name']}({arguments}): {tool['description']}")
    return "\n".join(lines)


def format_examples(examples, language: str) -> str:
    """Return the *examples* as question and query pairs."""
    blocks = []
    for example in examples:
        query = example.query(language)
        if example.question:
            blocks.append(f"Question: {example.question}\n{query}")
        else:
            blocks.append(query)
    return "\n\n".join(blocks)


def system_prompt(
    language: str, schema: str, examples, strategy: str,
    text_tools: bool = False, engine_description: str = "",
    guidance: str = "",
) -> str:
    """
    Return the system prompt of the assistant.

    *strategy* is ``icl`` or ``react``; *text_tools* adds the text
    protocol of the tools, for providers without native tool calls.
    *guidance* tells how to answer on the engine (its configuration's
    ``assistant_guidance``).
    """
    name = LANGUAGE_NAMES[language]
    parts = [ROLE.format(language=name)]
    if engine_description:
        parts.append(f"The engine: {' '.join(engine_description.split())}")
    parts.append(f"# {name} syntax\n{reference(language)}")
    parts.append(f"# Predicates of the engine\n{SCHEMA_NOTE}\n{schema}")
    if examples:
        parts.append(
            f"# Examples\n{format_examples(examples, language)}"
        )
    if guidance:
        parts.append(
            f"# How to answer on this engine\n{' '.join(guidance.split())}"
        )
    if strategy == "icl":
        parts.append(ICL_INSTRUCTIONS.format(language=name, fence=language))
    else:
        parts.append(REACT_INSTRUCTIONS)
        if text_tools:
            parts.append(TEXT_PROTOCOL.format(tools=tool_lines()))
    return "\n\n".join(parts)


BACK_TRANSLATION = """\
You explain queries of NeuroLang, a probabilistic logic programming
language, in plain English. Given the predicates of an engine, a
{language} query and the first rows of its answer, say in one or two
sentences what the query returns: what a row of its answer is, and the
conditions its rows satisfy. Describe only what the query computes,
without guessing the question it was written for. In PROB[A // B] = p,
as in r(PROB) :- A // B, // conditions: p is P(A | B), the probability
of A given B: among the cases of B, the share that are cases of A (how
likely a B is to be A), not the probability of both A and B, nor
P(B | A) (how likely an A is to be B)."""

VERIFICATION = """\
You check whether a query answers a question. Given the engine and its
predicates, the question, what the query returns (in English) and the
first rows of its answer, decide whether the query answers the
question: it returns the kind of answer asked for, with the conditions
the question states, and no others. The engine's definitions are the
question's: a word of the question that a predicate stands for means
that predicate, with the thresholds of its description (e.g. "mention"
is the predicate mentions), and constants written as the engine stores
them (e.g. coordinates converted to its grid) are the question's, and
so is the form of answer its guidance asks for. An entity that has a
name is selected by its name, joined through the predicate holding
names: a query selecting it by an identifier or IRI, which its reader
cannot check, does not answer, whatever its rows, unless the question
gives that identifier. Judge the conditions
from what the query returns, never from the text of its rows: the
engine applied its definitions, so a title containing a word is no
evidence that its study mentions it. "How likely is a study that does B to do A" asks for the
conditional probability P(A | B); "both A and B" for the probability of
both. Check each condition of the question in a short sentence, then
end with a line `VERDICT: yes` or `VERDICT: no`."""


def engine_context(engine_description: str, schema: str) -> dict:
    """
    Return the system message with the engine and its predicates.

    The requests that check a query start with this message, the same
    one for all of them, so that they share it in the cache of the
    provider instead of sending it each time.
    """
    engine = (
        f"# The engine\n{' '.join(engine_description.split())}\n\n"
        if engine_description else ""
    )
    predicates = f"# Predicates\n{schema}" if schema else ""
    return {"role": "system", "content": (engine + predicates).rstrip()}


def back_translation_request(
    query: str, language: str, schema: str, rows: str,
    engine_description: str = "",
) -> list:
    """Return the messages asking to translate *query* into English."""
    name = LANGUAGE_NAMES[language]
    return [
        engine_context(engine_description, schema),
        {"role": "system", "content": BACK_TRANSLATION.format(language=name)},
        {"role": "user", "content": (
            f"# {name} query\n{query}\n\n# First rows of its answer\n{rows}"
        )},
    ]


def verification_request(
    question: str, english: str, rows: str, schema: str = "",
    engine_description: str = "", guidance: str = "",
) -> list:
    """
    Return the messages asking whether *english* answers *question*,
    on an engine answered following its *guidance*.
    """
    how = (
        f"# How to answer on this engine\n{' '.join(guidance.split())}"
        "\n\n" if guidance else ""
    )
    return [
        engine_context(engine_description, schema),
        {"role": "system", "content": VERIFICATION},
        {"role": "user", "content": (
            how + f"# Question\n{question}\n\n# What the query returns\n"
            f"{english}\n\n# First rows of its answer\n{rows}"
        )},
    ]


def verification_rejection(english: str, reason: str) -> str:
    """Return the observation rejecting a final answer after its check."""
    return (
        "The answer is rejected: read back in English, the query "
        f"returns: {english}\nThis does not answer the question: {reason}\n"
        "Correct the query, check it with run_query and call final_answer "
        "again."
    )


def repair_prompt(query: str, error: str, language: str) -> str:
    """Return the message asking the model to correct its *query*."""
    return (
        f"This {LANGUAGE_NAMES[language]} query fails:\n{query}\n\n"
        f"Error:\n{error}\n\nCorrect it, and answer as before."
    )


def conversation(question: str, previous=None) -> list:
    """
    Return the known questions of the conversation that *previous* (see
    :class:`~.agent.Previous`) ends, oldest first, with *question* last.
    """
    turns = (*previous.earlier, previous) if previous else ()
    return [*(turn.question for turn in turns if turn.question), question]


def in_conversation(question: str, previous=None) -> str:
    """
    Return *question* preceded by those asked before it in the
    conversation (see :func:`conversation`), saying which to answer, or
    as it is if none is known.
    """
    questions = conversation(question, previous)
    if len(questions) == 1:
        return question
    return "\n".join([
        "Questions of the conversation, in order:",
        *(f"- {asked}" for asked in questions),
        "Answer the last one. The conditions of the earlier ones still "
        "hold unless it changes them; ignore them if it is unrelated "
        "to them.",
    ])


def refinement_request(question: str, previous, language: str) -> str:
    """
    Return the message asking to change the query of a *previous* attempt
    (its question, query and outcome, see :class:`~.agent.Previous`) so
    that it answers the new *question*, rather than to start over.
    """
    parts = [
        f"# Earlier turn\n{turn.question}\n{turn.query}".rstrip()
        for turn in previous.earlier
    ]
    if previous.question:
        parts.append(f"# Previous question\n{previous.question}")
    parts.append(
        f"# Previous {LANGUAGE_NAMES[language]} query\n{previous.query}"
    )
    if previous.outcome:
        parts.append(f"# What happened when it ran\n{previous.outcome}")
    parts.append(f"# New question\n{question}")
    parts.append(
        "Change the previous query so that it answers the new question: "
        "keep what is right, correct what the outcome shows is wrong, and "
        "start again only if the new question has nothing to do with it. "
        "A new question that continues the conversation keeps what the "
        "earlier ones ask unless it changes it. "
        "Answer as before."
    )
    return "\n\n".join(parts)


def observation(result: str) -> str:
    """Return the *result* of a tool as a text protocol observation."""
    return f"Observation: {result}"


def format_arguments(arguments: dict) -> str:
    """Return the arguments of a tool call as compact JSON."""
    return json.dumps(arguments, ensure_ascii=False)
