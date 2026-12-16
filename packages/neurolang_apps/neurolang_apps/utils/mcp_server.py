"""
The interactive REPL as an MCP server: ``neurolang-query --mcp``.

An MCP client, an LLM such as Claude, answers questions on the engine
as the query assistant does (see :class:`~.llm.agent.ReactAgent`), the
client's model doing the reasoning: ``ask`` gives it the assistant's
instructions for a question, with the syntax, the predicates and the
examples closest to it; the assistant's tools
(:class:`~.llm.agent.Toolbox`) find the predicates and values and check
and run queries; ``final_answer`` checks the answer as the assistant's,
then runs it in the session of the REPL (see
:class:`~.tui.web.WebRepl`) and returns the explanation, the query with
a comment on each rule, its first rows, glass brains of its images and
the links to its files: the viewer, the images, the rows, the query and
its graph. ``ask`` with ``refine`` changes an answer, or the last query
run, for a new question. ``repl`` runs what would be typed at the
prompt, statements and dot-commands, whose rules stay in the session.

The engine is built while the client starts; a tool called meanwhile
waits for it. The calls run one at a time, on the one session.
"""

import asyncio
import base64
import functools
import html
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Optional
from urllib.parse import quote, unquote

import anyio
import anyio.to_thread
import mcp.types as types
import yaml
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from neurolang.confine import (
    CONFINE_ENV, allowed_endpoints, any_address, confined_roots, lifted,
)
from pydantic import Field

from neurolang_apps import __version__
from neurolang_apps.utils import engine_registry
from neurolang_apps.utils.llm import (
    AgentResult, AssistantConfig, Previous, ProviderConfig, make_agent,
    prompts,
)
from neurolang_apps.utils.llm.agent import Toolbox, truncate
from neurolang_apps.utils.llm.comments import commented_query, split_rules
from neurolang_apps.utils.llm.config import DEFAULTS, assistant, config_path
from neurolang_apps.utils.llm.examples import load_examples, select_examples
from neurolang_apps.utils.llm import validation
from neurolang_apps.utils.llm.validation import run_preview
from neurolang_apps.utils.tui import nifti
from neurolang_apps.utils.tui.app import AgentRun
from neurolang_apps.utils.tui.assistant import (
    previous_attempt, run_outcome, without_left_out,
)
from neurolang_apps.utils.tui.query_graph import last_query_page
from neurolang_apps.utils.tui.query_plan import explanation_page
from neurolang_apps.utils.tui.statements import split_at_commands
from neurolang_apps.utils.tui.submission import submission_outline
from neurolang_apps.utils.tui.web import WebRepl

# The references of NeuroLang, at the end of each answer: the language
# (AUTHORS.rst, "Citing NeuroLang") and its coordinate-based meta-analyses.
NEUROLANG_REFERENCES = (
    "Zanitti GE, Soto Y, Iovene V, Martinez MV, Rodriguez RO, Simari GI, "
    "Wassermann D. Scalable Query Answering Under Uncertainty to "
    "Neuroscientific Ontological Knowledge: The NeuroLang Approach. "
    "Neuroinformatics 21(2):407-425 (2023).",
    "Iovene V, Zanitti GE, Wassermann D. Complex Coordinate-Based "
    "Meta-Analysis with Probabilistic Programming. Proceedings of the AAAI "
    "Conference on Artificial Intelligence 35(1):223-231 (2021).",
)

# What the server does, with --log: the build of the engine, each tool
# call with its arguments, time and outcome. Its own logger, to a file:
# the engine's would log every rewrite, and clients hide stderr.
log = logging.getLogger("neurolang_apps.mcp")

# The dot-commands ``repl`` refuses: those of the server's own assistant,
# which would run a model of the machine's configuration, the client's
# model being the assistant.
REFUSED_COMMANDS = frozenset(
    {".ask", ".llm", ".explain", ".describe", ".rate", ".refine"}
)

# Where the files of the answers are kept, by default, and for how many days.
RESULTS_DIR = Path("~/.cache/neurolang/mcp")
KEEP_RESULTS_DAYS = 7
LANGUAGE = "datalog"

INSTRUCTIONS = """\
NeuroLang is a probabilistic logic programming language for neuroimaging.
This server answers questions on the engine {engine} as its query assistant
does, with you doing the reasoning. Call `ask` with the question first: it
gives the instructions, the Datalog syntax and examples close to the
question; `list_predicates` gives the predicates. Then follow the
instructions with the tools (`search_values`,
`describe_predicate`, `run_query`, ...) and give the query with
`final_answer`, with a comment on each rule and the question it answers:
it returns the explanation, the commented query, its first rows, images and
links to the interactive viewer and the files of the result, in Markdown;
show it to the user as it is: the query with its comments, and always the
links, the viewer's first, and the references to cite NeuroLang. To change an
answer for a new question, call `ask` with `refine` set to the answer's id
(`a1`, ..., or one of an earlier session that `list_answers` gives) or to
`last`, the last query run, such as one the user changed and ran with
`repl`. `examples` gives example questions by topic, for a user who does
not know what to ask; `status` tells the engine, its grid and whether it is
built yet. `repl` runs statements and dot-commands (`.help`) in
the session: the rules sent alone stay in it."""

# What follows a result cut to the limit of the output's characters.
NARROW = (
    "Narrow it: ask for fewer columns or, for repl, a smaller max_rows, or "
    "use describe_predicate for one predicate."
)

# In place of the predicates in the prompt of ``ask``: they would make it
# longer than what clients take of a tool's result (55,000 characters on
# neurosynth), and list_predicates gives them.
SCHEMA_POINTER = """\
(Call list_predicates for them: their columns, descriptions and sizes.)"""

# Words of the comment on a rule, at most, as the client is told.
COMMENT_WORDS = 40

MCP_NOTE = f"""\
Call the tools of this server, and those that do not depend on each other
(several search_values) in the same turn. final_answer runs the query and
checks it as run_query does, sending back one that fails or gives no rows:
give a query you are confident of to final_answer directly, run_query only
one you are unsure of. In final_answer give, besides the query, its
explanation, the general idea of the query, in two or three sentences,
`question`, the question it answers, and `comments`: for each rule of the
query, in order, one or two sentences (at most {COMMENT_WORDS} words) that read in order
tell the query as a story, in terms of the question, for a reader who does
not program: "First ..." what the rule starts from and keeps, "Then ..." what
it takes from the rule before, "Finally ..." what the answer holds; name the
thresholds, terms and relations the rule uses. When a query gives no rows or
unexpected ones, `inspect` shows the rows of each rule and the atom that
empties a rule; `why` gives the derivation of a row. Only final_answer gives
the user the interactive viewer, the query and the citations: always end with
it, never answer from the rows of run_query or repl alone, and in your reply
give the user the viewer link, the query and the citations it returned."""

# The last line of an answer, for the client's model: its reply to the user.
REPLY_NOTE = (
    "_In your reply, give the user the viewer link, the query above and how "
    "to cite NeuroLang._"
)

# In place of the instructions, the syntax and the guidance of an ask with
# brief set: the client has them from an earlier ask.
AGAIN_NOTE = """\
The instructions, the syntax and the guidance are those of an earlier ask;
if they are not in your context, call ask again without brief."""


class _NoModel:
    """The assistant's model, which is the MCP client's: never called."""

    def complete(self, *args, **kwargs):
        raise RuntimeError("The MCP client's model does the reasoning.")


@dataclass
class Answer:
    """An answer the session accepted, kept to refine it and for its files."""

    id: str
    question: str
    query: str
    commented: str
    explanation: str
    outcome: str = ""
    #: The result's tables, for the page of the answers: each its title,
    #: columns, first rows, total number of rows and whether it is cut.
    tables: list = field(default_factory=list)
    links: dict = field(default_factory=dict)


# The name of the folder of a session's answers: its start, and a token.
SESSION_FOLDER = re.compile(r"\d{8}-\d{6}-[0-9a-f]{8,}")


class ResultStore:
    """
    Where the files of the answers of a session are kept, a folder each,
    and the links to them: ``file://`` URIs, the server and its client
    being on the same machine, or under *base_url* when a server serves
    them (the session's folder's name, of *token_bytes* random bytes, is
    then part of their address). The folders of the sessions older than
    *keep_days* days are removed (none if 0).
    """

    def __init__(
        self, root: Path, keep_days: float = KEEP_RESULTS_DAYS,
        token_bytes: int = 4, base_url: str = "",
    ):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        root = Path(root).expanduser()
        self.root = root / f"{stamp}-{secrets.token_hex(token_bytes)}"
        self.base_url = base_url
        if keep_days and root.is_dir():
            self._prune(root, time.time() - keep_days * 86400)

    @staticmethod
    def _prune(root: Path, before: float) -> None:
        """Remove the folders of the sessions in *root* last changed
        before the time *before*: only those named as a session's."""
        for folder in root.iterdir():
            if (
                folder.is_dir() and SESSION_FOLDER.fullmatch(folder.name)
                and folder.stat().st_mtime < before
            ):
                shutil.rmtree(folder, ignore_errors=True)

    def folder(self, answer: str) -> Path:
        folder = self.root / answer
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def link(self, path: Path) -> str:
        if self.base_url:
            relative = path.resolve().relative_to(self.root.parent.resolve())
            return self.base_url + relative.as_posix()
        return path.resolve().as_uri()


class McpSession:
    """
    The REPL session on the engine the server builds, its tools as
    functions, run one at a time.
    """

    def __init__(
        self, engine: str, build=None, initial_program: str = "",
        repl: Optional[WebRepl] = None, results_dir: Path = RESULTS_DIR,
        config: Optional[AssistantConfig] = None, lazy: bool = False,
        keep_days: float = KEEP_RESULTS_DAYS, token_bytes: int = 4,
        limits: Optional[dict] = None,
    ):
        """
        Build the engine with *build* in the background, from the start or,
        if *lazy*, at the first tool call, then run the *initial_program*
        in the session of the REPL on it; or serve the session *repl*, as
        given. The assistant's settings *config*, such as the time and
        memory a query may take, are the defaults if None; so are the
        *limits* of the server, over the ``mcp`` section of defaults.yaml.
        """
        self.engine = engine
        self.config = config or AssistantConfig()
        self.limits = {**DEFAULTS["mcp"], **(limits or {})}
        self.store = ResultStore(results_dir, keep_days, token_bytes)
        self.answers: dict = {}
        self._toolbox: Optional[Toolbox] = None
        self._lock = threading.Lock()
        self._repl = Future()
        self._building = time.monotonic()
        #: What status tells of the server besides (its grid, its data).
        self.about: dict = {}
        self._pending = None  # the build not started yet
        if repl is not None:
            self._repl.set_result(repl)
        elif lazy:
            self._pending = (build, initial_program)
        else:
            self._begin(build, initial_program)

    def _begin(self, build, initial_program: str) -> None:
        threading.Thread(
            target=self._start, args=(build, initial_program), daemon=True,
        ).start()

    def _start(self, build, initial_program: str) -> None:
        self._building = time.monotonic()
        log.info("engine %s: building", self.engine)
        start = time.monotonic()
        try:
            with lifted():  # the engine's commands are the server's
                nl = build()
            repl = WebRepl(nl, self.engine, html=False)
            if initial_program:
                repl.submit(initial_program)
            self._repl.set_result(repl)
            log.info(
                "engine %s: built in %.1f s; the answers' files in %s",
                self.engine, time.monotonic() - start, self.store.root,
            )
        except BaseException as error:  # told to the client by each tool
            log.exception(
                "engine %s: failed after %.1f s", self.engine,
                time.monotonic() - start,
            )
            self._repl.set_exception(error)

    def session(self) -> WebRepl:
        """The REPL, once the engine is built, or why it is not."""
        if self._pending is not None:  # lazy: built at the first call
            pending, self._pending = self._pending, None
            self._begin(*pending)
        try:
            return self._repl.result()
        except Exception as error:
            raise ToolError(
                f"The engine could not be built: {type(error).__name__}: "
                f"{error}"
            ) from error

    def _agent(self, repl):
        """The assistant on the session, for its prompt and its context."""
        app = repl.app
        return make_agent(
            app._nl, ProviderConfig("mcp", "command", "client"),
            self.config, LANGUAGE, "react", client=_NoModel(),
            engine_name=self.engine, loaded=app.loaded_relations,
            ontologies=app.loaded_ontologies,
            ontology_descriptions=app.ontology_descriptions,
            **without_left_out(app),
        )

    def _tools(self, repl) -> Toolbox:
        """The assistant's tools of the question, or new ones if none was
        asked."""
        if self._toolbox is None:
            config = self.config
            self._toolbox = Toolbox(
                self._agent(repl).context, LANGUAGE, config.preview_rows,
                config.query_timeout, config.query_memory_mb,
                self.limits["max_cells"],
            )
        return self._toolbox

    def ask(self, question: str, refine: str = "", brief: bool = False) -> str:
        """
        Return the assistant's instructions for *question*, and start its
        tools anew; with *refine*, an answer's id or ``last``, the task
        is to change that answer, or the last query run, for *question*.
        With *brief*, only the examples closest to *question* and the
        task: the client has the rest from an earlier ask.
        """
        with self._lock:
            repl = self.session()
            previous = None
            if refine == "last":
                previous = previous_attempt(repl.app)
                if previous is None:
                    raise ToolError("Nothing to refine: no query ran yet.")
            elif refine:
                record = dict(self.earlier_answers(most=1000)).get(refine)
                if record is None:
                    raise ToolError(
                        f"No answer {refine!r}: list_answers gives them."
                    )
                previous = Previous(
                    record["question"], record["query"], record["outcome"]
                )
            agent = self._agent(repl)
            self._toolbox = None
            task = prompts.refinement_request(
                question, previous, LANGUAGE
            ) if previous else f"# Question\n{question}"
            if brief:
                examples = self._examples(agent, question)
                return "\n\n".join(filter(None, [AGAIN_NOTE, examples, task]))
            prompt = agent.system_prompt(question, schema=SCHEMA_POINTER)
            return f"{prompt}\n\n{MCP_NOTE}\n\n{task}"

    def _save(self, answer: Answer) -> None:
        """Keep *answer* in its folder (answer.json), for a later session
        to list and refine it (list_answers)."""
        record = {key: getattr(answer, key) for key in (
            "id", "question", "query", "explanation", "outcome", "links"
        )}
        (self.store.folder(answer.id) / "answer.json").write_text(
            json.dumps(record, indent=1), encoding="utf-8"
        )

    def _index(self, answer: Answer) -> str:
        """Write the page of the answers of the session, with *answer*, and
        return its link."""
        answers = [*self.answers.values()]
        if answer.id not in self.answers:
            answers.append(answer)
        page = self.store.root / "index.html"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(index_page(answers), encoding="utf-8")
        return self.store.link(page)

    def earlier_answers(self, most: int) -> list:
        """The answers kept by the sessions of the folder of this one
        (answer.json), the latest first: (id, record), an earlier
        session's id being ``SESSION/aN``."""
        found = []
        root = self.store.root.parent
        for path in root.glob("*/a*/answer.json"):
            session = path.parent.parent.name
            if not SESSION_FOLDER.fullmatch(session):
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ident = record["id"] if session == self.store.root.name else \
                f"{session}/{record['id']}"
            found.append((path.stat().st_mtime, ident, record))
        found.sort(key=lambda item: item[0], reverse=True)
        return [(ident, record) for _, ident, record in found[:most]]

    def list_answers(self) -> str:
        """The answers of this session and of the earlier ones, latest
        first, for refine."""
        answers = self.earlier_answers(self.limits["list_answers"])
        if not answers:
            return "No answer yet."
        return "\n".join(
            f"- `{ident}`: {record.get('question') or '(no question)'}"
            + (f" ({record['links']['viewer']})"
               if record.get("links", {}).get(PRIMARY_LINK) else "")
            for ident, record in answers
        )

    def status(self) -> str:
        """What the server is: its engine, grid and folders, whether its
        statements are confined, and whether the engine is built."""
        if self._repl.done():
            built = "failed" if self._repl.exception() else "built"
        elif self._pending is not None:
            built = "built at the first tool call"
        else:
            built = f"building ({time.monotonic() - self._building:.0f} s)"
        roots = confined_roots()
        lines = [
            f"Engine: {self.engine or '(none)'}, {built}.",
            *(f"{key}: {value}" for key, value in self.about.items()),
            f"Answers' files: {self.store.root}",
            "Statements: " + (
                "confined to " + ", ".join(map(str, roots))
                if roots is not None else "not confined"
            ),
            f"Answers of this session: {len(self.answers)}.",
        ]
        return "\n".join(lines)

    def examples(self, topic: str = "") -> str:
        """The questions of the assistant's bank on the engine: its topics
        with their numbers of questions, or the questions of *topic*."""
        with self._lock:
            topics = self.session().question_topics()
        if not topic:
            counts = {}
            for name in topics.values():
                counts[name] = counts.get(name, 0) + 1
            return "Topics of the example questions (call examples with " \
                "one):\n" + "\n".join(
                    f"- {name} ({count})" for name, count in counts.items()
                )
        questions = [q for q, name in topics.items() if name == topic]
        if not questions:
            return f"No topic {topic!r}: the topics are " + ", ".join(
                sorted(set(topics.values()))
            )
        return "\n".join(f"- {question}" for question in questions)

    def _examples(self, agent, question: str) -> str:
        """The examples of the assistant's bank closest to *question*, as
        its prompt has them."""
        bank = agent.examples
        if bank is None:
            bank = load_examples(self.engine)
        examples = select_examples(
            bank, question, LANGUAGE, self.config.few_shot_k
        )
        if not examples:
            return ""
        return f"# Examples\n{prompts.format_examples(examples, LANGUAGE)}"

    def call(self, name: str, /, **arguments) -> types.CallToolResult:
        """Return the result of the assistant's tool *name* on *arguments*:
        an error, with the problems found as structured content, if it
        failed."""
        with self._lock:
            tools = self._tools(self.session())
            observation, _ = tools.call(name, arguments)
            problems = tools.problems
            return _text(
                self._cut(observation), bool(problems),
                {"problems": problems} if problems else None,
            )

    def _checked(self, query: str):
        """The tools of the session and the check of *query*, and the error
        result if it fails (else None). The check leaves no observation:
        the model may still check it."""
        tools = self._tools(self.session())
        check = tools.check(query)
        if check.ok:
            return tools, check, None
        return tools, check, _text(
            f"The query fails:\n{check.message}", True,
            {"problems": check.problems},
        )

    def inspect(self, query: str) -> types.CallToolResult:
        """Return the rows each rule of *query* gives and where a rule
        giving none empties (see validation.inspect_query); an error, with
        its problems, if the query fails its check or no rule is counted."""
        with self._lock:
            tools, check, error = self._checked(query)
            if error:
                return error
            text, rules = validation.inspect_query(
                tools.context.nl, query, LANGUAGE, tools.query_timeout,
                tools.query_memory_mb, self.limits["inspect_probes"],
                self.limits["probe_budget"],
            )
        return _text(
            "\n".join(filter(None, [check.notes, text])),
            all(rule["rows"] is None for rule in rules), {"rules": rules},
        )

    def why(self, query: str, row: list) -> types.CallToolResult:
        """Return the derivation of *row* in the result of *query* (see
        validation.explain_row); an error if the query fails its check, the
        row is not in it or its root is not explored."""
        with self._lock:
            tools, check, error = self._checked(query)
            if error:
                return error
            explanation, explored = validation.explain_row(
                tools.context.nl, query, LANGUAGE, row, tools.query_timeout,
                tools.query_memory_mb, self.limits["why_probes"],
                self.limits["why_depth"], self.limits["probe_budget"],
                self.limits["why_indent"],
            )
        return _text(
            self._cut(
                "\n".join(filter(None, [check.notes, explanation]))
            ), not explored,
        )

    def _cut(self, text: str) -> str:
        """Return *text*, or if it is longer than the most characters of an
        output, its start followed by how to narrow it, within that many
        characters (the note alone, if the limit is shorter than it)."""
        limit = self.limits["max_output_chars"]
        if len(text) <= limit:
            return text
        # truncate(text, 0) is the longest note of the characters cut
        room = limit - len(truncate(text, 0)) - len(NARROW) - 1
        return f"{truncate(text, max(room, 0))}\n{NARROW}"

    def repl(
        self, text: str, max_rows: Optional[int] = None
    ) -> types.CallToolResult:
        """
        Run *text* in the session and return its output and the first
        *max_rows* rows of each result (by default those of the ``mcp``
        limits), tab-separated; an error if it failed.
        """
        refused = sorted({
            part.split()[0] for part in split_at_commands(text)
            if part.split()[0] in REFUSED_COMMANDS
        })
        if refused:
            return _text(
                f"FAILED\n\n{', '.join(refused)}: not here, where you are "
                "the assistant: answer with ask and the tools.", True
            )
        with self._lock:
            repl = self.session()
            repl.max_rows = min(
                self.limits["max_rows"] if max_rows is None else max_rows,
                self.limits["max_repl_rows"],
            )
            parts, failed = [], False
            for part in split_at_commands(text):
                reply = self._submit(repl, part)
                parts += [reply.html.rstrip(), *map(_tsv, reply.tables)]
                if reply.failed:
                    failed = True
                    break
            self._toolbox = None  # the session may have changed
        if failed:
            parts.insert(0, "FAILED")
        return _text(
            self._cut("\n\n".join(part for part in parts if part)), failed
        )

    def _submit(self, repl, part: str):
        """
        Submit *part*, a dot-command or a program, to the session; a query
        first runs within the assistant's limits of time and memory, in
        its own process, then is shown from the rows it gave, not run
        again (or, its rules staying in the session, run again).
        """
        app = repl.app
        if part.startswith(".") or not submission_outline(
            app._nl, part
        )[0]:
            return repl.submit(part)
        config = self.config
        preview = run_preview(
            app._nl, part, LANGUAGE, 0, self.engine, config.query_timeout,
            config.query_memory_mb, self.limits["max_cells"],
        )
        if not preview.ok or (
            preview.frames is None and preview.frame is not None
        ):
            return _Failed(
                preview.text if not preview.ok else
                f"Its result, {preview.rows} rows, is more than "
                f"{self.limits['max_cells']:,} cells: restrict it."
            )
        if preview.frames is not None and app.settings.scope_queries:
            app.agent_run = AgentRun(part, preview.frames)
        return repl.submit(part)

    def final_answer(
        self, query: str, explanation: str, comments: list, question: str,
    ) -> types.CallToolResult:
        """
        Check the answer *query*, to *question*, as the assistant's final
        answer; once accepted, run it in the session and return what it
        gives, else why it is rejected.
        """
        rules = split_rules(query)
        if len(comments) != len(rules):
            numbered = "\n".join(
                f"{n}. {rule}" for n, rule in enumerate(rules, 1)
            )
            return _text(
                f"The answer is rejected: the query has {len(rules)} rules "
                f"and {len(comments)} comments. Give one comment for each "
                f"rule, in this order:\n{numbered}", True
            )
        with self._lock:
            repl = self.session()
            tools = self._tools(repl)
            observation, final = tools.call(
                "final_answer", {"query": query, "explanation": explanation}
            )
            if final is None:
                return _text(observation, True)
            preview = tools.answer_preview
            if preview.frames is None and preview.frame is not None:
                return _text(
                    f"The answer is rejected: its result, {preview.rows} "
                    f"rows, is more than {self.limits['max_cells']:,} cells, "
                    "too large to show here. Restrict it, with a threshold "
                    "on its values or fewer columns, and call final_answer "
                    "again.", True
                )
            commented = commented_query(
                rules, [" ".join(str(c).split()) for c in comments]
            )
            return self._accept(
                repl, tools, commented, explanation, question
            )

    def _accept(
        self, repl, tools, commented: str, explanation: str, question: str
    ):
        """Show the accepted answer in the session, keep it, and return
        what it gives."""
        app = repl.app
        before = repl.max_rows, app.agent_run
        frames, orders = _by_value(tools.answer_frames)
        if frames is not None:  # shown, not run again
            app.agent_run = AgentRun(commented, frames)
        repl.max_rows = self.limits["answer_rows"]
        reply = repl.submit(commented)
        if reply.failed:  # app.results are those of an earlier query
            repl.max_rows, app.agent_run = before
            return _text(
                "The answer is rejected: running it in the session "
                f"failed:\n{reply.html.strip()}\n"
                "Correct it and call final_answer again.", True
            )
        answer = Answer(
            f"a{len(self.answers) + 1}", question,
            commented, commented, explanation,
        )
        result = AgentResult(
            query=commented, language=LANGUAGE, explanation=explanation,
            valid=True, commented=commented, frames=frames,
        )
        app.assistant.last_run = (
            question, result, ProviderConfig("mcp", "command", "client"),
            "react",
        )
        app.assistant.last_ran = app.last_query
        answer.outcome = run_outcome(app)
        answer.tables = [
            {key: table[key] for key in
             ("title", "columns", "rows", "total", "truncated")}
            for table in reply.tables
        ]
        self.answers[answer.id] = answer
        self._toolbox = None
        page = self._explanation(app, answer)
        with lifted():  # the server writes the answer's files
            images = self._files(repl, answer, page)
        answer.links = links = dict(sorted(
            answer.links.items(), key=lambda item: _link_rank(item[0])
        ))
        with lifted():
            links["index"] = self._index(answer)  # the last of LINKS
        with lifted():
            self._save(answer)
        citations = list(NEUROLANG_REFERENCES)
        text = [
            f"## Answer {answer.id}" + (
                f": {answer.question}" if answer.question else ""
            ),
            f"**[Open the interactive viewer]({links[PRIMARY_LINK]})**"
            if PRIMARY_LINK in links else "",
            explanation,
            f"### Query\n```datalog\n{commented}\n```",
            *(_markdown_table(table, orders[n] if n < len(orders) else "")
              for n, table in enumerate(reply.tables)),
        ]
        text.append("### Files\n" + "\n".join(
            f"- [{_link_title(name)}]({link})" for name, link in links.items()
        ))
        text.append(REPLY_NOTE)
        text.append("### How to cite NeuroLang\n" + "\n".join(
            f"{n}. {citation}" for n, citation in enumerate(citations, 1)
        ))
        markdown = "\n\n".join(part for part in text if part)
        return types.CallToolResult(
            content=[_content(markdown)] + images + [
                types.ResourceLink(
                    name=f"{answer.id} {name}", uri=link,
                    title=f"{answer.id}: {LINKS[_link_kind(name)][0]}",
                    mime_type=LINKS[_link_kind(name)][1],
                )
                for name, link in links.items()
            ],
            # The answer once: its text, which some clients (Claude Code)
            # give their model in place of the content, the links to its
            # files and its numbers of rows, for programs.
            structured_content={
                "id": answer.id, "markdown": markdown, "links": links,
                "rows": {
                    table["title"] or "ans": table["total"]
                    for table in reply.tables
                },
            },
        )

    def _explanation(self, app, answer: Answer) -> str:
        """
        Return the page that explains the last query of *app* for *answer*,
        or "" if it has none.

        The plan runs the query again, confined as any query: in a child
        process bounded in time and memory like a query of the session, and
        never in a thread, which cannot be bounded. If the page cannot be
        made, the answer has the graph alone.
        """
        config = self.config
        title = _heading(answer) or "The query"
        try:
            return explanation_page(
                app, answer.explanation, answer.commented,
                self.limits["explain_plan"] and validation.can_fork(), title,
                lambda function: validation.in_child(
                    function, config.query_timeout, config.query_memory_mb,
                    thread=False,
                ),
            )
        except Exception:
            pass
        try:
            return last_query_page(app, title, extra="")
        except Exception:  # a query without a graph
            return ""

    def _files(self, repl, answer: Answer, explanation: str = ""):
        """
        Write the files of the result of *answer* in its folder and keep
        their links: the query, its rows, its images and their viewer, and
        its graph, the page of its *explanation*; return the glass brains
        of its first images.
        """
        app = repl.app
        folder = self.store.folder(answer.id)
        links = answer.links
        # the question the answer is for heads its pages, images and query
        heading = _heading(answer)
        query = folder / "query.dl"
        query.write_text("".join(
            f"% {_one_line(line, 1000)}\n"
            for line in (heading, answer.explanation) if line
        ) + answer.commented + "\n", encoding="utf-8")
        links["query"] = self.store.link(query)
        for n, block in enumerate(app.results):
            name = "rows" if len(app.results) == 1 else (
                f"rows-{_file_name(block.title) or n + 1}"
            )
            path = folder / f"{name}.csv"
            block.frame.to_csv(path, index=False)
            links[name] = self.store.link(path)
        images = []
        request = nifti.parse_view_args("")
        shown = app.results and nifti.last_results_layers(app, request)
        if shown:
            layers, extra, request, titles = shown
            try:
                page = nifti.viewer_page(
                    app, layers, request, heading or nifti.view_title(
                        request, layers[0][1], titles
                    ), explanation=explanation, **extra
                )
                view = folder / "view.html"
                view.write_text(page, encoding="utf-8")
                links[PRIMARY_LINK] = self.store.link(view)
            except Exception:  # the answer stands without its viewer
                pass
            for n, (name, path) in enumerate(layers):
                stem = "result" if len(layers) == 1 else (
                    f"result-{_file_name(name) or n + 1}"
                )
                image = folder / f"{stem}.nii.gz"
                try:
                    shutil.move(path, image)
                    links[stem] = self.store.link(image)
                    if n < self.limits["answer_images"]:
                        png = nifti.render_png(
                            nifti.read_nifti(image),
                            threshold=request.threshold,
                        )
                        images.append(types.ImageContent(
                            type="image", mime_type="image/png",
                            data=_base64(png),
                        ))
                        # a file too: a client may show its model the
                        # image, not its user
                        brain = folder / ("glass-brain.png" if not n else
                                          f"glass-brain-{n + 1}.png")
                        brain.write_bytes(png)
                        links[brain.stem] = self.store.link(brain)
                except Exception:  # the answer stands without its image
                    pass
        if explanation:
            graph = folder / "graph.html"
            graph.write_text(explanation, encoding="utf-8")
            # an answer without a brain has this page for its viewer
            links["graph" if PRIMARY_LINK in links else PRIMARY_LINK] = (
                self.store.link(graph)
            )
        repl.output()  # what making them said, of files moved since
        return images


def _heading(answer: Answer) -> str:
    """Return the question the *answer* is for, to head its pages."""
    return f"{answer.id}: {answer.question}" if answer.question else ""


# The styles of the page of the answers of a session (see index_page): the
# REPL's colours, and the page's own. The page is light, and dark if the
# system is: tokens.css has the dark theme by default, the light one for
# data-theme=light.
INDEX_STYLES = tuple(
    Path(__file__).with_name(name) for name in ("tokens.css", "answers.css")
)
INDEX_THEME = (
    '<script>if (matchMedia("(prefers-color-scheme: dark)").matches) '
    'document.documentElement.dataset.theme = "dark";</script>'
)

# The files of an answer, in the order they are given: their kind, title
# and type.
LINKS = {
    "viewer": ("interactive viewer", "text/html"),
    "glass": ("glass brain (PNG)", "image/png"),
    "result": ("NIfTI image", "application/gzip"),
    "rows": ("rows (CSV)", "text/csv"),
    "graph": ("explanation of the query (graph, plan)", "text/html"),
    "query": ("query (Datalog)", "text/plain"),
    "index": ("the answers of the session", "text/html"),
}
# The kind of file the page of the answers offers first, as the primary
# button, and the one whose picture, a glass brain, opens it.
PRIMARY_LINK = "viewer"
PICTURE_LINK = "glass"


def _link_title(name: str) -> str:
    """The title of the file *name* of an answer in its list of files:
    ``rows-ans`` is "Rows (CSV): ans"."""
    kind, _, part = name.partition("-")
    if kind == "glass":  # glass-brain, glass-brain-2
        part = name[len("glass-brain"):].lstrip("-")
    title = LINKS[kind][0]
    return title[0].upper() + title[1:] + (f": {part}" if part else "")


def _href(answer: str, link: str) -> str:
    """The address of the file at *link* of the answer *answer*, relative to
    the page of the answers, quoted and escaped for an attribute."""
    name = unquote(link.rpartition("/")[2])
    return html.escape(f"{quote(answer)}/{quote(name)}")


def _rows_table(table: dict) -> str:
    """The first rows of a result as a table that scrolls in its box, under
    a caption with its number of rows."""
    title = f"{table['title']}: " if table["title"] else ""
    caption = html.escape(f"{title}the query gave {_row_count(table)}")
    numbers = [  # the columns of numbers, aligned to the right
        all(_is_number(row[n]) for row in table["rows"] if row[n] is not None)
        for n in range(len(table["columns"]))
    ]
    head = "".join(
        f'<th scope="col"{" class=num" if number else ""}>'
        f"{html.escape(_shown(column))}</th>"
        for column, number in zip(table["columns"], numbers)
    )
    rows = "".join(
        "<tr>" + "".join(
            ('<td class="num">' if number else "<td>")
            + f"{html.escape(_shown(cell))}</td>"
            for cell, number in zip(row, numbers)
        ) + "</tr>"
        for row in table["rows"]
    )
    return (
        f'<div class="rows" role="region" tabindex="0" aria-label="{caption}">'
        f"<table><caption>{caption}</caption><thead><tr>{head}</tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def _gave(answer: Answer) -> str:
    """What the query of *answer* gave, as a table for each of its results
    that has rows; else as its outcome, a line: no rows, or the error."""
    tables = [table for table in answer.tables if table["rows"]]
    if tables:
        return "".join(_rows_table(table) for table in tables)
    return f"<p>{html.escape(answer.outcome)}</p>" if answer.outcome else ""


def index_page(answers) -> str:
    """The page of the answers of a session, the latest first: each with
    its question, its explanation, its glass brain opening its viewer, the
    links to its files, relative to the page, as buttons, and what it gave
    and its query, folded; in the styles of :data:`INDEX_STYLES`."""
    cards = []
    for answer in reversed(answers):
        ident = html.escape(answer.id)
        local = {
            name: _href(answer.id, link)
            for name, link in answer.links.items() if name != "index"
        }
        first = {}  # the first file of each kind
        for name in local:
            first.setdefault(_link_kind(name), name)
        files = "".join(
            "<li><a"
            + (' class="primary"' if _link_kind(name) == PRIMARY_LINK else "")
            + f' href="{path}">{html.escape(_link_title(name))}</a></li>'
            for name, path in local.items()
        )
        brain = ""
        if PICTURE_LINK in first:
            viewer = first.get(PRIMARY_LINK)
            image = (
                f'<img src="{local[first[PICTURE_LINK]]}" alt="Glass brain of '
                f'the result of {ident}'
                + (': open the interactive viewer">' if viewer else '">')
            )
            brain = (
                f'<a class="map" href="{local[viewer]}">{image}</a>'
                if viewer else f'<p class="map">{image}</p>'
            )
        gave = _gave(answer)
        cards.append(
            f'<article aria-labelledby="{ident}"><h2 id="{ident}">'
            f'<span class="id">{ident}</span>'
            f"{html.escape(answer.question or '(no question)')}</h2>"
            + (f'<p class="answer">{html.escape(answer.explanation)}</p>'
               if answer.explanation else "")
            + f'{brain}<ul class="files">{files}</ul>'
            + (f"<details><summary>What the query gave</summary>{gave}"
               "</details>" if gave else "")
            + ("<details><summary>Show the query</summary>"
               f"<pre tabindex=\"0\">{html.escape(answer.commented)}</pre></details>"
               if answer.commented else "")
            + "</article>"
        )
    count = f"{len(answers)} answer{'s' * (len(answers) != 1)}"
    styles = "".join(
        style.read_text(encoding="utf-8") for style in INDEX_STYLES
    )
    return (
        '<!doctype html><html lang="en" data-theme="light"><head>'
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>NeuroLang answers</title>{INDEX_THEME}"
        f"<style>{styles}</style></head><body>"
        "<main><header><h1>The answers of this NeuroLang session</h1>"
        f"<p>{count}, the latest first.</p></header>"
        + "".join(cards) + "</main></body></html>"
    )


def _by_value(frames):
    """Return the result *frames*, ``(title, frame)``, each by its value,
    highest first (its last column of numbers with decimals, a
    probability, a lift...), and the column each is ordered by ("" for
    none); None, () when there are no frames."""
    if frames is None:
        return None, ()
    ordered, orders = [], []
    for title, frame in frames:
        values = [
            column for column in frame.columns
            if getattr(frame[column].dtype, "kind", "") == "f"
        ]
        if values:
            frame = frame.sort_values(
                values[-1], ascending=False, kind="stable"
            ).reset_index(drop=True)
        ordered.append((title, frame))
        orders.append(str(values[-1]) if values else "")
    return ordered, orders


def _markdown_table(table: dict, order: str = "") -> str:
    """Return the rows of a result of the REPL as a Markdown table, after
    a heading with its name and number of rows, and the column they are
    ordered by, highest first; numbers to 4 significant digits."""
    count = _row_count(table) + (
        f", by {order}, highest first" if order else ""
    )
    title = f"### Result{': ' + table['title'] if table['title'] else ''}"
    lines = [
        f"{title} ({count})",
        "| " + " | ".join(map(markdown_cell, table["columns"])) + " |",
        "|" + "---|" * len(table["columns"]),
    ]
    lines.extend(
        "| " + " | ".join(markdown_cell(cell) for cell in row) + " |"
        for row in table["rows"]
    )
    return "\n".join(lines)


def _row_count(table: dict) -> str:
    """The number of rows of a result of the REPL, and how many of them its
    *table* holds if it is cut: "30 rows, the first 20"."""
    total = table["total"]
    return f"{total} row{'s' * (total != 1)}" + (
        f", the first {len(table['rows'])}" if table["truncated"] else ""
    )


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _shown(value) -> str:
    """A value of a result as text: numbers with decimals to 4 significant
    digits, a missing one as nothing."""
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def markdown_cell(value) -> str:
    """A value in a cell of a Markdown table."""
    return _shown(value).replace("|", "\\|").replace("\n", " ")


def _link_kind(name: str) -> str:
    """The kind of the file *name* of an answer: ``rows-ans`` is rows."""
    return name.split("-", 1)[0]


def _link_rank(name: str) -> int:
    return list(LINKS).index(_link_kind(name))


@dataclass
class _Failed:
    """The reply to a query refused before it ran in the session."""

    html: str
    tables: list = field(default_factory=list)
    failed: bool = True


def _text(
    text: str, error: bool = False, structured: Optional[dict] = None
) -> types.CallToolResult:
    """The result of a tool: *text*, an error if *error*, with the
    *structured* content if any."""
    return types.CallToolResult(
        content=[_content(text)], is_error=error,
        structured_content=structured,
    )


def _content(text: str) -> types.TextContent:
    return types.TextContent(type="text", text=text)


def _base64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _file_name(title: str) -> str:
    """The *title* of a result, as a part of a file's name."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in title)


def _tsv(table: dict) -> str:
    """Return the rows of a result of the REPL as tab-separated text."""
    lines = [table["title"]] if table["title"] else []
    lines.append("\t".join(table["columns"]))
    lines.extend(
        "\t".join("" if cell is None else str(cell) for cell in row)
        for row in table["rows"]
    )
    shown = len(table["rows"])
    if table["truncated"]:
        lines.append(
            f"({shown} of {table['total']} rows: `.save PATH` writes them "
            "all)"
        )
    return "\n".join(lines)


async def logged(name: str, arguments: dict, run):
    """
    Return ``run()``, the call of the tool *name* on *arguments*, logged
    with its time and outcome. It runs in a thread; if the client cancels
    the call, the query it runs, in a process of its own, is stopped, so
    that the session is free for the next call at once.
    """
    start = time.monotonic()
    try:
        result = await anyio.to_thread.run_sync(run, abandon_on_cancel=True)
    except anyio.get_cancelled_exc_class():
        stopped = validation.stop_queries()
        log.info(
            "%s %s -> cancelled after %.1f s (%d queries stopped)", name,
            _brief(arguments), time.monotonic() - start, stopped,
        )
        raise
    except Exception as error:
        log.info(
            "%s %s -> error after %.1f s: %s", name, _brief(arguments),
            time.monotonic() - start, error,
        )
        raise
    log.info(
        "%s %s -> %s (%.1f s)", name, _brief(arguments),
        _outcome(name, result), time.monotonic() - start,
    )
    return result


def _brief(arguments: dict) -> str:
    """The *arguments* of a tool call on one line of the log."""
    return " ".join(
        f"{key}={_one_line(str(value), 400)}"
        for key, value in arguments.items() if value not in (None, "")
    )


def _outcome(name: str, result) -> str:
    """What the tool *name* returned, on one line of the log: an accepted
    answer's id, rows, images and folder, else the first line of its text."""
    if isinstance(result, types.CallToolResult):
        answer = result.structured_content
        if name == "final_answer" and answer and not result.is_error:
            rows = ", ".join(
                f"{title}: {total} rows"
                for title, total in answer["rows"].items()
            )
            images = sum(c.type == "image" for c in result.content)
            folder = answer["links"]["query"].rsplit("/", 1)[0]
            return (
                f"accepted {answer['id']} ({rows}; {images} images) "
                f"in {folder}"
            )
        result = result.content[0].text
    return _one_line(result.strip().split("\n", 1)[0], 200)


def _one_line(text: str, limit: int) -> str:
    text = " | ".join(line.strip() for line in text.splitlines())
    return text if len(text) <= limit else f"{text[:limit]}..."


def assistant_settings(path=None) -> AssistantConfig:
    """
    Return the assistant settings of the LLM configuration (see
    :func:`~.llm.config.config_path`), such as the time and memory a query
    may take: its ``assistant`` section, which needs no provider here, the
    client's model answering; the defaults without one.
    """
    try:
        with open(config_path(path), encoding="utf-8") as stream:
            data = yaml.safe_load(stream) or {}
    except (OSError, yaml.YAMLError):
        return AssistantConfig()
    return assistant(data.get("assistant"))


class HttpBridge:
    """
    The MCP server's HTTP app (``streamable_http_app``, an ASGI app) run
    without an HTTP server of its own, for one that has its own, as the
    REPL server does: an event loop in a thread runs the app's lifespan,
    and :meth:`call` runs one HTTP request through the app.
    """

    def __init__(self, app, start_seconds: float = 30):
        self.app = app
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self._started = threading.Event()
        self._failed: Optional[BaseException] = None
        asyncio.run_coroutine_threadsafe(self._lifespan(), self.loop)
        if not self._started.wait(start_seconds) or self._failed:
            raise RuntimeError(
                f"The MCP app did not start: {self._failed or 'timed out'}"
            )

    async def _lifespan(self) -> None:
        asked = False

        async def receive():
            nonlocal asked
            if not asked:
                asked = True
                return {"type": "lifespan.startup"}
            await asyncio.Event().wait()  # until the loop ends

        async def send(message):
            if message["type"] == "lifespan.startup.complete":
                self._started.set()
            elif message["type"] == "lifespan.startup.failed":
                self._failed = RuntimeError(message.get("message", ""))
                self._started.set()

        try:
            await self.app(
                {"type": "lifespan", "asgi": {"version": "3.0"}}, receive,
                send,
            )
        except BaseException as error:  # told by __init__
            self._failed = error
            self._started.set()

    def call(self, method: str, path: str, headers: dict, body: bytes):
        """Return the app's answer to an HTTP request: (status, headers,
        body), its headers a list of (name, value)."""
        return asyncio.run_coroutine_threadsafe(
            self._call(method, path, headers, body), self.loop
        ).result()

    async def _call(self, method, path, headers, body):
        path, _, query = path.partition("?")
        scope = {
            "type": "http", "asgi": {"version": "3.0"},
            "http_version": "1.1", "method": method, "scheme": "http",
            "path": path, "raw_path": path.encode(),
            "query_string": query.encode(), "root_path": "",
            "headers": [
                (name.lower().encode("latin-1"), value.encode("latin-1"))
                for name, value in headers.items()
            ],
            "server": ("127.0.0.1", 0), "client": ("127.0.0.1", 0),
        }
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body,
                        "more_body": False}
            await asyncio.Event().wait()  # the client does not disconnect

        answer = {"status": 500, "headers": [], "body": b""}

        async def send(message):
            if message["type"] == "http.response.start":
                answer["status"] = int(message["status"])
                answer["headers"] = [
                    (name.decode("latin-1"), value.decode("latin-1"))
                    for name, value in message.get("headers", [])
                ]
            elif message["type"] == "http.response.body":
                answer["body"] += message.get("body", b"")

        await self.app(scope, receive, send)
        return answer["status"], answer["headers"], answer["body"]


def http_app(session: McpSession):
    """The HTTP app of the MCP server of *session*, stateless, answering in
    JSON (no event streams), for a server that authenticates its clients
    itself, as the REPL server does: its Host is not checked."""
    from mcp.server.transport_security import TransportSecuritySettings

    return server(session).streamable_http_app(
        stateless_http=True, json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )


def _hints(
    read_only: bool = True, destructive: bool = False,
    open_world: bool = False,
) -> types.ToolAnnotations:
    """The annotations of a tool: by default it only reads the session
    and its world is closed (MCP's defaults are the opposite)."""
    return types.ToolAnnotations(
        read_only_hint=read_only, destructive_hint=destructive,
        open_world_hint=open_world,
    )


def server(session: McpSession):
    """Return the MCP server of *session*, with its tools."""
    mcp = MCPServer(
        "neurolang", instructions=INSTRUCTIONS.format(engine=session.engine),
        version=__version__,
        log_level="WARNING",  # INFO logs every rewrite of the engine
    )

    # A text result is not also given as structured content.
    text_tool = functools.partial(mcp.tool, structured_output=False)
    # The tools that only look: ask too, which resets the assistant's
    # tools but changes nothing the user sees.
    read_tool = functools.partial(text_tool, annotations=_hints())
    # Those that run a query are open-world if the session may reach the
    # network: the relations of the SPARQL endpoints are live.
    open_world = (
        confined_roots() is None or any_address() or bool(allowed_endpoints())
    )
    query_tool = functools.partial(
        text_tool, annotations=_hints(open_world=open_world)
    )

    @read_tool(title="Start answering a question")
    async def ask(
        question: str, refine: str = "", brief: bool = False
    ) -> str:
        """
        Start answering a question on the engine: it returns the
        instructions, the syntax, the guidance and examples close to the
        question. Set brief=true only if the full reply of an earlier ask
        is in your context: it then returns only the examples and the task.
        Set refine to an answer's id (a1, ...) or to `last` (the last query
        run) to change it for the question instead.
        """
        return await logged(
            "ask", {"question": question, "refine": refine, "brief": brief},
            lambda: session.ask(question, refine, brief),
        )

    described = {tool["name"]: tool["description"] for tool in prompts.TOOLS}

    async def _called(name: str, **arguments) -> types.CallToolResult:
        return await logged(
            name, arguments, lambda: session.call(name, **arguments)
        )

    @read_tool(
        title="List the predicates", description=described["list_predicates"]
    )
    async def list_predicates() -> types.CallToolResult:
        return await _called("list_predicates")

    @query_tool(
        title="Describe a predicate",
        description=described["describe_predicate"],
    )
    async def describe_predicate(name: str) -> types.CallToolResult:
        return await _called("describe_predicate", name=name)

    @query_tool(
        title="Search the stored values",
        description=described["search_values"],
    )
    async def search_values(
        pattern: str,
        predicate: Annotated[str, Field(
            description="Search only this predicate; empty: all of them."
        )] = "",
        column: Annotated[str, Field(
            description="Search only this column, by name or number, of "
            "predicate."
        )] = "",
    ) -> types.CallToolResult:
        return await _called(
            "search_values", pattern=pattern,
            predicate=predicate or None, column=column or None,
        )

    @read_tool(title="Check a query", description=described["check_query"])
    async def check_query(query: str) -> types.CallToolResult:
        return await _called("check_query", query=query)

    @query_tool(title="Run a query", description=described["run_query"])
    async def run_query(query: str) -> types.CallToolResult:
        return await _called("run_query", query=query)

    @query_tool(
        title="Inspect a query's rules",
        description="Show, for a query that gives no rows or unexpected "
        "ones, the rows each of its rules gives, and for a rule giving "
        "none the first atom that empties its body: the rows of the atoms "
        "before it and the variables they share with it. Comparisons, "
        "negations and aggregations are not cut at. Use it before "
        "guessing at the joins or constants. It runs at most "
        f"{session.limits['inspect_probes']} queries."
    )
    async def inspect(query: str) -> types.CallToolResult:
        return await logged(
            "inspect", {"query": query}, lambda: session.inspect(query)
        )

    @query_tool(
        title="Explain a row",
        description="The derivation of one row of a query's result: which "
        "rule and which facts give it, as an indented tree (a fact, a rule "
        "and the atoms it rests on, a comparison, a negation, an "
        "aggregation not expanded). Use it to check an answer or to show "
        "why a row is there. `row` is the values of the row, in the "
        "order of the columns of ans, typed as the columns are (numbers as "
        "numbers, text as strings: [\"alice\", 3], not [\"alice\", "
        "\"3\"]); expands "
        f"rules to a depth of {session.limits['why_depth']}, with at most "
        f"{session.limits['why_probes']} queries; probabilistic rules are "
        "not expanded."
    )
    async def why(
        query: str,
        row: Annotated[list, Field(
            description="The values of the row, one per column of ans."
        )],
    ) -> types.CallToolResult:
        return await logged(
            "why", {"query": query, "row": row},
            lambda: session.why(query, row),
        )

    @mcp.tool(
        title="Give the final answer",
        annotations=_hints(read_only=False, open_world=open_world),
        description=described["final_answer"] + " With a comment, a short "
        "narrative of one or two sentences, for each rule of the query, in "
        "order, on how it contributes to the explanation, and the question "
        "it answers as question. Once accepted, "
        "returns the commented query, its rows, images and links to the "
        "viewer and the files of the result: show them to the user, and "
        "always end your reply with the links, the viewer's first, and the "
        "references to cite NeuroLang."
    )
    async def final_answer(
        query: str, explanation: str,
        comments: Annotated[list[str], Field(
            description="For each rule of the query, in order, one or two "
            f"sentences (at most {COMMENT_WORDS} words) that read in order tell the query "
            "as a story: First ..., Then ..., Finally what the answer holds; "
            "name the thresholds, terms and relations the rule uses."
        )],
        question: Annotated[str, Field(
            description="The question the query answers."
        )],
    ) -> types.CallToolResult:
        return await logged(
            "final_answer",
            {"query": query, "explanation": explanation,
             "comments": comments, "question": question},
            lambda: session.final_answer(
                query, explanation, comments, question
            ),
        )

    @read_tool(title="List the answers")
    async def list_answers() -> str:
        """
        The answers of this session and of the earlier ones (kept 7 days),
        latest first, with their questions and viewers: their ids are what
        ask's refine takes.
        """
        return await logged("list_answers", {}, session.list_answers)

    @read_tool(title="Status of the server")
    async def status() -> str:
        """
        What this server is: its engine and grid, where the files of the
        answers go, whether the statements are confined, and whether the
        engine is built yet (it takes a minute at the start).
        """
        return await logged("status", {}, session.status)

    @read_tool(title="Example questions")
    async def examples(topic: str = "") -> str:
        """
        The example questions of the assistant's bank on this engine: the
        topics, or the questions of one; for the user to pick what to ask.
        """
        return await logged(
            "examples", {"topic": topic}, lambda: session.examples(topic)
        )

    @text_tool(
        title="Run in the REPL",
        annotations=_hints(
            read_only=False, destructive=True, open_world=open_world
        ),
    )
    async def repl(
        text: Annotated[str, Field(
            description="Statements and dot-commands, as typed at the "
            "prompt."
        )],
        max_rows: Annotated[int, Field(
            description="The most rows to return of each result, at most "
            f"{session.limits['max_repl_rows']}.",
            ge=0,
        )] = session.limits["max_rows"],
    ) -> types.CallToolResult:
        """
        Run text in the NeuroLang REPL session, as typed at its prompt:
        statements (rules, facts, queries) and dot-commands (`.help`).
        Returns the output and the first max_rows rows of each result,
        tab-separated.
        """
        return await logged(
            "repl", {"text": text}, lambda: session.repl(text, max_rows)
        )

    return mcp


def build_engine(args):
    """
    Build the engine of the CLI's *args*, with its text embeddings loaded,
    as the REPL server does: the queries run in forked processes, and on
    macOS one cannot load the model, nor download it (SIGABRT, as
    ``similar_study`` did); it uses the one loaded here.
    """
    nl = engine_registry.build_engine(
        args.engine, Path(args.data_dir), args.resolution,
        use_cache=not args.no_engine_cache,
    )
    if getattr(nl, "text_embedding_indexes", None):
        from neurolang_apps.utils import text_embeddings

        text_embeddings.preload(nl)
    return nl


def confine(args) -> Optional[list]:
    """
    Confine the statements of the session, unless the CLI's *args* say
    ``--unconfined``: they read the engine's data and the answers' files
    only, and write no file (see :mod:`neurolang.confine`); what the
    server does, building the engine and writing the answers' files, is
    not. Return the directories they may read, None if not confined.
    """
    if args.unconfined:
        return None
    roots = [
        Path(args.data_dir).expanduser().resolve(),
        Path(args.results_dir or RESULTS_DIR).expanduser().resolve(),
        *(Path(d).expanduser().resolve()
          for d in getattr(args, "allow_dir", None) or ()),
    ]
    os.environ[CONFINE_ENV] = os.pathsep.join(map(str, roots))
    return roots


def main(args, initial_program: str = "") -> None:
    """Serve the REPL on the engine of the CLI's *args* over stdio."""
    def build():
        return build_engine(args)

    confine(args)
    os.umask(0o077)  # the answers' files and the log, the user's only

    if args.log:
        handler = logging.FileHandler(Path(args.log).expanduser())
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    session = McpSession(
        args.engine, build, initial_program,
        results_dir=Path(args.results_dir or RESULTS_DIR),
        config=assistant_settings(), lazy=args.build_on_first_call,
        keep_days=args.keep_results, limits=args.limits,
    )
    session.about = {
        "Grid": f"{getattr(args, 'resolution', '?')} mm",
        "Data": str(args.data_dir),
        **({"Log": str(args.log)} if args.log else {}),
    }
    server(session).run("stdio")
