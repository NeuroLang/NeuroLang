"""
The LLM query assistant in the REPL: ``.ask`` and ``.llm``.

``.ask <question>`` turns the question into a query of the session's
language with an LLM (see :mod:`neurolang_apps.utils.llm`), printing the
steps of the agent as they run. The query is not run: it is put in the
next prompt, to be read, edited and run with Enter, each rule under a
comment line explaining it (``comment_rules``). ``.llm <question>``
does the same with the ReAct agent writing Datalog, whatever the mode
and the configured strategy. ``--steps N`` sets the most steps of the
ReAct agent for one question. ``.llm`` alone, ``.llm provider NAME``,
``.llm strategy icl|react``, ``.llm steps N`` and ``.llm reload`` show
and change the provider, the strategy and the steps of the assistant.
When sharing is on (see :mod:`neurolang_apps.utils.llm.feedback`), each
answer is posted to a feedback server, and ``.rate`` and ``.refine``
rate and correct the last one there; ``.rate`` keeps the rating in a file
of the user's configuration directory when sharing is off, and ``.refine``
always puts the last query in the prompt.

The assistant needs the ``llm`` extra; the REPL works without it.
"""

import json
from dataclasses import dataclass, replace
from datetime import datetime
from typing import NamedTuple, Optional

from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from neurolang_apps.utils import query_highlight

from .commands import HELP_TOPICS, command, uses_predicates
from .interrupt import call_interruptibly

LLM_DEPENDENCIES = ("httpx",)
LANGUAGE_FLAGS = {"--datalog": "datalog"}
STRATEGY_FLAGS = {"--icl": "icl", "--react": "react"}
ASK_USAGE = (
    ".ask [--datalog] [--icl|--react] [--steps N] [--refine] "
    "QUESTION"
)
LLM_SETTINGS_USAGE = (
    ".llm [provider NAME|strategy icl|react|steps N|effort LEVEL|reload]"
)
LLM_USAGE = (
    ".llm [--steps N] [--refine] QUESTION | .llm [provider NAME|strategy "
    "icl|react|steps N|effort LEVEL|reload]"
)
# The first words of .llm that change the settings rather than ask.
LLM_SETTINGS = ("provider", "strategy", "steps", "effort", "reload")


@dataclass
class AssistantState:
    """
    The assistant of a REPL session.

    *config_path* and *provider* are those requested on the command line
    (``--llm-config``, ``--llm-provider``); *strategy* and *steps* (the
    most steps of the ReAct agent) and *effort* (``low`` to ``max``, how
    hard the model thinks) override the configuration's.
    *client* replaces the provider's chat client (in tests). The
    configuration is read when first needed.
    """

    config_path: Optional[str] = None
    provider: Optional[str] = None
    strategy: Optional[str] = None
    steps: Optional[int] = None
    effort: Optional[str] = None
    client: object = None
    _config: object = None
    _feedback: object = None
    # The last answer, for .rate and .refine: its id on the feedback
    # server, its query and the REPL's last query when it was asked.
    last_answer: Optional[dict] = None
    # What the last answer was made of, to share it when it is rated:
    # (question, result, provider, strategy).
    last_run: Optional[tuple] = None
    # The REPL's last query when the last answer was made, to tell whether
    # a query ran since (see :func:`previous_attempt`).
    last_ran: Optional[tuple] = None
    # What the last request of the assistant used, answers and
    # descriptions: (result, provider).
    last_usage: Optional[tuple] = None

    def config(self):
        """Return the configuration, reading it the first time."""
        if self._config is None:
            from neurolang_apps.utils.llm import load_config
            self._config = load_config(self.config_path)
        return self._config

    def feedback(self, say):
        """
        Return the client of the feedback server, None if sharing is
        off (see :mod:`neurolang_apps.utils.llm.feedback`).
        """
        if self._feedback is None:
            from neurolang_apps.utils.llm.feedback import feedback_client
            self._feedback = feedback_client(self.config(), say)
        return self._feedback

    def provider_config(self):
        """Return the provider in use, with the session's *effort* if it
        set one."""
        provider = self.config().provider(self.provider)
        if self.effort:
            from neurolang_apps.utils.llm.config import check_effort
            provider = replace(provider, effort=check_effort(
                provider.api, self.effort, f"provider {provider.name!r}"))
        return provider

    def reload(self):
        """Read the configuration again and return it."""
        self._config = self._feedback = None
        return self.config()


def _llm_available(app) -> bool:
    """Return True if the LLM dependencies are installed, else say so."""
    try:
        import httpx  # noqa: F401
    except ImportError:
        app.failed = True
        app.console.print(
            "The LLM assistant needs the optional dependency "
            f"{' and '.join(LLM_DEPENDENCIES)}. Install it with:\n"
            '    pip install "neurolang[llm]"', style="yellow", markup=False,
        )
        return False
    return True


class AskRequest(NamedTuple):
    """
    The options and the question of ``.ask`` or ``.llm``: the language,
    the strategy and the most steps of the agent, None when not given, and
    whether to *refine* the last query rather than start afresh.
    """

    language: Optional[str]
    strategy: Optional[str]
    question: str
    steps: Optional[int] = None
    refine: bool = False


def parse_steps(text: str) -> int:
    """Return the number of steps *text*, a positive integer."""
    if not text.isdigit() or int(text) < 1:
        raise ValueError(
            f"The number of steps is a positive integer, not {text!r}."
        )
    return int(text)


def parse_ask(arg: str, usage: str = ASK_USAGE) -> AskRequest:
    """
    Return the request of ``.ask`` *arg*: its options and its question.

    The options come first: ``--datalog``, ``--icl``/``--react``, ``--steps N`` and ``--refine``. The question is
    the rest of the line, as typed.
    """
    language = strategy = steps = None
    refine = False
    rest = arg.strip()
    while rest.startswith("--"):
        flag, _, remainder = rest.partition(" ")
        if flag in LANGUAGE_FLAGS:
            language = LANGUAGE_FLAGS[flag]
        elif flag in STRATEGY_FLAGS:
            strategy = STRATEGY_FLAGS[flag]
        elif flag == "--steps":
            value, _, remainder = remainder.strip().partition(" ")
            steps = parse_steps(value)
        elif flag == "--refine":
            refine = True
        else:
            raise ValueError(f"Unknown option {flag}. Usage: {usage}")
        rest = remainder.strip()
    return AskRequest(language, strategy, rest, steps, refine)


def _target_language(app, flag: Optional[str], config) -> str:
    """Return the language of the query: flag, configuration or Datalog."""
    if flag:
        return flag
    if config.assistant.language != "auto":
        return config.assistant.language
    return "datalog"


# The rich styles of the kinds of fragments of a query, as the prompt
# highlights them (``editing.STYLE``).
QUERY_STYLES = {
    "comment": "italic white",  # ANSI's light grey, as at the prompt
    "keyword": "bold magenta",
    "operator": "bold blue",
    "predicate": "blue",
    "string": "green",
    "number": "cyan",
}


def query_text(query: str, language: str, indent: str = "") -> Text:
    """Return *query* highlighted as *language*, its lines indented."""
    text = Text()
    for n, line in enumerate(query.strip().split("\n")):
        if n:
            text.append("\n")
        text.append(indent)
        for kind, fragment in query_highlight.tokens(line):
            text.append(fragment, style=QUERY_STYLES.get(kind, ""))
    return text


def _call_text(step) -> str:
    """Return the tool call of *step* without its query: ``name(a=v)``."""
    arguments = ", ".join(
        f"{key}={value!r}" for key, value in step.arguments.items()
        if key != "query"
    )
    return f"{step.action}({arguments})"


def _step_printer(app, language: str):
    """
    Return the function printing a step of the agent, dimmed, but for
    the query of its tool call, highlighted as *language*.
    """
    def print_step(step) -> None:
        console = app.err_console
        if step.thought:
            thought = " ".join(step.thought.split())
            if len(thought) > 200:
                thought = thought[:200] + "…"
            console.print(f"  [dim italic]{escape(thought)}[/dim italic]")
        if step.action and step.action != "answer":
            observation = step.observation.strip().splitlines()
            summary = observation[0] if observation else ""
            if len(observation) > 1:
                summary += f" (+{len(observation) - 1} lines)"
            console.print(f"  [dim]→ {escape(_call_text(step))}[/dim]")
            query = step.arguments.get("query")
            if isinstance(query, str) and query.strip():
                console.print(query_text(query, language, "      "))
            console.print(f"    [dim]{escape(summary)}[/dim]")
    return print_step


# The events the assistant sends to ``app.agent_events`` while it works,
# dicts with an ``event`` key: ``ask`` (question, language, provider, model,
# strategy), then for each request to the model ``request`` (call) and
# ``reply`` (call, text, tool_calls, usage, seconds or error; the model has
# answered and its tool is about to run), and for each step of the agent
# ``step`` (thought, action, arguments, observation); ``done`` (valid,
# query, explanation, error, calls, tokens, seconds, verified, back_translation,
# verification, out_of_steps) ends them.
AGENT_EVENTS = ("ask", "request", "reply", "step", "done")


def _step_event(step) -> dict:
    """Return the ``step`` event of the finished *step* of the agent."""
    return {
        "event": "step", "thought": step.thought, "action": step.action,
        "arguments": step.arguments, "observation": step.observation,
    }


def _also_sending(on_step, events):
    """Return *on_step* sending the ``step`` event of each step too."""
    def sending(step) -> None:
        on_step(step)
        events(_step_event(step))
    return sending


def _done_event(result) -> dict:
    """Return the ``done`` event of the *result* of the agent."""
    return {
        "event": "done", "valid": result.valid, "query": result.query,
        "explanation": result.explanation, "sentences": result.sentences,
        "error": result.error,
        "calls": result.calls, "tokens": result.usage.get("input", 0)
        + result.usage.get("output", 0),
        "seconds": result.seconds, "verified": result.verified,
        "back_translation": result.back_translation,
        "verification": result.verification,
        "out_of_steps": result.out_of_steps,
    }


def runnable_query(result) -> str:
    """
    Return the query of the agent's *result* to run: with its comment
    lines, which Datalog ignores.
    """
    return result.commented or result.query


def _show_summary(app, result) -> None:
    """
    Print what the query does, above it and apart from it: the
    explanation the model gave and the query read back in English. Out
    of steps, the query is no final answer: the summary says so, in yellow.
    """
    summary = Text()
    if result.explanation:
        summary.append(
            result.explanation,
            style="yellow" if result.out_of_steps else "",
        )
    if result.back_translation:
        if summary:
            summary.append("\n")
        summary.append("Reads back as: ", style="dim")
        summary.append(result.back_translation, style="dim italic")
    if summary:
        app.console.print(Panel(
            summary, title="Summary", title_align="left",
            border_style="yellow" if result.out_of_steps else "cyan",
        ))


def _show_verification(app, result) -> None:
    """Print the verdict of the check of the query, when it is against it."""
    if result.back_translation and result.verified is False:
        app.console.print(
            "[yellow]The check found that the query may not answer the "
            f"question: {escape(result.verification)}[/yellow]"
        )


def _show_usage(app, result) -> None:
    """Print what the requests of the agent's *result* used."""
    tokens = result.usage.get("input", 0) + result.usage.get("output", 0)
    usage = f"{result.calls} LLM calls"
    if tokens:
        usage += f", {tokens} tokens"
    if result.usage.get("cached"):
        usage += f", {result.usage['cached']} read from the cache"
    if result.usage.get("cost") is not None:
        usage += f", ${result.usage['cost']:.4f}"
    app.err_console.print(f"[dim]{usage}[/dim]")


def _show_prompt_hint(app, shown: bool) -> None:
    """Tell that the query is in the prompt, and what to do with it:
    *shown* if its result is already displayed."""
    app.console.print(
        "[dim]The query is in the prompt: edit it to run it again, "
        "or press Enter to see its result again.[/dim]" if shown else
        "[dim]The query is in the prompt: edit it or press Enter to "
        "run it.[/dim]"
    )


def _show_result(app, result) -> None:
    """
    Print the query of the agent's *result*, each rule under a comment
    line explaining it if the model wrote them, below a summary of what
    it does, and put it in the prompt.
    """
    if result.valid:
        _show_summary(app, result)
        app.console.print(Panel(
            query_text(result.commented or result.query, result.language),
            title=f"{result.language.upper()} query",
            border_style="yellow" if result.out_of_steps else "green",
        ))
        _show_verification(app, result)
    else:
        app.failed = True
        app.console.print(
            f"[red]No valid query:[/red] {escape(result.error)}"
        )
        if result.query:
            app.console.print(Panel(
                query_text(result.query, result.language),
                title="last attempt", border_style="red",
            ))
    _show_usage(app, result)
    if result.query:
        app.pending_input = runnable_query(result)
        shown = False
        if result.valid and result.frames is not None:
            # The agent ran the query to accept it: its result, not a new run.
            app.show_agent_run(app.pending_input, result.frames)
            shown = app.agent_run is not None
        _show_prompt_hint(app, shown)


@command(".ask", "Write a query answering a question, with an LLM", ASK_USAGE)
def cmd_ask(app, arg: str) -> None:
    """Ask the LLM assistant for a query answering the question *arg*."""
    try:
        request = parse_ask(arg)
    except ValueError as exc:
        app.failed = True
        app.console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        return
    if not request.question:
        app.failed = True
        app.console.print(f"[yellow]Usage: {escape(ASK_USAGE)}[/yellow]")
        return
    if not _llm_available(app):
        return
    _run_request(app, request, request.language, request.strategy)


def _make_agent(app, provider, assistant, language, strategy, **options):
    """Return the agent of the session's engine and loaded relations."""
    from neurolang_apps.utils.llm import make_agent

    return make_agent(
        app._nl, provider, assistant, language, strategy,
        engine_name=app.settings.engine_name, loaded=app.loaded_relations,
        ontologies=app.loaded_ontologies,
        ontology_descriptions=app.ontology_descriptions,
        **without_left_out(app), **options,
    )


def without_left_out(app) -> dict:
    """
    Return the guidance and the examples of the assistant on an engine
    leaving out predicates (``left_out_predicates``): the engine's, told
    that they are not available, and without the examples using them.
    """
    from neurolang_apps.utils import engine_registry
    from neurolang_apps.utils.llm.examples import load_examples

    left_out, engine = app.left_out_predicates, app.settings.engine_name
    if not (left_out and engine):
        return {}
    guidance = engine_registry.get_engine_config(engine).get(
        "assistant_guidance", ""
    )
    return {
        "guidance": (
            f"{guidance}\nThese predicates are not available in this "
            f"engine, which leaves them out: {', '.join(sorted(left_out))}."
            "  Never use them: answer with the other predicates."
        ),
        "examples": [
            example for example in load_examples(engine)
            if not any(
                uses_predicates(query, left_out)
                for query in example.queries.values()
            )
        ],
    }


def _rows_text(block) -> str:
    """Return what a result *block* holds, for the model: its rows, if any."""
    frame = block.frame
    if not len(frame):
        return "The query ran and gave no rows."
    shown = frame.head(5)
    return (
        f"The query gave {len(frame)} rows, the first {len(shown)}:\n"
        + shown.to_string(index=False)
    )


def run_outcome(app) -> str:
    """
    Return what the last query that ran gave: its error, or its rows, and
    the notes it gave, such as a predicate that has no facts or rules.
    """
    if app.last_error:
        return f"Error: {app.last_error[:600]}"
    lines = []
    if app.results_query is app.last_query:
        lines = [_rows_text(block) for block in app.results[:3]]
    return "\n".join(lines + app.last_notes)


def _attempt_outcome(result) -> str:
    """Return what was found against the assistant's *result*, if anything."""
    if result.error:
        return result.error
    if result.back_translation and result.verified is False:
        return (
            "The check found that it may not answer the question: "
            f"{result.verification}"
        )
    return ""


def previous_attempt(app):
    """
    Return the :class:`~.llm.agent.Previous` to refine, or None: the last
    query that ran, if one ran since the assistant's last answer (it may
    be the visitor's correction of it), else that answer, even if it
    failed. The question is that of the assistant's last answer.
    """
    from neurolang_apps.utils.llm import Previous

    state = app.assistant
    asked = state.last_run[0] if state.last_run else ""
    ran = app.last_query
    if ran is not None and ran is not state.last_ran:
        return Previous(asked, ran[0], run_outcome(app))
    if state.last_run and state.last_run[1].query:
        result = state.last_run[1]
        return Previous(asked, result.query, _attempt_outcome(result))
    return None


def _run_request(app, request, language, strategy) -> None:
    """
    Run the assistant on the *request* of ``.ask`` or ``.llm`` in the
    *language* and with the *strategy* the command gives; with ``--refine``
    it changes the last query for the question, if there is one.
    """
    previous = previous_attempt(app) if request.refine else None
    if request.refine and previous is None:
        app.failed = True
        app.console.print(
            "[yellow]Nothing to refine: ask a question or run a query "
            "first.[/yellow]"
        )
        return
    _run_assistant(
        app, request.question, language, strategy, request.steps, previous
    )


def _run_assistant(
    app, question: str, language: Optional[str] = None,
    strategy: Optional[str] = None, steps: Optional[int] = None,
    previous=None,
) -> None:
    """
    Write a query answering *question* and put it in the next prompt.

    *language*, *strategy* and *steps* (the most steps of the ReAct
    agent) override those of the session and of the configuration when
    given. With a *previous* attempt (see :func:`previous_attempt`), the agent
    changes its query, and what happened to it, for the question instead of
    starting afresh.
    """
    from neurolang_apps.utils.llm import (
        AgentResult, LLMConfigError, LLMError
    )
    state = app.assistant
    try:
        config = state.config()
        provider = state.provider_config()
        language = _target_language(app, language, config)
        assistant = config.assistant
        steps = steps or state.steps
        if steps:
            assistant = replace(assistant, max_steps=steps)
        client, on_step = state.client, _step_printer(app, language)
        events = app.agent_events
        if events:
            from neurolang_apps.utils.llm import make_client
            from neurolang_apps.utils.llm.trace import TracingClient

            client = TracingClient(
                client or make_client(provider, assistant.timeout), events
            )
            on_step = _also_sending(on_step, events)
        agent = _make_agent(
            app, provider, assistant, language, strategy or state.strategy,
            client=client, on_step=on_step,
        )
        app.err_console.print(
            f"[dim]Asking {provider.name} ({provider.model or provider.api}"
            f", {agent.strategy})...[/dim]"
        )
        if events:
            events({
                "event": "ask", "question": question, "language": language,
                "provider": provider.name,
                "model": provider.model or provider.api,
                "strategy": agent.strategy,
            })
        try:
            result = call_interruptibly(
                lambda: agent.run(question, previous), app._print_stuck_hint
            )
        except LLMError as exc:  # a failure, shared too
            result = AgentResult(language=language, error=str(exc))
        if events:
            events(_done_event(result))
    except KeyboardInterrupt:
        app.failed = True
        app.console.print("[yellow]Interrupted[/yellow]")
        return
    except (LLMConfigError, LLMError) as exc:
        app.failed = True
        app.console.print(f"[red]{escape(str(exc))}[/red]")
        return
    _show_result(app, result)
    state.last_run = (question, result, provider, agent.strategy)
    state.last_ran = app.last_query
    state.last_usage = (result, provider)
    feedback = state.feedback(_say(app))
    answer = feedback and feedback.share(
        question, result, provider, agent.strategy,
        app.settings.engine_name,
    )
    state.last_answer = {
        "id": answer, "query": result.query, "ran": app.last_query,
    }
    if answer:
        app.err_console.print(
            f"[dim]Shared as {answer}: rate it with .rate good|bad|"
            "unsure \\[comment], correct it with .refine.[/dim]"
        )


def _with_agent(app, use):
    """
    Return ``use(agent)``, the agent of the session's assistant answering
    for the last query, or None, after telling why, if it could not: no
    assistant, a failed request, an interruption.
    """
    from neurolang_apps.utils.llm import LLMConfigError, LLMError

    if not _llm_available(app):
        return None
    state = app.assistant
    try:
        config = state.config()
        provider = state.provider_config()
        agent = _make_agent(
            app, provider, config.assistant, "datalog", state.strategy,
            client=state.client,
        )
        with app.console.status("Asking the assistant…"):
            return call_interruptibly(
                lambda: use(agent), app._print_stuck_hint
            )
    except KeyboardInterrupt:
        app.failed = True
        app.console.print("[yellow]Interrupted[/yellow]")
    except (LLMConfigError, LLMError) as exc:
        app.failed = True
        app.console.print(f"[red]{escape(str(exc))}[/red]")
        partial = getattr(exc, "result", None)  # the requests made count
        if partial is not None:
            state.last_usage = (partial, provider)
    return None


def _last_query_or_usage(app, arg: str, usage: str):
    """Return the last query, or None after telling why not: *arg* is not
    empty, or no query has run."""
    if arg.strip():
        app.failed = True
        app.console.print(f"[yellow]Usage: {usage}[/yellow]")
    elif app.last_query is None or app.results_query is not app.last_query:
        app.failed = True
        app.console.print(
            "[yellow]Run a query first"
            + ("." if app.last_query is None else
               " (the last one failed).") + "[/yellow]"
        )
    else:
        return app.last_query[0]
    return None


@command(
    ".explain", "Read the last query in English with the assistant",
    ".explain",
)
def cmd_explain(app, arg: str) -> None:
    """Print the last query that ran, translated into English."""
    program = _last_query_or_usage(app, arg, ".explain")
    if program is None:
        return
    english = _with_agent(app, lambda agent: agent.explain(program))
    if english is not None:
        app.console.print(Text("Reads as: " + english, style="dim italic"))


def _described_text(app, arg: str):
    """Return the query ``.describe`` *arg* is about, or None, after
    telling why not: the text *arg* if it has rules and parses, else the
    last query that ran."""
    from neurolang_apps.utils.llm.comments import split_rules

    text = arg.strip()
    if not text:
        return _last_query_or_usage(app, "", ".describe")
    try:
        app._nl.datalog_parser(text)
    except Exception as exc:  # the text is not a query: no request
        app._report_error(exc, text)
        return None
    if not split_rules(text):
        app.failed = True
        app.console.print("[yellow]Nothing to describe: no rule.[/yellow]")
        return None
    return text


@command(
    ".describe", "Put a query in words with the assistant: what it does, "
    "and a comment line on each rule; by default the last one that ran",
    ".describe [QUERY]",
)
def cmd_describe(app, arg: str) -> None:
    """Show the query *arg*, or else the last one that ran, in words: its
    summary, and its rules under a comment line each, in the prompt."""
    program = _described_text(app, arg)
    if program is None:
        return
    state = app.assistant
    ran = app.last_query and state.last_ran is app.last_query and (
        program.split() == app.last_query[0].split()
    )
    question = state.last_run[0] if ran else ""
    result = _with_agent(
        app, lambda agent: agent.describe(program, question)
    )
    if result is None:
        return
    if app.agent_events:
        app.agent_events(_done_event(result))
    _show_summary(app, result)
    _show_usage(app, result)
    state.last_usage = (result, state.provider_config())
    if result.commented:
        app.pending_input = result.commented
        _show_prompt_hint(app, False)
    else:
        app.console.print(
            "[dim]No comment line could be written for the rules.[/dim]"
        )


def _say(app):
    """Return the function printing a message of the feedback client."""
    return lambda text: app.err_console.print(
        text, style="yellow", markup=False
    )


def _llm_status(app) -> None:
    """Print the configuration of the assistant."""
    state = app.assistant
    config = state.config()
    provider = state.provider_config()
    strategy = state.strategy or config.assistant.strategy
    steps = state.steps or config.assistant.max_steps
    details = provider.base_url or " ".join(provider.command[:1])
    app.console.print(
        f"Provider: [bold]{provider.name}[/bold] — {provider.api} "
        f"{escape(details)}, model {escape(provider.model or '-')}, "
        f"tool calling {provider.tool_calling}, "
        f"effort {provider.effort or 'the model\'s'}\n"
        f"Strategy: {strategy} · steps: {steps} · language: "
        f"{config.assistant.language}\n"
        f"Providers: {', '.join(sorted(config.providers))}\n"
        f"[dim]Configuration: {config.path}[/dim]"
    )


@command(
    ".llm",
    "Write a Datalog query with the ReAct agent (whatever the mode and "
    "strategy), or show or change the LLM settings",
    LLM_USAGE,
)
def cmd_llm(app, arg: str) -> None:
    """
    Ask the ReAct agent for a Datalog query answering the question *arg*,
    or show the assistant's configuration, or change it.

    *arg* changes the settings when its first word is one of
    :data:`LLM_SETTINGS`; any other text is a question.
    """
    if not _llm_available(app):
        return
    action, _, value = arg.strip().partition(" ")
    if action and action not in LLM_SETTINGS:
        try:
            request = parse_ask(arg, LLM_USAGE)
        except ValueError as exc:
            app.failed = True
            app.console.print(f"[yellow]{escape(str(exc))}[/yellow]")
            return
        if request.language or request.strategy or not request.question:
            app.failed = True
            app.console.print(f"[yellow]Usage: {escape(LLM_USAGE)}[/yellow]")
            return
        _run_request(app, request, "datalog", "react")
        return
    from neurolang_apps.utils.llm import LLMConfigError
    value = value.strip()
    state = app.assistant
    try:
        if action == "provider" and value:
            state.config().provider(value)
            state.provider = value
        elif action == "strategy" and value in STRATEGY_FLAGS.values():
            state.strategy = value
        elif action == "steps" and value:
            state.steps = parse_steps(value)
        elif action == "effort" and value:
            before, state.effort = state.effort, \
                None if value == "default" else value
            try:
                state.provider_config()  # checked now, as it will be used
            except LLMConfigError:
                state.effort = before
                raise
        elif action == "reload":
            state.reload()
        elif action:
            app.failed = True
            app.console.print(
                f"[yellow]Usage: {escape(LLM_SETTINGS_USAGE)}, or "
                ".llm QUESTION[/yellow]"
            )
            return
        _llm_status(app)
    except (LLMConfigError, ValueError) as exc:
        app.failed = True
        app.console.print(f"[red]{escape(str(exc))}[/red]")


FEEDBACK_HELP = """[bold cyan]Rating the assistant's answers[/bold cyan]

When sharing is on, each answer of .ask and .llm is posted to a feedback
server, where people rate and correct the answers to improve the
assistant. Turn it on in the LLM configuration (llm.yaml):

  feedback:
    enabled: true
    url: https://feedback.example.org
    user: your name                   (optional)
    grist_doc: DOC_ID                 (or: rows of this Grist document at
                                      url, the API key in GRIST_API_KEY)

or with the environment variable NEUROLANG_LLM_FEEDBACK_URL.

  .rate good|bad|unsure [COMMENT]     rate the last answer (with sharing
                                      off, kept in ratings.jsonl beside
                                      llm.yaml)
  .rate ID good|bad|unsure [COMMENT]  rate the answer ID
  .refine                             put the last answer's query in the
                                      prompt: edit it and run it
  .refine submit [COMMENT]            check the query you last ran and
                                      share it as the correct query
"""
HELP_TOPICS["feedback"] = FEEDBACK_HELP
VERDICTS = {
    "good": "correct", "bad": "incorrect", "unsure": "unsure",
    "correct": "correct", "incorrect": "incorrect",
}
RATE_USAGE = ".rate [ID] good|bad|unsure [COMMENT]"
REFINE_USAGE = ".refine [submit [COMMENT]]"


def _feedback_or_explain(app, explain=True):
    """Return the feedback client, or say how to turn sharing on (unless
    not *explain*)."""
    from neurolang_apps.utils.llm import LLMConfigError
    try:
        feedback = app.assistant.feedback(_say(app))
    except LLMConfigError as exc:
        feedback, message = None, str(exc)
    else:
        message = (
            "Sharing the answers is off: turn it on with feedback in the "
            "LLM configuration or NEUROLANG_LLM_FEEDBACK_URL (.help "
            "feedback)."
        )
    if feedback is None and explain:
        app.failed = True
        app.console.print(message, style="yellow", markup=False)
    return feedback


def _last_answer(app):
    """Return the last answer, or say there is none."""
    answer = app.assistant.last_answer
    if not answer:
        app.failed = True
        app.console.print(
            "No answer to rate: ask a question with .ask or .llm first.",
            style="yellow", markup=False,
        )
    return answer


def _last_answer_id(app):
    """Return the id of the last shared answer, or say there is none."""
    answer = _last_answer(app)
    if answer and not answer["id"]:
        app.failed = True
        app.console.print(
            "The last answer was not shared.", style="yellow", markup=False
        )
    return answer and answer["id"]


def _keep_rating(app, verdict, comment):
    """Append the rating of the last answer to the ratings file, as a
    line of JSON, and say where."""
    from neurolang_apps.utils.llm.config import ratings_path

    answer = _last_answer(app)
    if not answer:
        return
    path = ratings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": answer["id"], "question": app.assistant.last_run[0],
        "query": answer["query"], "verdict": verdict, "comment": comment,
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with path.open("a", encoding="utf-8") as ratings:
        ratings.write(json.dumps(record) + "\n")
    app.console.print(
        f"Thank you: the answer is rated {verdict}, in {path}.",
        markup=False,
    )


def _post_rating(app, feedback, answer_id, verdict, comment, *corrected):
    """Post a rating and say it, or the error."""
    from neurolang_apps.utils.llm.feedback import FeedbackError
    try:
        feedback.rate(answer_id, verdict, comment, *corrected)
    except FeedbackError as exc:
        app.failed = True
        app.console.print(f"[red]{escape(str(exc))}[/red]")
        return
    app.console.print(f"Thank you: answer {answer_id} rated {verdict}.")


@command(".rate", "Rate the last answer of the assistant", RATE_USAGE)
def cmd_rate(app, arg: str) -> None:
    """Rate the last answer, or the answer ID, on the feedback server."""
    if not _llm_available(app):
        return
    words = arg.split(None, 1)
    answer_id = None
    if words and words[0].lower() not in VERDICTS:
        answer_id, words = words[0], words[1:] and words[1].split(None, 1)
    if not words or words[0].lower() not in VERDICTS:
        app.failed = True
        app.console.print(f"[yellow]Usage: {escape(RATE_USAGE)}[/yellow]")
        return
    feedback = _feedback_or_explain(app, explain=answer_id is not None)
    verdict = VERDICTS[words[0].lower()]
    comment = words[1] if len(words) > 1 else ""
    if feedback is None and answer_id is None:
        _keep_rating(app, verdict, comment)
        return
    answer_id = feedback and (answer_id or _last_answer_id(app))
    if answer_id:
        _post_rating(app, feedback, answer_id, verdict, comment)


@command(
    ".refine", "Correct the query of the last answer of the assistant",
    REFINE_USAGE,
)
def cmd_refine(app, arg: str) -> None:
    """
    Put the last answer's query in the prompt or, with ``submit``,
    check the query last run and share it as the correct query.
    """
    if not _llm_available(app):
        return
    action, _, comment = arg.strip().partition(" ")
    if action not in ("", "submit"):
        app.failed = True
        app.console.print(f"[yellow]Usage: {escape(REFINE_USAGE)}[/yellow]")
        return
    if not action:
        answer = _last_answer(app)
        if answer:
            app.pending_input = answer["query"]
            app.console.print(
                "The query is in the prompt: correct it and run it with "
                "Enter" + (
                    ", then share it with .refine submit [comment]."
                    if _feedback_or_explain(app, explain=False) else "."
                ), markup=False,
            )
        return
    feedback = _feedback_or_explain(app)
    answer_id = feedback and _last_answer_id(app)
    if not answer_id:
        return
    answer = app.assistant.last_answer
    if app.last_query is answer["ran"] or (
        app.last_query[0].split() == answer["query"].split()
    ):
        app.failed = True
        app.console.print(
            "Run the corrected query first: .refine puts the answer's "
            "query in the prompt.", style="yellow", markup=False,
        )
        return
    from neurolang_apps.utils.llm.validation import check_query, run_preview
    (program,) = app.last_query
    language = "datalog"
    check = check_query(app._nl, program, language)
    if not check.ok:
        app.failed = True
        app.console.print(
            f"[red]The query fails, it is not shared:[/red] "
            f"{escape(check.message)}"
        )
        return
    preview = run_preview(
        app._nl, program, language,
        app.assistant.config().assistant.preview_rows,
        app.settings.engine_name,
    )
    _post_rating(
        app, feedback, answer_id, "incorrect", comment.strip(), program,
        preview.text,
    )
