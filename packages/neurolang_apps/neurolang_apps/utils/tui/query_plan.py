"""
How the last query was evaluated, in a page: ``.plan``.

The page is the graph of the query (:mod:`~.query_graph`) followed by the
relational algebra plan of each of its rules, shown as ``.ra`` prints it, in
blocks that fold; and the SPARQL queries its live relations sent to
endpoints, with the rows and time of each, which gave the rows of the steps
of the plans shown as ``from ENDPOINT (…)``. The query is run again to count
the rows, as ``.ra`` does; the REPL in the browser offers it in the page of
the graph.
"""

import contextlib
import dataclasses
import html
import io
import logging
import re
from typing import Optional

from neurolang.frontend.show_ra import CONDITIONAL_PARTS, unadorned_name
from nl_core.datalog import Implication
from neurolang_apps.utils import sparql_endpoint
from neurolang_apps.utils.tui.app import log_written
from neurolang_apps.utils.tui.commands import command
from neurolang_apps.utils.tui.query_graph import last_query_page
from neurolang_apps.utils.tui.session import no_last_query, rerun_last_query

# What the plans printed by ``.ra`` are made of: the title of a block of
# them, between rules.
TITLE = ("── ", " ──")
# The lines ``.ra`` prints before each of the two plans of a conditional query.
LABELS = tuple(f"{part}:" for part in CONDITIONAL_PARTS)
# A query sent, logged by sparql_endpoint: its endpoint, rows or refusal and
# time, then its text.
QUERY = re.compile(
    r"^SPARQL (\S+: (?:\d+ rows|refused) in [\d.]+ s)(?: \(.*?\))?: (.*)$"
)
# What the page tells of the plans, before them.
PLANS_INTRO = (
    "Each box shows how the engine computed one rule; the number is how "
    "many rows each step produced."
)
# The section of the page of an explanation that tells the rules in words.
WORDS_TITLE = "How the query works"
WORDS_INTRO = (
    "Step by step, each rule with how it contributes; click one to find it "
    "in the graph."
)


class PlanChunks:
    """
    The output of ``.ra``, in chunks: one for each rule printed, with the
    predicate its head defines, taken from the rule; the first one has no
    predicate and holds what is printed before any rule.
    """

    def __init__(self):
        self.chunks = [(None, [])]

    def write(self, text):
        """Add *text* to the chunk of the last rule printed."""
        self.chunks[-1][1].append(text)
        return len(text)

    def flush(self):
        """Nothing is buffered."""

    def recording(self, rule):
        """Start a chunk for *rule*, as displayed, named for the predicate
        its head defines, as the graph names it (a rule of the magic sets
        filters the rows of one: no node has its name); none if the head
        is not a name."""
        name = None
        if isinstance(rule, Implication):
            try:
                name = unadorned_name(rule.consequent.functor.name)
            except NotImplementedError:  # an adorned constant
                pass
        self.chunks.append((name, []))

    def blocks(self):
        """Return ``(predicate, title, lines)`` of each block printed: the
        predicate is that of the rule a block starts a chunk for, else
        None."""
        blocks = []
        for predicate, parts in self.chunks:
            for position, (title, lines) in enumerate(
                plan_blocks("".join(parts))
            ):
                # A label printed before a plan is of that plan: it
                # ends the block before.
                before = blocks[-1][2] if blocks else []
                if before and before[-1] in LABELS:
                    title = f"{before.pop()} {title}"
                blocks.append((predicate if position == 0 else None,
                               title, lines))
        return blocks


def plan_blocks(text: str) -> list:
    """
    Split the output of ``.ra`` into ``(title, lines)``: a title between
    ``── `` and `` ──``, which may be on several lines (a rule), and the
    lines under it, up to the next title.
    """
    blocks = []
    lines = iter(text.splitlines())
    for line in lines:
        if line.startswith(TITLE[0]):
            title = [line]
            while not title[-1].endswith(TITLE[1]):
                title.append(next(lines, TITLE[1]))
            blocks.append((
                "\n".join(title)[len(TITLE[0]):-len(TITLE[1])].strip(), [],
            ))
        elif blocks:
            blocks[-1][1].append(line)
    return blocks


def plans_html(blocks: list) -> str:
    """Return the HTML of the plans printed, as the *blocks* of
    :meth:`PlanChunks.blocks`: each folds on its title."""
    parts = []
    for predicate, title, lines in blocks:
        body = "\n".join(lines).strip()
        if not body:
            parts.append(f"<h3>{html.escape(title)}</h3>")
            continue
        named = (
            f' data-predicate="{html.escape(predicate)}"' if predicate else ""
        )
        parts.append(
            f'<details class="step" open{named}><summary><pre>'
            f"{html.escape(title)}</pre></summary>"
            f"<pre>{html.escape(body)}</pre></details>"
        )
    return "".join(parts)


def sparql_html(records: list) -> str:
    """Return the HTML of the SPARQL queries sent, as logged in *records*."""
    items = []
    for record in records:
        summary, query = QUERY.match(record).groups()
        items.append(
            f"<details><summary>{html.escape(summary)}</summary>"
            f"<pre>{html.escape(query)}</pre></details>"
        )
    return "".join(items)


def sparql_queries(lines: list) -> list:
    """Return the *lines* of the log of the endpoints that are SPARQL
    queries sent: not the tracebacks and warnings logged with them."""
    return [line for line in lines if QUERY.match(line)]


_STYLE = """
.evaluation { margin: 1rem 0; }
.evaluation h2 { font-size: 1rem; margin: 1rem 0 .25rem; }
.evaluation h3 { font-size: .8rem; color: var(--muted);
  margin: .75rem 0 .25rem; }
.evaluation summary { cursor: pointer; }
.evaluation pre { margin: 0; white-space: pre-wrap;
  font: 12px/1.5 ui-monospace, Menlo, monospace; }
.evaluation summary pre { display: inline; }
.step[data-predicate] summary { cursor: pointer; }
.step { border: 1px solid var(--edge); border-radius: 6px; margin: .4rem 0;
  padding: .3rem .6rem; }
.words h2 { font-size: 1rem; margin: 1rem 0 .25rem; }
.words .idea { font-size: 1.05rem; margin: .25rem 0 .5rem;
  color: var(--text); }
.words ol { list-style: none; counter-reset: step; margin: .5rem 0;
  padding: 0; }
.words li { counter-increment: step; position: relative; margin: .5rem 0;
  padding-left: 2.2rem; }
.words li::before { content: counter(step); position: absolute; left: 0;
  top: .35rem; width: 1.5rem; height: 1.5rem; border-radius: 50%;
  background: var(--rule-b); color: var(--bg); font: 600 .8rem/1.5rem
  system-ui, sans-serif; text-align: center; }
.words button { display: block; width: 100%; font: inherit; color: inherit;
  background: none; text-align: left; border: 1px solid var(--edge);
  border-radius: 8px; padding: .5rem .75rem; cursor: pointer; }
.words .say { display: block; margin-bottom: .35rem; }
.words .rule { display: block; font: 12px/1.5 ui-monospace, Menlo, monospace;
  white-space: pre-wrap; color: var(--muted); }
.words button.selected { border: 2px solid var(--rule-b);
  padding: calc(.5rem - 1px) calc(.75rem - 1px); }
.step.selected { border: 2px solid var(--rule-b); padding: calc(.3rem - 1px)
  calc(.6rem - 1px); }
"""

# The blocks of the plans are the nodes of the graph: clicking a node marks the
# plans of its rule, and clicking a plan selects the node (see query_graph.py,
# whose page tells the selection, and its code in the REPL's box).
_SCRIPT = """
// The REPL is told where the plan starts, to scroll to it: after two frames and
// their resize observers, when the graph is drawn and the height of this page
// is told (see static/frame_hooks.js).
const tellPlace = () => {
  const top = document.querySelector(".evaluation").getBoundingClientRect().top;
  parent.postMessage({ type: "neurolang-show", top }, "*");
};
if (parent !== window) requestAnimationFrame(
  () => requestAnimationFrame(() => setTimeout(tellPlace)));
for (const block of document.querySelectorAll(".step[data-predicate]")) {
  const node = () => document.querySelector(
    `.node[data-id="${CSS.escape(block.dataset.predicate)}"]`);
  // A click selects the block, open; on a selected one, it folds it as usual.
  block.querySelector("summary").addEventListener("click", (event) => {
    if (!node() || block.classList.contains("selected")) return;
    event.preventDefault();
    select(block.dataset.predicate);
  });
  document.addEventListener("graph-select", (event) => {
    const on = event.detail === block.dataset.predicate;
    block.classList.toggle("selected", on);
    if (on) block.setAttribute("aria-current", "true");
    else block.removeAttribute("aria-current");
    if (on) block.open = true;
  });
}
for (const button of document.querySelectorAll(".words [data-predicate]")) {
  const node = () => document.querySelector(
    `.node[data-id="${CSS.escape(button.dataset.predicate)}"]`);
  button.addEventListener("click", () => {
    if (node()) select(button.dataset.predicate);
  });
  document.addEventListener("graph-select", (event) => {
    const on = event.detail === button.dataset.predicate;
    button.classList.toggle("selected", on);
    if (on) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  });
}
"""


def _predicate(rule: str) -> str:
    """Return the attribute naming the predicate of *rule*, if any."""
    from neurolang_apps.utils.llm.comments import rule_name

    name = rule_name(rule)
    return f' data-predicate="{html.escape(name)}"' if name else ""


def words_html(explanation: str, commented: str) -> str:
    """Return the HTML of the *explanation* and, a step for each rule of the
    *commented* query, its comment in words over the rule as text: a button
    that selects the rule in the graph."""
    # Not at the top: the module of the comments imports this package.
    from neurolang_apps.utils.llm.comments import description, split_rules

    steps = []
    for above, rule in split_rules(commented, comments=True):
        text = " ".join(
            line.lstrip("%").strip() for line in description(above)
        ).strip()
        steps.append(
            f'<li><button type="button"{_predicate(rule)}>'
            + (f'<span class="say">{html.escape(text)}</span>' if text else "")
            + f'<span class="rule">{html.escape(rule)}</span></button></li>'
        )
    if not steps and not explanation:
        return ""
    paragraph = (
        f'<p class="idea">{html.escape(explanation)}</p>' if explanation
        else ""
    )
    return (
        f'<div class="words"><h2>{WORDS_TITLE}</h2>{paragraph}'
        + (f"<p>{WORDS_INTRO}</p><ol>{''.join(steps)}</ol>" if steps else "")
        + "</div>"
    )


def scripted(body: str) -> str:
    """Return the HTML *body* under the page of the graph, with the style
    and the script that link it to the nodes."""
    return f"<style>{_STYLE}</style>{body}<script>{_SCRIPT}</script>"


def evaluation_blocks(plans: PlanChunks, records: list) -> str:
    """Return the HTML of the *plans* printed and the SPARQL queries
    logged in *records*."""
    shown = plans_html(plans.blocks())
    sections = [
        '<div class="evaluation"><h2>How it was evaluated</h2>'
        + (f"<p>{PLANS_INTRO}</p>{shown}" if shown
           else "<p>No plan was printed.</p>")
    ]
    records = sparql_queries(records)
    if records:
        sections.append(
            "<h2>SPARQL queries sent to endpoints</h2><p>The endpoint "
            "answered the steps of the plans that read <code>from "
            "ENDPOINT (…)</code>; each query is shortened to the "
            "<code>log_characters</code> of its endpoint.</p>"
            f"{sparql_html(records)}"
        )
    return "".join(sections) + "</div>"


def plan_output(app) -> Optional[str]:
    """Return the HTML of the plan of the last query of *app*: it runs it
    again, as ``.ra`` does with the rows of each step counted; None if that
    failed, the error is reported."""
    plans, log = PlanChunks(), io.StringIO()
    options = dataclasses.replace(
        app.settings.ra_options, analyze=True, on_rule=plans.recording
    )
    with contextlib.redirect_stdout(plans), log_written(
        sparql_endpoint.LOG,
        logging.DEBUG,
        log,
    ):
        rerun_last_query(app, show_ra=options)
    if app.failed:
        return None
    return evaluation_blocks(plans, log.getvalue().splitlines())


def plan_page(app) -> Optional[str]:
    """Return the page of the plan of the last query of *app*, None if it
    could not be run or there is none."""
    if no_last_query(app):
        return None
    blocks = plan_output(app)
    if blocks is None:
        return None
    return last_query_page(app, extra=scripted(blocks))


def explanation_page(
    app, explanation: str, commented: str, plan: bool = True,
    title: str = "The query", *, bound,
) -> str:
    """Return the page that explains the last query of *app*, entitled
    *title*: the *explanation* and the comment of each rule of the
    *commented* query in words, the query as text, its graph, and with
    *plan* the plan of each rule; without it if that failed. *bound* runs
    the plan: ``bound(function)`` returns ``function()`` or raises, to
    limit it. A query without a graph raises."""
    blocks = None
    if plan:
        failed = app.failed
        try:
            blocks = bound(lambda: plan_output(app))
        except Exception:  # the page stands without its plan
            pass
        finally:  # a plan that failed is not a failure of the user's query
            app.failed = failed
    return last_query_page(
        app, title, scripted(blocks or ""),
        before=words_html(explanation, commented),
    )


@command(
    ".plan", "The plan of the last query: how it was evaluated: the plan of "
    "each rule with the rows of each step, and the SPARQL queries sent to "
    "endpoints, in a page in the browser",
)
def cmd_plan(app, arg: str) -> None:
    """Show the page of the plan of the last query."""
    if no_last_query(app):
        return
    try:
        page = plan_page(app)
    except Exception as exc:
        app._report_error(exc, app.last_query[0])
        return
    if page is not None:
        app.show_graph(page)
