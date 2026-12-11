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

from neurolang_apps.utils import sparql_endpoint
from neurolang_apps.utils.llm.comments import (
    description, rule_name, split_rules,
)
from neurolang_apps.utils.tui.app import log_written
from neurolang_apps.utils.tui.commands import command
from neurolang_apps.utils.tui.query_graph import last_query_page
from neurolang_apps.utils.tui.session import no_last_query, rerun_last_query

# What the plans printed by ``.ra`` are made of: the title of a block of
# them, between rules.
TITLE = ("── ", " ──")
# The predicate a rule of a plan defines, as the graph names it: without the
# adornment of the magic sets, nor the ``magic_`` of the filter of its rows.
RULE = re.compile(r"^rule (?:magic_)?([^\s(^]+)")
QUERY = re.compile(r"^(.*?): ((?:PREFIX|SELECT) .*)$")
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


def plans_html(text: str) -> str:
    """Return the HTML of the plans ``.ra`` printed as *text*: each block
    folds on its title."""
    parts = []
    for title, lines in plan_blocks(text):
        body = "\n".join(lines).strip()
        if not body:
            parts.append(f"<h3>{html.escape(title)}</h3>")
            continue
        rule = RULE.match(title)
        predicate = (
            f' data-predicate="{html.escape(rule[1])}"' if rule else ""
        )
        parts.append(
            f'<details class="step" open{predicate}><summary><pre>'
            f"{html.escape(title)}</pre></summary>"
            f"<pre>{html.escape(body)}</pre></details>"
        )
    return "".join(parts)


def sparql_html(records: list) -> str:
    """Return the HTML of the SPARQL queries sent, as logged in *records*."""
    items = []
    for record in records:
        sent = QUERY.match(record)
        summary, query = sent.groups() if sent else (record, "")
        body = f"<pre>{html.escape(query)}</pre>" if query else ""
        items.append(
            f"<details><summary>{html.escape(summary)}</summary>{body}"
            "</details>"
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
.step { border: 1px solid var(--edge); border-radius: 6px; margin: .4rem 0;
  padding: .3rem .6rem; }
.step[data-predicate] summary { cursor: pointer; }
.words h2 { font-size: 1rem; margin: 1rem 0 .25rem; }
.words .idea { font-size: 1.05rem; margin: .25rem 0 .5rem;
  color: var(--text); }
.words ol { list-style: none; counter-reset: step; margin: .5rem 0; padding: 0; }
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
    name = rule_name(rule)
    return f' data-predicate="{html.escape(name)}"' if name else ""


def words_html(explanation: str, commented: str) -> str:
    """Return the HTML of the *explanation* and, a step for each rule of the
    *commented* query, its comment in words over the rule as text: a button
    that selects the rule in the graph."""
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


def evaluation_blocks(plans: str, records: list) -> str:
    """Return the HTML of the *plans* printed and the SPARQL queries
    logged in *records*."""
    sections = ['<div class="evaluation">']
    sections.append(
        "<h2>How it was evaluated</h2>"
        + (f"<p>{PLANS_INTRO}</p>{plans_html(plans)}" if plans_html(plans)
           else "<p>No plan was printed.</p>")
    )
    records = sparql_queries(records)
    if records:
        sections.append(
            "<h2>SPARQL queries sent to endpoints</h2><p>The endpoint "
            "answered the steps of the plans that read <code>from "
            f"ENDPOINT (…)</code>.</p>{sparql_html(records)}"
        )
    return "".join(sections) + "</div>"


def evaluation(plans: str, records: list) -> str:
    """Return the HTML of the *plans* printed and the SPARQL queries
    logged in *records*, to follow the graph of the query."""
    return scripted(evaluation_blocks(plans, records))


def plan_output(app) -> Optional[str]:
    """Return the HTML of the plan of the last query of *app*: it runs it
    again, as ``.ra`` does with the rows of each step counted; None if that
    failed, the error is reported."""
    plans, log = io.StringIO(), io.StringIO()
    options = dataclasses.replace(app.settings.ra_options, analyze=True)
    with contextlib.redirect_stdout(plans), log_written(
        sparql_endpoint.LOG,
        logging.DEBUG,
        log,
    ):
        rerun_last_query(app, show_ra=options)
    if app.failed:
        return None
    return evaluation_blocks(plans.getvalue(), log.getvalue().splitlines())


def plan_page(app) -> Optional[str]:
    """Return the page of the plan of the last query of *app*, None if it
    could not be run."""
    blocks = plan_output(app)
    if blocks is None:
        return None
    return last_query_page(app, extra=scripted(blocks))


def explanation_page(
    app, explanation: str, commented: str, plan: bool = True,
    title: str = "The query", bound=None,
) -> str:
    """Return the page that explains the last query of *app*, entitled
    *title*: the *explanation* and the comment of each rule of the
    *commented* query in words, the query as text, its graph, and with
    *plan* the plan of each rule; without it if that failed. *bound*, if
    given, runs the plan: ``bound(function)`` returns ``function()``
    or raises, to limit it."""
    blocks = None
    if plan:
        failed = app.failed
        try:
            blocks = (bound or (lambda function: function()))(
                lambda: plan_output(app)
            )
        except Exception:  # the page stands without its plan
            app.failed = failed
    before = words_html(explanation, commented)
    try:
        return last_query_page(
            app, title, scripted(blocks or ""), before=before
        )
    except Exception:  # without its graph: the words and the plan
        return (
            f"<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(title)}</title></head><body>"
            f"<h1>{html.escape(title)}</h1>"
            f"{scripted(before + (blocks or ''))}</body></html>"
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
