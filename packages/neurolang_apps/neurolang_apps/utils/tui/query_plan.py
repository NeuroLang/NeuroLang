"""
How the last query was evaluated, in a page: ``.plan``.

The page is the graph of the query (:mod:`~.query_graph`) followed by the
relational algebra plan of each of its rules, as ``.ra`` prints it, as a tree
that folds, each step with the rows it produced; and the SPARQL queries its
live relations sent to endpoints, with the rows and time of each, which
gave the rows of the steps of the plans shown as ``from ENDPOINT (…)``. The query is run again
to count the rows, as ``.ra`` does; the REPL in the browser offers it in the
page of the graph.
"""

import contextlib
import dataclasses
import html
import io
import re
from typing import NamedTuple, Optional

from neurolang.frontend.show_ra import ShowRAOptions
from neurolang_apps.utils import sparql_endpoint
from neurolang_apps.utils.tui.app import log_written
from neurolang_apps.utils.tui.commands import command
from neurolang_apps.utils.tui.query_graph import last_query_page
from neurolang_apps.utils.tui.session import rerun_last_query

# What the plans printed by ``.ra`` are made of: the title of a block of
# them, between rules, and the branches of a tree, one level of which is
# as wide as the ``│  `` that continues its branch.
TITLE = ("── ", " ──")
BRANCHES = ("├─ ", "└─ ")
LEVEL = len("│  ")
ROWS = re.compile(r"‹(≤?)([\d,]+) rows?›")
QUERY = re.compile(r"^(.*?): ((?:PREFIX|SELECT) .*)$", re.DOTALL)

class Step(NamedTuple):
    """A step of a plan: its *text* and the *rows* it produced, if known."""

    text: str
    rows: Optional[int]
    children: list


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


def plan_steps(lines: list) -> tuple:
    """
    Return the steps of the plans drawn by *lines* as trees (``├─ ``,
    ``└─ ``) and the other lines, the notes (the solver, ``numerator:``).

    A step is a line with the rows it produced, or a branch; the steps
    below it are its operands.
    """
    roots, notes, path = [], [], []
    for line in lines:
        branch = next((b for b in BRANCHES if b in line), None)
        depth = line.index(branch) // LEVEL + 1 if branch else 0
        text = line[line.index(branch) + len(branch):] if branch else line
        counted = ROWS.search(text)
        if not branch and not counted:
            path.clear()
            if line.strip():
                notes.append(line.strip())
            continue
        step = Step(
            text, int(counted[2].replace(",", "")) if counted else None, []
        )
        del path[depth:]
        (path[-1].children if path else roots).append(step)
        path.append(step)
    return roots, notes


def most_rows(steps: list) -> int:
    """The most rows a step of *steps*, or one below them, produced."""
    return max((
        max(step.rows or 0, most_rows(step.children)) for step in steps
    ), default=0)


def steps_html(steps: list, most: int) -> str:
    """
    Return *steps* as a list that folds at each step with operands: each
    step has a bar, as wide as its rows are of the *most* of the plan.
    """
    items = []
    for step in steps:
        width = 100 * (step.rows or 0) / most if most else 0
        label = (
            f'<code>{html.escape(step.text)}</code><span class="bar" '
            f'style="width: {width:.1f}%"></span>'
        )
        if step.children:
            label = (
                f"<details open><summary>{label}</summary>"
                f"{steps_html(step.children, most)}</details>"
            )
        items.append(f"<li>{label}</li>")
    return f'<ul class="plan">{"".join(items)}</ul>'


def plans_html(text: str) -> str:
    """Return the HTML of the plans ``.ra`` printed as *text*."""
    parts = []
    for title, lines in plan_blocks(text):
        steps, notes = plan_steps(lines)
        if not steps and not notes:
            parts.append(f"<h3>{html.escape(title)}</h3>")
            continue
        parts.append(
            f'<details class="step" open><summary><pre>{html.escape(title)}'
            "</pre></summary>"
            + "".join(f"<p>{html.escape(note)}</p>" for note in notes)
            + steps_html(steps, most_rows(steps))
            + "</details>"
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


_STYLE = """
.evaluation { margin: 1rem 0; }
.evaluation h2 { font-size: 1rem; margin: 1rem 0 .25rem; }
.evaluation h3 { font-size: .8rem; color: var(--muted); margin: .75rem 0 .25rem; }
.evaluation summary { cursor: pointer; }
.evaluation pre { display: inline; margin: 0; white-space: pre-wrap;
  font: 12px/1.5 ui-monospace, Menlo, monospace; }
.step { border: 1px solid var(--edge); border-radius: 6px; margin: .4rem 0;
  padding: .3rem .6rem; }
.step > p { margin: .2rem 0; font-style: italic; }
.plan { display: block; margin: .2rem 0 .2rem 1rem; padding: 0; }
.plan .plan { margin-left: 1.2rem; border-left: 1px solid var(--edge); }
.plan li { margin: .1rem 0; }
.plan code { font: 12px ui-monospace, Menlo, monospace; }
.bar { display: block; height: 3px; margin: 1px 0 2px; max-width: 20rem;
  background: var(--prob-b); border-radius: 2px; }
"""

def evaluation(plans: str, records: list) -> str:
    """Return the HTML of the *plans* printed and the SPARQL queries
    logged in *records*, to follow the graph of the query."""
    sections = [f"<style>{_STYLE}</style>", '<div class="evaluation">']
    sections.append(
        "<h2>How it was evaluated</h2>"
        + (plans_html(plans) or "<p>No plan was printed.</p>")
    )
    if records:
        sections.append(
            "<h2>SPARQL queries sent to endpoints</h2><p>The endpoint "
            "answered the steps of the plans that read <code>from "
            f"ENDPOINT (…)</code>.</p>{sparql_html(records)}"
        )
    return "".join(sections) + "</div>"


def plan_page(app) -> str:
    """Return the page of the plan of the last query of *app*: it runs it
    again, as ``.ra`` does with the rows of each step counted."""
    plans, log = io.StringIO(), io.StringIO()
    options = dataclasses.replace(app.settings.ra_options, analyze=True)
    with contextlib.redirect_stdout(plans), log_written(
        sparql_endpoint.LOG,
        sparql_endpoint.log_level_of(sparql_endpoint.DEFAULTS["log_level"]),
        log,
    ):
        rerun_last_query(app, show_ra=options)
    return last_query_page(
        app, extra=evaluation(plans.getvalue(), log.getvalue().splitlines())
    )


@command(
    ".plan", "The plan of the last query: how it was evaluated: the plan of each "
    "rule with the rows of each step, and the SPARQL queries sent to "
    "endpoints, in a page in the browser",
)
def cmd_plan(app, arg: str) -> None:
    """Show the page of the plan of the last query."""
    if app.last_query is None:
        app.console.print("[yellow]No query has been run yet.[/yellow]")
        return
    app.show_graph(plan_page(app))
