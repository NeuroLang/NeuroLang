"""
Interactive terminal REPL for NeuroLang queries.

Started with ``neurolang-query --interactive`` (or ``-i``), it reads
Datalog statements and dot-commands at a prompt and shows the
query results as tables. It needs the optional ``tui`` dependencies
(``pip install "neurolang[tui]"``).

When the standard input is not a terminal, e.g.
``printf 'ans(x) :- study(x)' | neurolang-query -i``, the statements read
from it are run as a batch, split as at the prompt, and the exit status is
1 if one of them failed.

The session is recorded from its start: ``.transcript PATH`` writes it
as Markdown, with the output of each statement and command, and
``.transcript PATH --inputs`` writes the inputs that replay it as such a
batch (``neurolang-query -i < PATH``).

The REPL is organised in modules:

- :mod:`.app`: the REPL loop and query execution,
- :mod:`.commands`: the dot-command registry and the core commands,
- :mod:`.constant_notes`: notes on constants matching no value,
- :mod:`.editing`: completion, highlighting, toolbar and editing modes,
- :mod:`.interrupt`: interruption of long queries with Ctrl+C,
- :mod:`.nifti`: saving results as CSV or NIfTI and viewing images,
- :mod:`.query_graph`: the graph of a query, ``.graph``,
- :mod:`.results`: paged display of query results,
- :mod:`.session`: the session's scope, holding its rules and the
  relations loaded with ``.load``, and the session commands,
- :mod:`.statements`: splitting of the input into statements,
- :mod:`.table_model` and :mod:`.table_view`: the full-screen viewer of
  a result opened with ``.browse``,
- :mod:`.transcript`: the record of the session and ``.transcript``.
"""

from . import nifti  # registers the .save and .view commands
from . import query_graph  # registers .graph
from .app import InteractiveTuiApp, TuiSettings, main

__all__ = [
    "InteractiveTuiApp", "TuiSettings", "main", "nifti", "query_graph"
]
