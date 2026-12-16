"""
What the REPL page needs to know of the engines, for ``serve_repl``
(``tools/serve_repl``) to write the page's ``bundle.json`` and
``highlight.json``:

- the engines the page offers, those of engines.yaml with a ``label``
  (``neurosynth_iit`` the page's default), with their label,
- the acknowledgements of each engine's data, which
  ``doc/_static/repl/credits.html`` lists, and
- the words the page's code box colours.
"""

import json
from pathlib import Path

ENGINES_YAML = (Path(__file__).resolve().parents[1] / "packages" /
                "neurolang_apps" / "neurolang_apps" / "utils" / "engines" /
                "engines.yaml")


def page_engines() -> dict:
    """The engines the page offers, by name, with their name on the page:
    those of engines.yaml with a ``label``, in its order (an engine that
    extends another after it)."""
    import yaml

    engines = yaml.safe_load(ENGINES_YAML.read_text())["engines"]
    return {name: entry["label"] for name, entry in engines.items()
            if (entry or {}).get("label")}


LABELS = page_engines()
ENGINES = tuple(LABELS)
# The engine the page starts with, when it is offered.
DEFAULT_ENGINE = "neurosynth_iit"
HIGHLIGHT_WORDS = "highlight.json"


def write_highlight_words(output: Path) -> None:
    """Write the words the page highlights in *output*, as the terminal does."""
    from neurolang_apps.utils import query_highlight

    (output / HIGHLIGHT_WORDS).write_text(
        json.dumps(query_highlight.word_sets()) + "\n"
    )


def acknowledgements(engine: str) -> list:
    """The sources of the data of *engine*, and how to acknowledge them,
    which the page's credits (``credits.html``) list."""
    from neurolang_apps.utils import engine_registry

    return engine_registry.get_acknowledgements(engine)
