"""
Queries to run in the REPL, on the pages of the documentation.

``.. nl-repl::`` shows a query, or several statements and dot-commands, as
they are typed in ``neurolang-query -i`` or in the REPL in the browser, and
links it to the REPL in the browser with the query in its box (a share link
of ``doc/_static/repl/share.js``, made by :mod:`repl_links`: the page
runs nothing until Run)::

    .. nl-repl::

       ans(s) :- mentions(s, "pain")

Options: ``:engine: NAME`` for another engine than neurosynth; ``:norun:`` for a block that needs the statements of
earlier blocks, which has no link.

The Datalog is coloured as the REPL colours it, by the ``neurolang`` lexer
(``neurolang_lexer.py``).
"""

from docutils import nodes
from docutils.parsers.rst import Directive, directives

from repl_links import repl_link

DEFAULT_ENGINE = "neurosynth"
RUN_TEXT = "Run in the browser REPL"


class NeuroLangRepl(Directive):

    """A query of the REPL, with a link running it in the browser."""

    has_content = True
    option_spec = {
        "engine": directives.unchanged,
        "norun": directives.flag,
    }

    def run(self):
        code = "\n".join(self.content)
        block = nodes.literal_block(code, code)
        block["language"] = "neurolang"
        container = nodes.container(classes=["nl-repl"])
        container += block
        if "norun" not in self.options:
            page = self.state.document.settings.env.config.repl_page
            if not page:
                raise self.error(
                    "nl-repl needs repl_page, the URL of the REPL's page, "
                    "in conf.py"
                )
            link = repl_link(
                code, self.options.get("engine", DEFAULT_ENGINE), page,
            )
            paragraph = nodes.paragraph(classes=["nl-repl-run"])
            paragraph += nodes.reference(RUN_TEXT, RUN_TEXT, refuri=link)
            container += paragraph
        return [container]


def setup(app):
    app.add_config_value("repl_page", "", "html")  # the page's URL
    app.add_directive("nl-repl", NeuroLangRepl)
    return {"parallel_read_safe": True}
