"""
Links that open the REPL in the browser with a query in its box.

A link's fragment is made as ``encodeShare`` of
``doc/_static/repl/share.js`` makes it, which the page reads on load; the
page runs nothing until Run. No dependency, so that the tests of the
packages check it against the page.
"""

import base64
from urllib.parse import urlencode


def share_fragment(code: str) -> str:
    """Return the fragment of a link with *code* in the REPL's box."""
    query = base64.urlsafe_b64encode(code.encode()).decode().rstrip("=")
    return urlencode({"q": query})


def repl_link(code: str, engine: str, page: str) -> str:
    """
    Return the link, to the REPL's *page* (its URL), to run *code* on
    *engine*, named even when it is the page's default, which may change.
    """
    return f"{page}?{urlencode({'engine': engine})}#{share_fragment(code)}"
