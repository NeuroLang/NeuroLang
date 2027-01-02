"""
Translation of Lark parse errors into NeuroLang exceptions.

Shared by the Datalog parsers so that they raise the same exception
types, with 1-based line and column numbers.
"""

from contextlib import contextmanager

from lark.exceptions import (
    LarkError,
    UnexpectedCharacters,
    UnexpectedToken,
    VisitError,
)

from nl_expr.exceptions import (
    NeuroLangException,
    NeuroLangWarning,
    UnexpectedCharactersError,
    UnexpectedTokenError,
)


@contextmanager
def lark_errors_as_neurolang(message_prefix=""):
    """
    Re-raise Lark errors raised inside the block as NeuroLang exceptions.

    ``UnexpectedToken`` and ``UnexpectedCharacters`` become
    :class:`UnexpectedTokenError` and :class:`UnexpectedCharactersError`;
    any other ``LarkError`` becomes a :class:`NeuroLangException` whose
    message is *message_prefix* followed by the Lark message, except a
    :class:`NeuroLangException`, or a :class:`NeuroLangWarning` made an
    error, raised by the transformer, which is raised as it is. The
    original Lark error is kept as ``__cause__``.
    """
    # Imported here: it imports the parser, which imports this module
    from ..error_formatting import lark_error_message

    try:
        yield
    except UnexpectedToken as e:
        raise UnexpectedTokenError(
            lark_error_message(e), line=e.line, column=e.column
        ) from e
    except UnexpectedCharacters as e:
        raise UnexpectedCharactersError(
            lark_error_message(e), line=e.line, column=e.column
        ) from e
    except VisitError as e:
        if isinstance(e.orig_exc, (NeuroLangException, NeuroLangWarning)):
            raise e.orig_exc from e
        raise NeuroLangException(f"{message_prefix}{e}") from e
    except LarkError as e:
        raise NeuroLangException(f"{message_prefix}{e}") from e
