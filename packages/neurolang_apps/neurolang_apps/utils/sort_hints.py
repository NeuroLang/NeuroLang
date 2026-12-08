"""
Notes on the entities of several columns, for the errors on them.

An engine declares the sorts of its predicates' arguments (see
:func:`~neurolang_apps.utils.engine_registry.get_signatures`). A voxel spans
three columns, ``i, j, k``, so ``reports``, relating a study and a voxel,
takes the study and the three columns of the voxel. When a query fails
on the number of columns of such a predicate, :func:`sort_notes` tells
how to write it.
"""

import difflib
import re

from nl_expr.exceptions import SymbolNotFoundError

from . import engine_registry

_ARITY_MESSAGES = (
    "same arity", "wrong number of arguments",
)
_NOT_FOUND = re.compile(r"Symbol not found\s+(\w+)")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def sort_notes(exc, program: str, engine_name: str) -> list:
    """
    Return the notes on the predicates of several columns *exc* concerns.

    *exc* concerns the predicate it names (as the frontend's arity
    error, through its ``predicate`` attribute), the declared predicate
    closest to an unknown symbol, or, for an error on the number of
    columns, the predicates of *program*. Only the predicates of the
    engine *engine_name* with an argument of several columns get a note.
    """
    try:
        signatures = engine_registry.get_signatures(engine_name)
    except ValueError:
        return []
    names = [
        name for name in dict.fromkeys(_concerned(exc, program, signatures))
        if any(len(arg.columns) > 1 for arg in signatures.get(name, ()))
    ]
    return [_note(name, signatures) for name in names]


def _concerned(exc, program: str, signatures: dict) -> list:
    """Return the names of the predicates *exc* is about, if known."""
    predicate = getattr(exc, "predicate", None)
    if predicate is not None:
        return [getattr(predicate, "name", predicate)]
    if isinstance(exc, SymbolNotFoundError):
        return _closest_declared(str(exc), signatures)
    if any(message in str(exc) for message in _ARITY_MESSAGES):
        words = (word.lower() for word in _WORD.findall(program))
        return [word for word in words if word in signatures]
    return []


def _closest_declared(message: str, signatures: dict) -> list:
    """Return the declared predicate closest to the unknown one, if any."""
    match = _NOT_FOUND.search(message)
    if match is None:
        return []
    name = match.group(1).lower()
    return difflib.get_close_matches(name, signatures, n=1, cutoff=0.8)


def _entity(argument) -> str:
    """Return ``sort(col, ...)``, or the sort of a column named after it."""
    if argument.columns == (argument.sort,):
        return argument.sort
    return f"{argument.sort}({', '.join(argument.columns)})"


def _note(name: str, signatures: dict) -> str:
    """Return the note on the predicate *name* of several columns."""
    arguments = signatures[name]
    if len(arguments) == 1:
        argument = arguments[0]
        text = (
            f"{name} is {_entity(argument)}, a {len(argument.columns)}"
            f"-column entity"
        )
    else:
        entities = [_entity(argument) for argument in arguments]
        text = f"{name} relates {' to '.join(entities)}"
    example = f"{name}({', '.join(c for a in arguments for c in a.columns)})"
    return f"note: {text}: write {example}"

