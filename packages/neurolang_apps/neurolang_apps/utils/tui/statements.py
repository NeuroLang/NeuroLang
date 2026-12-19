"""
Splitting of the REPL input into statements.

A statement is a dot-command, which takes one line, or a Datalog
program, which may span several lines: it ends on the first line
where it is complete (see :func:`is_complete`) or at an empty line. A
``%`` comment line between statements is no statement.
The same rules decide whether Enter runs the input at the prompt and
how a batch read from a pipe is split.
"""

import re
from typing import Iterable, Iterator

from neurolang.frontend.datalog.standard_syntax import strip_comment

DATALOG_CONTINUATIONS = (",", ":-", "←", "&", "|", "∧", "∨")
QUOTES = "'\""
OPENING = "([{"
CLOSING = ")]}"


def bracket_depth(text: str) -> int:
    """Return the number of brackets of *text* left open, outside quotes."""
    depth = 0
    quote = None
    for char in text:
        if quote:
            quote = None if char == quote else quote
        elif char in QUOTES:
            quote = char
        elif char in OPENING:
            depth += 1
        elif char in CLOSING:
            depth -= 1
    return depth


def is_complete(text: str) -> bool:
    """
    Return whether *text* is a complete statement.

    Dot-commands are always complete. A program is incomplete while
    brackets are open, and, its ``%`` comments left out, when it ends
    with ``,``, ``:-`` or a logical connective.
    """
    stripped = text.strip()
    if not stripped or stripped.startswith("."):
        return True
    stripped = "\n".join(
        strip_comment(line) for line in stripped.splitlines()
    ).strip()
    if bracket_depth(stripped) > 0:
        return False
    return not stripped.endswith(DATALOG_CONTINUATIONS)


def is_comment(text: str) -> bool:
    """Return whether *text* is only ``%`` comment lines."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(line.startswith("%") for line in lines)


def split_statements(lines: Iterable[str]) -> Iterator[str]:
    """Yield the statements of *lines*."""
    buffer = []
    for line in lines:
        line = line.rstrip("\r\n")
        if not line.strip() or line.lstrip().startswith("."):
            yield from _ended(buffer, line.strip())
            buffer = []
        elif buffer or not is_comment(line):
            buffer.append(line)
            if is_complete("\n".join(buffer)):
                yield "\n".join(buffer)
                buffer = []
    yield from _ended(buffer, "")


def _ended(buffer: list, command: str) -> Iterator[str]:
    """Yield the statement of the lines of *buffer*, if any, then the
    dot-command *command*, if any."""
    if buffer:
        yield "\n".join(buffer)
    if command:
        yield command


# The commands that take, as their argument, the lines under them too.
MULTILINE_COMMANDS = (".describe",)
# The start of a dot-command: no Datalog line starts so.
DOT_COMMAND = re.compile(r"\.[A-Za-z]")


def split_at_commands(text: str) -> list:
    """
    Return the dot-commands of *text*, a line each, and the programs
    between them, in order.

    A program keeps its lines, blank ones included: it is one submission.
    One of ``%`` comment lines only is left out. A command of
    :data:`MULTILINE_COMMANDS` takes the lines under it as its argument,
    up to the next line that starts with a dot-command (a ``.`` and a
    letter; no Datalog line starts so).
    """
    parts, program = [], []
    lines = text.splitlines()
    end = 0  # the lines before it are taken: an argument goes on to the next command
    for number, line in enumerate(lines):
        if number < end:
            continue
        if not line.lstrip().startswith("."):
            program.append(line)
            continue
        parts += _program_part(program)
        program, command = [], line.strip()
        if command.split()[0].lower() in MULTILINE_COMMANDS:
            end = next((
                n for n in range(number + 1, len(lines))
                if DOT_COMMAND.match(lines[n].lstrip())
            ), len(lines))
            rest = "\n".join(lines[number + 1:end]).strip()
            command = f"{command} \n{rest}" if rest else command
        parts.append(command)
    return parts + _program_part(program)


def _program_part(lines: list) -> list:
    """Return the program of *lines* in a list, or [] if it is empty or
    only comments."""
    program = "\n".join(lines).strip()
    return [program] if program and not is_comment(program) else []
