"""
Deterministic checks of the queries an LLM writes.

A query is parsed and dry-run on the engine, without running the chase
(:func:`check_query`): the errors, formatted as for the user, are sent
back to the model so that it can correct its query. A query can also be
run to show the model a few rows of its result (:func:`run_preview`).
Both work in a scope of the engine that is discarded afterwards: the
rules of the query never stay in the session.
"""

import contextlib
import ctypes
import io
import os
import pickle
import re
import signal
import subprocess
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from operator import eq
from typing import Optional

from neurolang.frontend.datalog.standard_syntax import query_symbol
from neurolang.frontend.error_formatting import format_error
from nl_core.datalog import Union
from nl_core.datalog.expression_processing import (
    extract_logic_atoms, extract_logic_free_variables,
    is_aggregation_predicate,
    order_conjunction_by_shared_variables,
)
from nl_core.datalog.expressions import (
    AggregationApplication, Fact, Implication,
)
from nl_core.datalog.pretty_printer import DatalogPrettyPrinter
from nl_core.probabilistic.expression_processing import (
    is_builtin, is_probabilistic_predicate_symbol,
)
from nl_core.probabilistic.expressions import (
    PROB, EventStatistic, ProbabilisticPredicate,
)
from nl_expr.expression_walker import (
    PatternWalker, ReplaceSymbolsByConstants, add_match,
)
from nl_expr.exceptions import NeuroLangException
from nl_expr.expressions import (
    Command, Constant, Expression, FunctionApplication, Query, Statement,
    Symbol,
)
from nl_expr.logic import Conjunction, Negation
from nl_expr.logic.unification import most_general_unifier
from nl_expr.logic.expression_processing import (
    ExtractConjunctAtoms, extract_conjuncts,
)
from neurolang_apps.utils.cli import (
    _known_symbol_names,
    left_out_symbol,
    not_available,
    parse_to_look,
    result_to_dataframe,
    warning_note,
)
from .config import AssistantConfig
from neurolang_apps.utils.predicate_catalog import predicate_catalog

LANGUAGE_NAMES = {"datalog": "Datalog"}
CHILD_POLL_SECONDS = 0.25
# How an atom of a derivation holds, and the mark of one not explored.
FACT, BUILTIN, NEGATION = "fact", "builtin", "negation"
AGGREGATE, PROBABILISTIC = "aggregate", "probabilistic"
ENGINE_RULE, UNEXPLORED = "rule of the engine", "…"
_DATALOG_QUERY = re.compile(r"(^|[\s.])ans\s*(\[\s*\w+\s*\]\s*)?\(")
_CALL = re.compile(
    r"(?<![\w.:'\"])([A-Za-z_][A-Za-z0-9_]*(?::[A-Za-z_][A-Za-z0-9_-]*)?)"
    r"\s*\("
)
# String literals and IRIs, whose characters are not syntax.
_OPAQUE = re.compile(
    r"'[^'\n]*'|\"[^\"\n]*\"|<[A-Za-z][A-Za-z0-9+.-]*:[^<>\s]*>"
)


class QueryCheckError(Exception):
    """A query that parses but cannot be run as it is."""


@dataclass
class CheckResult:
    """
    The outcome of checking a query.

    *message* is the formatted error when the query is not *ok*.
    *problems* are its errors one by one, ``{"message", "line",
    "column"}``, the position None when it is not known.
    *notes* tell of its constants that match nothing (see
    :func:`~neurolang_apps.utils.tui.constant_notes.constant_notes`).
    """

    ok: bool
    message: str = ""
    notes: str = ""
    problems: list = field(default_factory=list)


def problem(message: str, exc: Optional[BaseException] = None) -> dict:
    """The *message* as a problem, placed where the error *exc* is."""
    line, column = (getattr(exc, name, None) for name in ("line", "column"))
    if not line or line < 1:
        line = column = None
    return {"message": message, "line": line, "column": column}


def _parse(text: str, language: str):
    """Parse *text* in *language*, returning the parsed program."""
    from neurolang.frontend.datalog.standard_syntax import parser
    parsed = parse_to_look(parser, text)
    if not _DATALOG_QUERY.search(text):
        raise QueryCheckError(
            "The program has no query: add a rule whose head is ans(...)."
        )
    return parsed


def _execute(nl, text: str, language: str, dry_run: bool):
    """Execute *text*, a program or its expression, in a discarded scope,
    its output being captured."""
    with contextlib.redirect_stdout(io.StringIO()):
        with nl.scope:
            return nl.execute_datalog_program(text, dry_run=dry_run)


class QueryTimeout(Exception):
    """Raised in a query that ran longer than its time limit."""


def _with_timeout(function, timeout):
    """
    Return ``function()``, interrupting it after *timeout* seconds.

    It runs in a worker thread in which :class:`QueryTimeout` is raised
    when the time is up; the query stops as soon as it runs Python code
    again. Without *timeout*, or where threads cannot be started, as in
    WebAssembly, *function* runs as it is.
    """
    if not timeout or sys.platform == "emscripten":
        return function()
    outcome = {}
    done = threading.Event()

    def target():
        try:
            outcome["value"] = function()
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            done.set()

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    if not done.wait(timeout):
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(worker.ident), ctypes.py_object(QueryTimeout)
        )
        done.wait()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


_UNDEFINED = re.compile(r"Symbol (\S+) used in rule body has no entry")


def _undefined_predicates(caught, known, text: str, nl=None) -> list:
    """
    Return the notes of the *caught* warnings on undefined predicates,
    those the engine *nl* leaves out being not available.

    Only the predicates written in the query *text* are reported: those
    the engine generates while rewriting it (the magic sets'
    ``magic_p^bf_0``) are defined when it runs.
    """
    written = {word.lower() for word in re.findall(r"[\w:]+", text)}
    notes = []
    for warning in caught:
        message = str(warning.message)
        match = _UNDEFINED.match(message)
        if match and match.group(1).lower() not in written:
            continue
        left_out = left_out_symbol(nl, message)
        note = not_available(left_out) if left_out else warning_note(
            message, known
        )
        if left_out or "has no facts or rules" in note:
            notes.append(note.removeprefix("note: "))
    return list(dict.fromkeys(notes))


def _argument_count(text: str, start: int) -> int:
    """Return the number of arguments of the call opened at *start*."""
    depth, count, empty, quote = 0, 1, True, None
    for char in text[start:]:
        if quote:
            quote = None if char == quote else quote
            empty = False
            continue
        if char in "'\"":
            quote = char
        elif char in "([{":
            depth += 1
            if depth == 1:
                continue
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                return 0 if empty else count
        elif char == "," and depth == 1:
            count += 1
        if not char.isspace():
            empty = False
    return count


def arity_errors(nl, datalog: str) -> list:
    """
    Return the predicates of the Datalog text with a wrong arity.

    Each is described as ``name has N columns (cols), not M``, from the
    predicates the engine *nl* defines with a known arity.
    """
    catalog = predicate_catalog(nl)
    datalog = _OPAQUE.sub(lambda m: "_" * len(m.group(0)), datalog)
    errors = []
    for match in _CALL.finditer(datalog):
        info = catalog.get(match.group(1))
        if info is None or info.kind == "function" or info.arity is None:
            continue
        used = _argument_count(datalog, match.end() - 1)
        if info.probabilistic and info.kind != "probabilistic":
            # a rule defined with PROB is used with its probability as
            # a last column; the engine rejects it without
            expected = info.arity + 1
            usage = f"{info.name}/{expected}"
        else:
            expected, usage = info.arity, info.signature()
        if used != expected:
            errors.append(
                f"{info.name} has {expected} columns, not {used}: "
                f"use it as {usage}"
            )
    return list(dict.fromkeys(errors))


_AGGREGATE = re.compile(r"AGGREGATE\s*\[([^\]]*)\]\s*\(")


def aggregation_errors(text: str) -> list:
    """
    Return the misuses of AGGREGATE in the Datalog program *text*.

    The aggregated relation must be a single atom (a rule of its own
    otherwise), and the variable aggregated must not be a group key.
    """
    masked = _OPAQUE.sub(lambda m: "_" * len(m.group(0)), text)
    errors = []
    for match in _AGGREGATE.finditer(masked):
        groups = {g.strip() for g in match.group(1).split(",") if g.strip()}
        depth, start = 1, match.end()
        for end in range(start, len(masked)):
            depth += {"(": 1, ")": -1}.get(masked[end], 0)
            if depth == 0:
                break
        body, _, function = masked[start:end].rpartition("@")
        atoms = [a for a in re.split(r",(?![^()]*\))", body) if a.strip()]
        if len(atoms) > 1:
            errors.append(
                "AGGREGATE[...](... @ f(x)) takes a single atom: define the "
                "conjunction in a rule of its own, e.g. "
                "item(g, x) :- p(g, y), q(y, x), and aggregate it: "
                "AGGREGATE[g](item(g, x) @ count(x)) = n"
            )
        arguments = function.split("(", 1)[-1]
        aggregated = set(re.findall(r"[A-Za-z_]\w*", arguments))
        if groups & aggregated:
            errors.append(
                f"AGGREGATE groups by {', '.join(sorted(groups & aggregated))}"
                ", the variable it aggregates: group by the other variables "
                "of the atom, e.g. AGGREGATE[g](item(g, x) @ count(x)) = n"
            )
    return list(dict.fromkeys(errors))


def error_message(nl, exc: BaseException, text: str, language: str) -> str:
    """Return the error *exc* of the query *text* formatted as for users."""
    from neurolang_apps.utils.sparql_endpoint import (
        DEFAULTS, EndpointError, EndpointFailure,
    )

    if isinstance(exc, QueryCheckError):
        return str(exc)
    if isinstance(exc, EndpointFailure):  # in words: it says what to do
        return f"{exc} {DEFAULTS['agent_advice'][exc.kind]}"
    if isinstance(exc, EndpointError):
        return str(exc)
    missing = left_out_symbol(nl, str(exc))
    if missing:
        return not_available(missing)
    return format_error(
        exc, text, language=LANGUAGE_NAMES[language],
        known_symbols=_known_symbol_names(nl), color=False,
    ).strip()


def live_reads(nl, text: str) -> str:
    """
    Tell which live relations the query *text* reads, from which host, and
    whether each is asked with a constant (else fetched whole); "" if it
    reads none or does not parse. A relation that a recursive rule reads
    as its transitive closure (asked as a property path, which may be bound
    at one end) is told as the relation, as the symbol table has it.
    """
    from neurolang_apps.utils.sparql_endpoint import (
        DEFAULTS, host_of, live_endpoint_of, union_members,
    )

    try:
        parsed = parse_to_look(nl.datalog_parser, text, nl)
    except NeuroLangException:
        return ""
    table = nl.program_ir.symbol_table
    atoms = {}
    for formula in parsed.formulas:
        if isinstance(formula, (Command, Statement)):
            continue  # a %% documentation or w := 2
        for atom in extract_logic_atoms(
            formula.body if isinstance(formula, Query) else formula.antecedent
        ):
            if isinstance(atom.functor, Symbol):
                atoms.setdefault(atom.functor.name, []).append(atom)
    reads = {}  # the live relations: those a name shared by endpoints unites
    for name, used in atoms.items():
        for member in union_members(table, name) or [name]:
            if live_endpoint_of(table, member):
                live = table[Symbol(member)].value
                asked = any(  # as the relation asks its endpoint (LiveSet)
                    values is not None and live.binds(values)
                    for values in live.bound(used)
                )
                reads[member] = (
                    host_of(live.relation.endpoint),
                    asked and reads.get(member, (None, True))[1],
                )
    if not reads:
        return ""
    return (
        f"It reads the live relation{'s' * (len(reads) > 1)} " + " and ".join(
            f"{name} ({host}, " + (
                "with a constant" if asked else "no constant: fetched whole"
            ) + ")" for name, (host, asked) in reads.items()
        ) + f". {DEFAULTS['agent_advice']['timeout']}"
    )


def check_query(
    nl, text: str, language: str, engine_name: str = "",
    label_predicates=None,
) -> CheckResult:
    """
    Check that the query *text* in *language* can run on the engine *nl*.

    It is parsed, then dry-run: the program is rewritten for the
    engine, which finds the predicates that do not exist or are used
    with the wrong number of arguments, but the chase is not run. The
    constants matching no value of the sorts the engine *engine_name*
    declares, and the entities named by identifier rather than by a label
    of the relations *label_predicates*, are noted.
    """
    text = text.strip()
    if not text:
        message = "The query is empty."
        return CheckResult(False, message, problems=[problem(message)])
    try:
        _parse(text, language)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _execute(nl, text, language, dry_run=True)
    except Exception as exc:
        message = error_message(nl, exc, text, language)
        return CheckResult(
            False, message,
            problems=[problem(message.partition("\n")[0], exc)],
        )
    problems = _undefined_predicates(
        caught, _known_symbol_names(nl), text, nl
    )
    problems += arity_errors(nl, text)
    problems += aggregation_errors(text)
    if problems:
        return CheckResult(
            False, "\n".join(problems), problems=list(map(problem, problems))
        )
    notes = _notes(nl, engine_name, text, label_predicates)
    return CheckResult(True, notes=notes)


# The most cells (rows times columns) of a result kept whole, to show it
# without running its query again: a larger one is run again.
MAX_KEPT_CELLS = 5_000_000


@dataclass
class Preview:
    """
    The rows of a query's result: their number and the first ones.

    *frame* is the first relation of the result, and *frames* all of them,
    ``(title, frame)``, when the result is not larger than
    :data:`MAX_KEPT_CELLS` (None for a boolean, or too large).
    """

    ok: bool
    text: str
    rows: int = 0
    frame: object = None
    frames: object = None


def ranking_column(frame):
    """Return the column the rows of *frame* are ranked by, its last one of
    numbers with decimals (a probability, a lift...), None without one."""
    decimals = [
        column for column in frame.columns
        if getattr(frame[column].dtype, "kind", "") == "f"
    ]
    return decimals[-1] if decimals else None


def _ranked(frame):
    """Return *frame* sorted by its :func:`ranking_column`, highest first."""
    column = ranking_column(frame)
    if column is None:
        return frame
    return frame.sort_values(
        column, ascending=False, kind="stable"
    ).reset_index(drop=True)


def _frames(result) -> list:
    """
    Return ``(name, frame)`` for each relation of a query *result*, its
    rows ranked (:func:`ranking_column`).
    """
    if isinstance(result, dict):
        return [
            (key, _ranked(result_to_dataframe(value)))
            for key, value in result.items()
        ]
    return [("", _ranked(result_to_dataframe(result)))]


class QueryTooLarge(Exception):
    """Raised for a query using more memory than its limit."""


class QueryCrashed(Exception):
    """Raised for a query whose process died of a signal, e.g. SIGSEGV."""


class QueryStopped(Exception):
    """Raised for a query whose process :func:`stop_queries` stopped."""


# The processes running queries (see in_child), and those stopped.
RUNNING = set()
STOPPED = set()
_RUNNING_LOCK = threading.Lock()


def stop_queries() -> int:
    """
    Stop the processes running queries now, as when the call that runs
    them is cancelled: each query raises :class:`QueryStopped`. Return
    how many were stopped.
    """
    with _RUNNING_LOCK:
        running = list(RUNNING)
        STOPPED.update(running)
    for pid in running:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return len(running)


def _memory_mb(pid: int) -> float:
    """
    Return the memory of the process *pid*, in MB: that private to it
    where the system tells (Linux, macOS), as a forked child shares the
    pages of its parent it only reads, else its resident memory.
    """
    try:
        if sys.platform == "darwin":
            # proc_pid_rusage(RUSAGE_INFO_V2): ri_phys_footprint is the
            # 10th 64-bit field, after the 16 bytes of ri_uuid.
            info = (ctypes.c_uint64 * 64)()
            libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
            if libproc.proc_pid_rusage(pid, 2, info) == 0:
                return info[9] / 2 ** 20
        with open(f"/proc/{pid}/smaps_rollup") as smaps:
            return sum(
                int(line.split()[1]) for line in smaps
                if line.startswith(("Private_Clean:", "Private_Dirty:"))
            ) / 1024
    except (OSError, ValueError, AttributeError):
        pass
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return int(out) / 1024 if out else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def in_child(function, timeout, memory_mb):
    """
    Return ``function()``, run in a forked child process.

    The child shares the engine's memory with the parent until it
    writes, so forking is cheap. It is killed when it runs longer than
    *timeout* seconds (QueryTimeout) or uses more than *memory_mb* MB
    (QueryTooLarge), so that a runaway query cannot bring the parent
    down. Without fork, or when the system refuses it (a parent too
    large to copy where the memory is not overcommitted), *function* runs
    in a thread with *timeout* only, which stops it only when it runs
    Python code, not in a long call to pandas or numpy.

    On macOS, numpy's BLAS, Accelerate, crashes a forked child once the
    parent has run it with several threads: the child keeps it to its
    own thread (``BLASSetThreading``, macOS 15 and later). Before macOS
    15, where numpy loaded before ``neurolang_apps`` could keep
    Accelerate to one thread (``VECLIB_MAXIMUM_THREADS``), *function*
    runs in a thread. The setting is the thread's: a thread *function*
    starts in the child would still crash it on a matrix product.
    """
    if sys.platform == "emscripten" or not hasattr(os, "fork"):
        return _with_timeout(function, timeout)
    import neurolang_apps

    blas_threading = None
    if not neurolang_apps.BLAS_FORK_SAFE and _accelerate():
        # Looked up here: a child of a multi-threaded process may hang
        # loading a library.
        blas_threading = _accelerate_threading()
        if blas_threading is None:
            return _with_timeout(function, timeout)
    embeddings = sys.modules.get("neurolang_apps.utils.text_embeddings")
    if embeddings is not None:
        # Load the text encoders here: a child process may not (macOS).
        embeddings.prepare_for_fork()
    read, write = os.pipe()
    try:
        with warnings.catch_warnings():
            # A child deadlocked by a lock of another thread is killed at
            # the timeout like any other stuck query.
            warnings.filterwarnings(
                "ignore", message=".*multi-threaded, use of fork",
                category=DeprecationWarning,
            )
            pid = os.fork()
    except OSError:
        os.close(read)
        os.close(write)
        return _with_timeout(function, timeout)
    if pid == 0:  # the child
        os.close(read)
        if blas_threading is not None:
            blas_threading(_BLAS_THREADING_SINGLE_THREADED)
        try:
            payload = ("value", function())
        except BaseException as exc:
            payload = ("error", exc)
        try:
            data = pickle.dumps(payload)
        except Exception:
            data = pickle.dumps(("error", RuntimeError(repr(payload[1]))))
        with os.fdopen(write, "wb") as stream:
            stream.write(data)
        os._exit(0)
    os.close(write)
    with _RUNNING_LOCK:
        RUNNING.add(pid)
    received = {}
    reader = threading.Thread(
        target=lambda: received.setdefault(
            "data", os.fdopen(read, "rb").read()
        ),
        daemon=True,
    )
    reader.start()
    start, stop = time.monotonic(), None
    while reader.is_alive():
        reader.join(CHILD_POLL_SECONDS)
        if not reader.is_alive():
            break
        if timeout and time.monotonic() - start > timeout:
            stop = QueryTimeout
        elif memory_mb and _memory_mb(pid) > memory_mb:
            stop = QueryTooLarge
        if stop is not None:
            os.kill(pid, signal.SIGKILL)
            reader.join()
            break
    _, status = os.waitpid(pid, 0)
    with _RUNNING_LOCK:
        RUNNING.discard(pid)
        stopped = pid in STOPPED
        STOPPED.discard(pid)
    if stopped:
        raise QueryStopped()
    if stop is not None:
        raise stop()
    if not received.get("data"):
        # Killed by the system (out of memory), or crashed: say which.
        if os.WIFSIGNALED(status) and os.WTERMSIG(status) != signal.SIGKILL:
            raise QueryCrashed(signal.Signals(os.WTERMSIG(status)).name)
        raise QueryTooLarge()
    kind, value = pickle.loads(received["data"])
    if kind == "error":
        raise value
    return value


# BLAS_THREADING_SINGLE_THREADED of Accelerate's vecLib/thread_api.h.
_BLAS_THREADING_SINGLE_THREADED = 1


def _accelerate_threading():
    """
    Return Accelerate's ``BLASSetThreading``, with which the thread
    calling it runs BLAS and LAPACK alone, or None where Accelerate does
    not have it (before macOS 15) or refuses the setting, as tried in
    the calling thread, whose setting is restored.
    """
    try:
        accelerate = ctypes.CDLL(
            "/System/Library/Frameworks/Accelerate.framework/Accelerate"
        )
        function, current = (
            accelerate.BLASSetThreading, accelerate.BLASGetThreading
        )
    except (OSError, AttributeError):
        return None
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_int
    current.restype = ctypes.c_uint
    before = current()
    supported = function(_BLAS_THREADING_SINGLE_THREADED) == 0
    function(before)
    return function if supported else None


def _accelerate() -> bool:
    """Whether numpy's BLAS is Apple's Accelerate, which a forked child
    cannot run after its parent ran it with several threads."""
    numpy = sys.modules.get("numpy")
    try:
        config = numpy.show_config(mode="dicts")
        return config["Build Dependencies"]["blas"]["name"] == "accelerate"
    except Exception:  # an older numpy, or none loaded
        return False


def run_preview(
    nl, text: str, language: str, rows: int = 10, engine_name: str = "",
    timeout: Optional[float] = None, memory_mb: Optional[float] = None,
    max_cells: Optional[int] = None, label_predicates=None,
) -> Preview:
    """
    Run the query *text* and return the first *rows* rows of its result,
    and all of them if they are no more than *max_cells* cells
    (:data:`MAX_KEPT_CELLS` if None).

    The rules it defines are discarded with the scope it runs in. With a
    *timeout* (seconds) or a *memory_mb* limit, the query runs in a child
    process stopped when it exceeds them.
    """
    def preview():
        return _preview(
            nl, text, language, rows, engine_name, max_cells, label_predicates
        )

    if not (timeout or memory_mb):
        return preview()
    try:
        return in_child(preview, timeout, memory_mb)
    except QueryTimeout:
        return Preview(
            False,
            " ".join(filter(None, [
                f"The query ran for more than {timeout:.0f} s and was "
                "stopped: restrict it with constants or joins before "
                "running it again.", live_reads(nl, text),
            ])),
        )
    except QueryTooLarge:
        return Preview(
            False,
            "The query was stopped: it used too much memory, e.g. joining "
            "large relations without a shared variable. Restrict it, e.g. "
            "with the class of its entities, before running it again.",
        )
    except QueryStopped:
        return Preview(
            False, "The query was stopped: the call running it was cancelled."
        )
    except QueryCrashed as exc:
        return Preview(
            False,
            f"The process running the query crashed ({exc}), not because of "
            "the query: it is valid as far as it ran. Give it as the final "
            "answer if it is the right one.",
        )


def _notes(nl, engine_name, text, label_predicates=None) -> str:
    """Return the notes on the constants of the query *text*, one a line."""
    try:
        from neurolang_apps.utils.tui.constant_notes import (
            constant_notes, identifier_notes,
        )
    except ImportError:  # without the tui dependencies
        return ""
    if label_predicates is None:
        label_predicates = AssistantConfig().label_predicates
    try:
        notes = identifier_notes(nl, text, label_predicates)
    except Exception:
        notes = []
    notes = constant_notes(nl, engine_name, text) + notes
    return "\n".join(f"Note: {note}" for note in notes)


def _preview(
    nl, text, language, rows, engine_name, max_cells=None,
    label_predicates=None,
) -> Preview:
    """
    Run the query *text* and return its preview (see run_preview), after
    the notes on its constants.
    """
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _execute(nl, text.strip(), language, dry_run=False)
    except QueryTimeout:  # raised into the thread running it: see run_preview
        raise
    except Exception as exc:
        return Preview(False, error_message(nl, exc, text, language))
    known = _known_symbol_names(nl)
    messages = [
        str(w.message) for w in caught if issubclass(w.category, UserWarning)
    ]
    ran = list(dict.fromkeys(
        not_available(left_out)
        if (left_out := left_out_symbol(nl, m)) else warning_note(m, known)
        for m in messages
    ))
    if result is None:
        return Preview(True, "\n".join(["(no result)", *ran]))
    if isinstance(result, bool):
        return Preview(
            True, "\n".join(["true" if result else "false", *ran]),
            int(result),
        )
    parts, total, first = [], 0, None
    frames = _frames(result)
    for key, frame in frames:
        total += len(frame)
        first = frame if first is None else first
        title = f"{key}: " if key else ""
        if frame.empty:
            parts.append(f"{title}0 rows")
        else:
            parts.append(
                f"{title}{len(frame)} rows; columns "
                f"{', '.join(map(str, frame.columns))}\n"
                + frame.head(rows).to_string(index=False)
            )
    if max_cells is None:
        max_cells = MAX_KEPT_CELLS
    kept = frames if sum(f.size for _, f in frames) <= max_cells else None
    notes = _notes(nl, engine_name, text, label_predicates)
    shown = "\n".join(filter(None, [notes, *ran, *parts]))
    return Preview(True, shown, total, first, kept)


def _rows(result) -> int:
    """The number of rows of the result of a query."""
    return int(result) if isinstance(result, bool) else len(result)


def _first_row(result):
    """The first row of a query *result* as a tuple of Python values, ``()``
    for a true boolean, None if there is none."""
    if isinstance(result, bool):
        return () if result else None
    for _, frame in _frames(result):
        if len(frame):
            return next(frame.itertuples(index=False, name=None))


def _has_row(result, row):
    """Whether *row*, a list of values, is a row of a query *result*."""
    if isinstance(result, bool):
        return result and not row
    return any(
        row == list(values) for _, frame in _frames(result)
        for values in frame.itertuples(index=False, name=None)
    )


def _probe(others, body, variables=None):
    """The program of the expressions *others* and the query
    ``ans(variables) :- body``, the named variables of the body if None."""
    if variables is None:
        variables = [
            v for v in extract_logic_free_variables(body) if not v.is_fresh
        ]
    return Union((*others, Query(query_symbol()(*variables), body)))


def _numbered(formulas):
    """The ``(number, formula)`` of the *formulas* of a program, its rules
    being numbered as :func:`inspect_query` does: the rule of an
    aggregation's own predicate is not the user's, so it has the number of
    the next rule."""
    number = 0
    for formula in formulas:
        if not isinstance(formula, (Implication, Query)):
            continue  # w := 2 or a %% documentation
        helper = (
            isinstance(formula, Implication)
            and formula.consequent.functor.is_fresh
        )
        number += not helper
        yield number + helper, formula


class _Probes:
    """The queries a call runs, each in a child process: at most *probes*
    of them, within *budget* seconds in all; the first that fails or is
    stopped ends them, and ``stopped`` says why."""

    def __init__(self, nl, language, timeout, memory_mb, probes, budget):
        self.nl, self.language = nl, language
        self.timeout, self.memory_mb = timeout, memory_mb
        self.left, self.stopped = probes, ""
        self.deadline = time.monotonic() + budget

    def remaining(self, timeout):
        """The *timeout*, or the time left in the budget if less."""
        left = self.deadline - time.monotonic()
        return min(timeout, left) if timeout else left

    def __call__(self, program, read):
        """``read(result)`` of the *program*, None if it was not run."""
        if not self.stopped and (
            self.left <= 0 or self.remaining(None) <= 0
        ):
            self.stopped = (
                "the probes ran out" if self.left <= 0
                else "the time ran out"
            )
        if self.stopped:
            return None
        self.left -= 1
        try:
            return in_child(
                lambda: read(_execute(
                    self.nl, program, self.language, False
                )),
                self.remaining(self.timeout), self.memory_mb,
            )
        except Exception as exc:
            self.stopped = (
                str(exc).splitlines() or [type(exc).__name__]
            )[0]
            return None


class _RuleCounts(PatternWalker):
    """
    Walk a program to count the rows each of its rules gives, with *run*
    (a :class:`_Probes`), and to find where a rule giving none runs empty:
    ``lines`` and ``rules`` (see :func:`inspect_query`). *others* are the
    expressions of the program that are not queries, which each probe
    needs; *builtins* are those of the engine.
    """

    def __init__(self, others, run, builtins):
        self.others, self.run, self.builtins = others, run, builtins
        self.lines, self.rules = [], []
        self.printer = DatalogPrettyPrinter()

    @add_match(Union)
    def program(self, union):
        for self.number, formula in _numbered(union.formulas):
            self.walk(formula)

    @add_match(
        Implication(FunctionApplication(Symbol, ...), Expression),
        lambda rule: rule.consequent.functor.is_fresh,
    )
    def helper(self, rule):
        """The rule of an aggregation's own predicate is not the user's."""

    @add_match(Fact)
    def fact(self, fact):
        self.rules.append(dict(
            rule=self.number, head=self.printer.walk(fact.consequent),
            rows=None, empty_at=None, prefix_rows=None, shared=[],
        ))
        self.lines.append(f"rule {self.number}: not analysed")

    @add_match(Implication)
    def implication(self, rule):
        head = rule.consequent
        self.count(head, rule.antecedent, _probe(
            self.others, rule.antecedent,
            [a for a in head.args if isinstance(a, Symbol)],
        ))

    @add_match(Query)
    def query(self, query):
        self.count(query.head, query.body, Union((*self.others, query)))

    def count(self, head, body, program):
        """Count the rows of the rule *head* :- *body*, run as *program*,
        and where it empties if it gives none: its atoms, ordered so that
        each shares variables with the earlier ones, are cut at the first
        ``A_k`` such that the join of ``A_1 .. A_k`` has no row."""
        rule = dict(
            rule=self.number, head=self.printer.walk(head),
            rows=self.run(program, _rows), empty_at=None, prefix_rows=None,
            shared=[],
        )
        self.rules.append(rule)
        line = f"rule {rule['rule']} {rule['head']}: " + (
            f"not counted ({self.run.stopped})" if rule["rows"] is None
            else f"{rule['rows']:,} rows"
        )
        if rule["rows"] == 0:
            atoms = order_conjunction_by_shared_variables(tuple(
                a for a in ExtractConjunctAtoms().walk(body)
                if not is_builtin(a, self.builtins)
                and not a.functor.is_fresh
                and all(isinstance(x, (Symbol, Constant)) for x in a.args)
            ))
            previous = None
            for k, atom in enumerate(atoms):
                rows = self.run(
                    _probe(self.others, Conjunction(atoms[:k + 1])), _rows
                )
                if rows is None:
                    break
                if rows:
                    previous = rows
                    continue
                before = Conjunction(atoms[:k])
                rule.update(
                    empty_at=self.printer.walk(atom), prefix_rows=previous,
                    shared=[] if not k else sorted(
                        v.name for v in extract_logic_free_variables(atom)
                        & extract_logic_free_variables(before)
                    ),
                )
                line += f" — empty at {rule['empty_at']}"
                if previous is not None:
                    line += (
                        f" (after {previous:,} rows of "
                        f"{self.printer.walk(before)}; shares "
                        f"{', '.join(rule['shared']) or 'no variable'})"
                    )
                break
            if not rule["empty_at"]:
                line += (
                    f" — not cut ({self.run.stopped})" if self.run.stopped
                    else " — no atom empties it, so a comparison, negation "
                    "or aggregation does"
                )
        self.lines.append(line)


def inspect_query(
    nl, text: str, language: str, timeout: Optional[float],
    memory_mb: Optional[float], probes: int, budget: float,
):
    """
    Return the rows each rule of the query *text* gives, and where a rule
    giving none first runs empty: ``(text, rules)``, a line and a dict
    ``{"rule", "head", "rows", "empty_at", "prefix_rows", "shared"}`` for
    each rule.

    A rule is cut at its atoms, ordered so that each shares variables
    with the earlier ones: it empties at the first atom ``A_k`` such that
    the join of ``A_1 .. A_k`` has no row. Comparisons, negations and
    functions are not cut at. Each count is a query run for at most
    *timeout* seconds in a child process, at most *probes* in all and
    within *budget* seconds: the first that fails or is stopped ends them.
    """
    program = parse_to_look(nl.datalog_parser, text, nl)
    counts = _RuleCounts(
        tuple(f for f in program.formulas if not isinstance(f, Query)),
        _Probes(nl, language, timeout, memory_mb, probes, budget),
        nl.program_ir.builtins(),
    )
    counts.walk(program)
    return "\n".join(counts.lines), counts.rules


class _Derivation(PatternWalker):
    """
    Walk the atoms of a row's derivation, each to ``(lines, explored)``
    (see :func:`explain_row`). ``level`` is the number of rules above the
    atom walked and ``path`` the atoms those rules derive; *formulas* are
    the expressions of the text, whose rules are numbered as in
    :func:`inspect_query`; *run* is a :class:`_Probes`.
    """

    def __init__(self, nl, formulas, run, depth, indent):
        self.program = nl.program_ir
        self.run, self.depth, self.indent = run, depth, indent
        self.defined = tuple(f for f in formulas if not isinstance(f, Query))
        self.printer = DatalogPrettyPrinter()
        self.level, self.path = 0, frozenset()
        self.rules = [
            (
                f"rule {number}",
                Implication(f.head, f.body) if isinstance(f, Query) else f,
            ) for number, f in _numbered(formulas)
        ]

    @add_match(Negation)
    def negation(self, negation):
        return self.line(f"no {self.printer.walk(negation.formula)}", NEGATION)

    @add_match(FunctionApplication)
    def atom(self, atom):
        if is_builtin(atom, self.program.builtins()):
            return self.line(self.printer.walk(atom), BUILTIN)
        if is_probabilistic_predicate_symbol(atom.functor, self.program):
            return self.line(self.printer.walk(atom), note=PROBABILISTIC)
        return self.derive(atom) or (
            self.line(self.printer.walk(atom), FACT)
            if atom.functor in self.program.extensional_database()
            else self.line(
                self.printer.walk(atom), note="no rule or relation gives it"
            )
        )

    @add_match(Expression)
    def other(self, formula):
        return self.line(
            self.printer.walk(formula), note="a formula not expanded"
        )

    def line(self, said, how="", note="", children=()):
        """The lines of an atom *said* to hold *how*, or unexplored for
        the *note*, its *children* below it, and whether it is explored."""
        lines = [
            f"{' ' * (self.indent * self.level)}{said}  "
            + (f"{UNEXPLORED} ({note})" if note else how)
        ]
        for child_lines, _ in children:
            lines += child_lines
        return lines, not note

    def rules_of(self, symbol):
        """The ``(label, rule)`` of the text and of the engine's session
        that define *symbol*."""
        session = self.program.intensional_database()
        return [
            (label, rule) for label, rule in self.rules
            if rule.consequent.functor == symbol
        ] + [
            (ENGINE_RULE, rule)
            for rule in (session[symbol].formulas if symbol in session else ())
        ]

    def witness(self, body, theta):
        """*theta* extended with the values of the variables of *body*, as
        a first row of its result gives them, None if it has none."""
        grounded = ReplaceSymbolsByConstants(theta).walk(body)
        variables = list(extract_logic_free_variables(grounded))
        values = self.run(
            _probe(self.defined, grounded, variables), _first_row
        )
        if values is not None:
            return {**theta, **dict(zip(variables, map(Constant, values)))}

    def derive(self, atom):
        """The lines of *atom* derived by the first rule that gives it,
        None if no rule does."""
        said, cyclic = self.printer.walk(atom), False
        rules = self.rules_of(atom.functor)
        for label, rule in rules:
            head, body = rule.consequent, rule.antecedent
            if len(head.args) != len(atom.args):
                continue
            # besides aggregations and PROB, told below, an application is a
            # tuple, whose elements the witness must have
            keep, computed = [], ()
            for k, pair in enumerate(zip(head.args, atom.args)):
                if any(isinstance(a, FunctionApplication) for a in pair):
                    computed += (Constant(eq)(*pair),)
                else:
                    keep.append(k)
            unifier = most_general_unifier(
                head.functor(*(head.args[k] for k in keep)),
                atom.functor(*(atom.args[k] for k in keep)),
            )
            if unifier is None:
                continue
            if isinstance(head, ProbabilisticPredicate) or any(
                isinstance(a, FunctionApplication) and a.functor == PROB
                for a in head.args
            ):
                return self.line(said, note=PROBABILISTIC)
            if is_aggregation_predicate(head):
                alone = head.functor.fresh()
                if len(rules) > 1 and self.run(_probe(
                    (*self.defined, Implication(alone(*head.args), body)),
                    alone(*atom.args), (),
                ), bool) is not True:
                    if self.run.stopped:
                        return self.line(said, note=self.run.stopped)
                    continue  # another rule gives the row
                aggregation, value = next(
                    (a, v) for a, v in zip(head.args, atom.args)
                    if isinstance(a, AggregationApplication)
                )
                told = " = ".join(map(self.printer.walk, (aggregation, value)))
                return self.line(
                    told if atom.functor.is_fresh else f"{said}: {told}",
                    AGGREGATE,
                )
            if any(
                isinstance(f, EventStatistic) for f in extract_conjuncts(body)
            ):
                return self.line(said, note=PROBABILISTIC)
            if isinstance(rule, Fact):
                return self.line(said, FACT)
            if self.level >= self.depth:
                return self.line(said, note="depth limit")
            found = self.witness(
                Conjunction(extract_conjuncts(body) + computed), unifier[0]
            )
            if found is None:
                if self.run.stopped:
                    return self.line(said, note=self.run.stopped)
                continue
            conjuncts = [
                c for c in extract_conjuncts(
                    ReplaceSymbolsByConstants(found).walk(body)
                ) if not isinstance(c, Constant)
            ]
            above = self.path | {atom}
            if any(c in above for c in conjuncts):
                cyclic = True
                continue
            outer, self.path = self.path, above
            self.level += 1
            children = [self.walk(c) for c in conjuncts]
            self.level, self.path = self.level - 1, outer
            return self.line(said, label, children=children)
        if cyclic and atom.functor not in self.program.extensional_database():
            return self.line(said, note="only through itself")


def explain_row(
    nl, text: str, language: str, row: list, timeout: Optional[float],
    memory_mb: Optional[float], probes: int, depth: int, budget: float,
    indent: int,
):
    """
    Return the derivation of *row* in the result of the query *text*:
    ``(text, ok)``, the text being lines indented by *indent* spaces a
    level, one per atom, ``atom how`` (a line for an unexplored atom saying
    why), or a message if the row is not in the result of the query, which
    a first probe checks; *ok* is False for such a message and if the root,
    the row's own atom, is unexplored. The values of the row are typed, as
    the columns of ``ans`` are.

    A rule whose head unifies with the atom has its body grounded with the
    walker :class:`ReplaceSymbolsByConstants` and run as a probe whose
    head lists the variables left, the first row being the witness; each
    atom of the body, so grounded, is then a ``fact`` (extensional), derived
    by a rule in turn, a ``builtin`` that holds, a ``negation`` or an
    ``aggregate`` (not expanded). A node deeper than *depth* rules, past
    *probes* probes or *budget* seconds, or probabilistic, is
    ``unexplored``, with why. The rules of the engine's session are
    ``rule of the engine``; those of the text are numbered.
    """
    formulas = parse_to_look(nl.datalog_parser, text, nl).formulas
    head = next(f.head for f in formulas if isinstance(f, Query))
    if len(row) != len(head.args):
        return (
            f"ans has {len(head.args)} columns, the row {len(row)} values.",
            False,
        )
    run = _Probes(nl, language, timeout, memory_mb, probes, budget)
    present = run(Union(formulas), lambda result: _has_row(result, row))
    if not present:
        return (
            "The row is not in the result of the query." if present is False
            else f"The row was not looked up in the result ({run.stopped}).",
            False,
        )
    found = _Derivation(nl, formulas, run, depth, indent).derive(
        head.functor(*map(Constant, row))
    )
    if found is None:
        return "The row is not in the result of the query.", False
    lines, explored = found
    return "\n".join(lines), explored
