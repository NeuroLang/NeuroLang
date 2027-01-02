"""
Description of an engine for the LLM: schema linking and values.

The model is told the predicates of the engine, with their columns, the
description the engine's configuration gives them and their size
(:func:`schema_summary`). The ReAct agent can then look at the rows of a
predicate (:func:`sample_rows`) and look for the constants matching a
word of the question (:func:`search_values`), so that ``'pain'`` is
written as the engine stores it.
"""

import difflib
import re
from collections import Counter
from numbers import Number
from typing import Optional

import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

from nl_expr.exceptions import UnboundVariablesError
from nl_expr.expressions import Constant, Symbol
from nl_core.datalog.wrapped_collections import OnDemandRelationalAlgebraSet
from neurolang.frontend.query_resolution_expressions import Expression
from neurolang_apps.utils import engine_registry
from neurolang_apps.utils.cli import not_available, result_to_dataframe
from neurolang_apps.utils.predicate_catalog import (
    predicate_catalog,
    program_documentation,
)

from .config import DEFAULTS
from .examples import load_examples

# Kinds of the predicates searched by search_values when none is given.
SEARCHED_KINDS = frozenset({"stored", "loaded", "probabilistic"})
MAX_FACTS_PER_COLUMN = 50
# The rows of stored relations, kept across the questions on an engine:
# id of the relation -> (relation, frame); the relation is kept so that
# its id is not reused while cached.
_STORED_FRAMES = {}
MAX_CACHED_FRAMES = 512
# Order in which the kinds of predicates are listed.
KIND_ORDER = ("stored", "rule", "probabilistic", "loaded", "live")
RULE_KINDS = frozenset({"derived", "session"})
MAX_VALUES_SCANNED = 200_000
# A column with at most this many values lists them all when none matches.
MAX_VALUES_LISTED = 200


def declared_predicates(engine_name: str) -> dict:
    """
    Return the predicates the configuration of *engine_name* declares.

    An engine that is not in the registry declares none.
    """
    if engine_name not in engine_registry.list_engine_names():
        return {}
    return engine_registry.get_predicates(engine_name)


def _declared_columns(declared: dict) -> dict:
    """Return the declared columns of the predicates, by name."""
    return {
        name: list(info["columns"])
        for name, info in declared.items() if info.get("columns")
    }


def _description(info: dict) -> str:
    """Return the one-line description of a declared predicate."""
    return " ".join(str(info.get("description", "")).split())


def _sorted_columns(info) -> Optional[tuple]:
    """
    Return the columns of *info*, each of one column of a sort followed
    by it, ``x: streamline``, unless named after it.
    """
    sorts = {}
    for argument in info.arguments or ():
        if len(argument.columns) == 1 and argument.columns[0] != argument.sort:
            sorts[argument.columns[0]] = argument.sort
    if not info.columns or not sorts:
        return info.columns
    return tuple(
        f"{column}: {sorts[column]}" if column in sorts else column
        for column in info.columns
    )


class EngineContext:
    """
    The predicates of an engine, as the LLM is told about them.

    *engine_name* is the engine of the registry whose configuration
    gives the descriptions and columns of the predicates, and *loaded*
    the columns of the relations loaded in the REPL with ``.load``, and
    *ontologies* the predicates of the ontologies loaded with
    ``.ontology``, by source, and *ontology_descriptions* the text that
    describes them to the assistant (``--description``), by source.
    """

    def __init__(self, nl, engine_name: str = "", loaded=None,
                 ontologies=None, ontology_descriptions=None):
        self.nl = nl
        self.engine_name = engine_name
        self.loaded = {} if loaded is None else loaded
        self.ontologies = {} if ontologies is None else ontologies
        self.ontology_descriptions = (
            {} if ontology_descriptions is None else ontology_descriptions
        )
        self.declared = declared_predicates(engine_name)
        self._frames = {}
        self.signatures = (
            engine_registry.get_signatures(engine_name)
            if self.declared else {}
        )
        self.sorts = (
            engine_registry.get_sorts(engine_name)
            if engine_name in engine_registry.list_engine_names() else {}
        )

    def _ontology_description(self, source: str) -> str:
        """Return the description of the ontology *source*, cut at the
        length of defaults.yaml, after a dash, or ""."""
        text = self.ontology_descriptions.get(source, "")
        return " \u2014 " + text[:DEFAULTS["ontology"]["description_chars"]] \
            if text else ""

    def catalog(self) -> dict:
        """
        Return the predicates of the engine, by name.

        The rules are of kind ``rule``, whether the engine or the
        session defines them, and the columns the configuration declares
        replace the names of the variables of their head, unless the
        ``%%`` documentation of the predicate in the program names its
        arguments: the documentation of a predicate wins over its
        declaration.
        """
        catalog = predicate_catalog(
            self.nl, _declared_columns(self.declared), self.loaded,
            self.signatures,
        )
        documented = {
            name for name, documentation in program_documentation(
                self.nl.program_ir
            ).items() if documentation.arguments
        }
        for name, info in catalog.items():
            if info.kind in RULE_KINDS:
                info = info._replace(kind="rule")
            columns = self.declared.get(name, {}).get("columns")
            if name in documented:
                columns = None
            if columns and (info.arity is None or info.arity == len(columns)):
                info = info._replace(
                    columns=tuple(columns), arity=len(columns)
                )
            catalog[name] = info
        return catalog

    def columns(self, name: str) -> Optional[list]:
        """Return the column names of the predicate *name*, if known."""
        info = self.catalog().get(name)
        if info is None:
            return None
        if info.columns:
            return list(info.columns)
        if info.arity is not None:
            return [f"c{i}" for i in range(info.arity)]
        return None

    def predicate_line(self, info, size=None, whole=False) -> str:
        """
        Return the line describing the predicate *info*.

        Columns whose names are unknown are named ``c0``, ``c1``…, as in
        the rows of the predicate; a column holding an entity of a sort,
        if not named after it, is followed by it: ``x: streamline``. The
        description is the ``%%`` documentation of the predicate in the
        program, its first paragraph unless *whole*, or else the one the
        configuration declares.
        """
        if info.columns is None and info.arity and info.kind != "function":
            info = info._replace(
                columns=tuple(f"c{i}" for i in range(info.arity))
            )
        line = info._replace(
            arguments=None, columns=_sorted_columns(info)
        ).signature()
        documented = info.description if whole else (
            info.description.split("\n\n")[0]
        )
        description = " ".join(documented.split()) or _description(
            self.declared.get(info.name, {})
        )
        if description:
            line += f" — {description}"
        notes = [info.kind]
        if size is not None:
            notes.append(f"{size} rows")
        return f"{line} [{', '.join(notes)}]"

    def _size(self, name: str):
        """Return the number of rows of the stored relation *name*."""
        relation = self._stored_relation(name)
        if relation is None:
            return None
        try:
            return len(relation)
        except Exception:
            return None

    def schema_summary(self) -> str:
        """
        Return the description of the engine's predicates for the LLM.

        The relations and rules come first, one per line, by kind, then
        the sorts of their arguments the engine describes; the
        functions, usable in comparisons and arithmetic, are listed on
        the last line.
        """
        catalog = self.catalog()
        lines = []
        for kind in KIND_ORDER:
            for name in sorted(catalog, key=str.lower):
                info = catalog[name]
                if info.kind == kind and not _is_iri(name):
                    lines.append(
                        "- " + self.predicate_line(info, self._size(name))
                    )
        lines += [
            f"- ontology {source} (loaded by the engine)"
            for source in engine_registry.engine_ontology_sources(
                self.engine_name
            )
        ] + [
            f"- ontology {source} (loaded in the session): "
            f"{len(predicates)} predicates"
            + self._ontology_description(source)
            for source, predicates in self.ontologies.items()
        ]
        namespaces = Counter(
            re.sub(r"[^#/]*$", "", name) for name in catalog if _is_iri(name)
        )
        for namespace, count in sorted(namespaces.items()):
            lines.append(
                f"- {count} classes named by IRI in <{namespace}>, not "
                "listed: search_values finds them by label"
            )
        lines += self._sort_lines(catalog)
        functions = sorted(
            name for name, info in catalog.items() if info.kind == "function"
        )
        if functions:
            lines.append("Functions: " + ", ".join(functions))
        return "\n".join(lines) or "(the engine defines no predicate)"

    def _sort_lines(self, catalog: dict) -> list:
        """
        Return the lines describing the sorts of the arguments of the
        predicates of *catalog* that the engine declares with a
        description, after a title, or none.
        """
        used = {
            argument.sort for info in catalog.values()
            for argument in info.arguments or ()
        }
        lines = [
            f"- {name}: {' '.join(self.sorts[name].description.split())}"
            for name in sorted(used)
            if name in self.sorts and self.sorts[name].description
        ]
        return ["Sorts of the arguments:"] + lines if lines else []

    def _stored_relation(self, name: str):
        """Return the relational set of the stored relation *name*, if any."""
        try:
            value = self.nl.program_ir.symbol_table[Symbol(name)]
        except KeyError:
            return None
        inner = getattr(value, "value", None)
        if isinstance(inner, OnDemandRelationalAlgebraSet):
            return None  # empty here: its rows are read when asked
        unwrap = getattr(inner, "unwrap", None)
        return unwrap() if unwrap is not None else None

    def frame(self, name: str):
        """
        Return the rows of the predicate *name* as a DataFrame.

        A stored relation is read as it is; a rule is evaluated with a
        query in a scope that is discarded afterwards. The rows are kept
        for the next calls.
        """
        if name not in self._frames:
            self._frames[name] = self._read_frame(name)
        return self._frames[name]

    def _read_frame(self, name: str):
        """Return the rows of the predicate *name* (see :meth:`frame`)."""
        columns = self.columns(name)
        relation = self._stored_relation(name)
        if relation is not None:
            cached = _STORED_FRAMES.get(id(relation))
            if cached is not None and cached[0] is relation:
                frame = cached[1]
            else:
                frame = result_to_dataframe(relation)
                if len(_STORED_FRAMES) >= MAX_CACHED_FRAMES:
                    _STORED_FRAMES.pop(next(iter(_STORED_FRAMES)))
                _STORED_FRAMES[id(relation)] = (relation, frame)
            if columns and len(columns) == frame.shape[1]:
                frame = frame.set_axis(columns, axis=1)
            return frame
        if columns is None:
            raise ValueError(f"Unknown predicate {name!r}.")
        variables = ", ".join(f"V{i}" for i in range(len(columns)))
        query = f"ans({variables}) :- {datalog_name(name)}({variables})"
        with self.nl.scope:
            result = self.nl.execute_datalog_program(query)
        frame = result_to_dataframe(result)
        frame.columns = columns
        return frame

    def describe(self, name: str, rows: int = 3) -> str:
        """Return the description of the predicate *name* and a few rows."""
        catalog = self.catalog()
        info = catalog.get(name)
        if name in getattr(self.nl, "left_out_predicates", ()):
            return not_available(name)
        if info is None:
            close = difflib.get_close_matches(name, catalog, n=3)
            hint = f" Did you mean {', '.join(close)}?" if close else ""
            return f"Unknown predicate {name!r}.{hint}"
        text = self.predicate_line(info, self._size(name), whole=True)
        if info.kind == "function":
            return text
        if info.kind == "live":
            return (
                f"{text}\n{self._bound_usage(name)} Call search_values with "
                f"{name} to ask its endpoint for an exact value"
                f"{self._live_inputs(name)}."
            )
        try:
            return f"{text}\n{self.sample_rows(name, rows)}"
        except UnboundVariablesError:
            return f"{text}\n{self._bound_usage(name)}"

    def _bound_usage(self, name: str) -> str:
        """
        Tell that the rows of the rule or live relation *name* are only
        computed for some arguments given, with an example query using it
        if one has.
        """
        text = (
            "Its rows are not listed: a query must give some of its "
            "arguments, e.g. a text as a constant or a variable bound by "
            "another atom."
        )
        used = re.compile(rf"(?<![\w:]){re.escape(name)}\(")
        for example in load_examples(self.engine_name):
            query = example.query("datalog")
            if query and used.search(query):
                return f"{text} For example:\n{query.strip()}"
        return text

    def sample_rows(self, name: str, rows: int = 5) -> str:
        """Return the first *rows* rows of the predicate *name* as text."""
        frame = self.frame(name)
        if frame.empty:
            return "(no rows)"
        facts = "\n".join(
            _fact(name, row) for row in frame.head(rows).values.tolist()
        )
        return f"{len(frame)} rows, e.g.:\n{facts}"

    def _column(self, frame, column):
        """
        Return the position of *column* of *frame*, given by name or
        number: the names of the columns may repeat, ``iri`` twice for a
        relation between two classes.

        Raise ValueError when *frame* has no such column.
        """
        columns = [str(c) for c in frame.columns]
        if isinstance(column, int) or str(column).isdigit():
            index = int(column)
            if 0 <= index < len(columns):
                return index
        elif str(column) in columns:
            return columns.index(str(column))
        raise ValueError(
            f"no column {column!r}; its columns are {', '.join(columns)}"
        )

    def _searched_predicates(self) -> list:
        """Return the stored relations, searched when none is given."""
        return [
            name for name, info in sorted(self.catalog().items())
            if info.kind in SEARCHED_KINDS
        ]

    def search_values(
        self, pattern: str, name: Optional[str] = None, column=None,
        limit: int = 12,
    ) -> str:
        """
        Return the facts whose values contain *pattern*, ignoring case.

        The facts searched are those of the predicate *name*, by default
        of all the stored relations, and the values those of its *column*
        (a name or a number), by default of all its columns of strings.
        The facts whose value is *pattern* come first. When none matches,
        the words of *pattern* are searched for, then the values closest
        to it.
        """
        pattern = str(pattern).strip()
        if not pattern:
            return "Give a pattern to search for."
        names = [name] if name else self._searched_predicates()
        if name and name not in self.catalog():
            return self.describe(name)
        if name and self.catalog()[name].kind == "live":
            return self._live_facts(name, pattern, limit, column)
        try:
            found = self._matching_facts(names, pattern, column)
        except ValueError as exc:
            return f"{name} has {exc}."
        words = [w for w in pattern.split() if len(w) > 2]
        if not found and len(words) > 1:
            for word in sorted(words, key=len, reverse=True):
                found = self._matching_facts(names, word, column)
                if found:
                    pattern = word
                    break
        if found:
            shown = _diverse(found, limit)
            text = "\n".join(shown)
            if len(found) > len(shown):
                text += f"\n… and {len(found) - len(shown)} more"
            return f"Facts with values containing {pattern!r}:\n{text}"
        if name:
            return self._closest_values(name, column, pattern, limit)
        text = f"No stored value contains {pattern!r}."
        live = [
            n for n, info in sorted(self.catalog().items())
            if info.kind == "live"
        ]
        if not name and live:
            text += f" {self._live_hint(live)}"
        return text

    def _live_inputs(self, name: str) -> str:
        """Tell which columns of the live relation *name* are asked with a
        constant, if it is a template relation with required columns (the
        text a search finds entities of): search_values gives them."""
        from neurolang_apps.utils.sparql_endpoint import live_relation

        relation = live_relation(self.nl, name)
        if relation is None or not relation.required:
            return ""
        columns = ", ".join(map(str, relation.required))
        return (
            f" (the text to search, a value of column {columns}, which a "
            "query must give as a constant)"
        )

    def _live_hint(self, names) -> str:
        """Tell that the live relations *names* are searched by value."""
        return (
            f"The live predicates ({', '.join(names)}) are not searched: "
            "call search_values with one of them to ask its endpoint for "
            "an exact value."
        )

    def _live_facts(self, name: str, pattern: str, limit: int, column=None):
        """
        Return the facts of the live relation *name* that have *pattern*
        as a value of its *column* (by default of each column in turn),
        asked of its source with *pattern* as a constant: its rows are not
        all read. An IRI may be given between ``<`` and ``>``.
        """
        from neurolang_apps.utils.sparql_endpoint import (
            EndpointError, EndpointFailure, QueryRefused, live_relation,
        )

        pattern = re.sub(r"^<(.*)>$", r"\1", pattern)
        arity = self.catalog()[name].arity or 0
        relation = live_relation(self.nl, name)
        if column is None and relation is not None and relation.required:
            columns = relation.required
        elif column is None:
            columns = range(arity)
        else:
            frame = pd.DataFrame(columns=self.columns(name))
            try:
                columns = [self._column(frame, column)]
            except ValueError as exc:
                return f"{name} has {exc}."
        facts, refused = [], []
        for index in columns:
            try:
                rows = self._live_rows(name, pattern, arity, index)
            except EndpointError as exc:
                if isinstance(exc, EndpointFailure) and not isinstance(
                    exc, QueryRefused
                ):
                    raise  # the endpoint did not answer: not a column too big
                refused.append(f"column {index}: {exc}")
                continue
            facts += [
                _fact(name, row[:index] + [pattern] + row[index:])
                for row in rows
            ]
        if not facts and not refused:
            return (
                f"No fact of {name} has the value {pattern!r}: its rows are "
                "read from its source by value, not searched for a part "
                "of a text."
            )
        text = "\n".join(facts[:limit])
        if len(facts) > limit:
            text += f"\n… and {len(facts) - limit} more"
        text = "\n".join(filter(None, [
            f"Facts of {name} with the value {pattern!r}:\n{text}"
            if facts else "", *refused
        ]))
        return text

    def _live_rows(self, name: str, pattern: str, arity: int, index: int):
        """
        Return the rows of the other columns of the facts of the live
        relation *name* with *pattern* in its column *index*.
        """
        with self.nl.scope:
            variables = [
                self.nl.new_symbol(name=f"V{i}")
                for i in range(arity) if i != index
            ]
            arguments = list(variables)
            arguments.insert(index, Expression(
                self.nl, Constant[str](pattern)
            ))
            atom = self.nl.symbols[name](*arguments)
            if not variables:
                return [[]] if self.nl.query(atom) else []
            result = self.nl.query(tuple(variables), atom)
        return result_to_dataframe(result).values.tolist()

    def _matching_facts(self, names, pattern: str, column) -> list:
        """
        Return ``(rank, fact)`` of the facts with a value matching.

        A value matches when it contains *pattern*, ignoring case, or,
        for an IRI, *pattern* with its spaces as underscores (the IRI of
        DBpedia's Mount Everest ends with Mount_Everest).
        """
        needle = pattern.lower()
        iri_needle = "/" + needle.replace(" ", "_")
        found = []
        for name in names:
            frame = self.frame(name)
            if frame.empty:
                continue
            if column is not None and len(names) == 1:
                columns = [self._column(frame, column)]
            else:
                columns = _string_columns(frame)
            for c in columns:
                values = frame.iloc[:, c].astype(str)
                lowered = values.str.lower()
                mask = lowered.str.contains(needle, regex=False)
                mask |= lowered.str.contains(iri_needle, regex=False)
                exact = (lowered == needle) | lowered.str.endswith(iri_needle)
                ranks = pd.DataFrame({
                    "inexact": (~exact[mask]).astype(int),
                    "length": lowered[mask].str.len(),
                })
                # the best matches by rank, then by fact: not by the order
                # of the rows, which a set does not have
                best = ranks.nsmallest(
                    MAX_FACTS_PER_COLUMN, ["inexact", "length"], keep="all"
                )
                column_found = [
                    (
                        (bool(inexact), length),
                        _fact(name, frame.loc[index].tolist())
                    )
                    for index, inexact, length in best.itertuples()
                ]
                found += sorted(column_found)[:MAX_FACTS_PER_COLUMN]
        found.sort()  # by rank, then fact, as the rows have no order
        return list(dict.fromkeys(found))

    def _closest_values(self, name, column, pattern, limit) -> str:
        """Return the values of a predicate closest to *pattern*."""
        frame = self.frame(name)
        try:
            columns = (
                [self._column(frame, column)] if column is not None
                else _string_columns(frame)
            )
        except ValueError as exc:
            return f"{name} has {exc}."
        strings = sorted({
            str(v) for c in columns
            for v in frame.iloc[:, c].drop_duplicates()
            .head(MAX_VALUES_SCANNED)
        })
        if len(strings) <= MAX_VALUES_LISTED:
            return (
                f"No value of {name} contains {pattern!r}; its values are: "
                f"{', '.join(repr(v) for v in strings)}"
            )
        close = difflib.get_close_matches(pattern, strings, n=limit,
                                          cutoff=0.6)
        if close:
            return (
                f"No value of {name} contains {pattern!r}; the closest "
                f"are: {', '.join(repr(v) for v in close)}"
            )
        return f"No value of {name} matches {pattern!r}."


def _diverse(found, limit: int, per_predicate: int = 3) -> list:
    """
    Return at most *limit* facts of *found*, ranked, at most
    *per_predicate* of each predicate, so that the properties of an
    entity show.
    """
    shown, counts = [], {}
    for _, fact in found:
        predicate = fact.split("(", 1)[0]
        if counts.get(predicate, 0) < per_predicate:
            counts[predicate] = counts.get(predicate, 0) + 1
            shown.append(fact)
            if len(shown) == limit:
                break
    return shown


def _string_columns(frame) -> list:
    """Return the positions of the columns of *frame* holding strings."""
    return [
        i for i, (_, c) in enumerate(frame.items())
        if (is_object_dtype(c) or is_string_dtype(c))
        and isinstance(next(iter(c.dropna()), ""), str)
    ]


def _is_iri(name: str) -> bool:
    """Whether the predicate *name* is an IRI (an ontology's class)."""
    return name.startswith(("http://", "https://"))


def datalog_name(name: str) -> str:
    """Return the predicate *name* as written in Datalog: between
    backticks unless it is an identifier, as ``rdf-schema:label`` of an
    ontology."""
    return name if name.isidentifier() else f"`{name}`"


def _term(value) -> str:
    """Return *value* as written in Datalog: <IRI>, 'string' or number."""
    if isinstance(value, str):
        if value.startswith(("http://", "https://", "_:")):
            return f"<{value}>"
        return repr(value)
    if isinstance(value, Number):
        return str(value)
    return f"{type(value).__name__}(…)"


def _fact(name: str, values) -> str:
    """Return the fact *name*(*values*) as written in Datalog."""
    return f"{name}({', '.join(_term(v) for v in values)})"
