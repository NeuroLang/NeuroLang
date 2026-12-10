"""
Notes on the constants of a query that match no value of their sort.

A string constant in an argument of a declared sort, ``'Pain'`` or
``'pian'`` in ``mentions(s, 'Pain')``, that no relation of the engine has
for that sort matches nothing: the query gives no rows, which reads as
"no studies". A variable used once whose name is a value of its sort,
``pain`` in ``mentions(s, pain)``, is likely a constant whose quotes were
forgotten: it matches every term. :func:`constant_notes` tells of both,
with the closest values. The sorts are those the engine declares (see
:func:`~neurolang_apps.utils.tui.provenance.declared_column_sorts`) and
their values those of the relations of the engine declaring them.
"""

import difflib
import logging
import re
from collections import Counter

from nl_expr.expression_walker import expression_iterator
from nl_expr.expressions import Constant, Symbol
from nl_core.datalog.wrapped_collections import OnDemandRelationalAlgebraSet
from neurolang.frontend.query_resolution_expressions import Expression
from neurolang_apps.utils import engine_registry
from neurolang.frontend.datalog.standard_syntax import strip_comment
from neurolang_apps.utils.cli import _body_atoms
from neurolang_apps.utils.llm.context import datalog_name
from neurolang_apps.utils.predicate_catalog import program_documentation
from neurolang_apps.utils.sparql_endpoint import iri_n3, live_relations
from .provenance import (
    _add_rule_sorts,
    _datalog_queries,
    declared_column_sorts,
)
from .submission import relation_rows

# The values of a column of a relation, by (id of the relation, column),
# with the relation, so that the id is not reused while cached.
_COLUMN_VALUES = {}
LOGGER = logging.getLogger(__name__)


def _column_values(rows, position: int) -> frozenset:
    """Return the strings of the column *position* of the relation *rows*."""
    cached = _COLUMN_VALUES.get((id(rows), position))
    if cached is None or cached[0] is not rows:
        values = rows.unique_values(position)
        cached = rows, frozenset(v for v in values if isinstance(v, str))
        _COLUMN_VALUES[id(rows), position] = cached
    return cached[1]


def _entity_labels(rows) -> dict:
    """Return the (entity: label) strings of the relation *rows* (cached)."""
    cached = _COLUMN_VALUES.get((id(rows), "labels"))
    if cached is None or cached[0] is not rows:
        pairs = rows.itervalues()
        cached = rows, {
            e: l for e, l in pairs if isinstance(e, str) and isinstance(l, str)
        }
        _COLUMN_VALUES[id(rows), "labels"] = cached
    return cached[1]


def _local(name: str) -> str:
    """Return *name* after the last ``/`` or ``#``: that of an IRI."""
    return re.split("[/#]", name.strip("<>"))[-1]


def identifier_notes(nl, program: str, label_predicates) -> list:
    """
    Return the notes on the entities *program* names by identifier.

    A string constant of *program* is an identifier when it is, or has the
    local name of, an entity of a stored relation (entity, label) of the
    predicates *label_predicates* whose label is another string. Only
    stored relations are read: a rule defining a predicate is not run; a
    live relation is asked for the labels of the IRIs of *program*. A
    documented live relation *program* reads has its description noted.
    """
    rules, queries = _datalog_queries(nl, program)
    expressions = [
        e for formula in (*rules, *queries.values())
        for _, e in expression_iterator(formula)
    ]
    constants = {
        e.value for e in expressions
        if isinstance(e, Constant) and isinstance(e.value, str)
    }
    symbol_table = nl.program_ir.symbol_table
    documentation = program_documentation(nl.program_ir)
    notes = [
        f"{name} is {documentation[name].description}: write its label in a "
        "comment on the line of the atom, e.g. "
        f"{_example_atom(symbol_table, name)}  "
        f"% {documentation[name].description}"
        for name in sorted(live_relations(nl) & documentation.keys() & {
            e.name for e in expressions if isinstance(e, Symbol)
        })
        if not any(  # not noted again once a comment says it
            documentation[name].description in line[len(strip_comment(line)):]
            for line in program.splitlines()
        )
    ]
    for name in label_predicates:
        rows = relation_rows(symbol_table.get(Symbol(name)))
        if isinstance(rows, OnDemandRelationalAlgebraSet):
            labels = _live_labels(rows, name, constants)
        elif rows is None or rows.arity != 2:
            continue
        else:
            labels = _entity_labels(rows)
        named = set(labels.values())
        by_local = {_local(e): l for e, l in labels.items()}
        for constant in sorted(constants - named):
            label = labels.get(constant) or by_local.get(_local(constant))
            if label and label.lower() != constant.lower():
                notes.append(
                    f"{constant!r} is an identifier, labelled {label!r} in "
                    f"{name}: name it by its label, e.g. "
                    f"{datalog_name(name)}(x, {label!r}), so the query can "
                    "be checked by reading it."
                )
    return notes


def _example_atom(symbol_table, name: str) -> str:
    """Return an atom of the relation *name* with variables, as many as it
    has columns."""
    arity = relation_rows(symbol_table.get(Symbol(name))).relation.arity
    return f"{datalog_name(name)}({', '.join(f'x{i}' for i in range(arity))})"


def _live_labels(rows, name: str, constants) -> dict:
    """Return a label of each IRI of *constants* that has one in the live
    relation *rows* (entity, label), asked of its source in one request
    for the IRIs not asked of *rows* before (cached with it, as the values
    of a column are: an IRI without label too). An endpoint that fails
    gives none for these."""
    if rows.relation.arity != 2:
        return {}

    def cached(iri):
        found = _COLUMN_VALUES.get((id(rows), "label", iri))
        return found if found is not None and found[0] is rows else None

    iris = [c for c in sorted(constants) if iri_n3(c) is not None]
    asked = [c for c in iris if cached(c) is None]
    if asked:
        atoms = [Symbol(name)(Constant[str](c), Symbol.fresh()) for c in asked]
        try:
            pairs = sorted(rows.rows(atoms).value.itervalues(), reverse=True)
        except Exception:
            LOGGER.warning("The labels of %s were not fetched", name,
                           exc_info=True)
        else:
            labels = {e: l for e, l in pairs if isinstance(l, str)}
            for c in asked:
                _COLUMN_VALUES[id(rows), "label", c] = rows, labels.get(c)
    return {c: cached(c)[1] for c in iris if cached(c) and cached(c)[1]}


def _sort_values(nl, declared: dict, sort: str) -> frozenset:
    """Return the values of *sort* in the relations of *nl* declared."""
    symbol_table = nl.program_ir.symbol_table
    values = frozenset()
    for name, sorts in declared.items():
        rows = relation_rows(symbol_table.get(Symbol(name)))
        if rows is None or rows.arity != len(sorts):
            continue
        for position, column_sort in enumerate(sorts):
            if column_sort.sort == sort:
                values |= _column_values(rows, position)
    return values


def prepare(nl, engine_name: str) -> None:
    """
    Find the values of the string sorts of the engine *engine_name* in the
    relations of *nl*, which the notes of its queries look up: once, in
    the process that builds the engine, rather than in each session forked
    from it at its first query (12 s for ``neurostore_iit``).
    """
    declared = declared_column_sorts(engine_name)
    if not declared:
        return
    for sort in engine_registry.get_sorts(engine_name).values():
        if sort.type == "str":
            _sort_values(nl, declared, sort.name)


def _closest(value: str, values) -> list:
    """Return the *values* close to *value*, those equal but case first."""
    same = [v for v in values if v.lower() == value.lower()]
    return same or difflib.get_close_matches(value, values, n=3)


def _argument_note(atom, argument, sort, values, uses) -> str:
    """Return the note on *argument* of *atom*, of *sort*, or ""."""
    name = atom.functor.name
    if isinstance(argument, Constant) and isinstance(argument.value, str):
        if argument.value in values:
            return ""
        note = f"{argument.value!r} is not a {sort} of the engine: " \
            f"{name}(...) matches no row with it"
        close = _closest(argument.value, values)
        if close:
            return f"{note}; did you mean {' or '.join(map(repr, close))}?"
        return f"{note}."
    if (
        isinstance(argument, Symbol) and uses[argument] == 1
        and argument.name in values
    ):
        return (
            f"{argument.name} in {name}(...) is a variable, matching every "
            f"{sort}: write {argument.name!r}, quoted, for the {sort}."
        )
    return ""


def constant_notes(nl, engine_name: str, program: str) -> list:
    """
    Return the notes on the constants of *program* matching nothing.

    The sorts follow from those the engine *engine_name* declares, then
    from the rules of *nl* and those of *program*. A program that does
    not parse has none.
    """
    try:
        return _constant_notes(nl, engine_name, program)
    except Exception:
        return []


def _constant_notes(nl, engine_name, program) -> list:
    """Return the notes of :func:`constant_notes`, or raise."""
    declared = declared_column_sorts(engine_name)
    if not declared:
        return []
    strings = {
        sort.name for sort in engine_registry.get_sorts(engine_name).values()
        if sort.type == "str"
    }
    program_rules, queries = _datalog_queries(nl, program)
    known = dict(declared)
    rules = [
        rule for union in nl.program_ir.intensional_database().values()
        for rule in getattr(union, "formulas", ())
    ]
    for rule in (*rules, *program_rules):
        _add_rule_sorts(rule, known)
    values = {}
    notes = []
    for head, body in [
        *((r.consequent, r.antecedent) for r in program_rules),
        *queries.values(),
    ]:
        uses = Counter(
            e for _, e in expression_iterator((head, body))
            if isinstance(e, Symbol)
        )
        for atom in _body_atoms(body):
            sorts = known.get(atom.functor.name)
            if not sorts or len(sorts) != len(atom.args):
                continue
            for argument, column_sort in zip(atom.args, sorts):
                sort = column_sort and column_sort.sort
                if sort not in strings:
                    continue
                if sort not in values:
                    values[sort] = _sort_values(nl, declared, sort)
                if values[sort]:
                    notes.append(_argument_note(
                        atom, argument, sort, values[sort], uses
                    ))
    return list(dict.fromkeys(n for n in notes if n))
