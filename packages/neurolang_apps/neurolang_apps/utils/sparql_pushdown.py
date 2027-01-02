"""
The push-down of the joins of live SPARQL relations: the relational algebra
plan of a rule body over the live relations of an endpoint, translated to
one ``SELECT DISTINCT`` (:class:`SparqlPattern`) and asked of it
(:func:`fetch_pattern`); what it cannot ask raises :class:`NotPushed`.
"""

import operator
import re
import warnings
from typing import NamedTuple

import rdflib
from neurolang.frontend.datalog.standard_syntax import OPERATOR
from nl_core.datalog.expression_processing import COMPARISONS
from nl_core.datalog.ontologies_parser import term_value
from nl_core.relational_algebra import (
    ColumnInt, ColumnStr, Difference, GroupByAggregation, NameColumns,
    Projection, Selection, eq_,
)
from nl_core.relational_algebra.optimisers.join_ordering import (
    connected_components, flatten_joins, is_join,
)
from nl_core.utils.relational_algebra_set import (
    NamedRelationalAlgebraFrozenSet, count_distinct,
)
from nl_expr.expression_walker import ExpressionWalker, add_match
from nl_expr.expressions import (
    Constant, Expression, FunctionApplication, Symbol,
)
from .engine_registry import BUILTIN_SYMBOLS
from .sparql_endpoint import (
    COLUMN_VARIABLE, EndpointError, LiveRelation,
    QueryRefused, dataset_clause, iri_n3, literal_n3, literals_n3,
    map_variables, refuse_unbound_path, run_select, template_variables,
    term_of, terms_n3, warn_no_text,
)

#: What a join of live relations asks (:func:`fetch_pattern`).
PUSHED_QUERY = (
    "SELECT DISTINCT {columns} {dataset}WHERE {{ {where} }} LIMIT {limit}"
)
#: A comparison of a pushed plan (:class:`Pattern`), for the literals SPARQL
#: compares as the rows are compared here, those of the same *datatype* as
#: the constant, by their *value*; the others pass,
#: compared here only, as do those whose comparison is an error (an
#: ill-typed ``"abc"^^xsd:integer``: ``!=`` keeps it here, ``<`` raises).
PUSHED_FILTER = (
    " FILTER(COALESCE(!(datatype({v}) = {datatype}) || "
    "{value} {operator} {constant}, true))"
)
#: The datatype, value and comparisons of the literals a constant of a
#: Python type is compared with in SPARQL as in Python: a number with an
#: integer (``52`` and ``"52"^^xsd:int`` are not the same terms), cast from
#: its text, which is an error if it is ill-typed; a text with a text, for
#: ``=`` and ``!=`` only, as the endpoints order texts differently (Java ones
#: by UTF-16 code units, not code points).
PUSHED_LITERALS = {
    int: (rdflib.XSD.integer.n3(), "{datatype}(str({v}))", COMPARISONS),
    str: (rdflib.XSD.string.n3(), "{v}", (operator.eq, operator.ne)),
}
#: The SPARQL operator of each comparison, written as in a datalog rule.
SPARQL_OPERATORS = {
    function: "=" if function is operator.eq else text
    for text, function in OPERATOR.items() if function in COMPARISONS
}


#: The SPARQL function of each string builtin of the engines
#: (``engine_registry.BUILTIN_SYMBOLS``) that is applied to the text of a
#: term, ``STR``, as in Python: a text of a column and one of a constant
#: (``str_contains(label, 'gyrus')``), or a text function of a column
#: (``lcase(label)``), compared with a constant or tested as the first
#: argument of a predicate.
SPARQL_TEXT_PREDICATES = {
    BUILTIN_SYMBOLS[name]: function for name, function in {
        "str_contains": "CONTAINS", "strstarts": "STRSTARTS",
        "strends": "STRENDS", "regex": "REGEX",
    }.items()
}
#: The regular expressions Python and the endpoints read alike: characters,
#: classes, groups, alternatives, repetitions and ``^``, but no ``.``
#: (Python's matches a carriage return, the endpoints' does not), no ``$``
#: (nor flags and escapes, which they write differently), and no ``(?``;
#: a class is flat and not empty (the endpoints subtract or nest the
#: classes inside a class).
SAFE_REGEX = re.compile(
    r"(?:(?!\(\?)[A-Za-z0-9 _^|()*+?-]|\[\^?[A-Za-z0-9 _-]+\])*"
)
SPARQL_TEXT_FUNCTIONS = {
    BUILTIN_SYMBOLS[name]: function for name, function in {
        "lcase": "LCASE", "ucase": "UCASE", "strlen": "STRLEN",
    }.items()
}
#: The ``type`` of the bindings of a SPARQL JSON result that are not literals.
IRI_TYPES = ("uri", "bnode")
#: The datatype of the numbers two columns are compared as the rows are.
INTEGER = rdflib.XSD.integer.n3()
#: The datatypes of the literals whose value is their text.
TEXT_DATATYPES = ", ".join(
    datatype.n3() for datatype in (
        rdflib.XSD.string, rdflib.RDF.langString,
        rdflib.URIRef(f"{rdflib.RDF}dirLangString"),
    )
)

#: What an aggregation asks (:func:`fetch_pattern`): the groups by the text
#: of their terms, the number of distinct texts of the terms counted, and
#: whether a term is neither an IRI nor a text (``{odd}``), whose value is
#: not its text: then the rows are asked and aggregated here.
PUSHED_AGGREGATION = (
    "SELECT {columns} (MAX(IF({odd}, 1, 0)) AS ?odd) {dataset}"
    "WHERE {{ {where} }} {group} LIMIT {limit}"
)
#: A term whose value here is not its text (:func:`term_value`).
NOT_ITS_TEXT = (
    "!(isIRI({v}) || isLiteral({v}) && datatype({v}) IN "
    f"({TEXT_DATATYPES}))"
)

#: The types of the constants naming a column, by position or by name.
COLUMNS = (ColumnInt, ColumnStr)
#: The builtins that change the case of a text.
CASE_FUNCTIONS = tuple(BUILTIN_SYMBOLS[name] for name in ("lcase", "ucase"))


class OfText(NamedTuple):
    """A condition of the text of a column, as a filter of a
    :class:`Pattern` (variable, condition, constant): its *functions*
    (``lcase``, innermost first) applied to the value, then its *test*, a
    comparison or a predicate (``str_contains``), with the constant."""

    functions: tuple
    test: object
    loose: bool = False  # the endpoint's case mappings are trusted

    def __call__(self, value, constant):
        for function in self.functions:
            value = function(value)
        return self.test(value, constant)


class OtherColumn(NamedTuple):
    """The column a filter of a :class:`Pattern` compares its variable with,
    instead of a constant."""

    variable: str


class NotPushed(Exception):
    """A part of a plan that is not asked of the endpoint; the message says
    why."""


class Pattern(NamedTuple):
    """
    What a relational algebra plan over live relations asks of their
    endpoint: its *columns* (the variables, by position, or by name once
    named), the *triples* (subject, predicate, object) of the variables
    and IRIs, the IRIs a variable is bound to (*values*, pairs), and the
    comparisons of a variable with a constant, filtered afterwards
    (*filters*: variable, function, constant; a string or a number may be
    a literal of any language or datatype), the patterns of the rows
    taken away from its own (*minus*), and the variables that are values
    of properties declared ``owl:ObjectProperty`` (*iris*); a filter may
    be of the text of a variable (:class:`OfText`) or compare it with
    another variable (:class:`OtherColumn`); the *group* of the counts of
    an aggregation (its groups and counts, as (name, variable) pairs);
    the *blocks* of the template relations (graph patterns written whole,
    as the endpoint reads them), and the *inputs* of those, the variables
    that are asked bound to constants only.
    """

    columns: tuple
    triples: tuple
    values: tuple = ()
    filters: tuple = ()
    named: bool = False
    merged: tuple = ()
    minus: tuple = ()
    iris: tuple = ()
    group: tuple = ()
    paths: tuple = ()
    blocks: tuple = ()
    inputs: tuple = ()

    def unbound_inputs(self):
        """The *inputs* that are not in ``VALUES``: a constant of an atom
        is."""
        bound = {v for v, _ in self.values}
        return [v for v in self.inputs if v not in bound]

    def unbound_paths(self):
        """The predicates of the *paths* (transitive closures of live
        properties, written as their property path) of the triples with
        neither end bound. A variable is bound if it is in ``VALUES``,
        equal to a constant, or an end of a triple whose other end is
        bound: a chain of triples back to a constant; the variables of a
        template are bound if its inputs are."""
        bound = {v for v, _ in self.values} | {
            v for v, function, constant in self.filters
            if function is eq_.value and not isinstance(
                constant, OtherColumn
            )
        }
        for block in self.blocks:  # what a template gives, if it has its
            variables = {"?" + v for v in template_variables(block)}
            inputs = {v for v in self.inputs if v in variables}
            if inputs and inputs <= bound:  # the search of a constant
                bound |= variables
        size = None
        while size != len(bound):
            size = len(bound)
            for subject, _, end in self.triples:
                if subject in bound or end in bound:
                    bound |= {subject, end}
        return [
            triple[1] for triple in self.triples
            if triple[1] in self.paths
            and not {triple[0], triple[2]} & bound
        ]

    def is_iri(self, variable):
        """Whether *variable* is an IRI (or a blank node), not a literal:
        the subject of a triple, or one of the *iris*, the values of
        properties declared ``owl:ObjectProperty``."""
        return variable in self.iris or any(
            triple[0] == variable for triple in self.triples
        )

    def renamed(self, old, new):
        """The pattern with the variable *old* written *new*, a variable
        of a join: SPARQL compares RDF terms exactly, where the rows are
        compared by value, so such a variable has to be an IRI, never a
        literal (a subject, or the value of an owl:ObjectProperty), in the
        end (:func:`fetch_pattern`)."""
        def r(term):
            return new if term == old else term
        return Pattern(
            tuple((n, r(v)) for n, v in self.columns) if self.named
            else tuple(r(v) for v in self.columns),
            tuple(tuple(r(t) for t in triple) for triple in self.triples),
            tuple((r(v), i) for v, i in self.values),
            tuple(
                (r(v), f, OtherColumn(r(c.variable))
                 if isinstance(c, OtherColumn) else c)
                for v, f, c in self.filters
            ),
            self.named,
            tuple(r(v) for v in self.merged) + (new,),
            tuple(m.renamed(old, new) for m in self.minus),
            tuple(r(v) for v in self.iris),
            paths=self.paths,
            blocks=tuple(
                map_variables(b, lambda v: new[1:] if "?" + v == old else v)
                for b in self.blocks
            ),
            inputs=tuple(r(v) for v in self.inputs),
        )


def _negated(difference):
    """
    The operands of the negated atoms of *difference*, if it takes away
    from its left operand the rows of a join of its positive part (its
    operands) and of those atoms, as the chase translates a negation
    (:meth:`~nl_core.datalog.translate_to_named_ra.TranslateToNamedRA.
    process_negative_formulas`), or the rows of those atoms alone, of the
    columns of the left operand; else none. A ``MINUS`` of it compares the
    terms of the columns, where the rows are compared by value; but a row
    taken away has the terms of a row of the left, whose join (on
    IRIs) is the same; the atoms alone are compared on IRIs only
    (:meth:`SparqlPattern.difference`).
    """
    positive = difference.relation_left
    while isinstance(positive, Difference):
        positive = positive.relation_left
    given = set(map(id, flatten_joins(positive)))
    operands = flatten_joins(difference.relation_right)
    negated = [o for o in operands if id(o) not in given]
    if len(negated) == len(operands) or is_join(
        difference.relation_right
    ) and given <= set(map(id, operands)):
        return negated
    return []


class SparqlPattern(ExpressionWalker):
    """
    The :class:`Pattern` of a plan of live relations, as the chase
    translates a conjunction (:class:`~nl_core.datalog.translate_to_named_ra.
    TranslateToNamedRAWithNaryJoins`): a relation is a triple pattern, a
    selection of a column by an IRI, or by a text outside a negation (as
    the literals of ``text_languages`` it may be), a ``VALUES``, by
    another column a shared variable, a comparison with another constant a filter of the
    rows (and a ``FILTER`` where SPARQL compares as here), a join the
    patterns of its operands sharing the variables of their common
    columns, if they are linked, a negation (:func:`_negated`) a
    ``MINUS``. Anything else raises :class:`NotPushed`.
    """

    def __init__(self, relations, languages=(), loose=()):
        self.relations = relations
        self.languages = languages
        self.loose = tuple(BUILTIN_SYMBOLS[name] for name in loose)
        self.fresh = 0
        self.negated = False  # walking the operand a difference takes away

    def _variable(self):
        self.fresh += 1
        return f"?v{self.fresh}"

    @add_match(Symbol)
    def relation(self, symbol):
        if symbol not in self.relations:
            raise NotPushed("a relation that is not live at the endpoint")
        relation = self.relations[symbol]
        columns = tuple(self._variable() for _ in range(relation.arity))
        if relation.template:  # its own variables are this atom's
            self.fresh += 1
            names = {COLUMN_VARIABLE.format(index=i): c[1:]
                     for i, c in enumerate(columns)}
            return Pattern(
                columns, (), blocks=(map_variables(
                    relation.template, lambda v: names.get(
                        v, f"t{self.fresh}_{v}"
                    )
                ),),
                iris=tuple(c for i, c in enumerate(columns)
                           if i in relation.iris),
                inputs=tuple(c for i, c in enumerate(columns)
                             if i in relation.required),
            )
        iri = rdflib.URIRef(relation.iri).n3() + relation.path
        triple = (columns[0], "a", iri) if relation.arity == 1 else (
            columns[0], iri, columns[1]
        )
        return Pattern(
            columns, (triple,), iris=columns[1:] if relation.iri_values else (),
            paths=(iri,) if relation.path else (),
        )

    def _plain(self, relation):
        """The pattern of *relation*, if it is not aggregated yet."""
        pattern = self.walk(relation)
        if pattern.group:
            raise NotPushed("an operation on an aggregation")
        return pattern

    @staticmethod
    def _column(pattern, column):
        """The variable of *column* of *pattern*: by position, or by name
        once named."""
        try:
            if pattern.named and column.type is ColumnStr:
                return dict(pattern.columns)[column.value]
            if not pattern.named and column.type is ColumnInt:
                return pattern.columns[column.value]
        except (IndexError, KeyError):
            pass  # a column out of the relation: not a column of it
        raise NotPushed("a column the relation does not have")

    @add_match(Projection(..., ...))
    def projection(self, projection):
        pattern = self._plain(projection.relation)
        variables = tuple(
            self._column(pattern, a) for a in projection.attributes
        )
        if len(set(projection.attributes)) < len(variables):
            raise NotPushed("a column projected twice")
        if pattern.named:
            variables = tuple(zip(
                (a.value for a in projection.attributes), variables
            ))
        return pattern._replace(columns=variables)

    @add_match(
        Selection(..., FunctionApplication(Constant, (..., Constant))),
        lambda selection: (
            selection.formula.functor.value in SPARQL_TEXT_PREDICATES
            or selection.formula.functor.value in COMPARISONS
            and isinstance(selection.formula.args[0], FunctionApplication)
        ),
    )
    def text_condition(self, selection):
        pattern = self._plain(selection.relation)
        column, functions = self._text_of(selection.formula.args[0])
        constant = selection.formula.args[1]
        if constant.type in COLUMNS:
            raise NotPushed("a condition of two columns")
        return pattern._replace(filters=pattern.filters + ((
            self._column(pattern, column),
            OfText(functions, selection.formula.functor.value, all(
                function in self.loose for function in functions
                if function in CASE_FUNCTIONS
            )),
            constant.value,
        ),))

    @staticmethod
    def _text_of(expression):
        """The column the string functions of *expression* apply to, and
        those functions, innermost first."""
        functions = ()
        while isinstance(expression, FunctionApplication):
            if not (
                isinstance(expression.functor, Constant)
                and expression.functor.value in SPARQL_TEXT_FUNCTIONS
                and len(expression.args) == 1
            ):
                raise NotPushed("a condition of a function")
            functions = (expression.functor.value,) + functions
            (expression,) = expression.args
        return expression, functions

    @add_match(
        Selection(..., FunctionApplication(Constant, (..., ...))),
        lambda selection: selection.formula.functor.value is eq_.value,
    )
    def selection(self, selection):
        pattern = self._plain(selection.relation)
        left, right = selection.formula.args
        if not isinstance(left, Constant) or not isinstance(right, Constant):
            raise NotPushed("a condition of a function")
        if right.type in COLUMNS:
            left, right = right, left
        variable = self._column(pattern, left)
        if right.type in COLUMNS:
            return pattern.renamed(self._column(pattern, right), variable)
        if self.negated and isinstance(right.value, str) and (
            iri_n3(right.value) is None
        ):
            raise NotPushed("a text in a negation, compared by value")
        terms = terms_n3(right.value, self.languages)
        if terms is not None and not pattern.is_iri(variable) and (
            iri_n3(right.value) is not None
        ):  # a literal of the text of the IRI is the IRI by value
            literals = literals_n3(right.value, self.languages)
            if literals is None:
                raise NotPushed("an IRI whose text a query cannot write")
            terms += " " + literals
        if left.type is ColumnInt and terms is not None:
            # the constant of an atom: an IRI, or the literals a text may be
            # (``text_languages``), the terms a row may have for it
            pattern = pattern._replace(
                values=pattern.values + ((variable, terms),)
            )
            if iri_n3(right.value) is not None:
                return pattern
        return pattern._replace(
            filters=pattern.filters + ((variable, eq_.value, right.value),)
        )

    @add_match(
        Selection(..., FunctionApplication(Constant, (Constant, Constant))),
        lambda selection: selection.formula.functor.value in COMPARISONS,
    )
    def comparison(self, selection):
        pattern = self._plain(selection.relation)
        column, constant = selection.formula.args
        variable = self._column(pattern, column)
        if constant.type in COLUMNS:
            value = OtherColumn(self._column(pattern, constant))
        elif pattern.is_iri(variable) and not isinstance(constant.value, str):
            # the atom refuses an IRI compared with a number
            raise NotPushed("a comparison of an IRI with a number")
        else:
            value = constant.value
        return pattern._replace(filters=pattern.filters + ((
            variable, selection.formula.functor.value, value,
        ),))

    @add_match(NameColumns)
    def name_columns(self, named):
        pattern = self.walk(named.relation)
        names = [c.value for c in named.column_names]
        if pattern.named or not all(isinstance(c, Constant) for c in
                                    named.column_names) or len(
            set(names)
        ) != len(names) or len(names) != len(pattern.columns):
            raise NotPushed("columns not named once each")
        return pattern._replace(
            columns=tuple(dict(zip(names, pattern.columns)).items()),
            named=True,
        )

    @add_match(Expression, is_join)
    def join(self, join):
        joined, *patterns = map(self.walk, flatten_joins(join))
        if not all(p.named for p in [joined] + patterns) or len(
            connected_components([
                {name for name, _ in p.columns} for p in [joined] + patterns
            ])
        ) > 1:
            raise NotPushed("a join of columns by position, or a cross "
                            "product")
        for pattern in patterns:
            size = len(joined.columns)
            both = Pattern(
                joined.columns + pattern.columns,
                joined.triples + pattern.triples,
                joined.values + pattern.values,
                joined.filters + pattern.filters,
                True,
                joined.merged + pattern.merged,
                joined.minus + pattern.minus,
                joined.iris + pattern.iris,
                paths=joined.paths + pattern.paths,
                blocks=joined.blocks + pattern.blocks,
                inputs=joined.inputs + pattern.inputs,
            )
            for i, (name, _) in enumerate(pattern.columns):
                left = dict(both.columns[:size]).get(name)
                right = both.columns[size + i][1]
                if left is not None and left != right:
                    if not (joined.is_iri(left)
                            and pattern.is_iri(pattern.columns[i][1])):
                        raise NotPushed("a join on a column that may hold "
                                        "a literal")
                    both = both.renamed(right, left)
            if joined.group or pattern.group:
                raise NotPushed("a join of an aggregation")
            joined = both._replace(
                columns=tuple(dict(both.columns).items())
            )
        return joined

    @add_match(Difference, _negated)
    def difference(self, difference):
        left = self._plain(difference.relation_left)
        self.negated = True
        try:
            right = self._plain(difference.relation_right)
        finally:
            self.negated = False
        if right.paths or right.blocks:
            raise NotPushed("a transitive closure or a template in a "
                            "negation")
        if not (left.named and right.named) or not left.columns or (
            dict(left.columns).keys() != dict(right.columns).keys()
        ) or right.filters or not all(
            map(right.is_iri, right.merged)
        ):
            raise NotPushed("a negation with no column to compare, or "
                            "of a condition only made here")
        variables = dict(left.columns)
        if len(_negated(difference)) == len(flatten_joins(
            difference.relation_right
        )) and not all(
            right.is_iri(v) and left.is_iri(variables[name])
            for name, v in right.columns
        ):  # the atoms alone, whose terms are compared with the left's: a
            # literal may equal an IRI of its text, or another literal
            raise NotPushed("a negation on a column that may hold a literal")
        for name, variable in left.columns:
            right = right.renamed(dict(right.columns)[name], variable)
        return left._replace(minus=left.minus + (right,))

    @add_match(GroupByAggregation)
    def aggregation(self, aggregation):
        """A ``count`` of the rows of a pattern grouped by columns, by the
        text of their terms (:func:`fetch_pattern`), if its rows are
        filtered by the endpoint only: a filter of a text bound in
        ``VALUES`` is."""
        pattern = self.walk(aggregation.relation)
        if self.negated or not pattern.named or not all(
            f is eq_.value and self._bound(pattern, v, c)
            for v, f, c in pattern.filters
        ):
            raise NotPushed("an aggregation of rows filtered here")
        counts = []
        for member in aggregation.aggregate_functions:
            function = member.fun_exp
            if not isinstance(function, FunctionApplication) or not (
                isinstance(function.functor, Constant)
                and function.functor.value is count_distinct
                and len(function.args) == 1
            ):
                raise NotPushed("an aggregation other than count")
            counts.append((member.dst_column.value,
                           self._column(pattern, function.args[0])))
        groups = tuple(
            (c.value, self._column(pattern, c)) for c in aggregation.groupby
        )
        return pattern._replace(
            columns=groups + tuple(counts), filters=(),
            group=(groups, tuple(counts)),
        )

    def _bound(self, pattern, variable, text):
        """Whether *variable* is bound in ``VALUES`` to the terms of
        *text* (:meth:`selection`), each of which equals it."""
        terms = terms_n3(text, self.languages)
        return terms is not None and any(
            v == variable and (t == terms or t.startswith(terms + " "))
            for v, t in pattern.values
        )

    @add_match(Expression)
    def other(self, expression):
        raise NotPushed(f"{type(expression).__name__}, which has no SPARQL "
                        "pattern")


def fetch_pattern(relation: LiveRelation, pattern: Pattern):
    """
    Return the rows the endpoint of *relation* gives for *pattern*, a
    plan of its live relations (:class:`SparqlPattern`), as a relation
    named by its columns: asked in one ``SELECT DISTINCT``, its rows
    filtered afterwards by the comparisons with constants that are not
    IRIs, which raise a ``TypeError`` for values Python does not compare.
    """
    names = [name for name, _ in pattern.columns]
    if not names or not all(map(pattern.is_iri, pattern.merged)):
        raise NotPushed("nothing to select, or a join on a column that may "
                        "hold a literal")
    if pattern.unbound_paths():
        try:  # asked atom by atom, which tells what to bind
            refuse_unbound_path(relation)
        except EndpointError as error:
            raise NotPushed(str(error)) from None
    unbound = pattern.unbound_inputs()
    if unbound:  # asked atom by atom, which tells what to bind
        raise NotPushed("a template with an input column not bound to a "
                        "constant")
    crowded = [v for v in pattern.inputs if len(
        {t for u, t in pattern.values if u == v}
    ) > 1]
    if crowded:  # each constant is a search of the endpoint
        raise NotPushed("a template input bound to more than one constant")
    if pattern.group:
        if pattern.blocks and any(
            v in pattern.inputs and isinstance(f, OfText)
            for v, f, _ in pattern.filters
        ):  # that filter is not asked, and the counts are not filtered here
            raise NotPushed("an aggregation filtered on a template input")
        return _fetch_aggregation(relation, pattern)
    variables = list(dict.fromkeys(
        [v for _, v in pattern.columns] + [
            u for v, _, c in pattern.filters
            for u in (v, c.variable if isinstance(c, OtherColumn) else v)
        ]
    ))
    bindings, most = run_select(
        relation,
        lambda limit: PUSHED_QUERY.format(
            columns=" ".join(variables), dataset=dataset_clause(relation),
            where=_where(pattern), limit=limit,
        ),
    )
    if len(bindings) > most:  # each atom may still be within the cap
        raise QueryRefused(f"more than {most} rows (max_rows)")
    if not (bindings or pattern.blocks):
        warn_no_text(
            relation, " ".join(t for _, t in pattern.values),
            relation.endpoint,
        )
    literal = [
        v for v in variables if v in pattern.iris
        and any(row[v[1:]]["type"] not in IRI_TYPES for row in bindings)
    ]
    if literal:  # the declaration is not true of this endpoint's data
        named = {v: str(name) for name, v in pattern.columns}
        warnings.warn(
            f"the columns {', '.join(named.get(v, v) for v in literal)} of "
            f"{relation.endpoint} are declared to be IRIs "
            "(owl:ObjectProperty or iris) but the endpoint gave a literal: "
            "the join is evaluated here"
        )
        raise QueryRefused("a literal where an IRI was declared")
    rows = {
        tuple(term_value(term_of(row[v[1:]])) for v in variables)
        for row in bindings
    }
    if any(len({type(row[i]) for row in rows}) > 1
           for i in range(len(variables))):
        # atom by atom, the column is typed from the rows of each atom
        raise QueryRefused("a column of values of different types")
    position = {v: i for i, v in enumerate(variables)}
    rows = {
        row for row in rows
        if all(
            f(row[position[v]], row[position[c.variable]]
              if isinstance(c, OtherColumn) else c)
            for v, f, c in pattern.filters
        )
    }
    return NamedRelationalAlgebraFrozenSet(names, {
        tuple(row[position[v]] for _, v in pattern.columns) for row in rows
    })


def _fetch_aggregation(relation, pattern):
    """The rows of the aggregation of *pattern* (``group``): the terms of
    the groups and those counted, by their text, are compared as here if
    all are IRIs or texts; else :class:`EndpointError`, and the rows are
    asked and aggregated here."""
    groups, counts = pattern.group
    keys = [f"?g{i}" for i in range(len(groups))]
    terms = [v for _, v in groups + counts]
    bindings, most = run_select(
        relation,
        lambda limit: PUSHED_AGGREGATION.format(
            columns=" ".join(keys + [
                f"(COUNT(DISTINCT STR({v})) AS ?c{i})"
                for i, (_, v) in enumerate(counts)
            ]),
            odd=" || ".join(NOT_ITS_TEXT.format(v=v) for v in terms),
            dataset=dataset_clause(relation), where=_where(pattern),
            group=" ".join(["GROUP BY"] * bool(groups) + [
                f"(STR({v}) AS {k})" for k, (_, v) in zip(keys, groups)
            ]),
            limit=limit,
        ),
    )
    if len(bindings) > most:
        raise QueryRefused(f"more than {most} groups (max_rows)")
    if any(
        "odd" not in row or term_value(term_of(row["odd"]))
        for row in bindings
        if all(term_value(term_of(row[f"c{i}"])) for i in range(len(counts)))
    ):  # a row of no count is no group, whatever its ?odd
        raise QueryRefused("a term that is neither an IRI nor a text")
    rows = {
        tuple(term_value(term_of(row[k[1:]])) for k in keys)
        + tuple(term_value(term_of(row[f"c{i}"])) for i in range(len(counts)))
        for row in bindings
    }
    return NamedRelationalAlgebraFrozenSet(
        [name for name, _ in groups + counts],
        {row for row in rows if all(row[len(keys):])},  # no group: no rows
    )


def _where(pattern: Pattern) -> str:
    """The graph pattern of *pattern*: its ``VALUES``, triples, ``FILTER``
    and ``MINUS`` clauses."""
    clauses = "".join(
        f"VALUES {v} {{ {iri} }} " for v, iri in sorted(set(pattern.values))
    )  # one per pair: SPARQL joins them, two conditions on a variable are
    # both to hold
    triples = "".join(f"{{ {block} }} " for block in pattern.blocks) + " ".join(
        " ".join(triple) + " ." for triple in pattern.triples
    )  # a template first: the search is what the other triples are asked of
    filters = ""
    inputs = set(pattern.inputs)
    for v, f, c in pattern.filters:
        if v in inputs:  # a text a template searches: Wikidata's service
            continue  # fails if it is filtered; the rows are, afterwards
        if isinstance(f, OfText):
            filters += _text_filter(pattern, v, f, c)
            continue
        if isinstance(c, OtherColumn):
            filters += _columns_filter(v, f, c)
            continue
        if type(c) not in PUSHED_LITERALS:
            continue
        datatype, value, comparisons = PUSHED_LITERALS[type(c)]
        if f not in comparisons:
            continue
        constant = literal_n3(rdflib.Literal(c))
        if constant is not None:
            filters += PUSHED_FILTER.format(
                v=v, datatype=datatype,
                value=value.format(v=v, datatype=datatype),
                operator=SPARQL_OPERATORS[f], constant=constant,
            )
    return clauses + triples + filters + "".join(
        f" MINUS {{ {_where(m)} }}" for m in pattern.minus
    )


def _text_filter(pattern: Pattern, v: str, f: OfText, c) -> str:
    """
    The ``FILTER`` of the condition *f* of the text of the variable *v*
    with the constant *c*, or none if SPARQL cannot judge it as Python
    does: that of the text of an IRI (``STR``) or of a literal that is a
    text, its value, never of another, whose value is not its text; a row
    it cannot judge is kept (``COALESCE``), and filtered afterwards.
    """
    lcase, ucase, strlen = (
        BUILTIN_SYMBOLS[name] for name in ("lcase", "ucase", "strlen")
    )
    if (lcase in f.functions or ucase in f.functions) and not f.loose:
        return ""  # the endpoints map the cases of some letters otherwise
    if strlen in f.functions:
        # its length is never less than Python's: only ``>`` selects more
        pushed = f.functions[-1] is strlen and f.test in (
            operator.gt, operator.ge
        ) and isinstance(c, (int, float)) and not isinstance(c, bool)
    else:
        pushed = isinstance(c, str) and not (
            f.test in COMPARISONS
            and f.test not in (operator.eq, operator.ne)
        )  # the order of texts is not the same at an endpoint
        if f.test is BUILTIN_SYMBOLS["regex"]:
            pushed = pushed and SAFE_REGEX.fullmatch(c) is not None
    constant = literal_n3(rdflib.Literal(c))
    if not pushed or constant is None:
        return ""
    text = f"STR({v})"
    for function in f.functions:
        text = f"{SPARQL_TEXT_FUNCTIONS[function]}({text})"
    if f.test in SPARQL_TEXT_PREDICATES:
        condition = f"{SPARQL_TEXT_PREDICATES[f.test]}({text}, {constant})"
    else:
        condition = f"{text} {SPARQL_OPERATORS[f.test]} {constant}"
    if not pattern.is_iri(v):
        condition = f"!(datatype({v}) IN ({TEXT_DATATYPES})) || {condition}"
    return f" FILTER(COALESCE({condition}, true))"


def _columns_filter(v: str, f, c: OtherColumn) -> str:
    """The ``FILTER`` of the comparison *f* of the variable *v* with
    another, of two integers as the rows are compared here; the rows of
    another datatype are kept, and compared afterwards."""
    return (
        f" FILTER(COALESCE(!(datatype({v}) = {INTEGER} && "
        f"datatype({c.variable}) = {INTEGER}) || "
        f"{v} {SPARQL_OPERATORS[f]} {c.variable}, true))"
    )
