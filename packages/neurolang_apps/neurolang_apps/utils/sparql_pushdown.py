"""
The push-down of the joins of live SPARQL relations: the relational algebra
plan of a rule body over the live relations of an endpoint, translated to
one ``SELECT DISTINCT`` (:class:`SparqlPattern`) and asked of it
(:func:`fetch_pattern`); what it cannot ask raises :class:`NotPushed`.
"""

import operator
from typing import NamedTuple

import rdflib
from neurolang.frontend.datalog.standard_syntax import OPERATOR
from nl_core.datalog.expression_processing import COMPARISONS
from nl_core.datalog.ontologies_parser import term_value, uniform_columns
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
from .sparql_endpoint import (
    EndpointError, LiveRelation, iri_n3, literal_n3, literals_n3,
    run_select, term_of, terms_n3,
)

#: What a join of live relations asks (:func:`fetch_pattern`).
PUSHED_QUERY = "SELECT DISTINCT {columns} WHERE {{ {where} }} LIMIT {limit}"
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


#: The ``FILTER`` of a builtin of a column (*test*, of its variables
#: ``{0}``...): a literal that is not a text passes, tested here only, as
#: does one whose test is an error.
PUSHED_TEST = (
    " FILTER(COALESCE({guard}{test}, true))"
)
#: A variable that is a literal of a datatype other than a text.
NOT_TEXT = (
    "isLiteral({v}) && !(datatype({v}) IN "
    f"({rdflib.XSD.string.n3()}, {rdflib.RDF.langString.n3()})) || "
)

#: What an aggregation asks (:func:`fetch_pattern`): the groups by the text
#: of their terms, the number of distinct texts of the terms counted, and
#: whether a term is neither an IRI nor a text (``{odd}``), whose value is
#: not its text: then the rows are asked and aggregated here.
PUSHED_AGGREGATION = (
    "SELECT {columns} (MAX(IF({odd}, 1, 0)) AS ?odd) WHERE {{ {where} }} "
    "{group} LIMIT {limit}"
)
#: A term whose value here is not its text (:func:`term_value`).
NOT_ITS_TEXT = "isBlank({v}) || " + NOT_TEXT[:-len(" || ")]

#: The types of the constants naming a column, by position or by name.
COLUMNS = (ColumnInt, ColumnStr)

#: A comparison of two variables (*a*, *b*), for the terms SPARQL compares
#: as the rows are compared here: integers by any comparison, IRIs and
#: texts with no language by ``!=`` (as by ``=``, a shared variable); the
#: others pass, compared here only, as do those whose comparison is an error.
PUSHED_COLUMNS = " FILTER(COALESCE(!({same}) || {a} {operator} {b}, true))"
#: The terms of *a* and *b* that SPARQL compares as here, by the comparison.
SAME_TERMS = {
    function: " || ".join(
        f"datatype({{a}}) = {datatype} && datatype({{b}}) = {datatype}"
        for datatype in [rdflib.XSD.integer.n3()]
        + ([rdflib.XSD.string.n3()] if function is operator.ne else [])
    ) + (" || isIRI({a}) && isIRI({b})" if function is operator.ne else "")
    for function in COMPARISONS if function is not operator.eq
}


class Column(str):
    """The variable a filter compares its variable with, in place of a
    constant (:meth:`SparqlPattern.comparison`)."""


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
    of properties declared ``owl:ObjectProperty`` (*iris*), and the
    ``FILTER`` of the string builtins of its filters (*tests*).
    """

    columns: tuple
    triples: tuple
    values: tuple = ()
    filters: tuple = ()
    named: bool = False
    merged: tuple = ()
    minus: tuple = ()
    iris: tuple = ()
    tests: tuple = ()  # (SPARQL with {0}.. for variables, the variables)
    group: tuple = ()  # the (name, variable) of the groups, of the counts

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
        literal (a subject, or the value of an owl:ObjectProperty), in the end (:func:`fetch_pattern`)."""
        def r(term):
            return new if term == old else term
        return Pattern(
            tuple((n, r(v)) for n, v in self.columns) if self.named
            else tuple(r(v) for v in self.columns),
            tuple(tuple(r(t) for t in triple) for triple in self.triples),
            tuple((r(v), i) for v, i in self.values),
            tuple((r(v), f, Column(r(c)) if isinstance(c, Column) else c)
                  for v, f, c in self.filters),
            self.named,
            tuple(r(v) for v in self.merged) + (new,),
            tuple(m.renamed(old, new) for m in self.minus),
            tuple(r(v) for v in self.iris),
            tuple((t, tuple(map(r, vs))) for t, vs in self.tests),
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

    def __init__(self, relations, languages=(), functions=None):
        from .engine_registry import builtin_function

        self.relations = relations
        self.languages = languages
        self.functions = {  # the SPARQL of each builtin, by its function
            builtin_function(name): sparql
            for name, sparql in (functions or {}).items()
        }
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
        iri = rdflib.URIRef(relation.iri).n3()
        triple = (columns[0], "a", iri) if relation.arity == 1 else (
            columns[0], iri, columns[1]
        )
        return Pattern(columns, (triple,), iris=columns[1:] if relation.iri_values else ())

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
        pattern = self.walk(projection.relation)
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
        Selection(..., FunctionApplication(Constant, (..., ...))),
        lambda selection: selection.formula.functor.value is eq_.value,
    )
    def selection(self, selection):
        pattern = self.walk(selection.relation)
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
        pattern = self.walk(selection.relation)
        column, constant = selection.formula.args
        variable = self._column(pattern, column)
        if constant.type in COLUMNS:  # of two columns, as a negation is not
            if self.negated:
                raise NotPushed("a comparison of two columns in a negation")
            constant = Constant(Column(self._column(pattern, constant)))
        elif pattern.is_iri(variable) and not isinstance(constant.value, str):
            # the atom refuses an IRI compared with a number
            raise NotPushed("a comparison of an IRI with a number")
        return pattern._replace(filters=pattern.filters + ((
            variable, selection.formula.functor.value, constant.value,
        ),))

    @add_match(
        Selection(..., FunctionApplication(Constant, (Constant, Constant))),
        lambda selection: callable(selection.formula.functor.value),
    )
    def function(self, selection):
        """A test of a column with a constant (``str_contains(s, 'x')``):
        the rows of the endpoint filtered afterwards, as a comparison that
        SPARQL does not compare is (:func:`fetch_pattern`), and by the
        endpoint too if the builtin has a SPARQL (``functions``)."""
        if self.negated:
            raise NotPushed("a function in a negation")
        pattern = self.walk(selection.relation)
        function = selection.formula.functor.value
        args = selection.formula.args
        columns = [a for a in args if a.type in COLUMNS]
        if len(columns) != 1:
            raise NotPushed("a function of no column, or of two")
        variable = self._column(pattern, columns[0])
        at = next(i for i, a in enumerate(args) if a.type in COLUMNS)

        def test(value, constant):
            return function(*(value if i == at else constant
                              for i in range(len(args))))
        constant = args[1 - at].value
        return self._tested(pattern, variable, test, constant,
                            self._sparql(function, args, variable))

    @add_match(
        Selection(..., FunctionApplication(Constant, (
            FunctionApplication(Constant, (Constant,)), Constant,
        ))),
        lambda selection: selection.formula.functor.value in COMPARISONS,
    )
    def compared_function(self, selection):
        """A comparison of a builtin of a column with a constant
        (``strlen(n) > 5``), filtered as :meth:`function`'s test."""
        if self.negated:
            raise NotPushed("a function in a negation")
        pattern = self.walk(selection.relation)
        compare = selection.formula.functor.value
        applied, constant = selection.formula.args
        (column,) = applied.args
        if column.type not in COLUMNS or constant.type in COLUMNS:
            raise NotPushed("a comparison of a function of no column")
        variable = self._column(pattern, column)
        function = applied.functor.value

        def test(value, constant):
            return compare(function(value), constant)
        sparql = self._sparql(function, applied.args, variable)
        literal = literal_n3(rdflib.Literal(constant.value))
        if sparql is not None and literal is not None and isinstance(
            constant.value, (int, float)
        ) and not isinstance(constant.value, bool) and compare in (
            operator.gt, operator.ge  # a length of UTF-16 units or bytes,
        ):  # as some endpoints count, is at least Python's: a superset
            sparql = (f"{sparql[0]} {SPARQL_OPERATORS[compare]} "
                      + literal.replace("{", "{{").replace("}", "}}"),
                      sparql[1])
        else:
            sparql = None
        return self._tested(pattern, variable, test, constant.value, sparql)

    def _sparql(self, function, args, variable):
        """The SPARQL of the builtin *function* of *args*, its column the
        text of *variable* (``{0}``), as ``functions`` writes it, and its
        variables; or None."""
        template = self.functions.get(function)
        rendered = []
        for arg in args:
            if arg.type in COLUMNS:
                rendered.append("STR({0})")
                continue
            literal = literal_n3(rdflib.Literal(arg.value))
            if template is None or literal is None:
                return None
            rendered.append(literal.replace("{", "{{").replace("}", "}}"))
        if template is None:
            return None
        return template.format(*rendered), (variable,)

    @staticmethod
    def _tested(pattern, variable, test, constant, sparql):
        """*pattern* whose rows *test* filters, by *variable* and
        *constant*, here, and at the endpoint by *sparql* if not None."""
        return pattern._replace(
            filters=pattern.filters + ((variable, test, constant),),
            tests=pattern.tests + ((() if sparql is None else (sparql,))),
        )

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
                joined.tests + pattern.tests,
            )
            if joined.group or pattern.group:
                raise NotPushed("a join of an aggregation")
            for i, (name, _) in enumerate(pattern.columns):
                left = dict(both.columns[:size]).get(name)
                right = both.columns[size + i][1]
                if left is not None and left != right:
                    if not (joined.is_iri(left)
                            and pattern.is_iri(pattern.columns[i][1])):
                        raise NotPushed("a join on a column that may hold "
                                        "a literal")
                    both = both.renamed(right, left)
            joined = both._replace(
                columns=tuple(dict(both.columns).items())
            )
        return joined

    @add_match(Difference, _negated)
    def difference(self, difference):
        left = self.walk(difference.relation_left)
        self.negated = True
        try:
            right = self.walk(difference.relation_right)
        finally:
            self.negated = False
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
        if self.negated or not pattern.named or pattern.tests or not all(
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
    if pattern.group:
        return _fetch_aggregation(relation, pattern)
    names = [name for name, _ in pattern.columns]
    if not names or not all(map(pattern.is_iri, pattern.merged)):
        raise NotPushed("nothing to select, or a join on a column that may "
                        "hold a literal")
    variables = list(dict.fromkeys(
        [v for _, v in pattern.columns] + [v for v, _, _ in pattern.filters]
        + [c for _, _, c in pattern.filters if isinstance(c, Column)]
    ))
    bindings, most = run_select(
        relation,
        lambda limit: PUSHED_QUERY.format(
            columns=" ".join(variables), where=_where(pattern),
            limit=limit,
        ),
    )
    if len(bindings) > most:  # each atom may still be within the cap
        raise EndpointError(f"more than {most} rows (max_rows)")
    rows = uniform_columns({
        tuple(term_value(term_of(row[v[1:]])) for v in variables)
        for row in bindings
    })
    position = {v: i for i, v in enumerate(variables)}
    rows = {
        row for row in rows
        if all(f(row[position[v]], row[position[c]] if isinstance(
            c, Column
        ) else c) for v, f, c in pattern.filters)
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
    bindings, most = run_select(relation, lambda limit: PUSHED_AGGREGATION.format(
        columns=" ".join(keys + [
            f"(COUNT(DISTINCT STR({v})) AS ?c{i})"
            for i, (_, v) in enumerate(counts)
        ]),
        odd=" || ".join(NOT_ITS_TEXT.format(v=v) for v in terms),
        where=_where(pattern),
        group=" ".join(["GROUP BY"] * bool(groups) + [
            f"(STR({v}) AS {k})" for k, (_, v) in zip(keys, groups)
        ]),
        limit=limit,
    ))
    if len(bindings) > most:
        raise EndpointError(f"more than {most} groups (max_rows)")
    if any(term_value(term_of(row["odd"])) for row in bindings if "odd" in row):
        raise EndpointError("a term that is neither an IRI nor a text")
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
    triples = " ".join(" ".join(triple) + " ." for triple in pattern.triples)
    filters = ""
    for v, f, c in pattern.filters:
        if isinstance(c, Column) and f in SAME_TERMS:
            filters += PUSHED_COLUMNS.format(
                same=SAME_TERMS[f].format(a=v, b=c), a=v, b=c,
                operator=SPARQL_OPERATORS[f],
            )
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
    for test, variables in pattern.tests:
        filters += PUSHED_TEST.format(
            guard="".join(NOT_TEXT.format(v=v) for v in variables),
            test=test.format(*variables),
        )
    return clauses + triples + filters + "".join(
        f" MINUS {{ {_where(m)} }}" for m in pattern.minus
    )
