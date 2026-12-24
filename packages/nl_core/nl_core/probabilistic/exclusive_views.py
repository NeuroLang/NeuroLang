"""
Intensional predicates planned as probabilistic choices of their lifted
marginals: an *exclusive* predicate, at most one of whose tuples is true in
every world, whose probabilistic relations no other atom of the query
uses, is independent of the rest of the query, and its tuples are
distributed as those of a probabilistic choice with the same marginals.

`program_with_merged_rules` is the other rewriting of the program of a
query: one rule for the rules which only differ by a constant.
"""
import typing

from nl_expr.exceptions import UnsupportedSolverError
from nl_expr.expressions import Constant, Symbol
from nl_expr.expression_walker import ReplaceExpressionWalker
from nl_expr.logic import TRUE, Implication, Negation
from nl_expr.logic.expression_processing import extract_conjuncts

from .expression_processing import MergeRulesOfConstants, are_exclusive
from ..datalog.basic_representation import UnionOfConjunctiveQueries
from ..datalog.expression_processing import (
    defining_rules,
    extract_logic_atoms,
    extract_logic_predicates,
    is_ground_predicate,
    reachable_code,
)


def _program_with(program, relations, choices=(), fixed=()):
    """A copy of `program`, whose symbol table holds the `relations` (a
    dictionary of symbols and constants) instead of those of the same
    symbols: the `choices` of them are probabilistic choices, and the `fixed`
    ones are not."""
    copy = type(program)()
    for symbol, value in program.symbol_table.items():
        if symbol not in relations:
            copy.symbol_table[symbol] = value
    for symbol, relation in relations.items():
        copy.symbol_table[symbol.cast(relation.type)] = relation
    for symbol in choices:
        copy._register_prob_pred_symb_set_symb(
            symbol, copy.pchoice_pred_symb_set_symb
        )
    if fixed:
        copy.symbol_table[copy.pchoice_pred_symb_set_symb] = Constant[
            typing.AbstractSet
        ](copy.pchoice_pred_symbs - set(fixed))
    return copy


def program_with_merged_rules(query, program):
    """`program` where the rules reached from `query` which only differ by
    a constant are one rule (`MergeRulesOfConstants`), with whether each
    predicate so rewritten is left with a single rule, or None if there are
    no such rules."""
    idb = program.intensional_database()
    reached = reachable_code(defining_rules(
        [atom.functor for atom in extract_logic_atoms(query.antecedent)],
        program
    ), program)
    merger = MergeRulesOfConstants()
    merged = {}
    for symbol in {rule.consequent.functor for rule in reached.formulas}:
        union = merger.walk(idb[symbol])
        if union is not idb[symbol]:
            merged[symbol] = union
    if not merged:
        return None
    copy = _program_with(program, {
        relation: _relation(program, [(c.value,) for c in constants])
        for constants, relation in merger.relations.items()
    })
    for symbol, union in merged.items():
        copy.symbol_table[symbol.cast(UnionOfConjunctiveQueries)] = union
    return copy, all(len(union.formulas) == 1 for union in merged.values())


def program_with_exclusive_views(query, program, solve):
    """`program` with the predicates of `exclusive_views` of `query`
    replaced by the choices of their marginals, computed by `solve` (a
    lifted solver, which declines a view by raising), or `program` itself
    if there are none."""
    views = {}
    for symbol in exclusive_views(query, program):
        variables = tuple(Symbol.fresh() for _ in _head_args(symbol, program))
        try:
            marginals = solve(
                Implication(Symbol.fresh()(*variables), symbol(*variables)),
                program
            )
        except UnsupportedSolverError:
            continue
        relation = marginals.relation.value.projection(
            marginals.provenance_column.value,
            *(variable.name for variable in variables)
        )
        rows = [tuple(row) for row in relation.to_unnamed()]
        if rows:
            views[symbol] = _relation(program, rows)
    return _program_with(program, views, views) if views else program


def exclusive_views(query, program):
    """The intensional predicates, reached from the atoms of the body of
    `query` through the rules of `program`, which are exclusive
    (`is_exclusive`) and use no probabilistic relation that the rest of
    the query, reached without going through them, uses. A predicate
    below a view is not one, nor that of a body which is a single atom,
    whose marginals are those of the query. None when the query or a rule
    reached has a negation: a view is a choice whose tuples may all be
    false, which ¬C(u) ≡ ∃f C(f) ∧ f ≠ u does not allow."""
    idb = program.intensional_database()
    atoms = extract_logic_atoms(query.antecedent)
    top = {atom.functor for atom in atoms if atom.functor in idb}
    code = reachable_code(_rules_of(top), program)
    if any(
        isinstance(formula, Negation)
        for rule in (query,) + tuple(code.formulas)
        for formula in extract_logic_predicates(rule.antecedent)
    ):
        return set()
    probabilistic = (
        set(program.pchoice_pred_symbs) | set(program.pfact_pred_symbs)
    )
    direct = {atom.functor for atom in atoms} & probabilistic
    marginal = getattr(query.antecedent, "functor", None)
    exclusive = {}
    views = set()
    reached = set()
    to_reach = []

    def visit(symbol):
        if symbol in reached or symbol not in idb:
            return
        reached.add(symbol)
        if symbol != marginal and is_exclusive(
            symbol, program, exclusive
        ) and _relations({symbol}, program, probabilistic).isdisjoint(
            direct | _relations(top - {symbol}, _without(program, symbol),
                                probabilistic)
        ):
            views.add(symbol)
        else:
            to_reach.append(symbol)

    for symbol in top:
        visit(symbol)
    while to_reach:
        for rule in idb[to_reach.pop()].formulas:
            for atom in extract_logic_atoms(rule.antecedent):
                visit(atom.functor)
    return views


def is_exclusive(symbol, program, known):
    """Whether at most one tuple of `symbol` is true in every world: it
    is a probabilistic choice, a relation of at most one tuple, or an
    intensional predicate each of whose
    rules has every variable of its head in a positive conjunct of an
    exclusive relation, and any two of whose rules have positive
    conjuncts of the same exclusive relation with different constants at
    a position. `known` caches the predicates decided."""
    if symbol in program.pchoice_pred_symbs:
        return True
    idb = program.intensional_database()
    if symbol not in idb:
        relation = program.extensional_database().get(symbol)
        return relation is not None and len(relation.value) <= 1
    if symbol not in known:
        known[symbol] = False  # a recursive rule is not looked into
        rules = idb[symbol].formulas
        exclusive_atoms = [
            [
                formula for formula in extract_conjuncts(rule.antecedent)
                if getattr(formula, "functor", None) is not None
                and is_exclusive(formula.functor, program, known)
            ]
            for rule in rules
        ]
        known[symbol] = all(
            {
                arg for arg in rule.consequent.args if isinstance(arg, Symbol)
            } <= {
                arg for atom in atoms for arg in atom.args
                if isinstance(arg, Symbol)
            }
            for rule, atoms in zip(rules, exclusive_atoms)
        ) and all(
            are_exclusive(exclusive_atoms[i], exclusive_atoms[j])
            for i in range(len(rules)) for j in range(i + 1, len(rules))
        )
    return known[symbol]


def _rules_of(symbols):
    return [Implication(symbol(), TRUE) for symbol in symbols]


def _relations(symbols, program, probabilistic):
    """The probabilistic relations the predicates `symbols` use through
    the rules of `program`."""
    return {
        atom.functor
        for rule in reachable_code(_rules_of(symbols), program).formulas
        for atom in extract_logic_atoms(rule.antecedent)
    } & probabilistic


def _without(program, symbol):
    """`program` without the rules of `symbol`."""
    return _program_with(program, {symbol: Constant[typing.AbstractSet](set())})


def _head_args(symbol, program):
    return program.intensional_database()[symbol].formulas[0].consequent.args


def given_an_asserted_choice(query, program):
    """`query` and `program` conditioned on a ground atom C(ā), a conjunct
    of the body of `query`, of a choice C of `program` with more than one
    tuple: C is the deterministic relation of ā, and the atom that of a
    fresh choice of the single tuple ā, with the probability of C(ā), so
    that P[C(ā) ∧ ψ] = P[C(ā)] P[ψ | C(ā)] is unchanged. None if there is
    no such atom."""
    choices = program.probabilistic_choices()
    for atom in extract_conjuncts(query.antecedent):
        symbol = getattr(atom, "functor", None)
        if symbol not in choices or not is_ground_predicate(atom):
            continue
        tuple_ = tuple(arg.value for arg in atom.args)
        rows = {
            tuple(row[1:]): row[0]
            for row in _rows(choices[symbol].value)
        }
        if len(rows) < 2 or tuple_ not in rows:
            continue
        fresh = Symbol.fresh()
        conditioned = _program_with(
            program,
            {
                fresh: _relation(program, [(rows[tuple_],) + tuple_]),
                symbol: _relation(program, [tuple_]),
            },
            choices=(fresh,), fixed=(symbol,)
        )
        return ReplaceExpressionWalker({atom: fresh(*atom.args)}).walk(
            query
        ), conditioned
    return None


def _rows(relation):
    if hasattr(relation, "unwrap"):
        relation = relation.unwrap()
    return [tuple(row) for row in relation]


def _relation(program, rows):
    type_, rows = program.infer_iterable_type(rows)
    return Constant[typing.AbstractSet[type_]](
        program.new_set(rows), auto_infer_type=False, verify_type=False
    )
