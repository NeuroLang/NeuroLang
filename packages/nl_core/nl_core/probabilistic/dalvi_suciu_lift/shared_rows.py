"""Plans of the events, all or at least `k` of them, that depend on each
other by the uncertain rows they share only, see *Events sharing rows* in
doc/probabilistic_lifting.rst."""
from collections import Counter
from itertools import chain

from ... import relational_algebra_provenance as rap
from nl_expr.config import config
from nl_expr.expressions import Symbol
from nl_expr.logic import Conjunction, Disjunction, Implication, Negation
from nl_expr.logic.expression_processing import (
    ExtractExistentialPrefix,
    extract_conjuncts,
    extract_functors,
    extract_logic_free_variables,
    have_the_same_free_variables,
)
from nl_expr.logic.transformations import convert_to_pnf_with_dnf_matrix
from nl_expr.expression_walker import expression_iterator
from ...relational_algebra import str2columnstr_constant
from ..probabilistic_ra_utils import (
    extract_deterministic_symbols,
    is_atom_a_deterministic_relation,
)
from ..transforms import add_existentials_except, unify_existential_variables

from .. import dalvi_suciu_lift as _package
from .at_least import _at_least_copies
from .helpers import PQD
from .separators import _deterministic_relation, _separates


def conjunction_sharing_rows_plan(conjunction, symbol_table):
    """Plan for `∃z ∃Y_1 (C(z) ∧ θ_1(z, Y_1)) ∧ … ∧ ∃z ∃Y_n (C(z) ∧
    θ_n(z, Y_n))`, conjunctions of atoms, `z` separating their union, and
    `C`, `θ_1`, …, `θ_n` sharing no probabilistic relation, or None: given
    the rows of `C(z)`, the `n` events are independent."""
    formulas = conjunction.formulas
    if (
        _too_many(len(formulas)) or
        not have_the_same_free_variables(formulas) or
        _has_negation_or_disjunction(conjunction)
    ):
        return None
    variables, matrix = ExtractExistentialPrefix().walk(
        convert_to_pnf_with_dnf_matrix(
            unify_existential_variables(Disjunction(formulas))
        )
    )
    if not (
        isinstance(matrix, Disjunction) and
        len(matrix.formulas) == len(formulas)
    ):
        return None
    events = [extract_conjuncts(formula) for formula in matrix.formulas]
    common = set.intersection(*map(set, events))
    for z in sorted(variables, key=lambda v: v.name):
        if not _separates(z, matrix, symbol_table):
            continue
        split = [
            _split_connected(
                event, set(event) - common, set(variables) - {z}
            ) for event in events
        ]
        if len({frozenset(shared) for _, shared in split}) == 1:
            return _shared_rows_plan(
                split[0][1], [theta for theta, _ in split], z, None,
                len(formulas), extract_logic_free_variables(conjunction),
                symbol_table
            )
    return None


def at_least_sharing_rows_plan(rule, symbol_table):
    """Plan for the query of `_at_least_plan` when a variable `z` of `Y`,
    rather than `x`, separates `∃x ∃Y ψ(x, Y)`, and `ψ(x, Y)`, without
    negation or disjunction, is `C(z) ∧ θ(x, z, Y')`, without a common
    probabilistic relation, `x` separating `∃x ∃Y' θ(x, z, Y')`, or None:
    given the rows of `C(z)`, the events of the values of `x` are
    independent. These are at most those of a deterministic atom of `θ`."""
    parsed = _at_least_copies(rule.antecedent)
    if parsed is None:
        return None
    xs, ((x, ys, atoms), *_), outside = parsed
    if outside:
        return None
    formula = Conjunction(atoms)
    if _has_negation_or_disjunction(formula):
        return None
    for z in sorted(ys, key=lambda v: v.name):
        if not _separates(z, formula, symbol_table):
            continue
        theta, shared = _split_connected(
            atoms, {
                atom for atom in atoms
                if x in extract_logic_free_variables(atom)
            }, ys - {z}
        )
        if (
            _separates(x, Conjunction(theta), symbol_table) and
            not _too_many(_number_of_values(x, theta, symbol_table))
        ):
            return _shared_rows_plan(
                shared, [theta], z, x, len(xs),
                extract_logic_free_variables(formula) - ys - {x},
                symbol_table
            )
    return None


def _has_negation_or_disjunction(formula):
    return any(
        isinstance(e, (Disjunction, Negation))
        for _, e in expression_iterator(formula)
    )


def _too_many(events):
    return events > config.getint(
        "PROBABILISTIC_SOLVER", "max_events_sharing_rows"
    )


def _number_of_values(variable, atoms, symbol_table):
    """The least number of values of *variable* in the deterministic
    *atoms*, infinite without any."""
    return min((
        len(relation.projection(
            relation.columns[atom.args.index(variable)]
        ))
        for atom in atoms
        if is_atom_a_deterministic_relation(atom, symbol_table) and
        variable in atom.args
        for relation in (_deterministic_relation(atom, symbol_table),)
    ), default=float("inf"))


def _split_connected(atoms, seeds, variables):
    """The *atoms* connected to the *seeds* by the *variables*, and the
    others."""
    connected = set(seeds)
    reached = None
    while reached != connected:
        reached = set(connected)
        bound = variables & extract_logic_free_variables(
            Conjunction(tuple(reached))
        )
        connected |= {
            atom for atom in atoms
            if not bound.isdisjoint(extract_logic_free_variables(atom))
        }
    return tuple(
        tuple(atom for atom in atoms if (atom in connected) == inside)
        for inside in (True, False)
    )


def _shared_rows_plan(
    shared, events, z, x, k, free_variables, symbol_table
):
    """`SharedRowsProjection` of the plans of the conjunctions of the atoms
    *shared* and of those of the *events*, or None if one has none, two
    have a common probabilistic relation, or one is not lifted."""
    parts = [Conjunction(part) for part in (shared, *events)]
    if not all(part.formulas for part in parts):
        return None
    probabilistic = Counter(chain.from_iterable(
        extract_functors(part) -
        extract_deterministic_symbols(part, symbol_table)
        for part in parts
    ))
    if any(count > 1 for count in probabilistic.values()):
        return None
    kept = free_variables | {z, x}
    rules = []
    for part in parts:
        head = extract_logic_free_variables(part) & kept
        rules.append(Implication(
            Symbol.fresh()(*sorted(head, key=lambda v: v.name)),
            PQD.walk(add_existentials_except(part, head))
        ))
    plans = _package._lift_pure(rules, symbol_table)
    if plans is None:
        return None
    return rap.SharedRowsProjection(
        plans,
        tuple(
            str2columnstr_constant(v.name)
            for v in sorted(free_variables, key=lambda v: v.name)
        ),
        str2columnstr_constant(z.name),
        None if x is None else str2columnstr_constant(x.name),
        k
    )
