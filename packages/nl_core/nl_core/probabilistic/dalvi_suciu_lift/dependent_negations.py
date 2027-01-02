import operator
import functools
from contextlib import suppress
from itertools import chain

from ... import relational_algebra_provenance as rap
from ...datalog.expression_processing import flatten_query
from ...datalog.range_restriction import binds_its_variables, bound_variables
from nl_expr.config import config
from nl_expr.exceptions import (
    NonLiftableException,
    UnsupportedSolverError,
)
from nl_expr.expression_walker import (
    PatternWalker,
    ReplaceVariables,
    add_match,
)
from nl_expr.expressions import Constant, FunctionApplication, Symbol
from nl_expr.logic import (
    Conjunction,
    FALSE,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
)
from nl_expr.logic.expression_processing import (
    ExtractConjunctAtoms,
    ExtractExistentialPrefix,
    extract_conjuncts,
    extract_functors,
    extract_logic_atoms,
    extract_logic_free_variables,
    have_the_same_free_variables,
    is_existential_conjunct,
    union_has_the_same_columns,
)
from ...relational_algebra import str2columnstr_constant
from ...relational_algebra.optimisers import join_in_chunks
from nl_expr.utils.orderedset import OrderedSet
from nl_expr.logic.transformations import (
    existential_variables_and_body,
    is_negation,
)
from ..count_comparison import (
    comparison_events,
    comparison_groups,
    comparison_result,
)
from ..expression_processing import STRICT_COMPARISONS, is_comparison
from ..probabilistic_ra_utils import (
    NonLiftable,
    extract_deterministic_symbols,
    generate_probabilistic_symbol_table_for_query,
    is_atom_a_deterministic_relation,
    is_atom_a_probabilistic_choice_relation,
)
from ..non_repeating_lift import select_comparisons
from ..shattering import GT, LT, NE
from ..transforms import add_existentials_except, convert_rule_to_ucq

from .. import dalvi_suciu_lift as _package
from .at_least import _at_least_copies
from .choices import _materialised_atom
from .connected_components import (
    args_co_occurence_graph,
    connected_components,
    symbol_connected_components,
)
from .helpers import MNTA, MQU, PQD, RTO
from .query_checks import (
    _verify_that_the_query_has_one_quantifier,
    _verify_that_the_query_is_unate,
)
from .separators import _is_separator_variable, _separates


# For an order comparison, the comparison `w ⊲ v` of `_extremum_conjunct`
# when `v` is its first, or second, argument: `<` for the least value of
# `v`, `>` for the greatest.
ORDER_SIDES = {
    operator.lt: (LT, GT), operator.le: (LT, GT),
    operator.gt: (GT, LT), operator.ge: (GT, LT),
}


def lift_with_dependent_negations(rule, symbol_table, check=False):
    """Lift a shattered rule whose negated conjuncts can share
    probabilistic symbols with the rest of the rule.

    A negated conjunct `¬N` sharing no probabilistic symbol with the rest
    `A` of the rule is left to `dalvi_suciu_lift`, which lifts the
    query as P[A] (1 - P[N]), as `A` and `N` are independent: the query
    is liftable when `A` and `N` are, see Fink & Olteanu [1] for queries
    with negation without repeated relations. Otherwise, if the shared
    relations are tuple-independent, `free_variable_shattering_plan`
    and `negation_subtraction_plan` are tried in turn. They are sound
    but not known to be complete. Shared probabilistic choices are not
    supported, as the queries these rules build would conjoin atoms of
    the same choice relation, which the choice optimisations applied
    before shattering expect to have unified. Comparisons are supported
    within existential conjuncts, possibly negated, by
    `comparison_conjunct_plan`.

    [1] Fink, R. & Olteanu, D. Dichotomies for queries with negation in
    probabilistic databases. ACM TODS 41, 1–47 (2016).

    Parameters
    ----------
    rule : Implication
        shattered and ranked rule.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols
    check : bool
        whether to apply the unate check, if enabled, before lifting
        a query with `dalvi_suciu_lift`.

    Returns
    -------
    RelationalAlgebraOperation
        lifted plan, possibly containing `NonLiftable` nodes.
    """
    try:
        plan = _lift_with_dependent_negations(rule, symbol_table, check)
    except NonLiftableException:
        projected_plan = projection_plan(rule, symbol_table)
        if projected_plan is None:
            raise
        return projected_plan
    if not _package.is_pure_lifted_plan(plan):
        projected_plan = projection_plan(rule, symbol_table)
        if projected_plan is not None:
            return projected_plan
    return plan


def _lift_with_dependent_negations(rule, symbol_table, check):
    consequent, antecedent = rule.unapply()
    antecedent = RTO.walk(antecedent)
    comparisons = tuple(
        f for f in extract_conjuncts(antecedent) if is_comparison(f)
    )
    if comparisons:
        # Comparisons of free variables select the answers of the rest,
        # if the rest has them.
        rest = RTO.walk(Conjunction(tuple(
            f for f in extract_conjuncts(antecedent) if f not in comparisons
        )))
        if not extract_logic_free_variables(Conjunction(comparisons)) <= (
            extract_logic_free_variables(rest)
        ):
            return NonLiftable(antecedent)
        plan = lift_with_dependent_negations(
            Implication(consequent, rest), symbol_table, check
        )
        return select_comparisons(plan, comparisons)
    if any(is_comparison(atom) for atom in extract_logic_atoms(antecedent)):
        split = _split_comparison_conjunct(antecedent)
        if split is not None:
            plan = comparison_conjunct_plan(
                consequent, *split, symbol_table
            )
            if plan is not None:
                return plan
        return NonLiftable(antecedent)

    split = _split_dependent_conjunct(antecedent, Negation, symbol_table)
    if split is None:
        rule = Implication(consequent, antecedent)
        if check and config.get_probabilistic_solver_check_unate():
            _verify_that_the_query_has_one_quantifier(rule)
            _verify_that_the_query_is_unate(rule, symbol_table)
        # before the conjunctive normal form, which multiplies the disjuncts
        with suppress(NonLiftableException):
            plan = _independent_disjunction_plan(rule, symbol_table)
            if plan is not None:
                return plan
        ucq_rule = MNTA.walk(MQU.walk(convert_rule_to_ucq(rule)))
        plan = _package.dalvi_suciu_lift(ucq_rule, symbol_table)
        if not _package.is_pure_lifted_plan(plan):
            shattered_plan = existential_shattering_plan(
                consequent, antecedent, symbol_table
            )
            if shattered_plan is not None:
                plan = shattered_plan
        return plan

    remainder, negation = split
    negated_formula = negation.formula
    if _shares_a_choice_relation(negated_formula, remainder, symbol_table):
        return NonLiftable(antecedent)
    for plan_rule in (
        free_variable_shattering_plan, negation_subtraction_plan
    ):
        plan = plan_rule(consequent, remainder, negated_formula, symbol_table)
        if plan is not None:
            return plan
    return NonLiftable(antecedent)


def existential_shattering_plan(consequent, antecedent, symbol_table):
    """Plan for a conjunction `A ∧ ∃t ψ(t)` where `∃t ψ(t)` shares
    probabilistic symbols with `A`, as P[A] - P[A ∧ ¬∃t ψ(t)], which
    is sound for any `A` and `ψ`. The latter is planned with
    `free_variable_shattering_plan`.

    Parameters
    ----------
    consequent : FunctionApplication
        head of the rule.
    antecedent : LogicExpression
        body of the rule.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if the rule does not apply.
    """
    split = _split_dependent_conjunct(
        antecedent, ExistentialPredicate, symbol_table
    )
    if split is None:
        return None
    remainder, existential = split
    if _shares_a_choice_relation(existential, remainder, symbol_table):
        return None
    negation_plan = free_variable_shattering_plan(
        consequent, remainder, existential, symbol_table
    )
    if negation_plan is None:
        return None
    plans = _lift_pure((Implication(consequent, remainder),), symbol_table)
    if plans is None:
        return None
    return rap.Subtraction(plans[0], negation_plan)


def projection_plan(rule, symbol_table):
    """Plan for `∃X φ`, projecting the plan of `φ`, lifted with every rule,
    on variables of `X` made free, when their events are mutually
    exclusive or independent:

    * `C(ū) ∧ φ'` with `C` a probabilistic choice whose atom `C(ū)` has
      variables `X'` of `X` and which occurs nowhere else: two values of
      `X'` give two tuples of `C`, at most one of which is true, so the
      events are mutually exclusive, and the plan is the disjoint
      projection of `lift(C(ū) ∧ ∃(X - X') φ')`;
    * `A ∧ ψ`, with `A` the conjuncts without variables of `X` and `ψ`
      sharing no probabilistic relation with `A`, and `v` a separator
      variable of `∃(X - {v}) ψ`: the events of different values of `v`
      have different tuples, and the plan is
      `lift(A) ⋈ ind-π(lift(∃(X - {v}) ψ))`;
    * `R(ū) ∧ ¬∃w (R(ū[w/v]) ∧ w ≠ v) ∧ φ'`, `v` being the only variable
      of `X` in `R(ū)`: the event of a value `a` of `v` has `R(ū[a/v])`
      and that of `b ≠ a` has not, so the events are mutually exclusive,
      and the plan is the disjoint projection of `lift(∃(X - {v}) φ)`.

    `_at_least_plan`, `at_least_sharing_rows_plan` and
    `_independent_disjunction_plan` are tried last.

    Parameters
    ----------
    rule : Implication
        rule to plan.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if no projection applies.
    """
    plan = _disjoint_projection_plan(rule, symbol_table)
    if plan is None:
        plan = _separator_projection_plan(rule, symbol_table)
    if plan is None:
        plan = _at_least_plan(rule, symbol_table)
    if plan is None:
        plan = _package.at_least_sharing_rows_plan(rule, symbol_table)
    if plan is None:
        plan = _independent_disjunction_plan(rule, symbol_table)
    return plan


def _independent_disjunction_plan(rule, symbol_table):
    """Plan for a disjunction whose disjuncts split into components with
    no probabilistic relation in common, the independent union of the
    plans of the components, each lifted with every rule, such as
    `_at_least_plan`, which `dalvi_suciu_lift` does not try."""
    antecedent = RTO.walk(rule.antecedent)
    if not (
        isinstance(antecedent, Disjunction) and
        union_has_the_same_columns(antecedent)
    ):
        return None
    components = symbol_connected_components(
        antecedent, extract_deterministic_symbols(antecedent, symbol_table)
    )
    if len(components) < 2 or any(map(is_negation, components)):
        return None
    plans = _lift_pure(tuple(
        Implication(rule.consequent, component) for component in components
    ), symbol_table)
    return None if plans is None else join_in_chunks(plans, rap.Union)


def _at_least_plan(rule, symbol_table):
    """Plan for `∃x_1 … ∃x_k ∃Y_1 … ∃Y_k (A ∧ ψ(x_1, Y_1) ∧ … ∧
    ψ(x_k, Y_k) ∧ c)`, the copies `ψ(x_i, Y_i)` being the same conjuncts up
    to the renaming of `x` and of its own variables `Y`, `x` separating
    `∃x ∃Y ψ(x, Y)`, `A` the closed conjuncts sharing no relation with
    `ψ`, and `c` one strict comparison of each
    pair of the `x_i`, satisfied by some order of them: `A` holds and
    `∃Y ψ(a, Y)` holds for at least `k` values `a` of `x`, the events of
    different values being independent, so that the probability is that
    of `A` and the tail of the Poisson-binomial distribution of the
    probabilities of the values. It is that of the separator projection
    of `A ∧ ∃x ∃Y ψ(x, Y)`, with the projection `ThresholdProjection` for
    `k`."""
    parsed = _at_least_copies(rule.antecedent)
    if parsed is None:
        return None
    xs, copies, outside = parsed
    x, ys, atoms = copies[0]
    quantified = {x} | ys
    formula = Conjunction(outside + atoms)
    return _separator_projection_plan(
        Implication(rule.consequent, add_existentials_except(
            formula, extract_logic_free_variables(formula) - quantified
        )),
        symbol_table, functools.partial(rap.ThresholdProjection, k=len(xs)),
        {x}
    )


def counted_disjunction(head, formula):
    """The variables `x_1, …, x_k` of `formula`, whose free variables
    other than those of `head` are existential, and the variable and atoms
    of one copy, if it is `_at_least_plan`'s query with no atom outside
    the copies and a disjunction in each of them, or None."""
    parsed = _at_least_copies(add_existentials_except(
        formula,
        {arg for arg in head.args if isinstance(arg, Symbol)}
    ))
    if parsed is None:
        return None
    xs, ((x, _, atoms), *_), outside = parsed
    if outside or not any(isinstance(atom, Disjunction) for atom in atoms):
        return None
    return xs, x, Conjunction(atoms)


def counted_disjunction_plan(query, lift):
    """`_at_least_plan` of a `query` whose copies `ψ(x_i, Y_i)` have a
    disjunction, before its normal forms, which multiply the disjunctions
    of the copies: `lift` plans the one copy `∃Y ψ(x, Y)`, `x` free, with
    its symbol table and the query planned, and `ThresholdProjection`
    keeps at least `k` of the values of `x`. None if `query` is not such a
    count, `x` does not separate `ψ`, or the copy is not lifted."""
    counted = counted_disjunction(query.consequent, query.antecedent)
    if counted is None:
        return None
    xs, x, event = counted
    head = dict.fromkeys(
        arg for arg in query.consequent.args if isinstance(arg, Symbol)
    )
    copy = Implication(Symbol.fresh()(*head, x), event)
    try:
        plan, symbol_table, planned = lift(copy)
    except UnsupportedSolverError:
        return None
    if not (
        plan is not None and _package.is_pure_lifted_plan(plan) and
        planned.consequent == copy.consequent and
        _separates(x, event, symbol_table)
    ):
        return None
    columns = tuple(str2columnstr_constant(v.name) for v in head)
    return (
        rap.ThresholdProjection(plan, columns, len(xs)),
        symbol_table,
        Implication(query.consequent, planned.antecedent),
    )


def solve_independent_counts(query, cpl_program, succ_solver):
    """
    The probability of ``COUNT(x; a) θ COUNT(y; b)`` when all the events,
    one for each value of ``x`` and of ``y``, are independent: ``x``
    separates ``a`` and ``y`` separates ``b``, and no tuple is of both.
    Each event is then lifted on its own, by ``succ_solver``, and the
    distribution of the difference of the counts is the convolution of
    those of the events. What else must hold, as the atoms of magic sets,
    is deterministic: it gives the groups. Raises ``UnsupportedSolverError``
    otherwise.
    """
    events, signs = comparison_events(query)
    if not _events_are_independent(events, cpl_program):
        raise NonLiftableException(
            "The comparison of two counts is lifted only when the events "
            "counted are independent, and what else is known certain"
        )
    rows = []
    for event in events:
        solution = succ_solver(event, cpl_program)
        column = solution.provenance_column.value
        frame = solution.relation.value.as_pandas_dataframe()
        # a tuple of probability 0 does not exist: it gives no group
        rows.append([
            (row, row[column])
            for row in frame.to_dict("records") if row[column] > 0
        ])
    groups = [
        (values, [
            # the differences 0 and 1 of an event of the first count, -1
            # and 0 of one of the second
            (min(sign, 0), (1 - p, p) if sign > 0 else (p, 1 - p))
            for probabilities, sign in zip(of_events, signs[:2])
            for p in probabilities
        ])
        for values, of_events in comparison_groups(query, events, rows)
        # a group where the certain event does not hold has no row
        if all(
            held for held, sign in zip(of_events, signs) if sign is None
        )
    ]
    return comparison_result(query, groups)


def _events_are_independent(events, cpl_program):
    """Whether the rows of the two rules of *events* of the counts, the last
    argument of each head being the counted value, are independent events:
    those of one have tuples of their own for each value, and no two atoms
    of a relation, one of each, can be the same tuple. Those of a third one
    must be certain."""
    tuples = []
    for i, event in enumerate(events):
        formula = flatten_query(event.antecedent, cpl_program)
        if formula == FALSE:
            tuples.append(())
            continue
        symbol_table = generate_probabilistic_symbol_table_for_query(
            cpl_program, formula
        )
        if i < 2 and not _separates(
            event.consequent.args[-1], formula, symbol_table
        ):
            return False
        tuples.append([
            atom for atom in extract_logic_atoms(formula)
            if isinstance(atom.functor, Symbol) and
            not is_atom_a_deterministic_relation(atom, symbol_table)
        ])
    first, second, *rest = tuples
    return not any(rest) and all(
        any(
            isinstance(s, Constant) and isinstance(t, Constant)
            and s.value != t.value
            for s, t in zip(a.args, b.args)
        )
        for a in first for b in second if a.functor == b.functor
    )


def _projection_applies(antecedent, symbol_table):
    """Whether `antecedent` is `∃X φ` with variables of `X` on which
    `projection_plan` projects: the checks of a single kind of quantifier
    and of unateness are then applied to each query it lifts."""
    return any(
        split(antecedent, symbol_table) is not None
        for split in (
            _split_choice_projection, _split_separator_projection,
            _split_exclusive_projection,
        )
    )


def _disjoint_projection_plan(rule, symbol_table):
    split = (
        _split_choice_projection(rule.antecedent, symbol_table) or
        _split_exclusive_projection(rule.antecedent, symbol_table)
    )
    if split is None:
        return None
    projected, other_variables, conjuncts = split
    plan = _projected_plan(
        rule.antecedent, Conjunction(conjuncts), projected, other_variables,
        rap.DisjointProjection, symbol_table
    )
    if plan is None:
        conjuncts = _comparisons_as_relations(
            projected, other_variables, conjuncts, symbol_table
        )
        if conjuncts is not None:
            plan = _projected_plan(
                rule.antecedent, Conjunction(conjuncts), projected,
                other_variables, rap.DisjointProjection, symbol_table
            )
    return plan


def _comparisons_as_relations(projected, quantified, conjuncts, symbol_table):
    """The conjuncts with each comparison `t ⊲ v` of a `projected`
    variable `v` and a `quantified` one `t` replaced by `L(t, v)`, `L`
    being the deterministic relation of the values of `t` and `v` in the
    tuples of conjunct atoms `A(t)` and `B(v)` which satisfy it, as
    `A(t) ∧ B(v) ∧ t ⊲ v ≡ A(t) ∧ B(v) ∧ L(t, v)`; `L` binds `v` where
    only the comparison has it. None if there is no such comparison or
    an atom or the tuples of its relation are missing.
    """
    atoms = [
        f for f in conjuncts
        if isinstance(f, FunctionApplication) and isinstance(f.functor, Symbol)
    ]
    replaced = tuple(
        f for f in conjuncts if is_comparison(f) and
        len(projected & set(f.args)) == len(quantified & set(f.args)) == 1
    )
    if not replaced:
        return None
    relations = {}
    for comparison in replaced:
        domains = tuple(
            next((atom for atom in atoms if term in atom.args), None)
            for term in comparison.args
        )
        if any(domain is None for domain in domains):
            return None
        relations[comparison] = _materialised_atom(
            add_existentials_except(
                Conjunction(domains + (comparison,)), set(comparison.args)
            ),
            comparison.args, symbol_table
        )
    if any(r is None for r in relations.values()):
        return None
    return tuple(relations.get(f, f) for f in conjuncts)


def _separator_projection_plan(
    rule, symbol_table, projection=rap.IndependentProjection, separators=None
):
    split = _split_separator_projection(
        rule.antecedent, symbol_table, separators
    )
    if split is None:
        return None
    separator, other_variables, inside, outside = split
    inside_formula = bind_negations(
        Conjunction(inside), Conjunction(outside), symbol_table
    )
    plan = _projected_plan(
        add_existentials_except(
            inside_formula,
            extract_logic_free_variables(inside_formula) -
            other_variables - {separator}
        ),
        inside_formula, {separator}, other_variables,
        projection, symbol_table
    )
    if plan is None or len(outside) == 0:
        return plan
    outside_plans = _lift_pure(
        (Implication(
            Symbol.fresh()(*extract_logic_free_variables(
                Conjunction(outside)
            )),
            Conjunction(outside)
        ),),
        symbol_table
    )
    if outside_plans is None:
        return None
    return rap.NaturalJoin(outside_plans[0], plan)


def bind_negations(formula, asserted, symbol_table):
    """`formula`, lifted apart from the conjunction `asserted` with it,
    conjoined, for the variables of its negations that it does not bind,
    with the deterministic relation `D` of their values in an atom, or a
    disjunction of atoms, `A` of `asserted`: `A ∧ ¬N ≡ A ∧ D ∧ ¬N`."""
    conjuncts = extract_conjuncts(existential_variables_and_body(formula)[1])
    free_variables = extract_logic_free_variables(formula)
    unbound = free_variables - bound_variables(Conjunction(conjuncts), {})
    domains = ()
    for binder in extract_conjuncts(
        existential_variables_and_body(asserted, True)[1]
    ):
        atoms = getattr(binder, "formulas", (binder,))
        variables = unbound & extract_logic_free_variables(binder)
        if variables and all(
            isinstance(getattr(atom, "functor", None), Symbol)
            for atom in atoms
        ) and have_the_same_free_variables(atoms):
            domain = _materialised_atom(
                add_existentials_except(binder, variables),
                tuple(sorted(variables, key=lambda v: v.name)), symbol_table
            )
            if domain is not None:
                domains += (domain,)
                unbound = unbound - variables
    if not domains:
        return formula
    return add_existentials_except(
        Conjunction(domains + conjuncts), free_variables
    )


def _projected_plan(
    formula, body, projected, other_variables, projection, symbol_table
):
    """`projection` of the plan of `body`, the `other_variables`
    quantified and the `projected` ones free, on the free variables of
    `formula`."""
    free_variables = extract_logic_free_variables(formula)
    body = PQD.walk(add_existentials_except(
        body, extract_logic_free_variables(body) - other_variables
    ))
    plans = _lift_pure(
        (Implication(Symbol.fresh()(*(free_variables | projected)), body),),
        symbol_table
    )
    if plans is None:
        return None
    return projection(
        plans[0],
        tuple(
            str2columnstr_constant(v.name)
            for v in sorted(free_variables, key=lambda v: v.name)
        )
    )


def _split_choice_projection(antecedent, symbol_table):
    """The variables of `∃X (C(ū) ∧ φ)` in `C(ū)`, the other variables of
    `X` and the conjuncts, if `C` is a probabilistic choice whose atom is
    a conjunct with variables of `X` and which occurs nowhere else, or
    None.
    """
    variables, body = existential_variables_and_body(antecedent, True)
    functors = [atom.functor for atom in extract_logic_atoms(body)]
    for atom in ExtractConjunctAtoms().walk(body):
        projected = variables & set(atom.args)
        if (
            projected and functors.count(atom.functor) == 1 and
            is_atom_a_probabilistic_choice_relation(atom, symbol_table)
        ):
            return projected, variables - projected, extract_conjuncts(body)
    return None


def _split_separator_projection(antecedent, symbol_table, separators=None):
    """A separator variable `v` of the conjuncts `ψ` of `∃X φ` with
    variables of `X`, the other variables of `X`, `ψ` and the other
    conjuncts, sharing no probabilistic relation with `ψ`, or None. Only
    the `separators`, if given, are tried.
    """
    variables, body = existential_variables_and_body(antecedent)
    if len(variables) == 0:
        return None
    conjuncts = extract_conjuncts(body)
    inside = tuple(
        f for f in conjuncts
        if not extract_logic_free_variables(f).isdisjoint(variables)
    )
    outside = tuple(f for f in conjuncts if f not in inside)
    # The conjuncts outside are planned apart from those inside.
    if not binds_its_variables(Conjunction(outside)):
        return None
    deterministic_symbols = extract_deterministic_symbols(body, symbol_table)
    if (
        outside and
        (extract_functors(Conjunction(inside)) &
         extract_functors(Conjunction(outside)))
        - deterministic_symbols
    ):
        return None
    for variable in sorted(
        variables if separators is None else variables & separators,
        key=lambda v: v.name
    ):
        others = variables - {variable}
        quantified = Conjunction(inside)
        for other in sorted(others, key=lambda v: v.name):
            quantified = ExistentialPredicate(other, quantified)
        if _separates(variable, quantified, symbol_table):
            return variable, others, inside, outside
    return None


def _split_exclusive_projection(antecedent, symbol_table):
    """The variable `v` of `∃X φ`, the other variables of `X` and the
    conjuncts of `φ`, if `φ` has the conjuncts `R(ū)`, whose only
    variable of `X` is `v`, and `¬∃w (R(ū[w/v]) ∧ w ≠ v)`, or None.
    """
    variables, body = existential_variables_and_body(antecedent)
    conjuncts = extract_conjuncts(body)
    for atom, variable in ExcludingNegations().walk(body):
        if atom in conjuncts and variables & set(atom.args) == {variable}:
            return {variable}, variables - {variable}, conjuncts
    variables, body = existential_variables_and_body(antecedent, True)
    conjuncts = extract_conjuncts(body)
    for variable in sorted(variables, key=lambda v: v.name):
        extremum = _extremum_conjunct(
            variable, variables, conjuncts, symbol_table
        )
        if extremum is not None:
            return {variable}, variables - {variable}, conjuncts + (extremum,)
    return None


def _extremum_conjunct(variable, variables, conjuncts, symbol_table):
    """`¬∃w ∃Y' (K[w/v, Y'/Y] ∧ w < v)`, `v` being *variable*, if `v` is
    the lesser side of every comparison with it, whose other side is a
    term without `v`, `K` being the conjuncts
    with `v` but these comparisons and those connected to them by the
    other variables `Y` of `variables`, which the comparisons do not have,
    and `K` an atom whose only variable of `variables` is `v` or `∃Y K`
    independent for different values of `v`; or the same with `w > v` if
    it is the greater side, or None. The least (greatest) value of `v` for
    which `∃Y K` holds satisfies the comparisons of any other value, so
    the conjunct is implied.
    """
    sides = set()
    comparisons = [
        f for f in conjuncts
        if is_comparison(f) and variable in extract_logic_free_variables(f)
    ]
    for comparison in comparisons:
        if comparison.functor.value not in ORDER_SIDES or variable not in (
            comparison.args
        ) or [
            variable in extract_logic_free_variables(arg)
            for arg in comparison.args
        ].count(True) != 1:
            return None
        sides.add(ORDER_SIDES[comparison.functor.value][
            comparison.args.index(variable)
        ])
    formulas = Conjunction(tuple(
        f for f in conjuncts if f not in comparisons
    ))
    group = next(
        (
            Conjunction(tuple(formulas.formulas[i] for i in component))
            for component in connected_components(
                args_co_occurence_graph(formulas, variables)
            )
            if any(
                variable in extract_logic_free_variables(formulas.formulas[i])
                for i in component
            )
        ),
        None
    )
    if len(sides) != 1 or group is None:
        return None
    others = extract_logic_free_variables(group) & variables - {variable}
    if (
        others & extract_logic_free_variables(Conjunction(comparisons)) or
        not _separates(
            variable, add_existentials_except(
                group, extract_logic_free_variables(group) - others
            ), symbol_table
        ) and not (len(group.formulas) == 1 and not others)
    ):
        return None
    w = Symbol.fresh()
    renaming = {variable: w, **{y: Symbol.fresh() for y in others}}
    return Negation(add_existentials_except(
        Conjunction(
            ReplaceVariables(renaming).walk(group).formulas +
            (sides.pop()(w, variable),)
        ),
        extract_logic_free_variables(group) - others
    ))


class ExcludingNegations(PatternWalker):
    """The atoms `R(ū[v/w])` and the variables `v` of the negated conjuncts
    `¬∃w (R(ū) ∧ w ≠ v)` of a conjunction: where such a conjunct holds,
    `R(ū[a/v])` holds for no value `a` other than that of `v`. With
    `w < v`, or `w > v`, `v` is the least, or greatest, value for which
    it holds: in both cases, for at most one value of `v`."""

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        return OrderedSet(chain.from_iterable(
            self.walk(formula) for formula in conjunction.formulas
        ))

    @add_match(
        Negation(ExistentialPredicate(Symbol, Conjunction((
            FunctionApplication(Symbol, ...),
            FunctionApplication(Constant, (Symbol, Symbol))
        )))),
        lambda negation: _excludes(
            negation.formula.head, *negation.formula.body.formulas
        )
    )
    def atom_and_inequality(self, negation):
        return _excluded(
            negation.formula.head, *negation.formula.body.formulas
        )

    @add_match(
        Negation(ExistentialPredicate(Symbol, Conjunction((
            FunctionApplication(Constant, (Symbol, Symbol)),
            FunctionApplication(Symbol, ...)
        )))),
        lambda negation: _excludes(
            negation.formula.head, *reversed(negation.formula.body.formulas)
        )
    )
    def inequality_and_atom(self, negation):
        return _excluded(
            negation.formula.head, *reversed(negation.formula.body.formulas)
        )

    @add_match(...)
    def other(self, expression):
        return OrderedSet()


def _excludes(other, atom, inequality):
    return (
        inequality.functor.value in STRICT_COMPARISONS and
        other in atom.args and other in inequality.args and
        len(set(inequality.args)) == 2
    )


def _excluded(other, atom, inequality):
    """`R(ū[v/w])` and `v`, for `R(ū)` and `w ≠ v`, `w` being *other*."""
    variable, = set(inequality.args) - {other}
    return OrderedSet([
        (ReplaceVariables({other: variable}).walk(atom), variable)
    ])


def negation_subtraction_plan(
    consequent, remainder, negated_formula, symbol_table
):
    """Plan for `A ∧ ¬N` as P[A] - P[A ∧ N], which is sound for any `A`
    and `N`, as `A ∧ N` implies `A`.

    Parameters
    ----------
    consequent : FunctionApplication
        head of the rule.
    remainder : Conjunction
        the conjunction `A`.
    negated_formula : LogicExpression
        the formula `N`, whose free variables are those of `A` or a
        subset.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if `A` or `A ∧ N` is not liftable.
    """
    plans = _lift_pure(
        (
            Implication(consequent, remainder),
            Implication(
                consequent,
                Conjunction(remainder.formulas + (negated_formula,))
            ),
        ),
        symbol_table
    )
    if plans is None:
        return None
    return rap.Subtraction(*plans)


def free_variable_shattering_plan(
    consequent, remainder, negated_formula, symbol_table
):
    """Plan for `A ∧ ¬∃t ψ(t)` when the dependency between `A` and `ψ`
    comes from atoms in which a free variable `x` of `A` takes the place
    of `t`, such as `R(x) ∧ ¬∃t (R(t) ∧ S(x, t))` or
    `R(x, y) ∧ ¬∃t (R(x, t) ∧ T(t))`. As

        ∃t ψ(t) ≡ ψ(x) ∨ ∃t (t ≠ x ∧ ψ(t))

    the plan is, with `L = lift(A ∧ ¬ψ(x))`,

        Difference(L, ind-π σ_{t ≠ x}(lift(ψ(t)) ⋈ support(L)))

    where joining with the tuples of `L` provides the values of `x`
    when it is not a free variable of `ψ`.

    which is sound when

    * `t` is a separator variable of `ψ`, so that the events ψ(t) for
      different `t` are independent;
    * when t ≠ x, every probabilistic atom of `ψ(t)` is a different
      tuple from the atoms of the same relation in `A` and `ψ(x)`: it
      has `t` in a position where they have `x`.

    Parameters
    ----------
    consequent : FunctionApplication
        head of the rule.
    remainder : Conjunction
        the conjunction `A`.
    negated_formula : LogicExpression
        the formula `∃t ψ(t)`, whose free variables are those of `A` or
        a subset.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if the rule does not apply.
    """
    free_variables = extract_logic_free_variables(negated_formula)
    body = ExtractExistentialPrefix().walk(negated_formula)[1]
    remainder_variables = extract_logic_free_variables(remainder)
    for t in extract_logic_free_variables(body) - free_variables:
        psi_t = add_existentials_except(body, free_variables | {t})
        if not _is_separator_variable(t, psi_t, symbol_table):
            continue
        for x in sorted(remainder_variables, key=lambda v: v.name):
            psi_x = ReplaceVariables({t: x}).walk(psi_t)
            if not are_different_tuples_when_different(
                psi_t, t, Conjunction(remainder.formulas + (psi_x,)), {x},
                symbol_table
            ):
                continue
            plans = _lift_pure(
                (Implication(
                    consequent,
                    Conjunction(remainder.formulas + (Negation(psi_x),))
                ),),
                symbol_table
            )
            if plans is None:
                continue
            separated_plan = _separated_existential_plan(
                t, psi_t, (NE(t, x),), plans[0], remainder_variables,
                symbol_table
            )
            if separated_plan is not None:
                return rap.Difference(plans[0], separated_plan)
    return None


def comparison_conjunct_plan(consequent, remainder, conjunct, symbol_table):
    """Plan for `A ∧ ∃t (ψ(t) ∧ C)` or `A ∧ ¬∃t (ψ(t) ∧ C)`, where `C`
    is a conjunction of comparisons between `t`, the free variables and
    constants, e.g. `P(x, y) ∧ ¬∃w (P(w, y) ∧ w ≠ x)`. Following
    Olteanu & Huang [1], with `L = lift(A)`, the event
    `E = ∃t (ψ(t) ∧ C)` is planned as

        ind-π σ_C(lift(ψ(t)) ⋈ support(L))

    and the plan is `L ⋈ E`, or `Difference(L, E)` if negated. This is
    sound when `t` is a separator variable of `ψ`, and when every
    probabilistic atom of `ψ(t)` is a different tuple from the atoms
    of the same relation in `A`, because it has `t` in a position where
    they have a term from which `C` makes `t` different.

    [1] Olteanu, D. & Huang, J. Secondary-storage confidence computation
    for conjunctive queries with inequalities. SIGMOD 2009, 389–402.

    Parameters
    ----------
    consequent : FunctionApplication
        head of the rule.
    remainder : Conjunction
        the conjunction `A`.
    conjunct : LogicExpression
        the existential conjunct, possibly negated.
    symbol_table : Mapping of Symbol to Expression
        symbol table for the relational symbols

    Returns
    -------
    Optional[RelationalAlgebraOperation]
        the plan, or None if the rule does not apply.
    """
    negated = isinstance(conjunct, Negation)
    existential = conjunct.formula if negated else conjunct
    free_variables = extract_logic_free_variables(existential)
    body = ExtractExistentialPrefix().walk(existential)[1]
    formulas = extract_conjuncts(body)
    comparisons = tuple(f for f in formulas if is_comparison(f))
    psi_body = Conjunction(tuple(
        f for f in formulas if not is_comparison(f)
    ))
    if _shares_a_choice_relation(psi_body, remainder, symbol_table):
        return None
    remainder_variables = (
        extract_logic_free_variables(remainder) | free_variables
    )
    for t in extract_logic_free_variables(body) - free_variables:
        if not all(
            extract_logic_free_variables(comparison) <= free_variables | {t}
            for comparison in comparisons
        ):
            continue
        psi_t = add_existentials_except(psi_body, free_variables | {t})
        if not (
            _is_separator_variable(t, psi_t, symbol_table) and
            are_different_tuples_when_different(
                psi_t, t, remainder,
                _terms_different_from(t, comparisons), symbol_table
            )
        ):
            continue
        plans = _lift_pure(
            (Implication(consequent, remainder),), symbol_table
        )
        if plans is None:
            return None
        separated_plan = _separated_existential_plan(
            t, psi_t, comparisons, plans[0], remainder_variables,
            symbol_table
        )
        if separated_plan is None:
            continue
        if negated:
            return rap.Difference(plans[0], separated_plan)
        return rap.NaturalJoin(plans[0], separated_plan)
    return None


def _separated_existential_plan(
    t, psi_t, comparisons, remainder_plan, remainder_variables,
    symbol_table
):
    """Plan for `∃t (ψ(t) ∧ C)`, `t` being a separator variable of `ψ`,
    for each tuple of `remainder_plan`, which provides the values of the
    free variables of `C` which are not free in `ψ`:

        ind-π σ_C(lift(ψ(t)) ⋈ support(remainder_plan))
    """
    plans = _lift_pure(
        (Implication(
            Symbol.fresh()(*extract_logic_free_variables(psi_t)), psi_t
        ),),
        symbol_table
    )
    if plans is None:
        return None
    plan = rap.NaturalJoin(plans[0], rap.Support(remainder_plan))
    plan = select_comparisons(plan, comparisons)
    return rap.IndependentProjection(
        plan,
        tuple(str2columnstr_constant(v.name) for v in remainder_variables)
    )


def are_different_tuples_when_different(
    formula, t, other_formula, different_terms, symbol_table
):
    """Whether, when `t` is different from `different_terms`, every
    probabilistic atom of `formula` is a different tuple from the atoms of
    the same relation in `other_formula`, because it has `t` in a
    position where they have one of `different_terms`.
    """
    deterministic_symbols = extract_deterministic_symbols(
        formula, symbol_table
    )
    other_atoms = extract_logic_atoms(other_formula)
    return all(
        any(
            arg == t and other_arg in different_terms
            for arg, other_arg in zip(atom.args, other_atom.args)
        )
        for atom in extract_logic_atoms(formula)
        if atom.functor not in deterministic_symbols
        for other_atom in other_atoms
        if other_atom.functor == atom.functor
    )


def _terms_different_from(t, comparisons):
    """Terms from which the comparisons make `t` different."""
    terms = set()
    for comparison in comparisons:
        if comparison.functor.value in STRICT_COMPARISONS:
            left, right = comparison.args
            if left == t:
                terms.add(right)
            elif right == t:
                terms.add(left)
    return terms


def _lift_pure(rules, symbol_table):
    """Lift each rule, returning the plans if all of them are pure,
    None otherwise.
    """
    plans = tuple(
        lift_with_dependent_negations(rule, symbol_table, check=True)
        for rule in rules
    )
    if all(_package.is_pure_lifted_plan(plan) for plan in plans):
        return plans
    return None


def _split_comparison_conjunct(antecedent):
    """Find an existential conjunct, possibly negated, with comparisons
    and whose free variables are among those of the rest, or, if it is
    not negated, of its atoms other than comparisons.

    Returns
    -------
    Optional[Tuple[Conjunction, LogicExpression]]
        the conjunction without the conjunct and the conjunct, or None if
        there is no such conjunct.
    """
    if not isinstance(antecedent, Conjunction):
        return None
    for i, formula in enumerate(antecedent.formulas):
        remainder = Conjunction(
            antecedent.formulas[:i] + antecedent.formulas[i + 1:]
        )
        atoms = extract_logic_atoms(formula)
        extra = (
            extract_logic_free_variables(formula) -
            extract_logic_free_variables(remainder)
        )
        if (
            is_existential_conjunct(formula) and
            any(is_comparison(a) for a in atoms) and
            (not extra or (
                isinstance(formula, ExistentialPredicate) and
                extra <= extract_logic_free_variables(Conjunction(tuple(
                    a for a in atoms if not is_comparison(a)
                )))
            ))
        ):
            return remainder, formula
    return None


def _split_dependent_conjunct(antecedent, conjunct_class, symbol_table):
    """Find a conjunct of class `conjunct_class` sharing probabilistic
    symbols with the rest of the conjunction, and whose free variables
    are among those of the rest.

    Returns
    -------
    Optional[Tuple[Conjunction, LogicExpression]]
        the conjunction without the conjunct and the conjunct, or None if
        there is no such conjunct.
    """
    if not isinstance(antecedent, Conjunction):
        return None
    deterministic_symbols = extract_deterministic_symbols(
        antecedent, symbol_table
    )
    for i, formula in enumerate(antecedent.formulas):
        if not isinstance(formula, conjunct_class):
            continue
        remainder = Conjunction(
            antecedent.formulas[:i] + antecedent.formulas[i + 1:]
        )
        if (
            extract_logic_free_variables(formula) <=
            extract_logic_free_variables(remainder) and
            (extract_functors(formula) & extract_functors(remainder)) -
            deterministic_symbols
        ):
            return remainder, formula
    return None


def _shares_a_choice_relation(formula, other_formula, symbol_table):
    return any(
        is_atom_a_probabilistic_choice_relation(atom, symbol_table)
        for atom in extract_logic_atoms(formula)
        if atom.functor in extract_functors(other_formula)
    )
