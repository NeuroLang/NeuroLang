import collections
import operator
from typing import AbstractSet, Iterable

import numpy

from nl_core.relational_algebra import str2columnstr_constant

from ..datalog import WrappedRelationalAlgebraSet
from ..datalog.expression_processing import (
    EQ,
    UnifyVariableEqualities,
    conjunct_formulas,
    extract_logic_atoms,
    extract_logic_predicates,
    is_ground_predicate,
    reachable_code,
    rule_variables
)
from ..datalog.magic_sets import random_predicate_symbols
from nl_expr.exceptions import (
    NeuroLangFrontendException,
    UnexpectedExpressionError,
)
from nl_expr.expression_walker import (
    ExpressionBasicEvaluator,
    PatternWalker,
    ReplaceExpressionsByValues,
    ReplaceExpressionWalker,
    add_match
)
from nl_expr.expressions import (
    Constant,
    Expression,
    FunctionApplication,
    Symbol,
)
from nl_expr.logic import (
    FALSE,
    TRUE,
    Conjunction,
    Disjunction,
    ExistentialPredicate,
    Implication,
    Negation,
    Union,
)
from nl_expr.logic.expression_processing import (
    ExtractConjunctAtoms,
    ExtractExistentialPrefix
)
from nl_expr.logic.transformations import (
    GuaranteeConjunction,
    LogicExpressionWalker,
    RemoveExistentialOnVariables,
    RemoveTrivialOperationsMixin,
    SimplifyTruthValuesMixin,
    existential_variables_and_body,
    rewrite_given_asserted,
)
from ..relational_algebra import Projection, RelationalAlgebraSolver
from nl_expr.utils.orderedset import OrderedSet
from .exceptions import (
    DistributionDoesNotSumToOneError,
    MalformedProbabilisticTupleError,
    RepeatedTuplesInProbabilisticRelationError,
)
from .expressions import (
    PROB,
    ProbabilisticChoice,
    ProbabilisticPredicate,
    ProbabilisticFact,
    ProbabilisticQuery,
)


def is_probabilistic_fact(expression):
    r"""
    Whether the expression is a probabilistic fact.

    Notes
    -----
    In CP-Logic [1]_, a probabilistic fact is seen as a CP-event

    .. math:: \left( \alpha \text{P}(x_1, \dots, x_n)  \right) \gets \top

    with a single atom in its head which is true with probability
    :math:`\alpha`.

    .. [1] Vennekens, Joost, Marc Denecker, and Maurice Bruynooghe. "CP-Logic:
       A Language of Causal Probabilistic Events and Its Relation to Logic
       Programming." Theory and Practice of Logic Programming 9, no. 3 (May
       2009): 245–308. https://doi.org/10.1017/S1471068409003767.

    """
    return (
        isinstance(expression, Implication)
        and isinstance(expression.consequent, ProbabilisticFact)
        and isinstance(expression.consequent.body, FunctionApplication)
        and expression.antecedent == TRUE
    )


def is_probabilistic_choice_fact(expression):
    """Whether the expression is a choice ``p ^ P(c1, ..., cn)``."""
    return (
        isinstance(expression, Implication)
        and isinstance(expression.consequent, ProbabilisticChoice)
        and isinstance(expression.consequent.body, FunctionApplication)
        and expression.antecedent == TRUE
    )


def is_query_based_probpredicate(expression):
    return (
        isinstance(expression, Implication)
        and isinstance(expression.consequent, ProbabilisticPredicate)
        and expression.antecedent != TRUE
    )


def group_probabilistic_facts_by_pred_symb(
    union, is_fact=is_probabilistic_fact
):
    probfacts = collections.defaultdict(list)
    non_probfacts = list()
    for expression in union.formulas:
        if is_fact(expression):
            probfacts[expression.consequent.body.functor].append(expression)
        else:
            non_probfacts.append(expression)
    return probfacts, non_probfacts


def const_or_symb_as_python_type(exp):
    if isinstance(exp, Constant):
        return ReplaceExpressionsByValues({}).walk(exp)
    else:
        return exp.name


def probabilistic_fact_tuples(pfacts):
    evaluate = ExpressionBasicEvaluator().walk
    return [
        (const_or_symb_as_python_type(evaluate(pf.consequent.probability)),)
        + tuple(
            const_or_symb_as_python_type(arg)
            for arg in pf.consequent.body.args
        )
        for pf in pfacts
    ]


def build_probabilistic_fact_set(pred_symb, pfacts):
    iterable = probabilistic_fact_tuples(pfacts)
    ras = WrappedRelationalAlgebraSet(iterable)
    return Constant[AbstractSet[ras.row_type]](
        ras, auto_infer_type=False, verify_type=False
    )


def _probability_column_sum(ras):
    """
    Sum the first column of a relational algebra set.

    The sum is computed on the numpy array of the deduplicated set, which
    every backend provides, instead of iterating over the (wrapped) tuples
    one by one. Named sets are first converted to unnamed ones so that the
    first column follows the order of ``ras.columns``.

    Parameters
    ----------
    ras : RelationalAlgebraFrozenSet
        Set whose first column holds probabilities.

    Returns
    -------
    float
        The sum of the first column, 0 for an empty set.

    """
    if ras.is_empty():
        return 0.
    if hasattr(ras, "to_unnamed"):
        ras = ras.to_unnamed()
    return float(ras.as_numpy_array()[:, 0].astype(float).sum())


def check_probabilistic_choice_set_probabilities_sum_to_one(ra_set):
    """
    Check that the probabilities of a probabilistic choice sum to one.

    Parameters
    ----------
    ra_set : Constant[AbstractSet]
        Constant wrapping the set of tuples of the probabilistic choice,
        whose first column holds the probabilities.

    Raises
    ------
    DistributionDoesNotSumToOneError
        If the probabilities do not sum to one.

    """
    probs_sum = _probability_column_sum(ra_set.value)
    if not numpy.isclose(probs_sum, 1.0):
        raise DistributionDoesNotSumToOneError(
            "Probability labels of a probabilistic choice should sum to 1. "
            f"Got {probs_sum} instead."
        )


def check_probabilities(pred_symb, ra_set, unique=True):
    """
    Check that the first column of the set of tuples `ra_set` of `pred_symb`
    holds probabilities: values in [0, 1], up to rounding, and no NaN; and,
    if `unique`, a single one for each tuple of the other columns.

    Raises
    ------
    MalformedProbabilisticTupleError
        If one is not.
    RepeatedTuplesInProbabilisticRelationError
        If a tuple has several.

    """
    if ra_set.is_empty():
        return
    values = ra_set.as_pandas_dataframe().iloc[:, 0].to_numpy(dtype=float)
    # 1 + p, as the tolerance is relative and none is left around p = 0
    invalid = values[
        ~numpy.isclose(1 + values, 1 + numpy.clip(values, 0, 1))
    ]
    if len(invalid) > 0:
        raise MalformedProbabilisticTupleError(
            f"`{pred_symb.name}` has a tuple of probability {invalid[0]}: "
            "a probability is between 0 and 1."
        )
    if unique:
        _check_tuple_prob_unicity(pred_symb, ra_set)


def _check_tuple_prob_unicity(pred_symb, ra_set):
    length = len(ra_set)
    proj_cols = list(ra_set.columns)[1:]
    # without columns, there is a single tuple, ()
    length_without_probs = (
        len(ra_set.projection(*proj_cols)) if proj_cols else min(length, 1)
    )
    if length_without_probs != length:
        n_repeated_tuples = length - length_without_probs
        rows = ra_set.as_pandas_dataframe().iloc[:, 1:]
        repeated = next(
            rows[rows.duplicated()].itertuples(index=False, name=None)
        ) if proj_cols else ()
        raise RepeatedTuplesInProbabilisticRelationError(
            n_repeated_tuples,
            length,
            f"`{pred_symb.name}` has the tuple {repeated} with several "
            f"probabilities ({n_repeated_tuples} tuple repetitions, out of "
            f"{length} total tuples). If a rule gives them, aggregate them "
            "in its head: max(w) or mean(w) for a probability w, sum(w) in "
            "a choice.",
        )


def add_to_union(union, to_add):
    """
    Extend `Union` with another `Union` or an iterable of `Expression`.

    Parameters
    ----------
    union: Union
        The initial `Union` to which expressions will be added.
    to_add: Unino or Expression iterable
        `Expression`s to be added to the `Union`.

    Returns
    -------
    new_union: Union
        A new `Union` containing the new expressions.

    """
    if isinstance(to_add, Union):
        return Union(union.formulas + to_add.formulas)
    if isinstance(to_add, Iterable):
        if not all(isinstance(item, Expression) for item in to_add):
            raise UnexpectedExpressionError("Expected Expression")
        return Union(union.formulas + tuple(to_add))
    raise UnexpectedExpressionError("Expected Union or Expression iterable")


def union_contains_probabilistic_facts(union):
    return any(is_probabilistic_fact(exp) for exp in union.formulas)


def union_contains_probabilistic_choice_facts(union):
    return any(is_probabilistic_choice_fact(exp) for exp in union.formulas)


def separate_deterministic_probabilistic_code(
    program, query_pred=None, det_symbols=None, prob_symbols=None
):
    if det_symbols is None:
        det_symbols = set()
    if prob_symbols is None:
        prob_symbols = set()
    if query_pred is None:
        formulas = tuple()
        for union in program.intensional_database().values():
            formulas += union.formulas
        query_reachable_code = Union(formulas)
    else:
        query_reachable_code = reachable_code(query_pred, program)

    if hasattr(program, "constraints"):
        constraints_symbols = set(
            [ri.consequent.functor for ri in program.constraints().formulas]
        )
    else:
        constraints_symbols = set()

    deterministic_symbols = (
        set(program.extensional_database().keys())
        | set(det_symbols)
        | set(program.builtins().keys())
        | constraints_symbols
    )
    deterministic_program = list()

    probabilistic_symbols = (
        program.pfact_pred_symbs
        | program.pchoice_pred_symbs
        | set(prob_symbols)
    )

    probabilistic_program = list()
    unclassified_code = list(query_reachable_code.formulas)
    unclassified = 0
    initial_unclassified_length = len(unclassified_code) + 1
    while (
        len(unclassified_code) > 0
        and unclassified <= initial_unclassified_length
    ):
        pred = unclassified_code.pop(0)
        initial_unclassified_length = len(unclassified_code)
        preds_antecedent = set(
            p.functor
            for p in extract_logic_atoms(pred.antecedent)
            if p.functor != pred.consequent.functor
            and not is_builtin(p, program.builtins())
        )

        if is_within_language_prob_query(
            pred
        ) or not probabilistic_symbols.isdisjoint(preds_antecedent):
            probabilistic_symbols.add(pred.consequent.functor)
            probabilistic_program.append(pred)
            unclassified = 0
        elif deterministic_symbols.issuperset(preds_antecedent):
            deterministic_symbols.add(pred.consequent.functor)
            deterministic_program.append(pred)
            unclassified = 0
        else:
            unclassified_code.append(pred)
            unclassified += 1
    if not probabilistic_symbols.isdisjoint(deterministic_symbols):
        raise NeuroLangFrontendException(
            "An atom was defined as both deterministic and probabilistic"
        )
    if len(unclassified_code) > 0:
        raise NeuroLangFrontendException("There are unclassified atoms")

    return Union(deterministic_program), Union(probabilistic_program)


STRICT_COMPARISONS = (operator.ne, operator.lt, operator.gt)
COMPARISONS = STRICT_COMPARISONS + (operator.le, operator.ge)


def is_builtin(pred, known_builtins=None):
    if known_builtins is None:
        known_builtins = set()

    return isinstance(pred.functor, Constant) or pred.functor in known_builtins


def is_comparison(pred):
    """Whether `pred` is an inequality or order comparison, such as
    `x != y` or `x < y`.
    """
    return (
        isinstance(pred, FunctionApplication) and
        isinstance(pred.functor, Constant) and
        pred.functor.value in COMPARISONS
    )


def is_within_language_prob_query(implication):
    try:
        get_within_language_prob_query_prob_term(implication)
        return True
    except ValueError:
        return False


def get_within_language_prob_query_prob_term(implication):
    try:
        prob_term = next(
            arg
            for arg in implication.consequent.args
            if isinstance(arg, ProbabilisticQuery) and arg.functor == PROB
        )
        return prob_term
    except StopIteration:
        raise ValueError("Expression does not have a SUCC probabilistic term")


def within_language_succ_query_to_intensional_rule(rule):
    csqt_without_prob = rule.consequent.functor(
        *(
            arg
            for arg in rule.consequent.args
            if isinstance(arg, (Constant, Symbol))
        )
    )
    return Implication(csqt_without_prob, rule.antecedent)


def construct_within_language_succ_result(provset, rule):
    proj_cols = list()
    for arg in rule.consequent.args:
        if isinstance(arg, Symbol):
            proj_cols.append(str2columnstr_constant(arg.name))
        elif isinstance(arg, ProbabilisticQuery) and arg.functor == PROB:
            proj_cols.append(provset.provenance_column)
    return RelationalAlgebraSolver().walk(
        Projection(provset.relation, proj_cols)
    )


def group_preds_by_functor(predicates, filter_set=None):
    """
    Group predicates by their functor.

    An optional filter set of functors can be passed to only return the ones in
    the set.

    Parameters
    ----------
    predicates : iterable of predicates
        Predicates that should be grouped.
    filter_set : set of functors (optional)
        Functors to consider.

    Returns
    -------
    dict of functors to set of predicates

    """
    grouped = collections.defaultdict(OrderedSet)
    for pred in predicates:
        if filter_set is None or pred.functor in filter_set:
            grouped[pred.functor].add(pred)
    return dict(grouped)


def get_probchoice_variable_equalities(predicates, pchoice_pred_symbs):
    """
    Infer variable equalities from repeated probabilistic choice predicates.

    Parameters
    ----------
    predicates : iterable of predicates
        Predicates that are part of a conjunction.
    pchoice_pred_symbs : iterable of predicate symbols
        Predicate symbols associated with probabilistic choices.

    Returns
    -------
    set of pairs of symbol variables
        Each pair in the set represents the equality between two variables.
        Variables within the pair are sorted in lexicographical order.

    Notes
    -----
    A probabilistic choice encodes mutually exclusive random events. Let `P` be
    the predicate symbol of a probabilistic choice. The conjunction `P(x),
    P(y)` can only be true if `x == y`.

    """
    grouped_pchoice_preds = group_preds_by_functor(
        predicates, pchoice_pred_symbs
    )
    eq_set = OrderedSet()
    for predicates in grouped_pchoice_preds.values():
        predicates = list(predicates)
        arity = len(predicates[0].args)
        for var_idx in range(arity):
            for pred_idx in range(1, len(predicates)):
                x = predicates[pred_idx - 1].args[var_idx]
                y = predicates[pred_idx].args[var_idx]
                if x == y:
                    continue
                eq_set.add(tuple(sorted((x, y), key=_term_order)))
    return eq_set


def _term_order(term):
    """Variables by name, before constants."""
    if isinstance(term, Constant):
        return (True, repr(term.value))
    return (False, term.name)


def lift_optimization_for_choice_predicates(query, program):
    """Replace multiple instances of choice predicates by
    single instances enforcing the definition that the probability
    that two different grounded choice predicates are mutually exclusive.

    Parameters
    ----------
    query : predicate or conjunction of predicates
        The query for which the conjunction is constructed.
    program : a program with a probabilistic database.
        Program with logical rules that will be used to construct the
        conjunction corresponding to the given query.

    Returns
    -------
    Conjunctive query
        conjunctive query rewritten for choice predicate implementation.

    """
    if len(program.pchoice_pred_symbs) == 0:
        return query
    if not isinstance(query, Disjunction):
        # A disjunction within an existential is seen as one outside of it.
        query = GuaranteeConjunction().walk(
            existential_variables_and_body(query, nested=True)[1]
        )
    # Two atoms of a choice are the same tuple only when they are true
    # together, in a conjunction: the disjuncts of a disjunction are
    # optimised apart, and the atoms of a conjunction are not unified with
    # those within its disjunctions.
    if isinstance(query, Disjunction):
        formulas = tuple(
            formula for formula in (
                lift_optimization_for_choice_predicates(formula, program)
                for formula in query.formulas
            ) if formula != FALSE
        )
        return Disjunction(formulas) if formulas else FALSE
    if isinstance(query, Conjunction) and any(
        isinstance(formula, Disjunction) for formula in query.formulas
    ):
        formulas = tuple(
            lift_optimization_for_choice_predicates(formula, program)
            if isinstance(formula, Disjunction) else formula
            for formula in query.formulas
        )
        return FALSE if FALSE in formulas else Conjunction(formulas)
    positive_predicates = OrderedSet()
    negative_predicates = OrderedSet()
    for pred in extract_logic_predicates(query):
        if isinstance(pred, Negation):
            negative_predicates.add(pred)
        else:
            positive_predicates.add(pred)
    pchoice_eqs = get_probchoice_variable_equalities(
        positive_predicates,
        program.pchoice_pred_symbs
    )
    if len(pchoice_eqs) == 0:
        return query
    eq_conj = Conjunction(tuple(EQ(x, y) for x, y in pchoice_eqs))
    grpd_preds = group_preds_by_functor(positive_predicates)
    new_formulas = OrderedSet(eq_conj.formulas) | OrderedSet(negative_predicates)
    for functor, preds in grpd_preds.items():
        if functor not in program.pchoice_pred_symbs:
            new_formulas |= OrderedSet(preds)
        else:
            conj = conjunct_formulas(Conjunction(tuple(preds)), eq_conj)
            unifier = UnifyVariableEqualities()
            rule = Implication(Symbol.fresh()(), conj)
            unified_antecedent = unifier.walk(rule).antecedent
            if unified_antecedent == FALSE:
                return FALSE
            unified_conj = GuaranteeConjunction().walk(unified_antecedent)
            # The atoms of the choice not unified into one are different
            # tuples, which are not true together
            if sum(
                getattr(formula, "functor", None) == functor
                for formula in unified_conj.formulas
            ) > 1:
                return FALSE
            new_formulas |= OrderedSet(unified_conj.formulas)
    new_query = Conjunction(tuple(new_formulas))
    return new_query


class StrictComparisonOfATermWithItselfMixin(PatternWalker):
    """A strict comparison of a term with itself is false:
    t ≠ t ≡ t < t ≡ t > t ≡ ⊥."""

    @add_match(
        FunctionApplication(Constant, (Expression, Expression)),
        lambda comparison: (
            comparison.functor.value in STRICT_COMPARISONS and
            comparison.args[0] == comparison.args[1]
        )
    )
    def strict_comparison_of_a_term_with_itself(self, comparison):
        return FALSE


class UnifyChoicesInNegationsMixin(PatternWalker):
    """
    Rewrite C(ū) ∧ ¬∃W (C(v̄) ∧ ψ), with C a probabilistic choice of
    `choice_symbols` and the variables of v̄ which are not those of ū in
    W, as C(ū) ∧ ¬∃W' (C(ū) ∧ ψ)[ū/v̄], W' being W without them: a single
    tuple of C is true, so where C(ū) holds C(v̄) holds if and only if
    v̄ = ū. The absorption of the asserted conjuncts in negations then
    removes C(ū) from the negation.
    """

    @add_match(
        Conjunction,
        lambda conjunction: any(
            isinstance(formula, Negation) for formula in conjunction.formulas
        )
    )
    def conjunction(self, conjunction):
        formulas = tuple(
            self.walk(formula) for formula in rewrite_given_asserted(
                conjunction, Negation, self._unify_choice
            )
        )
        if formulas == conjunction.formulas:
            return conjunction
        return self.walk(Conjunction(formulas))

    def _unify_choice(self, negation, asserted):
        bound, body = ExtractExistentialPrefix().walk(negation.formula)
        choices = [
            atom for atom in ExtractConjunctAtoms().walk(
                Conjunction(tuple(asserted))
            ) if atom.functor in self.choice_symbols
        ]
        for atom in ExtractConjunctAtoms().walk(body):
            for other in choices:
                if other.functor != atom.functor:
                    continue
                pairs = [
                    (v, u) for v, u in zip(atom.args, other.args) if v != u
                ]
                substitution = dict(pairs)
                if (
                    pairs and len(substitution) == len(pairs) and
                    set(substitution) <= set(bound)
                ):
                    return Negation(ReplaceExpressionWalker(substitution).walk(
                        RemoveExistentialOnVariables(set(substitution)).walk(
                            negation.formula
                        )
                    ))
        return negation


class UnifyChoicesInNegations(
    SimplifyTruthValuesMixin,
    StrictComparisonOfATermWithItselfMixin,
    UnifyChoicesInNegationsMixin,
    LogicExpressionWalker
):
    """`UnifyChoicesInNegationsMixin`, simplifying the truth values the
    substitution can give, as `s ≠ s` ≡ ⊥."""

    def __init__(self, choice_symbols):
        self.choice_symbols = choice_symbols


class NegatedChoicesAsOtherTuplesMixin(PatternWalker):
    """
    Rewrite a negated atom ¬C(ū) of a probabilistic choice of
    `choice_symbols` as ∃f̄ (C(f̄) ∧ f̄ ≠ ū), f̄ fresh: exactly one tuple
    of C is true, and C(ū) is false if and only if it is another one.
    With several columns, f̄ ≠ ū, that is f₁ ≠ u₁ ∨ … ∨ fₙ ≠ uₙ, is a
    single comparison of tuples, which the normal forms do not distribute.
    Other negated atoms are left as they are.
    """

    @add_match(Negation(FunctionApplication(Symbol, ...)))
    def negated_atom(self, negation):
        atom = negation.formula
        if atom.functor not in self.choice_symbols:
            return negation
        fs = tuple(Symbol[u.type].fresh() for u in atom.args)
        terms = (fs[0], atom.args[0]) if len(fs) == 1 else (
            Constant(_tuple)(*fs), Constant(_tuple)(*atom.args)
        )
        formula = Conjunction((
            atom.functor(*fs), Constant(operator.ne)(*terms)
        ))
        for f in fs:
            formula = ExistentialPredicate(f, formula)
        return formula


def _tuple(*terms):
    return terms


class NegatedChoicesAsOtherTuples(
    NegatedChoicesAsOtherTuplesMixin, LogicExpressionWalker
):
    def __init__(self, choice_symbols):
        self.choice_symbols = choice_symbols


def differ_by_a_constant(atom, other):
    """Whether two atoms of the same relation have different constants at
    a position: of a probabilistic choice, at most one of them is true."""
    return atom.functor == other.functor and any(
        isinstance(term, Constant) and isinstance(value, Constant)
        and term != value
        for term, value in zip(atom.args, other.args)
    )


def are_exclusive(atoms, other_atoms):
    """Whether an atom of `atoms` and one of `other_atoms` differ by a
    constant (`differ_by_a_constant`)."""
    return any(
        differ_by_a_constant(atom, other)
        for atom in atoms for other in other_atoms
    )


class ChoicesGivenAssertedMixin(PatternWalker):
    """
    Decide, in the other conjuncts of a conjunction, the atoms that a
    ground atom conjunct A(ā) decides, wherever they are in them:

        A(ā) ∧ φ ≡ A(ā) ∧ φ[⊤/A(ā)],    ¬A(ā) ∧ φ ≡ ¬A(ā) ∧ φ[⊥/A(ā)]

    and, for a probabilistic choice C of `choice_symbols`, of which at
    most one tuple is true,

        C(ā) ∧ φ ≡ C(ā) ∧ φ[⊤/C(ā), ⊥/C(t̄)]

    for every atom C(t̄) with a constant different from that of ā at a
    position, and ⊤ ∨ φ ≡ ⊤. Each conjunct is decided by the others: a
    conjunct ¬A(ā) is kept, and A(ā) ∧ ¬A(ā), like C(ā) ∧ C(t̄), is false.
    """

    @add_match(
        Conjunction,
        lambda conjunction: any(
            isinstance(formula, (Disjunction, Negation, ExistentialPredicate))
            for formula in conjunction.formulas
        )
    )
    def conjunction(self, conjunction):
        asserted = {
            formula for formula in conjunction.formulas
            for atom in (
                formula.formula if isinstance(formula, Negation) else formula,
            )
            if isinstance(atom, FunctionApplication)
            and is_ground_predicate(atom)
        }
        formulas = tuple(
            self.walk(_decided_choice_atoms(
                formula, asserted - {formula}, self.choice_symbols
            ))
            for formula in conjunction.formulas
        )
        if formulas == conjunction.formulas:
            return conjunction
        return self.walk(Conjunction(formulas))


def _decided_choice_atoms(formula, asserted, choice_symbols):
    """*formula* with the atoms the *asserted* ground atoms and negated
    ground atoms decide replaced by their truth values, see
    `ChoicesGivenAssertedMixin`."""
    decided = {}
    for atom in extract_logic_atoms(formula):
        for other in asserted:
            if isinstance(other, Negation):
                if atom == other.formula:
                    decided[atom] = FALSE
                continue
            if atom.functor != other.functor:
                continue
            if atom == other:
                decided[atom] = TRUE
            elif (
                other.functor in choice_symbols
                and differ_by_a_constant(atom, other)
            ):
                decided[atom] = FALSE
    return ReplaceExpressionWalker(decided).walk(formula) if decided \
        else formula


class ChoicesGivenAsserted(
    SimplifyTruthValuesMixin,
    RemoveTrivialOperationsMixin,
    ChoicesGivenAssertedMixin,
    LogicExpressionWalker
):
    """`ChoicesGivenAssertedMixin`, simplifying the truth values and the
    operations of a single formula."""

    def __init__(self, choice_symbols):
        self.choice_symbols = choice_symbols


def _constants_to_merge(union):
    """The first position of the heads of the rules of `union` at which
    some only differ by their constant, with the groups of them, each rule
    with its generalisation, or None if there is none."""
    for position in range(len(union.formulas[0].consequent.args)):
        groups = collections.defaultdict(list)
        for rule in union.formulas:
            if isinstance(rule.consequent.args[position], Constant):
                general = _generalise(rule, position)
                groups[_rename(general)].append((rule, general))
        groups = [group for group in groups.values() if len(group) > 1]
        if groups:
            return position, groups
    return None


def _generalise(rule, position):
    """The rule with a variable for the constant of its head at
    `position`, and for it in its body."""
    args = rule.consequent.args
    variable = Symbol.fresh()
    return Implication(
        rule.consequent.functor(
            *args[:position], variable, *args[position + 1:]
        ),
        ReplaceExpressionWalker({args[position]: variable}).walk(
            rule.antecedent
        )
    )


def _rename(rule):
    """The rule with its variables named after their order in it."""
    return ReplaceExpressionWalker({
        variable: Symbol(str(i))
        for i, variable in enumerate(rule_variables(rule))
    }).walk(rule)


class MergeRulesOfConstants(PatternWalker):
    """
    The rules of a predicate which only differ by the constant at a
    position of their heads, and by it in their bodies, as one rule with a
    relation of these constants. As x = c ∧ φ(c) ≡ x = c ∧ φ(x),

        ⋁ᵢ (x = cᵢ ∧ φ(cᵢ)) ≡ φ(x) ∧ D(x),  D = {c₁, …, cₙ}.

    `relations` holds the symbol of the relation of each set of constants.
    """

    def __init__(self):
        self.relations = {}

    @add_match(Union, lambda union: _constants_to_merge(union) is not None)
    def merge(self, union):
        position, groups = _constants_to_merge(union)
        merged = {rule for group in groups for rule, _ in group}
        return self.walk(Union(tuple(
            rule for rule in union.formulas if rule not in merged
        ) + tuple(self._merge(group, position) for group in groups)))

    @add_match(Union)
    def merged(self, union):
        return union

    def _merge(self, group, position):
        constants = frozenset(
            rule.consequent.args[position] for rule, _ in group
        )
        relation = self.relations.setdefault(constants, Symbol.fresh())
        general = group[0][1]
        return Implication(general.consequent, conjunct_formulas(
            general.antecedent,
            relation(general.consequent.args[position])
        ))


def is_probabilistic_predicate_symbol(pred_symb, program):
    """
    Whether ``pred_symb`` is a probabilistic predicate of ``program``.

    It is one of the probabilistic facts or choices of ``program``, or an
    intensional predicate depending on them other than through a
    within-language probabilistic query: the predicates which magic sets
    do not use to bind variables.
    """
    return pred_symb in random_predicate_symbols(program)
