import itertools
from ..exceptions import NotInFONegE
from ..expression_walker import (
    ChainedWalker,
    ExpressionWalker,
    IdentityWalker,
    PatternWalker,
    ReplaceSymbolWalker,
    ReplaceVariables,
    add_match
)
from ..logic.expression_processing import (
    ExtractExistentialPrefix,
    ExtractFreeVariablesWalker,
    WalkLogicProgramAggregatingSets,
    extract_logic_free_variables
)
from ..utils.orderedset import OrderedSet
from . import (
    FALSE,
    TRUE,
    Conjunction,
    Constant,
    Disjunction,
    ExistentialPredicate,
    FunctionApplication,
    Implication,
    NaryLogicOperator,
    Negation,
    Quantifier,
    Symbol,
    UnaryLogicOperator,
    UniversalPredicate
)


class LogicExpressionWalker(PatternWalker):
    @add_match(Quantifier)
    def walk_quantifier(self, expression):
        new_head = self.walk(expression.head)
        new_body = self.walk(expression.body)
        if new_head != expression.head or new_body != expression.body:
            return self.walk(expression.apply(new_head, new_body))
        else:
            return expression

    @add_match(Constant)
    def walk_constant(self, expression):
        return expression

    @add_match(Symbol)
    def walk_symbol(self, expression):
        return expression

    @add_match(UnaryLogicOperator)
    def walk_negation(self, expression):
        formula = self.walk(expression.formula)
        if formula != expression.formula:
            return self.walk(expression.apply(self.walk(expression.formula)))
        else:
            return expression

    @add_match(FunctionApplication)
    def walk_function(self, expression):
        new_args = tuple(map(self.walk, expression.args))
        if new_args != expression.args:
            return self.walk(expression.apply(
                    expression.functor, new_args
                ))
        else:
            return expression

    @add_match(NaryLogicOperator)
    def walk_nary(self, expression):
        new_formulas = tuple(self.walk(expression.formulas))
        if any(nf != f for nf, f in zip(new_formulas, expression.formulas)):
            return self.walk(expression.apply(new_formulas))
        else:
            return expression

    @add_match(Implication)
    def walk_implication(self, expression):
        antecedent = self.walk(expression.antecedent)
        consequent = self.walk(expression.consequent)

        if (
            antecedent != expression.antecedent or
            consequent != expression.consequent
        ):
            return self.walk(Implication(consequent, antecedent))
        else:
            return expression


class QuantifierOfWalkedBodyMixin(PatternWalker):
    """Rebuild a quantifier on its walked body without walking it again,
    for walkers none of whose rules rewrites a quantifier: the walked body
    is already in their normal form, and walking it again, for each
    quantifier of a prefix, makes the walk quadratic in the length of the
    prefix."""

    @add_match(Quantifier)
    def quantifier_of_walked_body(self, quantifier):
        body = self.walk(quantifier.body)
        if body is quantifier.body:
            return quantifier
        return quantifier.apply(quantifier.head, body)


class EliminateImplications(LogicExpressionWalker):
    """
    Removes the implication occurrences of an expression.
    """

    @add_match(Implication(..., ...))
    def remove_implication(self, implication):
        c = self.walk(implication.consequent)
        a = self.walk(implication.antecedent)
        return self.walk(Disjunction((c, Negation(a))))


class RemoveTrivialOperationsMixin(PatternWalker):
    @add_match(NaryLogicOperator, lambda e: len(e.formulas) == 1)
    def remove_single(self, expression):
        return self.walk(expression.formulas[0])

    @add_match(
        Disjunction,
        lambda disjunction: Disjunction(()) in disjunction.formulas
    )
    def empty_disjunct(self, disjunction):
        formulas = tuple(
            f for f in disjunction.formulas if f != Disjunction(())
        )
        return self.walk(Disjunction(formulas))

    @add_match(Negation(Negation(...)))
    def remove_double_negation(self, expression):
        return self.walk(expression.formula.formula)


class NegationOfTruthValueMixin(PatternWalker):
    """¬⊥ ≡ ⊤ and ¬⊤ ≡ ⊥."""

    @add_match(Negation(Constant[bool]))
    def negation_of_truth_value(self, negation):
        return Constant[bool](not negation.formula.value)


class RemoveVacuousQuantifiersMixin(PatternWalker):
    """∃x ψ ≡ ∀x ψ ≡ ψ when x is not free in ψ."""

    @add_match(Quantifier)
    def quantifier(self, quantifier):
        """Walk the body and drop the quantifier if its variable is gone,
        as when the only disjunct with x is simplified away: such a
        quantifier is not built by `LogicExpressionWalker`, which rebuilds
        that of a simplified body, so that the body is simplified here."""
        body = self.walk(quantifier.body)
        if body is quantifier.body:
            return quantifier
        if quantifier.head not in extract_logic_free_variables(body):
            return body
        return self.walk(quantifier.apply(quantifier.head, body))


class SimplifyTruthValuesMixin(
    RemoveVacuousQuantifiersMixin, NegationOfTruthValueMixin
):
    """
    Simplify the truth values of a formula by the equivalences
    ⊥ ∧ φ ≡ ⊥, ⊤ ∧ φ ≡ φ, ⊥ ∨ φ ≡ φ, ¬⊥ ≡ ⊤, ¬⊤ ≡ ⊥, ∃x ⊥ ≡ ⊥ and
    ∀x ⊥ ≡ ⊥.
    """

    @add_match(Conjunction, lambda conjunction: FALSE in conjunction.formulas)
    def false_conjunct(self, conjunction):
        return FALSE

    @add_match(Conjunction, lambda conjunction: TRUE in conjunction.formulas)
    def true_conjunct(self, conjunction):
        formulas = tuple(f for f in conjunction.formulas if f != TRUE)
        if len(formulas) == 0:
            return TRUE
        return self.walk(Conjunction(formulas))

    @add_match(Disjunction, lambda disjunction: FALSE in disjunction.formulas)
    def false_disjunct(self, disjunction):
        formulas = tuple(f for f in disjunction.formulas if f != FALSE)
        if len(formulas) == 0:
            return FALSE
        return self.walk(Disjunction(formulas))

    @add_match(Disjunction, lambda disjunction: TRUE in disjunction.formulas)
    def true_disjunct(self, disjunction):
        return TRUE


def nary_op_has_duplicated_formulas(nary_op: NaryLogicOperator) -> bool:
    seen = set()
    for formula in nary_op.formulas:
        if formula in seen:
            return True
        seen.add(formula)
    return False


class RemoveDuplicatedConjunctsDisjunctsMixin(PatternWalker):
    @add_match(Disjunction, nary_op_has_duplicated_formulas)
    def disjunction(self, disjunction: Disjunction) -> Disjunction:
        return self.walk(self._nary_op_without_duplicates(disjunction))

    @add_match(Conjunction, nary_op_has_duplicated_formulas)
    def conjunction(self, conjunction: Conjunction) -> Conjunction:
        return self.walk(self._nary_op_without_duplicates(conjunction))

    @staticmethod
    def _nary_op_without_duplicates(
        nary_op: NaryLogicOperator,
    ) -> NaryLogicOperator:
        return nary_op.apply(tuple(OrderedSet(nary_op.formulas)))


class RemoveDuplicatedConjunctsDisjuncts(
    RemoveDuplicatedConjunctsDisjunctsMixin, LogicExpressionWalker
):
    pass


class MoveNegationsIntoConjunctionsMixin(PatternWalker):
    """¬(A ∧ B) ≡ ¬A ∨ ¬B"""
    @add_match(Negation(Conjunction(...)))
    def negated_conjunction(self, negation):
        conj = negation.formula
        formulas = map(lambda e: self.walk(Negation(e)), conj.formulas)
        return self.walk(Disjunction(tuple(formulas)))


class MoveNegationsIntoDisjunctionsMixin(PatternWalker):
    """¬(A ∨ B) ≡ ¬A ∧ ¬B"""
    @add_match(Negation(Disjunction(...)))
    def negated_disjunction(self, negation):
        disj = negation.formula
        formulas = map(lambda e: self.walk(Negation(e)), disj.formulas)
        return self.walk(Conjunction(tuple(formulas)))


class MoveNegationsToAtomsSimpleOperationsMixin(
    MoveNegationsIntoConjunctionsMixin,
    MoveNegationsIntoDisjunctionsMixin,
    PatternWalker
):
    """
    Moves the negations the furthest possible to the atoms. On
    conjunction, disjunction, and negation operations.
    """


class PullUniversalUpFromNegation(PatternWalker):
    @add_match(Negation(UniversalPredicate(..., ...)))
    def negated_universal(self, negation):
        quantifier = negation.formula
        x = quantifier.head
        return self.walk(ExistentialPredicate(x, Negation(quantifier.body)))


class PullExistentialUpFromNegation(PatternWalker):
    @add_match(Negation(ExistentialPredicate(..., ...)))
    def negated_existential(self, negation):
        quantifier = negation.formula
        x = quantifier.head
        return self.walk(UniversalPredicate(x, Negation(quantifier.body)))


class MoveNegationsToAtomsMixin(
    RemoveTrivialOperationsMixin,
    PullExistentialUpFromNegation,
    PullUniversalUpFromNegation,
    MoveNegationsToAtomsSimpleOperationsMixin,
    PatternWalker
):
    """
    Moves the negations the furthest possible to the atoms.
    Assumes that there are no implications in the expression.
    """
    pass


class MoveNegationsToAtoms(
    MoveNegationsToAtomsMixin,
    LogicExpressionWalker
):
    pass


class FONegELogicExpression(LogicExpressionWalker):
    """
    Walk a logic expression verifying that it is only in
    FO Neg Existential.
    """
    @add_match(UniversalPredicate)
    def abort_universal_predicate(self, expression):
        raise NotInFONegE(
            f"Formula {expression} not in FO Existental Negation"
        )

    @add_match(Implication)
    def abort_implication(self, expression):
        raise NotInFONegE(
            f"Formula {expression} not in FO Existental Negation"
        )


class MoveNegationsToAtomsInFONegE(
    MoveNegationsToAtomsSimpleOperationsMixin,
    PullUniversalUpFromNegation,
    FONegELogicExpression
):
    """
    Moves the negations the furthest possible to the atoms.
    Assumes that there are no implications in the expression.
    Expressions assumed to be in FO with existential and negation
    only.
    """
    pass


class FactorQuantifiersMixin(PatternWalker):
    """
    Factor quantifiers up on conjunctions and disjunctions.
    """
    @add_match(
        Disjunction,
        lambda exp: any(isinstance(f, Quantifier) for f in exp.formulas),
    )
    def disjunction_with_quantifiers(self, expression):
        expression = Disjunction(tuple(
            self.walk(formula)
            for formula in expression.formulas
        ))
        formulas, quantifiers = \
            self._extract_quantifiers_freshen_variables(expression)
        exp = Disjunction(tuple(formulas))
        for q in reversed(quantifiers):
            exp = q.apply(q.head, exp)
        return self.walk(exp)

    @add_match(
        Conjunction,
        lambda exp: any(isinstance(f, Quantifier) for f in exp.formulas),
    )
    def conjunction_with_quantifiers(self, expression):
        expression = Conjunction(tuple(
            self.walk(formula)
            for formula in expression.formulas
        ))
        formulas, quantifiers = \
            self._extract_quantifiers_freshen_variables(expression)
        exp = Conjunction(tuple(formulas))
        for q in reversed(quantifiers):
            exp = q.apply(q.head, exp)
        return self.walk(exp)

    @staticmethod
    def _extract_quantifiers_freshen_variables(expression):
        formulas = []
        quantifiers = []
        variables = extract_logic_free_variables(expression)
        for f in expression.formulas:
            while isinstance(f, Quantifier):
                if f.head in variables:
                    f = ReplaceVariables({f.head: f.head.fresh()}).walk(f)
                variables.add(f.head)
                quantifiers.append(f)
                f = f.body
            formulas.append(f)
        return formulas, quantifiers


class MoveQuantifiersUp(
    FactorQuantifiersMixin,
    PullUniversalUpFromNegation,
    PullExistentialUpFromNegation,
    LogicExpressionWalker
):
    """
    Moves the quantifiers up in order to format the expression
    in prenex normal form. Assumes the expression contains no implications
    and the variables of the quantifiers are not repeated.
    """
    pass


class MoveQuantifiersUpFONegE(FactorQuantifiersMixin, FONegELogicExpression):
    """
    Moves the quantifiers up in order to format the expression
    in prenex normal form. Assumes the expression contains no implications,
    that the variables of the quantifiers are not repeated, and that
    the query is in FO with Negation Existential as only quantifier.
    """
    pass


class FactorConjunctQuantifiers(FactorQuantifiersMixin, IdentityWalker):
    """A ∧ ∃X ψ ≡ ∃X (A ∧ ψ), for the conjuncts of a formula, the
    variables of X being renamed apart from those of A."""


class DesambiguateQuantifiedVariables(LogicExpressionWalker):
    """
    Replaces each quantified variable to a fresh one.
    """
    @add_match(
        NaryLogicOperator,
        lambda expression: len(expression.formulas) > 1
    )
    def nary_logic_operator(self, expression):
        # Each formula is walked, then the formulas after it are
        # freshened apart from the free variables of those left and the
        # bound variables of the formulas walked: a loop, not a recursion
        # on the formulas left, whose depth would be that of their number.
        # Freshening leaves the free variables, which are taken once.
        formulas = expression.formulas
        free_variables = [None] * len(formulas)
        free_variables[-1] = extract_logic_free_variables(formulas[-1])
        for i in range(len(formulas) - 2, -1, -1):
            free_variables[i] = (
                extract_logic_free_variables(formulas[i])
                | free_variables[i + 1]
            )
        walked = []
        rest = list(formulas)
        # the first formula has none before it to freshen it apart
        rest[0] = FreshenVariablesWhenQuantified(
            free_variables[1]
        ).walk(rest[0])
        while len(rest) > 1:
            walked.append(self.walk(rest[0]))
            avoided = (
                free_variables[len(walked) - 1]
                | ExtractBoundVariables().walk(walked[-1])
            )
            rest = [
                FreshenVariablesWhenQuantified(avoided).walk(formula)
                for formula in rest[1:]
            ]
        return expression.apply(
            tuple(walked) + self.walk(expression.apply(tuple(rest))).formulas
        )

    @add_match(Quantifier)
    def quantifier(self, expression):
        return expression.apply(
            expression.head,
            self.walk(expression.body)
        )

    @add_match(Implication)
    def implication(self, expression):
        convert_to_disjunction = Disjunction(
            (Negation(expression.antecedent), expression.consequent)
        )
        walked_disjunction = self.walk(convert_to_disjunction)

        if (
            isinstance(walked_disjunction, Disjunction) and
            len(walked_disjunction.formulas) == 2 and
            isinstance(walked_disjunction.formulas[0], Negation)
        ):
            return Implication(
                walked_disjunction.formulas[1],
                walked_disjunction.formulas[0].formula
            )
        else:
            return walked_disjunction


class FreshenVariablesWhenQuantified(LogicExpressionWalker):
    def __init__(self, free_variables):
        self.free_variables = free_variables

    @add_match(Quantifier)
    def replace_variable_in_quantifier(self, expression):
        head, body = expression.unapply()
        if head in self.free_variables:
            new_head = head.fresh()
            new_body = (
                ReplaceVariables({expression.head: new_head})
                .walk(expression.body)
            )
            head = new_head
            body = new_body

        free_variables = self.free_variables
        self.free_variables = set(free_variables) | {head}
        body = self.walk(body)
        self.free_variables = free_variables
        if head == expression.head and body is expression.body:
            # an ExpressionWalker walks again what was rebuilt
            return expression
        return expression.apply(head, body)


class ExtractBoundVariables(WalkLogicProgramAggregatingSets):
    @add_match(Quantifier)
    def quantifier(self, expression):
        return OrderedSet([expression.head]) | self.walk(expression.body)

    @add_match(FunctionApplication)
    def process_function_application(self, expression):
        return OrderedSet([])

    @add_match(Symbol)
    def process_symbol(self, expression):
        return OrderedSet([])


class ReplaceFreeSymbolWalker(ReplaceSymbolWalker):
    @add_match(Quantifier)
    def stop_if_bound(self, expression):
        s = expression.head
        r = self.symbol_replacements.pop(s, None)
        body = self.walk(expression.body)
        if r:
            self.symbol_replacements[s] = r
        if body is expression.body:
            return expression
        return expression.apply(s, body)


class UsedQuantifiers(PatternWalker):
    @add_match(FunctionApplication)
    def function(self, exp):
        return set()

    @add_match(Symbol)
    def symbol(self, exp):
        return set()

    @add_match(Negation)
    def negation(self, exp):
        return self.walk(exp.formula)

    @add_match(Disjunction)
    def disjunction(self, exp):
        return set.union(*self.walk(exp.formulas))

    @add_match(Implication)
    def implication(self, exp):
        return set.union(self.walk(exp.antecedent), self.walk(exp.consequent))

    @add_match(Conjunction)
    def conjunction(self, exp):
        return set.union(*self.walk(exp.formulas))

    @add_match(Quantifier)
    def quantifier(self, exp):
        return {exp} | self.walk(exp.body)


def _group_runs(expression):
    """The formulas of the n-ary *expression* where each maximal run of
    formulas that are not n-ary (atoms, negations, quantified formulas,
    which no distribution will turn into the dual connective) is one
    formula of the type of *expression*: ``a ∧ b ∧ (c ∨ d) ∧ e`` is
    ``(a ∧ b) ∧ (c ∨ d) ∧ e``. The operation being associative, it is the
    same expression, with as many formulas as there are n-ary formulas and
    runs between them.
    """
    units = []
    for is_nary, run in itertools.groupby(
        expression.formulas, lambda f: isinstance(f, NaryLogicOperator)
    ):
        run = tuple(run)
        units.extend(
            run if is_nary or len(run) == 1 else [expression.apply(run)]
        )
    return tuple(units)


class DistributeDisjunctions(
    QuantifierOfWalkedBodyMixin, LogicExpressionWalker
):
    @add_match(
        Disjunction,
        lambda e: len(e.formulas) > 2
        and any(isinstance(f, Conjunction) for f in e.formulas),
    )
    def split(self, expression):
        head, *rest = _group_runs(expression)
        if not rest[1:]:
            return self.walk(Disjunction((head, *rest)))
        rest = self.walk(Disjunction(tuple(rest)))
        new_exp = Disjunction((head, rest))
        return self.walk(new_exp)

    @add_match(Disjunction((..., Conjunction)))
    def rotate(self, expression):
        q, c = expression.formulas
        return self.walk(
            Conjunction(tuple(map(lambda p: Disjunction((q, p)), c.formulas)))
        )

    @add_match(Disjunction((Conjunction, ...)))
    def distribute(self, expression):
        c, q = expression.formulas
        return self.walk(
            Conjunction(tuple(map(lambda p: Disjunction((p, q)), c.formulas)))
        )


class DistributeConjunctions(
    QuantifierOfWalkedBodyMixin, LogicExpressionWalker
):
    @add_match(
        Conjunction,
        lambda e: len(e.formulas) > 2
        and any(isinstance(f, Disjunction) for f in e.formulas),
    )
    def split(self, expression):
        head, *rest = _group_runs(expression)
        if not rest[1:]:
            return self.walk(Conjunction((head, *rest)))
        rest = self.walk(Conjunction(tuple(rest)))
        new_exp = Conjunction((head, rest))
        return self.walk(new_exp)

    @add_match(Conjunction((..., Disjunction)))
    def rotate(self, expression):
        q, c = expression.formulas
        return self.walk(
            Disjunction(tuple(map(lambda p: Conjunction((q, p)), c.formulas)))
        )

    @add_match(Conjunction((Disjunction, ...)))
    def distribute(self, expression):
        c, q = expression.formulas
        return self.walk(
            Disjunction(tuple(map(lambda p: Conjunction((p, q)), c.formulas)))
        )


class CollapseDisjunctionsMixin(PatternWalker):
    @add_match(
        Disjunction,
        lambda e: any(isinstance(f, Disjunction) for f in e.formulas),
    )
    def disjunction(self, e):
        new_arg = []
        for f in map(self.walk, e.formulas):
            if isinstance(f, Disjunction):
                new_arg.extend(f.formulas)
            else:
                new_arg.append(f)
        return self.walk(Disjunction(tuple(new_arg)))


class CollapseDisjunctions(
    QuantifierOfWalkedBodyMixin, CollapseDisjunctionsMixin, ExpressionWalker
):
    pass


class CollapseConjunctionsMixin(PatternWalker):
    @add_match(
        Conjunction,
        lambda e: any(isinstance(f, Conjunction) for f in e.formulas),
    )
    def conjunction(self, e):
        new_arg = []
        for f in map(self.walk, e.formulas):
            if isinstance(f, Conjunction):
                new_arg.extend(f.formulas)
            else:
                new_arg.append(f)
        return self.walk(Conjunction(tuple(new_arg)))


class CollapseConjunctions(
    QuantifierOfWalkedBodyMixin, CollapseConjunctionsMixin, ExpressionWalker
):
    pass


class RemoveUniversalPredicates(LogicExpressionWalker):
    """
    Changes the universal predicates by equivalent expressions
    using existential quantifiers.
    """

    @add_match(UniversalPredicate)
    def universal(self, expression):
        return self.walk(
            Negation(
                ExistentialPredicate(
                    expression.head, Negation(self.walk(expression.body))
                )
            )
        )


class MakeExistentialsImplicit(LogicExpressionWalker):
    @add_match(ExistentialPredicate)
    def existential(self, expression):
        return self.walk(expression.body)


class MakeUniversalsImplicit(LogicExpressionWalker):
    @add_match(UniversalPredicate)
    def universal(self, expression):
        return self.walk(expression.body)


class RemoveExistentialOnVariables(LogicExpressionWalker):
    def __init__(self, variables_to_eliminate):
        self._variables_to_eliminate = variables_to_eliminate

    @add_match(ExistentialPredicate)
    def existential(self, expression):
        body = self.walk(expression.body)
        if expression.head in self._variables_to_eliminate:
            return body
        else:
            return ExistentialPredicate(expression.head, body)


def _with_kept_formulas(nary_op, kept):
    """*nary_op* with the formulas *kept*, itself if none or all of them
    are kept, the formula kept if it is only one."""
    if len(kept) in (0, len(nary_op.formulas)):
        return nary_op
    if len(kept) == 1:
        return kept[0]
    return nary_op.apply(kept)


def _not_using(formulas, bound):
    """The *formulas* in which none of the *bound* variables is free."""
    return frozenset(
        formula for formula in formulas
        if not extract_logic_free_variables(formula) & bound
    )


def _asserted_conjuncts(formulas):
    return frozenset(
        formula for formula in formulas
        if not isinstance(formula, Negation)
    )


def rewrite_given_asserted(conjunction, operator, rewrite):
    """The conjuncts of *conjunction*, those of type *operator* being
    rewritten by *rewrite* given the conjuncts asserted by
    *conjunction*."""
    asserted = _asserted_conjuncts(conjunction.formulas)
    return tuple(
        rewrite(formula, asserted) if isinstance(formula, operator)
        else formula
        for formula in conjunction.formulas
    )


def _without_asserted_conjuncts(formula, asserted, bound=frozenset()):
    """
    Remove from *formula*, a conjunction possibly within existentials,
    the conjuncts in *asserted* not using the *bound* variables. The
    formula is returned unchanged if no conjunct would be left.
    """
    if isinstance(formula, ExistentialPredicate):
        body = _without_asserted_conjuncts(
            formula.body, asserted, bound | {formula.head}
        )
        return formula.apply(formula.head, body)
    if not isinstance(formula, Conjunction):
        return formula
    asserted = _not_using(asserted, bound)
    return _with_kept_formulas(formula, tuple(
        conjunct for conjunct in formula.formulas
        if conjunct not in asserted
    ))


def _absorbed_negation(negation, asserted):
    return Negation(_without_asserted_conjuncts(negation.formula, asserted))


def _absorbed_negations(conjunction):
    """The conjuncts of *conjunction*, with the conjuncts asserted by
    *conjunction* removed from its negated conjunctions."""
    return rewrite_given_asserted(
        conjunction, Negation, _absorbed_negation
    )


class AbsorbAssertedConjunctsInNegations(LogicExpressionWalker):
    """
    Remove from the negated conjunctions of a conjunction the conjuncts
    it asserts, by the absorption law A ∧ ¬(A ∧ B) ≡ A ∧ ¬B. As
    ∃y (A ∧ B) ≡ A ∧ ∃y B when y is not free in A, this also holds for
    A ∧ ¬∃y (A ∧ B), the conjuncts in which y is free being kept.

    The equivalence holds in every interpretation, hence in every
    possible world of a probabilistic database. It removes, for
    instance, a probabilistic atom repeated within a negation, which
    can make a query liftable.

    A negated conjunction all of whose conjuncts are asserted is left
    unchanged, as it is a contradiction.
    """

    @add_match(
        Conjunction,
        lambda conjunction: (
            _absorbed_negations(conjunction) != conjunction.formulas
        )
    )
    def absorb_in_negations(self, conjunction):
        return self.walk(Conjunction(_absorbed_negations(conjunction)))


def is_contradiction(formula, asserted=frozenset(), bound=frozenset()):
    """
    Whether *formula*, a conjunction possibly within existentials, has a
    negated conjunct ¬A with A one of its conjuncts, or one of the
    *asserted* formulas not using the *bound* variables.
    """
    if isinstance(formula, ExistentialPredicate):
        return is_contradiction(
            formula.body, asserted, bound | {formula.head}
        )
    if isinstance(formula, Conjunction):
        conjuncts = formula.formulas
    else:
        conjuncts = (formula,)
    asserted = _asserted_conjuncts(conjuncts) | _not_using(asserted, bound)
    return any(
        isinstance(conjunct, Negation) and conjunct.formula in asserted
        for conjunct in conjuncts
    )


def _without_contradictions(disjunction, asserted):
    """
    The disjunction of the disjuncts of *disjunction* which are not
    contradictions given the *asserted* formulas, *disjunction* itself if
    there are none or all of them are.
    """
    return _with_kept_formulas(disjunction, tuple(
        disjunct for disjunct in disjunction.formulas
        if not is_contradiction(disjunct, asserted)
    ))


def _without_contradicting_disjuncts(conjunction):
    return rewrite_given_asserted(
        conjunction, Disjunction, _without_contradictions
    )


class RemoveContradictingDisjunctsMixin(PatternWalker):
    """
    Remove the disjuncts which are contradictions, a conjunction
    with a negated conjunct ¬A where A is one of its conjuncts or one
    asserted by a conjunction of which the disjunction is a conjunct:

        A ∧ (B ∨ (C ∧ ¬A)) ≡ A ∧ B,    B ∨ (A ∧ C ∧ ¬A) ≡ B,

    also through the existentials of the disjuncts, as long as they do not
    quantify a variable of A. A disjunction all of whose disjuncts are
    contradictions is left unchanged.

    The translation of a negated existential to rules gives such
    disjunctions: ¬∃y (B ∧ A), with y not free in A, is ¬∃y B ∨ ¬A.
    """

    @add_match(
        Disjunction,
        lambda disjunction: (
            _without_contradictions(disjunction, frozenset()) != disjunction
        )
    )
    def remove_contradictions(self, disjunction):
        return self.walk(_without_contradictions(disjunction, frozenset()))

    @add_match(
        Conjunction,
        lambda conjunction: (
            _without_contradicting_disjuncts(conjunction) !=
            conjunction.formulas
        )
    )
    def remove_disjuncts_contradicting_the_conjunction(self, conjunction):
        return self.walk(
            Conjunction(_without_contradicting_disjuncts(conjunction))
        )


class AbsorbAssertedConjuncts(
    RemoveVacuousQuantifiersMixin,
    RemoveContradictingDisjunctsMixin,
    CollapseConjunctionsMixin,
    AbsorbAssertedConjunctsInNegations,
):
    """
    Absorb the conjuncts asserted by a conjunction in its negations, see
    `AbsorbAssertedConjunctsInNegations`, and remove the disjuncts
    contradicting them, see `RemoveContradictingDisjunctsMixin`.
    """


class StandardiseApart(PatternWalker):
    """
    Rename each quantified variable to a fresh one, so that no variable is
    quantified twice, nor both free and quantified. The body of a
    quantifier is walked first, so that only the free occurrences of its
    variable are left to rename. A rebuilt expression is not walked again,
    as renaming to fresh variables always changes it.
    """
    @add_match(Quantifier)
    def quantifier(self, expression):
        body = self.walk(expression.body)
        fresh = expression.head.fresh()
        return expression.apply(
            fresh, ReplaceVariables({expression.head: fresh}).walk(body)
        )

    @add_match(NaryLogicOperator)
    def nary_logic_operator(self, expression):
        return expression.apply(tuple(
            self.walk(formula) for formula in expression.formulas
        ))

    @add_match(UnaryLogicOperator)
    def unary_logic_operator(self, expression):
        return expression.apply(self.walk(expression.formula))

    @add_match(FunctionApplication)
    def atom(self, expression):
        return expression

    @add_match(Constant)
    def logical_constant(self, expression):
        return expression


def standardise_apart(formula):
    """Rename the quantified variables of *formula*, see
    `StandardiseApart`."""
    return StandardiseApart().walk(formula)


def convert_to_pnf(expression):
    """Prenex normal form with the negations at the atoms, the matrix not
    being distributed: its size is that of `expression`."""
    walker = ChainedWalker(
        EliminateImplications,
        MoveNegationsToAtoms,
        DesambiguateQuantifiedVariables,
        MoveQuantifiersUp,
        RemoveTrivialOperations,
        CollapseDisjunctions,
        CollapseConjunctions,
    )
    return walker.walk(expression)


def convert_to_pnf_with_cnf_matrix(expression):
    walker = ChainedWalker(
        DistributeDisjunctions,
        CollapseDisjunctions,
        CollapseConjunctions,
    )
    return walker.walk(convert_to_pnf(expression))


def convert_to_pnf_with_dnf_matrix(expression):
    walker = ChainedWalker(
        DistributeConjunctions,
        CollapseDisjunctions,
        CollapseConjunctions,
    )
    return walker.walk(convert_to_pnf(expression))


class ExtractFOLFreeVariables(ExtractFreeVariablesWalker):
    @add_match(Implication)
    def extract_variables_s(self, exp):
        return self.walk(exp.consequent) | self.walk(exp.antecedent)


class DistributeUniversalQuantifiers(PatternWalker):
    @add_match(UniversalPredicate(..., Conjunction))
    def distribute_universal_quantifier(self, uq):
        return self.walk(
            Conjunction(
                tuple(map(self._apply_quantifier(uq.head), uq.body.formulas))
            )
        )

    def _apply_quantifier(self, var):
        def foo(exp):
            fv = ExtractFOLFreeVariables().walk(exp)
            if var in fv:
                exp = UniversalPredicate(var, exp)
            return exp

        return foo


class DistributeImplicationsWithConjunctiveHeads(PatternWalker):
    @add_match(Implication(Conjunction, ...))
    def distribute_implication_with_conjunctive_head(self, impl):
        return self.walk(
            Conjunction(
                tuple(
                    Implication(h, impl.antecedent)
                    for h in impl.consequent.formulas
                )
            )
        )


class RemoveTrivialOperations(
    RemoveTrivialOperationsMixin,
    RemoveDuplicatedConjunctsDisjunctsMixin,
    LogicExpressionWalker,
):
    pass


class PushExistentialsDownDisjunctionsMixin(PatternWalker):
    """
    Remove the existentials whose variable is not free in their body, and
    push the others into disjunctions, ∃v (A ∨ B) ≡ ∃v A ∨ ∃v B.
    """
    @add_match(
        ExistentialPredicate,
        lambda expression: (
            expression.head not in
            extract_logic_free_variables(expression.body)
        )
    )
    def remove_trivial_existential(self, expression):
        return self.walk(expression.body)

    @add_match(
        ExistentialPredicate(..., NaryLogicOperator),
        lambda e: len(e.body.formulas) == 1
    )
    def push_eliminate_trivial_operation(self, expression):
        return self.walk(
            ExistentialPredicate(expression.head, expression.body.formulas[0])
        )

    @add_match(ExistentialPredicate(..., Disjunction))
    def push_existential_down_disjunction(self, expression):
        variable = expression.head
        changed = False
        new_formulas = tuple()
        for formula in expression.body.formulas:
            if variable in extract_logic_free_variables(formula):
                changed = True
                formula = self.walk(ExistentialPredicate(variable, formula))
            new_formulas += (formula,)
        if changed:
            res = self.walk(Disjunction(new_formulas))
        else:
            res = expression
        return res


class PushExistentialsDownConjunctionsMixin(PatternWalker):
    """
    Push the existentials into conjunctions, ∃v (A ∧ B) ≡ A ∧ ∃v B when
    `v` is not free in `A`, keeping within them the conjuncts that share
    variables with negations of `v`, and swap nested existentials to push
    them.
    """
    @add_match(
        ExistentialPredicate(..., Conjunction),
        lambda expression: any(
            isinstance(formula, Negation) and
            expression.head in extract_logic_free_variables(formula)
            for formula in expression.body.formulas
        )
    )
    def dont_push_when_it_can_be_unsafe(self, expression):
        variable = expression.head
        body_formulas = tuple(
            self.walk(formula)
            for formula in expression.body.formulas
        )
        in_ = tuple()
        out_ = tuple()
        negative_logic_free_variables = set()
        for formula in body_formulas:
            if (
                isinstance(formula, Negation) and
                variable in extract_logic_free_variables(formula)
            ):
                negative_logic_free_variables |= extract_logic_free_variables(
                    formula
                )

        for formula in body_formulas:
            if (
                negative_logic_free_variables &
                extract_logic_free_variables(formula)
            ):
                in_ += (formula,)
            else:
                out_ += (formula,)

        if len(out_) == 0:
            res = ExistentialPredicate(variable, self.walk(Conjunction(in_)))
        else:
            res = self.walk(
                Conjunction((
                    ExistentialPredicate(variable, Conjunction(in_)),
                    Conjunction(out_)
                ))
            )
        return res

    @add_match(ExistentialPredicate(..., Conjunction))
    def push_existential_down(self, expression):
        variable = expression.head
        in_ = tuple()
        out_ = tuple()
        for formula in expression.body.formulas:
            if variable in extract_logic_free_variables(formula):
                in_ += (formula,)
            else:
                out_ += (formula,)

        if len(out_) == 0:
            res = ExistentialPredicate(variable, self.walk(Conjunction(in_)))
        elif len(in_) == 0:
            res = self.walk(Conjunction(out_))
        if len(in_) > 0 and len(out_) > 0:
            res = self.walk(
                Conjunction(
                    (
                        ExistentialPredicate(variable, Conjunction(in_)),
                    ) + out_
                )
            )
        return res

    @add_match(ExistentialPredicate(..., ExistentialPredicate))
    def nested_existential(self, expression):
        outer_var = expression.head
        new_body = self.walk(expression.body)
        if new_body != expression.body:
            expression = self.walk(
                ExistentialPredicate(outer_var, new_body)
            )
        elif self._moves_into_matrix(outer_var, expression.body):
            inner_var = expression.body.head
            inner_body = expression.body.body
            swapped_body = ExistentialPredicate(
                outer_var, inner_body
            )
            new_body = self.walk(swapped_body)
            if new_body != swapped_body:
                expression = self.walk(
                    ExistentialPredicate(inner_var, new_body)
                )
        return expression

    def _moves_into_matrix(self, variable, chain):
        """
        Whether ∃variable moves into the formula ψ under the existentials
        of `chain` = ∃y₁ … ∃yₖ ψ, which none of them moves into: walking
        ∃variable ψ changes it. Otherwise swapping ∃variable through the
        chain changes nothing, and trying each of the k swaps, each
        trying the swaps of the chain below, takes 2ᵏ walks.
        """
        matrix = chain
        while isinstance(matrix, ExistentialPredicate):
            matrix = matrix.body
        quantified = ExistentialPredicate(variable, matrix)
        return self.walk(quantified) != quantified


class PushExistentialsDownMixin(
    PushExistentialsDownDisjunctionsMixin,
    PushExistentialsDownConjunctionsMixin,
    CollapseConjunctionsMixin, CollapseDisjunctionsMixin,
    PatternWalker
):
    pass


class PushUniversalsDownMixin(
    CollapseConjunctionsMixin, CollapseDisjunctionsMixin,
    PatternWalker
):
    @add_match(
        UniversalPredicate,
        lambda expression: (
            expression.head not in
            extract_logic_free_variables(expression.body)
        )
    )
    def remove_trivial_universal(self, expression):
        return self.walk(expression.body)

    @add_match(
        UniversalPredicate(..., NaryLogicOperator),
        lambda e: len(e.body.formulas) == 1
    )
    def push_eliminate_trivial_operation(self, expression):
        return self.walk(
            expression.apply(expression.head, expression.body.formulas[0])
        )

    @add_match(UniversalPredicate(..., Conjunction))
    def push_universal_down_conjunction(self, expression):
        variable = expression.head
        changed = False
        new_formulas = tuple()
        for formula in expression.body.formulas:
            if variable in extract_logic_free_variables(formula):
                changed = True
                formula = self.walk(UniversalPredicate(variable, formula))
            new_formulas += (formula,)
        if changed:
            res = self.walk(Conjunction(new_formulas))
        else:
            res = expression
        return res

    @add_match(
        UniversalPredicate(..., Disjunction),
        lambda expression: any(
            expression.head not in extract_logic_free_variables(formula)
            for formula in expression.body.formulas
        )
    )
    def push_universal_down_disjunction(self, expression):
        variable = expression.head
        in_ = tuple()
        out_ = tuple()
        for formula in expression.body.formulas:
            if variable in extract_logic_free_variables(formula):
                in_ += (formula,)
            else:
                out_ += (formula,)

        if len(out_) == 0:
            res = UniversalPredicate(variable, self.walk(Conjunction(in_)))
        elif len(in_) == 0:
            res = self.walk(Disjunction(out_))
        if len(in_) > 0 and len(out_) > 0:
            res = self.walk(
                Disjunction(
                    (
                        UniversalPredicate(variable, Disjunction(in_)),
                    ) + out_
                )
            )
        return res


class PushExistentialsDown(PushExistentialsDownMixin, LogicExpressionWalker):
    pass


class PushUniversalsDown(PushUniversalsDownMixin, LogicExpressionWalker):
    pass


class PushQuantifiersDown(
    RemoveTrivialOperationsMixin,
    PushExistentialsDownMixin, PushUniversalsDownMixin,
    LogicExpressionWalker
):
    pass


class GuaranteeConjunction(IdentityWalker):
    @add_match(..., lambda e: not isinstance(e, Conjunction))
    def guarantee_conjunction(self, expression):
        return Conjunction((expression,))


class GuaranteeDisjunction(IdentityWalker):
    @add_match(..., lambda e: not isinstance(e, Disjunction))
    def guarantee_conjunction(self, expression):
        return Disjunction((expression,))


class CheckConjunctiveQueryWithNegation(LogicExpressionWalker):
    @add_match(Conjunction)
    def conjunction(self, expression):
        for f in expression.formulas:
            if isinstance(f, Conjunction) or not self.walk(f):
                return False

        return True

    @add_match(FunctionApplication)
    def f_app(self, expression):
        return True

    @add_match(Quantifier)
    def existential_predicate(self, expression):
        if isinstance(expression.body, Conjunction):
            return False

        return self.walk(expression.body)

    @add_match(Negation(FunctionApplication))
    def negation(self, expression):
        return True

    @add_match(...)
    def default(self, expression):
        return False


class ExtractConjunctiveQueryWithNegation(WalkLogicProgramAggregatingSets):
    @add_match(Conjunction, CheckConjunctiveQueryWithNegation().walk)
    def pure_conjunction(self, expression):
        return OrderedSet([expression])

    @add_match(NaryLogicOperator)
    def conjunction(self, expression):
        conjunctions = OrderedSet([])
        for f in expression.formulas:
            conjunctions |= self.walk(f)

        return conjunctions

    @add_match(Quantifier)
    def existential_predicate(self, expression):
        body = self.walk(expression.body)
        if body:
            return OrderedSet([expression])

        return OrderedSet([])

    @add_match(FunctionApplication)
    def f_app(self, expression):
        return OrderedSet([])

    @add_match(Negation)
    def neg(self, expression):
        return self.walk(expression.formula)


class RemoveExistentialPredicates(LogicExpressionWalker):
    @add_match(ExistentialPredicate)
    def existential_predicate(self, existential_predicate):
        return self.walk(existential_predicate.body)


def existential_variables_and_body(formula, nested=False):
    """The variables quantified by `formula`, or by its conjuncts
    (`FactorConjunctQuantifiers`), and the conjunction of their bodies,
    or, if `nested`, those of the conjuncts of the bodies too."""
    variables, body = ExtractExistentialPrefix().walk(
        FactorConjunctQuantifiers().walk(
            CollapseConjunctions().walk(
                RemoveTrivialOperations().walk(formula)
            )
        )
    )
    variables, body = set(variables), CollapseConjunctions().walk(body)
    if nested and variables:
        inner_variables, body = existential_variables_and_body(body, True)
        variables |= inner_variables
    return variables, body


def is_negation(formula):
    """Whether *formula* is a negation, but for trivial operations."""
    return isinstance(RemoveTrivialOperations().walk(formula), Negation)
