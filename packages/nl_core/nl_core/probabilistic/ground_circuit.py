"""The ground program of recursive atoms, solved one strongly connected
component at a time in a semiring."""
from collections import defaultdict

from nl_expr.exceptions import UnsupportedSolverError
from nl_expr.expression_walker import (
    PatternWalker, WalkExpressionsOnceMixin, add_match
)
from nl_expr.expressions import Definition, FunctionApplication
from nl_expr.logic import Conjunction, Disjunction, Negation

from ..datalog.expression_processing import strongly_connected_components


class Fact(Definition):
    """The probabilistic fact number ``variable``, an option of a probabilistic
    choice if ``choice``."""

    def __init__(self, variable, probability, choice=False):
        self.variable = variable
        self.probability = probability
        self.choice = choice


class References(WalkExpressionsOnceMixin, PatternWalker):
    """The ground atoms that a formula refers to, each once."""

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        return list(dict.fromkeys(
            key for formula in conjunction.formulas
            for key in self.walk(formula)
        ))

    @add_match(Disjunction)
    def disjunction(self, disjunction):
        return list(dict.fromkeys(
            key for formula in disjunction.formulas
            for key in self.walk(formula)
        ))

    @add_match(Negation)
    def negation(self, negation):
        return self.walk(negation.formula)

    @add_match(Fact)
    def fact(self, fact):
        return []

    @add_match(FunctionApplication)
    def atom(self, atom):
        return [atom]


def is_monus(conjunction):
    """Whether a conjunction is ``left and not right``."""
    return (
        len(conjunction.formulas) == 2
        and isinstance(conjunction.formulas[1], Negation)
    )


class RequiredReferences(References):
    """The ground atoms that a formula needs to be true: those that every
    disjunct of a disjunction needs, none for a negation."""

    @add_match(Conjunction, is_monus)
    def monus(self, conjunction):
        return self.walk(conjunction.formulas[0])

    @add_match(Disjunction)
    def disjunction(self, disjunction):
        required = [self.walk(formula) for formula in disjunction.formulas]
        return [
            key for key in required[0]
            if all(key in others for others in required[1:])
        ] if required else []

    @add_match(Negation)
    def negation(self, negation):
        return []


class NegatedReferences(References):
    """The ground atoms that a formula refers to under a negation, but
    those that the rest of the conjunction needs to be true anyway (see
    "Recursive predicates" in ``doc/probabilistic_lifting.rst``)."""

    @add_match(Conjunction, is_monus)
    def monus(self, conjunction):
        left, negation = conjunction.formulas
        required = set(RequiredReferences().walk(left))
        return self.walk(left) + [
            key for key in References().walk(negation.formula)
            if key not in required
        ]

    @add_match(Negation)
    def negation(self, negation):
        return References().walk(negation.formula)

    @add_match(FunctionApplication)
    def atom(self, atom):
        return []


class Evaluate(WalkExpressionsOnceMixin, PatternWalker):
    """
    The value in a semiring of a formula, None if it is False, given the
    `values` of the atoms: a semiring is a subclass with a rule for each of
    its operations, that of a ``Conjunction`` (its ``times``, one if
    empty), a ``Disjunction`` (its ``plus``), a :class:`Fact` and, if it has
    a ``monus``, a ``Conjunction`` that :func:`is_monus`. A node shared by
    several parts of a formula is evaluated once in the walk of the formula
    (``WalkExpressionsOnceMixin``), so its value must not depend on where
    it is in the formula. An instance evaluates one query, of which
    `choice_count` facts are options of a probabilistic choice: it keeps its
    `values` (and what a subclass keeps, as the variables of the SDDs) and
    serves one call of :func:`solve_components`, so a new one is built for
    each query.

    Every rule must handle a False formula, whose value is None, itself: a
    ``Conjunction`` rule gives None if one of its formulas is None, a
    ``Disjunction`` rule keeps the formulas that are not None and gives
    None if there is none left (the atoms of a recursive component start
    False, so a rule that does not handle None fails on the first recursive
    query), and an operation without a rule raises
    ``NeuroLangPatternMatchingNoMatch``.

    The rules of a subclass are tried before those of its parents, and the
    first that matches is used, so the rule of the ``monus`` (a
    ``Conjunction`` with the guard :func:`is_monus`) must be declared
    before the rule of a plain ``Conjunction`` in a class, and be declared
    again by a subclass that overrides the rule of the ``Conjunction``:
    otherwise the rule of the plain ``Conjunction`` evaluates ``left and
    not right``, and the rule of the ``Negation`` declines its second
    formula as if the semiring had no ``monus``.

    The solution of :func:`solve_components` is exact only for a ``plus``
    that is idempotent and absorbing, as the SDDs or :math:`(\\max, \\times)`
    if no derivation shares a fact, with values that can be compared for
    equality, and for references to atoms in positive positions. For a
    counting or sum-product semiring on cyclic data the values never stop
    changing, which :func:`solve_components` declines. A ``monus`` must
    satisfy ``monus(l, r) = monus(l, r[a := 1])`` for each atom ``a`` that
    ``l`` requires, as the SDDs do (the value of ``l`` implies that of
    ``a``): see "Recursive predicates" in
    ``doc/probabilistic_lifting.rst``.
    """

    def __init__(self, choice_count=0):
        self.choice_count = choice_count
        self.values = {}

    @add_match(Negation)
    def negation(self, negation):
        raise UnsupportedSolverError(
            "A negation or a probabilistic choice needs a semiring with a "
            "monus rule, and a negation is only supported as `left and not "
            "right`."
        )

    @add_match(FunctionApplication)
    def atom(self, atom):
        return self.values.get(atom)

    def finalize(self, values):
        """The result of the values of the rows."""
        return values


def solve_components(program, roots, semiring):
    """
    Evaluate the rules of some ground atoms, a strongly connected
    component of the atoms that refer to each other at a time, in the order
    of their dependencies. The atoms of a recursive component start False and
    are updated in turn, each after the atoms its formula refers to (in the
    post-order of a depth first search from the roots, which also fixes the
    order in which a semiring meets the facts), until none changes; an atom
    none of whose references changed is not evaluated again. The result is
    the least fixpoint, which is the value of their derivations without a
    cycle. The references and the argument are in the section "Recursive
    predicates" of ``doc/probabilistic_lifting.rst``.

    Parameters
    ----------
    program : Union
        The ground program: an ``Implication`` of each ground atom, a
        ``FunctionApplication``, from its formula: a :class:`Fact`, a ground
        atom, or a ``Conjunction`` (true if empty), a ``Disjunction`` or a
        ``Conjunction`` of a formula and the ``Negation`` of another (``left
        and not right``) of formulas. An atom without a rule is False.
    roots : list
        The formulas to evaluate, that refer to the atoms of `program`.
    semiring : Evaluate
        A semiring, whose `values` are those of the atoms on return. An
        instance serves one call: its `values` are not reset.

    Returns
    -------
    list
        The value of each root, None if it is False.

    Raises
    ------
    UnsupportedSolverError
        If an atom of a recursive component is negated in the formula of an
        atom of the same component, or if the values of a component still
        change after as many rounds as it has atoms plus one: the height of
        a minimal proof tree is at most the number of atoms of its
        component, so they would not converge.
    """
    formulas = {rule.consequent: rule.antecedent for rule in program.formulas}
    references = References()
    depends_on, dependencies_first = {}, []
    # depth first, in the order of the formulas
    stack = [
        (key, False) for root in reversed(roots)
        for key in reversed(references.walk(root))
    ]
    while stack:
        key, below = stack.pop()
        if below:
            dependencies_first.append(key)
        elif key in formulas and key not in depends_on:
            depends_on[key] = dict.fromkeys(references.walk(formulas[key]))
            stack.append((key, True))
            stack.extend((ref, False) for ref in reversed(depends_on[key]))
    component = strongly_connected_components(depends_on)
    components = defaultdict(list)
    for key in dependencies_first:  # the atoms below first
        components[component[key]].append(key)
    used_by = defaultdict(list)
    for key, used in depends_on.items():
        for ref in used:
            used_by[ref].append(key)

    values = semiring.values
    stale = set(depends_on)  # not evaluated, or a reference changed since

    def update(key):
        """Evaluate the atom again if it is stale; whether its value
        changed."""
        if key not in stale:
            return False
        stale.discard(key)
        old = values.get(key)
        values[key] = new = semiring.walk(formulas[key])
        if old is None or new is None:
            different = old is not new
        else:
            different = old != new
        if different:
            stale.update(used_by[key])
        return different

    negated_references = NegatedReferences()
    for index in sorted(components):
        keys = components[index]
        recursive = len(keys) > 1 or keys[0] in depends_on[keys[0]]
        members = set(keys)
        if recursive and any(
            members.intersection(negated_references.walk(formulas[key]))
            for key in keys
        ):
            raise UnsupportedSolverError(
                "An atom is negated in the formula of an atom of its own "
                "recursive component: the least fixpoint is not defined."
            )
        for _ in range(len(keys) + 1):
            if not any([update(key) for key in keys]) or not recursive:
                break
        else:
            raise UnsupportedSolverError(
                "The values of the recursive atoms do not converge: the "
                "semiring is not idempotent."
            )
    return [semiring.walk(root) for root in roots]
