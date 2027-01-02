"""The ground program of recursive atoms, solved one strongly connected
component at a time in a semiring."""
from collections import defaultdict

from nl_expr.config import config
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


class ConjoinedReferences(WalkExpressionsOnceMixin, PatternWalker):
    """The greatest number of references to the atoms `keys` that a
    derivation of a formula conjoins: at most one in each formula of a
    recursive component if its rules are linear, whose derivations are
    then chains."""

    def __init__(self, keys):
        self.keys = keys

    @add_match(Conjunction, is_monus)
    def monus(self, conjunction):
        return self.walk(conjunction.formulas[0])

    @add_match(Conjunction)
    def conjunction(self, conjunction):
        return sum(self.walk(formula) for formula in conjunction.formulas)

    @add_match(Disjunction)
    def disjunction(self, disjunction):
        return max(map(self.walk, disjunction.formulas), default=0)

    @add_match(Negation)
    def negation(self, negation):
        return self.walk(negation.formula)

    @add_match(Fact)
    def fact(self, fact):
        return 0

    @add_match(FunctionApplication)
    def atom(self, atom):
        return int(atom in self.keys)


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

    `idempotent` is True for a semiring whose ``plus`` is idempotent and
    absorbs ``times``: ``a plus (a times b) = a`` for all values ``a`` and
    ``b`` (so ``a plus a = a``), as that of the SDDs. It is the property
    that the proof of the breaking of the cycles needs (see "Recursive
    predicates" in ``doc/probabilistic_lifting.rst``), and
    :func:`solve_components` breaks the cycles of a component only for such
    a semiring, and takes the others to their least fixpoint. It is False
    unless a semiring sets it, and a subclass inherits it, so one that
    changes ``plus`` sets it again. A ``plus`` that is idempotent but does
    not absorb ``times`` (:math:`(\\max, +)` with positive weights) is not
    enough.
    """

    idempotent = False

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

    def prepare(self, program, roots):
        """Called before `roots` and the rules of `program` are evaluated."""

    def finalize(self, values):
        """The result of the values of the rows."""
        return values


class ReferredStates(References):
    """
    The states that the formula of an atom of a recursive component `keys`
    of linear rules refers to, given the atoms above it (:meth:`children`):
    a reference to an atom that is not above it, a pair of that atom and its
    region, the atoms it reaches without going through those above it, as
    a set of bits of `keys`; a reference to an atom that is above it is
    False, and has no state. See "Recursive predicates" in
    ``doc/probabilistic_lifting.rst``.
    """

    def __init__(self, keys, depends_on, formulas):
        self.bits = {key: 1 << position for position, key in enumerate(keys)}
        self.successors = {
            key: [atom for atom in depends_on[key] if atom in self.bits]
            for key in keys
        }
        self.whole = (1 << len(keys)) - 1
        self.formulas = formulas

    def region(self, key, allowed):
        """The bits of the atoms that `key` reaches through those
        `allowed`."""
        reached, stack = self.bits[key], [key]
        while stack:
            for atom in self.successors[stack.pop()]:
                bit = self.bits[atom]
                if allowed & bit and not reached & bit:
                    reached |= bit
                    stack.append(atom)
        return reached

    def children(self, state):
        """The states that the formula of the `state` (an atom and its
        region) refers to."""
        key, region = state
        self.allowed = region & ~self.bits[key]
        return self.walk(self.formulas[key])

    @add_match(FunctionApplication)
    def atom(self, atom):
        if self.allowed & self.bits.get(atom, 0):
            return [(atom, self.region(atom, self.allowed))]
        return []


def break_cycles(keys, entries, depends_on, formulas, semiring, limit):
    """
    The values of the `entries` of the recursive component `keys` of linear
    rules, from their derivations in which no atom is below itself, in
    ``semiring.values``. The value of an atom whose ancestors are `A` is
    that of its formula with the atoms of `A` False, and depends on `A`
    through its region alone (:class:`ReferredStates`): each state, an atom
    and its region, is evaluated once, with the atoms of the states it
    refers to, evaluated before, given their values.

    The states that the entries refer to and, in turn, those they refer to
    are collected from the formulas by :meth:`ReferredStates.children`,
    one state at a time with a list of those to visit, so as not to recurse
    once per atom of a long cycle. Each state refers to states of strictly
    smaller regions: they are a graph without cycles, whose components
    :func:`strongly_connected_components` numbers dependencies first, the
    order of evaluation.

    Returns
    -------
    bool
        Whether the `entries` have their values, False if the component has
        more than `limit` states: it is then left to the least fixpoint.
    """
    referred = ReferredStates(keys, depends_on, formulas)
    starts = [(key, referred.whole) for key in entries]
    children, to_visit = {}, starts[::-1]
    while to_visit:
        state = to_visit.pop()
        if state not in children:
            if len(children) == limit:
                return False
            # The last first, as the semiring numbers the variables of its
            # facts in the order of its first evaluation, which sets the
            # size of the diagrams: without it, a grid of 5 by 5 nodes with
            # its edges both ways builds 1,162,624 SDD nodes instead of
            # 406,297.
            children[state] = referred.children(state)[::-1]
            to_visit.extend(children[state])
    order = strongly_connected_components(children)
    values, solved = semiring.values, {}
    for key, region in sorted(children, key=order.get):
        # Keeps the invariant that the proof in the documentation uses: the
        # atoms that a state refers to have the values of their states, the
        # others none. No test can pin it by values: an outdated value is that
        # of some state of the atom, never above its least fixpoint. It also
        # bounds the size of the diagrams: without it, a grid of 5 by 5
        # nodes with its edges both ways and the complete graph of 8 nodes do
        # not finish, and use some 12 GB.
        for atom in referred.successors[key]:
            values.pop(atom, None)
        for child in children[key, region]:
            if solved[child] is not None:
                values[child[0]] = solved[child]
        solved[key, region] = semiring.walk(formulas[key])
    for key in keys:
        values.pop(key, None)
    for start in starts:
        if solved[start] is not None:
            values[start[0]] = solved[start]
    return True


def component_referrers(roots, depends_on, component):
    """The formulas outside each component that refer to its atoms, the
    index of a root or an atom of another component, and the atoms of the
    component they refer to."""
    references = References()
    referrers, entries = defaultdict(set), defaultdict(dict)
    pairs = (
        *((index, references.walk(root)) for index, root in enumerate(roots)),
        *depends_on.items()
    )
    for referrer, keys in pairs:
        for key in keys:
            if key in depends_on and component.get(referrer) != component[key]:
                referrers[component[key]].add(referrer)
                entries[component[key]][key] = None
    return referrers, entries


def solve_components(program, roots, semiring):
    """
    Evaluate the rules of some ground atoms, a strongly connected
    component of the atoms that refer to each other at a time, in the order
    of their dependencies. The atoms of a recursive component start False and
    are updated in turn until none changes: the least fixpoint, which is the
    value of their derivations without a cycle. If ``[PROBABILISTIC_SOLVER]
    max_cycle_breaking_states`` is not 0 (it is 0, off, by default), a
    recursive component of linear rules (:class:`ConjoinedReferences`) that
    exactly one formula refers to, a root or the formula of an atom of
    another component, has instead, if the semiring is
    `Evaluate.idempotent`, the values of the atoms it refers to from
    :func:`break_cycles`, the same, unless it has more states than that
    limit; its other atoms have no value. A component that is one simple
    cycle, each atom referring to one atom of it, keeps the fixpoint: its
    updates are as many as its atoms, its states about as many squared. The
    references and the argument are in the section "Recursive predicates" of
    ``doc/probabilistic_lifting.rst``.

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
        A semiring, whose `values` are those of the atoms it evaluated on
        return, but for the atoms of a recursive component whose cycles are
        broken that no formula outside the component refers to: they have
        none. An instance serves one call: its `values` are not reset.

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
    depends_on = {}
    stack = [key for root in roots for key in references.walk(root)]
    while stack:
        key = stack.pop()
        if key in formulas and key not in depends_on:
            depends_on[key] = dict.fromkeys(references.walk(formulas[key]))
            stack.extend(depends_on[key])
    component = strongly_connected_components(depends_on)
    components = defaultdict(list)
    for key in reversed(depends_on):  # the atoms below first
        components[component[key]].append(key)
    limit = None  # read at the first recursive component it may apply to

    values = semiring.values

    def update(key):
        """Evaluate the atom again; whether its value changed."""
        old = values.get(key)
        values[key] = new = semiring.walk(formulas[key])
        if old is None or new is None:
            return old is not new
        return old != new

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
        if recursive and semiring.idempotent and limit is None:
            limit = config.getint(
                "PROBABILISTIC_SOLVER", "max_cycle_breaking_states"
            )
            if limit:
                referrers, entries = component_referrers(
                    roots, depends_on, component
                )
        if (
            recursive and semiring.idempotent and limit
            and len(referrers[index]) == 1
            and any(
                len(members.intersection(depends_on[key])) > 1 for key in keys
            )
            and max(
                map(ConjoinedReferences(members).walk, map(formulas.get, keys))
            ) <= 1
            and break_cycles(
                keys, entries[index], depends_on, formulas, semiring, limit
            )
        ):
            continue
        for _ in range(len(keys) + 1):
            if not any([update(key) for key in keys]) or not recursive:
                break
        else:
            raise UnsupportedSolverError(
                "The values of the recursive atoms do not converge: the "
                "semiring is not idempotent."
            )
    return [semiring.walk(root) for root in roots]
