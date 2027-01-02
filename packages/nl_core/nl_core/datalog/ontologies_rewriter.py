import warnings
from functools import cached_property
from itertools import permutations, product

from nl_expr.config import config
from nl_expr.exceptions import (
    NegativeFormulaNotSafeRangeException,
    NeuroLangException,
    NeuroLangWarning,
)
from nl_expr.expression_walker import (
    PatternWalker,
    ReplaceExpressionWalker,
    ReplaceSymbolWalker,
    add_match,
    expression_iterator,
)
from nl_expr.expressions import FunctionApplication, Symbol
from nl_expr.logic import (
    FALSE, Conjunction, Constant, Disjunction, Implication,
    NaryLogicOperator, Negation, Union
)
from nl_expr.logic.expression_processing import (
    ExtractFreeVariablesWalker,
    extract_conjuncts,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import (
    CollapseConjunctions,
    LogicExpressionWalker,
    RemoveDuplicatedConjunctsDisjuncts,
)
from nl_expr.logic.unification import apply_substitution, most_general_unifier
from .expression_processing import (
    conjunct_if_needed,
    extract_logic_atoms,
    extract_logic_predicates,
    recursive_components,
)
from ..probabilistic.containment import is_contained_rule
from .constraints_representation import open_world_negations
from .magic_sets import symbols_depending_on
from .ontologies_parser import RightImplication


CUT_WARNING = (
    "The rewriting of a query with the constraints of the ontologies was "
    "cut after {limit} queries ([ONTOLOGIES] max_rewritings): its answers "
    "are sound for queries without negation, aggregation or probabilities, "
    "but may be incomplete."
)


class CutRewritingWarning(NeuroLangWarning):
    """The rewriting was cut at ``max_rewritings``: its answers may be
    incomplete."""


warnings.filterwarnings(
    "always", category=CutRewritingWarning, append=True
)


def constraints_that_can_hold(constraints, holds):
    """
    Return the ``constraints``, indexed by the name of their consequent's
    predicate as ``get_constraints`` does, whose antecedent can hold: each
    of its predicates is in ``holds`` or is the consequent of such a
    constraint. A rewriting step with another constraint gives a rule
    whose body never holds.
    """
    holding = set(holds)
    while True:
        kept = {
            name: {
                sigma for sigma in sigmas
                if all(
                    atom.functor in holding
                    for atom in extract_logic_atoms(sigma.antecedent)
                    if isinstance(atom.functor, Symbol)  # not a function
                )
            }
            for name, sigmas in constraints.items()
        }
        heads = {
            sigma.consequent.functor
            for sigmas in kept.values() for sigma in sigmas
        }
        if heads <= holding:
            return {name: sigmas for name, sigmas in kept.items() if sigmas}
        holding |= heads


def valued_rules(constraints, holds, rules):
    """
    Return the ``rules`` without a positive atom over a consequent of the
    ``constraints`` that has no values, and without the negated atoms over
    them, which hold, the predicates with values, from ``holds`` and the
    heads of these rules, and the constraints without existential
    variables that can hold from them.
    """
    without_existentials = {
        name: {s for s in sigmas if not _existential_variables(s)}
        for name, sigmas in constraints.items()
    }
    valued, heads = set(holds), None
    while heads is None or not heads <= valued:
        valued |= heads or set()
        full = constraints_that_can_hold(without_existentials, valued)
        unvalued = {
            sigma.consequent.functor for sigmas in constraints.values()
            for sigma in sigmas if sigma.consequent.functor.name not in full
        } - valued
        kept = [
            rule.apply(rule.consequent, conjunct_if_needed(tuple(
                conjunct for conjunct in extract_conjuncts(rule.antecedent)
                if not (
                    isinstance(conjunct, Negation)
                    and unvalued & {
                        atom.functor
                        for atom in extract_logic_atoms(conjunct)
                    }
                )
            )))
            for rule in rules if not unvalued & {
                predicate.functor
                for predicate in extract_logic_predicates(rule.antecedent)
                if isinstance(predicate, FunctionApplication)
            }
        ]
        heads = {
            rule.consequent.functor for rule in kept
            if rule.consequent.functor.name in constraints
        }
    return kept, valued, full


def chase_rules(constraints, holds, rules, edb):
    """
    Return ``rules`` with, as Datalog rules, the ``constraints`` without
    existential variables that can hold from ``holds`` and that ``rules``
    depend on, as ``valued_rules`` keeps them. A predicate these derive that
    is in ``edb``, those with facts, extensional or probabilistic, or that
    no rule of ``rules`` defines is replaced by a fresh one, which copies
    its facts if it has them: a rule cannot derive into them.

    Returns
    -------
    tuple of Implication, dict of str to Symbol
        the rules, and the fresh predicate replacing each predicate, by
        name.
    """
    rules, _, full = valued_rules(constraints, holds, rules)
    chase, seen, todo = [], set(), list(rules)
    while todo:
        for atom in extract_logic_atoms(todo.pop().antecedent):
            name = getattr(atom.functor, "name", None)
            if name not in seen:
                seen.add(name)
                for sigma in full.get(name, ()):
                    chase.append(
                        Implication(sigma.consequent, sigma.antecedent)
                    )
                    todo.append(sigma)
    heads = {
        rule.consequent.functor: rule.consequent for rule in rules + chase
    }
    defined = {rule.consequent.functor for rule in rules}
    copies = {
        p.name: Symbol.fresh() for p in heads if p in edb or p not in defined
    }
    copy_rules = []
    for name, copy in copies.items():
        if Symbol(name) in edb:
            args = tuple(Symbol.fresh() for _ in heads[Symbol(name)].args)
            copy_rules.append(Implication(copy(*args), Symbol(name)(*args)))
    return tuple(
        ReplaceSymbolWalker(copies).walk(Union(tuple(rules) + tuple(chase)))
        .formulas
    ) + tuple(copy_rules), copies


class ExtractFreeVariablesRightImplicationWalker(ExtractFreeVariablesWalker):
    @add_match(RightImplication)
    def extract_variables_s(self, expression):
        return self.walk(expression.consequent) - self.walk(expression.antecedent)


def _arguments(formula):
    """The arguments of an atom of a relation, the symbols of another
    formula, as of ``¬p(x)`` or ``v = x + y``."""
    if isinstance(getattr(formula, "functor", None), Symbol):
        return formula.args
    return formula._symbols


def _existential_variables(sigma):
    return sigma.computed_once(_free_variables_of_the_head)


def _free_variables_of_the_head(sigma):
    return ExtractFreeVariablesRightImplicationWalker().walk(sigma)


def _projects(sigma):
    """Whether the body of ``sigma`` is one atom with a variable out of its
    head, as ``p(x, y) → C(x)``: the head may hold of named values only
    while the body holds of an unnamed one."""
    return isinstance(sigma.antecedent, FunctionApplication) and bool(
        set(sigma.antecedent.args) - set(sigma.consequent.args)
    )


def projecting_rules(constraints):
    """The ``constraints`` whose body is one atom with a variable out of
    their head, as the domain ``p(x, y) → D(x)``, as rules. Their head can
    hold of named values through an unnamed one, which only the rewriting
    of their body finds: the chase applies their rewritings."""
    return tuple(
        Implication(sigma.consequent, sigma.antecedent)
        for sigmas in constraints.values() for sigma in sigmas
        if _projects(sigma) and not _existential_variables(sigma)
    )


def _repeated_functors(q):
    """The predicates of two atoms or more of ``q``."""
    seen, repeated = set(), set()
    for f in getattr(q.antecedent, "formulas", (q.antecedent,)):
        functor = getattr(f, "functor", None)
        (repeated if functor in seen else seen).add(functor)
    return repeated


def _numbered(q):
    """``q`` with its variables out of the head numbered along its atoms, in
    the order of their predicates: the same for most queries that differ
    only by the names of these variables."""
    variables = extract_logic_free_variables(q)
    unnamed = ReplaceSymbolWalker({v.name: Symbol("") for v in variables})
    body = Conjunction(tuple(sorted(
        getattr(q.antecedent, "formulas", (q.antecedent,)),
        key=lambda formula: str(unnamed.walk(formula)),
    )))
    order = dict.fromkeys(
        e for _, e in expression_iterator(body) if e in variables
    )
    return ReplaceSymbolWalker({
        v.name: Symbol(str(i)) for i, v in enumerate(order)
    }).walk(Implication(q.consequent, body))


def _chased_only(sigma):
    """Whether a rewriting with ``sigma`` never ends: its body has two
    atoms of its head's predicate, as ``p(x, y) ∧ p(y, z) → p(x, z)``, or
    another atom and one with a variable out of the head, as
    ``S(x, y) ∧ U(y) → U(x)``, which each rewriting step renews. With a
    body of one atom, as ``p(x, y) → ∃z p(y, z)``, no query grows."""
    same = [
        atom for atom in extract_logic_atoms(sigma.antecedent)
        if atom.functor == sigma.consequent.functor
    ]
    return len(same) > 1 or isinstance(sigma.antecedent, Conjunction) and any(
        set(atom.args) - set(sigma.consequent.args) for atom in same
    )


def _instance(general, atom):
    """The substitution of the variables of the atom ``general`` that makes
    it ``atom``, or None."""
    unifier = most_general_unifier(general, atom)
    if unifier is None or set(unifier[0]) & atom._symbols:
        return None
    return unifier[0]


def open_world_partners(constraints, disjointness):
    """
    Return, by the functor of ``P``, the pairs ``(P(u), D(s))`` such that
    ``P(u)`` entails ``C(s)`` for a disjointness axiom ``C(s) ∧ D(s) → ⊥``
    of ``disjointness``, the pairs ``(arity, (C, D))`` of names of
    predicates: ``P(u) ∧ D(s)`` is then forbidden. They are
    the rewritings ``q(s) ← P(u)`` of one atom of the queries
    ``q(s) ← C(s)`` with the ``constraints`` (indexed as
    ``get_constraints`` does) whose body is one atom, those of DL-Lite,
    for which the rewriting is finite: the subclasses, subproperties,
    inverses and domains and ranges of ``C``, and the classes whose
    members have a value of a property with domain or range ``C``. The
    variables of each pair are fresh.
    """
    queries, partners = [], {}
    for arity, names in disjointness:
        s = tuple(Symbol.fresh() for _ in range(arity))
        for disjoint, other in permutations(
            Symbol(name)(*s) for name in names
        ):
            head = Symbol.fresh()(*disjoint.args)
            queries.append(Implication(head, disjoint))
            partners[head.functor] = head, other
    linear = {
        name: {
            sigma for sigma in sigmas
            if isinstance(sigma.antecedent, FunctionApplication)
        }
        for name, sigmas in constraints.items()
    }
    pairs = []
    for rule in OntologyRewriter(Union(tuple(queries)), linear).Xrewrite():
        if not isinstance(rule.antecedent, FunctionApplication):
            continue
        head, other = partners[rule.consequent.functor]
        substitution = _instance(head, rule.consequent)
        if substitution is not None:
            pair = Conjunction((
                rule.antecedent, apply_substitution(other, substitution)
            ))
            pair = apply_substitution(pair, {
                v: Symbol.fresh() for v in extract_logic_free_variables(pair)
            })
            pairs.append(pair.formulas)
    by_functor = {}
    for pair in dict.fromkeys(pairs):
        by_functor.setdefault(pair[0].functor, []).append(pair)
    return {functor: tuple(pairs) for functor, pairs in by_functor.items()}


class RewriteOpenWorldNegationMixin(PatternWalker):
    """
    The negation ``¬P(t)`` of a predicate ``P`` of an open-world ontology,
    of the arity ``open_world[P]``, holds when the ontology entails that
    ``P(t)`` is false: for its ``partners`` ``(P(u), D(s))`` (see
    `open_world_partners`), when ``D(s)`` holds with ``P(u) = P(t)``. It
    is rewritten into the disjunction of these atoms ``D(s)``, one of them
    or ``⊥`` without. The negations of the other predicates are left as
    they are.
    """

    def __init__(self, open_world=None, partners=None):
        self.open_world = open_world or {}
        self.partners = partners or {}

    @add_match(Negation(FunctionApplication(Symbol, ...)))
    def negation_of_atom(self, negation):
        atom = negation.formula
        arity = self.open_world.get(atom.functor)
        if arity is None:
            return negation
        if len(atom.args) != arity:
            raise NeuroLangException(
                f"{atom.functor.name} of an ontology loaded with negation "
                f"'open' has {arity} arguments, not {len(atom.args)}"
            )
        disjuncts = tuple(dict.fromkeys(
            apply_substitution(other, substitution)
            for general, other in self.partners.get(atom.functor, ())
            if (substitution := _instance(general, atom)) is not None
        ))
        if len(disjuncts) == 1:
            return disjuncts[0]
        return Disjunction(disjuncts) if disjuncts else FALSE


class RewriteOpenWorldNegation(
    RewriteOpenWorldNegationMixin, LogicExpressionWalker
):
    pass


def rewrite_open_world_negations(rule, open_world, partners):
    """
    Return ``rule`` with its negations of the predicates ``open_world`` of
    open-world ontologies rewritten (see `RewriteOpenWorldNegationMixin`),
    the rules of the auxiliary predicate it reads, and its atom, if any.
    With one disjoint atom for each negation, the rule is one conjunction.
    Otherwise it is ``H ← aux(v)``, over the variables ``v`` of its body in
    its head ``H``, with a rule ``aux(v) ← B`` for each conjunction ``B``
    of the disjunctive normal form of its body, none if there is none: an
    aggregation, or a probability, of ``H`` is over the union of them, as
    for any rule, and the ontology rewrites each, an existential with the
    disjoint atoms. Such a negation is of an atom whose arguments are
    variables or constants, and, as any negation, its variables must be in
    the positive literals of its rule: the atoms it is rewritten into
    would bind them, changing its meaning.
    """
    literals = getattr(rule.antecedent, "formulas", (rule.antecedent,))
    variables = extract_logic_free_variables(Conjunction(tuple(
        literal for literal in literals if not isinstance(literal, Negation)
    )))
    for negation in open_world_negations(rule.antecedent, open_world):
        if negation not in literals or not all(
            isinstance(arg, (Symbol, Constant))
            for arg in getattr(negation.formula, "args", (None,))
        ):
            raise NeuroLangException(
                "The negation of a predicate of an ontology loaded "
                "with negation 'open' applies to an atom of the body "
                "whose arguments are variables or constants, not to "
                f"{negation.formula}"
            )
        if not extract_logic_free_variables(negation) <= variables:
            raise NegativeFormulaNotSafeRangeException(negation)
    rewrite = RewriteOpenWorldNegation(open_world, partners)
    bodies = tuple(
        Conjunction(body) if len(body) > 1 else body[0]
        for body in product(*(
            getattr(rewritten, "formulas", (rewritten,))
            if rewritten != FALSE else ()
            for rewritten in map(rewrite.walk, literals)
        ))
    )
    if len(bodies) == 1:
        return Implication(rule.consequent, bodies[0]), (), None
    auxiliary = Symbol.fresh()(*sorted(
        variables & rule.consequent._symbols, key=lambda symbol: symbol.name
    ))
    return Implication(rule.consequent, auxiliary), tuple(
        Implication(auxiliary, body) for body in bodies
    ), auxiliary


class OntologyRewriter:
    """
    Rewrite ``query`` with ``union_of_constraints`` (Xrewrite).

    With ``chased``, the constraints without existential variables hold
    on the named values, as the chase applied them as rules. They then
    rewrite only atoms with a variable not in the rule's head, the only
    ones that can stand for a value an existential introduces.
    The constraints ``_chased_only`` selects, as transitivity, are left
    to the chase.

    With ``holds``, the predicates with facts or rules, a rewriting with
    an atom that is never rewritten and has no values is left out, with
    all the rewritings it would give (see :meth:`_dead`).

    ``carries`` has, for a predicate of the queries' heads, how many of its
    arguments are distinguished, the first ones. The others are carried
    along: a rewriting may not bind them.
    """

    def __init__(
        self, query, union_of_constraints, chased=False, holds=None,
        carries=None
    ):
        self.query = query
        self.union_of_constraints = union_of_constraints
        self.chased = chased
        self.holds = holds
        self.carries = carries or {}
        self._null_positions_cache = {}
        self._backward_cache = {}
        self._moves_cache = {}
        self._sigma_cache = {}
        self._kills_cache = {}
        self._occurrences_cache = {}

    def _sigma(self, sigma):
        """What a rewriting step needs of ``sigma``, which is the same at
        every step: its existential variables, its body's atoms, and
        whether its head's arguments are distinct variables."""
        key = id(sigma)
        if key not in self._sigma_cache:
            body = extract_logic_atoms(sigma.antecedent)
            args = sigma.consequent.args
            self._sigma_cache[key] = (
                _existential_variables(sigma),
                tuple(body) if all(
                    isinstance(atom, FunctionApplication) for atom in body
                ) else None,
                all(isinstance(arg, Symbol) for arg in args)
                and len(set(args)) == len(args),
                sigma,
            )
        return self._sigma_cache[key]

    def Xrewrite(self):
        """Algorithm based on the one proposed in
        G. Gottlob, G. Orsi, and A. Pieris,
        “Query Rewriting and Optimization for Ontological Databases,”
        ACM Transactions on Database Systems, vol. 39, May 2014.

        Stops with a warning after ``[ONTOLOGIES] max_rewritings`` queries,
        and then ``cut_warning`` is its text; it is ``None`` otherwise."""
        limit = config.getint("ONTOLOGIES", "max_rewritings")
        self.cut_warning = None
        rename_count = 0
        Q_rew = set({})
        found, left_out = {}, set()
        for t in self.query.formulas:
            Q_rew.add((t, "r", "u"))
            self._register(found, t)

        Q_temp = set({})
        Q_explored = set({})
        while Q_rew != Q_temp:
            Q_temp = Q_rew.copy()
            for q in Q_temp:
                q0 = q[0]
                if q0 in Q_explored:
                    Q_rew.remove(q)
                    continue
                selected_sigmas = self._get_related_sigmas(
                    q0, self.union_of_constraints
                )
                repeated = _repeated_functors(q0)
                for sigma in selected_sigmas:
                    head = sigma.consequent.functor
                    # how many other atoms of q0 it may replace too
                    others = len(
                        self._get_term(q0.antecedent, sigma.consequent)
                    ) - 1
                    list_q0 = [
                        (others, q) for q in
                        self.rewriting_step(q0, sigma, rename_count)
                    ]
                    for others, new_q0 in list_q0:
                        left = id(sigma), others, _numbered(new_q0)
                        if left in left_out:
                            continue
                        if (
                            self._is_new_rewriting(
                                new_q0, Q_rew, Q_explored, found
                            )
                            and not self._dead(new_q0)
                        ):
                            Q_rew.add((new_q0, "r", "u"))
                            self._register(found, new_q0)
                            continue
                        left_out.add(left)
                        if others:
                            list_q0 += [
                                (others - 1, q) for q in
                                self.rewriting_step(new_q0, sigma, rename_count)
                            ]
                    if head not in repeated:
                        # a factorization needs two atoms of sigma's head
                        continue
                    list_q0 = self.factorization_step(q0, sigma)
                    for new_q0 in list_q0:
                        if (
                            self._is_new_factorization(
                                new_q0, Q_rew, Q_explored
                            )
                            and not self._dead(new_q0)
                        ):
                            Q_rew.add((new_q0, "f", "u"))
                            self._register(found, new_q0)

                Q_rew.remove(q)
                Q_explored.add(q[0])
                if 0 < limit <= len(Q_explored):
                    self.cut_warning = CUT_WARNING.format(limit=limit)
                    warnings.warn(self.cut_warning, CutRewritingWarning)
                    return Q_explored | {q[0] for q in Q_rew}

        return Q_explored

    def _dead(self, q):
        """
        Whether no rewriting of ``q`` can be evaluated.  An atom ``P(…)``
        whose predicate has no facts or rules, derived only by constraints
        with an existential in position ``i``, is rewritten only once its
        term ``t`` in position ``i`` is a variable that occurs nowhere
        else.  A constant or a variable of the head stays one in every
        rewriting, as does an occurrence of ``t`` in a negated atom, which
        is not rewritten.  Rewriting an atom keeps ``t``, at the positions
        of the constraint's variable, unless ``t`` is in its existential
        position, which is blocked while ``t`` is shared.  Hence ``t``
        leaves the other atoms only into an atom ``P(…)`` with ``t`` in
        position ``i``, factorised with this one: if an occurrence of ``t``
        cannot reach it, the atom over ``P``, which has no values, is in
        every rewriting of ``q``.  A ``q`` with its head in its body is left
        out too: it adds no row.
        """
        formulas = getattr(q.antecedent, "formulas", (q.antecedent,))
        return q.consequent in formulas or self._dead_atoms(
            [(f.functor, f.args) for f in formulas if hasattr(f, "functor")],
            [f for f in formulas if not hasattr(f, "functor")],
            self._distinguished(q),
        )

    def _dead_atoms(self, atoms, others, distinguished):
        """:meth:`_dead` of the query of ``atoms``, ``(functor, args)``
        pairs, the formulas ``others`` that are not atoms, and the
        variables of its head, ``distinguished``."""
        if self.holds is None:
            return False
        for k, (functor, args) in enumerate(atoms):
            for i in self._null_positions(functor):
                term = args[i]
                if (
                    isinstance(term, Constant)
                    or term in distinguished
                    or any(term in f._symbols for f in others)
                ):
                    return True
                if any(
                    (functor, i) not in self._backward(other, j)
                    for m, (other, other_args) in enumerate(atoms)
                    for j, arg in enumerate(other_args)
                    if arg == term and (m != k or j != i)
                ):
                    return True
        return False

    def _kills(self, sigma):
        """The ``(j, B, i)`` of ``sigma``: its head's variable in position
        ``j`` is, in its body, in position ``i`` of an atom over ``B``,
        a position with no values (:meth:`_null_positions`).  None when
        its head is not of distinct variables."""
        key = id(sigma)
        if key not in self._kills_cache:
            _, body, plain_head, _ = self._sigma(sigma)
            self._kills_cache[key] = None if body is None or not plain_head \
                else tuple(
                    (j, atom.functor, i)
                    for j, v in enumerate(sigma.consequent.args)
                    for atom in body
                    for i in self._null_positions(atom.functor)
                    if atom.args[i] == v
                )
        return self._kills_cache[key]

    def _surely_dead(self, q, S, sigma):
        """
        Whether rewriting the atom ``S`` of ``q`` with ``sigma`` is left
        out, told from what is precomputed of ``sigma`` (:meth:`_kills`):
        the term of ``S`` that its body puts in a position with no values
        is a constant, a variable of the head or of a negated formula, or
        occurs in another atom of ``q`` from which no single step moves it
        there (:meth:`_moves`).  Steps on distinct atoms commute, so the
        step waits until each other occurrence is one step away; the
        rewritings with values are the same (see doc/ontologies.rst).
        :meth:`_builds_dead` tests the other steps in full.
        """
        kills = self._kills(sigma) if self.holds is not None else None
        if not kills:
            return False
        occurrences, blocked = self._occurrences(q)
        for j, functor, i in kills:
            term = S.args[j]
            if isinstance(term, Constant) or term in blocked:
                return True
            if any(
                (functor, i) not in self._moves(other, k)
                for atom, other, k in occurrences.get(term, ())
                if atom is not S and atom != S
            ):
                return True
        return False

    def _occurrences(self, q):
        """Where each term of ``q`` occurs, ``(atom, functor, position)``
        triples, and the variables of its head and of its negated
        formulas, computed once for each query explored."""
        key = id(q)
        cached = self._occurrences_cache.get(key)
        if cached is None or cached[0] is not q:
            occurrences, blocked = {}, set(self._distinguished(q))
            for f in getattr(q.antecedent, "formulas", (q.antecedent,)):
                if hasattr(f, "functor"):
                    for k, arg in enumerate(f.args):
                        occurrences.setdefault(arg, []).append(
                            (f, f.functor, k)
                        )
                else:
                    blocked |= f._symbols
            cached = self._occurrences_cache[key] = (
                q, occurrences, blocked
            )
        return cached[1], cached[2]

    def _builds_dead(self, q, S, sigma):
        """
        Whether rewriting the atom ``S`` of ``q`` with ``sigma`` gives a
        query that :meth:`_dead` drops, told before building it: the head
        of ``sigma``, of distinct variables, maps them to the terms of
        ``S``, and its other variables get names no query has, as
        renaming makes them distinct.
        Other heads, which bind the terms of ``q``, are built and tested.
        """
        _, body, plain_head, _ = self._sigma(sigma)
        if self.holds is None or body is None or not plain_head:
            return False
        terms = dict(zip(sigma.consequent.args, S.args))
        formulas = getattr(q.antecedent, "formulas", (q.antecedent,))
        atoms = [
            (f.functor, f.args) for f in formulas
            if hasattr(f, "functor") and f != S
        ] + [
            (atom.functor, tuple(
                terms.get(arg, Symbol("\0" + arg.name))
                if isinstance(arg, Symbol) else arg
                for arg in atom.args
            ))
            for atom in body
        ]
        others = [f for f in formulas if not hasattr(f, "functor")]
        return self._dead_atoms(atoms, others, self._distinguished(q))

    def _null_positions(self, functor):
        """The positions of the existential of every constraint deriving
        ``functor``, none if one has none or ``functor`` has values."""
        if functor not in self._null_positions_cache:
            positions = set()
            sigmas = self.union_of_constraints.get(functor, ())
            if sigmas and functor not in self.holds:
                positions = set.intersection(*(
                    {
                        i for v in _existential_variables(sigma)
                        for i in self._get_position_existential(
                            sigma.consequent, v
                        )
                    }
                    for sigma in sigmas
                ))
            self._null_positions_cache[functor] = positions
        return self._null_positions_cache[functor]

    def _backward(self, functor, position):
        """The predicates and positions a term in ``position`` of an atom
        over ``functor`` can be moved to by rewriting steps that keep it."""
        key = (functor, position)
        if key not in self._backward_cache:
            reach, todo = {key}, [key]
            while todo:
                for move in self._moves(*todo.pop()) - reach:
                    reach.add(move)
                    todo.append(move)
            self._backward_cache[key] = reach
        return self._backward_cache[key]

    def _moves(self, functor, position):
        """``(functor, position)`` and the positions of the bodies of the
        constraints deriving ``functor`` one rewriting step moves its term
        to, each with the others of the same existential, as the last two
        of ``d(x) → t(x, z, z)``."""
        key = (functor, position)
        if key not in self._moves_cache:
            moves = {key} | {
                (body.functor, k)
                for sigma in self.union_of_constraints.get(functor, ())
                if isinstance(v := sigma.consequent.args[position], Symbol)
                and v not in _existential_variables(sigma)
                for body in extract_logic_atoms(sigma.antecedent)
                for k, arg in enumerate(body.args) if arg == v
            }
            self._moves_cache[key] = moves | {
                (name, k)
                for name, i in moves
                for sigma in self.union_of_constraints.get(name, ())
                if (v := sigma.consequent.args[i]) in self._sigma(sigma)[0]
                for k in self._get_position_existential(sigma.consequent, v)
            }
        return self._moves_cache[key]

    def _get_related_sigmas(self, q0, sigma_free_vars):
        new_sigmas = []
        # a body of one literal, a negation as well, is not a conjunction
        for f in getattr(q0.antecedent, "formulas", (q0.antecedent,)):
            if isinstance(f, Negation):
                continue
            if getattr(f, "functor", None) in sigma_free_vars.keys():
                new_sigmas = new_sigmas + list(sigma_free_vars[f.functor])

        return new_sigmas

    def rewriting_step(self, q0, sigma, rename_count):
        if all(
            self._surely_dead(q0, S, sigma)
            for S in self._get_term(q0.antecedent, sigma.consequent)
        ):
            return []
        S_applicable = self._get_applicable(sigma, q0)
        list_q0 = []
        # The renamed variables of sigma must not be those of q0, nor its own.
        names = {symbol.name for symbol in q0._symbols | sigma._symbols}
        for S in S_applicable:
            rename_count += 1
            while any(
                f"{symbol.name}{rename_count}" in names
                for symbol in sigma._symbols
            ):
                rename_count += 1
            if self._builds_dead(q0, S, sigma):
                continue
            sigma_i = self._rename(sigma, rename_count)
            qS = most_general_unifier(sigma_i.consequent, S)
            if qS:
                new_q0 = self._combine_rewriting(q0, qS, S, sigma_i)
                list_q0.append(new_q0)

        return list_q0

    def _is_new_rewriting(self, new_q0, Q_rew, Q_explored, found):
        return (
            (new_q0, "r", "u") not in Q_rew
            and (new_q0, "r", "e",) not in Q_explored
            and not self._subsumed(new_q0, found)
        )

    @staticmethod
    def _signature(q):
        """The predicate of the head of ``q`` and those of its body."""
        return (
            q.consequent.functor,
            frozenset(
                atom.functor for atom in extract_logic_atoms(q.antecedent)
            ),
        )

    @staticmethod
    def _register(found, q):
        """Add ``q`` to the queries ``found``, under the least used of the
        predicates of its body."""
        head, functors = OntologyRewriter._signature(q)
        key = min(functors, key=lambda f: len(found.get(f, ())), default=None)
        found.setdefault(key, []).append((head, functors, q))

    @staticmethod
    def _subsumed(new_q0, found):
        """Whether a query found maps homomorphically into ``new_q0``:
        ``new_q0`` is contained in it and adds no answer to the union of
        the rewritings.  A homomorphism maps each atom to one of the same
        predicate, so it is searched only among the queries found under a
        predicate of ``new_q0``, and with all of theirs in it."""
        head, functors = OntologyRewriter._signature(new_q0)
        return any(
            q_head == head and q_functors <= functors
            and is_contained_rule(q, new_q0)
            for key in (None, *functors)
            for q_head, q_functors, q in found.get(key, ())
        )

    @staticmethod
    def without_contained(rules):
        """The ``rules`` that no other one contains, one of each group of
        equivalent ones: each is tested against those before it, and then
        against those after it."""
        for _ in range(2):
            kept, found = [], {}
            for rule in rules:
                if not OntologyRewriter._subsumed(rule, found):
                    OntologyRewriter._register(found, rule)
                    kept.append(rule)
            rules = kept[::-1]
        return rules

    def factorization_step(self, q0, sigma):
        """Unify the atoms of ``q0`` that ``sigma`` factorizes, in all of
        ``q0``, and keep one copy of each atom."""
        functor = sigma.consequent.functor
        if len({
            f for f in getattr(q0.antecedent, "formulas", (q0.antecedent,))
            if getattr(f, "functor", None) == functor
        }) < 2:
            # one atom unifies only with itself: q0, never a new query
            return []
        return [
            q for S in self._get_factorizable(sigma, q0.antecedent)
            if (q := self._factorized(q0, S)) is not None
        ]

    def _factorized(self, q0, S):
        unified = self._full_unification(S)
        if unified is None:
            return None
        q = ReplaceSymbolWalker({
            arg.name: u
            for atom in S for arg, u in zip(atom.args, unified.args)
            if isinstance(arg, Symbol) and arg != u
        }).walk(q0)
        body = q.antecedent.apply(tuple(dict.fromkeys(q.antecedent.formulas)))
        return Implication(q.consequent, CollapseConjunctions().walk(body))

    def _is_new_factorization(self, new_q0, Q_rew, Q_explored):
        return (
            (new_q0, "r", "u") not in Q_rew
            and (new_q0, "r", "e") not in Q_explored
            and (new_q0, "f", "u") not in Q_rew
            and (new_q0, "f", "e") not in Q_explored
        )

    def _full_unification(self, S):
        acum = S[0]
        for term in S:
            temp = most_general_unifier(term, acum)
            if temp is None:
                return None
            acum = apply_substitution(temp[1], temp[0])

        return acum

    def _get_factorizable(self, sigma, q):
        """The sets of atoms with a variable that ``q`` has only in them, in
        the positions of an existential of ``sigma``."""
        atoms = self._get_term(q, sigma.consequent)
        sets = [
            [atom for atom in atoms if var in atom.args]
            for fv in self._sigma(sigma)[0]
            for pos in [self._get_position_existential(sigma.consequent, fv)]
            for var in dict.fromkeys(a.args[i] for a in atoms for i in pos)
            if isinstance(var, Symbol) and self._only_in(var, pos, q, atoms)
        ]
        return [S for S in sets if len(S) > 1]

    def _only_in(self, var, positions, q, S):
        """Whether ``var`` is, in all of ``q``, only in the ``positions`` of
        the atoms ``S``."""
        return all(
            formula in S and i in positions
            for formula in getattr(q, "formulas", (q,))
            for i, arg in enumerate(_arguments(formula)) if arg == var
        )

    def _get_applicable(self, sigma, q):
        S = self._get_term(q.antecedent, sigma.consequent)
        if self.chased and not self._sigma(sigma)[0]:
            if self._is_chased_only(sigma) or not (
                self._unnamed & sigma.antecedent._symbols
            ):
                return []
            S = [
                s for s in S if any(
                    isinstance(arg, Symbol)
                    and not self._is_distinguished(arg, q)
                    for arg in s.args
                )
            ]
        if not self._is_chased_only(sigma):
            return [s for s in S if self._is_applicable(sigma, q, [s])]
        # its rewritings do not end: only if it applies to all the atoms
        if self._is_applicable(sigma, q, S):
            return S

        return []

    @cached_property
    def _unnamed(self):
        """The predicates that can hold of an unnamed value."""
        sigmas = set().union(*self.union_of_constraints.values())
        return symbols_depending_on(sigmas, {
            s.consequent.functor for s in sigmas if _existential_variables(s)
        })

    @cached_property
    def _cycles(self):
        """The sets of predicates that depend on each other."""
        return tuple(recursive_components(
            set().union(*self.union_of_constraints.values())
        ))

    def _is_chased_only(self, sigma):
        """`_chased_only`, also through other constraints for that of a body
        ``φ(x, y) → b(x)`` of several atoms, which a rule of ``b`` gives to
        the chase too."""
        b, atoms = sigma.consequent.functor, extract_logic_atoms(
            sigma.antecedent
        )
        return _chased_only(sigma) or b.is_fresh and len(atoms) > 1 and any(
            b in cycle and atom.functor in cycle
            and extract_logic_free_variables(atom)
            - extract_logic_free_variables(sigma.consequent)
            for cycle in self._cycles for atom in atoms
        )

    def _get_term(self, q, sigma_con):
        q_args = []
        # Only atoms are rewritten: a negated atom has no functor.
        if isinstance(q, NaryLogicOperator):
            q_args = [
                formula
                for formula in q.formulas
                if getattr(formula, "functor", None) == sigma_con.functor
            ]
        else:
            if getattr(q, "functor", None) == sigma_con.functor:
                q_args.append(q)

        return q_args

    def _is_applicable(self, sigma, q, S):
        return self._unifies(S, sigma.consequent) and self._not_in_existential(
            q, S, sigma
        )

    def _unifies(self, S, sigma):
        return all(most_general_unifier(term, sigma) for term in S)

    def _not_in_existential(self, q, S, sigma):
        for fv in self._sigma(sigma)[0]:
            existential_position = self._get_position_existential(sigma.consequent, fv)
            if self._position_shared_or_constant(q, S, existential_position):
                return False

        return True

    def _get_position_existential(self, sigma, free_var):
        return [pos for pos, symbol in enumerate(sigma.args) if symbol == free_var]

    def _position_shared_or_constant(self, q, S, positions):
        return any(
            isinstance(term.args[pos], Constant)
            or not self._only_in(
                term.args[pos], positions, q.antecedent, [term]
            )
            or self._is_distinguished(term.args[pos], q) for pos in positions for term in S
        )

    def _is_distinguished(self, var, q):
        return var in self._distinguished(q)

    def _distinguished(self, q):
        head = q.consequent
        if head.functor not in self.carries:
            return head._symbols
        return set().union(*(
            arg._symbols for arg in head.args[:self.carries[head.functor]]
        ))

    def _rename(self, sigma, index):
        renamed = set({})
        a, renamed = self._replace(sigma.antecedent, index, renamed)
        b, renamed = self._replace(sigma.consequent, index, renamed)
        sus = {**a, **b}
        sigma = ReplaceSymbolWalker(sus).walk(sigma)

        return sigma

    def _replace(self, sigma, index, renamed):
        new_args = {}
        if isinstance(sigma, NaryLogicOperator):
            for app in sigma.formulas:
                new_arg, renamed = self._replace(app, index, renamed)
                new_args = {**new_args, **new_arg}
        else:
            for arg in sigma.args:
                if arg not in renamed and isinstance(arg, Symbol):
                    # A new symbol: renaming one would leave stale hashes.
                    temp = type(arg)(arg.name + str(index))
                    temp.is_fresh = arg.is_fresh
                    new_args[arg] = temp
                renamed.add(arg)
        return new_args, renamed

    def _combine_rewriting(self, q, qS, S, sigma):
        """Replace ``S`` in ``q`` by the body of ``sigma`` and apply their
        unifier ``qS`` to all of ``q``: a query variable it binds, as to
        the constant of ``C(x) → p(x, v)``, is bound everywhere."""
        substitution = {}
        for symbol, value in qS[0].items():
            for _ in qS[0]:
                if value not in qS[0]:
                    break
                value = qS[0][value]
            substitution[symbol.name] = value
        q = ReplaceSymbolWalker(substitution).walk(Implication(
            q.consequent,
            ReplaceExpressionWalker({S: sigma.antecedent}).walk(q.antecedent),
        ))
        return Implication(
            q.consequent, RemoveDuplicatedConjunctsDisjuncts().walk(
                CollapseConjunctions().walk(q.antecedent)
            )
        )

