import logging
from functools import lru_cache

from nl_expr.expression_walker import expression_iterator
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    Conjunction,
    Disjunction,
    Implication,
    Negation,
    UniversalPredicate,
)
from nl_expr.logic.expression_processing import (
    extract_logic_atoms,
    extract_logic_free_variables,
    extract_logic_predicates,
)
from nl_expr.logic.transformations import (
    MakeExistentialsImplicit,
    PushExistentialsDown,
    RemoveUniversalPredicates,
    convert_to_pnf,
    convert_to_pnf_with_dnf_matrix,
)
from nl_expr.logic.unification import (
    apply_substitution,
    most_general_unifier,
    most_general_unifier_arguments,
)


LOG = logging.getLogger(__name__)


__all__ = ['is_contained_rule', 'is_contained']


class FrozenVariable(Constant[str]):
    """A variable frozen into a constant of its name, equal only to the
    frozen constant of the same variable, not to a constant of the queries
    with that name."""
    def __init__(self, variable):
        super().__init__(variable.name)

    def __eq__(self, other):
        return isinstance(other, FrozenVariable) and self.value == other.value

    def __hash__(self):
        return hash((FrozenVariable, self.value))


def freeze_atom(atom):
    '''
    Converts all symbols of the atom, those inside a term as `x + y` too,
    to `FrozenVariable` constants.
    '''
    return apply_substitution(
        atom, {symbol: FrozenVariable(symbol) for symbol in atom._symbols}
    )


class NegatedSymbol(Symbol):
    """
    The relation of the negated atoms ¬R(x) of the relation symbol
    *expression* R, a relation of its own, that no atom R(x) matches.
    """
    def __init__(self, expression):
        self.expression = expression
        self.is_fresh = False

    @property
    def name(self):
        return self.expression.name

    def __eq__(self, other):
        return (
            isinstance(other, NegatedSymbol)
            and self.expression == other.expression
        )

    def __hash__(self):
        return hash((NegatedSymbol, self.expression))

    def __str__(self):
        return f"¬{self.expression.name}"

    __repr__ = __str__


def negation_as_atom(formula):
    """
    The atom ¬R(x) of a negated atom is the atom R̄(x) of the relation
    `NegatedSymbol(R)`; any other formula is as it is.
    """
    if isinstance(formula, Negation) and isinstance(
        getattr(formula.formula, "functor", None), Symbol
    ):
        atom = formula.formula
        return NegatedSymbol(atom.functor)(*atom.args)
    return formula


def negations_as_atoms(rule):
    '''
    The *rule* with each negated atom ¬R(x) of its body replaced by the
    atom R̄(x) of the relation `NegatedSymbol(R)`.

    Containment is tested by the frozen body of a query, whose atoms are
    facts, and by the evaluation of the other query on them. A negated
    atom is not a fact, and not being in the facts is not the negation
    holding. With R̄ a relation of its own, a negated atom of a query is
    matched by a negated atom of the other, as the homomorphisms of the
    containment of positive queries do: the test stays sound (a
    containment found holds), and is not complete.
    '''
    antecedent = rule.antecedent
    if isinstance(antecedent, Conjunction):
        antecedent = Conjunction(tuple(
            negation_as_atom(formula) for formula in antecedent.formulas
        ))
    else:
        antecedent = negation_as_atom(antecedent)
    return Implication(rule.consequent, antecedent)


def is_contained_rule(q1, q2):
    '''
    Computes if q1 is contained in q2. Specifically,
    for 2 Datalog rules without constants, computes whether
    q1←q2: there is a homomorphism from q1 to q2, mapping the head of q1
    to that of q2, and the atoms of q1 to those of q2, frozen as facts
    (Chandra & Merlin, 1977). A negated atom is matched by the same
    negated atom (see :func:`negations_as_atoms`).
    '''
    atoms = q1.computed_once(_body_atoms)
    facts, frozen_head = q2.computed_once(_frozen)
    if atoms is None or facts is None:
        return False
    head = most_general_unifier_arguments(q1.consequent.args, frozen_head)
    return head is not None and _maps_into(atoms, facts, head[0])


def _body_atoms(rule):
    '''The atoms of the body of *rule*, the negated ones too (see
    :func:`negations_as_atoms`), those with the fewest variables, which map
    to the fewest atoms, first. None if it has a negation of a formula
    other than an atom, as that of an existential: it is not tested, and no
    containment is found.'''
    body = negations_as_atoms(rule).antecedent
    if any(
        isinstance(formula, Negation)
        for formula in extract_logic_predicates(body)
    ):
        return None
    return tuple(sorted(
        extract_logic_atoms(body), key=lambda atom: len(atom._symbols)
    ))


def _frozen(rule):
    '''The atoms of the body of *rule* and the arguments of its head, frozen
    as facts.'''
    atoms = rule.computed_once(_body_atoms)
    return (
        atoms and tuple(map(freeze_atom, atoms)),
        freeze_atom(rule.consequent).args
    )


def _maps_into(atoms, facts, substitution):
    '''Whether `substitution` extends to map the `atoms` to `facts`.'''
    if not atoms:
        return True
    atom = apply_substitution(atoms[0], substitution)
    return any(
        unifier is not None and
        _maps_into(atoms[1:], facts, {**substitution, **unifier[0]})
        for unifier in (
            most_general_unifier(atom, fact) for fact in facts
            if fact.functor == atom.functor
        )
    )


def is_contained(q1, q2):
    '''
    Computes if q1 is contained in q2. Specifically,
    for 2 non-recursive positive ∃ logic queries,
    without constants, computes whether q1←q2.

    The free variables are treated as constants. Each disjunct of
    q2 must imply a disjunct of q1. A disjunct d2 implies a disjunct
    d1 if the free variables of d1 are included in those of d2 and
    ∃(fv(d2) - fv(d1)) d2 implies d1. This test is sound, and complete
    when the queries have the same free variables in every disjunct.
    No containment is found for a query with a negated ∃.
    '''
    if not all(q.computed_once(_is_existential) for q in (q1, q2)):
        return False
    programs = [_datalog_rules(q1), _datalog_rules(q2)]

    for q2_ in programs[1]:
        for q1_ in programs[0]:
            if _disjunct_implies(q2_, q1_):
                break
        else:
            return False
    return True


def _is_existential(query):
    """Whether *query* has no negated ∃, whose rules, which no containment
    is found for, can be exponential in its size."""
    return not any(
        isinstance(formula, UniversalPredicate)
        for _, formula in expression_iterator(convert_to_pnf(query))
    )


def _disjunct_implies(q2_, q1_):
    head_args = q1_.consequent.args
    if not set(head_args) <= set(q2_.consequent.args):
        return False
    if head_args != q2_.consequent.args:
        q2_ = Implication(q2_.consequent.functor(*head_args), q2_.antecedent)
    return is_contained_rule(q1_, q2_)


@lru_cache(maxsize=1024)
def _datalog_rules(query):
    """The rules of `query`, converted once: the containments of a union
    or of the terms of inclusion–exclusion compare each query to many."""
    return convert_pos_logic_query_to_datalog_rules(query, Symbol.fresh())


def convert_pos_logic_query_to_datalog_rules(query, head):
    '''
    Converts a positive ∃ logic query without constants
    to a list of datalog rules.
    '''
    ruq = RemoveUniversalPredicates()
    mei = MakeExistentialsImplicit()
    ped = PushExistentialsDown()
    q_args = set(extract_logic_free_variables(query))
    antecedent = ped.walk(ruq.walk(convert_to_pnf_with_dnf_matrix(query)))
    if isinstance(antecedent, Disjunction):
        program = antecedent.formulas
    else:
        program = (antecedent,)
    # The head arguments are sorted so that the rules of two queries
    # with the same free variables have the same head.
    program = [
        Implication(
            head(*sorted(
                q_args & extract_logic_free_variables(formula),
                key=lambda variable: variable.name
            )),
            mei.walk(formula)
        )
        for formula in program
    ]
    return program
