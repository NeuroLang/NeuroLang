import operator
from functools import reduce
from itertools import combinations

from ... import relational_algebra_provenance as rap
from nl_expr.config import config
from nl_expr.expression_walker import expression_iterator
from nl_expr.expressions import Constant, Symbol
from nl_expr.logic import (
    Disjunction,
    ExistentialPredicate,
    NaryLogicOperator,
    UniversalPredicate,
)
from nl_expr.logic.expression_processing import (
    ExtractConjunctAtoms,
    ExtractExistentialPrefix,
    extract_functors,
    extract_logic_atoms,
    extract_logic_free_variables,
)
from nl_expr.logic.transformations import (
    MakeExistentialsImplicit,
    MakeUniversalsImplicit,
    convert_to_pnf_with_dnf_matrix,
)
from ...relational_algebra import (
    RelationalAlgebraSolver,
    str2columnstr_constant,
)
from nl_expr.utils.orderedset import OrderedSet
from ..probabilistic_ra_utils import (
    GetProbabilisticSetAtom,
    is_atom_a_deterministic_relation,
    is_atom_a_probabilistic_choice_relation,
    is_atom_a_probabilistic_fact_relation,
)
from ..transforms import unify_existential_variables

from .. import dalvi_suciu_lift as _package
from .helpers import PQD


def probabilistic_atoms(formula, symbol_table):
    """The atoms of relations of `formula`, within its negations and
    existentials too, that are not deterministic ones."""
    return [
        atom for atom in extract_logic_atoms(formula)
        if isinstance(atom.functor, Symbol) and
        not is_atom_a_deterministic_relation(atom, symbol_table)
    ]


def _separates(variable, formula, symbol_table):
    """Whether the events of `formula` for different values of `variable`
    have different tuples: every probabilistic atom of `formula`, within
    its negations and existentials too, has `variable`, at a common
    position for any two atoms of a relation, and none is of a
    probabilistic choice, whose tuples are not independent. Comparisons
    and deterministic relations do not count."""
    atoms = probabilistic_atoms(formula, symbol_table)
    if any(
        variable not in atom.args or
        is_atom_a_probabilistic_choice_relation(atom, symbol_table)
        for atom in atoms
    ):
        return False
    positions = [
        (
            atom.functor,
            {i for i, arg in enumerate(atom.args) if arg == variable}
        )
        for atom in atoms
    ]
    return all(
        not positions_a.isdisjoint(positions_b)
        for (functor_a, positions_a), (functor_b, positions_b)
        in combinations(positions, 2)
        if functor_a == functor_b
    )


def _is_separator_variable(t, formula, symbol_table):
    separator_variables, _ = find_separator_variables(
        ExistentialPredicate(t, formula), symbol_table
    )
    return t in separator_variables


def has_separator_variables(query, symbol_table):
    """Returns true if `query` has a separator variable and the plan.

    According to Dalvi and Suciu [1]_ if `query` is in DNF,
    a variable z is called a separator variable if Q starts with ∃z,
    that is, Q = ∃z.Q1, for some query expression Q1, and (a) z
    is a root variable (i.e. it appears in every atom),
    (b) for every relation symbol R, there exists an attribute (R, iR)
    such that every atom with symbol R has z in position iR. This is
    equivalent, in datalog syntax, to Q ≡ Q0←∃z.Q1.

    Also, according to Suciu [2]_ the dual is also true,
    if `query` is in CNF i.e. the separation variable z needs to
    be universally quantified, that is Q = ∀x.Q1. But this is not
    implemented.

    [1] Dalvi, N. & Suciu, D. The dichotomy of probabilistic inference
    for unions of conjunctive queries. J. ACM 59, 1–87 (2012).
    [2] Suciu, D. Probabilistic Databases for All. in Proceedings of the
    39th ACM SIGMOD-SIGACT-SIGAI Symposium on Principles of Database Systems
    19–31 (ACM, 2020).

    Parameters
    ----------
    query : LogicExpression
        UCQ to check if it can have a plan based on a separator variable
        strategy.
    symbol_table : dict
        dictionary of symbols and probabilistic/deterministic fact sets.

    Returns
    -------
    boolean, Expression
        Returns true and the plan if the query has separation variables,
        if not, False and None.
    """
    svs, expression = find_separator_variables(query, symbol_table)
    # Those of every probabilistic atom are separated first, the others
    # being determined by them in the subqueries.
    svs = {
        var for var in svs
        if all(
            var in atom.args for atom in extract_logic_atoms(expression)
            if not is_atom_a_deterministic_relation(atom, symbol_table)
        )
    } or svs
    if len(svs) > 0:
        return True, separator_variable_plan(
            expression, svs, symbol_table
        )
    else:
        return False, None


def find_separator_variables(query, symbol_table):
    '''
    According to Dalvi and Suciu [1]_ if `query` is rewritten in prenex
    normal form (PNF) with a DNF matrix, then a variable z is called a
    separator variable if Q starts with ∃z that is, Q = ∃z.Q1, for some
    query expression Q1, and:
      a. z is a root variable (i.e. it appears in every atom); and
      b. for every relation symbol R in Q1, there exists an attribute (R, iR)
      such that every atom with symbol R has z in position iR.

    This algorithm assumes that Q1 can't be split into independent
    formulas.

    The query is returned in that form only if it has such a variable.

    .. [1] Dalvi, N. & Suciu, D. The dichotomy of probabilistic inference
    for unions of conjunctive queries. J. ACM 59, 1–87 (2012).
    .. [2] Suciu, D. Probabilistic Databases for All. in Proceedings of the
    39th ACM SIGMOD-SIGACT-SIGAI Symposium on Principles of Database Systems
    19–31 (ACM, 2020).
    '''
    exclude_variables = extract_logic_free_variables(query)
    query = unify_existential_variables(query)

    if isinstance(query, NaryLogicOperator):
        formulas = query.formulas
    else:
        formulas = [query]

    candidates = extract_probabilistic_root_variables(formulas, symbol_table)
    all_atoms = extract_logic_atoms(query)

    separator_variables = set()
    # A constant separates nothing: the query would be lifted again as is.
    for var in (v for v in candidates if isinstance(v, Symbol)):
        atom_positions = {}
        for atom in all_atoms:
            if is_atom_a_deterministic_relation(atom, symbol_table):
                # True or false in every world, as in Q1(a) as in Q1(b).
                continue
            functor = atom.functor
            pos_ = {i for i, v in enumerate(atom.args) if v == var}
            if any(
                pos_.isdisjoint(pos)
                for pos in atom_positions.setdefault(functor, [])
            ):
                break
            atom_positions[functor].append(pos_)
        else:
            separator_variables.add(var)

    separator_variables -= exclude_variables
    if separator_variables:
        query = PQD.walk(convert_to_pnf_with_dnf_matrix(query))
    return separator_variables, query


def extract_probabilistic_root_variables(formulas, symbol_table):
    candidates = None
    # A fact's atom has the variables that the atoms of every clause with
    # its relation determine: a tuple belongs to the subquery of one value.
    clauses = []
    for formula in formulas:
        matrix = ExtractExistentialPrefix().walk(
            formula.computed_once(convert_to_pnf_with_dnf_matrix)
        )[1]
        clauses += (
            matrix.formulas if isinstance(matrix, Disjunction) else (matrix,)
        )
    clause_functors = [(clause, extract_functors(clause)) for clause in clauses]
    for formula in formulas:
        probabilistic_atoms = OrderedSet(
            atom
            for atom in extract_logic_atoms(formula)
            if not is_atom_a_deterministic_relation(atom, symbol_table)
        )
        if len(probabilistic_atoms) == 0:
            continue
        root_variables = reduce(
            lambda y, x: x & y,
            (
                _determined_variables(atom.args, [
                    clause for clause, functors in clause_functors
                    if atom.functor in functors
                ], symbol_table)
                if is_atom_a_probabilistic_fact_relation(atom, symbol_table)
                else set(atom.args)
                for atom in probabilistic_atoms
            )
        )
        pchoice_atoms = OrderedSet(
            atom
            for atom in probabilistic_atoms
            if is_atom_a_probabilistic_choice_relation(atom, symbol_table)
        )
        # all variables occurring in probabilistic choices cannot occur in key
        # positions, as probabilistic choice relations have no key attribute
        # (making their respective tuples mutually exclusive)
        nonkey_variables = set().union(*(set(a.args) for a in pchoice_atoms))
        # variables occurring in non-key positions cannot be root variables
        # because root variables must occur in every atom in a key position
        root_variables -= nonkey_variables
        if candidates is None:
            candidates = root_variables
        else:
            candidates &= root_variables
    if candidates is None:
        candidates = set()
    return candidates


def _determined_variables(variables, clauses, symbol_table):
    """`variables` and the variables that the deterministic atoms which
    are conjuncts of every one of the `clauses` determine from them: those
    of a column on which the columns of the variables already determined
    are a key."""
    variables = set(variables)
    atoms = [
        atom for atom in reduce(
            operator.and_, map(ExtractConjunctAtoms().walk, clauses)
        )
        if is_atom_a_deterministic_relation(atom, symbol_table)
    ]
    determined = None
    while determined != variables:
        determined = set(variables)
        for atom in atoms:
            variables |= _functions_of(atom, determined, symbol_table)
    return variables


def _deterministic_relation(atom, symbol_table):
    """The tuples of the deterministic *atom*'s relation."""
    relation = GetProbabilisticSetAtom(symbol_table).walk(
        atom.functor
    ).relation
    if isinstance(relation, Symbol):
        if not isinstance(symbol_table[relation], Constant):
            # A deterministic subquery, which is computed once.
            symbol_table[relation] = RelationalAlgebraSolver().walk(
                symbol_table[relation]
            )
        relation = symbol_table[relation]
    return relation.value


def _functions_of(atom, variables, symbol_table):
    relation = _deterministic_relation(atom, symbol_table)
    if relation.is_empty():
        # Its columns may be unknown, and its atom is false.
        return set()
    key = tuple(
        relation.columns[i]
        for i, arg in enumerate(atom.args) if arg in variables
    )
    return {
        arg for i, arg in enumerate(atom.args)
        if key and isinstance(arg, Symbol) and arg not in variables and
        _is_function(relation, key, relation.columns[i])
    }


def _is_function(relation, key, column):
    """Whether the *column* of *relation* is a function of its *key*
    columns. Two of its first rows with one key and two values disprove it
    without reading the rest: contiguous rows do at once when the relation
    is ordered by its key, as ``activated`` is by voxel (in about 1 ms;
    counting the distinct values of its 346 M rows took 30 to 45 s);
    otherwise the distinct keys and the distinct pairs of key and value
    are counted. The number of rows read is
    ``[PROBABILISTIC_SOLVER] function_sample_rows`` of the configuration."""
    rows = relation.sample_rows(
        config.getint("PROBABILISTIC_SOLVER", "function_sample_rows"),
        contiguous=True,
    )
    if rows is not None:
        columns = list(relation.columns)
        at = [columns.index(c) for c in key]
        value_at = columns.index(column)
        values = {}
        for row in rows:
            first = values.setdefault(
                tuple(row[i] for i in at), row[value_at]
            )
            # two missing values are one, as distinct values count them
            if first != row[value_at] and (
                first == first or row[value_at] == row[value_at]
            ):
                return False
    return (
        len(relation.projection(*key)) ==
        len(relation.projection(*key, column))
    )


def separator_variable_plan(expression, separator_variables, symbol_table):
    """Generate RAP plan for the logic query expression assuming it has
    the given separator variables.

    Parameters
    ----------
    expression : LogicExpression
        expression to generate the plan for.
    separator_variables : Set[Symbol]
        separator variables for expression.
    symbol_table : mapping of symbol to probabilistic table.
        mapping used to figure out specific strategies according to
        the probabilistic table type.

    Returns
    -------
    RelationalAlgebraOperation
        plan for the logic expression.
    """
    variables_to_project = extract_logic_free_variables(expression)
    if any(
        isinstance(expression, ExistentialPredicate)
        for _, expression in expression_iterator(expression)
    ):
        make_implicit = MakeExistentialsImplicit()
        quantifier_class = ExistentialPredicate
        projection_class = rap.IndependentProjection
    else:
        make_implicit = MakeUniversalsImplicit()
        quantifier_class = UniversalPredicate
        projection_class = rap.IndependentProjectionUniversal

    expression = make_implicit.walk(expression)

    quantified_to_add = (
        extract_logic_free_variables(expression) -
        variables_to_project -
        separator_variables
    )

    for v in quantified_to_add:
        expression = quantifier_class(v, expression)
    return projection_class(
        _package.dalvi_suciu_lift(expression, symbol_table),
        tuple(
            str2columnstr_constant(v.name)
            for v in variables_to_project
        )
    )
