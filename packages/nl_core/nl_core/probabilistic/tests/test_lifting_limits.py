"""The limits of the lifted solvers are read from the configuration."""
import pytest
from nl_expr.config import config
from nl_expr.exceptions import UnsupportedSolverError
from nl_expr.expressions import Symbol
from nl_expr.logic import Conjunction, Disjunction

from ..transforms import check_lifting_budget

A, B, C = (Symbol(n) for n in "ABC")
x = Symbol("x")


@pytest.fixture
def limit():
    """Set a limit of [PROBABILISTIC_SOLVER], restored after the test."""
    saved = {}

    def set_limit(name, value):
        saved.setdefault(name, config.get("PROBABILISTIC_SOLVER", name))
        config.set("PROBABILISTIC_SOLVER", name, str(value))

    yield set_limit
    for name, value in saved.items():
        config.set("PROBABILISTIC_SOLVER", name, value)


def test_the_defaults_are_those_of_the_documentation():
    section = config["PROBABILISTIC_SOLVER"]
    assert {
        name: section.getint(name) for name in (
            "max_normal_form_clauses", "max_inclusion_exclusion_clauses",
            "max_answer_variables_at_a_position", "max_copy_variables",
            "max_ranked_variables", "max_count_conjuncts", "max_unlifted_count",
        )
    } == {
        "max_normal_form_clauses": 32, "max_inclusion_exclusion_clauses": 5,
        "max_answer_variables_at_a_position": 4, "max_copy_variables": 4,
        "max_ranked_variables": 2, "max_count_conjuncts": 200,
        "max_unlifted_count": 4,
    }


def test_the_normal_form_limit_is_read_when_a_query_is_checked(limit):
    """(A ∧ B) ∨ (A ∧ C) has 2 clauses in DNF and 4 in CNF: it is declined
    when the limit is below the smaller of the two."""
    query = Disjunction((
        Conjunction((A(x), B(x))), Conjunction((A(x), C(x)))
    ))
    check_lifting_budget(query)
    limit("max_normal_form_clauses", 2)
    check_lifting_budget(query)
    limit("max_normal_form_clauses", 1)
    with pytest.raises(UnsupportedSolverError):
        check_lifting_budget(query)
