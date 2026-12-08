"""The probability of provenance circuits as ProvSQL computes it."""
import itertools
import random
import shlex
import sys
from math import prod
from pathlib import Path

import pytest
from nl_expr.expressions import Symbol
from nl_expr.logic import Conjunction, Disjunction, Implication, Negation

from .. import weighted_model_counting
from ..cplogic import testing
from ..cplogic.program import CPLogicProgram
from ..exceptions import NotCompiledError
from ..knowledge_compilation import _nnf_probability, probability
from .test_lifting_limits import limit  # noqa: F401

VARIABLES = tuple(Symbol(f"v{i}") for i in range(8))
PROBABILITIES = {
    v: p for v, p in zip(VARIABLES, (.1, .2, .3, .4, .5, .6, .7, .8))
}
v0, v1, v2, v3 = VARIABLES[:4]
# Not read-once: v0 is in both disjuncts.
SHARED = Disjunction((Conjunction((v0, v1)), Conjunction((v0, Negation(v2)))))
SHANNON = Path(__file__).with_name("shannon_compiler.py")


def is_true(circuit, world):
    if isinstance(circuit, Symbol):
        return world[circuit]
    if isinstance(circuit, Negation):
        return not is_true(circuit.formula, world)
    values = (is_true(formula, world) for formula in circuit.formulas)
    return all(values) if isinstance(circuit, Conjunction) else any(values)


def possible_worlds_probability(circuit):
    result = 0.
    for values in itertools.product((False, True), repeat=len(VARIABLES)):
        world = dict(zip(VARIABLES, values))
        if is_true(circuit, world):
            result += prod(
                PROBABILITIES[v] if value else 1 - PROBABILITIES[v]
                for v, value in world.items()
            )
    return result


def random_circuit(rng, depth):
    if depth == 0 or rng.random() < .2:
        return rng.choice(VARIABLES)
    if rng.random() < .2:
        return Negation(random_circuit(rng, depth - 1))
    return rng.choice((Conjunction, Disjunction))(tuple(
        random_circuit(rng, depth - 1) for _ in range(rng.randint(0, 3))
    ))


@pytest.fixture
def shannon_compiler(limit):  # noqa: F811
    """The tests' knowledge compiler, and no tree decomposition."""
    limit("max_compilation_treewidth", 0)
    limit(
        "knowledge_compiler",
        f"{shlex.quote(sys.executable)} -I {shlex.quote(str(SHANNON))} "
        "{cnf} {nnf}"
    )


def test_read_once_circuits_need_no_compilation(limit):  # noqa: F811
    limit("max_compilation_treewidth", 0)
    limit("knowledge_compiler", "")
    circuit = Disjunction((
        Conjunction((v0, Negation(v1))), v2, Conjunction(())
    ))
    assert probability(circuit, PROBABILITIES) == pytest.approx(
        possible_worlds_probability(circuit)
    )
    with pytest.raises(NotCompiledError):
        probability(SHARED, PROBABILITIES)


def test_d_dnnf_of_the_tree_decomposition_of_random_circuits(limit):  # noqa: F811,E501
    limit("knowledge_compiler", "")
    rng = random.Random(0)
    for _ in range(200):
        circuit = random_circuit(rng, 5)
        assert probability(circuit, PROBABILITIES) == pytest.approx(
            possible_worlds_probability(circuit)
        ), circuit


def test_d_dnnf_of_the_knowledge_compiler(shannon_compiler):
    rng = random.Random(1)
    for circuit in [SHARED] + [random_circuit(rng, 3) for _ in range(20)]:
        assert probability(circuit, PROBABILITIES) == pytest.approx(
            possible_worlds_probability(circuit)
        ), circuit


def test_d4_nnf_format():
    """v1 ∨ v2 as d4 writes it: an OR node, a decision on v1 to true, and
    on ¬v1 and v2 to true."""
    lines = [line.split() for line in (
        "o 1 0", "t 2 0", "1 2 1 0", "1 2 -1 2 0"
    )]
    p = {1: .1, 2: .2}
    assert _nnf_probability(
        lines, lambda lit: p[lit] if lit > 0 else 1 - p[-lit]
    ) == pytest.approx(.1 + .9 * .2)
    assert _nnf_probability([], None) == 0


def test_a_failing_compiler_is_reported(limit):  # noqa: F811
    limit("max_compilation_treewidth", 0)
    limit("knowledge_compiler", "")
    with pytest.raises(NotCompiledError):
        probability(SHARED, PROBABILITIES)
    limit("knowledge_compiler", "a-compiler-that-is-not-installed {cnf}")
    with pytest.raises(NotCompiledError):
        probability(SHARED, PROBABILITIES)


def non_liftable_program():
    """H() :- R(x), S(x, y), T(y), Dalvi and Suciu's #P-hard H0."""
    R, S, T, H = (Symbol(n) for n in "RSTH")
    x, y = Symbol("x"), Symbol("y")
    cpl = CPLogicProgram()
    cpl.add_probabilistic_facts_from_tuples(R, [(.2, 0), (.3, 1), (.4, 2)])
    cpl.add_probabilistic_facts_from_tuples(T, [(.5, 0), (.6, 1), (.7, 2)])
    cpl.add_probabilistic_facts_from_tuples(S, [
        (.1, 0, 0), (.8, 0, 1), (.9, 1, 1), (.5, 1, 2), (.3, 2, 0)
    ])
    cpl.walk(Implication(H(), Conjunction((R(x), S(x, y), T(y)))))
    return cpl, Implication(Symbol("ans")(), H())


@pytest.mark.parametrize("compiler", ["tree decomposition", "compiler"])
def test_a_non_liftable_query_is_solved_as_provsql_does(
    compiler, limit, monkeypatch, request  # noqa: F811
):
    cpl, query = non_liftable_program()
    expected = weighted_model_counting.solve_succ_query(query, cpl)
    limit("knowledge_compilation", "provsql")
    if compiler == "compiler":
        request.getfixturevalue("shannon_compiler")
    monkeypatch.setattr(
        weighted_model_counting, "sdd_solver_per_individual_row", None
    )
    result = weighted_model_counting.solve_succ_query(query, cpl)
    assert testing.eq_prov_relations(result, expected)


def test_an_uncompiled_query_is_solved_with_sdds(limit):  # noqa: F811
    cpl, query = non_liftable_program()
    expected = weighted_model_counting.solve_succ_query(query, cpl)
    limit("knowledge_compilation", "provsql")
    limit("max_compilation_treewidth", 0)
    limit("knowledge_compiler", "")
    result = weighted_model_counting.solve_succ_query(query, cpl)
    assert testing.eq_prov_relations(result, expected)


@pytest.mark.parametrize("limited, program", [
    ("knowledge_compiler_timeout", "import time; time.sleep(3)"),
    pytest.param(
        "knowledge_compiler_max_memory", "x = bytearray(2 ** 30)",
        marks=pytest.mark.skipif(
            not sys.platform.startswith("linux"),
            reason="only Linux enforces the limit of the address space"
        )
    ),
])
def test_a_compiler_over_its_limits_is_stopped(limited, program, limit):  # noqa: F811,E501
    """A compiler of an empty d-DNNF, of probability 0, if not stopped."""
    limit("max_compilation_treewidth", 0)
    limit("knowledge_compiler_timeout", 1)
    limit("knowledge_compiler_max_memory", 256)
    program += "; import sys; open(sys.argv[1], 'w').close()"
    limit(
        "knowledge_compiler",
        f"{shlex.quote(sys.executable)} -c {shlex.quote(program)} {{nnf}}"
    )
    with pytest.raises(NotCompiledError):
        probability(SHARED, PROBABILITIES)
    limit(limited, 0)
    assert probability(SHARED, PROBABILITIES) == 0
