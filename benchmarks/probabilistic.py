"""
Time probabilistic queries with each exact solver on its own.

``NeurolangPDL`` chains its solvers, so a timing through the default chain
does not tell which one answered. Here the frontend gets a single solver.
Each timing includes parsing and planning the program, not only solving it.
"""
import importlib

from ._backend import BACKENDS, use_backend

SOLVERS = {
    "lifted": "nl_core.probabilistic.dalvi_suciu_lift",
    "wmc": "nl_core.probabilistic.weighted_model_counting",
}


def _program(solver, backend):
    """A ``NeurolangPDL`` whose only probabilistic solver is ``solver``."""
    use_backend(backend)
    from neurolang.frontend import NeurolangPDL

    module = importlib.import_module(SOLVERS[solver])
    return NeurolangPDL(
        probabilistic_solvers=(module.solve_succ_query,),
        probabilistic_marg_solvers=(module.solve_marg_query,),
    )


def _skip_wmc_on_polars(solver, backend):
    """
    Skip weighted model counting on polars, where it fails: its relations have
    no ``rename_columns``. asv skips a benchmark whose setup raises
    NotImplementedError.
    """
    if solver == "wmc" and backend == "polars":
        raise NotImplementedError("WMC does not run on polars")


def _solve(nl, program):
    """Run ``program``, leaving ``nl`` as it was."""
    with nl.scope:
        len(nl.execute_datalog_program(program))


class TimeLiftableQuery:

    """A hierarchical query, which both solvers answer."""

    params = [list(SOLVERS), [100, 200, 1_000_000], BACKENDS]
    param_names = ["solver", "n", "backend"]
    timeout = 5 * 60
    # Above this size weighted model counting runs out of memory.
    wmc_max_n = 200

    def setup(self, solver, n, backend):
        _skip_wmc_on_polars(solver, backend)
        if solver == "wmc" and n > self.wmc_max_n:
            raise NotImplementedError(
                f"WMC runs out of memory above n={self.wmc_max_n}"
            )
        nl = _program(solver, backend)
        nl.add_probabilistic_facts_from_tuples(
            [(0.5, i, i % 20) for i in range(n)], name="p"
        )
        nl.add_probabilistic_facts_from_tuples(
            [(0.5, i) for i in range(n)], name="q"
        )
        self.nl = nl

    def time_succ_query(self, solver, n, backend):
        """``P(z(y))``, one probability per value of ``y``."""
        _solve(
            self.nl,
            "z(y, PROB) :- q(x), p(x, y).\n"
            "ans(y, pr) :- z(y, pr).",
        )


class TimeNonLiftableQuery:

    """
    The query ``r(x), s(x, y), t(y)``, which is #P-hard: lifted inference
    declines it, so only weighted model counting is timed.
    """

    params = [[10, 14]]
    param_names = ["n"]
    timeout = 5 * 60

    def setup(self, n):
        nl = _program("wmc", "pandas")
        nodes = [(0.5, i) for i in range(n)]
        nl.add_probabilistic_facts_from_tuples(nodes, name="r")
        nl.add_probabilistic_facts_from_tuples(
            [
                (0.5, i, j % n)
                for i in range(n)
                for j in (i, i + 1, 3 * i + 2)
            ],
            name="s",
        )
        nl.add_probabilistic_facts_from_tuples(nodes, name="t")
        self.nl = nl

    def time_succ_query(self, n):
        """``P(z)``, a single Boolean probability."""
        _solve(
            self.nl,
            "z(PROB) :- r(x), s(x, y), t(y).\n"
            "ans(pr) :- z(pr).",
        )
