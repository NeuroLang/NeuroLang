import pytest
from nl_expr.config import config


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


@pytest.fixture
def breaking(limit):
    """Cycle breaking on for the test (``max_cycle_breaking_states`` is 0,
    off, by default), with room for the states of a test's components."""
    limit("max_cycle_breaking_states", 10 ** 6)
