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
