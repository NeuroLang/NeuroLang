"""Pytest configuration file."""
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run slow tests"
    )
    parser.addoption(
        "--runpolars", action="store_true", default=False,
        help="run the tests of the experimental polars backend"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: mark test as slow to run")


def _is_polars_test(item):
    """Whether the test, or one of its parameters, is of the polars backend."""
    params = getattr(getattr(item, "callspec", None), "params", {})
    return "polars" in item.nodeid.lower() or any(
        str(getattr(value, "__name__", "")).endswith(".polars")
        for value in params.values()
    )


def pytest_collection_modifyitems(config, items):
    skip_polars = pytest.mark.skip(reason="need --runpolars option to run")
    for item in items:
        if not config.getoption("--runpolars") and _is_polars_test(item):
            item.add_marker(skip_polars)

    skip_slow = pytest.mark.skip(reason="need --runslow option to run")
    for item in items:
        if "slow" in item.keywords and not config.getoption("--runslow"):
            item.add_marker(skip_slow)


@pytest.fixture
def recursion_limit():
    """
    Set the recursion limit to 1000, the default of Python, whatever the
    test runner sets.

    The tests of structures deeper than the limit, such as a chain of
    views or of atoms, size them from the yielded limit, so that they stay
    small, are deterministic and show that no walk recurses once per
    level.
    """
    import sys

    previous_limit = sys.getrecursionlimit()
    recursion_limit = 1000
    sys.setrecursionlimit(recursion_limit)
    yield recursion_limit
    sys.setrecursionlimit(previous_limit)
