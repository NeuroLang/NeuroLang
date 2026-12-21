"""Pytest configuration file."""
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run slow tests"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: mark test as slow to run")


def pytest_collection_modifyitems(config, items):
    skip_slow = pytest.mark.skip(reason="need --runslow option to run")
    for item in items:
        if "slow" in item.keywords and not config.getoption("--runslow"):
            item.add_marker(skip_slow)


@pytest.fixture
def recursion_limit():
    """
    For some unknown reason, pytest sets the recursionlimit to 10000
    when running the tests, which is causing some issues
    (`Segmentation fault`) when the flatten_query function raises a
    RecursionError as is the case in `test_flatten_recursive`.
    To avoid issues, we set the recursionlimit to 1000 (the default value
    in python) with this fixture.
    """
    import sys

    previous_limit = sys.getrecursionlimit()
    recursion_limit = 1000
    sys.setrecursionlimit(recursion_limit)
    yield recursion_limit
    sys.setrecursionlimit(previous_limit)
