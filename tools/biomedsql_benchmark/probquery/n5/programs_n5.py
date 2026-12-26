"""Amendment 26: the reference programs of Amendment 25 (n4/programs_n4.py) in the syntax where // always means "given"."""
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H.parent / "n4")]
import programs_n4 as g4  # noqa: E402
from given_syntax import given  # noqa: E402

KINDS, closed_form, event, engine, answer = g4.KINDS, g4.closed_form, g4.event, g4.engine, g4.answer


def program(*args):
    return given(g4.program(*args))
