"""Amendment 26: a25_run.py on the questions of questions_n5.json (PQ_SET=n5).

    PQ_A26_GIVEN=1    arm QG//: the guidance in the syntax where // always means "given" (n5/given_syntax.py)
The other arms are those of Amendment 25, and the NeuroLang arms also differ by the engine folder this file is started in.
"""
import os
import sys
from pathlib import Path

import n3_harness  # noqa: F401  (first: it replaces the tables, the schema and the engine)
import amend23_replay

if os.environ.get("PQ_A26_GIVEN") == "1":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "n5"))
    from given_syntax import given
    earlier = amend23_replay.translate
    amend23_replay.translate = lambda text: given(earlier(text))

import a25_run  # noqa: E402

if __name__ == "__main__":
    a25_run.run.main()
