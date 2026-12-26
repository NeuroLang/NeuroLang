"""Amendment 27: a26_run.py on the questions of questions_n6.json (PQ_SET=n6), with a cap on what one file may cost.

    PQ_A27_CAP=X    USD: a cell stops once its file has cost X
"""
import os
import sys

import a26_run

if __name__ == "__main__":
    if os.environ.get("PQ_A27_CAP"):
        sys.argv += ["--max-usd", os.environ["PQ_A27_CAP"]]
    a26_run.a25_run.run.main()
