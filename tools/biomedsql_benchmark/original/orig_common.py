"""What every script of the original-questions experiment shares.

The questions are the BiomedSQL authors' test sample, ``dev_sample.csv`` of
their Hugging Face dataset (NIH-CARD/BiomedSQL), at a pinned revision. The
file is data: it is downloaded into ``data/`` (git-ignored) by
``fetch_questions.py`` and checked against its sha256 before every use.

The five tables are BiomedSQL's own parquet files (the ``db_data`` folder of
the same dataset), read from ``BIOMEDSQL_DB`` (default: the probe's copy
under ``neurolang_data``).
"""

import ast
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent                      # tools/biomedsql_benchmark
ROOT = HERE.parents[2]
DATA = HERE / "data"
RESULTS = HERE / "results"

REPO = "NIH-CARD/BiomedSQL"
REVISION = "a017d4efce2a24f1296fba730524e86115872780"
QUESTIONS_FILE = "benchmark_data/dev_sample.csv"
QUESTIONS_URL = (
    f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
    f"{QUESTIONS_FILE}"
)
QUESTIONS_SHA256 = (
    "ac1221d2e1cb7bce0aeb158c790ec24edb040f8bf9c51a3104b1baf13320a6d3"
)
QUESTIONS_PATH = DATA / "dev_sample.csv"

DB = Path(os.environ.get(
    "BIOMEDSQL_DB", ROOT / "neurolang_data/probe/goldq/biomedsql/db"
))
# Short relation names (as the probe's engine and SQL arm name them) and
# BiomedSQL's table names.
TABLES = {
    "pd_gwas": "ParkinsonDisease_CompleteGeneData_No23andMe",
    "ad_gwas": "AlzheimerDisease_CombinedGeneData_UUID",
    "smr": "NeurodegenerativeDiseases_SMR_Genes_Full",
    "drug": "DrugGeneTargets_ComprehensiveAnnotations_updated",
    "drug_indication": "DrugTargets_IndicationsAndTherapeuticUses",
}
SHORT = {v: k for k, v in TABLES.items()}

csv.field_size_limit(sys.maxsize)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def table_path(name):
    return DB / f"{TABLES[name]}.parquet"


def load_questions(check=True):
    """The 546 rows of dev_sample.csv, in file order."""
    if check and sha256(QUESTIONS_PATH) != QUESTIONS_SHA256:
        raise SystemExit(f"{QUESTIONS_PATH} does not have the pinned sha256")
    with open(QUESTIONS_PATH, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def probe_item_ids():
    """The ids of B/items.json (the probe's 160 items, dev and test)."""
    return {i["id"]: i["split"]
            for i in json.load(open(BENCH / "items.json"))["items"]}


def scored_questions():
    """The questions of the experiment: the 546 minus those of items.json."""
    used = probe_item_ids()
    return [q for q in load_questions() if q["uuid"] not in used]


def gold_rows(question):
    """BiomedSQL's stored result of the gold query: a list of dicts."""
    return ast.literal_eval(question["execution_results"])


def template_key(t):
    return int(t[1:])
