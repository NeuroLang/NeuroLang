"""The five BiomedSQL tables as both arms read them, and their schema text.

    python tables.py        # (re)writes schema.txt (needs pyarrow and yaml)

Both arms see the same values: missing text is the empty string, the
booleans are the text 'True' or 'False' (Datalog has no True and False
constants), numbers are kept (a missing number is NULL in DuckDB and NaN in
NeuroLang; the tables hold no NaN and only ``drug_indication.usan_year`` has
missing numbers). For NeuroLang (``frames``) this is the reader of the
probe's ``biomedsql`` engine; for DuckDB (``create_views``) the views of
``probquery/sql_agent.py``.
"""

import yaml

from orig_common import HERE, ROOT, TABLES, table_path

SCHEMA = HERE / "schema.txt"
ENGINES = ROOT / "packages/neurolang_apps/neurolang_apps/utils/engines"


def frames():
    """The five tables as pandas frames, by short name."""
    import pandas as pd

    out = {}
    for name in TABLES:
        df = pd.read_parquet(table_path(name))
        for col in df.columns:
            if df[col].dtype == bool:
                df[col] = df[col].map({True: "True", False: "False"})
            elif df[col].dtype == object or str(df[col].dtype) in (
                    "string", "str"):
                values = df[col].dropna()
                if len(values) and isinstance(values.iloc[0], bool):
                    df[col] = df[col].map(
                        {True: "True", False: "False"}).fillna("")
                else:
                    df[col] = df[col].fillna("").astype(str)
        out[name] = df
    return out


def create_views(con):
    """The five tables as views of *con* (DuckDB), named by short name."""
    for name in TABLES:
        source = f"read_parquet('{table_path(name)}')"
        cols = con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        exprs = []
        for col, kind, *_ in cols:
            q = f'"{col}"'
            if kind == "VARCHAR":
                exprs.append(f"coalesce({q}, '') AS {q}")
            elif kind == "BOOLEAN":
                exprs.append(f"CASE WHEN {q} THEN 'True' WHEN NOT {q} THEN "
                             f"'False' ELSE '' END AS {q}")
            else:
                exprs.append(q)
        con.execute(f"CREATE VIEW {name} AS SELECT {', '.join(exprs)} "
                    f"FROM {source}")


def lock_statements():
    """After these, no file but the tables' can be read (as sql_agent)."""
    dirs = sorted({str(table_path(n).parent) + "/" for n in TABLES})
    return [f"SET allowed_directories = {dirs!r}",
            "SET enable_external_access = false",
            "SET lock_configuration = true"]


def _sample(name, n=2, width=40):
    import pyarrow.parquet as pq

    batch = next(pq.ParquetFile(table_path(name)).iter_batches(batch_size=n))

    def value(v):
        v = str(v) if isinstance(v, bool) else ("" if v is None else v)
        s = repr(v)
        return s if len(s) <= width else s[:width] + "..."

    return ["(" + ", ".join(value(v) for v in r.values()) + ")"
            for r in batch.to_pylist()]


def write_schema():
    """The schema text of both arms: the tables, their columns in order, a
    description (that of the probe's engine) and two rows."""
    import pyarrow.parquet as pq

    preds = yaml.safe_load(open(ENGINES / "engines.yaml"))["engines"][
        "biomedsql"]["predicates"]
    lines = ["The database has five tables (columns in order):"]
    for name in TABLES:
        cols = pq.read_schema(table_path(name)).names
        desc = " ".join(preds[name]["description"].split())
        lines.append(f"- {name}({', '.join(cols)}): {desc}.")
        lines += [f"    e.g. {s}" for s in _sample(name)]
    lines.append("In every table missing text is the empty string and the "
                 "booleans are the text 'True' or 'False'.")
    SCHEMA.write_text("\n".join(lines) + "\n")


def schema():
    return SCHEMA.read_text()


if __name__ == "__main__":
    write_schema()
    print(schema())
