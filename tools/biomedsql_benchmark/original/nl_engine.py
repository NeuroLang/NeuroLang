"""The NeuroLang engine of arm N: the five tables of ``tables.py`` as
relations of the same names and columns, and the two string functions of the
probe's ``biomedsql`` engine (``lcase``, ``str_contains``). Nothing else: no
derived relation, no probabilistic fact. Runs on unmodified NeuroLang master
(the commit of ``ENGINE``): this file does not use the probe branch's engine
folder.
"""

BUILTINS = ["lcase", "str_contains"]


def columns():
    """The columns of every relation, by name (from the parquet schemas)."""
    import pyarrow.parquet as pq

    from orig_common import TABLES, table_path

    return {n: pq.read_schema(table_path(n)).names for n in TABLES}


def build():
    from neurolang.frontend import NeurolangPDL
    from neurolang_apps.utils.engine_registry import BUILTIN_SYMBOLS

    from tables import frames

    nl = NeurolangPDL()
    for name in BUILTINS:
        nl.add_symbol(BUILTIN_SYMBOLS[name], name=name)
    for name, df in frames().items():
        nl.add_tuple_set(df, name=name)
    return nl
