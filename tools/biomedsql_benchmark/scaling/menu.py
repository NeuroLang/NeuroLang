"""The tuning menu of PROTOCOL.md (amendment 1), the same for every system.

``options(system, query)`` lists the option sets (``run_one.DEFAULTS`` is the
default; the first element is always the default).  ``K_GRID`` is Scallop's
menu, run in increasing order.  Options of ProbLog and NeuroLang must pass the
possible-worlds check on the micro instances (``check.py micro``) to be
eligible; a finite ``k`` is eligible without it, and must instead agree with
the closed form / the agreed exact answer at the dev sizes and at every size
of the grid.
"""

from run_one import DEFAULTS

DEV_SIZES = [1000, 10000]
K_GRID = [10, 30, 100, 300, 1000, 3000, 10000, 10**9]
KNOWLEDGE_COMPILERS = ["sdd", "fsdd", "ddnnf"]
NEUROLANG = [
    {},
    {"backend": "polars"},
    {"contractions": False},
]
# ProvSQL 1.14.0 (amendment 3): the default (exact guarantee, the cost-based
# chooser; inversion-free certification on), the documented 'boolean'
# provenance class (safe-query rewriting, joint-width and Moebius routes), and
# knowledge compilation forced with d4.
PROVSQL = [
    {},
    {"provenance": "boolean"},
    {"method": "compilation"},
]
# Not eligible (possible-worlds check, amendment 3 (c)): 'boolean' gave PD = 0
# instead of 0.9695 for S1 on micro12 in the registered check (and in 10 of
# 60 repeats of that run; the Moebius route answers nondeterministically).
# It is run on the grid for the record, never chosen by the tuning rule.
INELIGIBLE = {"provsql": [{"provenance": "boolean"}]}
# not on the menu: [PROBABILISTIC_SOLVER] check_unate (a soundness switch,
# not a performance setting); [CHASE], [MAGIC_SETS] (not used by these
# queries: no recursion, no constants bound by magic sets beyond the query's)


def options(system, query):
    if system == "neurolang":
        return NEUROLANG
    if system == "provsql":
        # S6 is expected(COUNT(*)), which takes no method: no d4 option
        return PROVSQL[:2] if query == "S6" else PROVSQL
    if system == "problog":
        extra = [{}]
        if query == "S5":
            extra = [{}, {"propagate_evidence": True}]
        if query in ("S1", "S6"):
            extra = [{}, {"per_answer": True}]
        out = [{"kc": kc, **e} for kc in KNOWLEDGE_COMPILERS for e in extra]
        # default first
        out.sort(key=lambda o: (o != {"kc": "sdd"}, ))
        return [{k: v for k, v in o.items() if DEFAULTS["problog"].get(k) != v}
                for o in out]
    if system == "scallop-exact":
        return [{"k": k} for k in K_GRID]
    raise ValueError(system)
