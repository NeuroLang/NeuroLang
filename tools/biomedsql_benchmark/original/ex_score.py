"""The BiomedSQL authors' execution accuracy (EX) and Jaccard (JAC).

A transcription, without pandas, of ``get_metrics`` with
``uuid_finder=find_uuid_in_row``, the path the authors use for their agents
(``analyze_react_results``), in ``utils/analysis_utils.py`` of
https://github.com/NIH-CARD/biomedsql at commit
cfd9e9c52fa19d2b263d495309339c49e852a08c (lines 16-38 and 119-160):

* the UUID of a returned row is its first value that is a string starting
  with one of the authors' UUID prefixes (``find_uuid_in_row``);
* when some returned row has one, EX is 1 iff the set of the returned rows'
  UUIDs (a row without one adds None) equals the set of the gold rows'
  UUIDs, and JAC is |intersection| / |union| (1 when both are empty);
* when no returned row has one (an empty result included), the two sets are
  those of all the values of the gold rows and of the returned rows, the
  latter with None added when there are rows (the authors' frame has gained
  a UUID column of None by then);
* templates Q26 and Q71 (counts) compare integers instead: for Q26 the last
  integer of the gold result against the set of integers returned, for Q71
  the two sets of integers. Neither template is in the authors' 546
  questions, so this branch is never used here; it is kept for fidelity;
* no query that ran (``ran`` false: no final query, or it failed) is EX 0
  and JAC 0, whatever the gold.

``check_scorer.py`` checks this transcription against the authors' function.
"""

UUID_PREFIXES = [
    "PDno23andme_full_gene_notext",
    "DrugGeneTargets_v2",
    "DrugTargetsIndication121923_text",
    "NDD_SMR_genes_all_update_text",
    "AD_combo_gene_notext_UUID",
    "AlzheimerDisease_GeneAssoc_UUID",
    "DrugTargets_LiscensingAndUses",
    "DrugTargets_UsesAndDosages",
    "NeurodegenerativeDisease_AlleleFrequencies",
    "ParkinsonDisease_GeneAssoc_UUID",
]


def find_uuid_in_row(row):
    """The first value of *row* that starts with a known UUID prefix."""
    for val in row:
        if isinstance(val, str):
            for prefix in UUID_PREFIXES:
                if val.startswith(prefix):
                    return val
    return None


def _values(rows):
    return {v for r in rows for v in r}


def _digits(rows):
    return [int(x) for r in rows for x in r if str(x).isdigit()]


def score(question_id, gold, returned, ran=True):
    """EX (0 or 1), JAC and the number of returned rows.

    *gold* is BiomedSQL's stored result (a list of dicts); *returned* the
    rows of the final query (a list of tuples), in full."""
    prefix = question_id.split(".")[0]
    gold_tuples = [tuple(r.values()) for r in gold]
    returned = [tuple(r) for r in returned]
    if prefix == "Q26":
        gold_ids = {_digits(gold_tuples)[-1]}
        test_ids = set(_digits(returned))
    elif prefix == "Q71":
        gold_ids = set(_digits(gold_tuples))
        test_ids = set(_digits(returned))
    else:
        uuids = [find_uuid_in_row(r) for r in returned]
        if returned and any(u is not None for u in uuids):
            gold_ids = ({r.get("UUID") for r in gold}
                        if any("UUID" in r for r in gold) else set())
            test_ids = set(uuids)
        else:
            gold_ids = _values(gold_tuples)
            # The authors' frame has gained a UUID column of None by then.
            test_ids = _values(returned) | ({None} if returned else set())
    if not ran:
        return {"ex": 0, "jaccard": 0.0, "rows": len(returned)}
    inter = len(gold_ids & test_ids)
    union = len(gold_ids | test_ids)
    return {"ex": int(gold_ids == test_ids),
            "jaccard": inter / union if union > 0 else 1.0,
            "rows": len(returned)}
