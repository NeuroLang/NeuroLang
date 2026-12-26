"""The planted errors: for each question and language, the text edits that turn the right program into a wrong one.

``PLANTED[question, lang][error]`` is a list of replacements (old, new) made in order on the program of bases.json, or
the text of the wrong program. A pattern that starts with "re:" is a regular expression. Every replacement must apply.
The error has the same name, and the same event (``mutants.py``), in the three languages. The code that an error leaves
without a use is removed too, so that a leftover does not point to the error. ``build.py`` runs every program and keeps
an error only where it equals the value of its event in the three languages. The edits were written by a Claude model.
"""
import collections
import re

PLANTED = collections.defaultdict(dict)
END = r"[\s\S]*"


def apply(text, edit):
    if isinstance(edit, str):
        return edit
    for old, new in edit:
        if old.startswith("re:"):
            text, n = re.subn(old[3:], lambda m: new, text)
        else:
            n, text = text.count(old), text.replace(old, new)
        assert n, f"no match: {old!r}\n{text}"
    return text


def plant(questions, lang, **errors):
    for q in questions.split():
        for name, edit in errors.items():
            PLANTED[q, lang][name.replace("_", " ")] = edit


sql = lambda q, **e: plant(q, "sql", **e)
psql = lambda q, **e: plant(q, "provsql", **e)
nl = lambda q, **e: plant(q, "neurolang", **e)
NONE = lambda e, t="": f"EXP(SUM(LN(1 - {e})))"

# ---------------------------------------------------------------- SQL
sql("o:P2a-0", organ_dropped=[("\n  JOIN dataset_organ org ON org.dataset = te.dataset", ""), (" AND org.organ='brain'", "")],
    disease_dropped=[(" AND te.disease='AD'", "")])
sql("o:P2a-2", organ_dropped=[("\nJOIN dataset_organ d ON te.dataset = d.dataset", ""), (" AND d.organ = 'brain'", "")],
    disease_dropped=[(" AND te.disease = 'AD'", "")])
sql("o:P2c-0", disease_dropped=[(" AND disease='AD'", "")])
sql("o:P2c-1", disease_dropped=[(" AND disease = 'AD'", "")])
sql("o:P3a-0", disease_dropped=[("\n  AND disease = 'AD'", "")])
sql("o:P3a-2", disease_dropped=[("disease = 'AD'\n  AND ", "")])
sql("o:P3b-0", disease_dropped=[(" AND sc.disease = 'AD'", "")])
sql("o:P3b-1", disease_dropped=[("\n  WHERE sc.disease = 'AD'", "")])
sql("o:P3c-0", reliability_dropped=[(" * dr.prob", ""), ("\nJOIN dataset_reliable dr ON te.dataset = dr.dataset", "")])
sql("o:P3c-1", reliability_dropped=[(" * dr.prob", ""), ("\nJOIN dataset_reliable dr ON dr.dataset = te.dataset", "")])
sql("o:P4a-2", second_condition_dropped=[("re:,\ncau AS " + END, "\nSELECT 1 - EXP(SUM(LN(1 - p_ev))) AS answer FROM ev")],
    shared_gene_broken=[("re:,\ngeneboth AS " + END, "\nSELECT (SELECT 1 - EXP(SUM(LN(1 - p_ev))) FROM ev) * "
                         "(SELECT 1 - EXP(SUM(LN(1 - p_cau))) FROM cau) AS answer")])
sql("f:P4a-4", second_condition_dropped=[(r"re:\ncau AS \([\s\S]*?\),\nev_agg", "\nev_agg"),
                                         ("re:,\ncau_agg AS " + END, "\nSELECT 1 - EXP(SUM(LN(1 - p_ev))) AS prob\nFROM ev_agg")],
    shared_gene_broken=[("re:,\nper_gene AS " + END, "\nSELECT (SELECT 1 - EXP(SUM(LN(1 - p_ev))) FROM ev_agg) *\n"
                         "       (SELECT 1 - EXP(SUM(LN(1 - p_cau))) FROM cau_agg) AS prob")])
sql("o:P4b-1 o:P4b-3", reliability_dropped=[(r"re:SELECT dr\.dataset,[\s\S]*?GROUP BY dr\.dataset, dr\.prob",
    "SELECT ev.dataset, 1 - EXP(SUM(LN(1 - ev.prob))) AS p\n  FROM ev\n  GROUP BY ev.dataset")])
sql("o:P4c-5", reliability_dropped=[("SELECT r.dataset,\n         r.prob * g3", "SELECT g3.dataset,\n         g3"),
    ("FROM dataset_reliable r\n  JOIN test_evidence g3 ON g3.dataset = r.dataset AND g3.gene = 'PSMC3' AND g3.disease = 'AD'\n",
     "FROM test_evidence g3\n"),
    ("g6.dataset = r.dataset AND g6.gene = 'PSMC6' AND g6.disease = 'AD'",
     "g6.dataset = g3.dataset AND g6.gene = 'PSMC6' AND g6.disease = 'AD'\n  WHERE g3.gene = 'PSMC3' AND g3.disease = 'AD'")])
sql("f:P4c-2", reliability_dropped=[("d.prob * ", ""), ("JOIN dataset_reliable d ON d.dataset = ds.dataset\n", "")])
sql("o:P5a-0", alternative_dropped=[("LN(1 - p) * is_brain + LN(1 - p*rp) * (1 - is_brain)", "LN(1 - p*rp)"),
    ("\n         CASE WHEN org.organ = 'brain' THEN 1 ELSE 0 END AS is_brain,", ""),
    ("\n  LEFT JOIN dataset_organ org ON te.dataset = org.dataset", ""), ("prob_union", "p")],
    or_read_as_and=[("  SELECT EXP(SUM(LN(1 - p) * is_brain + ", "  SELECT EXP(SUM(LN(1 - p) * is_brain)) AS no_brain,\n"
                     "         EXP(SUM(LN(1 - p*rp))) AS no_reliable,\n         EXP(SUM(LN(1 - p) * is_brain + "),
                    ("SELECT 1 - prod AS prob_union", "SELECT 1 - no_brain - no_reliable + prod AS p")])
sql("o:P5a-2", alternative_dropped=[(r"re:LN\(\n  CASE WHEN [\s\S]*?  END\n\)", "LN(1 - ev.p * COALESCE(rel.r, 0))"),
    (r"re:brain AS \([\s\S]*?\),\n", ""), ("LEFT JOIN brain b ON ev.dataset = b.dataset\n", ""), ("p_union", "p")],
    or_read_as_and=[("SELECT 1 - EXP(SUM(LN(\n", "SELECT 1 - EXP(SUM(CASE WHEN b.dataset IS NOT NULL THEN LN(1 - ev.p) ELSE 0 END))\n"
                     "  - EXP(SUM(LN(1 - ev.p * COALESCE(rel.r, 0))))\n  + EXP(SUM(LN(\n"), ("p_union", "p")])
sql("o:P5b-0", alternative_dropped=[("(1 - (1 - ev.e3)*(1 - ev.e6))", "ev.e3"),
    (",\n         MAX(CASE WHEN gene='PSMC6' THEN prob ELSE 0 END) AS e6", ""), ("gene IN ('PSMC3','PSMC6')", "gene='PSMC3'")],
    or_read_as_and=[("  SELECT ev.dataset,\n", "  SELECT ev.dataset,\n         r.prob * ev.e3 AS p3,\n         r.prob * ev.e6 AS p6,\n"),
                    ("SELECT 1 - EXP(SUM(LN(1 - p))) AS", "SELECT 1 - EXP(SUM(LN(1 - p3))) - EXP(SUM(LN(1 - p6)))\n"
                     "       + EXP(SUM(LN(1 - p))) AS")])
sql("f:P5b-3", alternative_dropped=[("t.gene IN ('EGFR','EPHA1')", "t.gene='EGFR'"), ("gene_union", "p_gene"), ("prob_union", "p")],
    or_read_as_and=[("MAX(p_rel) AS r,\n", "MAX(p_rel) AS r,\n    COALESCE(MAX(p_ev) FILTER (WHERE gene='EGFR'), 0) AS e1,\n"
                     "    COALESCE(MAX(p_ev) FILTER (WHERE gene='EPHA1'), 0) AS e2,\n"),
                    ("SELECT 1 - EXP(SUM(LN(1 - r * gene_union))) AS prob_union",
                     "SELECT 1 - EXP(SUM(LN(1 - r * e1))) - EXP(SUM(LN(1 - r * e2)))\n       + EXP(SUM(LN(1 - r * gene_union))) AS p")])
P5C = [(",\n         do_.organ\n", "\n"), ("\n  JOIN dataset_organ do_ ON do_.dataset = te.dataset", ""),
       ("\n         MAX(organ) AS organ,", "")]
sql("f:P5c-0 o:P5c-0", alternative_dropped=P5C + [("per_ds.organ, ", ""), (r"re:SELECT\n  1 - \([\s\S]*?\) AS answer",
                                                                            "SELECT 1 - EXP(SUM(LN(1 - r*q))) AS answer")],
    organ_dropped=P5C + [("re:,\njoined AS " + END, "\nSELECT 1 - EXP(SUM(LN(1 - q))) AS answer\nFROM per_ds")])
sql("f:P5d-1 o:P5d-1", alternative_dropped=[("re:    CASE WHEN MAX\\(CASE WHEN is_brain=1 AND prob=1[\\s\\S]*?END AS p_x0,\n", ""),
    ("is_brain=0 AND ", ""), (",\n         CASE WHEN o.organ='brain' THEN 1 ELSE 0 END AS is_brain", ""),
    ("\n  JOIN dataset_organ o ON o.dataset = t.dataset", ""), ("SELECT p_x0, p_y0", "SELECT p_y0"),
    ("1 - p_x0 * (p_y0 + p_y1)", "1 - (p_y0 + p_y1)")],
    distinctness_dropped=[(r"re:END AS p_y0,\n[\s\S]*?END AS p_y1", "END AS p_y0"), ("p_y0, p_y1", "p_y0"),
                          ("1 - p_x0 * (p_y0 + p_y1)", "1 - p_x0 * p_y0")])
P6A = [("re:COALESCE\\(\\(SELECT EXP\\(SUM\\(LN\\(1 - te.prob\\)\\)\\) FROM test_evidence te\n.*\n *AND te.gene <> [\\s\\S]*?AS e0",
        "@"), (",\n    @", "")]
sql("o:P6a-3 f:P6a-1", condition_dropped=P6A + [(", o.organ,", ","), ("\n  JOIN dataset_organ o ON o.dataset = r.dataset", ""),
    (r"re: AS not_a,[\s\S]*?AS not_a_not_b", " AS not_a"), ("(1 - not_a - not_b + not_a_not_b) / (1 - not_b)", "1 - not_a")],
    organ_dropped=[(", o.organ,", ","), ("\n  JOIN dataset_organ o ON o.dataset = r.dataset", ""),
                   ("CASE WHEN organ = 'blood' THEN LN(1 - e0) ELSE 0 END", "LN(1 - e0)"),
                   (r"re:CASE WHEN organ = 'blood' THEN (LN.*)\n.*END", "LN(1 - e0) + LN(1 - r * (1 - none_other))")])
sql("o:P6b-1", negated_clause_dropped=[(r"re:,\ncaus AS \([\s\S]*?\n\),", ","), ("re:,\ncausagg AS .*", ""),
                                       (" * causagg.p_nocaus", ""), ("FROM evagg, causagg", "FROM evagg")],
    negation_lost=[("COALESCE(EXP(SUM(LN(1 - prob))), 1) AS p_nocaus", "COALESCE(1 - EXP(SUM(LN(1 - prob))), 0) AS p_caus"),
                   ("p_nocaus", "p_caus")])
CAUS = "EXP(COALESCE((SELECT SUM(LN(1 - prob)) FROM caus), 0))"
sql("o:P6b-0", negated_clause_dropped=[(" *\n  " + CAUS, ""), (r"re:,\ncaus AS \([\s\S]*?\n\)", "")],
    negation_lost=[(CAUS, f"(1 - {CAUS})")])
sql("f:P6c-3 o:P6c-1", condition_dropped=[(r"re:  SELECT\n    SUM\(CASE WHEN is_brain = 1 .* AS logC,\n", "  SELECT\n"),
    (r"re:AS logA,\n[\s\S]*?AS logAC", "AS logA"), (",\n         CASE WHEN org.organ = 'brain' THEN 1 ELSE 0 END AS is_brain", ""),
    ("\n  LEFT JOIN dataset_organ org ON te.dataset = org.dataset", ""),
    ("(1 - (EXP(logA) + EXP(logC) - EXP(logAC))) / (1 - EXP(logC))", "1 - EXP(logA)")],
    joint_for_conditional=[("(1 - (EXP(logA) + EXP(logC) - EXP(logAC))) / (1 - EXP(logC))", "1 - (EXP(logA) + EXP(logC) - EXP(logAC))")])
sql("o:P6d-0 o:P6d-1", negated_clause_dropped=[("(1 - pd.no_pd) * ad.no_ad AS ans FROM pd, ad", "1 - pd.no_pd AS ans FROM pd"),
                                       ("re:,\nad AS .*", "")], negation_lost=[("* ad.no_ad", "* (1 - ad.no_ad)")])
sql("o:P7b-0", reliability_dropped=[("COALESCE(dr.prob,0) * ", ""), ("\n  LEFT JOIN dataset_reliable dr ON dr.dataset = te.dataset", "")])
sql("o:P7b-2", reliability_dropped=[("1 - (1 - t.prob * r.prob) AS p", "t.prob AS p"), ("\n  JOIN dataset_reliable r ON r.dataset = t.dataset", "")])
sql("o:P7c-5", reliability_dropped=[("dr.prob * ", ""), ("\nJOIN dataset_reliable dr ON dr.dataset = pd.dataset", "")])
sql("f:P7c-0", reliability_dropped=[("dr.prob * ", ""), ("\nJOIN dataset_reliable dr ON dr.dataset = ev.dataset", "")])
sql("f:P4d-3", second_condition_dropped=[("org.organ IN ('brain', 'blood')", "org.organ = 'brain'"),
    (r"re:    COALESCE\(1 - EXP\(SUM\(LN\(1-prob\)\) FILTER \(WHERE organ='brain'\)\), 0\) \*\n.* AS p_both", "    1 - EXP(SUM(LN(1-prob))) AS p_brain"),
    ("p_both", "p_brain"), ("gene_both", "gene_brain"), ("SELECT te.gene, org.organ, te.prob", "SELECT te.gene, te.prob")],
    shared_gene_broken=[("re:,\ngene_both AS " + END, "\nSELECT (1 - EXP(SUM(LN(1-prob)) FILTER (WHERE organ='brain'))) *\n"
                         "       (1 - EXP(SUM(LN(1-prob)) FILTER (WHERE organ='blood'))) AS p_some\nFROM gene_organ")])
sql("o:P4d-0", second_condition_dropped=[("org.organ IN ('brain','blood')", "org.organ = 'brain'"),
    ("SELECT te.gene, org.organ, te.prob", "SELECT te.gene, te.prob"),
    ("re:,\nbothg AS " + END, "\nSELECT 1 - EXP(SUM(LN(1 - prob))) AS answer FROM ev")],
    shared_gene_broken=[("re:,\nbothg AS " + END, "\nSELECT (SELECT 1 - EXP(SUM(LN(1 - prob))) FROM ev WHERE organ='brain')\n"
                         "     * (SELECT 1 - EXP(SUM(LN(1 - prob))) FROM ev WHERE organ='blood') AS answer")])
sql("o:P4e-0", second_condition_dropped=[(r"re: AS p_pd,\n[\s\S]*? AS p_ad", " AS p_pd"), (r"re:,\ngene_both AS [\s\S]*",
    "\nSELECT 1 - EXP(SUM(LN(1 - p_pd))) AS prob_some_gene\nFROM ev")],
    shared_gene_broken=[(r"re:,\ngene_both AS [\s\S]*", "\nSELECT (1 - EXP(SUM(LN(1 - p_pd)))) * (1 - EXP(SUM(LN(1 - p_ad)))) AS prob\nFROM ev")])
sql("o:P4e-1", second_condition_dropped=[(r"re:,\nad_probs AS [\s\S]*", "\nSELECT 1 - EXP(SUM(LN(1 - p_pd))) AS answer\nFROM pd_probs")],
    shared_gene_broken=[(r"re:\nSELECT 1 - EXP\(SUM\(LN\(1 - p_pd \* p_ad[\s\S]*", "\nSELECT (SELECT 1 - EXP(SUM(LN(1 - p_pd))) FROM pd_probs)\n"
                         "     * (SELECT 1 - EXP(SUM(LN(1 - p_ad))) FROM ad_probs) AS answer")])
sql("h:H1-4 h:H1-0", second_condition_dropped=[(" * m3.pE", ""), ("re:\nJOIN mask_ev m3 .*", ""), ("re:,'[^',]*'\\)\\)", "))")],
    reliability_dropped=[("CASE WHEN (m.mask >> i.i) & 1 = 1 THEN 1 - e.pe ELSE 1 END", "1 - e.pe"),
                         ("\n  JOIN inv i ON i.dataset = e.dataset", "")])
sql("h:H2-5 h:H2-0", count_off_by_one=[(r"re:pair AS \([\s\S]*?\n\),\n", ""), ("SELECT (SELECT sum(p2) FROM pair) AS s2,\n       (SELECT sum(p3)", "SELECT (SELECT sum(p3)"),
    ("(SELECT sum(p2) FROM pair) - 2*(SELECT sum(p3) FROM triple) + 3*(SELECT p4 FROM all4)", "(SELECT sum(p3) FROM triple) - 3*(SELECT p4 FROM all4)")],
    reliability_dropped=[(r"re:\ba\.r\*", ""), (r"re:(?<![.\w])r\*", ""), ("rel AS (SELECT dataset, prob AS r FROM dataset_reliable),\n", ""),
                         ("SELECT dataset FROM ev UNION SELECT dataset FROM rel", "SELECT DISTINCT dataset FROM ev"),
                         (", COALESCE(rel.r,0) AS r", ""), ("\n  LEFT JOIN rel ON rel.dataset=ds.dataset", ""),
                         ("SELECT dataset, r,\n", "SELECT dataset,\n"), ("GROUP BY dataset, r", "GROUP BY dataset")])
H3 = r"re:    COALESCE\(\(SELECT (?:(?!COALESCE).)*? AS none_%s,\n"
sql("h:H3-0 h:H3-1", and_read_as_or=[(r"re:    COALESCE\(\(SELECT[\s\S]*? AS none_y,\n", ""),
    (r"re:SELECT 1 - EXP\(SUM\(LN\(1 - r \* \(1 - none_x\)\)\)\)\n.*\n.*AS answer", "SELECT 1 - EXP(SUM(LN(1 - r * (1 - none_xy)))) AS answer")],
    reliability_dropped=[("r * (1 - none", "(1 - none"), ("r.dataset, r.prob AS r,", "r.dataset,")])
sql("h:H6-0", children_only=[("JOIN sub s ON mp.parent = s.child", "WHERE mp.parent = 'Overnutrition'"), ("WITH RECURSIVE", "WITH")],
    heading_only=[(r"re:WITH RECURSIVE sub[\s\S]*?\),\nrows", "WITH rows"), ("mesh_heading IN (SELECT child FROM sub)", "mesh_heading = 'Overnutrition'")])
sql("h:H6-1", children_only=[("JOIN sub s ON m.parent = s.h", "WHERE m.parent = 'Neoplasms'"), ("WITH RECURSIVE", "WITH")],
    heading_only=[(r"re:WITH RECURSIVE sub[\s\S]*?\),\nhits", "WITH hits"), ("i.mesh_heading IN (SELECT h FROM sub)", "i.mesh_heading = 'Neoplasms'")])
SOME = ("1 - EXP(SUM(LN(1 - prob))) AS p FROM", "COALESCE(1 - EXP(SUM(LN(1 - prob))), 0) AS p FROM")
sql("h:H7-0", and_read_as_or=[SOME, ("pg.p * pi.p AS answer", "1 - (1 - pg.p) * (1 - pi.p) AS answer")],
    second_condition_dropped=[(r"re:desc_i\(root, node\) AS \([\s\S]*?\n\),\n", ""), (r"re:\ni AS \([\s\S]*?\n\),", ""),
                              ("re:,\npi AS .*", ""), (r"re:SELECT pg\.p AS p_g, [\s\S]*", "SELECT pg.p AS answer\nFROM pg")])
sql("h:H7-3", and_read_as_or=[("SELECT 1 - EXP(SUM(LN(1-prob))) AS", "SELECT COALESCE(1 - EXP(SUM(LN(1-prob))), 0) AS"),
                              ("p_ha * p_mi AS answer", "1 - (1 - p_ha) * (1 - p_mi) AS answer")],
    second_condition_dropped=[(r"re:,\nmi\(h\) AS \([\s\S]*?\n\),", ","), (r"re:\nmi_rows AS \([\s\S]*?\n\),", ""),
                              (r"re:,\nmi_p AS \([\s\S]*", "\nSELECT p_ha AS answer FROM ha_p")])
sql("h:H8-2 h:H8-3", negated_clause_dropped=[(r"re:,\ncm_subtree\(h\) AS \([\s\S]*?\n\)", ""), ("\n    AND mesh_heading NOT IN (SELECT h FROM cm_subtree)", ""), (r"re:,\nc AS \([\s\S]*?\n\)", ""),
    (r"re:\n       \* \(SELECT .* FROM c\)", "")],
    negation_lost=[(r"re:subtree\(h\) AS \([\s\S]*?\n\),\ncm_", "cm_"), (r"re:\nr AS \([\s\S]*?\n\),", ""),
                   (r"re:SELECT \(1 - \(SELECT .* FROM r\)\)\n       \* (?=\()", "SELECT 1 - ")])
H12 = r"re:\n  /\n  \(1 - EXP[\s\S]*? AS ans"
sql("h:H12-3 h:H12-1", condition_dropped=[(H12, " AS ans")], condition_on_all_replaced_by_one=[(H12, "\n  /\n  (1 - EXP(SUM(LN(1 - r*pA)))) AS ans")])
sql("h:H13-2", condition_dropped=[("(1 - p0.v - p0.v*p1.v)/(1 - p0.v)", "1 - p0.v - p0.v*p1.v")],
    reliability_dropped=[("te.prob * dr.prob AS q", "te.prob AS q"), ("\n  JOIN dataset_reliable dr ON te.dataset = dr.dataset", "")])
sql("h:H13-4", condition_dropped=[("(1 - p0.v - p1.v) / (1 - p0.v)", "1 - p0.v - p1.v")],
    reliability_dropped=[("t.prob * r.prob AS p", "t.prob AS p"), ("\n  JOIN dataset_reliable r ON t.dataset = r.dataset", "")])
sql("h:H14-0", condition_dropped=[(r"re:desc_bi AS \([\s\S]*?\n\),\n", ""), (r"re:\nbi AS \([\s\S]*?\n\),", ""), (r"re:\nbi_prod AS \([\s\S]*?\n\),", ""),
    ("(1 - gp_prod0.p0 - gp_prod1.p1) / (1 - bi_prod.p0)", "1 - gp_prod0.p0 - gp_prod1.p1"), ("FROM bi_prod, ", "FROM ")],
    condition_on_the_narrower_event=[(r"re:desc_bi AS \([\s\S]*?\n\),\n", ""), (r"re:\nbi AS \([\s\S]*?\n\),", ""), (r"re:\nbi_prod AS \([\s\S]*?\n\),", ""),
                                     ("(1 - bi_prod.p0)", "(1 - gp_prod0.p0)"), ("FROM bi_prod, ", "FROM ")])
H143 = [(r"re:nerve\(root, h\) AS \([\s\S]*?\n\),\n", ""), (r"re:\nn_probs AS \([\s\S]*?\n\),", ""), (r"re:\nn_agg AS \([\s\S]*?\n\),", ""), ("FROM n_agg, f_agg", "FROM f_agg")]
sql("h:H14-3", condition_dropped=H143 + [(r"re: AS p_atleast2_F,\n[\s\S]*AS answer", " AS answer")],
    condition_on_the_narrower_event=H143 + [("(1 - n_agg.p0_N) AS p_atleast1_N", "(1 - f_agg.p0_F) AS p_atleast1_F"), ("n_agg.p0_N", "f_agg.p0_F")])

# ---------------------------------------------------------------- ProvSQL
psql("o:P2a-0", organ_dropped=[("\n  JOIN dataset_organ dorg ON te.dataset = dorg.dataset", ""), (" AND dorg.organ = 'brain'", "")], disease_dropped=[(" AND te.disease = 'AD'", "")])
psql("o:P2a-2", organ_dropped=[("\nJOIN dataset_organ dgo ON te.dataset = dgo.dataset", ""), (" AND dgo.organ = 'brain'", "")], disease_dropped=[(" AND te.disease = 'AD'", "")])
psql("o:P2c-0 o:P2c-1", disease_dropped=[(" AND disease = 'AD'", "")])
psql("o:P3a-0", disease_dropped=[(" AND te.disease = 'AD'", "")])
psql("o:P3a-2 o:P3b-0", disease_dropped=[("disease = 'AD'\n    AND ", "")])
psql("o:P3b-1", disease_dropped=[(" AND s.disease = 'AD'", "")])
psql("o:P3c-0 o:P3c-1", reliability_dropped=[("\n  JOIN dataset_reliable dr ON te.dataset = dr.dataset", "")])
psql("o:P4a-2", second_condition_dropped=[("re:\n  JOIN snp_causal .*", "")],
     shared_gene_broken=[("JOIN snp_causal sc ON sc.gene = dt.gene", "JOIN drug_target dt2 ON dt2.drug = dt.drug\n  JOIN snp_causal sc ON sc.gene = dt2.gene")])
psql("f:P4a-4", second_condition_dropped=[("re:\n  JOIN snp_causal .*", "")],
     shared_gene_broken=[("JOIN snp_causal sc ON te.gene = sc.gene AND sc.disease = 'AD'", "JOIN snp_causal sc ON sc.disease = 'AD'"),
                         ("WHERE drug = 'Gabapentin Enacarbil')", "WHERE drug = 'Gabapentin Enacarbil')\n    AND sc.gene IN (SELECT gene FROM drug_target WHERE drug = 'Gabapentin Enacarbil')")])
psql("o:P4b-1", reliability_dropped=[("\n  JOIN dataset_reliable dr ON dr.dataset = te.dataset", "")])
psql("o:P4b-3", reliability_dropped=[("\n    JOIN dataset_reliable dr ON te.dataset = dr.dataset", "")])
psql("o:P4c-5", reliability_dropped=[("\n  JOIN dataset_reliable r ON r.dataset = e3.dataset", "")])
psql("f:P4c-2", reliability_dropped=[("\n  JOIN dataset_reliable r ON r.dataset = e1.dataset", "")])
psql("o:P5a-0", alternative_dropped=[(r"re:  SELECT 1 AS x FROM test_evidence te\n    JOIN dataset_organ[\s\S]*?UNION\n", ""), ("SELECT 1 AS x", "SELECT DISTINCT 1 AS x")],
     or_read_as_and=[("SELECT 1 AS x", "SELECT DISTINCT 1 AS x"), ("\n  UNION\n", "\n) s, (\n")])
psql("o:P5a-2", alternative_dropped=[(r"re:  SELECT 1 AS x FROM \(\n    SELECT DISTINCT 1\n    FROM test_evidence te\n    JOIN dataset_organ[\s\S]*?UNION\n", ""), ("prob_union", "prob")],
     or_read_as_and=[("\n  ) a\n  UNION\n  SELECT 1 AS x FROM (\n", "\n  ) a\n  CROSS JOIN (\n"), ("prob_union", "prob")])
psql("o:P5b-0", alternative_dropped=[("te.gene IN ('PSMC3','PSMC6')", "te.gene = 'PSMC3'")], or_read_as_and="""\
SELECT probability_evaluate(provenance()) AS p
FROM (
  SELECT DISTINCT 1
  FROM test_evidence te
  JOIN dataset_reliable dr ON te.dataset = dr.dataset
  WHERE te.disease = 'AD' AND te.gene = 'PSMC3'
) x, (
  SELECT DISTINCT 1
  FROM test_evidence te
  JOIN dataset_reliable dr ON te.dataset = dr.dataset
  WHERE te.disease = 'AD' AND te.gene = 'PSMC6'
) y""")
psql("f:P5b-3", alternative_dropped=[("te.gene IN ('EGFR','EPHA1')", "te.gene = 'EGFR'")], or_read_as_and="""\
SELECT probability_evaluate(provenance()) AS p
FROM (
  SELECT DISTINCT 1 AS x
  FROM test_evidence te
  JOIN dataset_reliable dr ON te.dataset = dr.dataset
  WHERE te.disease = 'AD' AND te.gene = 'EGFR'
) t, (
  SELECT DISTINCT 1 AS x
  FROM test_evidence te
  JOIN dataset_reliable dr ON te.dataset = dr.dataset
  WHERE te.disease = 'AD' AND te.gene = 'EPHA1'
) u""")
psql("f:P5c-0", alternative_dropped=[(r"re:\n    UNION\n[\s\S]*?\n  \) u", "\n  ) u"), ("SELECT 1 FROM drug_target", "SELECT DISTINCT 1 FROM drug_target")],
     organ_dropped=[(" AND dso.organ = 'blood'", "")])
psql("o:P5c-0", alternative_dropped=[(r"re:JOIN \(\n[\s\S]*?\n  \) rb", "JOIN dataset_reliable rb")], organ_dropped=[(" WHERE organ = 'blood'", "")])
psql("f:P5d-1", alternative_dropped=[(r"re:  SELECT DISTINCT 1\n  FROM test_evidence te\n[\s\S]*?UNION\n", "")],
     distinctness_dropped=[("JOIN test_evidence t2 ON t1.dataset <> t2.dataset", "CROSS JOIN test_evidence t2")])
psql("o:P5d-1", alternative_dropped=[(r"re:  SELECT 1\n  FROM test_evidence te\n[\s\S]*?UNION\n  SELECT 1", "  SELECT DISTINCT 1")],
     distinctness_dropped=[("\n    AND t1.dataset < t2.dataset", "")])
psql("o:P6a-3", condition_dropped=[(r"re:b AS \([\s\S]*?\n\),\n", ""), ("a.tok | b.tok", "a.tok"), ("FROM a, b", "FROM a")],
     organ_dropped=[("\n  JOIN dataset_organ dorg ON dorg.dataset = te.dataset", ""), (" AND dorg.organ = 'blood'", "")])
psql("f:P6a-1", condition_dropped=[("(a | b)", "(a)"), (r"re:\) x\) AS a,[\s\S]*\) y\) AS b", ") x) AS a")],
     organ_dropped=[("\n       JOIN dataset_organ org ON org.dataset = te.dataset", ""), (" AND org.organ = 'blood'", "")])
psql("o:P6b-1 o:P6b-0", negated_clause_dropped=[(r"re:\n    AND NOT EXISTS \([\s\S]*?\n    \)", "")], negation_lost="""\
SELECT probability_evaluate(provenance())
FROM (
  SELECT DISTINCT 1
  FROM test_evidence te
  JOIN drug_target dt ON dt.gene = te.gene
  WHERE dt.drug = '{x}' AND te.disease = 'AD'
) x
JOIN (
  SELECT DISTINCT 1
  FROM snp_causal sc
  JOIN drug_target dt2 ON dt2.gene = sc.gene
  WHERE dt2.drug = '{x}' AND sc.disease = 'AD'
) y ON true""")
for q, x in (("o:P6b-1", "Regorafenib"), ("o:P6b-0", "Lifitegrast")):
    PLANTED[q, "provsql"]["negation lost"] = PLANTED[q, "provsql"]["negation lost"].replace("{x}", x)
psql("f:P6c-3", condition_dropped=[("(a | b)", "(a)"), (r"re:\) x\) AS a,[\s\S]*\) y\) AS b", ") x) AS a")], joint_for_conditional="""\
SELECT probability_evaluate(provenance())
FROM (
     SELECT DISTINCT 1 FROM test_evidence te
     JOIN dataset_reliable dr ON te.dataset = dr.dataset
     WHERE te.gene='MGC57346' AND te.disease='PD'
  ) x,
  (
     SELECT DISTINCT 1 FROM test_evidence te
     JOIN dataset_organ org ON te.dataset = org.dataset
     WHERE te.gene='MGC57346' AND te.disease='PD' AND org.organ='brain'
  ) y""")
psql("o:P6c-1", condition_dropped=[("(b | a)", "(b)"), (r"re:SELECT \(SELECT provenance\(\) FROM \(.*\) x\) AS a,\n         ", "SELECT ")], joint_for_conditional="""\
SELECT probability_evaluate(provenance()) AS prob
FROM (SELECT DISTINCT 1 FROM test_evidence te JOIN dataset_organ dorg ON te.dataset = dorg.dataset WHERE te.gene='AC005082.1' AND te.disease='PD' AND dorg.organ='brain') x,
     (SELECT DISTINCT 1 FROM test_evidence te JOIN dataset_reliable dr ON te.dataset = dr.dataset WHERE te.gene='AC005082.1' AND te.disease='PD') y""")
psql("o:P7b-0", reliability_dropped=[("\n  JOIN dataset_reliable dr ON dr.dataset = te.dataset", "")])
psql("o:P7b-2 o:P7c-5", reliability_dropped=[("\n  JOIN dataset_reliable dr ON te.dataset = dr.dataset", "")])
psql("f:P7c-0", reliability_dropped=[("SELECT DISTINCT d.dataset\n  FROM dataset_reliable d\n  JOIN test_evidence t ON t.dataset = d.dataset", "SELECT DISTINCT t.dataset\n  FROM test_evidence t")])
psql("f:P4d-3", second_condition_dropped=[("re:\n  JOIN test_evidence tx .*\n  JOIN dataset_organ ox .*", "")],
     shared_gene_broken=[("JOIN test_evidence tx ON tx.gene = g.gene", "JOIN drug_target g2 ON g2.drug = g.drug\n  JOIN test_evidence tx ON tx.gene = g2.gene")])
psql("o:P4d-0", second_condition_dropped=[("re:\n  JOIN test_evidence ex .*\n  JOIN dataset_organ ox .*", "")],
     shared_gene_broken=[("JOIN test_evidence ex ON ex.gene = g.gene", "JOIN drug_target g2 ON g2.drug = g.drug\n  JOIN test_evidence ex ON ex.gene = g2.gene")])
for q, x in (("o:P4e-0", "Lifitegrast"), ("o:P4e-1", "Tirofiban Hydrochloride")):
    psql(q, second_condition_dropped=[("re:,\nad_ev AS .*\nboth_ev AS .*", ""), ("both_ev c", "pd_ev c")],
         shared_gene_broken=[("re:,\nboth_ev AS .*", ""), ("both_ev c", "pd_ev c"),
                             ("\n) x", f"\n) x, (\n  SELECT DISTINCT 1 FROM ad_ev d JOIN drug_target t ON t.gene=d.gene WHERE t.drug='{x}'\n) y")])
psql("o:P6d-0 o:P6d-1", negated_clause_dropped=[(r"re:\nad_ev AS \([\s\S]*?\n\),", ""), (r"re:,\nad_hit AS \([\s\S]*?\n\),\nev AS [\s\S]*?\n\)\n", "\n"), ("FROM ev", "FROM pd_hit")],
     negation_lost=[("SELECT 1 AS x FROM pd_hit\n  EXCEPT\n  SELECT 1 AS x FROM ad_hit", "SELECT p.x FROM pd_hit p JOIN ad_hit a ON p.x = a.x")])
psql("h:H1-4", second_condition_dropped=[("re:\nJOIN .* c ON true", "")], reliability_dropped=[(" JOIN dataset_reliable dr ON te.dataset=dr.dataset", "")])
psql("h:H1-0", second_condition_dropped=[("re:,\n .*'NUP42'.* c$", "")], reliability_dropped=[(" JOIN dataset_reliable r ON e.dataset = r.dataset", "")])
THIRD = """
    CROSS JOIN (
      SELECT gene, provenance()
      FROM (
        SELECT te.gene, provenance()
        FROM test_evidence te
        JOIN dataset_reliable dr ON te.dataset = dr.dataset
        WHERE te.disease = 'PD' AND te.gene IN ('ELOVL7', 'GRN', 'LINC00339', 'LZTS3')
        GROUP BY te.gene
      ) z
    ) c"""
psql("h:H2-5", count_off_by_one=[("\n    WHERE a.gene < b.gene", THIRD + "\n    WHERE a.gene < b.gene AND b.gene < c.gene"), ("b.gene as g2,", "b.gene as g2, c.gene as g3,"), ("pairs", "triples")],
     reliability_dropped=[("\n        JOIN dataset_reliable dr ON te.dataset = dr.dataset", "")])
psql("h:H2-0", count_off_by_one=[("JOIN dataset_reliable dr2 ON te2.dataset=dr2.dataset", "JOIN dataset_reliable dr2 ON te2.dataset=dr2.dataset\n    JOIN test_evidence te3 ON 1=1\n    JOIN dataset_reliable dr3 ON te3.dataset=dr3.dataset"),
    ("te2.disease='PSP'\n", "te2.disease='PSP' AND te3.disease='PSP'\n"),
    (r"re:\n    AND \([\s\S]*?\n    \)", """
    AND (
      (te1.gene='AP4M1' AND te2.gene='CEP57' AND te3.gene='MAPT-AS1') OR
      (te1.gene='AP4M1' AND te2.gene='CEP57' AND te3.gene='MTMR2') OR
      (te1.gene='AP4M1' AND te2.gene='MAPT-AS1' AND te3.gene='MTMR2') OR
      (te1.gene='CEP57' AND te2.gene='MAPT-AS1' AND te3.gene='MTMR2')
    )""")], reliability_dropped=[(r"re:\n    JOIN dataset_reliable dr[12] .*", "")])
psql("h:H3-0", and_read_as_or=[(") a,\n  (SELECT DISTINCT 1 AS y", "\n   UNION\n   SELECT DISTINCT 1 AS y"), (") b", ") a")],
     reliability_dropped=[("\n   JOIN dataset_reliable dr ON te.dataset = dr.dataset", "")])
psql("h:H3-1", and_read_as_or=[("\n  ) x\n),\nb AS (\n  SELECT provenance() AS tok FROM (\n", "\n    UNION\n"), ("FROM a JOIN b ON true", "FROM a")],
     reliability_dropped=[("\n    JOIN dataset_reliable dr ON te.dataset = dr.dataset", "")])
psql("h:H6-0", children_only=[("JOIN sub s ON m.parent = s.h", "WHERE m.parent = 'Overnutrition'"), ("WITH RECURSIVE", "WITH")],
     heading_only=[(r"re:WITH RECURSIVE[\s\S]*?\n\)\n", ""), ("mesh_heading IN (SELECT h FROM sub)", "mesh_heading = 'Overnutrition'")])
psql("h:H6-1", children_only=[("JOIN neoplasm_subtree ns ON mp.parent = ns.heading", "WHERE mp.parent = 'Neoplasms'"), ("WITH RECURSIVE", "WITH")],
     heading_only=[(r"re:WITH RECURSIVE[\s\S]*?\n\)\n", ""), ("\n  JOIN neoplasm_subtree ns ON i.mesh_heading = ns.heading", ""), ("WHERE i.drug = 'Calcipotriene'", "WHERE i.drug = 'Calcipotriene' AND i.mesh_heading = 'Neoplasms'")])
psql("h:H7-0", and_read_as_or=[("  JOIN gvh g ON i1.mesh_heading = g.heading\n  JOIN indication_success i2 ON i2.drug = i1.drug\n  JOIN ids d ON i2.mesh_heading = d.heading\n  WHERE i1.drug = 'Cyclosporine'",
      "  JOIN gvh g ON i1.mesh_heading = g.heading\n  WHERE i1.drug = 'Cyclosporine'\n  UNION\n  SELECT DISTINCT 1\n  FROM indication_success i2\n  JOIN ids d ON i2.mesh_heading = d.heading\n  WHERE i2.drug = 'Cyclosporine'")],
     second_condition_dropped=[(r"re:,\nids AS \([\s\S]*?\n\)", ""), ("\n  JOIN indication_success i2 ON i2.drug = i1.drug\n  JOIN ids d ON i2.mesh_heading = d.heading", "")])
psql("h:H7-3", and_read_as_or=[("SELECT 1\n  FROM (SELECT DISTINCT 1", "SELECT DISTINCT 1"), (") x\n  CROSS JOIN\n  (SELECT", "\n  UNION\n  SELECT"), (") y\n", "\n")],
     second_condition_dropped=[(r"re:,\nmi AS \([\s\S]*?\n\)", ""), (r"re:\n  CROSS JOIN\n  .*", "")])
psql("h:H8-2", negated_clause_dropped=[(r"re:,\ncns_subtree\(h\) AS \([\s\S]*?\n\)", ""), ("re:\n  EXCEPT\n.*", "")],
     negation_lost=[("\n  EXCEPT\n", "\n) t, (\n"), (r"re:\n\) t$", "\n) u")])
psql("h:H8-3", negated_clause_dropped=[(r"re:,\nsub2\(h\) AS \([\s\S]*?\n\)", ""), ("re:\n  EXCEPT\n.*", "")],
     negation_lost=[("FROM (\n", "FROM\n"), ("\n  EXCEPT\n", " t,\n"), (r"re:\n\) x$", " u")])
psql("h:H12-3", condition_dropped=[(r"re:,\nany1 AS \([\s\S]*?\n\)\n", "\n"), ("all3.tok | any1.tok", "all3.tok"), ("FROM all3, any1", "FROM all3")],
     condition_on_all_replaced_by_one=[("re:\n    UNION SELECT .*", "")])
psql("h:H12-1", condition_dropped=[("provenance() | b", "provenance()"), (r"re:,\nanyone AS \([\s\S]*?\n\) u\)", ""), (", anyone", "")],
     condition_on_all_replaced_by_one=[("re:\n    UNION\n    SELECT .*", "")])
psql("h:H13-2 h:H13-4", condition_dropped=[("(a | b)", "(a)"), (r"re:,\natleast1 AS \([\s\S]*?\n\)", ""), ("FROM atleast2, atleast1", "FROM atleast2")],
     reliability_dropped=[("\n  JOIN dataset_reliable dr ON te.dataset = dr.dataset", "")])
psql("h:H14-0 h:H14-3", condition_dropped=[(r"re:bi AS \([\s\S]*?\n\),\n", ""), ("a.tok | b.tok", "a.tok"), (r"re:\n\) a, \([\s\S]*", "\n) a")],
     condition_on_the_narrower_event=[(r"re:bi AS \([\s\S]*?\n\),\n", ""), ("SELECT h FROM bi", "SELECT h FROM gp")])

# ---------------------------------------------------------------- NeuroLang
nl("o:P2a-0 o:P2a-2", organ_dropped=[(", dataset_organ(d, 'brain')", "")], disease_dropped=[("'AD'", "_")])
nl("o:P2c-0 o:P2c-1 o:P3a-0 o:P3a-2 o:P3b-0 o:P3b-1", disease_dropped=[("'AD'", "_")])
nl("o:P3c-0 o:P3c-1", reliability_dropped=[(", dataset_reliable(d)", "")])
nl("o:P4a-2", second_condition_dropped=[(", snp_causal(s, g, 'AD')", ""), ("g, d, s;", "g, d;")],
   shared_gene_broken=[("snp_causal(s, g, 'AD')", "drug_target('Amantadine Hydrochloride', h), snp_causal(s, h, 'AD')"), ("g, d, s;", "g, d, h, s;")])
nl("f:P4a-4", second_condition_dropped=[("has_causal(g) :- snp_causal(_, g, 'AD')\n", ""), (", has_causal(g)", ""), ("both(g)", "hit(g)")],
   shared_gene_broken=[("both(g) :- target_gene(g), has_evidence(g), has_causal(g)\n", ""), ("exists(g; both(g))", "exists(g; target_gene(g), has_evidence(g)), exists(h; target_gene(h), has_causal(h))")])
nl("o:P4b-1 o:P4b-3 o:P4c-5 f:P4c-2", reliability_dropped=[("dataset_reliable(d), ", "")])
nl("o:P5a-0", alternative_dropped=[("(dataset_organ(d, 'brain') | dataset_reliable(d))", "dataset_reliable(d)")],
   or_read_as_and=[("exists(d; test_evidence(d, 'LIMK2', 'AD'), (dataset_organ(d, 'brain') | dataset_reliable(d)))",
                    "exists(d; test_evidence(d, 'LIMK2', 'AD'), dataset_organ(d, 'brain')), exists(e; test_evidence(e, 'LIMK2', 'AD'), dataset_reliable(e))")])
nl("o:P5a-2", alternative_dropped=[("re:brain_ev.*\n", ""), ("(exists(d; brain_ev(d)) | exists(d2; reliable_ev(d2)))", "exists(d; reliable_ev(d))")],
   or_read_as_and=[("(exists(d; brain_ev(d)) | exists(d2; reliable_ev(d2)))", "exists(d; brain_ev(d)), exists(d2; reliable_ev(d2))")])
nl("o:P5b-0", alternative_dropped=[("(test_evidence(d, 'PSMC3', 'AD') | test_evidence(d, 'PSMC6', 'AD'))", "test_evidence(d, 'PSMC3', 'AD')")],
   or_read_as_and=[("exists(d; dataset_reliable(d), (test_evidence(d, 'PSMC3', 'AD') | test_evidence(d, 'PSMC6', 'AD')))",
                    "exists(d; dataset_reliable(d), test_evidence(d, 'PSMC3', 'AD')), exists(e; dataset_reliable(e), test_evidence(e, 'PSMC6', 'AD'))")])
nl("f:P5b-3", alternative_dropped=[("(ev('EGFR') | ev('EPHA1'))", "ev('EGFR')")], or_read_as_and=[("(ev('EGFR') | ev('EPHA1'))", "ev('EGFR'), ev('EPHA1')")])
nl("f:P5c-0 o:P5c-0", alternative_dropped=[("re:(?m)^blood_ad.*\n", ""), ("(reliable_ad(g) | blood_ad(g))", "reliable_ad(g)")],
   organ_dropped=[(", dataset_organ(d, 'blood')", ""), ("blood_ad", "any_ad")])
nl("f:P5d-1 o:P5d-1", alternative_dropped=[("re:brain_ev.*\n", ""), (r"re:\(exists\(d; brain_ev\(d\)\) \| (.*)\)\] = p", "@")], distinctness_dropped=[])
for q, two in (("f:P5d-1", "exists(d1, d2; (d1 != d2), ev(d1), ev(d2))"), ("o:P5d-1", "exists(d1, d2; ev(d1), ev(d2), (d1 != d2))")):
    PLANTED[q, "neurolang"].update({"alternative dropped": [("re:brain_ev.*\n", ""), (f"(exists(d; brain_ev(d)) | {two})", two)],
                                    "distinctness dropped": [(two, "exists(d1, d2; ev(d1), ev(d2))")]})
nl("o:P6a-3", condition_dropped=[(r"re: // .* \]", " ]")], organ_dropped=[(", dataset_organ(d2, 'blood')", "")])
nl("f:P6a-1", condition_dropped=[(r"re: // .*\]", "]")], organ_dropped=[(", dataset_organ(d, 'blood')", "")])
nl("o:P6b-1", negated_clause_dropped=[("re:has_causal.*\n", ""), (", ~exists(g2; target(g2), has_causal(g2))", "")], negation_lost=[("~exists", "exists")])
nl("o:P6b-0", negated_clause_dropped=[("re:, ~exists.*\\]", "]")], negation_lost=[("~exists", "exists")])
nl("f:P6c-3", condition_dropped=[("re:brain_ev.*\n", ""), (" // exists(d1; brain_ev(d1))", "")], joint_for_conditional=[(" // ", ", ")])
nl("o:P6c-1", condition_dropped=[(r"re: // .*\]", "]")], joint_for_conditional=[(" // ", ", ")])
nl("o:P7b-0 o:P7b-2", reliability_dropped=[("re:, dataset_reliable\\(\\w+\\)", "")])
nl("o:P7c-5 f:P7c-0", reliability_dropped=[("dataset_reliable(d), ", "")])
nl("f:P4d-3", second_condition_dropped=[(", test_evidence(d2, g, 'AD'), dataset_organ(d2, 'blood')", ""), ("gene_has_both", "gene_has")],
   shared_gene_broken="""\
in_brain(g) :- drug_target('Ixazomib', g), test_evidence(d1, g, 'AD'), dataset_organ(d1, 'brain').
in_blood(g) :- drug_target('Ixazomib', g), test_evidence(d2, g, 'AD'), dataset_organ(d2, 'blood').
ans(p) :- PROB[exists(g; in_brain(g)), exists(h; in_blood(h))] = p.""")
nl("o:P4d-0", second_condition_dropped=[(" dataset_organ(d2, 'blood'),", ""), (", test_evidence(d2, gene, 'AD')", ""), ("gene, d1, d2;", "gene, d1;")],
   shared_gene_broken=[("test_evidence(d2, gene, 'AD')", "drug_target('Ixazomib Citrate', other), test_evidence(d2, other, 'AD')"), ("gene, d1, d2;", "gene, other, d1, d2;")])
for q, x in (("o:P4e-0", "Lifitegrast"), ("o:P4e-1", "Tirofiban Hydrochloride")):
    nl(q, second_condition_dropped=[(", test_evidence(d2, g, 'AD')", ""), ("g, d1, d2;", "g, d1;")],
       shared_gene_broken=[("test_evidence(d2, g, 'AD')", f"drug_target('{x}', h), test_evidence(d2, h, 'AD')"), ("g, d1, d2;", "g, h, d1, d2;")])
nl("o:P6d-0", negated_clause_dropped=[("re:ad_hit.*\n", ""), (", ~(exists(g2; ad_hit(g2)))", "")], negation_lost=[("~(exists(g2; ad_hit(g2)))", "exists(g2; ad_hit(g2))")])
nl("o:P6d-1", negated_clause_dropped=[("re:ad_target.*\n", ""), (", ~exists(g2; ad_target(g2))", "")], negation_lost=[("~exists", "exists")])
nl("h:H1-4", second_condition_dropped=[(", exists(d3; test_evidence(d3, 'TMEM163', 'PD'), dataset_reliable(d3))", "")], reliability_dropped=[(r"re:, dataset_reliable\(d\d\)", "")])
nl("h:H1-0", second_condition_dropped=[(", gene_evidence('NUP42')", "")], reliability_dropped=[(", dataset_reliable(d)", "")])
for q, dis, genes in (("h:H2-5", "PD", ("ELOVL7", "GRN", "LINC00339", "LZTS3")), ("h:H2-0", "PSP", ("AP4M1", "CEP57", "MAPT-AS1", "MTMR2"))):
    ev = {g: f"exists(d{i}; test_evidence(d{i}, '{g}', '{dis}'), dataset_reliable(d{i}))" for i, g in enumerate(genes, 1)}
    triples = [[g for g in genes if g != out] for out in reversed(genes)]
    nl(q, count_off_by_one="ans(p) :- PROB[(\n  " + " |\n  ".join("(" + ", ".join(ev[g] for g in t) + ")" for t in triples) + "\n)] = p.",
       reliability_dropped=[(r"re:, dataset_reliable\(d\d\)", "")])
nl("h:H3-0", and_read_as_or=[("drug_evidence('Amantadine Hydrochloride'), drug_evidence('Lapatinib Ditosylate')", "(drug_evidence('Amantadine Hydrochloride') | drug_evidence('Lapatinib Ditosylate'))")],
   reliability_dropped=[(", dataset_reliable(ds)", "")])
nl("h:H3-1", and_read_as_or=[("exists(g; afatinib_ad(g)), exists(g2; laro_ad(g2))", "(exists(g; afatinib_ad(g)) | exists(g2; laro_ad(g2)))")], reliability_dropped=[(", dataset_reliable(d)", "")])
nl("h:H6-0", children_only=[("below(c, p) :- rdfs:subClassOf(c, mid), below(mid, p).\n", ""), ("below(c, p) :- rdfs:subClassOf(c, p), below(p, p).", "below(c, p) :- rdfs:subClassOf(c, p).")],
   heading_only=[("re:below\\(c, p\\) :- .*\n", "")])
nl("h:H6-1", children_only=[("below(c) :- rdfs:subClassOf(c, d), below(d).\n", "")],
   heading_only=[("re:below\\(c\\) :- .*\n", ""), ("heading(c) :- below(c).\n", "")])
A, B = "<http://probquery.example/mesh/Graft%20vs%20Host%20Disease>", "<http://probquery.example/mesh/Immunologic%20Deficiency%20Syndromes>"
nl("h:H7-0", and_read_as_or=[(r"re:ans\(p\).*", f"ans(p) :- PROB[(exists(h1; under({A}, h1), rdfs:label(h1, l1), indication_success('Cyclosporine', l1)) | exists(h2; under({B}, h2), rdfs:label(h2, l2), indication_success('Cyclosporine', l2)))] = p.")],
   second_condition_dropped=[(r"re:ans\(p\).*", f"ans(p) :- PROB[exists(h1; under({A}, h1), rdfs:label(h1, l1), indication_success('Cyclosporine', l1))] = p.")])
nl("h:H7-3", and_read_as_or=[(r"re:ans\(p\).*", "ans(p) :- PROB[(exists(i1; ha_under(i1), indication_success('Hydrocortisone', i1)) | exists(i2; mi_under(i2), indication_success('Hydrocortisone', i2)))] = p.")],
   second_condition_dropped=[("re:mi_under\\(i\\).*\n", ""), (r"re:ans\(p\).*", "ans(p) :- PROB[exists(i1; ha_under(i1), indication_success('Hydrocortisone', i1))] = p.")])
nl("h:H8-2", negated_clause_dropped=[("re:cns_success\\(h\\) .*\n", ""), (", ~exists(h2; cns_success(h2))", "")], negation_lost=[("~exists", "exists")])
nl("h:H8-3", negated_clause_dropped=[("re:under_oni\\(h\\) .*\n", ""), ("re:oni_label\\(l\\) .*\n", ""), (r"re:, ~exists.*\)\)", "")], negation_lost=[("~exists", "exists")])
nl("h:H12-3", condition_dropped=[(r"re: // .*\]", "]")], condition_on_all_replaced_by_one=[(r"re: // .*\]", " // ev('ARHGAP27')]")])
nl("h:H12-1", condition_dropped=[("re:at_least_one\\(\\) .*\n", ""), (" // at_least_one()", "")], condition_on_all_replaced_by_one=[("re:at_least_one\\(\\) .*\n", ""), ("at_least_one()", "has_evidence('ACBD4')")])
nl("h:H13-2 h:H13-4", condition_dropped=[(r"re:atleast1\(p1\)[\s\S]*", "ans(p) :- PROB[COUNT(d) >= 2 // reliable_evidence(d)] = p.")], reliability_dropped=[(", dataset_reliable(d)", ""), ("reliable_evidence", "evidence")])
nl("h:H14-0 h:H14-3", condition_dropped=[("re:bi_success\\(l\\) :-.*\n", ""), (r"re:two\(p2\)[\s\S]*", "ans(p) :- PROB[COUNT(l) >= 2 // gp_success(l)] = p.")],
   condition_on_the_narrower_event=[("re:bi_success\\(l\\) :-.*\n", ""), ("bi_success(l)", "gp_success(l)")])
