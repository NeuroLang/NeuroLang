"""Right programs for the template and language pairs in which no stored program is faithful. Written by the authors of
the experiment, and marked "repaired" in every item. Run to write repaired.json; label.py tests them like the others.
"""
import json
from pathlib import Path

NEEDED = {
    # the agent's program kept the distinct (dataset, probability) pairs, which merges two genes of equal probability
    "P4b|sql": ("o:P4b-1", """\
WITH ev AS (
  SELECT DISTINCT te.dataset, te.gene, te.prob
  FROM test_evidence te
  JOIN drug_target dt ON dt.gene = te.gene
  WHERE te.disease='PD' AND dt.drug='Metformin Hydrochloride'
),
per_ds AS (
  SELECT dr.dataset,
         dr.prob * (1 - COALESCE(EXP(SUM(LN(1 - ev.prob))), 1)) AS p
  FROM dataset_reliable dr
  LEFT JOIN ev ON ev.dataset = dr.dataset
  GROUP BY dr.dataset, dr.prob
)
SELECT 1 - EXP(SUM(LN(1 - p))) AS answer
FROM per_ds"""),
    # the agent's SQL divided a sum of products by one probability; this keeps its two parts and corrects both
    "P6a|sql": ("f:P6a-2", """\
WITH targets AS (
  SELECT gene FROM drug_target WHERE drug = 'Carfilzomib'
),
ds AS (
  SELECT r.dataset, r.prob AS r, o.organ,
    COALESCE((SELECT EXP(SUM(LN(1 - te.prob))) FROM test_evidence te
              WHERE te.dataset = r.dataset AND te.disease = 'AD' AND te.gene IN (SELECT gene FROM targets)), 1) AS none_target,
    COALESCE((SELECT EXP(SUM(LN(1 - te.prob))) FROM test_evidence te
              WHERE te.dataset = r.dataset AND te.disease = 'AD' AND te.gene IN (SELECT gene FROM targets)
                AND te.gene <> 'PSMB9'), 1) AS none_other,
    COALESCE((SELECT te.prob FROM test_evidence te
              WHERE te.dataset = r.dataset AND te.disease = 'AD' AND te.gene = 'PSMB9'), 0) AS e0
  FROM dataset_reliable r
  JOIN dataset_organ o ON o.dataset = r.dataset
),
terms AS (
  SELECT EXP(SUM(LN(1 - r * (1 - none_target)))) AS not_a,
         EXP(SUM(CASE WHEN organ = 'blood' THEN LN(1 - e0) ELSE 0 END)) AS not_b,
         EXP(SUM(CASE WHEN organ = 'blood' THEN LN(1 - e0) + LN(1 - r * (1 - none_other))
                      ELSE LN(1 - r * (1 - none_target)) END)) AS not_a_not_b
  FROM ds
)
SELECT (1 - not_a - not_b + not_a_not_b) / (1 - not_b) AS p
FROM terms"""),
    # the agent multiplied the probabilities of the two drugs, which share datasets
    "H3|sql": ("h:H3-0", """\
WITH per_ds AS (
  SELECT r.dataset, r.prob AS r,
    COALESCE((SELECT EXP(SUM(LN(1 - te.prob))) FROM test_evidence te
              WHERE te.dataset = r.dataset AND te.disease = 'AD'
                AND te.gene IN (SELECT gene FROM drug_target WHERE drug = 'Amantadine Hydrochloride')), 1) AS none_x,
    COALESCE((SELECT EXP(SUM(LN(1 - te.prob))) FROM test_evidence te
              WHERE te.dataset = r.dataset AND te.disease = 'AD'
                AND te.gene IN (SELECT gene FROM drug_target WHERE drug = 'Lapatinib Ditosylate')), 1) AS none_y,
    COALESCE((SELECT EXP(SUM(LN(1 - te.prob))) FROM test_evidence te
              WHERE te.dataset = r.dataset AND te.disease = 'AD'
                AND te.gene IN (SELECT gene FROM drug_target
                                WHERE drug IN ('Amantadine Hydrochloride', 'Lapatinib Ditosylate'))), 1) AS none_xy
  FROM dataset_reliable r
)
SELECT 1 - EXP(SUM(LN(1 - r * (1 - none_x))))
         - EXP(SUM(LN(1 - r * (1 - none_y))))
         + EXP(SUM(LN(1 - r * (1 - none_xy)))) AS answer
FROM per_ds"""),
    # the agent multiplied the two parts, which share the headings of the child
    "H8|sql": ("h:H8-0", """\
WITH RECURSIVE subtree(h) AS (
  SELECT 'Respiratory Tract Diseases' AS h
  UNION
  SELECT mp.child FROM mesh_parent mp JOIN subtree s ON mp.parent = s.h
),
cm_subtree(h) AS (
  SELECT 'Ciliary Motility Disorders' AS h
  UNION
  SELECT mp.child FROM mesh_parent mp JOIN cm_subtree s ON mp.parent = s.h
),
r AS (
  SELECT prob FROM indication_success
  WHERE drug = 'Albuterol' AND mesh_heading IN (SELECT h FROM subtree)
    AND mesh_heading NOT IN (SELECT h FROM cm_subtree)
),
c AS (
  SELECT prob FROM indication_success
  WHERE drug = 'Albuterol' AND mesh_heading IN (SELECT h FROM cm_subtree)
)
SELECT (1 - (SELECT COALESCE(EXP(SUM(LN(1 - prob))), 1) FROM r))
       * (SELECT COALESCE(EXP(SUM(LN(1 - prob))), 1) FROM c) AS answer"""),
    # the stored programs read one level per join, or a rule that never answered; these follow the ones of H7 and H13
    "H14|provsql": ("h:H14-0", """\
WITH RECURSIVE bi AS (
  SELECT 'Bacterial Infections' AS h
  UNION
  SELECT mp.child FROM mesh_parent mp JOIN bi ON mp.parent = bi.h
),
gp AS (
  SELECT 'Gram-Positive Bacterial Infections' AS h
  UNION
  SELECT mp.child FROM mesh_parent mp JOIN gp ON mp.parent = gp.h
)
SELECT probability_evaluate(a.tok | b.tok) AS p
FROM (
  SELECT provenance() AS tok
  FROM indication_success i
  JOIN indication_success j ON i.drug = j.drug AND i.mesh_heading < j.mesh_heading
  WHERE i.drug = 'Doxycycline'
    AND i.mesh_heading IN (SELECT h FROM gp) AND j.mesh_heading IN (SELECT h FROM gp)
  GROUP BY i.drug
) a, (
  SELECT provenance() AS tok
  FROM indication_success
  WHERE drug = 'Doxycycline' AND mesh_heading IN (SELECT h FROM bi)
  GROUP BY drug
) b"""),
    # the agent's programs typed the probabilities it had read, or joined one level of the hierarchy per copy of the table
    "H14|sql": ("h:H14-0", """\
WITH RECURSIVE bi(h) AS (
  SELECT 'Bacterial Infections'
  UNION
  SELECT mp.child FROM mesh_parent mp JOIN bi ON mp.parent = bi.h
),
gp(h) AS (
  SELECT 'Gram-Positive Bacterial Infections'
  UNION
  SELECT mp.child FROM mesh_parent mp JOIN gp ON mp.parent = gp.h
),
a AS (
  SELECT mesh_heading, prob FROM indication_success
  WHERE drug = 'Doxycycline' AND mesh_heading IN (SELECT h FROM gp)
),
none_of_a AS (SELECT COALESCE(product(1 - prob), 1) AS p FROM a),
one_of_a AS (
  SELECT COALESCE(SUM(x.prob * (SELECT COALESCE(product(1 - y.prob), 1) FROM a y
                                WHERE y.mesh_heading <> x.mesh_heading)), 0) AS p
  FROM a x
),
some_of_b AS (
  SELECT 1 - product(1 - prob) AS p FROM indication_success
  WHERE drug = 'Doxycycline' AND mesh_heading IN (SELECT h FROM bi)
)
SELECT (1 - none_of_a.p - one_of_a.p) / some_of_b.p AS answer
FROM none_of_a, one_of_a, some_of_b"""),
    "H14|neurolang": ("h:H14-0", """\
under(c, c) :- rdfs:label(c, _).
under(c, h) :- rdfs:subClassOf(c, p), under(p, h).
bi_success(l) :- under(c, <http://probquery.example/mesh/Bacterial%20Infections>), rdfs:label(c, l), indication_success('Doxycycline', l).
gp_success(l) :- under(c, <http://probquery.example/mesh/Gram-Positive%20Bacterial%20Infections>), rdfs:label(c, l), indication_success('Doxycycline', l).
two(p2) :- PROB[COUNT(l) >= 2 // gp_success(l)] = p2.
one(p1) :- PROB[COUNT(l) >= 1 // bi_success(l)] = p1.
ans(p) :- two(p2), one(p1), (p == (p2 / p1))."""),
}

if __name__ == "__main__":
    out = {k: {"question": q, "source": "repaired", "text": t} for k, (q, t) in NEEDED.items()}
    json.dump(out, open(Path(__file__).resolve().parent / "repaired.json", "w"), indent=1)
