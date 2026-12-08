# Author report (Amendment 18, A1)

Files: `questions_hard.py`, `gold_hard.py`, `check.py` (per-template check), in `/private/tmp/a18_author/`.
This is a continuation of a partial draft by an earlier author (who left no report).

## What changed from the draft
* H1, H2, H5, H10, H11, H12, H19 were drug-target templates with 0 to 14 acceptable instances: almost no drug
  has all (or several) targets with evidence for a disease (AD: 1 drug with 2+ targets all evidenced; other diseases: 0).
  They are now built on **sets of genes** drawn from one QTL dataset's evidence for a disease (genes then share
  dataset-reliability rows). Drug-based versions remain in H3, H17 (targets).
* `candidates` now returns only acceptable instances (2 to 80 lineage rows, answer in [0.02, 0.98] by `exact_bdd`), at most 300, sampled with a fixed seed.
* Ungrammatical wording fixed ("at least two ... each has" -> "at least two of the four genes ... have").
* Salt duplicates of a drug (same target set) are collapsed in the target pools; the junk gene symbol `novel_or_none` is excluded.
* Pools restrict genes to <= 6 to 12 datasets: genes with 30+ datasets make the BDD blow up (the interleaved shared reliability rows), not needed for the benchmark.
* Lever tags corrected to what the instances really have (lever 2 only where >= 15 instances have 25+ rows).

## Templates (lever, sentence; acceptable instances; instances with lineage >= 25; enum check)
Acceptable counts of 300 are the cap of `candidates`, not the pool size. Every template had `exact_bdd` == `exact_enum` (1e-9) on 20 instances (fewer where fewer than 20 had lineage <= 20: H11 6 at that moment, H19 15, H3 20 etc.; see below).

| T | levers | acceptable | lin>=25 | diseases |
|---|---|---|---|---|
| H1 each of 3 genes has reliable evidence | 1,2 | 300 | 201 | all six |
| H2 at least 2 of 4 genes | 1,2 | 300 | 194 | all six |
| H3 both drugs target a gene with reliable evidence | 1 | 47 | 3 | AD (46), LBD |
| H4 at least 3 of a gene's variants causal | 2 | 300 | 52 | AD, PD |
| H5 at least 3 of 6 genes | 1,2 | 300 | 219 | all six |
| H6 drug succeeds somewhere under a heading (parents only) | 3 | 300 | 0 | n/a (headings) |
| H7 succeeds under A and under B (sibling headings) | 3 | 300 | 0 | n/a |
| H8 succeeds under H, none under child C | 3,4 | 300 | 7 | n/a |
| H9 gene: >=2 brain datasets, no blood dataset | 4 | 137 | 0 | AD, PD, ALS, LBD, PSP |
| H10 two genes: reliable brain evidence each, no reliable blood evidence (free wording) | 1,4,7 | 300 | 45 | all six |
| H11 one of two genes: >=2 reliable datasets, no reliable blood | 1,4 | 300 | 82 | all six |
| H12 all 3 genes given at least one | 1,2,5 | 300 | 188 | five |
| H13 >=2 reliable datasets given >=1, one gene | 1,5 | 300 | 11 | all six |
| H14 >=2 under child given >=1 under parent heading | 3,5 | 300 | 23 | n/a |
| H15 evidence for D1 given evidence for D2, one gene (free wording) | 1,5,7 | 300 | 9 | all six |
| H16 drug x succeeds for strictly more indications than y under H | 3,6 | 300 | 2 | n/a |
| H17 strictly more evidenced targets for x than y | 1,6 | 95 | 3 | AD (91), LBD, PD |
| H18 strictly more reliable brain datasets for D1 than D2 (free wording) | 1,6,7 | 188 | 0 | five |
| H19 one of 3 genes with causal variant and reliable evidence (free wording) | 1,7 | 292 | 255 | AD, PD |
| H20 one reliable dataset supports two genes (free wording) | 1,7 | 300 | 4 | five |

Per lever (>= 3 required): 1: H1-H3,H5,H10-H13,H15,H17-H20; 2 (25+ rows, >= 15 instances): H1,H2,H4,H5,H12 (also H10, H11, H19 mostly);
3: H6,H7,H8,H14,H16; 4: H8,H9,H10,H11; 5: H12,H13,H14,H15; 6: H16,H17,H18; 7: H10,H15,H18,H19,H20.
Note: H16 and H17/H18 have few large lineages; their lever list does not include 2.
Note: the lever-5 conditionals of H13/H15 and H12 overlap their rows by construction (same genes, shared reliability rows).
Per-instance diversity: H3 and H17 are dominated by AD because only AD has drug targets with evidence (data limit).
H3 has 47 and H17 95 acceptable (>= 15). All counts are in `check_H*.out` (H1,H2,H4..H10,H12-H14 are in `check.out`).

## Two example questions per template (see `check.out` / `check_H*.out` for the exact ones with answers)
* H1: "What is the probability that each of the genes CORO1A, TPCN1 and ZNF155 has evidence for Alzheimer's disease in a reliable QTL dataset (not necessarily the same dataset for every gene)?"
* H2: "... at least two of the four genes CORO1A, NKAPL, TPCN1 and ZNF155 have evidence for Alzheimer's disease in a reliable QTL dataset ...?"
* H3: "... both the drug Binimetinib and the drug Brigatinib target at least one gene that has evidence for Alzheimer's disease in a reliable QTL dataset?"
* H4: "... among the GWAS variants whose nearest gene is ABCA1, at least three are causal SNPs of ABCA1 for Alzheimer's disease?"
* H5: "... at least three of the six genes DGKD, FNBP4, JAZF1, RFWD3, RP11-1105G2.3 and USP6 have evidence for Alzheimer's disease ...?"
* H6: "... the drug Cyclosporine succeeds for at least one indication that is '22q11 Deletion Syndrome' itself or any heading below it in the MeSH disease hierarchy, at any depth ...?"
* H7: "... the drug Everolimus succeeds for at least one indication under 'Ciliopathies' ... and for at least one under 'Ectodermal Dysplasia' ...?"
* H8: "... succeeds for at least one indication under '22q11 Deletion Syndrome' but for no indication under 'DiGeorge Syndrome', where ... is a child heading of ...?"
* H9: "... gene ABCA1 has evidence for Alzheimer's disease in at least two QTL datasets of brain tissue and in no QTL dataset of blood tissue?"
* H10: "Think of the genes TPCN1 and ZNF155 and the disease Alzheimer's disease. How likely is it that each of the two genes is backed ... by some reliable QTL dataset of brain tissue, while neither is backed ... by any reliable QTL dataset of blood tissue?"
* H11: "... at least one of the genes TPCN1 and ZNF155 has evidence for Alzheimer's disease in at least two reliable QTL datasets and in no reliable QTL dataset of blood tissue?"
* H12: "Given that at least one of the genes CORO1A, TPCN1 and ZNF155 has evidence for ... in a reliable QTL dataset, what is the probability that all three do ...?"
* H13: "Given that gene ABCA1 has evidence for Alzheimer's disease in at least one reliable QTL dataset, ... in at least two reliable QTL datasets?"
* H14: "Given that the drug Cyclosporine succeeds for at least one indication under '22q11 Deletion Syndrome', ... at least two under 'DiGeorge Syndrome', a child heading of ...?"
* H15: "Given that gene AC002310.12 is backed for Parkinson's disease by some reliable QTL dataset, how likely is it that it is also backed for Alzheimer's disease by some reliable QTL dataset ...?"
* H16: "... the drug Celecoxib succeeds for strictly more indications than the drug Mifepristone among the indications under 'Abdominal Neoplasms' (... each heading counts once)?"
* H17: "... strictly more of the genes targeted by the drug Entrectinib than of the genes targeted by the drug Lapatinib Ditosylate have evidence for Alzheimer's disease in a reliable QTL dataset? (A gene targeted by both counts for both.)"
* H18: "How likely is it that gene GRN shows evidence for Alzheimer's disease in strictly more reliable brain-tissue QTL datasets than it shows evidence for frontotemporal dementia?"
* H19: "How likely is it that at least one of the genes FAM171A2, TNKS and ZKSCAN4 satisfies both ...: some GWAS variant that has the gene as its nearest gene is a causal SNP of the gene for Alzheimer's disease, and the gene has evidence ... in a reliable QTL dataset?"
* H20: "How likely is it that some single reliable QTL dataset provides evidence for Alzheimer's disease for gene AARS and for gene SCIMP alike?"

## Interpretation choices the gold makes (each is stated in the question where needed)
* "Evidence in a reliable dataset" = evidence row and the dataset's reliability row, for the same dataset (one event per dataset, any over datasets).
* "Strictly more" counts headings (indication rows) under a heading, each once; the heading itself is included; subtree reached by the child links of `mesh_parent` (polyhierarchy: a heading is below each of its parents). Closure not used.
* H17: a gene targeted by both drugs counts for both. H16 compares counts via `more(a, b)` = OR_k (>=k of a and not >=k of b).
* H9 uses plain evidence (no reliability); H10/H11 use reliable datasets (stated).

## Known gaps / not done
* H6, H7, H16 have small lineages (2 to 21 rows, mostly under 10): recursion is exercised but not large lineage.
* H3, H17 are almost all AD (data limit); not enough drugs with evidenced targets for other diseases.
* After the last wording edits (H19 wording, lever sentences) only H19 and H18 were re-run; no gold code changed after the runs listed above (H11 and H19 gold were changed first and then run).
* Instances are capped at 300 per template (sampled), so "acceptable" counts of 300 are lower bounds.
* The first, uncapped full `check.py` run had stalled on H15 (BDD blow-up on genes with many datasets); the pools were then restricted and templates re-run separately.

## Files opened or listed (the earlier author's own list is not available to me)
Brief (outside the folder, only this file): `Read /Users/bot/Neurolang-neurosymbolic-probe/tools/biomedsql_benchmark/probquery/amend18/author_prompt.md`.

Inside `/private/tmp/a18_author/`:
* `ls -la . data` (listing of the folder and of `data/`; this showed the file names of the parquet files and `mesh_ontology.ttl`, which I did not open). `data` is a symlink to `/Users/bot/Neurolang-neurosymbolic-probe/tools/biomedsql_benchmark/probquery/data`, a directory outside the folder; I read only these files through it, via pandas in the scripts: `test_evidence`, `dataset_reliable`, `indication_success`, `snp_causal`, `drug_target`, `drug_approved`, `dataset_organ`, `mesh_parent` (`gold.py`/`gold_hard.py` code). I did not open `mesh_ancestor.parquet` or `mesh_ontology.ttl` (the draft's `explore.py` reads `mesh_ancestor`; I did not run it).
* `wc -l *.py *.txt *.out` (line counts only).
* `cat schema.txt mesh_description.txt`; `cat gold.py hard_algebra.py style_examples.txt schema_mesh_E.txt`.
* `cat questions_hard.py gold_hard.py check.py explore.py explore2.py` and `cat check.out` (earlier author's draft, outputs).
* Scripts I wrote and ran (all inside the folder): `explore3.py`, `check.py` (rewritten), `t4.py`, `t5.py`; temporary `t1.py`, `t1b.py`, `t2.py`, `t3.py` (deleted). Outputs `check.out`, `check_H*.out`.
* `python3` heredocs editing `questions_hard.py`, `gold_hard.py`, `check.py`; `sed -i` attempts (failed on macOS); `pkill`, `ps` (process list, including check processes), `pgrep`.
* No other path was read, listed or searched; no network or language-model call.
* Also read: the harness's own background-task output files under `/private/tmp/claude-504/.../tasks/` (`cat`), which only held the output of my own commands (empty or "killed" lines).
* Caveat: `check.out` was produced by the run that was killed at H15; its H11 line (6 instances) is the old drug-based H11, superseded by `check_H11.out` (300).
