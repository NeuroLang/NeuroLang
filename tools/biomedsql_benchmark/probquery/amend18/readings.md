# Reader 1: the 60 dev questions as first worded

# Readings of dev questions

Shorthand. EV(g,D) = exists dataset d with test_evidence(d,g,D) row holding AND dataset_reliable(d) row holding. Rows are independent; a dataset's reliability row is shared by all genes/diseases using that dataset, so events for different genes are positively correlated through shared datasets. A missing row never holds. UNDER(X) = X itself plus all descendants via mesh_parent (closure, multiple parents allowed). SUCC(drug,h) = indication_success row holds.

H1-6: P(EV(ACBD4,PSP) and EV(COX20,PSP) and EV(NSF,PSP)). Each gene may use a different dataset; reliability shared if same dataset.
AMBIGUITY: none

H1-7: Same shape: all three of MS4A6A, SLC24A4, SLC8B1 have EV for AD.
AMBIGUITY: none

H1-8: Same shape: all three of FAM215B, GEMIN7, MICB have EV for AD.
AMBIGUITY: none

H2-6: P(at least 2 of the 4 genes ACOX2, DDRGK1, NDUFAF2, ZNF668 satisfy EV(.,PD)). Count genes, not datasets.
AMBIGUITY: none

H2-7: At least 2 of 4 genes DENND6B, GOLGA6L10, SLC9A8, ZNF184 satisfy EV(.,ALS).
AMBIGUITY: none

H2-8: At least 2 of 4 genes ICA1L, NDUFS2, RP11-347C12.2, SIRPA satisfy EV(.,AD).
AMBIGUITY: none

H3-6: P(A and B) where A = Amantadine Hydrochloride has at least one drug_target gene g (certain) with EV(g,AD); B = same for Larotrectinib Sulfate. A and B may use the same gene (shared targets) or different ones; the events are correlated if targets/datasets overlap. A drug with no drug_target rows makes its part false.
AMBIGUITY: none

H3-7: Same as H3-6 with Entrectinib and Larotrectinib Sulfate (likely share NTRK genes, so strongly correlated).
AMBIGUITY: none

H3-8: Same as H3-6 with Amantadine Hydrochloride and Binimetinib.
AMBIGUITY: none

H4-6: Take pd_gwas variants with nearestGene = KANSL1-AS1. Event: at least 3 of them have a holding snp_causal(snp, KANSL1-AS1, PD) row. Variants without a snp_causal row never count.
AMBIGUITY: none (data caveat only: nearestGene can be a ';'-list; a careful reader uses the snp_causal gene = KANSL1-AS1 rows joined to variants whose nearest gene is that gene).

H4-7: Same with ad_gwas, GGA2, disease AD, at least 3.
AMBIGUITY: none

H4-8: Same with ad_gwas, RASGEF1C, disease AD, at least 3.
AMBIGUITY: none

H5-6: At least 3 of the 6 genes satisfy EV(.,PSP). Count genes.
AMBIGUITY: none

H5-7: At least 3 of the 6 genes satisfy EV(.,FTD).
AMBIGUITY: none

H5-8: At least 3 of the 6 genes satisfy EV(.,FTD).
AMBIGUITY: none

H6-6: P(exists h in UNDER('Urogenital Neoplasms') with SUCC(Tranexamic Acid,h)). Union of independent rows.
AMBIGUITY: none

H6-7: Same with Triamcinolone Acetonide and 'Lichen Planus'.
AMBIGUITY: none

H6-8: Same with Niraparib and 'Adnexal Diseases'.
AMBIGUITY: none

H7-6: P(exists h1 in UNDER(Cystic Fibrosis) with SUCC(Simvastatin,h1) AND exists h2 in UNDER(Pancreatitis) with SUCC(Simvastatin,h2)). If a heading lies under both, one row can serve both conjuncts (the two "at least one" clauses are independent existentials, not required to be different headings).
AMBIGUITY: none (overlap handled as above; a reader demanding two distinct headings would be departing from the wording).

H7-7: Same with Trametinib, 'Neoplasms, Connective and Soft Tissue' and 'Odontogenic Tumors'.
AMBIGUITY: none

H7-8: Same with Doxycycline, 'Fibrosis' and 'Postoperative Complications'.
AMBIGUITY: none

H8-6: P(exists success under UNDER(Respiratory Tract Infections) for Ticagrelor AND no success for any heading in UNDER(Influenza, Human)). Since UNDER(Influenza) is inside UNDER(RTI), this equals: all Influenza-subtree rows fail, and at least one row in UNDER(RTI) minus UNDER(Influenza) succeeds. A heading under Influenza via one parent is excluded even if it also sits under RTI by another path.
AMBIGUITY: none

H8-7: Same with Dexamethasone, 'Thyroid Diseases', 'Goiter'.
AMBIGUITY: none

H8-8: Same with Aspirin, 'Hematologic Diseases', 'Hematologic Neoplasms'.
AMBIGUITY: none

H9-6: For gene GPC2, disease AD: at least 2 datasets d with dataset_organ(d,brain) and test_evidence(d,GPC2,AD) holding, AND no dataset d with organ blood and test_evidence(d,GPC2,AD) holding. The question says "QTL datasets of brain tissue", not "reliable" (unlike H10, H11). Reading A (literal, I think a careful reader picks it): reliability is NOT involved; only test_evidence rows and dataset_organ. Reading B: reliability required, as for "has evidence ... in a reliable QTL dataset" elsewhere.
AMBIGUITY: yes: reliable or not. Literal text omits "reliable", and the family H10/H11 states it explicitly when meant, so A.

H9-7: Same as H9-6 with MAPT-AS1.
AMBIGUITY: yes, same as H9-6 (reliability not mentioned; read literally as not required).

H9-8: Same as H9-6 with RGS14.
AMBIGUITY: yes, same as H9-6.

H10-6: Both MIS12 and TMEM97 must satisfy: (exists reliable brain dataset d with evidence for ALS) AND (no reliable blood dataset with evidence for ALS). "Backed" = has evidence. Reliability applies to both parts. Blood datasets that are unreliable do not matter.
AMBIGUITY: none

H10-7: Same with CR1, LYSMD4, AD.
AMBIGUITY: none

H10-8: Same with KAT8, SLC26A1, LBD.
AMBIGUITY: none

H11-6: P(at least one of CCDC158, PDLIM2 satisfies: evidence for PD in at least 2 reliable datasets (any organ) AND no reliable blood dataset gives evidence for PD for that gene). Per-gene condition, not pooled across genes.
AMBIGUITY: mild. "No reliable QTL dataset of blood tissue" read as "none of the reliable blood datasets provides evidence for this gene and disease" (parallel to H10, a careful reader picks this). A far-fetched alternative is "no reliable blood dataset exists". Also blood evidence datasets count toward the "at least two" only if... they cannot hold when the second clause holds, so no issue.

H11-7: Same with SCIMP, ZNF646, AD.
AMBIGUITY: mild, same as H11-6.

H11-8: Same with KNOP1, SNX32, AD.
AMBIGUITY: mild, same as H11-6.

H12-6: Conditional: P(all three of NDUFAF6, TUBG2, WDR18 have EV(.,AD) | at least one has EV(.,AD)) = P(all)/P(at least one), since all implies at least one.
AMBIGUITY: none

H12-7: Same with AP3B2, NSMAF, PRSS3, ALS.
AMBIGUITY: none

H12-8: Same with CISD1, SCIMP, TREML3P, AD.
AMBIGUITY: none

H13-6: Conditional for C17orf107, AD: P(evidence in at least 2 reliable datasets | evidence in at least 1 reliable dataset) = P(>=2)/P(>=1). Counts datasets d with te row and reliable row both holding.
AMBIGUITY: none

H13-7: Same with CAMLG, PD.
AMBIGUITY: none

H13-8: Same with PPP4C, LBD.
AMBIGUITY: none

H14-6: Tolvaptan: P(>=2 successful indications (distinct headings) under UNDER(Polycystic Kidney Diseases) | >=1 successful under UNDER(Kidney Diseases, Cystic)). Polycystic subtree lies within the Cystic subtree, so numerator event implies the condition: P(>=2 in subtree)/P(>=1 in parent subtree). Each heading counts once.
AMBIGUITY: none

H14-7: Same with Gabapentin, 'Mental Disorders' and 'Schizophrenia Spectrum and Other Psychotic Disorders'.
AMBIGUITY: none

H14-8: Same with Prednisone, 'Optic Nerve Diseases' and 'Optic Neuritis'.
AMBIGUITY: none

H15-6: Conditional: P(EV(NSF,AD) | EV(NSF,PSP)), both with reliable dataset; the two events share datasets' reliability rows (a dataset with evidence for both diseases is only reliable once), so they are correlated.
AMBIGUITY: none

H15-7: P(EV(ZNF668,LBD) | EV(ZNF668,AD)).
AMBIGUITY: none

H15-8: P(EV(AC002310.12,LBD) | EV(AC002310.12,AD)).
AMBIGUITY: none

H16-6: Let N1 = number of headings h in UNDER(Systemic Inflammatory Response Syndrome) with SUCC(Simvastatin,h), N2 the same for Tranexamic Acid. P(N1 > N2), strict (ties excluded). A heading where both succeed counts for both; each heading once per drug.
AMBIGUITY: none

H16-7: Same with Brigatinib vs Gemcitabine Hydrochloride under 'Lymphoma, T-Cell'.
AMBIGUITY: none

H16-8: Same with Paclitaxel vs Sitagliptin under 'Neuromuscular Diseases'.
AMBIGUITY: none

H17-6: Let G1 = set of drug_target genes of Pralsetinib, G2 of Binimetinib. N1 = number of genes in G1 with EV(.,AD), N2 likewise for G2. P(N1 > N2), strict; shared genes counted in both so they cancel out in the comparison but still matter through the distribution.
AMBIGUITY: none

H17-7: Same with Entrectinib vs Binimetinib.
AMBIGUITY: none

H17-8: Same with Binimetinib vs Entrectinib (roles swapped).
AMBIGUITY: none

H18-6: N_PD = number of datasets d with dataset_organ(d,brain), reliable, and test_evidence(d,GRN,PD). The comparison count for FTD is stated only as "the number of datasets it shows evidence for FTD". Reading A (careful reader): ellipsis, so same restriction: reliable brain datasets with evidence for FTD. Reading B: FTD evidence in any dataset (any organ, reliability not required, or only reliable). P(N_PD > N_FTD), strict.
AMBIGUITY: yes: whether the FTD count is restricted to reliable brain datasets (A, picked because the sentence is an elided comparison "in strictly more X datasets than it shows evidence for FTD [in X datasets]").

H18-7: Same with CTD-2020K17.1, PD vs PSP.
AMBIGUITY: yes, same as H18-6.

H18-8: Same with RP11-798G7.8, PD vs PSP.
AMBIGUITY: yes, same as H18-6.

H19-6: P(at least one gene g among C1QTNF4, GDPD3, JAZF1-AS1 satisfies: exists ad_gwas variant with nearestGene = g and holding snp_causal(snp,g,AD) AND EV(g,AD)). Per gene the two parts are independent (different tables); across genes correlation only through shared datasets.
AMBIGUITY: none (data caveat: nearestGene may be a ';'-list; see H4).

H19-7: Same with GPR68, MARK4, STAG1, AD.
AMBIGUITY: none

H19-8: Same with DDRGK1, IDUA, SCARB2, PD and pd_gwas.
AMBIGUITY: none

H20-6: P(exists dataset d with dataset_reliable(d) holding AND test_evidence(d,CKM,AD) holding AND test_evidence(d,KRT17P2,AD) holding). The same single dataset for both genes ("single ... alike"); not the weaker "each gene has some reliable dataset".
AMBIGUITY: none

H20-7: Same with FAM209B, HSD3B7, AD.
AMBIGUITY: none

H20-8: Same with LMNA, TOMM40, LBD.
AMBIGUITY: none

## Flagged
H9-6, H9-7, H9-8 (reliability not stated), H18-6, H18-7, H18-8 (scope of FTD/PSP count), H11-6, H11-7, H11-8 (mild: "no reliable blood dataset" read per gene/disease evidence).

## Files opened
/private/tmp/a18_reader/schema.txt
/private/tmp/a18_reader/schema_mesh_E.txt
/private/tmp/a18_reader/uncertainty.txt
/private/tmp/a18_reader/dev_questions.txt
(also listed the directory /private/tmp/a18_reader/ and ran wc on its files; wrote readings.md)


# Reader 2 (a second blind reader): the 9 questions of H9, H11 and H18 after H9 and H18 were reworded for explicitness (reader 1 had flagged them; reader 1's reading of each equalled the gold function, so no mismatch)

# Readings

Notation: ev(d,g,X) = the row (d,g,X) of test_evidence holds (independent, prob given; absent row never holds). rel(d) = row d of dataset_reliable holds (one event per dataset, shared by every gene and disease that uses d). organ(d) from the certain table dataset_organ.

H9-6: Let g = GPC2, disease AD. Event: the number of datasets d with organ(d)=brain and ev(d,GPC2,AD) holding is >= 2, AND no dataset d with organ(d)=blood has ev(d,GPC2,AD) holding. Reliability is ignored (dataset_reliable not used). Only test_evidence rows plus the certain organ join are involved; brain rows and blood rows are disjoint sets of independent events, so the two conjuncts are independent.
AMBIGUITY: none.

H9-7: Same as H9-6 with gene MAPT-AS1 (AD).
AMBIGUITY: none.

H9-8: Same as H9-6 with gene RGS14 (AD).
AMBIGUITY: none.

H11-6: Define, per gene g in {CCDC158, PDLIM2}, "g-good" = (number of datasets d, of any organ, with rel(d) and ev(d,g,PD) both holding is >= 2) AND (there is no blood dataset d with rel(d) and ev(d,g,PD) both holding). Event = g-good for CCDC158 OR g-good for PDLIM2. A dataset counts for a gene only if both its reliability row and its evidence row hold. The two clauses for one gene are NOT independent (they share rel(d) and the blood datasets also count in the ">= 2" clause), and the two genes are correlated through the shared rel(d) of datasets that have evidence rows for both genes.
AMBIGUITY: mild scope question. Reading A (picked): "at least one of the genes [has evidence in >= 2 reliable datasets and has no reliable-blood evidence]", i.e. the per-gene conjunction, then the OR over genes. Reading B: (some gene has >= 2 reliable datasets) AND (neither gene, or no gene, has reliable blood evidence), i.e. the OR applied only to the first clause. A careful reader picks A because "at least one of the genes" is the shared subject of both "has ..." predicates. Also note: the ">= 2 reliable datasets" is over all organs (blood included), only the exclusion is blood-specific.

H11-7: Same as H11-6 with genes SCIMP and ZNF646, disease AD. Same reading A / B ambiguity as H11-6; reading A picked.
AMBIGUITY: same as H11-6 (mild).

H11-8: Same as H11-6 with genes KNOP1 and SNX32, disease AD. Same reading A / B ambiguity; reading A picked.
AMBIGUITY: same as H11-6 (mild).

H18-6: Gene GRN. Let N_PD = number of datasets d with organ(d)=brain, rel(d) and ev(d,GRN,PD) all holding; N_FTD = same with ev(d,GRN,FTD). Event: N_PD > N_FTD (strict). N_PD and N_FTD are correlated, because the same rel(d) event gates both counts for a dataset that has rows for both diseases; ev rows for PD and FTD are distinct independent events. A dataset with no row for a disease contributes 0 to that count.
AMBIGUITY: none (strict ">" is explicit; "reliable" applies to both counts as written; "brain-tissue" = organ 'brain').

H18-7: Same with gene CTD-2020K17.1, PD versus PSP (progressive supranuclear palsy). Event N_PD > N_PSP, both over reliable brain datasets.
AMBIGUITY: none.

H18-8: Same with gene RP11-798G7.8, PD versus PSP.
AMBIGUITY: none.

# Files opened
/private/tmp/a18_reader2/schema.txt
/private/tmp/a18_reader2/schema_mesh_E.txt
/private/tmp/a18_reader2/uncertainty.txt
/private/tmp/a18_reader2/dev_questions.txt
(readings.md written)
