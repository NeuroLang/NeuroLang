"""Parts of the support query in ProvSQL 1.14.0: P(d) and P(n) are exact by default, P(n | d) is not;
explicit d4 compilation is wrong on P(n); tree-decomposition fails with "Treewidth greater than 10"
for a concept of 407 analyses. Output: ../results/n2/provsql_parts_repro.txt."""
import sys
sys.path.insert(0,"/scratch/dwasserm/nl_provsql/code/tools/biomedsql_benchmark/scaling")
import provsql_server, psycopg, pandas as pd
T="/scratch/dwasserm/nl_n2/n2_tables/"
ri=pd.read_parquet(T+"region_in.parquet"); co=pd.read_parquet(T+"concept_of.parquet"); N=71933
c='CAO_00375'; r=317; an=co[co.concept==c].analysis.unique()
pr=ri[(ri.region==r)&ri.analysis.isin(an)].prob.sum()
print("gold P(d)=",len(an)/N,"P(n&d)=",pr/N,"P(n|d)=",pr/len(an))
s=provsql_server.Server.from_data("/scratch/dwasserm/nl_provsql/agentdb_n2")
NUM="select distinct 1 from region_in ri join selected_analysis s using (analysis) join concept_of c using (analysis) where c.concept='%s' and ri.region=%d"%(c,r)
DEN="select distinct 1 from selected_analysis s join concept_of c using (analysis) where c.concept='%s'"%c
qs={"P(d)":f"select probability_evaluate(provenance()) from ({DEN}) y",
    "P(n)":f"select probability_evaluate(provenance()) from ({NUM}) x",
    "P(n&d) as n & d":f"select probability_evaluate(n & d) from (select (select provenance() from ({NUM}) x) n,(select provenance() from ({DEN}) y) d) e",
    "P(n|d)":f"select probability_evaluate(n | d) from (select (select provenance() from ({NUM}) x) n,(select provenance() from ({DEN}) y) d) e"}
try:
    with s.connect() as c_:
        for k,q in qs.items():
            for m in ("","'compilation','d4'","'tree-decomposition'","'possible-worlds'"):
                qq=q if not m else q.replace(f"(provenance())",f"(provenance(),{m})") if "provenance()" in q and "n &" not in q and "n |" not in q else q.replace(" n & d)",f" n & d,{m})").replace(" n | d)",f" n | d,{m})")
                try: print(k,m or "default",c_.execute(qq).fetchone()[0],flush=True)
                except Exception as e: print(k,m,"ERR",str(e)[:90]); c_.rollback()
finally: s.stop()
