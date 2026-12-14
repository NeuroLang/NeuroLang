"""Reproducer: ProvSQL 1.14.0 default evaluation (d4 compilation) of a conditional over a repair_key block.
Support of one concept-region pair with growing blocks and each method of probability_evaluate: the default and
compilation answers are wrong from 200 rows up, tree-decomposition is exact to 1e-15.
Output of the run: ../results/n2/provsql_repair_key_repro.txt.
"""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0,"/scratch/dwasserm/nl_n2/code_n2"); sys.path.insert(0,"/scratch/dwasserm/nl_provsql/code/tools/biomedsql_benchmark/scaling")
import provsql_server, provsql_n2 as P
T="/scratch/dwasserm/nl_n2/n2_tables/"
ri=pd.read_parquet(T+"region_in.parquet"); co=pd.read_parquet(T+"concept_of.parquet")
sel=pd.read_parquet(T+"selected_analysis.parquet")
n=co.groupby("concept").analysis.nunique().sort_values()
c=n.index[0]; an=set(co[co.concept==c].analysis)
k=co[co.concept==c].merge(ri,on="analysis").groupby("region").prob.sum().sort_values()
r=int(k.index[len(k)//2]); gold=k.iloc[len(k)//2]/n[c]
print("concept",c,"n",n[c],"region",r,"gold",gold,flush=True)
rng=np.random.default_rng(0); others=np.array(sorted(set(sel.analysis)-an))
Q="""select probability_evaluate(n | d{m}) from
 (select (select provenance() from (select distinct 1 from region_in join selected_analysis using (analysis) join concept_of using (analysis) where concept='%s' and region=%d) x) as n,
  (select provenance() from (select distinct 1 from selected_analysis join concept_of using (analysis) where concept='%s') y) as d) e"""%(c,r,c)
for N in (200,2000,20000,71933):
    keep=sorted(an)+list(rng.choice(others,max(0,N-len(an)),replace=False)) if N<len(sel) else list(sel.analysis)
    s=provsql_server.Server()
    try:
        with s.connect() as conn:
            for name,df in (("region_in",ri[ri.analysis.isin(keep)]),("concept_of",co[co.analysis.isin(keep)]),("selected_analysis",pd.DataFrame({"analysis":keep}))):
                P.copy_table(conn,name,df[P.TABLES[name]].reset_index(drop=True))
                if name=="region_in":
                    conn.execute("select add_provenance('region_in')"); conn.execute("do $$begin perform set_prob(provenance(),prob) from region_in; end$$")
                if name=="selected_analysis": conn.execute("select repair_key('selected_analysis','')")
            for m in ("", ",'independent'", ",'compilation','d4'", ",'tree-decomposition'", ",'monte-carlo','20000'"):
                t=time.time()
                try: v=conn.execute(Q.replace("{m}",m)).fetchone()[0]
                except Exception as e: v="ERR "+str(e)[:80]; conn.rollback()
                print("block",len(keep),"method",m or "default","->",v,"gold",gold,round(time.time()-t,1),"s",flush=True)
    finally: s.stop()
