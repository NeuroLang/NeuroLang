import pandas as pd,numpy as np,json
D='/Users/bot/claude/n3/agent_tables/'
t={n:pd.read_parquet(D+n+'.parquet') for n in('concept_of','region_active','region_label','region_network','selected_study')}
for k,v in t.items(): print(k,list(v.columns),len(v))
ra=t['region_active']; pc=[c for c in ra.columns if c not in('study','region')][0]
g=json.load(open('gold_n28.json'))
def act(R):
    x=ra[ra.region.astype(int).isin(R)]; return 1-(1-x[pc]).groupby(x.study).prod()
def on(c): return t['concept_of'][t['concept_of'].concept==c].study.unique()
def ab(i,c): s=on(c); G=g[i]; return act(G['A']).reindex(s).fillna(0).values, act(G['B']).reindex(s).fillna(0).values
a,b=ab('given-net-0','language'); print('sonnet given-net-0, concept language',(a*b).sum()/a.sum())
a,b=ab('given-net-0','language processing'); print('  right concept',(a*b).sum()/a.sum())
a,b=ab('given-4','executive function'); print('given-4 no study chosen',(1-np.prod(1-a*b))/(1-np.prod(1-a)))
a,b=ab('given-8','memory'); print('given-8 joint',(a*b).mean())
a,b=ab('onlyfirst-13','speech perception'); print('onlyfirst-13 not B as known',(a*(1-b)).sum()/(1-b).sum(), 'right',(a*(1-b)).mean())
# the later failures
prod0=lambda v: 1-np.prod(1-v)
def rev(i,R=None):
    a=act(R or g[i]['A']); s=on(g[i]['concept']); return prod0(a.reindex(s).fillna(0).values)/prod0(a.values)
for i in('reverse-4','reverse-9','reverse-12','reverse-13','reverse-16','reverse-21','reverse-22'): print(i,g[i]['concept'],'no study chosen',rev(i),g[i]['A'])
for i in('given-14','given-22'):
    a,b=ab(i,g[i]['concept']); print(i,'no study chosen',prod0(a*b)/prod0(a))
a,b=ab('given-21',g['given-21']['concept']); print('given-21 joint',(a*b).mean())
a,b=ab('onlyfirst-18',g['onlyfirst-18']['concept']); print('onlyfirst-18 concept in the event',(a*(1-b)).sum()/len(t['selected_study']))
# reverse-12 r2: (selected_study(s), region 93) or region 94; N studies, the choice uniform
x=ra[ra.region.astype(int)==93].set_index('study')[pc]; y=ra[ra.region.astype(int)==94].set_index('study')[pc]
S=t['selected_study'].study; x,y=x.reindex(S).fillna(0).values,y.reindex(S).fillna(0).values; c=np.isin(S,on('syntactic processing'))
P0,Pc=np.prod(1-y),np.prod(1-y[c])          # no parcel 94 anywhere, or on the concept
whole=1-P0*np.mean(1-x); joint=1-Pc*np.mean(np.where(c,1-x,1)); print('reverse-12 r2',joint/whole)
