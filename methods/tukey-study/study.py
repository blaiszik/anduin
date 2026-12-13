"""Tukey: instance study. Read-only use of the frozen model."""
import sys, json, time
sys.path.insert(0, '.')
import numpy as np
from gauge.model import Model
t0=time.time()
m = Model.load(); inst = m.inst
R = m.regime_names
print("reaches", {k:(v['length_km'] if 'length_km' in v else v) for k,v in inst['reaches'].items()})
for r in inst['regimes']: print({k:v for k,v in r.items()})
print("sources", inst['sources'])
print("grades", inst['grades'])
sites=inst['sites']
import collections
cnt=collections.Counter(s['reach'] for s in sites); print("sites/reach",cnt)
print("access hist", collections.Counter(s['access_cost'] for s in sites))
print("base_dist: min %.1f max %.1f; within 55: %d"%(m.base_dist.min(), m.base_dist.max(), (m.base_dist<=55).sum()))
for r in cnt: 
    ids=[i for i,s in enumerate(sites) if s['reach']==r]
    print(r, "base dist range %.0f-%.0f"%(m.base_dist[ids].min(), m.base_dist[ids].max()), "n within55", int((m.base_dist[ids]<=55).sum()))
# target weight share by reach per regime
tg=inst['targets']
for n in R:
    w=collections.defaultdict(float)
    for t in tg: w[t['reach']]+=t['weight'][n]
    tot=sum(w.values()); print(n,"weight share by reach",{k:round(v/tot,3) for k,v in w.items()}, "T=%.3f"%m.T[n])
# prior variance share per regime: components
for r in inst['regimes']:
    print(r['name'],"basin_var",r['basin_var'],"reach_var",r['reach_var'])
# single gauge value per grade, per regime, top sites
for g in 'ABC':
    for n in R:
        v=np.array([m.explained([(i,g)])[n] for i in range(m.n)])
        top=np.argsort(-v)[:3]
        print("single",g,n,"max %.4f at %s (%s %.0fkm), mean %.4f"%(v.max(),list(top),[sites[i]['reach'] for i in top][:1],sites[top[0]]['km'],v.mean()))
# all-site (relaxed, no constraints) upper reference per regime with grade A at every site, and grade C at every site
for g in 'ABC':
    allg=[(i,g) for i in range(m.n)]
    print("all95",g,{k:round(v,4) for k,v in m.explained(allg).items()})
# noise-free ceiling: infinite precision at every site
for n in R:
    K=m.K[n]; G=m.G[n]
    print(n,"ceiling (zero noise all 95)", round(float(np.trace(np.linalg.solve(K+1e-9*np.eye(m.n),G))/m.T[n]),4))
print("time",time.time()-t0)
