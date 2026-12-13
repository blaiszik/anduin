import sys, heapq, time, json
sys.path.insert(0,'.')
import numpy as np
from gauge.model import Model
m=Model.load(); inst=m.inst; sites=inst['sites']; n=m.n
print({k:(v['parent'],v['joins_at_km']) for k,v in inst['reaches'].items()})
# node-weighted Dijkstra: cost of grade C + access, relay hop <=55; dist from base
c=2+m.access
INF=1e9
best=[INF]*n; hops=[0]*n; pq=[]
for i in range(n):
    if m.base_dist[i]<=55: best[i]=c[i]; hops[i]=1; heapq.heappush(pq,(c[i],i))
while pq:
    d,i=heapq.heappop(pq)
    if d>best[i]: continue
    for j in range(n):
        if m.site_dist[i,j]<=55 and d+c[j]<best[j]-1e-9:
            best[j]=d+c[j]; hops[j]=hops[i]+1; heapq.heappush(pq,(best[j],j))
for r in inst['reaches']:
    ids=[i for i in range(n) if sites[i]['reach']==r]
    far=max(ids,key=lambda i:best[i]); nea=min(ids,key=lambda i:best[i])
    print(r,"cheapest relay chain to nearest site: cost %.0f (%d gauges); to farthest site: cost %.0f (%d gauges, km %.0f)"%(best[nea],hops[nea],best[far],hops[far],sites[far]['km']))
# spine: sites on anduin sorted km
sp=sorted([i for i in range(n) if sites[i]['reach']=='anduin'],key=lambda i:sites[i]['km'])
print("anduin site km:",[sites[i]['km'] for i in sp])
print("access on anduin:",[int(sites[i]['access_cost']) for i in sp])
# any site unreachable?
print("unreachable",[i for i in range(n) if best[i]>=INF])
# min hops to reach each reach's far end with all-C; cheapest all-C design covering all six reaches
# minimum gauges in anduin to reach km 316
print("hop count distribution per site",np.bincount(hops))
# value of relay: gauges needed on spine to get to each junction
for r,v in inst['reaches'].items():
    if v['parent']: print(r,"joins",v['parent'],"at km",v['joins_at_km'])
# marginal-value-per-cost singles: A vs B vs C at best site by regime min
for g in 'ABC':
    vals=np.array([[m.explained([(i,g)])[k] for k in m.regime_names] for i in range(n)])
    j=np.argmax(vals.min(1)); print("best min-regime single",g,j,sites[j]['reach'],sites[j]['km'],vals[j].round(4))
