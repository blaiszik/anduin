"""Tukey: quick probe (seeded hill climb, NOT a claimed result) to see which regime binds and the grade mix."""
import sys, time, random, json
sys.path.insert(0,'.')
import numpy as np
from gauge.model import Model
m=Model.load(); n=m.n; random.seed(1)
t0=time.time()
def ev(d):
    if m.violations(d): return -1,None
    p=m.explained(d); return min(p.values()),p
# start: feasible spine of C gauges
start=[(0,'C')]
cur=start; cs,_=ev(cur)
best=(cs,cur)
def neighbors(d):
    d=list(d); op=random.random()
    if op<.3 and len(d)<14:
        d.append((random.randrange(n),random.choice('ABC')))
    elif op<.45 and len(d)>1:
        d.pop(random.randrange(len(d)))
    elif op<.75:
        i=random.randrange(len(d)); d[i]=(random.randrange(n),d[i][1])
    else:
        i=random.randrange(len(d)); d[i]=(d[i][0],random.choice('ABC'))
    return d
T=0.02
it=0
while time.time()-t0<70:
    it+=1; nd=neighbors(cur); s,_=ev(nd)
    if s<0: continue
    if s>=cs or random.random()<np.exp((s-cs)/T):
        cur,cs=nd,s
        if cs>best[0]: best=(cs,list(cur))
    T=max(0.0005,T*0.99995)
s,p=ev(best[1])
print("iters",it,"best",round(s,4),{k:round(v,4) for k,v in p.items()})
print(sorted([(m.sites[i]['reach'],m.sites[i]['km'],g) for i,g in best[1]]))
print("cost",m.cost(best[1]),"n",len(best[1]),"grades",{g:sum(1 for _,x in best[1] if x==g) for g in 'ABC'})
