"""Tukey: what each constraint costs. Same seeded hill climb under relaxed feasibility (NOT claimed designs)."""
import sys, time, random
sys.path.insert(0,'.')
import numpy as np
from gauge.model import Model
m=Model.load(); n=m.n
def feas(d,mode):
    s=[x for x,_ in d]
    if len(set(s))!=len(s) or len(d)>m.max_gauges: return False
    if m.cost(d)>m.budget+1e-9: return False
    if mode!='nospacing':
        for a in range(len(s)):
            for b in range(a+1,len(s)):
                if m.same_reach[s[a],s[b]] and m.site_dist[s[a],s[b]]<8-1e-9: return False
    if mode!='norelay':
        v=m.violations(d)
        if any('relay' in x for x in v): return False
    return True
def run(mode,secs=22,seed=1):
    random.seed(seed); t0=time.time()
    cur=[(0,'C')]; cs=min(m.explained(cur).values()); best=(cs,cur); T=0.02
    while time.time()-t0<secs:
        d=list(cur); op=random.random()
        if op<.3 and len(d)<14: d.append((random.randrange(n),random.choice('ABC')))
        elif op<.45 and len(d)>1: d.pop(random.randrange(len(d)))
        elif op<.75:
            i=random.randrange(len(d)); d[i]=(random.randrange(n),d[i][1])
        else:
            i=random.randrange(len(d)); d[i]=(d[i][0],random.choice('ABC'))
        if not feas(d,mode): continue
        p=m.explained(d); s=min(p.values())
        if s>=cs or random.random()<np.exp((s-cs)/T):
            cur,cs=d,s
            if cs>best[0]: best=(cs,list(cur))
        T=max(0.0005,T*0.99995)
    p=m.explained(best[1])
    print(mode,round(best[0],4),{k:round(v,4) for k,v in p.items()},"grades",{g:sum(1 for _,x in best[1] if x==g) for g in 'ABC'},"n",len(best[1]),"cost",m.cost(best[1]))
for mode in ['full','norelay','nospacing']: run(mode)
