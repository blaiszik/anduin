import sys; sys.path.insert(0,".")
import numpy as np, score
c=score.load(); y=c["label"]
tau=score.evaluate(score.parse_expression("rX/rB - nA*(nA - (rA/rB)/log(rA/rB))")[0],c)
for i in np.argsort(tau):
    if 4.10<=tau[i]<=4.25: print(c["compound"][i],c["X"][i],y[i],round(tau[i],4))
io=c["X"]=="I"
for thr in (4.12,4.15,4.167,4.17,4.175,4.18,4.2):
    p=np.where(tau<thr,1,-1); t=io
    tp=(p[t&(y==1)]==1).mean(); tn=(p[t&(y==-1)]==-1).mean()
    print(thr,"iodide bal acc",round((tp+tn)/2,3),"n pos",(t&(y==1)).sum(),"n neg",(t&(y==-1)).sum())
