import sys,time,numpy as np
sys.path.insert(0,'anduin');from ljkit import *
T={13:-44.326801,19:-72.659782,31:-133.104620}
n=int(sys.argv[1]);mv=sys.argv[2];cap=int(sys.argv[3]);t0=time.time()
for s in range(int(sys.argv[4]),50):
    if time.time()-t0>float(sys.argv[5]):break
    f,u,b,_=hop(n,{'shake':shake,'relocate':relocate}[mv],T[n],np.random.default_rng(s),max_evals=cap)
    print(n,mv,s,int(f),u,round(b,6),cap,flush=True)
