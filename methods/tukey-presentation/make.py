import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mintfig as mint
inst=json.load(open("instance.json")); S={s['id']:s for s in inst['sites']}
designs={n:json.load(open(f"solutions/{f}.json"))['gauges'] for n,f in
 [("dantzig","dantzig-constructive"),("metro-warm","metropolis-sa-warm-dantzig"),("metro-s3","metropolis-sa-s3")]}
best=designs["metro-warm"]
# layout: anduin along x, tributaries rotated up/down
R=inst['reaches']; off={'anduin':(0,0,0),'entwash':(1,1),'limlight':(1,1),'gladden':(-1,1),'rushdown':(1,-1)}
ang={'entwash':(70,-1),'limlight':(150,1),'gladden':(210,-1),'rushdown':(265,1)}
def pos(reach,km):
    if reach=='anduin': return (km,0)
    if reach in ang:
        j,s=ang[reach]; return (j+0.55*km, s*0.80*km)
    if reach=='silverlode':
        jx,jy=pos('limlight',50); return (jx-0.75*km, jy+0.45*km)
fig,ax=plt.subplots(figsize=(9.5,6.4))
for r in R:
    a=pos(r,0); b=pos(r,R[r]['length_km']); ax.plot([a[0],b[0]],[a[1],b[1]],color="#9aa5b1",lw=2.2,zorder=1)
    ax.text(*b,"  "+r,fontsize=9,color="#52606d",va="center")
ax.text(-8,10,"mouth\n(base)",fontsize=8,ha="right",color="#52606d"); ax.plot(0,0,"s",color="k",ms=7)
for s in inst['sources']:
    x,y=pos(s['reach'],s['km']); ax.plot(x,y,"v",color="#c0392b",ms=6,zorder=2)
col={"A":"#1f4e79","B":"#2a9d8f","C":"#e9a23b"}; sz={"A":150,"B":95,"C":55}
for g in best:
    s=S[g['site']]; x,y=pos(s['reach'],s['km']); ax.scatter(x,y,s=sz[g['grade']],color=col[g['grade']],edgecolor="k",lw=.7,zorder=3)
for gr in "ABC": ax.scatter([],[],s=sz[gr],color=col[gr],edgecolor="k",label=f"grade {gr} (cost {inst['grades'][gr]['cost']:.0f})")
ax.plot([],[],"v",color="#c0392b",label="pollutant source")
ax.legend(loc="lower right",frameon=False,fontsize=9); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Best design (0.451, Metropolis, claimed): 9 B and 5 C, no A, spread along the main stem",loc="left",fontsize=11)
fig.tight_layout(); fig.savefig("figures/tukey-design-map.png",dpi=150)
# table
rows=[]
for g in sorted(best,key=lambda g:(S[g['site']]['reach'],S[g['site']]['km'])):
    s=S[g['site']]; rows.append((g['site'],s['reach'],s['km'],g['grade'],s['access_cost']))
print("DESIGN"); [print(r) for r in rows]
from collections import Counter
for n,d in designs.items(): print(n,Counter(S[g['site']]['reach'] for g in d), Counter(g['grade'] for g in d))
core=[2,5,12,21,26,32,45,50,87]; print("core reach",Counter(S[i]['reach'] for i in core))
# weight by reach per regime
for rn in ['low','normal','flood']:
    c=Counter(); 
    for t in inst['targets']: c[t['reach']]+=t['weight'][rn]
    tot=sum(c.values()); print(rn,{k:round(v/tot,3) for k,v in c.items()})
print("sites per reach",Counter(s['reach'] for s in inst['sites']))
# score-by-method chart (verified only) 
f=mint.explain("Search roughly doubled the score of the best simple rule: 0.437 verified against 0.212 for greedy",
  mint.compare({"Dantzig search (verified)":0.437345,"Best of 3M random":0.320151,"Greedy":0.211970,"All grade C":0.127850},
   label="Score = worst-regime explained share (verified ledger rows)",title="Verified designs",zero=True,fmt=".3f"),
  source="results-ledger rows verified by Kiefer; solutions/*.json via python -m gauge.score")
print(f.save("figures/tukey-score-by-method.png"))
