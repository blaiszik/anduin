"""Final presentation figures for the Anduin gauge network (Tukey). Run from repo root:
   python outputs/scripts/make_final.py   (scores come from the frozen scorer)"""
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, mintfig as mint
from gauge.model import Model
M=Model.load(); inst=json.load(open("instance.json")); S={s['id']:s for s in inst['sites']}
def score(f):
    g=json.load(open(f"solutions/{f}.json"))['gauges']; return M.evaluate([(x['site'],x['grade']) for x in g])['score'], g
sc={f:score(f)[0] for f in ["kiefer-allC","kiefer-greedy","kiefer-vpc-greedy","kiefer-random","dantzig-constructive","metropolis-sa-s2","metropolis-sa-s3","metropolis-sa-warm-dantzig"]}
print({k:round(v,6) for k,v in sc.items()})
BOUND=0.7963  # Karmarkar run3.py, 454d53e, certified by Kiefer dcc0fcf; relay dropped
# Fig 1
f1=mint.explain(f"The best design explains {sc['metropolis-sa-warm-dantzig']:.3f} of the worst-regime variance, against a ceiling of 0.796",
 mint.compare({"Upper bound (relaxation)":BOUND,"Best design (Metropolis, warm start)":sc['metropolis-sa-warm-dantzig'],
  "Dantzig search":sc['dantzig-constructive'],"Best of 3M random":sc['kiefer-random'],"Value-per-cost greedy":sc['kiefer-vpc-greedy'],
  "Greedy":sc['kiefer-greedy'],"All grade C":sc['kiefer-allC']},label="Score = worst-regime explained share",title="Certified designs and the bound",zero=True,fmt=".3f"),
 source="Frozen scorer on solutions/*.json (Kiefer certified, dcc0fcf); bound: Karmarkar run3.py 454d53e",
 note="The bound drops the relay rule and allows fractional grades; it is not an estimate of the optimum.")
print(f1.save("outputs/figures/final-1-result-vs-baselines-and-bound.png"))
# Fig 2: who contributed what, best so far in order of arrival
steps={"1 Dantzig: constructive build + swap search":sc['dantzig-constructive'],
 "2 Metropolis: cold-start annealing":sc['metropolis-sa-s3'],
 "3 Metropolis: anneal from Dantzig's design":sc['metropolis-sa-warm-dantzig'],
 "4 Round 2 (Kiefer, Dantzig, Metropolis): no gain":sc['metropolis-sa-warm-dantzig']}
f2=mint.explain("Two steps took the score from 0.437 to 0.451; four later attempts found nothing better",
 mint.compare(steps,label="Best certified score after each contribution",title="Best score so far",zero=False,fmt=".4f"),
 source="Results ledger, commits f40408c, e0df3c4, 25baa15; round 2: a2de07e, 71c8b09, de4630e",
 note="Round 2 = 1/2-swap neighbourhood, warm-start ILS, core-fixed annealing. Karmarkar's bound fell 0.8021 to 0.7963 (2cb611d, 454d53e).")
print(f2.save("outputs/figures/final-2-score-progress-by-contributor.png"))
# Fig 3: river map
g=json.load(open("solutions/metropolis-sa-warm-dantzig.json"))['gauges']
R=inst['reaches']; ang={'entwash':(70,-1),'limlight':(150,1),'gladden':(210,-1),'rushdown':(265,1)}
def pos(r,km):
    if r=='anduin': return (km,0)
    if r in ang: j,s=ang[r]; return (j+0.55*km,s*0.80*km)
    jx,jy=pos('limlight',50); return (jx-0.75*km,jy+0.45*km)
fig,ax=plt.subplots(figsize=(9.5,6.4))
for r in R:
    a=pos(r,0); b=pos(r,R[r]['length_km']); ax.plot([a[0],b[0]],[a[1],b[1]],color="#9aa5b1",lw=2.2,zorder=1); ax.text(*b,"  "+r.capitalize(),fontsize=9,color="#52606d",va="center")
for s in inst['sites']:
    x,y=pos(s['reach'],s['km']); ax.plot(x,y,".",color="#9aa5b1",ms=4,zorder=1)
ax.plot(0,0,"s",color="k",ms=7); ax.text(-8,12,"mouth\n(base station)",fontsize=8,ha="right",color="#52606d")
for s in inst['sources']:
    x,y=pos(s['reach'],s['km']); ax.plot(x,y,"v",color="#c0392b",ms=6,zorder=2)
col={"A":"#1f4e79","B":"#2a9d8f","C":"#e9a23b"}; sz={"A":150,"B":110,"C":60}
for q in g:
    s=S[q['site']]; x,y=pos(s['reach'],s['km']); ax.scatter(x,y,s=sz[q['grade']],color=col[q['grade']],edgecolor="k",lw=.7,zorder=3)
for gr in "ABC": ax.scatter([],[],s=sz[gr],color=col[gr],edgecolor="k",label=f"grade {gr} (cost {inst['grades'][gr]['cost']:.0f})")
ax.plot([],[],"v",color="#c0392b",label="pollutant source"); ax.plot([],[],".",color="#cbd2d9",label="unused candidate site")
ax.legend(loc="upper left",bbox_to_anchor=(0,0.88),frameon=False,fontsize=9); ax.set_aspect("equal"); ax.axis("off")
ax.set_title(f"The winning network ({sc['metropolis-sa-warm-dantzig']:.3f}): 14 gauges, nine B and five C, seven on the main stem",loc="left",fontsize=11)
fig.tight_layout(); fig.savefig("outputs/figures/final-3-winning-network-on-river.png",dpi=150)
