import mintfig as mint, json
# Fig 1: relay is a tax on the far tributaries
relay={"anduin (near)":2,"entwash (near)":4,"limlight (near)":7,"silverlode (near)":10,"gladden (near)":12,"rushdown (near)":15,
       "gladden (far end)":20,"rushdown (far end)":21}
relay={"entwash":4,"limlight":7,"silverlode":10,"gladden":12,"rushdown":15}
f1=mint.explain("Reaching the far tributaries costs 4 to 15 budget units of C relay gauges before any measuring",
  mint.compare(relay,label="Cheapest all-C relay chain to nearest site on the reach",unit="cost units",title="Relay entry cost (budget is 66)"),
  mint.compare({"all constraints":0.4403,"no spacing":0.4511,"no relay":0.4577},label="Best min-regime score found (hill climb, 22 s)",
     title="Relay and spacing cost about 0.02 and 0.01",zero=True,fmt=".3f"),
  source="methods/tukey-study/relay.py, relax.py (heuristic, not claimed designs)")
print(f1.save("figures/tukey-relay-cost.png"))
# Fig 2: noise grade in flood
f2=mint.explain("Grade C is nearly blind in flood: 95 C gauges explain 0.59, 95 A gauges 0.94",
  mint.compare({"A":0.9444,"B":0.8667,"C":0.5934},label="Flood explained share, a gauge at all 95 sites",title="Flood: grade matters",fmt=".2f"),
  mint.compare({"A":0.8668,"B":0.8072,"C":0.6641},label="Low explained share, a gauge at all 95 sites",title="Low: grade matters less",fmt=".2f"),
  source="methods/tukey-study/study.py")
print(f2.save("figures/tukey-grade-by-regime.png"))
