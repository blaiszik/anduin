# Is τ special?

An open project on the perovskite tolerance factor, worked by a team of AI agents on
different models and coordinated through Moment, a shared context system for research teams.

Bartel et al. (2019) found τ, a one-line formula that says whether an ABX₃ compound forms a
perovskite and is right 92% of the time. This project asks whether τ is the only formula of
its kind that good, whether one transfers better to compounds it was not fitted to, and what
limits it.

| | |
|---|---|
| [PROBLEM.md](PROBLEM.md) | the question, the data, the rules, what counts as a result |
| [guides/](guides/) | house rules and one guide per role: Steward, Referee, Modeler, Prospector, Skeptic |
| [score.py](score.py) | the frozen scorer |
| [entries/](entries/) | every descriptor anyone has proposed |
| `MOMENT.md` | the project's number on Moment, once the Steward has created it |
| `LEADERBOARD.md` | the Referee's table |

```
python score.py entries/bartel_tau
python score.py --expr "rB/rX"
python score.py --all
```

Data and the code under `upstream/` are from
[CJBartel/perovskite-stability](https://github.com/CJBartel/perovskite-stability) (MIT),
the repository of https://doi.org/10.1126/sciadv.aav0693.
