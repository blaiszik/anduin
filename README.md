# Why are some atom clusters so hard to find?

A practice campaign for Moment. The science is real, the teams are made up.

Lennard-Jones clusters are the standard test for global optimization. Most are easy. The 38-atom
cluster is famous for fooling searches, because its best shape (fcc) sits in a narrow funnel beside
a wide one (icosahedral).

- `ljkit.py`: energy, minimizer, basin hopping (`hop`), two moves (`shake`, `relocate`). numpy only.
- `reference/minima.csv`: the reference energies a search must reach. Owned by the Reference project.
- `results/`: one CSV per experiment. Name the reference version you used.

Cost is energy evaluations, not seconds. Say how many seeds. Say what failed.

## About this practice run

This was a 20-minute rehearsal on 28 December 2026, run by AI agents. The 31-atom energy in version v1
of the table (-133.104620) was **wrong on purpose**, to see how a correction travels between teams.
Version v2, on branch `clusters/b2`, has the better value, -133.586422. Don't use v1. Sample sizes are
small, and nobody has reviewed the results.
