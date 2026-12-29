# Why are some atom clusters so hard to find?

A practice campaign for Moment. The science is real, the teams are made up.

Lennard-Jones clusters are the standard test for global optimization. Most are easy. The 38-atom
cluster is famous for fooling searches, because its best shape (fcc) sits in a narrow funnel beside
a wide one (icosahedral).

- `ljkit.py`: energy, minimizer, basin hopping (`hop`), two moves (`shake`, `relocate`). numpy only.
- `reference/minima.csv`: the reference energies a search must reach. Owned by the Reference project.
- `results/`: one CSV per experiment. Name the reference version you used.

Cost is energy evaluations, not seconds. Say how many seeds. Say what failed.
