"""Simulates the example data with msprime: true genealogies (tree
sequences) of 10 diploid individuals from each of two populations,
5 chromosomes of 20 Mb.

Model: ancestral size 10,000; split 3,000 generations ago; pop1 has
constant size 20,000; pop2 grows exponentially from 2,000 (at the split) to
30,000 (now); each generation 5e-5 of pop1 are migrants from pop2 and
2e-4 of pop2 are migrants from pop1.
"""
import numpy as np
import msprime

dem = msprime.Demography()
dem.add_population(name="pop1", initial_size=2e4)
dem.add_population(name="pop2", initial_size=3e4,
                   growth_rate=np.log(3e4 / 2e3) / 3000)
dem.add_population(name="anc", initial_size=1e4)
# msprime: rate at which lineages move from source to dest backwards in time
dem.set_migration_rate(source="pop1", dest="pop2", rate=5e-5)
dem.set_migration_rate(source="pop2", dest="pop1", rate=2e-4)
dem.add_population_split(time=3000, derived=["pop1", "pop2"],
                         ancestral="anc")

for c in range(1, 6):
    ts = msprime.sim_ancestry({"pop1": 10, "pop2": 10}, demography=dem,
                              sequence_length=2e7, recombination_rate=1e-8,
                              random_seed=c)
    ts.dump(f"chr{c}.trees")

with open("popmap", "w") as f:
    for i in range(20):
        f.write(f"tsk_{i}\t{'pop1' if i < 10 else 'pop2'}\n")
