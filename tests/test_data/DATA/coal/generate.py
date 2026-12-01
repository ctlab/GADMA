"""Generates the small test data for the paircoal engine (msprime truth
trees of a two-population model and the corresponding counts file)."""
import numpy as np
import msprime
import paircoal.io
from paircoal.extract import counts_from_files

dem = msprime.Demography()
dem.add_population(name="pop0", initial_size=2e4)
dem.add_population(name="pop1", initial_size=3e4,
                   growth_rate=np.log(3e4 / 2e3) / 3000)
dem.add_population(name="anc", initial_size=1e4)
dem.set_migration_rate(source="pop0", dest="pop1", rate=5e-5)
dem.set_migration_rate(source="pop1", dest="pop0", rate=2e-4)
dem.add_population_split(time=3000, derived=["pop0", "pop1"],
                         ancestral="anc")
for c in range(2):
    ts = msprime.sim_ancestry({"pop0": 4, "pop1": 4}, demography=dem,
                              sequence_length=2e6, recombination_rate=1e-8,
                              random_seed=c + 1)
    ts.dump(f"chr{c + 1}.trees")
with open("popmap", "w") as f:
    for i in range(8):
        f.write(f"tsk_{i}\tpop{0 if i < 4 else 1}\n")
edges = [0.0] + [100.0 * 1.3 ** k for k in range(30)]
data, pops, sizes = counts_from_files([["chr1.trees"], ["chr2.trees"]],
                                      "popmap", edges, block_length=5e5)
paircoal.io.save_counts("counts.npz", data, pops, sizes, count_unit=1e4)
np.savetxt("bin_edges.txt", edges)
