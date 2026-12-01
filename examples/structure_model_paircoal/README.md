# Demographic inference from pairwise coalescence times (paircoal engine)

This example infers the history of two populations from their genealogies
with the `paircoal` engine. The data are true genealogies simulated with
msprime; with real data they would be ARGs inferred from sequences
(e.g. with SINGER, Relate or tsinfer + tsdate).

Requirements: `pip install git+https://github.com/ras-nielsen/paircoal "tskit>=0.6" msprime`

1. Simulate the data (5 tree sequences and a popmap file, ~15 s):

       python simulate_data.py

   True model: ancestral size 10,000; split 3,000 generations ago; `pop1`
   constant size 20,000; `pop2` grows exponentially from 2,000 at the split
   to 30,000 now; 5e-5 of `pop1` and 2e-4 of `pop2` are migrants from the
   other population each generation.

2. Run GADMA (a few minutes):

       gadma -p params

   Sizes in the output are diploid effective sizes, times are in
   generations and migration rates are per generation (`m1_12`: fraction of
   `pop1` made of migrants from `pop2`).

3. Confidence intervals for the best model:

       gadma-get_confidence_intervals_for_coalescence gadma_result/best_logLL_model_paircoal_code.py

See the documentation of the engine:
https://gadma.readthedocs.io/en/latest/user_manual/paircoal_engine.html
