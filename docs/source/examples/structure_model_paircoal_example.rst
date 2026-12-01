Inference from pairwise coalescence times (paircoal engine)
===========================================================

The example is in the directory ``examples/structure_model_paircoal`` of the
GADMA repository. It infers the history of two populations (split,
exponential growth of one population, asymmetric migration) from their
genealogies with the :ref:`paircoal engine <paircoal_engine>`.

1. Simulate the data, true genealogies of 10 diploid individuals from each
   population on 5 chromosomes of 20 Mb (requires ``msprime``):

   .. code-block:: console

       $ python simulate_data.py

2. Run GADMA with the param file of the example:

   .. literalinclude:: ../../../examples/structure_model_paircoal/params

   .. code-block:: console

       $ gadma -p params

3. Get confidence intervals for the best model:

   .. code-block:: console

       $ gadma-get_confidence_intervals_for_coalescence gadma_result/best_logLL_model_paircoal_code.py
