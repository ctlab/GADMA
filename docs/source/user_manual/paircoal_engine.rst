.. _paircoal_engine:

paircoal engine: inference from pairwise coalescence times
==========================================================

.. admonition:: Related options

    * ``Input data`` - tree sequences followed by a popmap file, or a
      paircoal counts file (``.npz``).
    * ``Coalescence bin edges`` - time bins (generations) for tree sequences.
    * ``Min bin time`` - bins that start earlier are left out of the
      likelihood.
    * ``Fit time scale`` - fit a common stretch of all coalescence times.
    * ``Block length`` - genome blocks (bp) for CLAIC and confidence
      intervals.
    * ``Polish estimates`` - final maximization with tight tolerances.

The ``paircoal`` engine infers demographic history from *pairwise
coalescence times*: for every pair of sampled haplotypes and every position
of the genome, the time of the pair's most recent common ancestor. These
times are read off tree sequences, e.g. ancestral recombination graphs
(ARGs) inferred with SINGER, Relate or tsinfer + tsdate. Models with
structure (up to three populations) and custom models can be used, with
linear and exponential size changes, asymmetric migration and samples of
different ages (ancient samples).

The engine requires the `paircoal <https://github.com/ras-nielsen/paircoal>`__
package, and ``tskit`` (version 0.6 or later) to read tree sequences:

.. code-block:: console

    $ pip install git+https://github.com/ras-nielsen/paircoal "tskit>=0.6"

.. code-block:: none

    # param file
    Engine : paircoal
    Input data : chr1.trees, chr2.trees, chr3.trees, popmap
    Initial structure : 1,1
    Final structure : 1,1
    # leave out coalescence times younger than 1000 generations
    Min bin time : 1000

Data
----

The data are the counts of how often the coalescence time of a pair of
haplotypes falls into each time bin along the genome. They are totals over
all pairs of haplotypes from two *sample groups* (a population together
with a sampling time), so pairs of sample groups with more haplotype pairs
contribute more to the likelihood.

Tree sequences (``.trees``, or ``.tsz`` with ``tszip``), one per chromosome,
are followed by a popmap file with the name of each individual and its
population. Times of nodes must be in generations; samples with time
greater than 0 are ancient samples. Alternatively, counts prepared with the
``paircoal`` package can be given as a ``.npz`` file; this is the way to use
several posterior samples of an inferred ARG. See :ref:`the formats
<coal_data_format>`.

An ancient sample must belong to a population that exists at its sampling
time. Going back in time, at a split the newer population merges into the
population it split from, which keeps its label; parameter values for
which a sample is older than its population are skipped.

``Coalescence bin edges`` sets the time bins (generations) for tree
sequences; the last bin is open-ended. By default the edges are 0 and
50 x 1.15^k generations up to about 5 million generations. ``Min bin time``
leaves out all bins that start earlier than the given time; the likelihood
is then conditional on the remaining bins. Use it when recent coalescence
times are unreliable, as is often the case for inferred ARGs.

Model and units
---------------

The engine works in physical units: sizes are diploid effective sizes,
times are in generations, and migration rates are the fraction of a
population made of migrants each generation. Mutation rate and sequence
length are not needed. ``Ancestral size as parameter`` is set to ``True``
automatically. ``Selection``, ``Dominance``, ``Inbreeding`` and ``Ancestral
state misid error`` are not supported. The expected distribution of
coalescence times is computed exactly for each pair of sample groups.

A custom model is a Python function that takes the parameter values and
returns ``paircoal.Demography``, with the population labels of the data:

.. code-block:: python

    import numpy as np
    import paircoal


    def model_func(params):
        Nanc, N1, N2_now, N2_split, T, m12, m21 = params
        d = paircoal.Demography(["pop1", "pop2"])
        # from the present back to the split at time T; pop2 grows
        # exponentially from N2_split to N2_now
        d.add_epoch(T, sizes={"pop1": N1, "pop2": (N2_now, N2_split)},
                    dynamics={"pop2": "exp"},
                    migration={("pop1", "pop2"): m12, ("pop2", "pop1"): m21})
        d.merge("pop2", into="pop1")    # the split, seen backward in time
        d.add_epoch(np.inf, sizes={"pop1": Nanc})
        return d

``migration[(a, b)]`` is the fraction of ``a`` made of migrants from ``b``,
as ``m_ab`` in models with structure. The first letter of a parameter name
gives its type (``n`` size, ``t`` time, ``m`` migration):

.. code-block:: none

    Custom filename : model.py
    Lower bound : [100, 100, 100, 100, 1, 0, 0]
    Upper bound : [1e6, 1e6, 1e6, 1e6, 1e5, 1e-2, 1e-2]
    Parameter identifiers : [Nanc, N1, N2_now, N2_split, T, m12, m21]

With ``Fit time scale : True`` a common stretch of all coalescence times by
a factor e^delta is fitted, e.g. caused by an error in the mutation rate
used to date the ARG. It has a normal prior with standard deviation
log(1.15) and is only weakly identified, as it is confounded with the scale
of all sizes and times.

Output, CLAIC and confidence intervals
--------------------------------------

The composite log-likelihood is large in absolute value, and the local
search of GADMA can stop slightly before the maximum (in our simulations by
less than half a standard error). With ``Polish estimates : True`` each run
ends with a maximization with tight tolerances.

The data comparison plot shows observed and expected densities of
coalescence times for each pair of sample groups. ``*_paircoal_code.py``
contains the model as a Python function and evaluates the likelihood.

The log-likelihood is a *composite likelihood*: positions and pairs are
treated as independent, which they are not. Its maximum gives good
estimates, but its curvature overstates their precision. Therefore AIC is
not reported; models are compared with CLAIC, computed from the genome
blocks of the data (no bootstrap needed), and confidence intervals use the
Godambe (sandwich) information, see :ref:`confidence intervals
<ci_paircoal>`.

Genome blocks are windows of ``Block length`` bp (default 5 Mb). They must
be long enough to be nearly independent: long stretches of the genome share
recent coalescences, and too short blocks give too narrow intervals for
recent sizes and migration rates. In simulations of a 1-Gb genome (two
populations, 20 replicates), 95% intervals contained the true values in 86%
of cases with 1-Mb blocks, 93% with 5-Mb blocks and 94% with 10-Mb blocks.
There should be at least about 50 blocks.
