.. _coal_data_format:

Pairwise coalescence times
==========================

These formats are used by the ``paircoal`` engine only (see
:ref:`paircoal engine <paircoal_engine>`).

Tree sequences
--------------

Tree sequences in ``tskit`` format (``.trees``, or ``.tsz`` compressed with
``tszip``), one file per chromosome, followed by a popmap file:

.. code-block:: none

    Input data : chr1.trees, chr2.trees, popmap

.. code-block:: console

    $ gadma --input chr1.trees,chr2.trees,popmap -o out_dir

The popmap file has two columns separated by spaces or tabs, the name of an
individual and its population; lines starting with ``#`` are ignored:

.. code-block:: none

    sample_1    pop1
    sample_2    pop1
    sample_3    pop2

Individuals of the tree sequence are named by the ``name`` field of their
metadata or, if there is none, ``tsk_0``, ``tsk_1``, ... Times of nodes must
be in generations. Ancient samples are the sample nodes with time greater
than 0.

The counts are computed when GADMA reads the data (options ``Coalescence bin
edges`` and ``Block length``) and are saved to ``paircoal_counts.npz`` in the
output directory.

paircoal counts file
--------------------

A ``.npz`` file (``numpy.savez``) written by ``paircoal.io.save_counts``:

.. list-table::
   :header-rows: 1

   * - Array
     - Shape
     - Content
   * - ``counts``
     - (C, B, G)
     - counts for C pairs of sample groups, B time bins and G genome blocks
   * - ``bin_edges``
     - (B + 1,)
     - bin edges in generations, starting at 0 and ending with ``inf``
   * - ``class_pop_a``, ``class_pop_b``
     - (C,)
     - populations of the two sample groups of each pair
   * - ``class_time_a``, ``class_time_b``
     - (C,)
     - sampling times (generations) of the two sample groups of each pair
   * - ``populations``
     - (K,)
     - population labels
   * - ``sample_sizes``
     - (K,)
     - number of sampled haplotypes of each population
   * - ``count_unit``
     - ()
     - number of base pairs that one count stands for
   * - ``draw_counts`` (optional)
     - (D, C, B, G)
     - counts of each of D posterior samples of an inferred ARG;
       ``counts`` is their sum

A sample group is a population together with a sampling time. ``counts[c, b,
g]`` is the total length of sequence in genome block ``g``, summed over all
pairs of haplotypes with one haplotype in each sample group of pair ``c``,
over which the pair's coalescence time is in bin ``b``, divided by
``count_unit``.

Counts from several posterior samples of an ARG, from several chromosomes,
or from files in other formats can be prepared with the ``paircoal``
package. If every chromosome has the same number of posterior samples,
the counts of each sample are kept in ``draw_counts`` (sample d of every
chromosome together) and are used for confidence intervals by Rubin's
rules:

.. code-block:: python

    import paircoal.io
    from paircoal.extract import counts_from_files

    edges = [0.0] + [50.0 * 1.15 ** k for k in range(83)]
    # one inner list per chromosome; posterior samples are summed
    data, pops, sizes = counts_from_files(
        [["chr1_s0.trees", "chr1_s1.trees"], ["chr2_s0.trees", "chr2_s1.trees"]],
        "popmap", edges, block_length=5e6)
    paircoal.io.save_counts("counts.npz", data, pops, sizes, count_unit=1e4)

Bins and the minimum bin time are described in :ref:`paircoal engine
<paircoal_engine>`.
