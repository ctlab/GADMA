from ..utils import check_file_existence, ensure_file_existence


class DataHolder(object):
    """
    Class for data holding.

    : param filename: name of file with data
    : param outgroup: information if there is outgroup in data
    : type outgroup: bool
    : params pop_labels: labels of populations in data
    : param seq_len: length of sequence that was used to build data
    """
    def __init__(self, filename, projections,
                 outgroup, population_labels, sequence_length):
        self.data = None
        self.filename = filename
        self.projections = projections
        self.outgroup = outgroup
        self.population_labels = population_labels
        self.sequence_length = sequence_length

        if self.filename is not None and check_file_existence(self.filename):
            self.filename = ensure_file_existence(self.filename)

    def get_total_sequence_length(self):
        """
        Returns total sequence length as it could be a dict for each chrom.
        """
        if isinstance(self.sequence_length, dict):
            return sum(self.sequence_length.values())
        return self.sequence_length


class SFSDataHolder(DataHolder):
    """
    Class for SFS and fastsimcoal2 data holding.
    if any parameter is None then it will be taken from the file (for SFS data)

     Possible extensions for fastsimcoal2 data:
     _DAFpop0.obs - single sample, derived allele (unfolded spectrum)
     _MAFpop0.obs - single sample, minor allele (folded spectrum)
     _jointDAFpop1_0.obs - two samples unfolded
     _jointMAFpop1_0.obs - two samples folded
     _DSFS.obs - multidimensional SFS for derived allele
     _MSFS.obs - multidimensional SFS for minor allele

    """
    def __init__(self, sfs_file, projections=None, outgroup=None,
                 population_labels=None, sequence_length=None,
                 non_ascertained_pops=None):
        super(SFSDataHolder, self).__init__(
            filename=sfs_file,
            projections=projections,
            outgroup=outgroup,
            population_labels=population_labels,
            sequence_length=sequence_length
        )
        # special attribute for momi engine
        self.non_ascertained_pops = non_ascertained_pops


class VCFDataHolder(DataHolder):
    """
    Class for VCF data holding.
    """
    def __init__(self, vcf_file, popmap_file, projections=None, outgroup=None,
                 population_labels=None, sequence_length=None,
                 recombination_maps=None,  # ld_kwargs=None,
                 # output_directory=None, region_len=None,
                 bed_files_dir=None,
                 preprocessed_data=None):
        super(VCFDataHolder, self).__init__(
            filename=vcf_file,
            projections=projections,
            outgroup=outgroup,
            population_labels=population_labels,
            sequence_length=sequence_length
        )
        self.popmap_file = popmap_file
        self.recombination_maps = recombination_maps
        # self.ld_kwargs = ld_kwargs
        # self.output_directory = output_directory
        # self.region_len = region_len
        self.bed_files_dir = bed_files_dir
        self.preprocessed_data = preprocessed_data


TREE_SEQUENCE_EXTENSIONS = (".trees", ".tsz", ".ts")


def is_tree_sequence_file(filename):
    return str(filename).strip().lower().endswith(TREE_SEQUENCE_EXTENSIONS)


class CoalescenceDataHolder(DataHolder):
    """
    Holder of pairwise coalescence-time data for the ``paircoal`` engine.

    :param filename: paircoal counts file (``.npz``) or list of tree
        sequence files (``.trees``/``.tsz``), one per chromosome.
    :param popmap_file: file with two columns (sample name, population);
        required for tree sequences.
    :param coalescence_bin_edges: bin edges in generations (starting at 0)
        for counts computed from tree sequences.
    :param min_bin_time: bins that start before this time (generations)
        are left out of the likelihood, which is then conditional on the
        remaining bins.
    :param fit_time_scale: if True, a common stretch of all coalescence
        times (e.g. from an error in the mutation rate used to date the
        ARG) is fitted inside each evaluation.
    :param block_length: length (bp) of the genome blocks used for
        uncertainty estimates, for tree sequences.
    :param count_unit: number of base pairs one count stands for, for
        tree sequences.
    """
    def __init__(self, filename, popmap_file=None, projections=None,
                 outgroup=None, population_labels=None, sequence_length=None,
                 coalescence_bin_edges=None, min_bin_time=0.0,
                 fit_time_scale=False, block_length=5e6, count_unit=1e4):
        if isinstance(filename, (list, tuple)) and len(filename) == 1:
            filename = filename[0]
        super(CoalescenceDataHolder, self).__init__(
            filename=filename if isinstance(filename, str) else None,
            projections=projections,
            outgroup=outgroup,
            population_labels=population_labels,
            sequence_length=sequence_length,
        )
        if not isinstance(filename, str):
            self.filename = [ensure_file_existence(f) for f in filename]
        self.popmap_file = popmap_file
        self.coalescence_bin_edges = coalescence_bin_edges
        self.min_bin_time = min_bin_time
        self.fit_time_scale = fit_time_scale
        self.block_length = block_length
        self.count_unit = count_unit
