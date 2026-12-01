"""
Engine for demographic inference from pairwise coalescence times, e.g. the
times read off inferred ancestral recombination graphs (ARGs).

For every pair of sampled haplotypes and every genomic position the time
of the pair's most recent common ancestor falls in one of a set of time
bins. The data are the counts of these events per pair of sample groups
(population, sampling time), time bin and genome block. The likelihood is
computed by :py:mod:`paircoal` from the exact distribution of the pairwise
coalescence time under the demographic model; it is a composite likelihood
(positions and pairs are not independent), so confidence intervals use the
Godambe (sandwich) information estimated from genome blocks
(``gadma-get_confidence_intervals_for_coalescence``).
"""
import math
import os
import warnings

import numpy as np

from . import Engine, register_engine
from ..models import EpochDemographicModel, CustomDemographicModel
from ..models import Epoch, Split
from ..utils import DiscreteVariable, Variable
from .. import CoalescenceDataHolder, paircoal_available
from .. import matplotlib_available

if paircoal_available:
    import paircoal
    import paircoal.io
if matplotlib_available:
    from matplotlib import pyplot as plt

#: Default bin edges (generations) when counts are computed from tree
#: sequences: 0 and 50 * 1.15^k up to 5e6 generations; the last bin is
#: open-ended.
DEFAULT_BIN_EDGES = [0.0] + [50.0 * 1.15 ** k for k in range(0, 83)]

_DYN = {"Sud": "const", "Lin": "lin", "Exp": "exp"}


class PairCoalEngine(Engine):
    """
    Engine for :py:mod:`paircoal`: composite likelihood of binned pairwise
    coalescence times.

    Models are in physical units: sizes are diploid effective sizes, times
    are in generations and migration rates are per lineage per generation.
    """
    id = "paircoal"
    if paircoal_available:
        base_module = paircoal
    inner_data_type = dict
    supported_models = [EpochDemographicModel, CustomDemographicModel]
    supported_data = [CoalescenceDataHolder, dict]

    can_evaluate = True
    can_draw_model = False
    can_draw_comp = True
    can_simulate = False

    # -- data ---------------------------------------------------------------
    @classmethod
    def _read_data(cls, data_holder):
        """
        Reads counts from a paircoal counts file (.npz) or computes them from
        tree sequences (.trees / .tsz) and a popmap file.

        :returns: dict with keys ``data`` (:class:`paircoal.CoalescenceData`),
            ``populations``, ``sample_sizes``, ``min_bin_time``,
            ``fit_time_scale``, ``count_unit``.
        """
        files = data_holder.filename
        if isinstance(files, str):
            files = [files]
        if len(files) == 1 and files[0].endswith(".npz"):
            data, pops, sizes = paircoal.io.load_counts(files[0])
            if data_holder.coalescence_bin_edges is not None:
                warnings.warn("`Coalescence bin edges` are ignored: the bins "
                              f"of {files[0]} are used.")
            count_unit = float(np.load(files[0]).get("count_unit", 0.0))
        else:
            from paircoal.extract import counts_from_files
            if data_holder.popmap_file is None:
                raise ValueError("A popmap file is required with tree "
                                 "sequences.")
            edges = data_holder.coalescence_bin_edges
            if edges is None:
                edges = DEFAULT_BIN_EDGES
            data, pops, sizes = counts_from_files(
                [[f] for f in files], data_holder.popmap_file, edges,
                populations=data_holder.population_labels,
                block_length=data_holder.block_length,
                count_unit=data_holder.count_unit)
            count_unit = data_holder.count_unit
        labels = data_holder.population_labels
        if labels is not None:
            missing = [p for p in labels if p not in pops]
            if missing:
                raise ValueError(f"Populations {missing} are not in the data "
                                 f"(available: {pops}).")
            keep = [i for i, c in enumerate(data.classes)
                    if c[0] in labels and c[2] in labels]
            data = data.subset(keep)
            sizes = [sizes[pops.index(p)] for p in labels]
            pops = list(labels)
        return {
            "data": data,
            "populations": list(pops),
            "sample_sizes": list(sizes),
            "min_bin_time": float(data_holder.min_bin_time or 0.0),
            "fit_time_scale": bool(data_holder.fit_time_scale),
            "count_unit": count_unit,
        }

    def update_data_holder_with_inner_data(self):
        self.data_holder.population_labels = list(
            self.inner_data["populations"])
        self.data_holder.projections = list(self.inner_data["sample_sizes"])
        self.data_holder.outgroup = None

    # -- model translation --------------------------------------------------
    def _physical_var2value(self, values):
        phys = self.model.translate_values(
            units="physical", values=values, time_in_generations=True,
            rescale_back=False)
        return self.model.var2value(phys)

    def get_demography(self, values):
        """
        Returns :class:`paircoal.Demography` for values of the model
        parameters. Labels of the populations are those of the data.
        """
        if isinstance(self.model, CustomDemographicModel):
            demography = self.model.function(values)
            if not isinstance(demography, paircoal.Demography):
                raise ValueError("Custom model for paircoal engine should "
                                 "return paircoal.Demography.")
            return demography
        assert isinstance(self.model, EpochDemographicModel)
        var2value = self._physical_var2value(values)

        def get(entity):
            return self.model.get_value_from_var2value(var2value, entity)

        labels = self._population_labels()
        if len(labels) != self.model.number_of_populations():
            raise ValueError(f"Model has {self.model.number_of_populations()}"
                             f" populations, data has {len(labels)}.")
        # Forward-time events -> backward-time history. The populations of
        # the model are numbered as in the data at the end; a split moves
        # the last population back into population `pop_to_div`.
        current = list(labels)
        steps = []
        for event in reversed(self.model.events):
            if isinstance(event, Split):
                steps.append(("merge", current[-1], current[event.pop_to_div]))
                current = current[:-1]
            else:
                assert isinstance(event, Epoch)
                steps.append(("epoch", event, list(current)))
        if len(current) != 1:
            raise ValueError("Model has several ancestral populations.")
        d = paircoal.Demography(labels)
        for step in steps:
            if step[0] == "merge":
                d.merge(step[1], into=step[2])
                continue
            event, pops = step[1], step[2]
            T = float(get(event.time_arg))
            if not T > 0:
                continue
            sizes, dyns = {}, {}
            for i, p in enumerate(pops):
                young = float(get(event.size_args[i]))
                dyn = "Sud"
                if event.dyn_args is not None:
                    dyn = get(event.dyn_args[i])
                if dyn == "Sud":
                    sizes[p] = young
                else:
                    sizes[p] = (young, float(get(event.init_size_args[i])))
                    dyns[p] = _DYN[dyn]
            mig = None
            if event.mig_args is not None:
                n = len(pops)
                mig = np.zeros((n, n))
                for i in range(n):
                    for j in range(n):
                        if i != j:
                            mig[i, j] = float(get(event.mig_args[i][j]))
            d.add_epoch(T, sizes=sizes, dynamics=dyns, migration=mig)
        Nanc = float(get(self.model.Nanc_size))
        d.add_epoch(np.inf, sizes={current[0]: Nanc})
        return d

    def _population_labels(self):
        if self.inner_data is not None:
            return list(self.inner_data["populations"])
        return list(self.data_holder.population_labels)

    # -- likelihood ---------------------------------------------------------
    def evaluate(self, values, **options):
        """
        Composite log-likelihood of the data for values of the model
        parameters. Returns None if the values are not valid (e.g. split
        times out of their bounds).
        """
        if self.data is None or self.model is None:
            raise ValueError("Please set data and model for the engine or"
                             " use set_and_evaluate function instead.")
        if not isinstance(self.model, CustomDemographicModel) and \
                not self.fits_linear_constrain(values):
            return None
        inner = self.inner_data
        # values are not valid if the model cannot be built or if a sample
        # is older than its population in the model (ancient samples)
        try:
            demography = self.get_demography(values)
            return paircoal.composite_loglik(
                demography, inner["data"],
                min_bin_time=inner["min_bin_time"],
                fit_time_scale=inner["fit_time_scale"])
        except ValueError:
            return None

    def get_time_scale(self, values):
        """Fitted log factor of the time scale (0 if it is not fitted)."""
        inner = self.inner_data
        _, info = paircoal.composite_loglik(
            self.get_demography(values), inner["data"],
            min_bin_time=inner["min_bin_time"],
            fit_time_scale=inner["fit_time_scale"], return_details=True)
        return info["time_scale_log"]

    def _continuous_indices(self):
        return [i for i, v in enumerate(self.model.variables)
                if not isinstance(v, DiscreteVariable)]

    def godambe(self, values, eps=1e-4):
        """
        Godambe (sandwich) covariance of the continuous parameters at
        ``values`` from the genome blocks of the data. Derivatives are taken
        with respect to the logarithms of the parameters (all of them are
        positive), so the covariance is for log-parameters.
        """
        from paircoal.uncertainty import godambe
        values = list(values)
        idx = self._continuous_indices()
        x0 = np.log([values[i] for i in idx])
        inner = self.inner_data

        def pred_fn(x):
            vals = list(values)
            for k, i in enumerate(idx):
                vals[i] = float(np.exp(x[k]))
            return paircoal.predict(self.get_demography(vals), inner["data"])

        keep = paircoal.kept_bins(inner["data"].edges, inner["min_bin_time"])
        delta = self.get_time_scale(values) if inner["fit_time_scale"] \
            else None
        return godambe(pred_fn, x0, inner["data"].block_counts, keep,
                       step=eps, edges=inner["data"].edges, time_scale=delta)

    def polish(self, values, maxiter=20000):
        """
        Maximizes the likelihood from ``values`` with tight tolerances
        (L-BFGS-B on the logarithms of the continuous parameters, within
        their domains). The composite log-likelihood is large in absolute
        value, so optimizers with default tolerances can stop slightly
        before the maximum. Discrete parameters (dynamics) and parameters
        equal to 0 are kept fixed.

        :returns: (values, log-likelihood); the given values and their
            log-likelihood if no improvement is found.
        """
        from scipy.optimize import minimize
        values = list(values)
        y0 = self.evaluate(values)
        if y0 is None:
            return values, y0
        variables = self.model.variables
        idx = [i for i in self._continuous_indices() if values[i] > 0]
        if not idx:
            return values, y0
        x0 = np.log([values[i] for i in idx])
        bounds = []
        for k, i in enumerate(idx):
            lo, hi = variables[i].domain
            lo = math.log(lo) if lo > 0 else x0[k] - 20.0
            bounds.append((lo, math.log(hi)))
        scale = max(abs(y0), 1.0)

        def negll(x):
            vals = list(values)
            for k, i in enumerate(idx):
                vals[i] = float(np.exp(x[k]))
            y = self.evaluate(vals)
            return np.inf if y is None else -y / scale

        res = minimize(negll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": maxiter, "ftol": 1e-15,
                                "gtol": 1e-12})
        if not np.isfinite(res.fun) or -res.fun * scale <= y0:
            return values, y0
        new = list(values)
        for k, i in enumerate(idx):
            new[i] = float(np.exp(res.x[k]))
        return new, self.evaluate(new)

    def get_claic_component(self, x0, boots=None, *args, **kwargs):
        """
        tr(J H^-1) of the composite likelihood, estimated from the genome
        blocks of the data (bootstrap data are not needed and ignored).
        """
        from paircoal.uncertainty import claic_penalty
        if self.inner_data["data"].n_blocks < 2:
            return None
        try:
            res = self.godambe(x0)
        except Exception:
            return None
        return claic_penalty(res)

    def get_N_ancestral(self, values, *args):
        if isinstance(self.model, CustomDemographicModel):
            var2value = self.model.var2value(values)
            for var in var2value:
                if var.name == "Nanc":
                    return var2value[var]
            if getattr(self.model, "fixed_anc_size", None) is not None:
                return self.model.fixed_anc_size
            return None
        var2value = self._physical_var2value(values)
        return self.model.get_value_from_var2value(var2value,
                                                   self.model.Nanc_size)

    # -- plots and code -----------------------------------------------------
    def draw_data_comp_plot(self, values, save_file=None, vmin=None):
        """
        Observed and expected proportions of pairwise coalescence times in
        each time bin, one panel per pair of sample groups.
        """
        inner = self.inner_data
        data = inner["data"]
        _, info = paircoal.composite_loglik(
            self.get_demography(values), data,
            min_bin_time=inner["min_bin_time"],
            fit_time_scale=inner["fit_time_scale"], return_details=True)
        pred = info["pred"]
        if info["time_scale_log"] != 0.0:
            pred = pred @ paircoal.rebin_operator(
                data.edges, info["time_scale_log"]).T
        keep = info["keep"]
        e = data.edges[:-1]
        width = np.diff(data.edges)
        width[-1] = width[-2] if len(width) > 1 else 1.0
        mid = e + width / 2
        C = len(data.classes)
        ncol = min(3, C)
        nrow = int(math.ceil(C / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow),
                                 squeeze=False)
        for c, (pa, ta, pb, tb) in enumerate(data.classes):
            ax = axes[c // ncol][c % ncol]
            obs = data.counts[c, keep] / data.counts[c, keep].sum()
            exp = pred[c, keep] / pred[c, keep].sum()
            ax.plot(mid[keep], obs / width[keep], "o", ms=3, label="data")
            ax.plot(mid[keep], exp / width[keep], "-", label="model")
            ax.set_xscale("log")
            ax.set_yscale("log")
            lab_a = pa if ta == 0 else f"{pa} ({ta:g})"
            lab_b = pb if tb == 0 else f"{pb} ({tb:g})"
            ax.set_title(f"{lab_a} - {lab_b}", fontsize=9)
            ax.set_xlabel("generations ago")
        for k in range(C, nrow * ncol):
            axes[k // ncol][k % ncol].axis("off")
        axes[0][0].set_ylabel("density of coalescence time")
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        if save_file is None:
            plt.show()
        else:
            fig.savefig(save_file)
        return fig

    def generate_code(self, values, filename=None, *args, nanc=None,
                      gen_time=None, gen_time_units="years"):
        """
        Generates a stand-alone Python script with the model as a function
        of its parameters (physical units, times in generations) that
        returns :class:`paircoal.Demography` and evaluates the composite
        log-likelihood of the data.
        """
        if self.data_holder is None:
            raise AttributeError("Engine was initialized with inner "
                                 "data. Need gadma.DataHolder for "
                                 "generation of code.")
        if filename is not None and not filename.endswith(".py"):
            filename = filename + ".py"
        if self.inner_data is None:
            # GADMA gives only the data holder to engines that generate code
            self.inner_data = self._read_data(self.data_holder)
        data_file = self._counts_file_for_code(filename)
        code = _print_code(self, values, data_file)
        if filename is None:
            return code
        with open(filename, "w") as f:
            f.write(code)

    def _counts_file_for_code(self, filename):
        files = self.data_holder.filename
        if isinstance(files, str):
            files = [files]
        if len(files) == 1 and files[0].endswith(".npz"):
            # load_data() of the code keeps only the populations of the model
            return os.path.abspath(files[0])
        if filename is None:
            return "paircoal_counts.npz"
        # counts computed from tree sequences are saved next to the code
        path = os.path.join(os.path.dirname(os.path.abspath(filename)),
                            "paircoal_counts.npz")
        if not os.path.exists(path):
            inner = self.inner_data
            paircoal.io.save_counts(path, inner["data"], inner["populations"],
                                    inner["sample_sizes"],
                                    inner.get("count_unit", 0.0))
        return path


def _expr(entity, var2value):
    """Python expression of an entity of the model."""
    if isinstance(entity, Variable):
        if isinstance(entity, DiscreteVariable):
            return repr(var2value[entity])
        return entity.name
    if hasattr(entity, "name") and hasattr(entity, "variables"):
        return f"({entity.name})"
    return repr(entity)


def _print_code(engine, values, data_file):
    model = engine.model
    inner = engine.inner_data
    pops = engine._population_labels()
    lines = [
        "import numpy as np",
        "import paircoal",
        "import paircoal.io",
        "",
    ]
    variables = [v for v in model.variables
                 if not isinstance(v, DiscreteVariable)]
    if isinstance(model, CustomDemographicModel):
        func = model.function
        src = getattr(getattr(func, "__code__", None), "co_filename", None)
        lines += [
            "# Custom model: function that returns paircoal.Demography",
            f"# (defined in {src})",
            "import importlib.util",
            f"_spec = importlib.util.spec_from_file_location("
            f"'custom_model', {src!r})",
            "_mod = importlib.util.module_from_spec(_spec)",
            "_spec.loader.exec_module(_mod)",
            f"model_func = _mod.{func.__name__}",
            "",
        ]
        var2value = model.var2value(values)
        p0 = [var2value[v] for v in variables]
    else:
        var2value_phys = engine._physical_var2value(values)
        phys = [var2value_phys[v] for v in variables]
        p0 = phys
        lines.append("def model_func(params):")
        lines.append('    """Parameters in physical units: diploid sizes, '
                     'times in generations,')
        lines.append('    migration rates per lineage per generation."""')
        if variables:
            names = ", ".join(v.name for v in variables)
            lines.append(f"    {names}{',' if len(variables) == 1 else ''}"
                         " = params")
        demography_lines = _print_demography(engine, var2value_phys, pops)
        lines += ["    " + ln for ln in demography_lines]
        lines.append("    return d")
        lines.append("")
    lines += [
        f"par_labels = {[v.name for v in variables]!r}",
        f"popt = {[float(x) for x in p0]!r}",
        f"data_file = {data_file!r}",
        f"min_bin_time = {inner['min_bin_time']!r}",
        f"fit_time_scale = {inner['fit_time_scale']!r}",
        "",
        "",
        "def load_data():",
        "    data, pops, sizes = paircoal.io.load_counts(data_file)",
        f"    keep = [i for i, c in enumerate(data.classes)"
        f" if c[0] in {pops!r} and c[2] in {pops!r}]",
        "    return data.subset(keep)",
        "",
        "",
        "if __name__ == '__main__':",
        "    data = load_data()",
        "    ll, info = paircoal.composite_loglik(",
        "        model_func(popt), data, min_bin_time=min_bin_time,",
        "        fit_time_scale=fit_time_scale, return_details=True)",
        "    print('Model: composite log-likelihood = %.4f' % ll)",
        "    if fit_time_scale:",
        "        print('Fitted log factor of the time scale: %.4f'"
        " % info['time_scale_log'])",
        "",
    ]
    return "\n".join(lines)


def _print_demography(engine, var2value, labels):
    """Lines of code that build ``d`` (paircoal.Demography) with the
    parameters of the model as names."""
    model = engine.model

    def val(entity):
        return model.get_value_from_var2value(var2value, entity)

    out = [f"d = paircoal.Demography({list(labels)!r})"]
    current = list(labels)
    steps = []
    for event in reversed(model.events):
        if isinstance(event, Split):
            steps.append(("merge", current[-1], current[event.pop_to_div]))
            current = current[:-1]
        else:
            steps.append(("epoch", event, list(current)))
    for step in steps:
        if step[0] == "merge":
            out.append(f"d.merge({step[1]!r}, into={step[2]!r})")
            continue
        event, pops = step[1], step[2]
        sizes, dyns = [], []
        for i, p in enumerate(pops):
            young = _expr(event.size_args[i], var2value)
            dyn = "Sud" if event.dyn_args is None else \
                val(event.dyn_args[i])
            if dyn == "Sud":
                sizes.append(f"{p!r}: {young}")
            else:
                old = _expr(event.init_size_args[i], var2value)
                sizes.append(f"{p!r}: ({young}, {old})")
                dyns.append(f"{p!r}: {_DYN[dyn]!r}")
        mig = []
        if event.mig_args is not None:
            for i, a in enumerate(pops):
                for j, b in enumerate(pops):
                    if i != j:
                        m = event.mig_args[i][j]
                        if isinstance(m, (int, float)) and m == 0:
                            continue
                        mig.append(f"({a!r}, {b!r}): "
                                   f"{_expr(m, var2value)}")
        T = _expr(event.time_arg, var2value)
        args = [T, "sizes={" + ", ".join(sizes) + "}"]
        if dyns:
            args.append("dynamics={" + ", ".join(dyns) + "}")
        if mig:
            args.append("migration={" + ", ".join(mig) + "}")
        out.append(f"if {T} > 0:")
        out.append(f"    d.add_epoch({', '.join(args)})")
    out.append(f"d.add_epoch(np.inf, sizes={{{current[0]!r}: "
               f"{_expr(model.Nanc_size, var2value)}}})")
    return out


if paircoal_available:
    register_engine(PairCoalEngine)
