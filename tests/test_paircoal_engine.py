import copy
import os
import shutil
import sys
import unittest

import numpy as np
import pytest

import gadma
from gadma import StructureDemographicModel, CoalescenceDataHolder
from gadma import get_engine
from gadma.cli import SettingsStorage
from gadma.utils import DiscreteVariable

DATA_PATH = os.path.join(os.path.dirname(__file__), "test_data", "DATA",
                         "coal")
COUNTS = os.path.join(DATA_PATH, "counts.npz")
TREES = [os.path.join(DATA_PATH, f"chr{i}.trees") for i in (1, 2)]
POPMAP = os.path.join(DATA_PATH, "popmap")
EDGES = list(np.loadtxt(os.path.join(DATA_PATH, "bin_edges.txt")))

needs_paircoal = pytest.mark.skipif(not gadma.paircoal_available,
                                    reason="paircoal is not installed")
needs_tskit = pytest.mark.skipif(not gadma.tskit_available,
                                 reason="tskit >= 0.6 is not installed")

# truth of the test data, in genetic units with Nanc = 1e4
TRUTH = [1e4, 2.0, 0.2, 0.15, 2.0, 3.0, "Sud", "Exp", 1.0, 4.0]


def get_model():
    return StructureDemographicModel(
        [1, 1], [1, 1], has_migs=True, has_sels=False, has_dom=False,
        has_dyns=True, sym_migs=False, frac_split=False, has_p_misid=False,
        has_anc_size=True)


@needs_paircoal
class TestPairCoalEngine(unittest.TestCase):

    def get_engine(self, data_holder=None):
        engine = get_engine("paircoal")
        engine.model = get_model()
        engine.data = data_holder or CoalescenceDataHolder(COUNTS)
        return engine

    def test_read_counts_file(self):
        engine = self.get_engine()
        self.assertEqual(engine.data_holder.population_labels,
                         ["pop0", "pop1"])
        self.assertEqual(engine.data_holder.projections, [8, 8])
        self.assertEqual(len(engine.inner_data["data"].classes), 3)

    @needs_tskit
    def test_read_tree_sequences_equal_to_counts_file(self):
        holder = CoalescenceDataHolder(TREES, popmap_file=POPMAP,
                                       coalescence_bin_edges=EDGES,
                                       block_length=5e5)
        from_trees = self.get_engine(holder).inner_data["data"]
        from_file = self.get_engine().inner_data["data"]
        np.testing.assert_allclose(from_trees.block_counts,
                                   from_file.block_counts)
        self.assertEqual(from_trees.classes, from_file.classes)

    def test_translation_equals_hand_built_model(self):
        import paircoal
        engine = self.get_engine()
        d = paircoal.Demography(["pop0", "pop1"])
        d.add_epoch(3000, sizes={"pop0": 2e4, "pop1": (3e4, 2e3)},
                    dynamics={"pop1": "exp"},
                    migration={("pop0", "pop1"): 5e-5,
                               ("pop1", "pop0"): 2e-4})
        d.merge("pop1", into="pop0")
        d.add_epoch(np.inf, sizes={"pop0": 1e4})
        expected = paircoal.composite_loglik(d, engine.inner_data["data"])
        self.assertAlmostEqual(engine.evaluate(TRUTH), expected, places=6)

    def test_likelihood_lower_away_from_truth(self):
        engine = self.get_engine()
        ll = engine.evaluate(TRUTH)
        for i in (3, 8, 9):
            values = list(TRUTH)
            values[i] *= 2
            self.assertLess(engine.evaluate(values), ll)

    def test_min_bin_time_and_time_scale(self):
        holder = CoalescenceDataHolder(COUNTS, min_bin_time=500.0,
                                       fit_time_scale=True)
        engine = self.get_engine(holder)
        self.assertEqual(engine.inner_data["min_bin_time"], 500.0)
        self.assertIsNotNone(engine.evaluate(TRUTH))
        self.assertLess(abs(engine.get_time_scale(TRUTH)), 0.2)

    def test_generated_code_reproduces_likelihood(self):
        engine = self.get_engine()
        code = engine.generate_code(TRUTH, None)
        namespace = {}
        exec(compile(code, "generated", "exec"), namespace)
        import paircoal
        ll = paircoal.composite_loglik(namespace["model_func"](
            namespace["popt"]), namespace["load_data"]())
        self.assertAlmostEqual(ll, engine.evaluate(TRUTH), places=6)

    def test_polish(self):
        engine = self.get_engine()
        start = list(TRUTH)
        start[3] *= 1.05
        start[8] *= 0.8
        y0 = engine.evaluate(start)
        values, y = engine.polish(start)
        self.assertGreater(y, y0)
        self.assertEqual(values[6:8], ["Sud", "Exp"])
        again, y2 = engine.polish(values)
        # a second polishing finds (almost) nothing more
        self.assertLess(y2 - y, 1.0)

    def test_godambe_and_claic(self):
        engine = self.get_engine()
        res = engine.godambe(TRUTH)
        n_cont = len([v for v in engine.model.variables
                      if not isinstance(v, DiscreteVariable)])
        self.assertEqual(res["cov"].shape, (n_cont, n_cont))
        self.assertGreater(engine.get_claic_component(TRUTH), 0)

    def test_draw_comparison(self):
        import tempfile
        engine = self.get_engine()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "comp.pdf")
            engine.draw_data_comp_plot(TRUTH, save_file=path)
            self.assertTrue(os.path.exists(path))

    def test_settings(self):
        settings = SettingsStorage()
        settings.input_data = COUNTS
        self.assertIsInstance(settings.data_holder, CoalescenceDataHolder)
        settings.engine = "paircoal"
        settings.min_bin_time = 200
        self.assertEqual(settings.data_holder.min_bin_time, 200)
        if gadma.tskit_available:
            settings = SettingsStorage()
            settings.input_data = ", ".join(TREES + [POPMAP])
            self.assertIsInstance(settings.data_holder,
                                  CoalescenceDataHolder)
            self.assertEqual(len(settings.data_holder.filename), 2)
            self.assertEqual(settings.data_holder.popmap_file, POPMAP)

    def test_other_engines_reject_coalescence_data(self):
        settings = SettingsStorage()
        settings.input_data = COUNTS
        settings.engine = "moments"
        with self.assertRaises(Exception):
            settings.read_data()

    @pytest.mark.timeout(0)
    def test_full_run(self):
        import tempfile
        from gadma import core
        tmp = tempfile.mkdtemp()
        outdir = os.path.join(tmp, "out")
        params = os.path.join(tmp, "params")
        with open(params, "w") as f:
            f.write(f"Output directory : {outdir}\n"
                    f"Input data : {COUNTS}\n"
                    "Engine : paircoal\n"
                    "Initial structure : 1,1\n"
                    "Final structure : 1,1\n"
                    "Only sudden : True\n"
                    "Number of repeats : 1\n"
                    "Number of processes : 1\n"
                    "Global maxeval : 40\n"
                    "Local maxeval : 20\n"
                    "Polish estimates : True\n")
        old_argv = copy.copy(sys.argv)
        try:
            sys.argv = ["gadma", "-p", params]
            core.main()
            files = os.listdir(outdir)
            self.assertIn("best_logLL_model_paircoal_code.py", files)
            self.assertIn("best_claic_model_paircoal_code.py", files)
        finally:
            sys.argv = old_argv
            shutil.rmtree(tmp, ignore_errors=True)
