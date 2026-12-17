"""Run from the project directory with python -m unittest discover -s tests -v."""
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bandit import calibrate, e_bh, log_increments, read_trial, replay, select_arm, simulate, trial_path
from report import metrics, summarize
from settings import METHODS, ROOT, pool_size, save_npz, settings


class ExperimentTests(unittest.TestCase):
    def test_paper_design(self):
        cfg = settings("paper")
        self.assertEqual((pool_size(cfg), cfg["arms"]), (1000, 500))
        self.assertEqual((cfg["pools"], cfg["repetitions"]), (5, 100))
        self.assertEqual((cfg["watermarked"], cfg["unmarked"]), (2, 8))
        self.assertEqual((cfg["alpha"], cfg["lambda"]), (0.1, 0.25))
        self.assertEqual(cfg["variance_multiplier"], 1.1)
        self.assertEqual(METHODS, ("e-PS", "Greedy", "Uniform"))

    def test_fixed_su_increment(self):
        y = np.array([0.0, 1 - np.exp(-1.0), np.nextafter(1.0, 0.0)])
        logs = log_increments(y, 0.25)
        self.assertTrue(np.isfinite(logs).all())
        np.testing.assert_allclose(logs[:2], [np.log(0.75), 0.0], atol=1e-15)
        # Midpoint quadrature for the conditional uniform null.
        grid = (np.arange(100000) + 0.5) / 100000
        self.assertAlmostEqual(np.exp(log_increments(grid, 0.25)).mean(), 1, places=5)

    def test_step_up_can_reject_a_group(self):
        thresholds = np.log(3 / (0.1 * np.arange(1, 4)))
        np.testing.assert_array_equal(e_bh(np.log([16, 0.4, 16]), thresholds), [True, False, True])
        np.testing.assert_array_equal(e_bh(np.zeros(3), thresholds), [False] * 3)

    def test_greedy_uses_total_and_eps_uses_average(self):
        active = np.array([True, True, False])
        log_e = np.array([2.0, 1.0, 9.0])
        counts = np.array([10, 1, 1])
        proxy = np.zeros(3)
        rng = np.random.default_rng(21)
        self.assertEqual(select_arm("Greedy", active, log_e, counts, proxy, rng), 0)
        self.assertEqual(select_arm("e-PS", active, log_e, counts, proxy, rng), 1)

    def test_warmup_no_phantom_reads_and_frozen_evidence(self):
        # At t=2 the exhausted arm has E=12. At t=3 a second E=12
        # lets both pass the rank-2 cutoff of 10.
        cfg = dict(alpha=0.1, warmup=1, budget=20)
        scores = np.log([[12, 1, 1], [1, 12, 1]])
        for method in METHODS:
            times, counts = simulate(scores, np.array([1, 3]), np.ones(2),
                                     method, cfg, np.random.default_rng(123))
            np.testing.assert_array_equal(times, [3, 3])
            np.testing.assert_array_equal(counts, [1, 2])
        cfg["warmup"] = 2
        times, counts = simulate(np.log([[50, 1, 1], [1, 1, 1]]), np.array([3, 3]),
                                 np.ones(2), "Greedy", cfg, np.random.default_rng(123))
        np.testing.assert_array_equal(times, [4, 0])
        np.testing.assert_array_equal(counts, [2, 3])

    def test_exact_fast_path_matches_full_sort(self):
        inputs = np.random.default_rng(12)
        for method in METHODS:
            for i in range(6):
                lens = inputs.integers(4, 61, size=17)
                scores = inputs.normal(0.1, 0.8, (17, 60))
                proxy = inputs.uniform(0.05, 0.5, size=17)
                args = scores, lens, proxy, method, dict(alpha=0.1, warmup=2, budget=420)
                a = simulate(*args, np.random.default_rng(i))
                b = simulate(*args, np.random.default_rng(i), check_every_step=True)
                for arr_a, arr_b in zip(a, b):
                    np.testing.assert_array_equal(arr_a, arr_b)

    def test_metrics_at_tied_rejection_times(self):
        times, truth = np.array([0, 3, 3, 6]), np.array([False, True, False, True])
        tp, fd = metrics(times, truth, [1, 3, 6])
        np.testing.assert_allclose(tp, [0, 0.5, 1])
        np.testing.assert_allclose(fd, [0, 0.5, 1 / 3])

    def test_offline_checkpoint_and_missing_shard(self):
        cfg = settings("paper")
        data = ROOT / "data"
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            replay(cfg, data, run, [1], [0])
            first = read_trial(cfg, run, 1, 0)
            with self.assertRaises(FileNotFoundError):
                summarize(cfg, run)
            replay(cfg, data, run, [1], [0])
            replay(cfg, data, run / "fresh", [1], [0])
            again = read_trial(cfg, run / "fresh", 1, 0)
            for key in ("rejected_at", "counts", "ids"):
                np.testing.assert_array_equal(first[key], again[key])
            self.assertEqual(len(set(first["ids"])), cfg["arms"])
            self.assertEqual(first["holdout_hash"], calibrate(cfg, data)[1])
            with self.assertRaises(ValueError):
                read_trial(dict(cfg, alpha=0.05), run, 1, 0)

            first["cell_proxy"] *= 0.5
            save_npz(trial_path(run, 1, 0), **first)
            with self.assertRaisesRegex(ValueError, "Variance proxy changed"):
                replay(cfg, data, run, [1], [0])

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Install generation dependencies for the decoder test")
    def test_gumbel_marginals_and_independent_null(self):
        from generate import sample_tokens, torch
        n = 20000
        p = torch.tensor([0.2, 0.3, 0.5])
        ids, y = sample_tokens(p.log().expand(2 * n, -1), 1.0, n,
                               torch.Generator().manual_seed(22), torch.Generator().manual_seed(23))
        for group in (ids[:n], ids[n:]):
            np.testing.assert_allclose(torch.bincount(group).numpy() / n, p.numpy(), atol=0.015)
        self.assertTrue(torch.all((y >= 0) & (y < 1)))
        # Under Gumbel-max E[Y] = sum_w p_w/(1+p_w).
        self.assertAlmostEqual(y[:n].mean().item(), (p / (1 + p)).sum().item(), delta=0.012)
        self.assertAlmostEqual(y[n:].mean().item(), 0.5, delta=0.012)
