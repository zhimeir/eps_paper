"""Meaningful detector and replay tests, including finite-stream edge cases."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.stats import ks_2samp

from watermark.accelerator import simulate
from watermark.core import ebh, load_pool, log_increments, simulate_reference, stitched_score_variance
from watermark.generate import sample_selected
from watermark.run import parse_args, run


class WatermarkTests(unittest.TestCase):
    def test_200_total_trials_are_balanced_and_reported_across_five_pools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, output = root/'data', root/'results'
            data.mkdir()
            rng = np.random.default_rng(91)
            for pool in range(5):
                np.savez_compressed(data/f'pool{pool}.npz', pivots=rng.uniform(.01, .99, (4, 6)),
                    lengths=np.full(4, 6), nonnull=np.array([True, False, False, False]),
                    prompt_ids=np.zeros(4, dtype=int))
            (data/'generation_config.json').write_text(json.dumps({'fixture': 'trial-count validation'}))
            args = parse_args(['--data', str(data), '--output', str(output), '--arms', '2',
                '--horizon', '4', '--points', '2', '--holdout', '2', '--workers', '1', '--allow-nonpaper-sizes'])
            run(args)
            config = json.loads((output/'config.json').read_text())
            self.assertIn('log(8*K*(pi^2/6)/delta)', config['epsilon_ps'])
            sources = json.loads((output/'source_sha256.json').read_text())
            self.assertIn('bandit/simulation.py', sources)
            self.assertIn('watermark/core.py', sources)
            self.assertEqual(config['trials'], 200)
            self.assertEqual(config['repetitions_per_pool'], 40)
            self.assertEqual(config['first_ebh_pull'], config['K'])
            self.assertEqual(config['budgets'][0], config['K'])
            for pool in range(5):
                self.assertEqual(len(list(output.glob(f'pool{pool}_rep*.npz'))), 40)
            validation = json.loads((output/'validation.json').read_text())
            self.assertTrue(validation['passed'])
            self.assertEqual(validation['repetitions'], 200)
            with (output/'summary.csv').open() as stream:
                self.assertTrue(all(int(row['repetitions']) == 200 for row in csv.DictReader(stream)))
            args.trials = 201
            args.output = root/'invalid'
            with self.assertRaisesRegex(ValueError, 'divide evenly'):
                run(args)
            self.assertFalse(args.output.exists())

    def test_stitched_variance_uses_eight_k_and_held_out_variance(self):
        variance = np.array([[0.], [.25], [2.]])
        counts = np.array([1, 4, 10])
        w = np.maximum(variance * counts, 1.)
        expected = .1 * w / counts**2 * (
            np.log(8 * 500 * (np.pi**2 / 6) / .1) + 2 * np.log1p(np.log2(w)))
        np.testing.assert_allclose(stitched_score_variance(variance, counts, 500), expected)

    def test_calibrator_null_expectation(self):
        expectation = quad(lambda u: np.exp(log_increments(np.array([u]))[0]), 0, 1)[0]
        self.assertAlmostEqual(expectation, 1., places=10)
        self.assertAlmostEqual(log_increments(np.array([.5]))[0],
                               np.log(.75 - .25 * np.log(.5)), places=14)
        for invalid in (np.array([0.]), np.array([1.]), np.array([np.nan])):
            with self.assertRaises(ValueError):
                log_increments(invalid)

    def test_joint_law_sampler_matches_full_gumbel(self):
        # Validate the reduction using actual full-vocabulary Gumbel winners.
        n = 30_000
        probabilities = np.array([.65, .25, .1])
        rng = np.random.default_rng(214)
        vectors = rng.random((n, 3))
        winners = np.argmax(np.log(probabilities) - np.log(-np.log(vectors)), axis=1)
        direct = vectors[np.arange(n), winners]
        tokens, pivots = sample_selected(np.tile(probabilities, (n, 1)), np.ones(n, dtype=bool),
                                        [np.random.default_rng(i) for i in range(n)])
        for w in range(3):
            self.assertLess(abs(np.mean(tokens == w) - probabilities[w]), .012)
            self.assertGreater(ks_2samp(direct[winners == w], pivots[tokens == w]).pvalue, .001)

    def test_calibration_is_disjoint_and_frozen(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'pool.npz'
            prefix = np.array([[.2, .5, .7], [.1, .4, .9]])
            suffix = np.array([[.3, .6, np.nan], [.5, .8, .95]])
            np.savez(file, pivots=np.c_[prefix, suffix], lengths=[5, 6],
                     nonnull=np.array([True, False]), prompt_ids=[0, 1])
            pool = load_pool(file, holdout=3)
            np.testing.assert_allclose(pool.variance, log_increments(prefix).var(axis=1, ddof=1))
            self.assertEqual(pool.lengths.tolist(), [2, 3])
            np.testing.assert_allclose(pool.increments[0, :2], log_increments(suffix[0, :2]))

    def test_ebh_stepup_uses_largest_passing_rank(self):
        wealth = np.log([60., 60., 60., 1.])
        # At alpha=.05 the first rank needs 80, but the third only 26.67.
        np.testing.assert_array_equal(ebh(wealth, .05), [True, True, True, False])

    def test_warmup_defers_early_crossing_until_every_stream_is_read(self):
        # At alpha=.5 the first arm crosses 6 at read 1. The final warm-up
        # token decreases wealth, so testing only the last arm would miss it.
        increments = np.log([[8., 1.], [1., 4.], [.8, 1.]])
        lengths = np.full(3, 2)
        truth = np.array([True, True, False])
        budgets = np.arange(1, 5)
        variance = np.zeros(3)
        score_sd = np.sqrt(stitched_score_variance(variance[:, None], np.arange(1, 3), 3))
        uniforms, normals = np.zeros(4), np.zeros((4, 3))
        for method in range(3):
            with self.subTest(method=method):
                expected = simulate_reference(increments, lengths, truth, variance, budgets,
                                              .5, method, uniforms, normals)
                actual = simulate(increments, lengths, truth, score_sd, budgets,
                                  .5, method, 0, uniforms, normals, True)
                for a, b in zip(expected, actual):
                    np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(actual[7], [0, 1, 2, 1])
                np.testing.assert_array_equal(actual[5], budgets)
                np.testing.assert_array_equal(actual[2][2], [1, 1, 1])
                np.testing.assert_array_equal(actual[3], [
                    [False, False, False], [False, False, False],
                    [True, False, False], [True, True, False]])

    def test_replay_all_policies_and_exhaustion(self):
        rng = np.random.default_rng(48)
        k, horizon = 8, 100
        increments = rng.normal(-.02, .15, (k, 20))
        increments[:2] += .65
        lengths = np.array([20, 20, 2, 3, 4, 5, 6, 7])
        truth = np.arange(k) < 2
        variance = np.linspace(.01, .12, k)
        score_sd = np.sqrt(stitched_score_variance(variance[:, None], np.arange(1, 21), k))
        budgets = np.array([k, 20, 50, horizon])
        uniforms, normals = rng.random(horizon), rng.standard_normal((horizon, k))
        for method in range(3):
            expected = simulate_reference(increments, lengths, truth, variance, budgets,
                                          .1, method, uniforms, normals)
            actual = simulate(increments, lengths, truth, score_sd, budgets, .1, method,
                              0, uniforms, normals, True)
            for a, b in zip(expected, actual):
                np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)
            self.assertLess(actual[5][-1], horizon)
            self.assertTrue(np.all(actual[2] <= lengths))
            self.assertTrue(np.all(~actual[3][:-1] | actual[3][1:]))

    def test_zero_nonnull_zero_variance_and_all_rejected(self):
        for truth in (np.zeros(3, dtype=bool), np.ones(3, dtype=bool)):
            increments = np.full((3, 20), 3.)
            budgets = np.array([3, 10, 50])
            uniforms = np.zeros(50)
            normals = np.zeros((50, 3))
            score_sd = np.sqrt(stitched_score_variance(0., np.arange(1, 21), 3))
            score_sd = np.broadcast_to(score_sd, increments.shape).copy()
            for method in range(3):
                expected = simulate_reference(increments, np.full(3, 20), truth, np.zeros(3),
                                              budgets, .1, method, uniforms, normals)
                actual = simulate(increments, np.full(3, 20), truth, score_sd, budgets,
                                  .1, method, 0, uniforms, normals, True)
                for a, b in zip(expected, actual):
                    np.testing.assert_array_equal(a, b)
                self.assertTrue(actual[3][-1].all())


if __name__ == '__main__':
    unittest.main()
