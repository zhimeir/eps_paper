"""Algorithm equivalence, population bootstrap, and null validity."""
import csv
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile
import unittest

import numpy as np

from bandit.simulation import ebh, eps_scores
from joke.accelerator import bootstrap_streams, ebh_mask, simulate
from joke.jester import METHODS, load_ratings, schedule, score_variance_numerator, simulate_reference
from joke.run_jester import parse_args, run
from joke.validate_jester import validate


class JesterTests(unittest.TestCase):
    def test_bootstrap_uses_fixed_population_and_shared_per_joke_draws(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'ratings.csv'
            out = Path(temp) / 'bootstrap'
            # Repeated ratings carry their observed mass. A mean of zero is null.
            populations = [(-10., -10., 10.), (-5., 5.), (9.,)] + [(1., 2., 3.)] * 137
            path.write_text('userId,jokeId,rating\n' + ''.join(
                f'{user},{joke},{value}\n' for joke, pool in enumerate(populations, 1)
                for user, value in enumerate(pool, 1)))
            args = parse_args(['--data', str(path), '--output', str(out),
                               '--horizon', '4000', '--points', '4', '--trials', '2', '--workers', '2'])
            run(args)
            report = validate(out)
            self.assertEqual(report['population_nonnull_count'], 1)
            self.assertTrue(report['bootstrap'])
            self.assertEqual(report['population_ratings'], sum(map(len, populations)))
            config = json.loads((out / 'config.json').read_text())
            self.assertIn('log(8*K', config['eps_score_variance'])
            self.assertEqual(config['first_ebh_pull'], 140)
            with (out / 'population.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['nonnull'] for row in rows[:3]], ['True', 'False', 'False'])
            self.assertAlmostEqual(float(rows[0]['mean_rating']), -10 / 3)
            lambdas, _ = schedule(args.horizon, args.alpha)
            for trial in range(2):
                with np.load(out / f'rep{trial:03d}.npz') as saved:
                    counts, log_e = saved['counts'], saved['log_e']
                    seed = np.random.SeedSequence([args.seed, trial, 0]).generate_state(1)[0]
                    for arm, ratings in enumerate(populations):
                        indices = counts[:, :, arm]
                        rng = np.random.default_rng([int(seed), arm])
                        draws = rng.choice(ratings, size=indices.max(), replace=True)
                        lam = lambdas[1:len(draws) + 1]
                        evidence = np.r_[0., np.cumsum(-lam * draws / 10 - lam**2 / 2)]
                        np.testing.assert_allclose(log_e[:, :, arm], evidence[indices], atol=1e-12)
            args.seed += 1
            with self.assertRaisesRegex(ValueError, 'config.json mismatch'):
                run(args)
            with np.load(out / 'dataset.npz') as saved:
                fields = dict(saved)
            fields['full_means'][0] = 1.
            np.savez(out / 'dataset.npz', **fields)
            with self.assertRaises(AssertionError):
                validate(out)

    def test_fast_ebh_matches_shared_rule(self):
        rng = np.random.default_rng(1)
        for k in (2, 4, 140):
            thresholds = np.log(k / (.1 * np.arange(1, k + 1)))
            for _ in range(30):
                values = rng.normal(4, 4, k)
                np.testing.assert_array_equal(ebh_mask(values, thresholds), ebh(values, .1))
            for rank in range(1, k + 1):
                values = np.r_[np.full(rank, thresholds[rank - 1]), np.full(k - rank, -10.)]
                np.testing.assert_array_equal(ebh_mask(values, thresholds), ebh(values, .1))

    def test_first_ebh_checks_all_jokes_after_the_last_warmup_rating(self):
        # At this level the first three jokes would already pass e-BH after
        # rating three. The final warm-up rating decreases the fourth e-value.
        pool = np.array([-10., -10., -10., 10.])
        k, alpha = len(pool), .99
        offsets, lengths = np.arange(k), np.ones(k, dtype=np.int64)
        truth = pool < 0
        budgets = np.arange(1, k + 2)
        uniforms = np.full((k + 1, 2), .25)
        normals = np.zeros((k + 1, k))
        lambdas, variance = schedule(k + 1, alpha)
        numerator = score_variance_numerator(variance, k)
        for i, method in enumerate(METHODS):
            fast = simulate(pool, offsets, lengths, truth, budgets, lambdas, numerator,
                            alpha, i, 7, uniforms, normals, True)
            reference = simulate_reference(pool, offsets, lengths, truth, budgets,
                                           alpha, method, uniforms, normals)
            for tpp, fdp, counts, rejected, log_e, trace in (reference, fast):
                np.testing.assert_array_equal(ebh(log_e[k - 2], alpha), truth)
                self.assertFalse(rejected[:k - 1].any())
                np.testing.assert_array_equal(rejected[k - 1], truth)
                np.testing.assert_array_equal(counts[k - 1], np.ones(k))
                np.testing.assert_array_equal(trace, [0, 1, 2, 3, 3])
                np.testing.assert_array_equal(tpp, [0., 0., 0., 1., 1.])
                self.assertFalse(fdp.any())

    def test_accelerator_replays_reference(self):
        for seed in (17, 29):
            rng = np.random.default_rng(seed)
            pool = np.array([-10., -8., -10., -10., 10., 8., 10., 10.])
            offsets = np.array([0, 2, 4, 6])
            lengths = np.full(4, 2, dtype=np.int64)
            truth = np.array([True, True, False, False])
            budgets = np.array([4, 10, 100, 1000, 4000])
            uniforms = rng.random((budgets[-1], 2))
            normals = rng.standard_normal((budgets[-1], 4))
            lambdas, variance = schedule(int(budgets[-1]), .1)
            numerator = score_variance_numerator(variance, len(lengths))
            for method_id, method in enumerate(METHODS):
                actual = simulate(pool, offsets, lengths, truth, budgets, lambdas, numerator,
                                  .1, method_id, 123, uniforms, normals, True)
                expected = simulate_reference(pool, offsets, lengths, truth, budgets, .1,
                                              method, uniforms, normals)
                for i, (a, e) in enumerate(zip(actual, expected)):
                    if i == 4:
                        np.testing.assert_allclose(a, e, atol=1e-12, rtol=1e-12)
                    else:
                        np.testing.assert_array_equal(a, e)
                self.assertEqual(actual[0][-1], 1.)
                self.assertEqual(actual[1][-1], 0.)

    def test_all_rejected_and_zero_nonnull(self):
        for truth in (np.ones(2, dtype=bool), np.zeros(2, dtype=bool)):
            pool = np.full(2, -10.)
            budgets = np.array([2, 100, 1000])
            lambdas, variance = schedule(1000, .1)
            numerator = score_variance_numerator(variance, len(truth))
            uniforms = np.random.default_rng(4).random((1000, 2))
            normals = np.random.default_rng(5).normal(size=(1000, 2))
            for i, method in enumerate(METHODS):
                a = simulate(pool, np.arange(2), np.ones(2, dtype=np.int64), truth,
                             budgets, lambdas, numerator, .1, i, 3, uniforms, normals, True)
                e = simulate_reference(pool, np.arange(2), np.ones(2, dtype=np.int64),
                                       truth, budgets, .1, method, uniforms, normals)
                np.testing.assert_array_equal(a[5], e[5])
                self.assertTrue(a[3][-1].all())
                self.assertTrue((a[5] == -1).any())

    def test_full_populations_preserve_order_with_sparse_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'ratings.csv'
            path.write_text('userId,jokeId,rating\n1,150,4\n2,5,-10\n3,150,6\n4,5,0\n5,5,10\n')
            data = load_ratings(path)
            np.testing.assert_array_equal(data.ids, [5, 150])
            np.testing.assert_array_equal(data.offsets, [0, 3])
            np.testing.assert_array_equal(data.lengths, [3, 2])
            np.testing.assert_array_equal(data.values, [-10, 0, 10, 4, 6])
            np.testing.assert_array_equal(data.means, [0, 5])

    def test_production_rng_is_thread_reproducible_and_truth_blind(self):
        pool = np.array([-10., -4., 10., 4.])
        budgets = np.array([4, 100, 4000])
        lambdas, variance = schedule(4000, .1)
        numerator = score_variance_numerator(variance, len(pool))

        def run(seed, truth, streams):
            return simulate(pool, np.arange(4), np.ones(4, dtype=np.int64), truth,
                            budgets, lambdas, numerator, .1, 0, seed,
                            np.empty((0, 2)), np.empty((0, 4)), outcome_rngs=streams)

        truth = pool < 0
        with self.assertRaisesRegex(ValueError, 'bootstrap stream'):
            run(11, truth, None)
        seeds = (11, 22, 33, 44)
        expected = [run(seed, truth, bootstrap_streams(seed, 4)) for seed in seeds]
        with ThreadPoolExecutor(max_workers=4) as executor:
            actual = list(executor.map(lambda seed: run(seed, truth, bootstrap_streams(seed, 4)), seeds))
        for a, e in zip(actual, expected):
            for left, right in zip(a, e):
                np.testing.assert_array_equal(left, right)
        changed_labels = run(11, ~truth, bootstrap_streams(11, 4))
        for i in (2, 3, 4):
            np.testing.assert_array_equal(changed_labels[i], expected[0][i])

    def test_hoeffding_increment_and_stitched_score_variance(self):
        lambdas, variance = schedule(1000, .1)
        n = np.array([1, 2, 50, 1000])
        expected = np.sqrt(2 * np.log(20) / (n * np.log1p(n)))
        np.testing.assert_array_equal(lambdas[n], expected)
        # A boundary-null distribution is symmetric at -10/+10; nonnegative
        # means put at most half the mass on -10. Hoeffding bounds E[e] by 1.
        for negative_probability in (0., .25, .5):
            expectation = (negative_probability * np.exp(lambdas - lambdas ** 2 / 2)
                           + (1 - negative_probability) * np.exp(-lambdas - lambdas ** 2 / 2))
            self.assertTrue(np.all(expectation <= 1 + 1e-14))
        w = np.maximum(variance[n], 1.)
        numerator = score_variance_numerator(variance[n], 4)
        shared = eps_scores(np.zeros(4), n, numerator, 1., np.ones(4))
        expected_variance = .1*w/n**2 * (np.log(8*4*(np.pi**2/6)/.1) + 2*np.log1p(np.log2(w)))
        np.testing.assert_allclose(shared, np.sqrt(expected_variance))


if __name__ == '__main__':
    unittest.main()
