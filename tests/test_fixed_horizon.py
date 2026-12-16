"""Check fixed-horizon tests against raw observations and SciPy references."""


from types import SimpleNamespace
import unittest

import numpy as np
from scipy.stats import false_discovery_control, norm, ttest_1samp

from bandit.fixed_horizon import bh, simulate_fixed_horizon
from bandit.models import LikelihoodModel


class FixedHorizonTests(unittest.TestCase):
    def test_pvalues_match_raw_sample_tests_in_all_settings(self):
        theta = np.array([[0., .3, .6], [.2, 0., .8]])
        budgets = np.array([3, 7, 30])
        for family in ('gaussian', 'student_t'):
            for dimension in (1, 5):
                with self.subTest(family=family, dimension=dimension):
                    model = LikelihoodModel(family, dimension)
                    actual = simulate_fixed_horizon(theta, budgets, 2, .05, 123, model)
                    rng = np.random.default_rng(123)
                    samples = [[] for _ in range(3)]
                    for total in range(1, budgets[-1] + 1):
                        arm = (total - 1) % 3
                        x = rng.normal(theta[:, arm, None], 1, size=(2, dimension))
                        if family == 'student_t':
                            x /= np.sqrt(rng.chisquare(5, size=2)[:, None] / 5)
                        samples[arm].append(x.sum(axis=1) / np.sqrt(dimension))
                        if total in budgets:
                            j = np.flatnonzero(budgets == total)[0]
                            for arm in range(3):
                                y = np.array(samples[arm])
                                if family == 'gaussian':
                                    expected = norm.sf(y.mean(axis=0) * np.sqrt(len(y)))
                                elif len(y) > 1:
                                    expected = ttest_1samp(y, 0, axis=0, alternative='greater').pvalue
                                else:
                                    expected = np.ones(2)
                                np.testing.assert_allclose(actual['pvalues'][:, j, arm], expected,
                                                           rtol=1e-12, atol=1e-14)
                    np.testing.assert_array_equal(actual['pulls'], [[1, 1, 1], [3, 2, 2], [10, 10, 10]])
                    nonnull = theta[:, None, :] != 0
                    rejected = actual['rejected']
                    np.testing.assert_allclose(actual['tpp'], (rejected & nonnull).sum(-1) / 2)
                    np.testing.assert_allclose(actual['fdp'],
                        (rejected & ~nonnull).sum(-1) / np.maximum(rejected.sum(-1), 1))
                    sparse = simulate_fixed_horizon(theta, budgets[-1:], 2, .05, 123, model)
                    np.testing.assert_array_equal(sparse['pvalues'][:, 0], actual['pvalues'][:, -1])

    def test_rejections_are_not_frozen_or_carried_forward(self):
        observations = iter([10., 0., -10., 0.])
        model = SimpleNamespace(family='gaussian', dimension=1,
                                sample=lambda rng, theta: np.full((2, 1), next(observations)))
        result = simulate_fixed_horizon(np.zeros(2), np.array([2, 4]), 2, .05, 0, model)
        np.testing.assert_array_equal(result['rejected'][:, 0], [[True, False]] * 2)
        self.assertFalse(result['rejected'][:, 1].any())
        np.testing.assert_array_equal(result['pulls'], [[1, 1], [2, 2]])
        np.testing.assert_array_equal(result['hit_time'], [[1., np.nan]] * 2)
        np.testing.assert_array_equal(result['hit_fdp'], [[1., np.nan]] * 2)
        np.testing.assert_array_equal(result['capped_time'], [[1., 4.]] * 2)
        np.testing.assert_array_equal(result['capped_fdp'], [[1., 0.]] * 2)

    def test_bh_uses_step_up_rank_and_includes_ties(self):
        observations = iter(norm.isf([.024, .024, .8, 1. - 1e-10]))
        model = SimpleNamespace(family='gaussian', dimension=1,
                                sample=lambda rng, theta: np.full((2, 1), next(observations)))
        result = simulate_fixed_horizon(np.zeros(4), np.array([4]), 2, .05, 0, model)
        np.testing.assert_array_equal(result['rejected'][:, 0], [[True, True, False, False]] * 2)
        np.testing.assert_array_equal(result['hit_time'], [[2., 2., np.nan, np.nan]] * 2)

    def test_bh_matches_scipy_including_boundaries(self):
        rng = np.random.default_rng(42)
        p = np.r_[rng.uniform(size=(100, 20)), rng.beta(.2, 1, size=(100, 20)),
                  np.zeros((1, 20)), np.ones((1, 20)), [.05 * np.arange(1, 21) / 20]]
        for alpha in (.01, .05, .2):
            np.testing.assert_array_equal(bh(p, alpha), false_discovery_control(p, axis=-1) <= alpha)

    def test_stopping_times_match_raw_sample_replay(self):
        theta = np.array([[0., 2., 4., 0.], [0., 0., 0., 0.], [4., 0., 0., 2.]])
        for family in ('gaussian', 'student_t'):
            for dimension in (1, 5):
                with self.subTest(family=family, dimension=dimension):
                    model = LikelihoodModel(family, dimension)
                    actual = simulate_fixed_horizon(theta, np.array([4, 60]), 3, .05, 123, model)
                    rng = np.random.default_rng(123)
                    samples = [[] for _ in range(4)]
                    p = np.ones_like(theta)
                    hit, fdp_at_hit = np.full_like(theta, np.nan), np.full_like(theta, np.nan)
                    for total in range(1, 61):
                        arm = (total - 1) % 4
                        samples[arm].append(model.sample(rng, theta[:, arm]).sum(1) / np.sqrt(dimension))
                        y = np.array(samples[arm])
                        if family == 'gaussian':
                            p[:, arm] = norm.sf(y.mean(0) * np.sqrt(len(y)))
                        elif len(y) > 1:
                            p[:, arm] = ttest_1samp(y, 0, axis=0, alternative='greater').pvalue
                        rejected = false_discovery_control(p, axis=-1) <= .05
                        count = rejected.sum(1)
                        fdp = (rejected & (theta == 0)).sum(1) / np.maximum(count, 1)
                        for row in range(3):
                            for target in range(1, 5):
                                if np.isnan(hit[row, target - 1]) and count[row] >= target:
                                    hit[row, target - 1] = total
                                    fdp_at_hit[row, target - 1] = fdp[row]
                    np.testing.assert_array_equal(actual['hit_time'], hit)
                    np.testing.assert_array_equal(actual['hit_fdp'], fdp_at_hit)
                    np.testing.assert_array_equal(actual['capped_time'], np.where(np.isnan(hit), 60, hit))
                    np.testing.assert_array_equal(actual['capped_fdp'],
                                                  np.where(np.isnan(hit), fdp[:, None], fdp_at_hit))


if __name__ == '__main__':
    unittest.main()
