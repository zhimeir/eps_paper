"""Policy, stopping-time and e-process checks."""
import unittest
import numpy as np
from bandit.models import LikelihoodModel
from bandit.simulation import (ebh, log_increment, simulate, METHODS, CONSTRUCTIONS,
    mean_grid, record_discovery_hits, ucb_scores, betting_coefficient,
    loglog_score_variance)


class SimulationTests(unittest.TestCase):
    def test_default_stitched_variance(self):
        variance = np.array([0., .5, 1., 2., 64.])
        counts = np.arange(1, 6)
        w = np.maximum(variance, 1.)
        expected = .1 * w / counts**2 * (np.log(8 * 50 * (np.pi**2 / 6) / .1)
                                         + 2 * np.log1p(np.log2(w)))
        np.testing.assert_allclose(loglog_score_variance(variance, counts, 50), expected)

    def test_ucb_index_without_log_count(self):
        # The scaled score variance gives a positive bonus even at one pull.
        actual = ucb_scores(np.array([[2., -4., 9.]]), np.array([[1, 2, 9]]),
                            1.1 / np.array([[1, 2, 9]]))
        expected = [[2 + np.sqrt(2.2), -2 + np.sqrt(1.1),
                     1 + np.sqrt(2.2/9)]]
        np.testing.assert_allclose(actual, expected)


    def test_first_stitched_score_selection(self):
        theta = np.array([0., .4])
        alternative = mean_grid(2)
        for method in ('e-PS', 'UCB'):
            rng = np.random.default_rng(123)
            evidence = np.column_stack([
                log_increment(rng.normal(theta[j], 1, 8), alternative[j])
                for j in range(2)])
            # Both arms have one pull and V <= c=1, so the loglog term is zero.
            variance = .1 * np.log(8 * 2 * (np.pi**2 / 6) / .1)
            scores = evidence.copy()
            if method == 'e-PS':
                scores += np.sqrt(variance) * rng.standard_normal((8, 2))
            else:
                scores += np.sqrt(2 * variance)
            selected = scores.argmax(axis=1)
            result = simulate(theta, np.array([3]), 8, .05, method, 'Oracle', 123,
                              audit=True)
            expected = np.ones((8, 2), dtype=int)
            expected[np.arange(8), selected] += 1
            np.testing.assert_array_equal(result['pulls'], expected)


    def test_discovery_stopping_times_cascades_and_censoring(self):
        time, fdp = np.full((1, 4), np.nan), np.full((1, 4), np.nan)
        old = np.array([[True, False, False, False]])
        new = np.array([[True, True, True, False]])
        truth = np.array([[True, False, True, False]])
        time[0, 0], fdp[0, 0] = 3, 0
        record_discovery_hits(time, fdp, np.array([0]), old, new, truth, 7)
        np.testing.assert_allclose(time, [[3, 7, 7, np.nan]])
        np.testing.assert_allclose(fdp, [[0, 1/3, 1/3, np.nan]])
        for method in METHODS:
            args = (np.array([0., .4, .8]), np.array([3, 100]), 8, .05,
                    method, 'Oracle', 123)
            a = simulate(*args, stopping_times=True, audit=True)
            b = simulate(*args)
            for key in b:
                np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(np.isfinite(a['hit_time']).sum(1),
                                          a['rejected'].sum(1))
            for row in range(8):
                hits = a['hit_time'][row]
                self.assertTrue(np.all(np.diff(hits[np.isfinite(hits)]) >= 0))
            unreached = np.isnan(a['hit_time'])
            np.testing.assert_array_equal(a['capped_time'][unreached], 100)
            endpoint = np.broadcast_to(a['fdp'][:, -1, None], unreached.shape)
            np.testing.assert_allclose(a['capped_fdp'][unreached], endpoint[unreached])


    def test_fixed_initialization_by_construction(self):
        for family in ('gaussian', 'student_t'):
            for dimension in (1, 5):
                for construction, pulls in (('Oracle', 1), ('Adaptive', 5)):
                    for method in METHODS:
                        # Tiny alpha prevents rejection during initialization.
                        result = simulate(np.zeros(3), np.array([3 * pulls]), 8, 1e-100,
                                          method, construction, 123, audit=True,
                                          model=LikelihoodModel(family, dimension))
                        np.testing.assert_array_equal(result['pulls'], np.full((8, 3), pulls))
                        self.assertTrue(np.any(result['log_e'] != 0))


    def test_initialization_freezes_early_rejections(self):
        for method in METHODS:
            for construction, pulls in (('Oracle', 1), ('Adaptive', 2), ('Betting', 1)):
                result = simulate(np.full(3, 1000.), np.array([15]), 8, .05,
                                  method, construction, 123, audit=True)
                np.testing.assert_array_equal(result['pulls'], np.full((8, 3), pulls))
                self.assertTrue(result['rejected'].all())


    def test_likelihood_variance_accumulation(self):
        result = simulate(np.array([0., .04]), np.array([2, 100]), 8, .05,
                          'e-PS', 'Oracle', 123, diagnostics=True, audit=True)
        np.testing.assert_allclose(result['cumulative_variance'],
                                   result['pulls'] * mean_grid(2)**2)
        adaptive = simulate(np.array([.02, .04]), np.array([3]), 8, .05,
                            'e-PS', 'Adaptive', 123, diagnostics=True, audit=True)
        first = np.random.default_rng(123).normal(np.full(8, .02), 1)
        # Arm 0 is pulled again in the second initialization round, using
        # its first observation as the coefficient.
        np.testing.assert_allclose(adaptive['cumulative_variance'][:, 0], first**2)
        np.testing.assert_array_equal(adaptive['cumulative_variance'][:, 1], np.zeros(8))


    def test_betting_gaussian_null_expectation_and_log_variance(self):
        from scipy.special import roots_hermitenorm
        x, weights = roots_hermitenorm(128)
        weights /= np.sqrt(2 * np.pi)
        rates = betting_coefficient(np.arange(1, 31), .05)
        self.assertTrue(np.all(np.diff(rates) < 0))
        for theta in (-.5, 0., .3):
            increments = log_increment(x[:, None] + theta, rates)
            # Under N(theta,1), E[e_increment]=exp(lambda*theta), <=1 under the null.
            np.testing.assert_allclose(weights @ np.exp(increments), np.exp(rates * theta), rtol=1e-12)
            centered = increments - weights @ increments
            np.testing.assert_allclose(weights @ centered**2, rates**2, rtol=1e-12)


    def test_betting_uses_local_count_and_accumulates_variance(self):
        result = simulate(np.zeros(3), np.array([3, 120]), 8, .05, 'Uniform', 'Betting', 123,
                          diagnostics=True, stopping_times=True, audit=True)
        variance = np.r_[0., np.cumsum(betting_coefficient(np.arange(1, 121), .05)**2)]
        np.testing.assert_allclose(result['cumulative_variance'], variance[result['pulls']])
        initial = simulate(np.zeros(3), np.array([3]), 8, .05, 'e-PS', 'Betting', 123)
        np.testing.assert_array_equal(initial['pulls'], np.ones((8, 3)))
        x = np.random.default_rng(123).normal(size=8)
        rate = np.sqrt(2 * np.log(40) / np.log(2))
        np.testing.assert_allclose(initial['log_e'][:, 0], rate * x - rate**2 / 2)


    def test_betting_rejects_unsupported_models(self):
        for family, dimension in [('gaussian', 5), ('student_t', 1), ('student_t', 5)]:
            with self.assertRaisesRegex(ValueError, 'univariate Gaussian'):
                simulate(np.zeros(3), np.array([3]), 8, .05, 'e-PS', 'Betting', 123,
                         model=LikelihoodModel(family, dimension))


    def test_diagnostics_do_not_change_sampling(self):
        args = (np.array([0., .2, .2]), np.array([3, 100]), 8, .05,
                'Greedy', 'Adaptive', 123)
        a = simulate(*args)
        b = simulate(*args, diagnostics=True)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        observed = b['pulls'] >= 2
        np.testing.assert_array_equal(np.isfinite(b['second_log_e']), observed)
        self.assertTrue(np.all(b['second_pull_time'][observed] > 3))
        self.assertTrue(np.all(b['second_pull_time'][observed] <= 100))


    def test_per_trial_truth_and_metrics(self):
        theta = np.array([[0., 0.], [1000., 0.], [1000., 1000.]])
        result = simulate(theta, np.array([2]), 3, .05, 'Uniform', 'Oracle', 123,
                          audit=True)
        np.testing.assert_array_equal(result['tpp'][:, 0], [0., 1., 1.])
        np.testing.assert_array_equal(result['fdp'][:, 0], [0., 0., 0.])


    def test_broadcast_truth_preserves_fixed_run(self):
        for method in METHODS:
            for construction in CONSTRUCTIONS:
                theta = np.array([0., .04, .06])
                args = (np.array([3, 100]), 8, .05, method, construction, 123)
                a = simulate(theta, *args)
                b = simulate(np.tile(theta, (8, 1)), *args, audit=True)
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])


    def test_mean_grid_is_used_in_oracle_ratio(self):
        theta = np.array([.3, 0.])
        result = simulate(theta, np.array([2]), 4, .05, 'e-PS', 'Oracle', 123,
                          audit=True)
        rng = np.random.default_rng(123)
        observations = rng.normal(np.full(4, .3), 1)
        np.testing.assert_allclose(result['log_e'][:, 0],
                                   log_increment(observations, .02))
        observations = rng.normal(np.zeros(4), 1)
        np.testing.assert_allclose(result['log_e'][:, 1],
                                   log_increment(observations, 1.))


    def test_step_up_can_skip_first_rank(self):
        # Neither of the first two passes rank 1 (threshold 80), but both pass rank 2.
        actual = ebh(np.log([[45., 45., 1., 1.], [1., 1., 1., 1.]]), .05)
        np.testing.assert_array_equal(actual, [[True, True, False, False], [False]*4])


    def test_likelihood_ratio(self):
        x = np.array([-2., 0., 1.5])
        mu = np.array([.1, -.4, .8])
        expected = -.5 * (x-mu)**2 + .5*x**2
        np.testing.assert_allclose(log_increment(x, mu), expected)
        np.testing.assert_array_equal(log_increment(x, np.zeros(3)), np.zeros(3))


    def test_adaptive_first_observation_has_unit_evalue(self):
        result = simulate(np.array([.4, 0., .8]), np.array([3]), 10, .05,
                          'e-PS', 'Adaptive', 123)
        np.testing.assert_array_equal(result['log_e'], np.zeros((10, 3)))


    def test_simulation_audit_and_reproducibility(self):
        for method in METHODS:
            for construction in CONSTRUCTIONS:
                args = (np.array([0., .04, 0., .08]), np.array([4, 50, 300]),
                        12, .5, method, construction, 123)
                a = simulate(*args, audit=True)
                b = simulate(*args)
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
                self.assertTrue(np.all(a['pulls'].sum(axis=1) <= 300))
                self.assertTrue(np.all(np.diff(a['tpp'], axis=1) >= 0))
                self.assertTrue(np.all((a['fdp'] >= 0) & (a['fdp'] <= 1)))


    def test_all_null_and_all_rejected(self):
        a = simulate(np.zeros(3), np.array([3, 20]), 5, .05,
                     'Uniform', 'Adaptive', 10, audit=True)
        np.testing.assert_array_equal(a['tpp'], np.zeros((5, 2)))
        b = simulate(np.full(3, 1000.), np.array([3, 20]), 5, .05,
                     'Uniform', 'Oracle', 10, audit=True)
        self.assertTrue(b['rejected'].all())
        np.testing.assert_array_equal(b['pulls'].sum(axis=1), np.full(5, 3))


