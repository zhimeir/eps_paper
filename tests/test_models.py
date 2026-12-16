"""Independent density, quadrature and simulation checks for Section 6 models."""


import unittest
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import nct, t, norm, multivariate_normal, chi2

from bandit.models import LikelihoodModel, log_chi_mgf, noncentral_t_log_lr
from bandit.simulation import mean_grid, simulate, METHODS


class LikelihoodModelTests(unittest.TestCase):
    def test_gaussian_joint_density_and_variance(self):
        x = np.array([[.2, 1., -.4, 2., -.1], [-2., .5, .1, 0., 3.]])
        a = np.array([.2, .8])
        expected = np.array([multivariate_normal.logpdf(row, np.full(5, mu))
                             - multivariate_normal.logpdf(row, np.zeros(5))
                             for row, mu in zip(x, a)])
        np.testing.assert_allclose(a*x.sum(1)-2.5*a*a, expected)
        np.testing.assert_allclose(LikelihoodModel('gaussian', 5).moments(a)['variance_null'], 5*a*a)

    def test_univariate_noncentral_t_matches_scipy(self):
        x = np.r_[np.linspace(-100, 100, 201), -1e6, 1e6]
        for a in [-1., -.2, 0., .02, .2, .6, 1.]:
            expected = nct.logpdf(x, 5, a) - t.logpdf(x, 5)
            np.testing.assert_allclose(noncentral_t_log_lr(x[:, None], a), expected,
                                       atol=2e-12, rtol=2e-12)

    def test_multivariate_noncentral_density_mixture(self):
        # Independently integrate the conditional Gaussian density over W.
        def density(x, a):
            return quad(lambda w: np.exp(norm.logpdf(x*np.sqrt(w/5), a, 1).sum()
                                         + len(x)/2*np.log(w/5) + chi2.logpdf(w, 5)),
                        0, np.inf, epsabs=1e-14, epsrel=1e-11)[0]
        for x in [np.zeros(5), np.array([.2, -1., 2., .5, 1.5]), np.full(5, -2.)]:
            for a in [-1., 0., .02, .5, 1.]:
                expected = np.log(density(x, a)/density(x, 0.))
                np.testing.assert_allclose(noncentral_t_log_lr(x, a), expected,
                                           atol=2e-10, rtol=2e-10)

    def test_moments_and_null_e_expectation_converge(self):
        a = mean_grid(200)
        for d in (1, 5):
            model = LikelihoodModel('student_t', d)
            coarse, fine = model.moments(a, 128), model.moments(a, 256)
            for name in fine:
                np.testing.assert_allclose(coarse[name], fine[name], atol=1e-10, rtol=1e-12)
            np.testing.assert_allclose(fine['null_e_expectation'], 1, atol=2e-12)
            self.assertTrue(np.all(fine['mean_null'] < 0))
            self.assertTrue(np.all(fine['mean_alternative'] > 0))
            self.assertTrue(np.all(fine['variance_null'] > 0))
            self.assertTrue(np.all(fine['variance_alternative'] > 0))

    def test_sampler_uses_one_shared_scale_per_vector(self):
        theta, a = np.array([0., .3, .8]), np.array([.1, .3, .8])
        for d in (1, 5):
            rng = np.random.default_rng(42)
            y = rng.normal(theta[:, None], 1, size=(len(theta), d))
            w = rng.chisquare(5, len(theta))
            x = y/np.sqrt(w[:, None]/5)
            model = LikelihoodModel('student_t', d)
            actual = model.sample(np.random.default_rng(42), theta)
            np.testing.assert_array_equal(actual, x)
            np.testing.assert_allclose(model.log_increment(actual, a), noncentral_t_log_lr(x, a), atol=2e-12)

    def test_new_families_ebh_and_stopping_audit(self):
        a = mean_grid(200)
        theta = a * np.random.default_rng(0).binomial(1, .1, len(a))
        for family, d in [('gaussian', 5), ('student_t', 1), ('student_t', 5)]:
            model = LikelihoodModel(family, d)
            moments = model.moments(a)
            variance = np.maximum(moments['variance_null'], moments['variance_alternative'])
            for construction in ('Oracle', 'Adaptive'):
                for method in METHODS:
                    result = simulate(theta, np.array([200, 1100]), 8, .05, method, construction, 123,
                                      stopping_times=True, diagnostics=True, model=model, audit=True)
                    np.testing.assert_array_equal(np.isfinite(result['hit_time']).sum(1),
                                                  result['rejected'].sum(1))
                    self.assertTrue(np.all(result['pulls'].sum(1) <= 1100))
                    self.assertTrue(np.isfinite(result['log_e']).all())
                    self.assertTrue(np.all(result['cumulative_variance'] >= 0))
                    if construction == 'Oracle':
                        np.testing.assert_allclose(result['cumulative_variance'], result['pulls'] * variance)

    def test_corrected_mean_and_past_only_adaptive_update(self):
        scale = quad(lambda w: np.sqrt(5/w) * chi2.pdf(w, 5), 0, np.inf)[0]
        theta = np.array([.02, 0.])
        for family in ('gaussian', 'student_t'):
            for d in (1, 5):
                model = LikelihoodModel(family, d)
                self.assertAlmostEqual(model.mean_scale, scale if family == 'student_t' else 1., places=12)
                initial = simulate(theta, np.array([2]), 8, .05, 'e-PS', 'Adaptive', 123,
                                   model=model, diagnostics=True)
                np.testing.assert_array_equal(initial['log_e'], np.zeros((8, 2)))
                np.testing.assert_array_equal(initial['cumulative_variance'], np.zeros((8, 2)))
                rng = np.random.default_rng(123)
                first = model.sample(rng, np.full(8, theta[0]))
                model.sample(rng, np.full(8, theta[1]))
                # The third pull starts the second initialization round.
                third = model.sample(rng, np.full(8, theta[0]))
                estimate = first.mean(axis=1) / model.mean_scale
                expected = model.log_increment(third, estimate)
                actual = simulate(theta, np.array([3]), 8, .05, 'e-PS', 'Adaptive', 123,
                                  model=model, diagnostics=True, audit=True)
                np.testing.assert_allclose(actual['second_log_e'][:, 0], expected)
                np.testing.assert_allclose(actual['cumulative_variance'][:, 0], model.variance_proxy(estimate))
                np.testing.assert_array_equal(actual['cumulative_variance'][:, 1], 0.)

    def test_signed_adaptive_parameters_have_unit_null_expectation(self):
        a = np.array([-10., -4., -.5, 0., .5, 4., 10.])
        for family in ('gaussian', 'student_t'):
            for d in (1, 5):
                model = LikelihoodModel(family, d)
                moments = model.moments(a, 256)
                np.testing.assert_allclose(moments['null_e_expectation'], 1., atol=2e-11, rtol=0)
                proxy = model.variance_proxy(a)
                np.testing.assert_allclose(proxy, proxy[::-1], atol=1e-10)
                self.assertEqual(proxy[3], 0.)

    def test_large_signed_chi_mgf_against_independent_integral(self):
        for degrees in (6, 10):
            normalizer = (degrees/2 - 1)*np.log(2) + gammaln(degrees/2)
            for b in (-100., -21., -20., 20., 21., 100.):
                if b > 0:
                    integral = quad(lambda r: r**(degrees-1) * np.exp(-.5*(r-b)**2),
                                    max(0., b-15), b+15, epsrel=1e-12)[0]
                    expected = np.log(integral) + b*b/2 - normalizer
                else:
                    integral = quad(lambda u: u**(degrees-1) * np.exp(-u-u*u/(2*b*b)),
                                    0, np.inf, epsrel=1e-12)[0]
                    expected = np.log(integral) - degrees*np.log(-b) - normalizer
                self.assertAlmostEqual(float(log_chi_mgf(b, degrees)), expected, places=10)

    def test_large_adaptive_variance_converges(self):
        a = np.array([-50., -20., 0., 20., 50.])
        for d in (1, 5):
            model = LikelihoodModel('student_t', d)
            actual = model.variance_proxy(a)
            moments = model.moments(a, 2*int(np.ceil(8*np.sqrt(d)*50)))
            expected = np.maximum(moments['variance_null'], moments['variance_alternative'])
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
            self.assertTrue(np.isfinite(actual).all())


if __name__ == '__main__':
    unittest.main()
