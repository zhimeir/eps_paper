"""Likelihood ratios for Section 6 Gaussian and noncentral-t families.

Student-t uses X=(Z+theta*1_d)/sqrt(W/nu), with one shared W per vector.
Adaptive parameters are pooled sample means, corrected for the t mean scale.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import gammaln, hyperu, log_ndtr, pbdv, roots_jacobi


def log_chi_mgf(b, degrees):
    """log E[exp(b R)], R~chi(degrees), including large signed arguments.

    Central arguments use the parabolic-cylinder integral. Its equivalent
    positive recurrence and negative-argument Tricomi form avoid overflow
    for the unbounded parameter estimates arising with Student-t data.
    """
    b = np.asarray(b, dtype=float)
    normalizer = (degrees / 2 - 1) * np.log(2) + gammaln(degrees / 2)
    result = np.empty_like(b)
    central = np.abs(b) <= 20
    z = b[central]
    result[central] = gammaln(degrees) - normalizer + z*z/4 + np.log(pbdv(-degrees, -z)[0])
    positive = b > 20
    z = b[positive]
    log_z = np.log(z)
    previous = z*z/2 + .5*np.log(2*np.pi) + log_ndtr(z)
    current = np.logaddexp(0, log_z + previous)
    for power in range(2, degrees):
        previous, current = current, np.logaddexp(log_z + current, np.log(power - 1) + previous)
    result[positive] = current - normalizer
    negative = b < -20
    z = b[negative]
    result[negative] = (gammaln(degrees) - (degrees - 1)*np.log(2) - gammaln(degrees/2)
                        + np.log(hyperu(degrees/2, .5, z*z/2)))
    result[b == 0] = 0.
    return result


def noncentral_t_log_lr(x, alternative, df=5):
    """Joint log f_{a*1_d}(x)/f_0(x); last axis indexes coordinates."""
    x = np.asarray(x)
    d = x.shape[-1]
    a = np.asarray(alternative)
    b = a*x.sum(axis=-1)/np.sqrt(df + (x*x).sum(axis=-1))
    return -.5*d*a*a + log_chi_mgf(b, df+d)


@lru_cache(maxsize=32)
def angular_quadrature(degrees, order):
    q, weights = roots_jacobi(order, (degrees-3)/2, (degrees-3)/2)
    return q, weights / weights.sum()


@dataclass(frozen=True)
class LikelihoodModel:
    family: str
    dimension: int
    df: int = 5

    def __post_init__(self):
        if self.family not in ('gaussian', 'student_t') or self.dimension not in (1, 5):
            raise ValueError('Supported families: gaussian/student_t; dimensions: 1/5')
        if self.df != 5:
            raise ValueError('not supported!')

    @property
    def mean_scale(self):
        """E[X_j]/theta, used to estimate the scalar noncentrality parameter."""
        if self.family == 'gaussian':
            return 1.
        return np.sqrt(self.df/2) * np.exp(gammaln((self.df-1)/2) - gammaln(self.df/2))

    def sample(self, rng, theta):
        theta = np.asarray(theta)
        x = rng.normal(theta[:, None], 1, size=(len(theta), self.dimension))
        if self.family == 'student_t':
            x /= np.sqrt(rng.chisquare(self.df, size=len(theta))[:, None] / self.df)
        return x

    def log_increment(self, x, coefficient):
        if self.family == 'gaussian':
            return coefficient*x.sum(axis=1) - .5*self.dimension*coefficient**2
        return noncentral_t_log_lr(x, coefficient, self.df)

    def moments(self, alternative, order=128):
        """Null/alternative log-LR moments without actual truth labels.

        Under H0, Q is one coordinate of the uniform sphere in R^(nu+d).
        Alternative expectations weight this angular law by the likelihood ratio.
        """
        a = np.asarray(alternative)
        d = self.dimension
        if self.family == 'gaussian':
            v = d*a*a
            return {'mean_null': -.5*v, 'mean_alternative': .5*v,
                    'variance_null': v, 'variance_alternative': v,
                    'null_e_expectation': np.ones_like(a)}
        m = self.df+d
        q, weights = angular_quadrature(m, order)
        log_lr = -.5*d*a[None, :]**2 + log_chi_mgf(np.sqrt(d)*q[:, None]*a[None, :], m)
        tilted_weights = weights[:, None] * np.exp(log_lr)
        expectation = tilted_weights.sum(axis=0)
        tilted_weights /= expectation
        mean0 = weights @ log_lr
        mean1 = (tilted_weights * log_lr).sum(axis=0)
        return {'mean_null': mean0, 'mean_alternative': mean1,
                'variance_null': weights @ (log_lr - mean0)**2,
                'variance_alternative': (tilted_weights * (log_lr - mean1)**2).sum(axis=0),
                'null_e_expectation': expectation}

    def variance_proxy(self, coefficient):
        """Predictable per-pull proxy at the chosen likelihood parameter.

        For Student-t, use max(Var_0(log LR), Var_coefficient(log LR)).
        Quadrature order grows with the fitted noncentrality to resolve its
        concentration near an endpoint of the angular integration interval.
        """
        a = np.asarray(coefficient)
        if self.family == 'gaussian':
            return self.dimension * a*a
        result = np.zeros_like(a)
        active = a != 0
        if np.any(active):
            order = max(128, int(np.ceil(8 * np.sqrt(self.dimension) * np.max(np.abs(a[active])))))
            moments = self.moments(a[active], order)
            result[active] = np.maximum(moments['variance_null'], moments['variance_alternative'])
        if not np.all(np.isfinite(result)):
            raise ArithmeticError('Nonfinite log-likelihood variance proxy')
        return result
