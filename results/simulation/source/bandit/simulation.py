"""Bandit policies, e-process updates, and e-BH discovery bookkeeping.

This module performs no file I/O or plotting.
"""
from __future__ import annotations

import numpy as np
from scipy.special import zeta

from .models import LikelihoodModel

METHODS = ('e-PS', 'Uniform', 'Greedy', 'UCB')
CONSTRUCTIONS = ('Oracle', 'Adaptive', 'Betting')
INITIAL_PULLS = {'Oracle': 1, 'Adaptive': 5, 'Betting': 1}
STITCHED_A = (2**.25 + 2**(-.25))**2 / 2


def ebh(log_e: np.ndarray, alpha: float) -> np.ndarray:
    """Full e-BH step-up rule, vectorized over trials; all arithmetic in logs."""
    k = log_e.shape[-1]
    thresholds = np.log(k / (alpha * np.arange(1, k + 1)))
    ordered = np.sort(log_e, axis=-1)[..., ::-1]
    ranks = np.arange(1, k + 1)
    r = np.max(np.where(ordered >= thresholds, ranks, 0), axis=-1)
    cutoff = np.log(k / (alpha * np.maximum(r, 1)))
    return (r[..., None] > 0) & (log_e >= cutoff[..., None])


def log_increment(x: np.ndarray, coefficient: np.ndarray) -> np.ndarray:
    """log N(coefficient,1)(x)/N(0,1)(x)."""
    return coefficient * x - 0.5 * coefficient**2


def mean_grid(arms):
    """Specified scalar alternatives, equally spaced from 0.02 to 1.00."""
    return np.linspace(.02, 1., arms)


def betting_coefficient(pull, alpha):
    """joke rating schedule at the arm's upcoming local pull, starting at 1."""
    return np.sqrt(2 * np.log(2 / alpha) / (pull * np.log1p(pull)))


def ucb_scores(log_e, counts, score_variance):
    """L/n + sqrt(2*score_variance), using the same variance as e-PS."""
    return log_e / counts + np.sqrt(2 * score_variance)


def variance_parameters(c, delta, multiplier, s):
    """Validate the single supported exploration rule."""
    if not np.isfinite(c) or c <= 0:
        raise ValueError('variance_c must be finite and positive')
    if not 0 < delta < 1:
        raise ValueError('variance_delta must be in (0,1)')
    if not np.isfinite(s) or s <= 1:
        raise ValueError('variance_s must be finite and greater than 1')
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('variance_multiplier must be finite and positive')
    return c, delta, multiplier, s


def loglog_score_variance(cumulative_variance, counts, n_arms, s=2.,
                          c=1., delta=.1, multiplier=.1 / STITCHED_A):
    """Polynomial stitched score variance with epoch budget proportional to (j+1)^(-s)."""
    w = np.maximum(cumulative_variance, c)
    # Match the paper's one-sided error budget of delta/(8*K) per arm.
    return multiplier * STITCHED_A * w / counts**2 * (
        np.log(8 * n_arms * zeta(s) / delta) + s * np.log1p(np.log2(w / c)))


def eps_scores(log_e, counts, cumulative_variance, variance_multiplier, normals):
    """e-PS scores from a supplied variance numerator and positive counts.

    Used by the real-data allocation policies with externally supplied draws.
    """
    score_variance = cumulative_variance / counts**2
    score_variance *= variance_multiplier
    return log_e / counts + normals * np.sqrt(score_variance)


def greedy_ties(log_e, available):
    """Eligible maximizers of current log wealth, with uniform tie breaking."""
    values = np.where(available, log_e, -np.inf)
    return available & (values == values.max(axis=-1, keepdims=True))


def record_discovery_hits(hit_time, hit_fdp, rows, previous, updated, nonnull, t):
    """Record all newly crossed targets, including multiple e-BH rejections at once."""
    old_count, new_count = previous.sum(axis=1), updated.sum(axis=1)
    targets = np.arange(1, updated.shape[1] + 1)
    crossed = (targets[None, :] > old_count[:, None]) & (targets[None, :] <= new_count[:, None])
    local_rows, columns = np.nonzero(crossed)
    fdp = (updated & ~nonnull).sum(axis=1) / np.maximum(new_count, 1)
    hit_time[rows[local_rows], columns] = t
    hit_fdp[rows[local_rows], columns] = fdp[local_rows]


def simulate(theta, budgets, trials, alpha, method, construction, seed,
             variance_c=1., variance_delta=.1, variance_multiplier=.1 / STITCHED_A,
             audit=False, diagnostics=False,
             stopping_times=False,
             model=LikelihoodModel('gaussian', 1), *, variance_s=2.):
    """Independent trials using the fixed-range grid and accumulated variance proxy.

    By default, e-PS draws mean log-evidence scores with the stitched loglog
    variance at s=2, a=0.1, c=1 and delta=0.1.
    UCB uses the same variance with no log-count factor. Adaptive
    coefficients use past observations. Betting uses the deterministic Section
    7.1 schedule for univariate Gaussian observations. Initialize with one pull
    per Oracle or Betting arm, or five per Adaptive arm, freezing rejected arms
    immediately.
    """
    if method not in METHODS or construction not in CONSTRUCTIONS:
        raise ValueError('Unknown method or e-process construction')
    if construction == 'Betting' and (model.family != 'gaussian' or model.dimension != 1):
        raise ValueError('Betting requires univariate Gaussian observations')
    variance_c, variance_delta, variance_multiplier, variance_s = variance_parameters(
        variance_c, variance_delta, variance_multiplier, variance_s)
    initial_pulls = INITIAL_PULLS[construction]
    theta = np.asarray(theta, dtype=float)
    if theta.ndim == 1:
        theta = np.broadcast_to(theta, (trials, theta.size))
    elif theta.ndim != 2 or theta.shape[0] != trials:
        raise ValueError('theta must have shape (arms,) or (trials, arms)')
    k = theta.shape[1]
    rng = np.random.default_rng(seed)
    shape = (trials, k)
    n = np.zeros(shape, dtype=np.int64)
    mean = np.zeros(shape)
    cumulative_variance = np.zeros(shape)
    log_e = np.zeros(shape)
    rejected = np.zeros(shape, dtype=bool)
    if diagnostics:
        second_log_e = np.full(shape, np.nan)
        second_pull_time = np.zeros(shape, dtype=np.int64)
    if stopping_times:
        hit_time = np.full(shape, np.nan)
        hit_fdp = np.full(shape, np.nan)
    nonnull = theta != 0
    alternative = mean_grid(k)
    fixed_variance = model.variance_proxy(alternative) if construction == 'Oracle' else None
    mean_scale = model.mean_scale
    tpp = np.empty((trials, len(budgets)))
    fdp = np.empty_like(tpp)
    checkpoint = 0
    # No e-BH threshold is below 1/alpha.
    smallest_threshold = np.log(1 / alpha)
    for t in range(1, int(budgets[-1]) + 1):
        rows = np.flatnonzero(~rejected.all(axis=1))
        if len(rows):
            available = ~rejected[rows]
            initializing = (np.any(available & (n[rows] < initial_pulls), axis=1)
                            if initial_pulls > 1 else np.zeros(len(rows), dtype=bool))
            if t <= k:
                arms = np.full(len(rows), t - 1, dtype=int)
                # An unobserved e-value is 1, so this arm cannot be rejected.
            elif initializing.all():
                arms = np.argmin(np.where(available, n[rows], np.iinfo(np.int64).max), axis=1)
            elif method == 'Uniform':
                # Select a uniform rank among currently available arms.
                rank = (rng.random(len(rows)) * available.sum(axis=1)).astype(int)
                arms = np.argmax(available.cumsum(axis=1) > rank[:, None], axis=1)
            elif method == 'Greedy':
                # Random tie breaking, including equal initial adaptive e-values.
                tied = greedy_ties(log_e[rows], available)
                rank = (rng.random(len(rows)) * tied.sum(axis=1)).astype(int)
                arms = np.argmax(tied.cumsum(axis=1) > rank[:, None], axis=1)
            else:
                counts = n[rows]
                proxy = cumulative_variance[rows]
                score_variance = loglog_score_variance(
                    proxy, counts, k, variance_s, variance_c, variance_delta, variance_multiplier)
                if method == 'UCB':
                    draws = ucb_scores(log_e[rows], counts, score_variance)
                else:
                    draws = log_e[rows] / counts + rng.standard_normal(counts.shape) * np.sqrt(score_variance)
                arms = np.argmax(np.where(available, draws, -np.inf), axis=1)
            if initializing.any():
                # Round-robin warmup of eligible arms; freeze early rejections.
                arms[initializing] = np.argmin(np.where(
                    available[initializing], n[rows[initializing]],
                    np.iinfo(np.int64).max), axis=1)
            assert not rejected[rows, arms].any()
            if construction == 'Oracle':
                coefficient = alternative[arms]
            elif construction == 'Betting':
                coefficient = betting_coefficient(n[rows, arms] + 1, alpha)
            else:
                coefficient = mean[rows, arms].copy()
            variance = fixed_variance[arms] if construction == 'Oracle' else model.variance_proxy(coefficient)
            x = model.sample(rng, theta[rows, arms])
            increment = model.log_increment(x, coefficient)
            cumulative_variance[rows, arms] += variance
            log_e[rows, arms] += increment
            n[rows, arms] += 1
            if diagnostics:
                second = n[rows, arms] == 2
                second_log_e[rows[second], arms[second]] = log_e[rows[second], arms[second]]
                second_pull_time[rows[second], arms[second]] = t
            if construction == 'Adaptive':
                mean[rows, arms] += (x.mean(axis=1) / mean_scale - mean[rows, arms]) / n[rows, arms]
            # Only one e-value changes. A decrease cannot create a rejection;
            # an increase below every possible cutoff cannot create one either.
            candidates = rows[(increment > 0) &
                              (log_e[rows, arms] >= smallest_threshold)]
            if len(candidates):
                updated = ebh(log_e[candidates], alpha)
                assert np.all(~rejected[candidates] | updated)
                if stopping_times:
                    record_discovery_hits(hit_time, hit_fdp, candidates,
                                          rejected[candidates], updated, nonnull[candidates], t)
                rejected[candidates] = updated
        if audit:
            np.testing.assert_array_equal(rejected, ebh(log_e, alpha))
        if t == budgets[checkpoint]:
            discoveries = rejected.sum(axis=1)
            tpp[:, checkpoint] = (rejected & nonnull).sum(axis=1) / np.maximum(nonnull.sum(axis=1), 1)
            fdp[:, checkpoint] = (rejected & ~nonnull).sum(axis=1) / np.maximum(discoveries, 1)
            checkpoint += 1
            if checkpoint == len(budgets):
                break
    result = {'tpp': tpp, 'fdp': fdp, 'pulls': n,
              'rejected': rejected, 'log_e': log_e}
    if stopping_times:
        final_fdp = (rejected & ~nonnull).sum(axis=1) / np.maximum(rejected.sum(axis=1), 1)
        result.update(hit_time=hit_time, hit_fdp=hit_fdp,
                      capped_time=np.where(np.isnan(hit_time), budgets[-1], hit_time),
                      capped_fdp=np.where(np.isnan(hit_fdp), final_fdp[:, None], hit_fdp))
    if diagnostics:
        result.update(second_log_e=second_log_e, second_pull_time=second_pull_time,
                      cumulative_variance=cumulative_variance)
    return result
