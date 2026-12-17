"""Detector, finite-stream data contract, and readable one-token reference loop."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np

from bandit.simulation import loglog_score_variance

METHODS = ('e-PS', 'Greedy', 'Uniform')


def log_increments(pivots, lam=.25):
    """log(1 - lambda - lambda*log(1-zeta_w)), in float64."""
    z = np.asarray(pivots, dtype=np.float64)
    if not 0 < lam < 1 or np.any(~np.isfinite(z)) or np.any((z <= 0) | (z >= 1)):
        raise ValueError('Require lambda in (0,1) and finite pivots strictly in (0,1)')
    return np.log1p(-lam * (1 + np.log1p(-z)))


def ebh(log_e, alpha):
    if not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    k = len(log_e)
    limits = np.log(k / (alpha * np.arange(1, k + 1)))
    passing = np.flatnonzero(np.sort(log_e)[::-1] >= limits)
    return log_e >= limits[passing[-1]] if len(passing) else np.zeros(k, dtype=bool)


@dataclass
class Pool:
    increments: np.ndarray
    lengths: np.ndarray
    nonnull: np.ndarray
    variance: np.ndarray
    prompt_ids: np.ndarray
    sha256: str


def load_pool(path, holdout=50, lam=.25, multiplier=1.):
    """Calibration uses only a disjoint prefix, never evaluation-token evidence."""
    if holdout < 2 or not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('Require holdout >= 2 and positive variance multiplier')
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        z = data['pivots'].astype(np.float64)
        raw_lengths = data['lengths']
        lengths = raw_lengths.astype(np.int64)
        truth = data['nonnull']
        prompts = data['prompt_ids'].astype(np.int64)
        if (z.ndim != 2 or lengths.shape != (len(z),) or truth.shape != (len(z),)
                or truth.dtype != np.bool_ or prompts.shape != (len(z),)
                or np.any(raw_lengths != lengths) or np.any(prompts < 0)
                or np.any(lengths <= holdout) or np.any(lengths > z.shape[1])):
            raise ValueError('Invalid finite-stream pool shapes or lengths')
        valid = np.arange(z.shape[1])[None, :] < lengths[:, None]
        values = np.zeros_like(z)
        values[valid] = log_increments(z[valid], lam)
        if np.any(~np.isnan(z[~valid])):
            raise ValueError('Require NaN padding beyond each stream length')
        variance = multiplier * values[:, :holdout].var(axis=1, ddof=1)
        return Pool(np.ascontiguousarray(values[:, holdout:]), lengths - holdout,
                    truth.copy(), variance, prompts,
                    hashlib.sha256(path.read_bytes()).hexdigest())


def stitched_score_variance(variance, counts, n_arms):
    """Section 6 rule with V=n times the held-out log-increment variance."""
    return loglog_score_variance(counts * variance, counts, n_arms)


def simulate_reference(increments, lengths, truth, variance, budgets, alpha,
                       method, uniforms, normals):
    """No recycling: after exhaustion a stream keeps its e-value but is ineligible.

    Budgets include one round-robin evaluation read per stream, but exclude
    calibration. The first e-BH step uses the entire warm-up at read K.
    The returned actual_reads records early exhaustion of every eligible stream.
    Rejected streams are frozen but still participate in the full e-BH step-up.
    """
    k = len(lengths)
    if np.any(lengths < 1):
        raise ValueError('Warm-up requires an evaluation token from each stream')
    counts = np.zeros(k, dtype=np.int64)
    wealth = np.zeros(k)
    rejected = np.zeros(k, dtype=bool)
    saved = [[] for _ in range(7)]
    trace = []
    reads = checkpoint = 0
    for t in range(1, int(budgets[-1]) + 1):
        eligible = ~rejected & (counts < lengths)
        arm = -1
        if eligible.any():
            if t <= k:
                arm = t - 1
            elif method == 2:
                candidates = np.flatnonzero(eligible)
                arm = candidates[int(uniforms[t - 1] * len(candidates))]
            elif method == 1:
                candidates = np.flatnonzero(eligible & (wealth == wealth[eligible].max()))
                arm = candidates[int(uniforms[t - 1] * len(candidates))]
            elif method == 0:
                n = np.maximum(counts, 1)
                score = wealth / n + np.sqrt(stitched_score_variance(variance, n, k)) * normals[t - 1]
                arm = int(np.argmax(np.where(eligible, score, -np.inf)))
            else:
                raise ValueError('Unknown method')
            wealth[arm] += increments[arm, counts[arm]]
            counts[arm] += 1
            reads += 1
            if t >= k:
                updated = ebh(wealth, alpha)
                assert np.all(~rejected | updated)
                rejected = updated
        trace.append(arm)
        if t == budgets[checkpoint]:
            discoveries = rejected.sum()
            values = ((rejected & truth).sum() / max(truth.sum(), 1),
                      (rejected & ~truth).sum() / max(discoveries, 1),
                      counts.copy(), rejected.copy(), wealth.copy(), reads,
                      np.sum(~rejected & (counts == lengths)))
            for dest, value in zip(saved, values):
                dest.append(value)
            checkpoint += 1
            if checkpoint == len(budgets):
                break
    return (*[np.asarray(x) for x in saved], np.asarray(trace))
