"""Data and transparent reference simulation for the joke rating protocol."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from bandit.simulation import STITCHED_A, betting_coefficient, ebh, eps_scores, greedy_ties, loglog_score_variance

METHODS = ('e-PS', 'Greedy', 'Uniform')


@dataclass
class Ratings:
    ids: np.ndarray
    values: np.ndarray
    offsets: np.ndarray
    lengths: np.ndarray
    sha256: str

    @property
    def means(self):
        return np.add.reduceat(self.values, self.offsets) / self.lengths


def load_ratings(path):
    path = Path(path)
    with path.open() as stream:
        if stream.readline().strip() != 'userId,jokeId,rating':
            raise ValueError('Expected CSV columns userId,jokeId,rating')
    data = np.loadtxt(path, delimiter=',', skiprows=1, usecols=(1, 2))
    if (data.ndim != 2 or not np.isfinite(data).all()
            or np.any(data[:, 0] != np.floor(data[:, 0]))
            or np.any(data[:, 0] <= 0) or np.any(np.abs(data[:, 1]) > 10)):
        raise ValueError('Require positive integer joke IDs and finite ratings in [-10,10]')
    order = np.argsort(data[:, 0], kind='stable')
    ids, lengths = np.unique(data[order, 0].astype(np.int64), return_counts=True)
    offsets = np.r_[0, np.cumsum(lengths)[:-1]].astype(np.int64)
    return Ratings(ids, np.ascontiguousarray(data[order, 1]), offsets, lengths,
                   hashlib.sha256(path.read_bytes()).hexdigest())


def split_ratings(data, seed):
    """Shuffle each joke independently; floor(N/2) labels, remaining ratings pool.

    Original row positions are disjoint across the two halves. Identical numerical
    ratings can occur in both halves, as in the original dataset.
    """
    if np.any(data.lengths < 2):
        raise ValueError('Each joke requires at least two ratings for the split')
    rng = np.random.default_rng(seed)
    label_means = np.empty(len(data.ids))
    pool_means = np.empty(len(data.ids))
    lengths = data.lengths - data.lengths // 2
    offsets = np.r_[0, np.cumsum(lengths)[:-1]].astype(np.int64)
    pool = np.empty(lengths.sum())
    for k, (start, n) in enumerate(zip(data.offsets, data.lengths)):
        shuffled = rng.permutation(data.values[start:start + n])
        half = n // 2
        label_means[k] = shuffled[:half].mean()
        pool_means[k] = shuffled[half:].mean()
        pool[offsets[k]:offsets[k] + lengths[k]] = shuffled[half:]
    return pool, offsets, lengths, label_means, pool_means


def schedule(horizon, alpha):
    """Reuse the repository schedule; index 0 is an unused sentinel."""
    lambdas = np.r_[0., betting_coefficient(np.arange(1, horizon + 1), alpha)]
    return lambdas, np.cumsum(lambdas ** 2)


def score_variance_numerator(cumulative_variance, n_arms):
    """Section 6 loglog variance before dividing by the local count squared."""
    return loglog_score_variance(
        cumulative_variance, 1, n_arms, s=2., c=1., delta=.1, multiplier=.1 / STITCHED_A)


def simulate_reference(pool, offsets, lengths, nonnull, budgets, alpha, method,
                       uniforms, normals):
    """Readable implementation using shared e-BH and policy helpers, for auditing.

    Only observed ratings, counts, and e-values drive the policy. Truth labels are
    used solely for TPP/FDP evaluation. Supplied draws match accelerator replay.
    """
    k = len(lengths)
    counts = np.zeros(k, dtype=np.int64)
    log_e = np.zeros(k)
    rejected = np.zeros(k, dtype=bool)
    lambdas, cumulative_variance = schedule(int(budgets[-1]), alpha)
    variance_numerator = score_variance_numerator(cumulative_variance, k)
    trace, tpp, fdp, saved_counts, saved_rejected, saved_log_e = [], [], [], [], [], []
    for t in range(1, int(budgets[-1]) + 1):
        active = ~rejected
        if active.any():
            if t <= k:
                arm = t - 1
            elif method == 'Uniform':
                eligible = np.flatnonzero(active)
                arm = eligible[int(uniforms[t - 1, 0] * len(eligible))]
            elif method == 'Greedy':
                eligible = np.flatnonzero(greedy_ties(log_e, active))
                arm = eligible[int(uniforms[t - 1, 0] * len(eligible))]
            elif method == 'e-PS':
                scores = eps_scores(log_e, counts, variance_numerator[counts], 1., normals[t - 1])
                arm = np.argmax(np.where(active, scores, -np.inf))
            else:
                raise ValueError('Unknown policy')
            assert not rejected[arm]
            y = pool[offsets[arm] + int(uniforms[t - 1, 1] * lengths[arm])]
            counts[arm] += 1
            lam = lambdas[counts[arm]]
            log_e[arm] += -lam * y / 10 - lam ** 2 / 2
            updated = ebh(log_e, alpha)
            assert np.all(~rejected | updated)
            rejected = updated
            trace.append(arm)
        else:
            trace.append(-1)
        if t in budgets:
            r = rejected.sum()
            tpp.append((rejected & nonnull).sum() / max(nonnull.sum(), 1))
            fdp.append((rejected & ~nonnull).sum() / max(r, 1))
            saved_counts.append(counts.copy())
            saved_rejected.append(rejected.copy())
            saved_log_e.append(log_e.copy())
    return tuple(np.asarray(x) for x in (tpp, fdp, saved_counts, saved_rejected, saved_log_e, trace))
