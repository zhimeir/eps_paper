"""Exact Numba implementation; audited against the independent reference loop."""
import numpy as np
from numba import njit


@njit(cache=True)
def ebh(log_e, limits):
    ordered = np.sort(log_e)[::-1]
    rank = 0
    for i in range(len(ordered)):
        if ordered[i] >= limits[i]:
            rank = i + 1
    return log_e >= limits[rank - 1] if rank else np.zeros(len(log_e), dtype=np.bool_)


@njit(cache=True, nogil=True)
def simulate(increments, lengths, truth, score_sd, budgets, alpha, method, seed,
             uniforms, normals, audit=False):
    np.random.seed(seed)
    k, points = len(lengths), len(budgets)
    if np.any(lengths < 1):
        raise ValueError('Warm-up requires an evaluation token from each stream')
    counts = np.zeros(k, dtype=np.int64)
    wealth = np.zeros(k)
    rejected = np.zeros(k, dtype=np.bool_)
    mean, sd = np.zeros(k), np.zeros(k)
    limits = np.log(k / (alpha * np.arange(1, k + 1)))
    tpp, fdp = np.zeros(points), np.zeros(points)
    saved_counts = np.zeros((points, k), dtype=np.int64)
    saved_rejected = np.zeros((points, k), dtype=np.bool_)
    saved_wealth = np.zeros((points, k))
    saved_reads = np.zeros(points, dtype=np.int64)
    saved_exhausted = np.zeros(points, dtype=np.int64)
    trace = np.full(budgets[-1] if audit else 0, -1, dtype=np.int64)
    checkpoint = reads = 0
    replay = len(uniforms) > 0
    for t in range(1, budgets[-1] + 1):
        available = 0
        for i in range(k):
            if not rejected[i] and counts[i] < lengths[i]:
                available += 1
        if available:
            choice = uniforms[t - 1] if replay else np.random.random()
            arm = -1
            if t <= k:
                arm = t - 1
            elif method == 2:
                rank = int(choice * available)
                for i in range(k):
                    if not rejected[i] and counts[i] < lengths[i]:
                        if rank == 0:
                            arm = i
                            break
                        rank -= 1
            elif method == 1:
                best, ties = -np.inf, 0
                for i in range(k):
                    if not rejected[i] and counts[i] < lengths[i]:
                        if wealth[i] > best:
                            best, ties = wealth[i], 1
                        elif wealth[i] == best:
                            ties += 1
                rank = int(choice * ties)
                for i in range(k):
                    if not rejected[i] and counts[i] < lengths[i] and wealth[i] == best:
                        if rank == 0:
                            arm = i
                            break
                        rank -= 1
            else:
                best = -np.inf
                for i in range(k):
                    if not rejected[i] and counts[i] < lengths[i]:
                        z = normals[t - 1, i] if replay else np.random.standard_normal()
                        score = mean[i] + sd[i] * z
                        if score > best:
                            best, arm = score, i
            increment = increments[arm, counts[arm]]
            counts[arm] += 1
            reads += 1
            wealth[arm] += increment
            mean[arm] = wealth[arm] / counts[arm]
            sd[arm] = score_sd[arm, counts[arm] - 1]
            # The first step must consider all warm-up evidence, even if the
            # last stream lost wealth. Later only one unresolved stream changes.
            if t == k or (t > k and increment > 0 and wealth[arm] >= limits[-1]):
                updated = ebh(wealth, limits)
                if audit:
                    assert np.all(~rejected | updated)
                rejected = updated
            if audit:
                trace[t - 1] = arm
                if t < k:
                    assert not np.any(rejected)
                else:
                    assert np.all(rejected == ebh(wealth, limits))
        if t == budgets[checkpoint]:
            r, tp = np.sum(rejected), np.sum(rejected & truth)
            tpp[checkpoint] = tp / max(np.sum(truth), 1)
            fdp[checkpoint] = (r - tp) / max(r, 1)
            saved_counts[checkpoint] = counts
            saved_rejected[checkpoint] = rejected
            saved_wealth[checkpoint] = wealth
            saved_reads[checkpoint] = reads
            saved_exhausted[checkpoint] = np.sum(~rejected & (counts == lengths))
            checkpoint += 1
            if checkpoint == points:
                break
    return tpp, fdp, saved_counts, saved_rejected, saved_wealth, saved_reads, saved_exhausted, trace
