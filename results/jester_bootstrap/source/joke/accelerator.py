"""Exact, one-rating-at-a-time simulation; Numba only removes Python overhead.

The reference implementation in jester.py uses the repository policy helpers.
This loop caches their scalar scores and implements the same e-BH step-up rule.
Tests replay identical random draws through both implementations.
"""
import numpy as np
from numba import njit
from numba.typed import List


def bootstrap_streams(seed, k):
    """Recreate the same independent per-joke streams for each policy in a trial."""
    return List([np.random.default_rng([seed, arm]) for arm in range(k)])


@njit(cache=True)
def ebh_mask(log_e, thresholds):
    ordered = np.sort(log_e)[::-1]
    rank = 0
    for i in range(len(ordered)):
        if ordered[i] >= thresholds[i]:
            rank = i + 1
    if rank == 0:
        return np.zeros(len(log_e), dtype=np.bool_)
    return log_e >= thresholds[rank - 1]


@njit(cache=True, nogil=True)
def simulate(pool, offsets, lengths, nonnull, budgets, lambdas, variance_numerator,
             alpha, method, seed, replay_uniforms, replay_normals, audit=False,
             outcome_rngs=None):
    """method: 0=e-PS, 1=Greedy, 2=Uniform; each budget includes initialization.

    Empty replay arrays select the production RNG. Nonempty arrays allow exact
    comparison with the Python reference, including random tie breaking.
    The variance numerator is indexed by local pull count. Test the whole
    family after the first round-robin pass, then after each new rating.
    """
    np.random.seed(seed)
    k = len(lengths)
    counts = np.zeros(k, dtype=np.int64)
    log_e = np.zeros(k)
    rejected = np.zeros(k, dtype=np.bool_)
    score_mean = np.zeros(k)
    score_sd = np.zeros(k)
    thresholds = np.log(k / (alpha * np.arange(1, k + 1)))
    minimum_threshold = np.log(1 / alpha)
    tpp = np.zeros(len(budgets))
    fdp = np.zeros(len(budgets))
    checkpoint_counts = np.zeros((len(budgets), k), dtype=np.int64)
    checkpoint_rejected = np.zeros((len(budgets), k), dtype=np.bool_)
    checkpoint_log_e = np.zeros((len(budgets), k))
    trace = np.empty(budgets[-1] if audit else 0, dtype=np.int64)
    truth_count = np.sum(nonnull)
    checkpoint = 0
    available_count = k
    replay = len(replay_uniforms) > 0
    if not replay and outcome_rngs is None:
        raise ValueError('Production runs require a bootstrap stream for each joke')
    for t in range(1, budgets[-1] + 1):
        if available_count > 0:
            choice_u = replay_uniforms[t - 1, 0] if replay else np.random.random()
            if t <= k:
                arm = t - 1
            elif method == 2:
                rank = int(choice_u * available_count)
                arm = 0
                for i in range(k):
                    if not rejected[i]:
                        if rank == 0:
                            arm = i
                            break
                        rank -= 1
            elif method == 1:
                best = -np.inf
                ties = 0
                for i in range(k):
                    if not rejected[i]:
                        if log_e[i] > best:
                            best = log_e[i]
                            ties = 1
                        elif log_e[i] == best:
                            ties += 1
                rank = int(choice_u * ties)
                arm = 0
                for i in range(k):
                    if not rejected[i] and log_e[i] == best:
                        if rank == 0:
                            arm = i
                            break
                        rank -= 1
            else:
                best = -np.inf
                arm = 0
                for i in range(k):
                    if not rejected[i]:
                        z = replay_normals[t - 1, i] if replay else np.random.standard_normal()
                        score = score_mean[i] + score_sd[i] * z
                        if score > best:
                            best = score
                            arm = i
            if audit:
                trace[t - 1] = arm
                assert not rejected[arm]
            if outcome_rngs is not None:
                index = outcome_rngs[arm].integers(0, lengths[arm])
            else:
                index = int(replay_uniforms[t - 1, 1] * lengths[arm])
            y = pool[offsets[arm] + index]
            counts[arm] += 1
            n = counts[arm]
            lam = lambdas[n]
            increment = -lam * y / 10 - lam * lam / 2
            log_e[arm] += increment
            score_mean[arm] = log_e[arm] / n
            score_sd[arm] = np.sqrt(variance_numerator[n]) / n
            # Earlier warm-up ratings may qualify even when the last one does
            # not. Only after that full test can we skip impossible changes.
            if t == k or (t > k and increment > 0 and log_e[arm] >= minimum_threshold):
                updated = ebh_mask(log_e, thresholds)
                if audit:
                    assert np.all(~rejected | updated)
                rejected = updated
                available_count = k - np.sum(rejected)
            if audit:
                if t < k:
                    assert not np.any(rejected)
                else:
                    assert np.all(rejected == ebh_mask(log_e, thresholds))
        elif audit:
            trace[t - 1] = -1
        if t == budgets[checkpoint]:
            discoveries = np.sum(rejected)
            true_discoveries = np.sum(rejected & nonnull)
            tpp[checkpoint] = true_discoveries / max(truth_count, 1)
            fdp[checkpoint] = (discoveries - true_discoveries) / max(discoveries, 1)
            checkpoint_counts[checkpoint] = counts
            checkpoint_rejected[checkpoint] = rejected
            checkpoint_log_e[checkpoint] = log_e
            checkpoint += 1
            if checkpoint == len(budgets):
                break
    return tpp, fdp, checkpoint_counts, checkpoint_rejected, checkpoint_log_e, trace
