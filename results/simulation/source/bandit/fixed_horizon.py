"""Fixed-horizon z/t tests and BH under deterministic round-robin sampling."""
import numpy as np
from scipy.special import ndtr, stdtr


def bh(pvalues, alpha):
    """BH step-up rejections, vectorized over trials."""
    k = pvalues.shape[-1]
    ranks = np.arange(1, k + 1)
    passed = np.sort(pvalues, axis=-1) <= alpha * ranks / k
    count = np.max(np.where(passed, ranks, 0), axis=-1)
    return (count[..., None] > 0) & (pvalues <= alpha * count[..., None] / k)


def simulate_fixed_horizon(theta, budgets, trials, alpha, seed, model):
    """One-sided tests at fixed budgets and their first-discovery hitting times.

    Gaussian projections have known null variance one. Student-t projections
    use the usual sample-variance t statistic with n-1 degrees of freedom;
    its calibration is approximate for these nonnormal observations. Arms with
    fewer than two observations receive p=1 for the t test. Rejections are
    recomputed after every pull, without freezing arms or carrying rejections.
    Monitoring ordinary p-values does not provide anytime FDR control.
    """
    theta = np.asarray(theta, dtype=float)
    theta = np.broadcast_to(theta, (trials, theta.shape[-1]))
    k = theta.shape[1]
    rng = np.random.default_rng(seed)
    counts = np.zeros(k, dtype=int)
    mean, m2 = np.zeros_like(theta), np.zeros_like(theta)
    pvalues = np.empty((trials, len(budgets), k))
    rejected = np.empty_like(pvalues, dtype=bool)
    pulls = np.empty((len(budgets), k), dtype=int)
    p = np.ones_like(theta)
    nonnull = theta != 0
    hit_time, hit_fdp = np.full_like(theta, np.nan), np.full_like(theta, np.nan)
    max_rejections = np.zeros(trials, dtype=int)
    targets = np.arange(1, k + 1)
    checkpoint = 0
    for total in range(1, int(budgets[-1]) + 1):
        arm = (total - 1) % k
        x = model.sample(rng, theta[:, arm]).sum(axis=1) / np.sqrt(model.dimension)
        counts[arm] += 1
        delta = x - mean[:, arm]
        mean[:, arm] += delta / counts[arm]
        m2[:, arm] += delta * (x - mean[:, arm])
        n = counts[arm]
        if model.family == 'gaussian':
            p[:, arm] = ndtr(-mean[:, arm] * np.sqrt(n))
        elif n > 1:
            standard_error = np.sqrt(m2[:, arm] / (n * (n - 1)))
            p[:, arm] = stdtr(n - 1, -mean[:, arm] / standard_error)
        current = bh(p, alpha)
        discoveries = current.sum(axis=1)
        current_fdp = (current & ~nonnull).sum(axis=1) / np.maximum(discoveries, 1)
        new_rows = np.flatnonzero(discoveries > max_rejections)
        crossed = ((targets > max_rejections[new_rows, None]) &
                   (targets <= discoveries[new_rows, None]))
        rows, columns = np.nonzero(crossed)
        hit_time[new_rows[rows], columns] = total
        hit_fdp[new_rows[rows], columns] = current_fdp[new_rows[rows]]
        max_rejections[new_rows] = discoveries[new_rows]
        if total == budgets[checkpoint]:
            pvalues[:, checkpoint] = p
            rejected[:, checkpoint] = current
            pulls[checkpoint] = counts
            checkpoint += 1
    nonnull = nonnull[:, None, :]
    tpp = (rejected & nonnull).sum(axis=-1) / np.maximum(nonnull.sum(axis=-1), 1)
    fdp = (rejected & ~nonnull).sum(axis=-1) / np.maximum(rejected.sum(axis=-1), 1)
    return dict(pvalues=pvalues, rejected=rejected, pulls=pulls, tpp=tpp, fdp=fdp,
                hit_time=hit_time, hit_fdp=hit_fdp,
                capped_time=np.where(np.isnan(hit_time), budgets[-1], hit_time),
                capped_fdp=np.where(np.isnan(hit_fdp), fdp[:, -1, None], hit_fdp))
