"""Sequential sampling and e-BH. This stage uses NumPy only."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from settings import METHODS, cell_path, fingerprint, read_cell, save_npz, seed


def log_increments(y, weight):
    """Su, Wang & Zhao (2026), §4.2, fixed weight and g(p) = -log(p)."""
    return np.log1p(weight * (-np.log1p(-y) - 1.0))


def load_pool(cfg, data, pool):
    cells = len(cfg["prompts"]) * len(cfg["temperatures"])
    parts = [read_cell(cfg, cell_path(data, pool, i), pool, i) for i in range(cells)]
    pivots = np.concatenate([part[0] for part in parts])
    lengths = np.concatenate([part[1] for part in parts])
    digest = sha256(pivots.tobytes() + lengths.tobytes()).hexdigest()
    return log_increments(pivots, cfg["lambda"]), lengths, digest


def calibrate(cfg, data):
    """Pool 0 is independent of every evaluation pool. Each cell has one variance."""
    increments, lengths, digest = load_pool(cfg, data, 0)
    width = cfg["watermarked"] + cfg["unmarked"]
    variances = []
    for start in range(0, len(lengths), width):
        observed = [increments[j, :lengths[j]] for j in range(start, start + width)]
        variances.append(np.var(np.concatenate(observed), ddof=1))
    proxy = cfg["variance_multiplier"] * np.array(variances)
    if not np.all(np.isfinite(proxy) & (proxy > 0)):
        raise ValueError("Invalid holdout variance. Check the generated pivots.")
    return proxy, digest


def e_bh(log_e, boundaries):
    """Step up over all K arms, including frozen and exhausted arms."""
    order = np.argsort(-log_e)
    passing = np.flatnonzero(log_e[order] >= boundaries)
    rejected = np.zeros(len(log_e), dtype=bool)
    if passing.size:
        rejected[order[:passing[-1] + 1]] = True
    return rejected


def select_arm(method, active, log_e, counts, proxy, rng):
    if method == "Uniform":
        available = np.flatnonzero(active)
        return available[rng.integers(len(available))]
    if method == "Greedy":
        score = log_e.copy()
    elif method == "e-PS":
        score = log_e / counts + np.sqrt(proxy / counts) * rng.standard_normal(len(counts))
    else:
        raise ValueError(f"Unknown method {method}")
    score[~active] = -np.inf
    return score.argmax()


def simulate(increments, lengths, proxy, method, cfg, rng, *, check_every_step=False):
    """Return first rejection times (0 if unrejected) and actual read counts.

    Truth labels are unavailable to this function. The random ordering of the
    sampled subset also breaks Greedy ties without inspecting the pool labels.
    """
    k = len(lengths)
    warmup_end = k * cfg["warmup"]
    if np.min(lengths) < cfg["warmup"]:
        raise ValueError("The warm-up exceeds an available stream.")
    boundaries = np.log(k / (cfg["alpha"] * np.arange(1, k + 1)))
    counts = np.zeros(k, dtype=np.int32)
    log_e = np.zeros(k)
    rejected_at = np.zeros(k, dtype=np.int32)
    active = np.ones(k, dtype=bool)

    for t in range(1, cfg["budget"] + 1):
        if t <= warmup_end:
            arm = (t - 1) % k
        else:
            if not active.any():
                break
            arm = select_arm(method, active, log_e, counts, proxy, rng)

        increment = increments[arm, counts[arm]]
        log_e[arm] += increment
        counts[arm] += 1
        if counts[arm] == lengths[arm]:
            active[arm] = False
        if t < warmup_end:
            continue

        # Only one unrejected value changed. A decrease cannot create a
        # rejection, and every e-BH cutoff is at least 1/alpha.
        if t > warmup_end and not check_every_step:
            if increment <= 0 or log_e[arm] < boundaries[-1]:
                continue

        current = e_bh(log_e, boundaries)
        if np.any((rejected_at > 0) & ~current):
            raise AssertionError("e-BH revoked an earlier rejection.")
        rejected_at[current & (rejected_at == 0)] = t
        active[current] = False
    return rejected_at, counts


def trial_path(run, pool, rep):
    return Path(run) / "trials" / f"pool_{pool:02d}" / f"rep_{rep:03d}.npz"


def subset(cfg, pool, rep, size):
    rng = np.random.default_rng(seed(cfg, 3, pool, rep))
    return rng.choice(size, size=cfg["arms"], replace=False)


def read_trial(cfg, run, pool, rep):
    path = trial_path(run, pool, rep)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Complete replay before plotting.")
    with np.load(path, allow_pickle=False) as archive:
        if (archive["fingerprint"].item() != fingerprint(cfg)
                or archive["pool"].item() != pool or archive["rep"].item() != rep
                or archive["methods"].tolist() != list(METHODS)):
            raise ValueError(f"Incompatible checkpoint {path}")
        return {name: archive[name] for name in archive.files}


def replay(cfg, data, run, pools, reps):
    proxy, holdout_hash = calibrate(cfg, data)
    width = cfg["watermarked"] + cfg["unmarked"]
    for pool in pools:
        increments, lengths, pool_hash = load_pool(cfg, data, pool)
        if pool_hash == holdout_hash:
            raise ValueError("Evaluation pool duplicates the holdout.")
        for rep in reps:
            path = trial_path(run, pool, rep)
            if path.exists():
                old = read_trial(cfg, run, pool, rep)
                if old["pool_hash"] != pool_hash or old["holdout_hash"] != holdout_hash:
                    raise ValueError(f"Inputs changed for {path}. Use a fresh run directory.")
                old_proxy = old["cell_proxy"]
                if old_proxy.shape != proxy.shape or not np.allclose(
                    old_proxy, proxy, atol=1e-12, rtol=0
                ):
                    raise ValueError(f"Variance proxy changed for {path}. Use a fresh run directory.")
                continue
            ids = subset(cfg, pool, rep, len(lengths))
            local_increments = increments[ids]
            local_lengths = lengths[ids]
            local_proxy = proxy[ids // width]
            times, counts = [], []
            for method_id, method in enumerate(METHODS):
                rng = np.random.default_rng(seed(cfg, 4, pool, rep, method_id))
                first, reads = simulate(local_increments, local_lengths, local_proxy, method, cfg, rng)
                times.append(first)
                counts.append(reads)
            save_npz(path, pool=pool, rep=rep, fingerprint=fingerprint(cfg),
                     holdout_hash=holdout_hash, pool_hash=pool_hash, cell_proxy=proxy,
                     methods=METHODS, ids=ids, lengths=local_lengths, rejected_at=times,
                     counts=counts)
            if rep == 0 or (rep + 1) % 10 == 0:
                print(f"Pool {pool}, repetition {rep + 1} saved", flush=True)
        print(f"Checked replay for pool {pool}", flush=True)
