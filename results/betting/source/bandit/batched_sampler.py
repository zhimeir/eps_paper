"""Past-only batched allocation for Galaxy Zoo IID votes."""
import numpy as np
from .simulation import eps_scores, greedy_ties


def allocation_probabilities(method, log_e, counts, variance, remaining, rng,
                             draws=32, variance_multiplier=1.):
    available = np.asarray(remaining) > 0
    probabilities = np.zeros(len(available))
    if not available.any():
        return probabilities
    unseen = available & (counts == 0)
    if unseen.any() and method != "Uniform":
        probabilities[unseen] = 1/unseen.sum()
    elif method == "Uniform":
        probabilities[available] = 1/available.sum()
    elif method == "Greedy":
        tied = greedy_ties(log_e, available)
        probabilities[tied] = 1/tied.sum()
    elif method == "e-PS":
        if draws < 1:
            raise ValueError("At least one e-PS probability draw required")
        safe_counts = np.maximum(counts, 1)
        # Monte Carlo probabilities for the e-PS Gaussian winner rule;
        # memory is O(64 K), not O(K^2).
        for start in range(0, draws, 64):
            size = min(64, draws-start)
            normals=rng.standard_normal((size,len(log_e)))
            scores = eps_scores(log_e, safe_counts, variance, variance_multiplier, normals)
            scores[:, ~available] = -np.inf
            probabilities += np.bincount(scores.argmax(axis=1), minlength=len(log_e)) / draws
    else:
        raise ValueError(f"Unknown sampling method {method}")
    return probabilities



def capped_multinomial(probabilities, budget, capacity, rng):
    """Freeze integer allocations, redistributing overflow without revealing cells."""
    capacity = np.asarray(capacity, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=float)
    if (budget < 0 or np.any(capacity < 0) or probabilities.shape != capacity.shape
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)):
        raise ValueError("Invalid allocation inputs")
    todo = min(int(budget), int(capacity.sum()))
    allocated = np.zeros_like(capacity)
    while todo:
        room = capacity - allocated
        weights = np.where(room > 0, probabilities, 0.)
        if not weights.any():
            raise ValueError('Allocation has no positive probability on arms with capacity')
        proposed = rng.multinomial(todo, weights/weights.sum())
        taken = np.minimum(proposed, room)
        allocated += taken
        todo -= int(taken.sum())
    allocated.flags.writeable = False
    return allocated



