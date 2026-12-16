"""Predictable Bernoulli likelihood-ratio bets for the composite null p <= tau.

Only past online observations enter this class. Batched updates preserve local
vote order and compute each bet before its corresponding observation.
"""
import numpy as np


class BernoulliBettingProcess:
    def __init__(self, n_arms, threshold=.8, beta_a=1., beta_b=1., q_epsilon=1e-6,
                 p_hat_floor=.8):
        if not isinstance(n_arms, (int, np.integer)) or isinstance(n_arms, bool) or n_arms < 1:
            raise ValueError('positive integer n_arms required')
        if not 0 < threshold < 1:
            raise ValueError('Bernoulli betting requires 0 < vote_threshold < 1')
        if not np.isfinite([beta_a, beta_b, q_epsilon]).all() or min(beta_a, beta_b) <= 0:
            raise ValueError('finite positive Beta parameters required')
        if not 0 < q_epsilon < 1-threshold or 1-q_epsilon == 1:
            raise ValueError('q_epsilon must put the upper clip strictly between tau and 1')
        if not threshold <= p_hat_floor < 1:
            raise ValueError('p_hat_floor must lie in [tau, 1)')
        self.threshold, self.beta_a, self.beta_b = threshold, beta_a, beta_b
        self.q_epsilon = q_epsilon
        self.p_hat_floor = p_hat_floor
        self.n = np.zeros(n_arms, dtype=np.int64)
        self.s = np.zeros(n_arms, dtype=np.int64)
        self.log_e = np.zeros(n_arms)
        self.cumulative_variance = np.zeros(n_arms)

    def _p(self, n, s):
        estimate = (s+self.beta_a)/(n+self.beta_a+self.beta_b)
        return np.maximum(self.p_hat_floor, estimate)

    def _q(self, p):
        return np.clip(p, self.threshold, 1-self.q_epsilon)

    def predictable_q(self, arms=None):
        arms = np.arange(len(self.n)) if arms is None else np.asarray(arms, dtype=int)
        return self._q(self._p(self.n[arms], self.s[arms]))

    def update(self, arms, votes):
        arms = np.asarray(arms)
        return self.update_blocks(arms, np.ones(len(arms), dtype=np.int64), votes)

    def update_blocks(self, arms, counts, votes):
        """Update distinct arms with concatenated, ordered per-arm vote blocks.

        Allocation of every block must be fixed before revealing its outcomes.
        Each bet and sub-Gaussian variance proxy uses only the prefix
        preceding that local observation.
        """
        arms, counts, votes = np.asarray(arms), np.asarray(counts), np.asarray(votes)
        if (arms.ndim != 1 or counts.shape != arms.shape or votes.ndim != 1
                or not np.issubdtype(arms.dtype, np.integer)
                or not np.issubdtype(counts.dtype, np.integer)
                or len(np.unique(arms)) != len(arms)
                or np.any(arms < 0) or np.any(arms >= len(self.n))
                or np.any(counts < 1) or counts.sum() != len(votes)
                or np.any((votes != 0) & (votes != 1))):
            raise ValueError('distinct valid arms, positive block sizes and binary votes required')
        if not len(arms):
            return np.empty(0)
        counts = counts.astype(np.int64)
        ends = np.cumsum(counts)
        starts = ends-counts
        group = np.repeat(np.arange(len(arms)), counts)
        prefix = np.r_[0, np.cumsum(votes, dtype=np.int64)]
        previous_s = self.s[arms][group]+prefix[:-1]-prefix[starts][group]
        previous_n = self.n[arms][group]+np.arange(len(votes))-starts[group]
        p = self._p(previous_n, previous_s)
        q = self._q(p)
        # Stable even near q=1; q=tau gives a neutral bet.
        log_success = np.log(q)-np.log(self.threshold)
        log_failure = np.log1p(-q)-np.log1p(-self.threshold)
        z = np.where(votes == 1, log_success, log_failure)
        # Hoeffding's proxy: one quarter of the squared log-increment range.
        variance = .25*(log_success-log_failure)**2
        self.cumulative_variance[arms] += np.bincount(group, weights=variance, minlength=len(arms))
        self.n[arms] += counts
        self.s[arms] += prefix[ends]-prefix[starts]
        self.log_e[arms] += np.bincount(group, weights=z, minlength=len(arms))
        return z


class HiddenBernoulliVotes:
    """IID with replacement; independent, common per-arm streams across policies.

    Neither the simulator parameter nor the RNG is exposed to allocation or to
    the betting process. Each replication constructs a fresh sampler per policy.
    """
    def __init__(self, probabilities, seed):
        probabilities = np.asarray(probabilities, dtype=float)
        if (probabilities.ndim != 1 or not len(probabilities)
                or not np.isfinite(probabilities).all()
                or np.any((probabilities < 0) | (probabilities > 1))):
            raise ValueError('finite Bernoulli probabilities in [0,1] required')
        self.__probabilities = probabilities.copy()
        self.__rngs = [np.random.default_rng(np.random.SeedSequence([seed, k]))
                       for k in range(len(probabilities))]
        self.cursor = np.zeros(len(probabilities), dtype=np.int64)

    def reveal_allocation(self, allocation):
        allocation = np.asarray(allocation)
        if (allocation.shape != self.cursor.shape
                or not np.issubdtype(allocation.dtype, np.integer) or np.any(allocation < 0)):
            raise ValueError('one nonnegative integer allocation per arm required')
        arms = np.flatnonzero(allocation)
        counts = allocation[arms]
        votes = np.concatenate([self.__rngs[k].random(int(n)) < self.__probabilities[k]
                                for k, n in zip(arms, counts)]) if len(arms) else np.empty(0, bool)
        self.cursor += allocation
        return arms, counts, votes.astype(np.int8)
