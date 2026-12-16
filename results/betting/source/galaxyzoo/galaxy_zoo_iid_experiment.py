"""GZ2-calibrated IID Bernoulli experiments; archive truth stays in the simulator."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
from pathlib import Path
import numpy as np
from bandit.batched_sampler import allocation_probabilities, capped_multinomial
from .bernoulli_eprocess import BernoulliBettingProcess, HiddenBernoulliVotes
from .galaxy_zoo_data import load_catalog
from bandit.results import atomic_npz, write_csv, write_json, snapshot_sources, PROJECT_ROOT
from bandit.simulation import STITCHED_A, ebh, loglog_score_variance

METHODS = ('e-PS', 'Greedy', 'Uniform')
EXPERIMENT = 'GZ2-calibrated semi-synthetic IID Bernoulli sampling with replacement'
DEFAULT_CHECKPOINTS = tuple((budget - 50_000) / 4_950_000 for budget in (
    50_000, 145_000, 240_000, 335_000, 430_000, 525_000, 620_000,
    810_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000, 4_000_000, 5_000_000))


@dataclass
class GalaxyIIDConfig:
    dataset_path: str = 'galaxyzoo/gz2_hart16.csv.gz'
    vote_threshold: float = .80
    min_original_votes: int = 30
    n_hypotheses: int = 10000
    initial_votes_per_galaxy: int = 5
    budget_per_hypothesis: int = 500
    total_vote_budget: object = None
    phase_size: int = 2048
    eps_draws: int = 32
    fdr_level: float = .05
    n_replications: int = 200
    beta_a: float = 1.
    beta_b: float = 1.
    q_epsilon: float = 1e-6
    p_hat_floor: float = .8
    betting_strategy: str = 'smoothed'
    variance_a: float = .1
    variance_c: float = .25
    variance_delta: float = .1
    include_star_as_failure: bool = True
    stop_rejected: bool = True
    seed: int = 20261002
    checkpoints: tuple = DEFAULT_CHECKPOINTS

    def validate(self):
        def integer(value, minimum=1):
            return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= minimum
        if not integer(self.n_hypotheses):
            raise ValueError('n_hypotheses must be a positive integer')
        for name in ('min_original_votes', 'budget_per_hypothesis', 'phase_size', 'eps_draws', 'n_replications'):
            if not integer(getattr(self, name)):
                raise ValueError(name+' must be a positive integer')
        if not integer(self.initial_votes_per_galaxy, 0) or not integer(self.seed, 0):
            raise ValueError('burn-in and seed must be nonnegative integers')
        if self.total_vote_budget is not None:
            raise ValueError('the main protocol uses budget_per_hypothesis times K')
        if not 0 < self.fdr_level < 1:
            raise ValueError('fdr_level must be in (0,1)')
        if not np.isfinite(self.variance_a) or self.variance_a <= 0:
            raise ValueError('variance_a must be finite and positive')
        if not np.isfinite(self.variance_c) or self.variance_c <= 0:
            raise ValueError('variance_c must be finite and positive')
        if not 0 < self.variance_delta < 1:
            raise ValueError('variance_delta must be in (0,1)')
        # Enforce the protocol's fixed choices.
        if self.include_star_as_failure is not True or self.stop_rejected is not True:
            raise ValueError('the main protocol includes star/artifact failures and stops rejected arms')
        if self.betting_strategy != 'smoothed':
            raise ValueError('the main protocol uses smoothed Bernoulli bets')
        points = np.asarray(self.checkpoints, dtype=float)
        if (points.ndim != 1 or len(points) < 2 or not np.isfinite(points).all()
                or points[0] != 0 or points[-1] != 1 or np.any(np.diff(points) <= 0)):
            raise ValueError('checkpoints must strictly increase from 0 to 1')
        BernoulliBettingProcess(1, self.vote_threshold, self.beta_a, self.beta_b,
                               self.q_epsilon, self.p_hat_floor)

    def budgets(self, n_arms):
        burn = self.initial_votes_per_galaxy*n_arms
        total = self.budget_per_hypothesis*n_arms
        if total < burn:
            raise ValueError('total vote budget is smaller than burn-in')
        return burn+np.rint((total-burn)*np.asarray(self.checkpoints)).astype(np.int64)


def loglog_variance_numerator(variance, n_arms, a, c, delta):
    """Section 6 score variance at s=2, before the allocator divides by n^2."""
    return loglog_score_variance(
        variance, counts=1, n_arms=n_arms, s=2., c=c, delta=delta, multiplier=a / STITCHED_A)


def simulate_policy(sampler, n_arms, method, config, allocation_seed):
    """Policy sees only online evidence; no original N, S, p, or truth arguments."""
    config.validate()
    if method not in METHODS:
        raise ValueError('unknown sampling method')
    budgets = config.budgets(n_arms)
    process = BernoulliBettingProcess(n_arms, config.vote_threshold, config.beta_a,
                                     config.beta_b, config.q_epsilon, config.p_hat_floor)
    rng = np.random.default_rng(allocation_seed)
    for _ in range(config.initial_votes_per_galaxy):
        arms, counts, votes = sampler.reveal_allocation(np.ones(n_arms, dtype=np.int64))
        process.update_blocks(arms, counts, votes)
    rejected = ebh(process.log_e, config.fdr_level)
    consumed = int(process.n.sum())
    snapshots = []
    for budget in budgets:
        while consumed < budget:
            active = ~rejected
            if not active.any():
                break
            todo = min(config.phase_size, int(budget-consumed))
            # The cap is the current phase budget, never an original vote count.
            capacity = np.where(active, todo, 0)
            # K stays fixed, including rejected arms. The allocator divides by n^2.
            variance_numerator = loglog_variance_numerator(
                process.cumulative_variance, n_arms, config.variance_a,
                config.variance_c, config.variance_delta)
            probabilities = allocation_probabilities(
                method, process.log_e, process.n, variance_numerator,
                capacity, rng, draws=config.eps_draws, variance_multiplier=1.)
            allocation = capped_multinomial(probabilities, todo, capacity, rng)
            arms, counts, votes = sampler.reveal_allocation(allocation)
            process.update_blocks(arms, counts, votes)
            consumed += int(allocation.sum())
            rejected = ebh(process.log_e, config.fdr_level)
        r = int(rejected.sum())
        snapshots.append(dict(n=process.n.copy(), s=process.s.copy(),
                              log_e=process.log_e.copy(), rejected=rejected.copy(),
                              cumulative_variance=process.cumulative_variance.copy(),
                              actual_votes=consumed,
                              ebh_threshold=n_arms/(config.fdr_level*r) if r else np.inf))
    return budgets, snapshots


def source_hashes():
    names = ('galaxyzoo/run_galaxy_zoo_iid.py', 'galaxyzoo/galaxy_zoo_iid_experiment.py',
             'galaxyzoo/galaxy_zoo_iid_analysis.py', 'galaxyzoo/statistics.py',
             'galaxyzoo/bernoulli_eprocess.py', 'galaxyzoo/galaxy_zoo_data.py',
             'bandit/batched_sampler.py',
             'bandit/simulation.py', 'bandit/results.py')
    return {p: hashlib.sha256((PROJECT_ROOT/p).read_bytes()).hexdigest() for p in names}


def _run_replication(rep, *, config, probabilities, out, fingerprint, selection_digest):
    # Derive both streams from the replication index, independent of worker order.
    outcome_seed = int(np.random.SeedSequence([config.seed, 1, rep]).generate_state(1, dtype=np.uint64)[0])
    allocation_seed = int(np.random.SeedSequence([config.seed, 2, rep]).generate_state(1, dtype=np.uint64)[0])
    for method in METHODS:
        path = out/f'rep{rep:03d}_{method}.npz'
        if path.exists():
            continue
        sampler = HiddenBernoulliVotes(probabilities, outcome_seed)
        budgets, snapshots = simulate_policy(sampler, config.n_hypotheses, method, config, allocation_seed)
        arrays = {key: np.array([s[key] for s in snapshots]) for key in snapshots[0]}
        atomic_npz(path, budgets=budgets, fingerprint=np.array(fingerprint),
                   selection_digest=np.array(selection_digest),
                   outcome_seed=np.array(outcome_seed, dtype=np.uint64),
                   allocation_seed=np.array(allocation_seed, dtype=np.uint64), **arrays)
        print(f'replication {rep+1}/{config.n_replications} {method}: '
              f'{snapshots[-1]["actual_votes"]:,} simulated votes', flush=True)


def run(config, output, workers=1):
    config.validate()
    if workers < 1:
        raise ValueError('workers must be positive')
    out = Path(output)
    canonical = json.loads(json.dumps(asdict(config)))
    sources = source_hashes()
    # Check provenance before touching any existing metadata or checkpoints.
    for name, expected in [('config.json', canonical), ('source_sha256.json', sources)]:
        if (out/name).exists() and json.loads((out/name).read_text()) != expected:
            raise ValueError('output configuration/source mismatch; use a new output directory')
    ids, N, S, summary = load_catalog(config.dataset_path, config.min_original_votes, config.vote_threshold)
    K = config.n_hypotheses
    if not K or K > len(N):
        raise ValueError('requested more galaxies than eligible (or none eligible)')
    config.budgets(K)
    selection = np.random.default_rng(np.random.SeedSequence([config.seed, 0])).choice(len(N), K, replace=False)
    ids, N, S = ids[selection], N[selection], S[selection]
    selection_digest = hashlib.sha256(ids.tobytes()+N.tobytes()+S.tobytes()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(dict(config=canonical, sources=sources,
        dataset=summary['dataset_sha256'], selection=selection_digest), sort_keys=True).encode()).hexdigest()
    paths = [out/f'rep{r:03d}_{m}.npz' for r in range(config.n_replications) for m in METHODS]
    for path in paths:
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if saved['fingerprint'].item() != fingerprint:
                    raise ValueError('checkpoint data/configuration/source mismatch')
    selected_path = out/'selected_galaxies.npz'
    if selected_path.exists():
        with np.load(selected_path, allow_pickle=False) as saved:
            if not all(np.array_equal(saved[key], values) for key, values in [('ids', ids), ('N', N), ('S', S)]):
                raise ValueError('selected galaxy checkpoint mismatch')
    out.mkdir(parents=True, exist_ok=True)
    summary.update(experiment=EXPERIMENT, min_original_votes=config.min_original_votes,
                   selection_rule='uniform subset after metadata/sample-size filtering; no p-based enrichment')
    write_json(out/'data_summary.json', summary)
    write_csv(out/'retention.csv', [dict(min_original_votes=t, retained=v)
                                   for t, v in summary['retained_at_min_votes'].items()])
    write_json(out/'config.json', canonical)
    write_json(out/'source_sha256.json', sources)
    if not (out/'source').exists():
        write_json(out/'snapshot_sha256.json', snapshot_sources(out))
    atomic_npz(selected_path, ids=ids, N=N, S=S)
    print('Original-vote retention: '+str(summary['retained_at_min_votes']), flush=True)
    probabilities = S/N  # simulator-only parameter; never passed to process or policy
    run_one = partial(_run_replication, config=config, probabilities=probabilities,
                      out=out, fingerprint=fingerprint, selection_digest=selection_digest)
    reps = range(config.n_replications)
    if workers == 1:
        for rep in reps:
            run_one(rep)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(reps))) as pool:
            list(pool.map(run_one, reps))
    from .galaxy_zoo_iid_analysis import analyze
    analyze(out)
