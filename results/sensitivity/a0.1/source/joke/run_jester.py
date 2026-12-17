"""Bootstrap from each joke’s full population of Jester ratings."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import time

import numba
import numpy as np

from bandit.results import PROJECT_ROOT, budget_records, write_csv, write_json
from joke.accelerator import bootstrap_streams, simulate
from joke.jester import METHODS, load_ratings, schedule, score_variance_numerator


def seed_for(seed, replication, stream):
    return int(np.random.SeedSequence([seed, replication, stream]).generate_state(1)[0])


def atomic_npz(path, **arrays):
    """A completed replication is the resume unit; interrupted files are replaced."""
    temp = path.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def source_hashes():
    files = ['bandit/simulation.py', 'bandit/models.py', 'bandit/results.py']
    files += [str(p.relative_to(PROJECT_ROOT)) for p in sorted((PROJECT_ROOT / 'joke').glob('*.py'))]
    return {name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() for name in files}


def replication(data, nonnull, budgets, lambdas, variance_numerator, config, fingerprint, out, rep):
    data_seed = seed_for(config['seed'], rep, 0)
    policy_seeds = np.array([seed_for(config['seed'], rep, i + 1) for i in range(len(METHODS))], dtype=np.uint32)
    results = [simulate(data.values, data.offsets, data.lengths, nonnull, budgets, lambdas, variance_numerator,
                        config['alpha'], i, int(policy_seeds[i]),
                        np.empty((0, 2)), np.empty((0, len(data.ids))),
                        outcome_rngs=bootstrap_streams(data_seed, len(data.ids)))
               for i in range(len(METHODS))]
    names = ('tpp', 'fdp', 'counts', 'rejected', 'log_e')
    arrays = {name: np.stack([r[i] for r in results]) for i, name in enumerate(names)}
    atomic_npz(out / f'rep{rep:03d}.npz', fingerprint=np.array(fingerprint),
               replication=np.array(rep), policy_seeds=policy_seeds, outcome_seed=np.uint32(data_seed), **arrays)
    return rep


def summarize(out):
    from joke.validate_jester import validate
    out = Path(out)
    config = json.loads((out / 'config.json').read_text())
    budgets = np.array(config['budgets'])
    trials = {'tpp': [], 'fdp': []}
    for rep in range(config['trials']):
        with np.load(out / f'rep{rep:03d}.npz', allow_pickle=False) as r:
            for name in trials:
                trials[name].append(r[name])
    trials = {name: np.array(rows) for name, rows in trials.items()}
    records = []
    for i, method in enumerate(METHODS):
        records += budget_records({name: values[:, i] for name, values in trials.items()},
                                  budgets, 'Betting', method)
    write_csv(out / 'summary.csv', records)
    pairs = []
    for baseline in (1, 2):
        for j, budget in enumerate(budgets):
            delta = trials['tpp'][:, 0, j] - trials['tpp'][:, baseline, j]
            se = delta.std(ddof=1) / np.sqrt(config['trials'])
            pairs.append(dict(baseline=METHODS[baseline], budget=int(budget),
                              tpr_gain=float(delta.mean()), paired_se=float(se),
                              ci95_low=float(delta.mean() - 1.96 * se),
                              ci95_high=float(delta.mean() + 1.96 * se)))
    write_csv(out / 'paired_tpr_gains.csv', pairs)
    with np.load(out / 'dataset.npz') as data:
        write_csv(out / 'population.csv', [
            dict(joke_id=int(joke), ratings=int(n), mean_rating=float(mean), nonnull=bool(mean < 0))
            for joke, n, mean in zip(data['ids'], data['counts'], data['full_means'])])
    write_json(out / 'validation.json', validate(out))
    print(f"\nFinal budget summary ({config['truth']}):", flush=True)
    for row in records:
        if row['budget'] == int(budgets[-1]):
            print(f"{row['method']:7s} TPR={row['tpr']:.4f} (SE {row['tpr_se']:.4f}), "
                  f"FDR={row['fdr']:.4f} (SE {row['fdr_se']:.4f})", flush=True)


def run(args):
    if args.trials < 2 or args.horizon < 140 or args.points < 2 or not 0 < args.alpha < 1:
        raise ValueError('Require trials/points >= 2, horizon >= 140 and alpha in (0,1)')
    if args.seed < 0 or args.workers < 1:
        raise ValueError('Require nonnegative seed and at least one worker')
    data = load_ratings(args.data)
    if len(data.ids) != 140:
        raise ValueError('joke rating requires all 140 observed joke IDs')
    means = data.means
    nonnull = means < 0
    budgets = np.unique(np.rint(np.geomspace(140, args.horizon, args.points)).astype(np.int64))
    config = dict(experiment='Joke rating mean testing', trials=args.trials,
                  horizon=args.horizon, points=args.points, alpha=args.alpha, seed=args.seed,
                  K=140, methods=list(METHODS), budgets=budgets.tolist(),
                  dataset_sha256=data.sha256, dataset_path=str(Path(args.data).resolve()),
                  bootstrap=True, truth='full per-joke empirical mean < 0',
                  sampling='IID draws with replacement from all ratings of the selected joke',
                  outcome_rng='PCG64 per trial and joke, shared local draw sequence across policies',
                  population_sha256=hashlib.sha256(
                      data.ids.tobytes() + data.lengths.tobytes() + means.tobytes()).hexdigest(),
                  initialization='one rating per joke in ID order, included in the budget',
                  e_increment='exp(-lambda_n * Y/10 - lambda_n^2/2)',
                  lambda_schedule='sqrt(2*log(2/alpha)/(n*log(n+1)))',
                  eps_score_variance='a*W/n^2 * (log(8*K*(pi^2/6)/delta) + 2*log(1+log2(W)))',
                  exploration_variance=dict(s=2, a=.1, c=1., delta=.1, intrinsic_time='max(V,1)',
                                            proxy='V=sum_{i=1}^n lambda_i^2'),
                  greedy='largest current e-value; uniform random ties',
                  stop_rejected=True, first_ebh_pull=len(data.ids),
                  ebh_frequency='at the end of initialization and after each subsequent rating',
                  rng='NumPy SeedSequence-derived uint32 seeds; Numba thread-local MT19937',
                  numpy_version=np.__version__, numba_version=numba.__version__,
                  horizon_source='2,000,000 default inferred from joke-rating figure axis; exact budgets/seeds unpublished')
    sources = source_hashes()
    fingerprint = hashlib.sha256(json.dumps(dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest()
    out = Path(args.output)
    # Refuse to mix incompatible experiments; worker count does not change results.
    for name, expected in (('config.json', config), ('source_sha256.json', sources)):
        if (out / name).exists() and json.loads((out / name).read_text()) != expected:
            raise ValueError(f'{name} mismatch: use a fresh output directory')
    if not (out / 'config.json').exists() and out.exists() and any(out.iterdir()):
        raise ValueError('Nonempty output directory has no matching configuration')
    pending = []
    for rep in range(args.trials):
        path = out / f'rep{rep:03d}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if saved['fingerprint'].item() != fingerprint:
                    raise ValueError(f'{path.name} fingerprint mismatch')
        else:
            pending.append(rep)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', config)
    write_json(out / 'source_sha256.json', sources)
    write_json(out / 'fingerprint.json', dict(sha256=fingerprint))
    for name in sources:
        destination = out / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(PROJECT_ROOT / name, destination)
    atomic_npz(out / 'dataset.npz', ids=data.ids, counts=data.lengths, full_means=means)
    print(f'{len(data.values):,} ratings, {len(data.ids)} jokes; {len(pending)} replications pending; '
          f'{args.workers} workers', flush=True)
    lambdas, cumulative_variance = schedule(args.horizon, args.alpha)
    variance_numerator = score_variance_numerator(cumulative_variance, len(data.ids))
    # Compile on the main thread before sharing read-only data with worker threads.
    simulate(np.zeros(140), np.arange(140), np.ones(140, dtype=np.int64),
             np.zeros(140, dtype=bool), np.array([140]), lambdas, variance_numerator, args.alpha,
             0, 0, np.empty((0, 2)), np.empty((0, 140)),
             outcome_rngs=bootstrap_streams(0, 140))
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(replication, data, nonnull, budgets, lambdas, variance_numerator, config,
                                   fingerprint, out, rep) for rep in pending]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            if i == 1 or i % 10 == 0 or i == len(pending):
                print(f'{args.trials - len(pending) + i}/{args.trials} replications saved '
                      f'({time.monotonic() - start:.1f}s this invocation)', flush=True)
    write_json(out / 'runtime.json', dict(workers=args.workers, elapsed_seconds=time.monotonic() - start,
                                         replications_run=len(pending)))
    summarize(out)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=200)
    parser.add_argument('--horizon', type=int, default=2_000_000)
    parser.add_argument('--points', type=int, default=11)
    parser.add_argument('--alpha', type=float, default=.1)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--workers', type=int, default=8)
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
