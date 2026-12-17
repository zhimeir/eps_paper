"""Run watermark detection: 200 total trials balanced across pools, three policies."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import shutil
import time
import numba
import numpy as np

from watermark.accelerator import simulate
from watermark.core import METHODS, load_pool, stitched_score_variance
from watermark.generate import atomic_npz, seed_for

ROOT = Path(__file__).parent
FIELDS = ('tpp', 'fdp', 'counts', 'rejected', 'log_e', 'actual_reads', 'exhausted')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replication(pool, score_sd, pool_id, rep, config, fingerprint, output):
    selection_seed = seed_for(config['seed'], pool_id, rep, 0)
    ids = np.random.default_rng(selection_seed).choice(len(pool.lengths), config['K'], replace=False)
    increments = np.ascontiguousarray(pool.increments[ids])
    score_sd = np.ascontiguousarray(score_sd[ids])
    seeds = np.array([seed_for(config['seed'], pool_id, rep, i + 1) for i in range(3)], dtype=np.uint32)
    results = [simulate(increments, pool.lengths[ids], pool.nonnull[ids], score_sd,
                        np.asarray(config['budgets'], dtype=np.int64), config['alpha'], i,
                        int(seeds[i]), np.empty(0), np.empty((0, config['K']))) for i in range(3)]
    arrays = {name: np.stack([r[j] for r in results]) for j, name in enumerate(FIELDS)}
    atomic_npz(output / f'pool{pool_id}_rep{rep:03d}.npz', fingerprint=np.array(fingerprint),
               ids=ids, nonnull=pool.nonnull[ids], lengths=pool.lengths[ids],
               variance=pool.variance[ids], policy_seeds=seeds,
               selection_seed=np.array(selection_seed), **arrays)


def summarize(output):
    config = json.loads((output / 'config.json').read_text())
    pool_ids = config['pool_ids']
    trials = config['trials']
    collected = {key: [] for key in ('tpp', 'fdp', 'actual_reads', 'exhausted')}
    for pool in pool_ids:
        for rep in range(config['repetitions_per_pool']):
            with np.load(output / f'pool{pool}_rep{rep:03d}.npz', allow_pickle=False) as data:
                for key in collected:
                    collected[key].append(data[key])
    collected = {key: np.asarray(value).reshape(
        len(pool_ids), config['repetitions_per_pool'], 3, len(config['budgets']))
        for key, value in collected.items()}

    def mean_se(values):
        # Equal-weight fixed-pool stratification; fresh generated-pool variation
        # is reported separately through the five pool means.
        mean = values.mean()
        se = np.sqrt(np.sum(values.var(axis=1, ddof=1) / values.shape[1])) / len(pool_ids)
        pool_se = values.mean(axis=1).std(ddof=1) / np.sqrt(len(pool_ids)) if len(pool_ids) > 1 else None
        return float(mean), float(se), None if pool_se is None else float(pool_se)

    rows, pool_rows, pairs = [], [], []
    for i, method in enumerate(METHODS):
        for j, budget in enumerate(config['budgets']):
            tpr, tpr_se, tpr_pool_se = mean_se(collected['tpp'][:, :, i, j])
            fdr, fdr_se, fdr_pool_se = mean_se(collected['fdp'][:, :, i, j])
            rows.append(dict(method=method, budget=budget, log_budget=float(np.log(budget)),
                             repetitions=trials, tpr=tpr, tpr_se=tpr_se, fdr=fdr, fdr_se=fdr_se,
                             tpr_pool_se=tpr_pool_se, fdr_pool_se=fdr_pool_se,
                             mean_actual_reads=float(collected['actual_reads'][:, :, i, j].mean()),
                             mean_exhausted=float(collected['exhausted'][:, :, i, j].mean())))
            for p, pool in enumerate(pool_ids):
                pool_rows.append(dict(pool=pool, method=method, budget=budget,
                                      tpr=float(collected['tpp'][p, :, i, j].mean()),
                                      fdr=float(collected['fdp'][p, :, i, j].mean())))
            if i > 0:
                gain, se, pool_se = mean_se(collected['tpp'][:, :, 0, j] - collected['tpp'][:, :, i, j])
                pairs.append(dict(baseline=method, budget=budget, tpr_gain=gain,
                                  paired_se=se, pool_se=pool_se, ci95_low=gain - 1.96 * se,
                                  ci95_high=gain + 1.96 * se))
    write_csv(output / 'summary.csv', rows)
    write_csv(output / 'pool_summary.csv', pool_rows)
    write_csv(output / 'paired_tpr_gains.csv', pairs)
    from watermark.validate import validate
    validation = validate(output)
    write_json(output / 'validation.json', validation)
    if not validation['passed']:
        raise RuntimeError('Saved-state validation failed')
    for row in rows:
        if row['budget'] == config['horizon']:
            print(f'{row["method"]:7s}: TPR {row["tpr"]:.4f}, FDR {row["fdr"]:.4f}, '
                  f'reads {row["mean_actual_reads"]:.1f}, exhausted {row["mean_exhausted"]:.1f}', flush=True)


def run(args):
    if (args.arms < 1 or args.trials < 2 or args.horizon < args.arms or args.points < 2
            or args.workers < 1 or args.seed < 0 or not 0 < args.alpha < 1):
        raise ValueError('Invalid experiment configuration')
    files = sorted(args.data.glob('pool[0-9].npz'))
    if not files:
        raise ValueError('No pool0.npz ... pool4.npz found in the data directory')
    repetitions, remainder = divmod(args.trials, len(files))
    if remainder or repetitions < 2:
        raise ValueError('--trials must divide evenly across pools with at least two trials per pool')
    pools = [load_pool(p, args.holdout, args.lam, args.variance_multiplier) for p in files]
    ids = [int(p.stem[4:]) for p in files]
    if any(len(p.lengths) < args.arms for p in pools):
        raise ValueError('Every pool must have at least K streams')
    paper_sizes = ids == list(range(5)) and all(len(p.lengths) == 1000 and p.nonnull.sum() == 200 for p in pools)
    if not paper_sizes and not args.allow_nonpaper_sizes:
        raise ValueError('Need five 1000-stream pools with 200 watermarked each; '
                         '--allow-nonpaper-sizes is reserved for explicitly labeled pilot/validation runs')
    budgets = np.unique(np.rint(np.geomspace(args.arms, args.horizon, args.points)).astype(np.int64)).tolist()
    bandit = ROOT.parent / 'bandit'
    source_files = sorted([*ROOT.glob('*.py'), ROOT / 'requirements.txt', ROOT / 'prompts.json',
                           ROOT.parent / 'requirements.txt',
                           bandit / '__init__.py', bandit / 'simulation.py', bandit / 'models.py'])
    sources = {p.relative_to(ROOT.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in source_files}
    source = args.data / 'generation_config.json'
    config = dict(experiment='Watermark detection', K=args.arms, alpha=args.alpha,
                  lam=args.lam, holdout=args.holdout, variance_multiplier=args.variance_multiplier,
                  trials=args.trials, repetitions_per_pool=repetitions, pool_ids=ids, budgets=budgets,
                  horizon=args.horizon, seed=args.seed, methods=list(METHODS),
                  paper_pool_sizes=paper_sizes,
                  pool_paths={str(i): str(f.resolve()) for i, f in zip(ids, files)},
                  pool_sha256={str(i): p.sha256 for i, p in zip(ids, pools)},
                  generation=json.loads(source.read_text()),
                  truth='generation watermark labels; used only for evaluation',
                  calibration='first holdout tokens of each stream; ddof=1 log-increment variance times multiplier',
                  initialization='one evaluation token per stream in round-robin order. '
                                 'The read budget includes warm-up and excludes calibration.',
                  first_ebh_pull=args.arms,
                  sampling='without-replacement subsets; sequential token reads, finite streams, no recycling',
                  epsilon_ps='N(log_e/n, G), G=a*W/n^2 * (log(8*K*(pi^2/6)/delta) + 2*log(1+log2(W)))',
                  exploration_variance=dict(s=2, a=.1, c=1., delta=.1, intrinsic_time='max(V,1)',
                                            proxy='V=n times held-out per-token log-increment variance'),
                  greedy='largest current log_e; random ties',
                  ebh='first full step-up at read K and after each subsequent evaluation read. '
                      'Rejected wealth stays frozen and participates in e-BH.',
                  horizon_source='40,000, inferred from watermark figure endpoint; exact budgets unpublished',
                  numpy=np.__version__, numba=numba.__version__)
    fingerprint = hashlib.sha256(json.dumps(dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest()
    output = args.output
    if output.exists() and any(output.iterdir()):
        for name, expected in (('config.json', config), ('source_sha256.json', sources)):
            if not (output / name).exists() or json.loads((output / name).read_text()) != expected:
                raise ValueError(f'Incompatible {name}; choose a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'config.json', config)
    write_json(output / 'source_sha256.json', sources)
    write_json(output / 'fingerprint.json', dict(sha256=fingerprint))
    for name in sources:
        dest = output / 'source' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(ROOT.parent / name, dest)
    pending = []
    for pool in ids:
        for rep in range(repetitions):
            path = output / f'pool{pool}_rep{rep:03d}.npz'
            if path.exists():
                with np.load(path, allow_pickle=False) as data:
                    if data['fingerprint'].item() != fingerprint:
                        raise ValueError(f'{path.name} fingerprint differs')
            else:
                pending.append((pool, rep))
    # This lookup depends only on held-out variance and the local read count.
    score_scales = [np.sqrt(stitched_score_variance(
        pool.variance[:, None], np.arange(1, pool.increments.shape[1] + 1), args.arms))
        for pool in pools]
    pool_indices = {pool: i for i, pool in enumerate(ids)}
    # Compile before threads share immutable pools.
    simulate(np.zeros((2, 3)), np.array([3, 3]), np.array([True, False]),
             np.ones((2, 3)), np.array([2]), args.alpha, 0, 0, np.empty(0), np.empty((0, 2)))
    print(f'{len(pending)} repetitions pending, {args.workers} workers', flush=True)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(replication, pools[pool_indices[pool]], score_scales[pool_indices[pool]], pool, rep,
                                   config, fingerprint, output) for pool, rep in pending]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done == 1 or done % 20 == 0 or done == len(pending):
                print(f'{done}/{len(pending)} saved ({time.monotonic() - start:.1f}s)', flush=True)
    write_json(output / 'runtime.json', dict(workers=args.workers,
                                            elapsed_seconds=time.monotonic() - start,
                                            repetitions_run=len(pending)))
    summarize(output)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'opt')
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'watermark')
    parser.add_argument('--arms', type=int, default=500)
    parser.add_argument('--trials', type=int, default=200,
                        help='Total trials, divided evenly across pools (40 each for five pools)')
    parser.add_argument('--horizon', type=int, default=40_000)
    parser.add_argument('--points', type=int, default=14)
    parser.add_argument('--alpha', type=float, default=.1)
    parser.add_argument('--lam', type=float, default=.25)
    parser.add_argument('--variance-multiplier', type=float, default=1.,
                        help='Scale the held-out per-token variance proxy before accumulating it')
    parser.add_argument('--holdout', type=int, default=50)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--allow-nonpaper-sizes', action='store_true')
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
