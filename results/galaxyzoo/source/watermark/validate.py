"""Independently recompute saved metrics, evidence, e-BH and budget invariants."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from watermark.core import ebh, load_pool


def validate(output, data_directory=None):
    output = Path(output)
    config = json.loads((output / 'config.json').read_text())
    fingerprint = json.loads((output / 'fingerprint.json').read_text())['sha256']
    sources = json.loads((output / 'source_sha256.json').read_text())
    checks = {key: True for key in ('source_hashes', 'pool_hashes', 'fingerprints',
        'shared_subsets_without_replacement', 'seeded_subsets', 'holdout_variance',
        'evidence_prefix_sums', 'metrics', 'budget_accounting', 'finite_streams',
        'nested_rejections', 'frozen_rejected_streams', 'ebh_consistency')}
    checks['fingerprints'] &= fingerprint == hashlib.sha256(json.dumps(
        dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest()
    for name, expected in sources.items():
        checks['source_hashes'] &= hashlib.sha256(
            (output / 'source' / 'watermark' / name).read_bytes()).hexdigest() == expected
    count = 0
    checks['budget_accounting'] &= config['trials'] == len(config['pool_ids']) * config['repetitions_per_pool']
    max_fdr = np.zeros((3, len(config['budgets'])))
    exhausted_reps = np.zeros(3, dtype=np.int64)
    for pool_id in config['pool_ids']:
        pool_path = (Path(data_directory) / f'pool{pool_id}.npz' if data_directory is not None
                     else config['pool_paths'][str(pool_id)])
        pool = load_pool(pool_path, config['holdout'],
                         config['lam'], config['variance_multiplier'])
        checks['pool_hashes'] &= pool.sha256 == config['pool_sha256'][str(pool_id)]
        for rep in range(config['repetitions_per_pool']):
            path = output / f'pool{pool_id}_rep{rep:03d}.npz'
            with np.load(path, allow_pickle=False) as data:
                ids, n, r, wealth = data['ids'], data['counts'], data['rejected'], data['log_e']
                truth, lengths = pool.nonnull[ids], pool.lengths[ids]
                checks['fingerprints'] &= data['fingerprint'].item() == fingerprint
                checks['shared_subsets_without_replacement'] &= len(np.unique(ids)) == config['K']
                replay_ids = np.random.default_rng(data['selection_seed'].item()).choice(
                    len(pool.lengths), config['K'], replace=False)
                checks['seeded_subsets'] &= np.array_equal(ids, replay_ids)
                checks['holdout_variance'] &= np.array_equal(data['variance'], pool.variance[ids])
                checks['shared_subsets_without_replacement'] &= np.array_equal(data['nonnull'], truth)
                checks['finite_streams'] &= bool(np.all((n >= 0) & (n <= lengths)))
                reads = n.sum(axis=2)
                checks['budget_accounting'] &= bool(np.array_equal(reads, data['actual_reads']) and
                    np.all(reads <= np.asarray(config['budgets'])) and np.all(np.diff(reads, axis=1) >= 0))
                prefix = np.c_[np.zeros(config['K']), np.cumsum(pool.increments[ids], axis=1)]
                expected = prefix[np.arange(config['K'])[None, None, :], n]
                checks['evidence_prefix_sums'] &= bool(np.allclose(wealth, expected, rtol=1e-11, atol=1e-10))
                tpp = (r & truth).sum(axis=2) / max(truth.sum(), 1)
                fdp = (r & ~truth).sum(axis=2) / np.maximum(r.sum(axis=2), 1)
                checks['metrics'] &= bool(np.array_equal(tpp, data['tpp']) and np.array_equal(fdp, data['fdp']))
                checks['nested_rejections'] &= bool(np.all(~r[:, :-1] | r[:, 1:]))
                checks['frozen_rejected_streams'] &= bool(np.all(
                    ~r[:, :-1] | ((n[:, 1:] == n[:, :-1]) & (wealth[:, 1:] == wealth[:, :-1]))))
                for method in range(3):
                    for point in range(len(config['budgets'])):
                        checks['ebh_consistency'] &= np.array_equal(r[method, point], ebh(wealth[method, point], config['alpha']))
                max_fdr += fdp
                exhausted_reps += np.any(reads < np.asarray(config['budgets']), axis=1)
                count += 1
    fdr = max_fdr / count
    return dict(passed=bool(all(checks.values())), checks={k: bool(v) for k, v in checks.items()},
                repetitions=count, max_empirical_fdr_by_method=fdr.max(axis=1).tolist(),
                empirical_fdr_below_target=bool(np.all(fdr <= config['alpha'])),
                replications_with_unspent_budget=exhausted_reps.tolist(),
                caveat=f'Empirical FDR is descriptive; repeated subsets share {len(config["pool_ids"])} fixed generated pools.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data', type=Path,
                        help='Relocated input directory; original pool hashes remain enforced')
    args = parser.parse_args()
    result = validate(args.output, args.data)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
