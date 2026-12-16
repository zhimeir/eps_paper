"""Validate saved checkpoint states and reported joke rating estimands."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from bandit.simulation import ebh
from joke.jester import METHODS


def validate(directory):
    out = Path(directory)
    config = json.loads((out / 'config.json').read_text())
    fingerprint = json.loads((out / 'fingerprint.json').read_text())['sha256']
    sources = json.loads((out / 'source_sha256.json').read_text())
    expected_fingerprint = hashlib.sha256(json.dumps(dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest()
    assert fingerprint == expected_fingerprint
    for name, digest in sources.items():
        assert hashlib.sha256((out / 'source' / name).read_bytes()).hexdigest() == digest, name
    budgets = np.array(config['budgets'])
    bootstrap = config['bootstrap']
    with np.load(out / 'dataset.npz', allow_pickle=False) as data:
        total_counts = data['counts']
        assert len(data['ids']) == config['K'] == 140
        assert len(np.unique(data['ids'])) == 140
        if bootstrap:
            means = data['full_means']
            assert means.shape == total_counts.shape == (140,)
            assert np.all(total_counts > 0) and np.all(np.abs(means) <= 10)
            digest = hashlib.sha256(data['ids'].tobytes() + total_counts.tobytes() + means.tobytes())
            assert digest.hexdigest() == config['population_sha256']
            truth = means < 0
    nonnull_counts, disagreements = [], []
    all_fdp, all_tpp = [], []
    for rep in range(config['trials']):
        with np.load(out / f'rep{rep:03d}.npz', allow_pickle=False) as r:
            assert r['fingerprint'].item() == fingerprint
            assert r['replication'].item() == rep
            if bootstrap:
                seed = np.random.SeedSequence([config['seed'], rep, 0]).generate_state(1)[0]
                assert r['outcome_seed'].item() == seed
            else:
                assert np.array_equal(r['pool_lengths'] + r['label_lengths'], total_counts)
                assert np.array_equal(r['label_lengths'], total_counts // 2)
                truth = r['label_means'] < 0
                assert np.isfinite(r['label_means']).all() and np.isfinite(r['pool_means']).all()
                assert np.max(np.abs(r['label_means'])) <= 10 and np.max(np.abs(r['pool_means'])) <= 10
                nonnull_counts.append(int(truth.sum()))
                disagreements.append(int((truth != (r['pool_means'] < 0)).sum()))
            counts, rejected, log_e = r['counts'], r['rejected'], r['log_e']
            shape = (len(METHODS), len(budgets), 140)
            assert counts.shape == rejected.shape == log_e.shape == shape
            assert np.isfinite(log_e).all()
            assert np.all(counts >= 1) and np.all(np.diff(counts, axis=1) >= 0)
            assert np.all(~rejected[:, :-1] | rejected[:, 1:])
            for i in range(len(METHODS)):
                if bootstrap:
                    for other in range(i):
                        same = counts[i] == counts[other]
                        np.testing.assert_array_equal(log_e[i][same], log_e[other][same])
                np.testing.assert_array_equal(rejected[i], ebh(log_e[i], config['alpha']))
                consumed = counts[i].sum(axis=1)
                assert np.all(consumed <= budgets)
                assert np.all((consumed == budgets) | rejected[i].all(axis=1))
                for j in range(len(budgets) - 1):
                    frozen = rejected[i, j]
                    np.testing.assert_array_equal(counts[i, j, frozen], counts[i, j + 1, frozen])
                    np.testing.assert_array_equal(log_e[i, j, frozen], log_e[i, j + 1, frozen])
            tpp = (rejected & truth).sum(axis=2) / max(truth.sum(), 1)
            fdp = (rejected & ~truth).sum(axis=2) / np.maximum(rejected.sum(axis=2), 1)
            np.testing.assert_array_equal(tpp, r['tpp'])
            np.testing.assert_array_equal(fdp, r['fdp'])
            assert np.all(np.diff(tpp, axis=1) >= 0)
            all_fdp.append(fdp)
            all_tpp.append(tpp)
    with (out / 'summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(METHODS) * len(budgets)
    for i, method in enumerate(METHODS):
        for j, budget in enumerate(budgets):
            row = rows[i * len(budgets) + j]
            assert row['method'] == method and int(row['budget']) == budget
            for metric, observations in (('tpr', all_tpp), ('fdr', all_fdp)):
                values = np.array(observations)[:, i, j]
                np.testing.assert_allclose(float(row[metric]), values.mean(), atol=1e-15, rtol=0)
                np.testing.assert_allclose(float(row[metric + '_se']),
                                           values.std(ddof=1) / np.sqrt(config['trials']), atol=1e-15, rtol=0)
    mean_fdr = np.array(all_fdp).mean(axis=0)
    protocol = (dict(population_nonnull_count=int(truth.sum()), population_ratings=int(total_counts.sum()),
                     shared_evidence_at_matching_counts_verified=True)
                if bootstrap else dict(
                    label_nonnull_count_min=int(min(nonnull_counts)),
                    label_nonnull_count_max=int(max(nonnull_counts)),
                    mean_label_nonnull_count=float(np.mean(nonnull_counts)),
                    mean_split_sign_disagreements=float(np.mean(disagreements)),
                    replications_with_split_sign_disagreement=int(np.count_nonzero(disagreements))))
    return dict(status='passed', replications=config['trials'], policies=list(METHODS),
                checkpoints=len(budgets), source_snapshot_hashes_verified=True,
                ebh_matches_every_saved_checkpoint=True, rejections_nested=True,
                rejected_evidence_frozen=True, budgets_accounted_for=True,
                tpp_fdp_recomputed=True, bootstrap=bootstrap, **protocol,
                summary_means_and_mc_standard_errors_verified=True,
                max_mean_fdr={m: float(mean_fdr[i].max()) for i, m in enumerate(METHODS)},
                mean_fdr_below_target_at_all_checkpoints=bool(np.all(mean_fdr <= config['alpha'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.directory), indent=2))
