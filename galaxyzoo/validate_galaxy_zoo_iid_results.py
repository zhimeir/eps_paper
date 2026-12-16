"""Audit saved IID outputs, with seeded endpoint evidence reconstruction."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from galaxyzoo.bernoulli_eprocess import BernoulliBettingProcess, HiddenBernoulliVotes
from galaxyzoo.galaxy_zoo_iid_experiment import GalaxyIIDConfig, METHODS
from galaxyzoo.provenance import verified_sources
from bandit.results import write_json
from bandit.simulation import ebh


def validate(directory, reconstruction_replications=1):
    if reconstruction_replications < 0:
        raise ValueError('reconstruction_replications must be nonnegative')
    out = Path(directory)
    cfg = GalaxyIIDConfig(**json.loads((out/'config.json').read_text()))
    cfg.validate()
    sources, provenance = verified_sources(out)
    summary = json.loads((out/'data_summary.json').read_text())
    assert hashlib.sha256(Path(cfg.dataset_path).read_bytes()).hexdigest() == summary['dataset_sha256'], 'dataset changed'
    with np.load(out/'selected_galaxies.npz', allow_pickle=False) as selected:
        ids, N, S = selected['ids'], selected['N'], selected['S']
    assert len(np.unique(ids)) == len(ids) and np.all(N >= cfg.min_original_votes)
    assert np.all((S >= 0) & (S <= N))
    digest = hashlib.sha256(ids.tobytes()+N.tobytes()+S.tobytes()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(dict(config=json.loads(json.dumps(asdict(cfg))),
        sources=sources, dataset=summary['dataset_sha256'], selection=digest), sort_keys=True).encode()).hexdigest()
    budgets = cfg.budgets(len(N))
    checked, reconstructed = 0, 0
    for rep in range(cfg.n_replications):
        shared = None
        for method in METHODS:
            with np.load(out/f'rep{rep:03d}_{method}.npz', allow_pickle=False) as saved:
                assert saved['n'].shape == (len(budgets), len(N))
                np.testing.assert_array_equal(saved['budgets'], budgets)
                np.testing.assert_array_equal(saved['n'].sum(-1), saved['actual_votes'])
                assert np.all(saved['actual_votes'] <= budgets)
                assert np.all((saved['actual_votes'] == budgets) | saved['rejected'].all(-1))
                assert np.all(saved['n'] >= 0) and np.all(np.diff(saved['n'], axis=0) >= 0)
                assert np.all((saved['s'] >= 0) & (saved['s'] <= saved['n']))
                assert np.all(np.diff(saved['s'], axis=0) >= 0)
                variance = saved['cumulative_variance']
                assert variance.shape == saved['n'].shape
                assert np.isfinite(saved['log_e']).all() and np.isfinite(variance).all()
                assert np.all(variance >= 0) and np.all(np.diff(variance, axis=0) >= 0)
                np.testing.assert_array_equal(saved['rejected'], ebh(saved['log_e'], cfg.fdr_level))
                assert saved['selection_digest'].item() == digest
                assert saved['fingerprint'].item() == fingerprint
                assert saved['outcome_seed'].item() == int(np.random.SeedSequence([cfg.seed, 1, rep]).generate_state(1, dtype=np.uint64)[0])
                assert saved['allocation_seed'].item() == int(np.random.SeedSequence([cfg.seed, 2, rep]).generate_state(1, dtype=np.uint64)[0])
                current = (saved['fingerprint'].item(), saved['outcome_seed'].item(), saved['allocation_seed'].item())
                if shared is not None:
                    assert current == shared, 'methods used different simulation provenance'
                shared = current
                assert np.all(~saved['rejected'][:-1] | saved['rejected'][1:])
                assert np.all(np.diff(saved['n'], axis=0)[saved['rejected'][:-1]] == 0)
                assert np.all(np.diff(variance, axis=0)[saved['rejected'][:-1]] == 0)
                if rep < reconstruction_replications:
                    sampler = HiddenBernoulliVotes(S/N, int(saved['outcome_seed']))
                    arms, counts, votes = sampler.reveal_allocation(saved['n'][-1])
                    process = BernoulliBettingProcess(len(N), cfg.vote_threshold, cfg.beta_a,
                                                     cfg.beta_b, cfg.q_epsilon, cfg.p_hat_floor)
                    process.update_blocks(arms, counts, votes)
                    np.testing.assert_array_equal(process.s, saved['s'][-1])
                    np.testing.assert_allclose(process.log_e, saved['log_e'][-1], atol=1e-9, rtol=1e-11)
                    np.testing.assert_allclose(process.cumulative_variance,
                                               variance[-1], atol=1e-10, rtol=1e-10)
                    reconstructed += 1
            checked += 1
    result = dict(passed=True, checkpoints_checked=checked*len(budgets), policy_files_checked=checked,
                  endpoint_evidence_reconstructions=reconstructed, hypotheses=len(N),
                  source_provenance=provenance)
    write_json(out/'validation.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--reconstruction-replications', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(validate(args.directory, args.reconstruction_replications), indent=2))
