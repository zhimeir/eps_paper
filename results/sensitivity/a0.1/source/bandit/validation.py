"""Consistency checks for saved experiment arrays."""
from itertools import product

import numpy as np
from scipy.stats import false_discovery_control

from .simulation import ebh


def validate_saved_trial_arrays(arrays, config):
    """Check e-value discovery histories and fixed-horizon BH decisions."""
    nonnull = arrays['theta'] != 0
    findings = {}
    for construction, method in product(config['constructions'], config['methods']):
        prefix = f'{construction}_{method}_'
        h, f = arrays[prefix+'hit_time'], arrays[prefix+'hit_fdp']
        reached = np.isfinite(h)
        rejected = arrays[prefix+'rejected']
        truth = np.broadcast_to(nonnull, rejected.shape)
        assert np.all(np.diff(reached.astype(int), axis=1) <= 0)
        assert np.all(np.diff(arrays[prefix+'capped_time'], axis=1) >= 0)
        # Archived runs tested during initialization and omit first_ebh_pull.
        first_test = 1
        if 'first_ebh_pull' in config:
            first_test = config['first_ebh_pull'][construction]
            rounds = config['initial_pulls'][construction]
            assert first_test == config['K'] * rounds
            assert np.all(arrays[prefix+'pulls'] >= rounds)
        assert np.all((h[reached] >= first_test) & (h[reached] <= config['horizon']))
        np.testing.assert_array_equal(np.isfinite(f), reached)
        np.testing.assert_array_equal(reached.sum(1), rejected.sum(1))
        np.testing.assert_array_equal(rejected, ebh(arrays[prefix+'log_e'], config['alpha']))
        pulls = arrays[prefix+'pulls'].sum(1)
        assert np.all(pulls <= config['horizon'])
        assert np.all((pulls == config['horizon']) | rejected.all(1))
        np.testing.assert_array_equal(arrays[prefix+'capped_time'], np.where(reached, h, config['horizon']))
        final_fdp = (rejected & ~truth).sum(1)/np.maximum(rejected.sum(1), 1)
        np.testing.assert_allclose(arrays[prefix+'capped_fdp'], np.where(reached, f, final_fdp[:, None]))
        for j, budget in enumerate(arrays['budgets']):
            r = (reached & (h <= budget)).sum(1)
            fdp = np.where(r > 0, f[np.arange(len(r)), np.maximum(r-1, 0)], 0)
            np.testing.assert_allclose(arrays[prefix+'fdp'][:, j], fdp)
            np.testing.assert_allclose(arrays[prefix+'tpp'][:, j], r*(1-fdp)/np.maximum(truth.sum(1), 1), atol=1e-12)
        for row in range(len(h)):
            count = int(reached[row].sum())
            if not count:
                continue
            group_ends = np.r_[h[row, :count-1] != h[row, 1:count], True]
            r = np.arange(1, count+1)[group_ends]
            fp = f[row, :count][group_ends]*r
            np.testing.assert_allclose(fp, np.rint(fp), atol=1e-12)
            assert np.all(np.diff(fp) >= -1e-12)
            assert np.all(np.diff(r-fp) >= -1e-12)
        findings[f"{construction}_{method}"] = {
            'final_tpr': float(arrays[prefix+'tpp'][:, -1].mean()),
            'final_fdr': float(final_fdp.mean()),
            'max_capped_stopping_fdr': float(arrays[prefix+'capped_fdp'].mean(0).max()),
            'max_rejections': int(rejected.sum(1).max())}
    pvalues = arrays['Fixed_BH_pvalues']
    rejected = arrays['Fixed_BH_rejected']
    truth = np.broadcast_to(nonnull, (config['trials'], config['K']))[:, None, :]
    assert pvalues.shape == rejected.shape == (config['trials'], len(arrays['budgets']), config['K'])
    assert np.all(np.isfinite(pvalues) & (pvalues >= 0) & (pvalues <= 1))
    np.testing.assert_array_equal(rejected, false_discovery_control(pvalues, axis=-1) <= config['alpha'])
    budgets = arrays['budgets'][:, None]
    expected_pulls = budgets // config['K'] + (np.arange(config['K']) < budgets % config['K'])
    np.testing.assert_array_equal(arrays['Fixed_BH_pulls'], expected_pulls)
    np.testing.assert_allclose(arrays['Fixed_BH_tpp'],
        (rejected & truth).sum(-1) / np.maximum(truth.sum(-1), 1))
    np.testing.assert_allclose(arrays['Fixed_BH_fdp'],
        (rejected & ~truth).sum(-1) / np.maximum(rejected.sum(-1), 1))
    h, f = arrays['Fixed_BH_hit_time'], arrays['Fixed_BH_hit_fdp']
    reached = np.isfinite(h)
    assert h.shape == f.shape == (config['trials'], config['K'])
    assert np.all(np.diff(reached.astype(int), axis=1) <= 0)
    assert np.all((h[reached] >= 1) & (h[reached] <= config['horizon']))
    np.testing.assert_array_equal(np.isfinite(f), reached)
    assert np.all((f[reached] >= 0) & (f[reached] <= 1))
    np.testing.assert_array_equal(arrays['Fixed_BH_capped_time'], np.where(reached, h, config['horizon']))
    assert np.all(np.diff(arrays['Fixed_BH_capped_time'], axis=1) >= 0)
    np.testing.assert_allclose(arrays['Fixed_BH_capped_fdp'],
        np.where(reached, f, arrays['Fixed_BH_fdp'][:, -1, None]))
    for j, budget in enumerate(arrays['budgets']):
        # BH may lose discoveries; historical first hits can exceed the current count.
        assert np.all(((h <= budget) & reached).sum(1) >= rejected[:, j].sum(1))
    findings['Fixed_BH'] = {
        'final_tpr': float(arrays['Fixed_BH_tpp'][:, -1].mean()),
        'final_fdr': float(arrays['Fixed_BH_fdp'][:, -1].mean()),
        'max_fixed_budget_fdr': float(arrays['Fixed_BH_fdp'].mean(0).max()),
        'max_capped_stopping_fdr': float(arrays['Fixed_BH_capped_fdp'].mean(0).max()),
        'max_rejections': int(reached.sum(1).max())}
    return findings
