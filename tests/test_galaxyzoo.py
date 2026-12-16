import csv
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from galaxyzoo.bernoulli_eprocess import BernoulliBettingProcess, HiddenBernoulliVotes
from galaxyzoo.galaxy_zoo_data import load_catalog, COUNTS
from galaxyzoo.galaxy_zoo_iid_experiment import (
    GalaxyIIDConfig, simulate_policy, run, METHODS, loglog_variance_numerator)
from galaxyzoo.validate_galaxy_zoo_iid_results import validate
from galaxyzoo.benchmark_galaxy_zoo_iid_bh import run as run_bh
from bandit.batched_sampler import allocation_probabilities
from bandit.simulation import ebh, eps_scores


class BernoulliTests(unittest.TestCase):
    def test_predictable_smoothing_probability_floor_and_upper_clipping(self):
        process = BernoulliBettingProcess(1)
        for n in range(4):
            self.assertEqual(process.predictable_q()[0], .8)
            process.update([0], [1])
            self.assertEqual(process.log_e[0], 0)
            self.assertEqual(process.cumulative_variance[0], 0)
        self.assertAlmostEqual(process.predictable_q()[0], 5/6)
        process.update([0], [0])
        self.assertAlmostEqual(process.log_e[0], np.log((1-5/6)/.2))
        self.assertGreater(process.cumulative_variance[0], 0)
        self.assertEqual(process.predictable_q()[0], .8)
        clipped = BernoulliBettingProcess(1, beta_a=100, beta_b=.001, q_epsilon=.01)
        self.assertEqual(clipped.predictable_q()[0], .99)

    def test_neutral_bets_have_zero_accumulated_variance(self):
        sequences = np.array(list(itertools.product([0, 1], repeat=5)))
        process = BernoulliBettingProcess(len(sequences))
        for votes in sequences.T:
            process.update(np.arange(len(sequences)), votes)
        np.testing.assert_array_equal(process.cumulative_variance > 0, sequences[:, :4].all(axis=1))
        self.assertEqual(process.log_e[0], 0)

    def test_likelihood_factor_and_composite_null_conditional_expectation(self):
        for sequence in itertools.product([0, 1], repeat=8):
            process = BernoulliBettingProcess(1)
            for y in sequence:
                q = process.predictable_q()[0]
                coefficient = (q-.8)/(.8*.2)
                for p in [0, .2, .6, .8]:
                    expected = p*(q/.8)+(1-p)*((1-q)/.2)
                    self.assertLessEqual(expected, 1+1e-14)
                z = process.update([0], [y])[0]
                likelihood = q/.8 if y else (1-q)/(1-.8)
                self.assertAlmostEqual(z, np.log(likelihood), places=12)
                # The equivalent linear factor loses precision near q=1.
                np.testing.assert_allclose(z, np.log1p(coefficient*(y-.8)), atol=1e-9, rtol=0)

    def test_exact_wealth_expectation_and_optional_stopping(self):
        sequences = np.array(list(itertools.product([0, 1], repeat=10)))
        process = BernoulliBettingProcess(len(sequences))
        stopped = np.zeros(len(sequences), bool)
        wealth_at_stop = np.ones(len(sequences))
        for y in sequences.T:
            process.update(np.arange(len(sequences)), y)
            wealth = np.exp(process.log_e)
            newly = ~stopped & (wealth >= 2)
            wealth_at_stop[newly] = wealth[newly]
            stopped |= newly
        wealth_at_stop[~stopped] = wealth[~stopped]
        for p in [0, .3, .7, .8]:
            weights = p**sequences.sum(1)*(1-p)**(10-sequences.sum(1))
            self.assertLessEqual(np.dot(weights, wealth_at_stop), 1+1e-12)
            self.assertLessEqual(np.dot(weights, stopped), .5+1e-12)

    def test_variance_bound_is_predictable_and_bounds_all_bernoulli_probabilities(self):
        for kwargs, history in [({}, []), ({}, [0, 0, 1]), ({}, [1]*4),
                                (dict(p_hat_floor=.86), [0, 1]),
                                (dict(beta_a=100, beta_b=.001, q_epsilon=.01), [])]:
            process = BernoulliBettingProcess(2, **kwargs)
            for y in history:
                process.update([0, 1], [y, y])
            q = process.predictable_q()[0]
            outcomes = np.log([(1-q)/(1-process.threshold), q/process.threshold])
            expected = np.var(outcomes)  # Maximum variance: equal mass on the two outcomes.
            for p in [0, .1, .5, .8, .81, .99, 1]:
                weights = np.array([1-p, p])
                actual = np.dot(weights, (outcomes-np.dot(weights, outcomes))**2)
                self.assertLessEqual(actual, expected+1e-14)
            before = process.cumulative_variance.copy()
            process.update([0, 1], [0, 1])
            # The next vote changes wealth, but cannot change its own variance bound.
            np.testing.assert_allclose(process.cumulative_variance-before, expected, atol=1e-14)

    def test_blocks_match_sequential_predictable_updates_and_accumulated_variance(self):
        rng = np.random.default_rng(62)
        batched = BernoulliBettingProcess(5, threshold=.55)
        sequential = BernoulliBettingProcess(5, threshold=.55)
        for counts in [np.array([5, 1, 4, 8, 2]), np.array([40, 8, 12, 3, 25])]:
            votes = rng.integers(0, 2, counts.sum())
            batched.update_blocks(np.arange(5), counts, votes)
            offset = 0
            for k, count in enumerate(counts):
                for y in votes[offset:offset+count]:
                    sequential.update([k], [y])
                offset += count
            for attr in ['n', 's', 'log_e', 'cumulative_variance']:
                np.testing.assert_allclose(getattr(batched, attr), getattr(sequential, attr), atol=1e-12)

    def test_hidden_iid_streams_share_prefixes_across_allocation_orders(self):
        first = HiddenBernoulliVotes([.8, .5], 202)
        second = HiddenBernoulliVotes([.8, .5], 202)
        _, _, votes = first.reveal_allocation(np.array([70, 80]))
        _, _, early = second.reveal_allocation(np.array([30, 20]))
        _, _, later = second.reveal_allocation(np.array([40, 60]))
        np.testing.assert_array_equal(votes[:70], np.r_[early[:30], later[:40]])
        np.testing.assert_array_equal(votes[70:], np.r_[early[30:], later[40:]])
        self.assertNotEqual(int(votes[:70].sum()), 56)  # not a fixed-success reservoir
        np.testing.assert_array_equal(first.cursor, [70, 80])

    def test_invalid_process_and_votes(self):
        for kwargs in [dict(threshold=0), dict(threshold=1), dict(beta_a=0), dict(q_epsilon=.3),
                       dict(q_epsilon=1e-20), dict(p_hat_floor=.79),
                       dict(p_hat_floor=1), dict(p_hat_floor=np.nan)]:
            with self.assertRaises(ValueError):
                BernoulliBettingProcess(2, **kwargs)
        process = BernoulliBettingProcess(2)
        for arms, votes in [([0, 0], [0, 1]), ([-1], [1]), ([2], [1]), ([0], [2]), ([0], [.2])]:
            with self.assertRaises(ValueError):
                process.update(arms, votes)
        np.testing.assert_array_equal(process.n, 0)


class ExperimentTests(unittest.TestCase):
    def test_allocator_uses_tuned_loglog_variance_including_neutral_bets(self):
        cfg = GalaxyIIDConfig(n_replications=1, initial_votes_per_galaxy=5, budget_per_hypothesis=6,
                              phase_size=1, checkpoints=(0, 1))

        for outcome in [0, 1]:
            def checked_allocation(method, log_e, counts, variance, *args, **kwargs):
                expected = []
                for n in counts:
                    p = (outcome*np.arange(n)+1)/(np.arange(n)+2)
                    q = np.clip(np.maximum(cfg.p_hat_floor, p), cfg.vote_threshold, 1-cfg.q_epsilon)
                    gap = np.log(q/cfg.vote_threshold)-np.log((1-q)/(1-cfg.vote_threshold))
                    expected.append(np.sum(.25*gap**2))
                V = np.array(expected)
                W = np.maximum(V, cfg.variance_c)
                h = (np.pi**2/6)*(1+np.log2(W/cfg.variance_c))**2
                expected_score_variance = cfg.variance_a*W/counts**2*np.log(h/(cfg.variance_delta/(8*len(counts))))
                self.assertEqual(kwargs['variance_multiplier'], 1.)
                scores = eps_scores(log_e, counts, variance, kwargs['variance_multiplier'], np.ones(2))
                np.testing.assert_allclose(scores, log_e/counts+np.sqrt(expected_score_variance))
                self.assertTrue(np.all(scores > log_e/counts))
                return allocation_probabilities(method, log_e, counts, variance, *args, **kwargs)

            with patch('galaxyzoo.galaxy_zoo_iid_experiment.allocation_probabilities',
                       side_effect=checked_allocation) as allocate:
                _, snapshots = simulate_policy(HiddenBernoulliVotes([outcome]*2, 100), 2, 'e-PS', cfg, 222)
            self.assertEqual(allocate.call_count, 2)
            self.assertTrue(np.all(snapshots[-1]['cumulative_variance'] >= snapshots[0]['cumulative_variance']))
            if outcome == 0:
                np.testing.assert_array_equal(snapshots[-1]['cumulative_variance'], 0)
            else:
                self.assertTrue(np.any(snapshots[-1]['cumulative_variance'] > snapshots[0]['cumulative_variance']))

    def test_theoretical_coefficient_recovers_stitched_boundary(self):
        # Check the stitched envelope against the underlying exponential-
        # supermartingale boundary in each geometric variance epoch.
        for c, delta in [(1., .2), (.3, .05)]:
            V = c*np.r_[0., np.logspace(-8, 12, 1000)]
            W = np.maximum(V, c)
            epoch = np.floor(np.log2(W/c))
            error = delta/(8*10000)/((np.pi**2/6)*(epoch+1)**2)
            tilt = np.sqrt(2*np.log(1/error)/(c*2**(epoch+.5)))
            linear_boundary = np.log(1/error)/tilt + tilt*W/2
            a = (2**.25 + 2**(-.25))**2/2
            squared = loglog_variance_numerator(V, 10000, a, c, delta)
            self.assertTrue(np.all(squared >= linear_boundary**2*(1-1e-14)))
            np.testing.assert_array_equal(squared[V <= c], squared[0])
            self.assertTrue(np.all(np.diff(squared[V > c]) > 0))
            self.assertGreater(squared[0], 0)

    def test_with_replacement_budget_accounting_and_shared_initialization(self):
        cfg = GalaxyIIDConfig(n_replications=1, budget_per_hypothesis=150,
                              phase_size=17, eps_draws=8)
        first = []
        for method in METHODS:
            sampler = HiddenBernoulliVotes([0, .8, .9, 1], 100)
            budgets, snapshots = simulate_policy(sampler, 4, method, cfg, 222)
            for budget, snapshot in zip(budgets, snapshots):
                self.assertEqual(snapshot['n'].sum(), budget)
                np.testing.assert_array_equal(snapshot['rejected'], ebh(snapshot['log_e'], cfg.fdr_level))
                self.assertTrue(np.isfinite(snapshot['log_e']).all())
            np.testing.assert_array_equal(sampler.cursor, snapshots[-1]['n'])
            self.assertGreater(snapshots[-1]['n'].max(), 40)
            first.append(snapshots[0]['s'])
        np.testing.assert_array_equal(first[0], first[1])
        np.testing.assert_array_equal(first[0], first[2])

    def test_config_validation_and_main_protocol(self):
        GalaxyIIDConfig().validate()
        for kwargs in [dict(n_hypotheses=True), dict(n_hypotheses=0), dict(phase_size=1.2),
                       dict(checkpoints=[]), dict(checkpoints=[0, .5, .5, 1]),
                       dict(variance_a=0), dict(variance_a=np.nan), dict(variance_a=np.inf),
                       dict(variance_c=0), dict(variance_c=np.nan), dict(variance_c=np.inf),
                       dict(variance_delta=0), dict(variance_delta=1), dict(variance_delta=np.nan),
                       dict(p_hat_floor=.79), dict(p_hat_floor=1),
                       dict(n_hypotheses='all'), dict(betting_strategy='direct'),
                       dict(include_star_as_failure=False), dict(stop_rejected=False),
                       dict(total_vote_budget=10)]:
            with self.assertRaises(ValueError):
                GalaxyIIDConfig(**kwargs).validate()
        with self.assertRaises(ValueError):
            GalaxyIIDConfig(initial_votes_per_galaxy=101, budget_per_hypothesis=100).budgets(100)

    def test_loader_checks_actual_header_and_empty_eligible_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'catalog.csv'
            path.write_text('dr7objid,fraction\n1,0.9\n')
            with self.assertRaisesRegex(ValueError, 'Missing required'):
                load_catalog(path)
            with path.open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['dr7objid']+COUNTS)
                writer.writerow(['one', 1, 2, 1])
            ids, N, S, summary = load_catalog(path, 30)
            self.assertEqual(len(ids), 0)
            self.assertIsNone(summary['alternative_fraction'])
            self.assertIsNone(summary['eligible_vote_distribution']['0.5'])

    def test_catalog_integrity_filtering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'catalog.csv'
            with path.open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['dr7objid']+COUNTS+['total_classifications'])
                writer.writerows([
                    ['good', 2, 6, 2, 10], ['bad', -1, 4, 2, 5],
                    ['fractional', 1.5, 3, 1, 5.5], ['zero', 0, 0, 0, 0],
                    ['dup', 1, 4, 1, 6], ['dup', 1, 4, 1, 6],
                    ['mismatch', 1, 3, 1, 8]])
            ids, N, S, summary = load_catalog(path, min_votes=1)
            np.testing.assert_array_equal(ids, ['good'])
            np.testing.assert_array_equal(N, [10])
            np.testing.assert_array_equal(S, [6])
            self.assertEqual(summary['eligible_galaxies'], 1)

    def test_catalog_truth_matches_iid_probability_at_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'catalog.csv'
            with path.open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['dr7objid']+COUNTS)
                writer.writerows([['boundary', 2, 1, 0], ['above', 1, 2, 0]])
            _, N, S, summary = load_catalog(path, min_votes=1, threshold=1/3)
            self.assertEqual(summary['alternative_fraction'], np.mean(S/N > 1/3))
            self.assertEqual(summary['alternative_fraction'], .5)
            for threshold in [-.1, 1, np.nan]:
                with self.assertRaises(ValueError):
                    load_catalog(path, min_votes=1, threshold=threshold)

    def test_end_to_end_truth_selection_and_resume_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'catalog.csv'
            with path.open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['dr7objid']+COUNTS)
                writer.writerows([[str(k), smooth, success, star] for k, (smooth, success, star)
                                  in enumerate([(10, 0, 0), (5, 5, 0), (2, 8, 0), (1, 9, 0), (0, 10, 0), (1, 7, 2)])])
            cfg = GalaxyIIDConfig(dataset_path=str(path), min_original_votes=5, n_hypotheses=6,
                n_replications=2, budget_per_hypothesis=60, phase_size=31, eps_draws=8)
            out = root/'results'
            run(cfg, out)
            self.assertTrue(validate(out, reconstruction_replications=2)['passed'])
            parallel = root/'parallel'
            run(cfg, parallel, workers=2)
            for checkpoint in out.glob('rep*.npz'):
                with np.load(checkpoint) as serial, np.load(parallel/checkpoint.name) as concurrent:
                    for key in serial.files:
                        np.testing.assert_array_equal(serial[key], concurrent[key])
            summary = json.loads((out/'results_summary.json').read_text())
            self.assertEqual(summary['true_alternatives'], 2)  # p=.8 is null
            self.assertFalse(summary['chronological_replay'])
            self.assertNotIn('sample_savings', summary)
            for name in ('sample_savings.csv', 'allocation_bins.csv', 'evalue_trajectories_plot_data.csv'):
                self.assertFalse((out/name).exists())
            run_bh(out)
            for folder in (out, out/'fixed_horizon_bh'):
                with (folder/'metrics.csv').open() as stream:
                    rows = list(csv.DictReader(stream))
                fields = set(rows[0]) - {'method', 'budget_fraction', 'requested_votes', 'replications',
                                         'actual_votes', 'actual_votes_se', 'total_votes'}
                self.assertEqual(fields, {'tpr', 'tpr_se', 'fdr', 'fdr_se'})
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('rep*.npz')}
            run(cfg, out)
            self.assertEqual(hashes, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('rep*.npz')})
            metadata = (out/'config.json').read_bytes()
            with self.assertRaisesRegex(ValueError, 'configuration/source mismatch'):
                run(replace(cfg, beta_a=2), out)
            self.assertEqual(metadata, (out/'config.json').read_bytes())
            # Changing final success fractions with unchanged N cannot change IDs.
            with np.load(out/'selected_galaxies.npz') as selected:
                chosen = selected['ids'].copy()
            with path.open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['dr7objid']+COUNTS)
                writer.writerows([[str(k), 0, 10, 0] for k in range(6)])
            with self.assertRaisesRegex(ValueError, 'checkpoint data'):
                run(cfg, out)
            run(cfg, root/'changed_truth')
            with np.load(root/'changed_truth'/'selected_galaxies.npz') as selected:
                np.testing.assert_array_equal(chosen, selected['ids'])


if __name__ == '__main__':
    unittest.main()
