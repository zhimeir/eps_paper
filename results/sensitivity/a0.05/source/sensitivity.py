"""Sweep the simulation score-variance coefficient and compare matched trials."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from bandit.results import PROJECT_ROOT, write_csv, write_json
from bandit.simulation import loglog_score_variance
from bandit.validation import validate_saved_trial_arrays
from main import parse_args as simulation_args, run_experiment

SCALES = (.05, .1, .2)
REFERENCE = .1
SETTINGS = {
    'gaussian_d1': 'Gaussian (d=1)', 'gaussian_d5': 'Gaussian (d=5)',
    'student_t_d1': 'Student-t (d=1)', 'student_t_d5': 'Student-t (d=5)',
}
CONSTRUCTIONS = ('Oracle', 'Adaptive')
ENGINE_FILES = ('main.py', 'bandit/experiment.py', 'bandit/simulation.py',
                'bandit/models.py', 'bandit/fixed_horizon.py', 'bandit/results.py',
                'bandit/validation.py')


def paired_contrast(previous, current, critical):
    difference = current.astype(float) - previous.astype(float)
    estimate = float(difference.mean())
    se = float(difference.std(ddof=1) / np.sqrt(len(difference)))
    return dict(mean_reference=float(previous.mean()), mean_variant=float(current.mean()),
                difference=estimate, paired_se=se,
                ci95_low=estimate-critical*se, ci95_high=estimate+critical*se)


def analyze(roots, output):
    """Require matched configurations, streams, source, and invariant baselines."""
    engines = {}
    for a, root in roots.items():
        manifest = json.loads((root/'source_sha256.json').read_text())
        for name, digest in manifest.items():
            if sha256((root/'source'/name).read_bytes()).hexdigest() != digest:
                raise ValueError('Source digest mismatch: ' + name)
        engines[a] = {name: manifest[name] for name in ENGINE_FILES}
    if any(engine != engines[REFERENCE] for engine in engines.values()):
        raise ValueError('Sensitivity runs used different simulation engines')
    for name, digest in engines[REFERENCE].items():
        if sha256((PROJECT_ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Simulation engine changed: ' + name)

    budget, paired_budget = [], []
    invariant_arrays = 0
    first_config = None
    allowed_differences = {'output', 'variance_a', 'variance_multiplier', 'effective_variance_a'}
    for setting, label in SETTINGS.items():
        configs = {a: json.loads((root/setting/'config.json').read_text()) for a, root in roots.items()}
        base = configs[REFERENCE]
        if first_config is None:
            first_config = base
        for name in ('K', 'trials', 'horizon', 'alpha', 'budgets', 'theta', 'seed', 'truth_seed',
                     'variance_s', 'variance_c', 'variance_delta', 'variance_kappa'):
            if base[name] != first_config[name]:
                raise ValueError('Unmatched simulation settings: ' + name)
        reps = base['trials']
        critical = float(student_t.ppf(.975, reps-1))
        arrays = {}
        for a, root in roots.items():
            config = configs[a]
            if set(config) != set(base) or any(
                    config[name] != base[name] for name in base if name not in allowed_differences):
                raise ValueError('Unmatched sensitivity configuration: ' + setting)
            np.testing.assert_allclose([config['variance_a'], config['effective_variance_a']], a)
            with np.load(root/setting/'trials.npz', allow_pickle=False) as saved:
                values = arrays[a] = dict(saved)
            validate_saved_trial_arrays(values, config)
            # Check that only the variance scale changes, including at V=0.
            v, n = np.array([0., .5, 1., 2., 10., 100.]), np.arange(1, 7)
            kwargs = dict(s=base['variance_s'], c=base['variance_c'], delta=base['variance_delta'])
            scaled = loglog_score_variance(v, n, base['K'], multiplier=config['variance_multiplier'], **kwargs)
            reference = loglog_score_variance(v, n, base['K'], multiplier=base['variance_multiplier'], **kwargs)
            np.testing.assert_allclose(scaled, (a/REFERENCE)*reference, rtol=1e-14)
            for construction in CONSTRUCTIONS:
                tpp = values[f'{construction}_e-PS_tpp']
                for j, checkpoint in enumerate(base['budgets']):
                    observations = tpp[:, j]
                    budget.append(dict(setting=label, a=a, construction=construction, method='e-PS',
                                       budget=checkpoint, tpr=float(observations.mean()),
                                       tpr_se=float(observations.std(ddof=1) / np.sqrt(reps))))

        baseline = arrays[REFERENCE]
        for a, values in arrays.items():
            if a == REFERENCE:
                continue
            if set(values) != set(baseline):
                raise ValueError('Unmatched sensitivity trial arrays: ' + setting)
            for name in baseline:
                if name in ('theta', 'budgets') or name.startswith((
                        'Oracle_Greedy_', 'Adaptive_Greedy_', 'Oracle_Uniform_', 'Adaptive_Uniform_', 'Fixed_BH_')):
                    np.testing.assert_array_equal(values[name], baseline[name],
                                                  err_msg=f'{setting} a={a} {name}')
                    invariant_arrays += 1
            for construction in CONSTRUCTIONS:
                field = f'{construction}_e-PS_tpp'
                for j, checkpoint in enumerate(base['budgets']):
                    paired_budget.append(dict(setting=label, construction=construction, method='e-PS',
                        a=a, reference_a=REFERENCE, budget=checkpoint, metric='TPR',
                        **paired_contrast(baseline[field][:, j], values[field][:, j], critical)))

    output.mkdir(parents=True)
    write_csv(output/'budget_summary.csv', budget)
    write_csv(output/'paired_budget_comparison.csv', paired_budget)
    metadata = dict(inputs={str(a): str(root) for a, root in roots.items()}, scales=list(roots),
        reference_a=REFERENCE, relative_multipliers=[a/REFERENCE for a in roots],
        settings=list(SETTINGS.values()), constructions=list(CONSTRUCTIONS), methods=['e-PS'], metrics=['TPR'],
        horizon=base['horizon'], trials=reps, K=base['K'], alpha=base['alpha'],
        seed=base['seed'], truth_seed=base['truth_seed'],
        variance_s=base['variance_s'], variance_c=base['variance_c'], variance_delta=base['variance_delta'],
        variance_kappa=base['variance_kappa'],
        intervals=f'pointwise paired t intervals with {reps-1} degrees of freedom',
        pairing='trial index, matched truth and initial PRNG state within setting, construction and method',
        baseline_arrays_verified_equal=invariant_arrays,
        engine_source_sha256=engines[REFERENCE])
    write_json(output/'analysis_metadata.json', metadata)
    return metadata


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=200)
    parser.add_argument('--arms', type=int, default=50)
    parser.add_argument('--horizon', type=int, default=15000)
    parser.add_argument('--points', type=int, default=10)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--truth-seed', type=int, default=0)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Choose a fresh output directory')
    return args


def run(args):
    if args.output.exists():
        raise ValueError('Choose a fresh output directory')
    roots = {a: args.output/f'a{a:g}' for a in SCALES}
    configs = [simulation_args([
        '--output', str(root), '--variance-a', str(a), '--trials', str(args.trials),
        '--arms', str(args.arms), '--horizon', str(args.horizon), '--points', str(args.points),
        '--methods', 'e-PS', '--no-diagnostics', '--seed', str(args.seed),
        '--truth-seed', str(args.truth_seed)]) for a, root in roots.items()]
    for config in configs:
        run_experiment(config)
    return analyze(roots, args.output/'analysis')


if __name__ == '__main__':
    run(parse_args())
