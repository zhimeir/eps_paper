"""Check matched simulation sweeps and independent paired-statistic calculations."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.stats import t as student_t

from bandit.results import PROJECT_ROOT
from sensitivity import SCALES, analyze, parse_args


class SensitivityTests(unittest.TestCase):
    def test_defaults_keep_200_trials_per_coefficient(self):
        with tempfile.TemporaryDirectory() as directory:
            args = parse_args(['--output', str(Path(directory)/'new')])
            self.assertEqual(args.trials, 200)
            self.assertEqual((args.arms, args.horizon), (50, 15000))
            self.assertEqual(SCALES, (.05, .1, .2))

    def test_full_sweep_pairing_statistics_and_mismatch_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root/'sensitivity'
            command = [sys.executable, '-E', '-s', '-B', str(PROJECT_ROOT/'sensitivity.py'),
                '--arms', '6', '--trials', '4', '--horizon', '60', '--points', '3', '--output', str(output)]
            completed = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            analysis = output/'analysis'
            metadata = json.loads((analysis/'analysis_metadata.json').read_text())
            self.assertEqual(metadata['trials'], 4)
            self.assertEqual(metadata['relative_multipliers'], [.5, 1., 2.])
            self.assertGreater(metadata['baseline_arrays_verified_equal'], 0)
            for a in SCALES:
                for setting in ('gaussian_d1', 'gaussian_d5', 'student_t_d1', 'student_t_d5'):
                    config = json.loads((output/f'a{a:g}'/setting/'config.json').read_text())
                    self.assertEqual(config['variance_a'], a)
                    self.assertEqual(config['trials'], 4)
                    self.assertEqual(config['methods'], ['e-PS'])
            self.assertEqual({p.name for p in analysis.iterdir()},
                             {'budget_summary.csv', 'paired_budget_comparison.csv', 'analysis_metadata.json'})
            with (analysis/'budget_summary.csv').open() as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(len(summary), 72)
            self.assertEqual({r['method'] for r in summary}, {'e-PS'})
            self.assertEqual({r['construction'] for r in summary}, {'Oracle', 'Adaptive'})
            self.assertNotIn('fdr', summary[0])
            with (analysis/'paired_budget_comparison.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 48)
            self.assertEqual({(r['method'], r['metric']) for r in rows}, {('e-PS', 'TPR')})
            row = next(row for row in rows if row['setting'] == 'Gaussian (d=1)'
                and row['construction'] == 'Oracle' and row['method'] == 'e-PS'
                and float(row['a']) == .2 and row['metric'] == 'TPR' and int(row['budget']) == 60)
            with np.load(output/'a0.1/gaussian_d1/trials.npz') as reference, \
                    np.load(output/'a0.2/gaussian_d1/trials.npz') as variant:
                difference = variant['Oracle_e-PS_tpp'][:, -1] - reference['Oracle_e-PS_tpp'][:, -1]
            expected = difference.mean()
            se = difference.std(ddof=1)/2
            critical = student_t.ppf(.975, 3)
            np.testing.assert_allclose(
                [float(row[name]) for name in ('difference', 'paired_se', 'ci95_low', 'ci95_high')],
                [expected, se, expected-critical*se, expected+critical*se])
            repeated = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn('fresh output directory', repeated.stderr)
            config_path = output/'a0.2/gaussian_d1/config.json'
            config = json.loads(config_path.read_text())
            config['seed'] += 1
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Unmatched sensitivity configuration'):
                analyze({a: output/f'a{a:g}' for a in SCALES}, root/'invalid_analysis')
            self.assertFalse((root/'invalid_analysis').exists())


if __name__ == '__main__':
    unittest.main()
