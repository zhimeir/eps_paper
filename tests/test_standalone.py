"""Verify the reproduction outside its source workspace and reject substitutes."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bandit.batched_sampler import capped_multinomial
from bandit.results import PROJECT_ROOT
from main import parse_args
from reproduce import main as reproduce
from setup_env import main as setup_environment
from galaxyzoo.galaxy_zoo_iid_experiment import GalaxyIIDConfig
from joke.run_jester import parse_args as parse_jester_args
from watermark.run import parse_args as parse_watermark_args


class StandaloneTests(unittest.TestCase):
    def test_experiment_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory)/'new')
            simulation = parse_args(['--output', output])
            self.assertEqual((simulation.trials, simulation.diagnostics), (200, True))
            self.assertEqual((simulation.arms, simulation.horizon, simulation.alpha), (50, 15000, .05))
            self.assertEqual((simulation.variance_s, simulation.variance_a, simulation.variance_c,
                              simulation.variance_delta), (2., .1, 1., .1))
            betting = parse_args(['--output', output, '--families', 'gaussian',
                                  '--dimensions', '1', '--constructions', 'Betting'])
            self.assertEqual((betting.trials, betting.diagnostics), (200, False))
            self.assertEqual(parse_jester_args(['--data', directory, '--output', output]).trials, 200)
            self.assertEqual(parse_watermark_args([]).trials, 200)
            self.assertEqual(GalaxyIIDConfig().n_replications, 200)
            config = json.loads((PROJECT_ROOT/'galaxyzoo/configs/galaxy_zoo_iid_main.json').read_text())
            self.assertEqual(config['n_replications'], 200)

    def test_reproduce_preserves_experiment_defaults_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root/'input.csv'
            catalog.touch()
            for experiment in ('simulation', 'betting', 'sensitivity', 'jester', 'galaxyzoo', 'watermark'):
                args = [experiment, '--output', str(root/'new')]
                if experiment in ('galaxyzoo', 'jester', 'watermark'):
                    args += ['--data', str(root if experiment == 'watermark' else catalog)]
                for override in ([], ['--trials', '10']):
                    with self.subTest(experiment=experiment, override=override), patch('reproduce.run') as runner:
                        reproduce(args + override)
                        command = list(map(str, runner.call_args_list[1].args))
                        if override:
                            self.assertEqual(command[command.index('--trials') + 1], '10')
                        else:
                            self.assertNotIn('--trials', command)
                        if experiment in ('simulation', 'betting'):
                            parsed = parse_args(command[2:])
                            self.assertEqual(parsed.trials, 10 if override else 200)
                        if experiment == 'jester':
                            parse_jester_args(command[3:])

    def test_setup_rejects_python39_before_changing_the_environment(self):
        with patch('setup_env.sys.version_info', (3, 9, 6)), patch('setup_env.venv.EnvBuilder') as builder:
            with self.assertRaisesRegex(SystemExit, 'Python 3.12 is required'):
                setup_environment()
            builder.assert_not_called()

    def test_all_models_run_from_an_isolated_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'source'
            shutil.copytree(PROJECT_ROOT, source, ignore=shutil.ignore_patterns(
                '.git', '.venv', '__pycache__', 'results', 'output', 'data', 'model_cache'))
            output = root/'results'
            run = subprocess.run([sys.executable, '-E', '-s', '-B', str(source/'main.py'),
                '--arms', '4', '--trials', '2', '--horizon', '24', '--points', '3',
                '--output', str(output)], cwd=root, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            for setting in ('gaussian_d1', 'gaussian_d5', 'student_t_d1', 'student_t_d5'):
                self.assertTrue(json.loads((output/setting/'validation.json').read_text()))
                config = json.loads((output/setting/'config.json').read_text())
                self.assertEqual(config['first_ebh_pull'], {'Oracle': 4, 'Adaptive': 20})
            manifest = json.loads((output/'source_sha256.json').read_text())
            self.assertIn('watermark/generate.py', manifest)
            self.assertFalse(any(name.startswith(('gene/', 'drug/', 'results/', 'output/')) for name in manifest))
            again = subprocess.run([sys.executable, str(source/'main.py'),
                '--output', str(output)], cwd=root, capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertIn('fresh output directory', again.stderr)

    def test_invalid_variance_and_unsupported_modes_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            for option, value in (('--variance-a', '0'), ('--variance-c', '0'),
                                  ('--variance-delta', '1'), ('--variance-s', '1')):
                with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(['--output', str(Path(directory)/'new'), option, value])

    def test_allocation_does_not_substitute_uniform_weights(self):
        with self.assertRaisesRegex(ValueError, 'no positive probability'):
            capped_multinomial(np.zeros(2), 1, np.ones(2, dtype=int), Mock())


if __name__ == '__main__':
    unittest.main()
