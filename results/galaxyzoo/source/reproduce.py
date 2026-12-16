"""Run an experiment and its R figures from this repository."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*command):
    subprocess.run([str(value) for value in command], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('simulation', 'sensitivity', 'betting', 'galaxyzoo', 'jester', 'watermark'))
    parser.add_argument('--data', type=Path, help='Catalog, ratings CSV, or generated watermark pool directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--bootstrap', action='store_true', help='Jester only: sample from each full joke population')
    parser.add_argument('--trials', type=int, default=200, help='Total trials per experiment')
    args = parser.parse_args()
    if args.bootstrap and args.experiment != 'jester':
        parser.error('--bootstrap applies only to jester')
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.trials < 2:
        parser.error('--trials must be at least 2')
    if args.experiment in ('galaxyzoo', 'jester', 'watermark') and args.data is None:
        parser.error('--data is required for this experiment')
    if args.experiment in ('simulation', 'sensitivity', 'betting') and args.data is not None:
        parser.error('Simulations do not accept --data')
    data = None
    if args.data is not None:
        try:
            data = args.data.expanduser().resolve(strict=True)
        except (FileNotFoundError, NotADirectoryError):
            parser.error(f'--data path does not exist: {args.data}. Provide the actual input path.')
        if args.experiment == 'watermark' and not data.is_dir():
            parser.error('Watermark --data requires a directory containing the generated pools')
        if args.experiment in ('galaxyzoo', 'jester') and not data.is_file():
            parser.error(f'{args.experiment} --data requires an input file')
    output = args.output.resolve()
    run('Rscript', '--vanilla', ROOT/'check_environment.R')
    python = sys.executable
    if args.experiment == 'sensitivity':
        run(python, ROOT/'sensitivity.py', '--trials', args.trials, '--output', output)
        run('Rscript', '--vanilla', ROOT/'plot_sensitivity.R', output/'analysis')
    elif args.experiment in ('simulation', 'betting'):
        extra = ('--families', 'gaussian', '--dimensions', '1', '--constructions', 'Betting') if args.experiment == 'betting' else ()
        run(python, ROOT/'main.py', *extra, '--trials', args.trials, '--output', output)
        directories = [output/'gaussian_d1'] if extra else [output/name for name in ('gaussian_d1', 'gaussian_d5', 'student_t_d1', 'student_t_d5')]
        labels = ['Gaussian (d=1)'] if extra else ['Gaussian (d=1)', 'Gaussian (d=5)', 'Student-t (d=1)', 'Student-t (d=5)']
        run('Rscript', '--vanilla', ROOT/'plot.R', *directories, '--labels', *labels, '--output', output/'figures')
        if not extra:
            run('Rscript', '--vanilla', ROOT/'plot_comparison.R', *directories, '--labels', *labels, '--output', output/'comparison')
    elif args.experiment == 'galaxyzoo':
        run(python, '-m', 'galaxyzoo.run_galaxy_zoo_iid', '--data', data, '--output', output,
            '--trials', args.trials, '--workers', args.workers)
        run(python, '-m', 'galaxyzoo.validate_galaxy_zoo_iid_results', output)
        run('Rscript', '--vanilla', ROOT/'galaxyzoo/plot_galaxy_zoo_iid.R', output)
    elif args.experiment == 'jester':
        extra = ('--bootstrap',) if args.bootstrap else ()
        run(python, '-m', 'joke.run_jester', '--data', data, '--output', output, '--workers', args.workers, '--trials', args.trials, *extra)
        run('Rscript', '--vanilla', ROOT/'joke/plot_jester.R', output)
    else:
        run(python, '-m', 'watermark.run', '--data', data, '--output', output, '--workers', args.workers, '--trials', args.trials)
        run('Rscript', '--vanilla', ROOT/'watermark/plot_watermark.R', output)


if __name__ == '__main__':
    main()
