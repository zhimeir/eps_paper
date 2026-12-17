"""Build Figure 1 from the saved multivariate Gaussian Oracle trials."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from bandit.results import PROJECT_ROOT, write_csv
from bandit.validation import validate_saved_trial_arrays


TARGETS = (*range(10, 100, 10), 99)


def target_budgets(hit_time, hit_fdp, signals, horizon, targets=TARGETS):
    """Invert the mean TPR curve at integer pulls for a fixed set of signals."""
    total = len(hit_time) * signals
    if total == 0:
        raise ValueError("Target TPR requires at least one nonnull arm")
    increments = np.zeros(horizon + 1, dtype=np.int64)
    for times, fdps in zip(hit_time, hit_fdp):
        # Several ranks may be crossed at once. The saved FDP applies to the
        # whole rejection set, so only the last rank of each jump counts.
        reached = np.isfinite(times)
        ranks = np.flatnonzero(reached & (times != np.r_[times[1:], np.nan]))
        true_counts = np.rint((ranks + 1) * (1 - fdps[ranks])).astype(int)
        increments[times[ranks].astype(int)] += np.diff(true_counts, prepend=0)
    cumulative = increments.cumsum()
    rows = []
    for percent in targets:
        # Use integer comparisons so a value just below the target never rounds up.
        required = (percent * total + 99) // 100
        budget = int(np.searchsorted(cumulative, required))
        if budget > horizon:
            raise ValueError(f"Mean TPR did not reach {percent}% by {horizon} pulls")
        rows.append(dict(target_tpr_pct=percent, budget=budget,
                         tpr_before=cumulative[budget - 1] / total, tpr_at_budget=cumulative[budget] / total))
    return rows


def build(directory, output):
    config = json.loads((directory / 'config.json').read_text())
    if (config['family'], config['dimension']) != ('gaussian', 5) or config['resample_truth']:
        raise ValueError("Figure 1 requires the fixed-truth Gaussian d=5 simulation")
    with np.load(directory / 'trials.npz', allow_pickle=False) as saved:
        data = dict(saved)
    validate_saved_trial_arrays(data, config)
    signals = np.count_nonzero(data['theta'])
    left, right = [], []
    for method in ('Uniform', 'e-PS'):
        prefix = f'Oracle_{method}_'
        rows = target_budgets(data[prefix + 'hit_time'], data[prefix + 'hit_fdp'],
                              signals, config['horizon'])
        left.extend(dict(method=method, **row) for row in rows)
        for budget, fdr in zip(data['budgets'], data[prefix + 'fdp'].mean(axis=0)):
            right.append(dict(method=method, budget=budget, log_budget=np.log(budget),
                              fdr=fdr, alpha=config['alpha']))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'target_budgets.csv', left)
    write_csv(output / 'fdr_by_budget.csv', right)
    subprocess.run(['Rscript', '--vanilla', PROJECT_ROOT / 'plot_intro.R', output], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=PROJECT_ROOT / 'results/simulation/gaussian_d5')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'output/pdf/intro')
    args = parser.parse_args()
    build(args.input, args.output)
