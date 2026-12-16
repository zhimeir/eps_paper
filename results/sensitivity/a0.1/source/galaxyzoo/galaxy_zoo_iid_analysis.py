"""Post-experiment evaluation and CSV export; figures are generated directly in R."""
import json
from pathlib import Path
import numpy as np
from .statistics import mean_se
from .galaxy_zoo_iid_experiment import METHODS, EXPERIMENT
from bandit.results import write_csv, write_json


def analyze(directory):
    out = Path(directory)
    cfg = json.loads((out/'config.json').read_text())
    with np.load(out/'selected_galaxies.npz', allow_pickle=False) as selected:
        N, S = selected['N'], selected['S']
    p = S/N
    truth = p > cfg['vote_threshold']
    H1, K = int(truth.sum()), len(N)
    records, rep_records, max_fdr = [], [], {}
    for method in METHODS:
        per_rep = []
        for rep in range(cfg['n_replications']):
            with np.load(out/f'rep{rep:03d}_{method}.npz', allow_pickle=False) as data:
                rejected = data['rejected']
                budgets, votes = data['budgets'], data['actual_votes']
            true = (rejected & truth).sum(-1)
            false = (rejected & ~truth).sum(-1)
            tpr = true / max(H1, 1)
            fdp = false / np.maximum(true + false, 1)
            per_rep.append((tpr, fdp, votes))
            for j, frac in enumerate(cfg['checkpoints']):
                rep_records.append(dict(method=method, replication=rep, budget_fraction=frac,
                    requested_votes=int(budgets[j]), actual_votes=int(votes[j]),
                    tpr=float(tpr[j]), fdp=float(fdp[j])))
        means, ses = mean_se(np.asarray(per_rep))
        max_fdr[method] = float(means[1].max())
        for j, frac in enumerate(cfg['checkpoints']):
            row = dict(method=method, budget_fraction=frac, requested_votes=int(budgets[j]),
                       replications=cfg['n_replications'])
            for i, name in enumerate(('tpr', 'fdr', 'actual_votes')):
                row[name], row[name+'_se'] = float(means[i, j]), float(ses[i, j])
            records.append(row)
    write_csv(out/'metrics.csv', records)
    write_csv(out/'replication_metrics.csv', rep_records)
    summary = dict(experiment=EXPERIMENT, chronological_replay=False, hypotheses=K,
                   true_alternatives=H1, replications=cfg['n_replications'],
                   vote_threshold=cfg['vote_threshold'], include_star_as_failure=cfg['include_star_as_failure'],
                   betting_strategy=cfg['betting_strategy'], total_vote_budget=int(budgets[-1]),
                   maximum_checkpoint_mean_fdr=max_fdr,
                   final_metrics={r['method']: r for r in records if r['budget_fraction'] == 1})
    write_json(out/'results_summary.json', summary)
    text = ('# Galaxy Zoo 2 semi-synthetic IID results\n\n'
            f'{K:,} galaxies, {H1:,} with vote fractions above {cfg["vote_threshold"]:g}. '
            f'Each method used {cfg["n_replications"]} trials with a budget of '
            f'{int(budgets[-1]):,} simulated votes per trial. '
            'The methods share per-galaxy vote streams within trials.\n\n'
            '| Method | TPR | FDR |\n|---|---:|---:|\n')
    for method in METHODS:
        row = summary['final_metrics'][method]
        text += (f'| {method} | {row["tpr"]:.4f} ± {row["tpr_se"]:.4f} | '
                 f'{row["fdr"]:.6f} ± {row["fdr_se"]:.6f} |\n')
    text += ('\nEstimates show means ± Monte Carlo standard errors. '
             'FDR is the mean of the trial-level false discovery proportions in '
             '`replication_metrics.csv`.\n')
    (out/'SUMMARY.md').write_text(text)
