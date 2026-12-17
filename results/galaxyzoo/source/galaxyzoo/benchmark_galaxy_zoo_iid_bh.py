"""Exact binomial BH at prespecified budgets on the original GZ2 IID streams.

Use outcome-independent round-robin counts, never the original policies' stopped
sample counts. Original experiment checkpoints and their provenance stay intact.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.stats import binom
from galaxyzoo.bernoulli_eprocess import HiddenBernoulliVotes
from bandit.fixed_horizon import bh
from galaxyzoo.statistics import mean_se
from bandit.results import write_csv, write_json


def fixed_horizon_bh(sampler, n_arms, budgets, threshold, alpha):
    """BH receives only simulated counts; budgets and counts ignore outcomes."""
    n = np.zeros(n_arms, dtype=np.int64)
    s = np.zeros(n_arms, dtype=np.int64)
    snapshots = []
    for budget in budgets:
        target = budget//n_arms+(np.arange(n_arms) < budget % n_arms)
        arms, counts, votes = sampler.reveal_allocation(target-n)
        if len(arms):
            starts = np.r_[0, np.cumsum(counts[:-1])]
            s[arms] += np.add.reduceat(votes, starts)
        n = target
        pvalues = binom.sf(s-1, n, threshold)
        snapshots.append(dict(n=n.copy(), s=s.copy(), pvalues=pvalues,
                              rejected=bh(pvalues, alpha)))
    return snapshots


def run(directory):
    root = Path(directory)
    cfg = SimpleNamespace(**json.loads((root/'config.json').read_text()))
    with np.load(root/'selected_galaxies.npz', allow_pickle=False) as selected:
        N, S = selected['N'], selected['S']
    K = len(N)
    with np.load(root/'rep000_Uniform.npz', allow_pickle=False) as parent:
        budgets = parent['budgets']
    truth = S/N > cfg.vote_threshold
    H1 = int(truth.sum())
    records, all_metrics, seeds = [], [], []
    for rep in range(cfg.n_replications):
        with np.load(root/f'rep{rep:03d}_Uniform.npz', allow_pickle=False) as parent:
            seed = int(parent['outcome_seed'])
        seeds.append(seed)
        sampler = HiddenBernoulliVotes(S/N, seed)
        snapshots = fixed_horizon_bh(sampler, K, budgets, cfg.vote_threshold, cfg.fdr_level)
        per_rep = []
        for j, snapshot in enumerate(snapshots):
            rejected = snapshot['rejected']
            td = int((rejected & truth).sum())
            fd = int((rejected & ~truth).sum())
            row = dict(replication=rep, budget_fraction=cfg.checkpoints[j],
                       total_votes=int(budgets[j]),
                       tpr=td/max(H1, 1), fdp=fd/max(td+fd, 1))
            records.append(row)
            per_rep.append([row['tpr'], row['fdp']])
        all_metrics.append(per_rep)
    means, ses = mean_se(np.array(all_metrics))
    metrics = []
    for j, budget in enumerate(budgets):
        row = dict(method='Fixed-horizon BH (round-robin)', total_votes=int(budget),
                   budget_fraction=cfg.checkpoints[j], replications=cfg.n_replications)
        for i, name in enumerate(['tpr', 'fdr']):
            row[name], row[name+'_se'] = float(means[j, i]), float(ses[j, i])
        metrics.append(row)
    out = root/'fixed_horizon_bh'
    out.mkdir(exist_ok=True)
    write_csv(out/'replication_metrics.csv', records)
    write_csv(out/'metrics.csv', metrics)
    summary = dict(method='Fixed-horizon exact binomial BH', allocation='deterministic round-robin; no stopping',
                   hypotheses=K, true_alternatives=H1, replications=cfg.n_replications,
                   vote_threshold=cfg.vote_threshold, fdr_level=cfg.fdr_level,
                   final_votes_per_galaxy=int(budgets[-1]//K),
                   parent_experiment=str(root.resolve()), outcome_seeds=seeds,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   final_metrics=metrics[-1])
    write_json(out/'results_summary.json', summary)
    final = metrics[-1]
    text = ('# Fixed-horizon BH: Galaxy Zoo IID benchmark\n\n'
        'Same fixed galaxy subset and per-arm outcome seeds as the parent semi-synthetic IID '
        'experiment. This is sampling with replacement, not chronological replay. '
        'Round-robin sample counts are prespecified and independent of outcomes; '
        'rejected arms continue to be sampled. BH uses exact one-sided binomial '
        'p-values P[Binomial(n, tau) >= s] at alpha='+str(cfg.fdr_level)+'.\n\n'
        f'{K:,} galaxies; {cfg.n_replications} replications; {int(budgets[-1]):,} total votes; '
        f'{int(budgets[-1]//K)}–{int(np.ceil(budgets[-1]/K))} votes per galaxy at the final horizon.\n\n'
        f'- TPR: {final["tpr"]:.4%} ± {final["tpr_se"]:.4%}.\n'
        f'- FDR (mean FDP): {final["fdr"]:.6f} ± {final["fdr_se"]:.6f}.\n\n'
        'All ± values are replication standard errors. Each checkpoint is a separate '
        'fixed-budget analysis; these p-values are not used for adaptive stopping. '
        'The parent uniform policy freezes e-BH rejections, so its saved stopped '
        'counts are not used for ordinary binomial BH.\n')
    (out/'SUMMARY.md').write_text(text)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Completed Galaxy Zoo IID result directory')
    result = run(parser.parse_args().directory)
    print(json.dumps(result['final_metrics'], indent=2))
