# Galaxy Zoo 2 semi-synthetic IID results

10,000 galaxies, 1,096 with vote fractions above 0.8. Each method used 200 trials with a budget of 5,000,000 simulated votes per trial. The methods share per-galaxy vote streams within trials.

| Method | TPR | FDR |
|---|---:|---:|
| e-PS | 0.9168 ± 0.0003 | 0.000010 ± 0.000007 |
| Greedy | 0.6527 ± 0.0009 | 0.000000 ± 0.000000 |
| Uniform | 0.7548 ± 0.0004 | 0.000024 ± 0.000012 |

Estimates show means ± Monte Carlo standard errors. FDR is the mean of the trial-level false discovery proportions in `replication_metrics.csv`.
