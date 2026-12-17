# Bandit multiple testing reproduction

This repository contains the code to reproduce the numerical 
results in the paper [*Sample-Efficient Multiple Testing with Adaptive Data Collection*](https://arxiv.org/abs/2609.26651).

## Install

Use Python 3.12 (verified with 3.12.16) and R 4.6.0. Python dependencies are pinned.
The setup command checks the interpreter, creates an isolated environment,
updates pip, and installs the exact versions:

```sh
python3.12 setup_env.py
```

The plotting packages are ggplot2 4.0.3, jsonlite 2.0.0, ragg 1.5.2,
showtext 0.9.8, sysfonts 0.8.9, and systemfonts 1.3.2. Install these versions
and Times New Roman Regular, then check:

```sh
Rscript --vanilla check_environment.R
```

Run all commands from this directory. Missing data, packages, model snapshots,
fonts, or requested devices cause an error.

## Reproduce

Download the input files for the experiments you want to run. Git ignores
both files at the paths below.

- **Galaxy Zoo 2** — Download the [Hart et al. (2016) catalog](https://gz2hart.s3.amazonaws.com/gz2_hart16.csv.gz)
  from the [Galaxy Zoo data release](https://data.galaxyzoo.org/) and keep it
  compressed as `data/gz2_hart16.csv.gz`.
- **Jester** — Download the [1.7M ratings dataset from Kaggle](https://www.kaggle.com/datasets/vikashrajluhaniwal/jester-17m-jokes-ratings-dataset)
  and extract `jester_ratings.csv` to `data/jester_ratings.csv`.

If you store the files elsewhere, pass their paths to `--data`.
Choose a fresh `--output` directory if you already have a completed run.

```sh
# Section 6, all four settings with Oracle and Adaptive e-processes, UCB and BH.
.venv/bin/python reproduce.py simulation --output results/simulation

# Variance-multiplier sensitivity across all four simulation settings.
.venv/bin/python reproduce.py sensitivity --output results/sensitivity

# Betting e-processes for univariate Gaussian observations.
.venv/bin/python reproduce.py betting --output results/betting

# Galaxy Zoo dataset.
.venv/bin/python reproduce.py galaxyzoo --data data/gz2_hart16.csv.gz --output results/galaxyzoo

# Jester dataset.
.venv/bin/python reproduce.py jester --data data/jester_ratings.csv --output results/jester_bootstrap
```

Each command runs the experiment, validates its saved states, and creates its
figures. All experiments default to 200 trials per setting. Use `--trials` to
override the count. Section 6 saves second-pull diagnostics and accumulated
variance. 

## Inputs and settings

| Experiment | Settings |
|---|---|
| Simulation | K=50, 200 trials, 15,000 pulls, alpha=0.05, Gaussian and Student-t, d=1 and 5, Oracle and Adaptive |
| Sensitivity | All four model settings, 200 trials at each a=0.05, 0.1, 0.2, e-PS and fixed-budget BH |
| Betting | K=50, 200 trials, 15,000 pulls, alpha=0.05, Gaussian d=1, deterministic local betting schedule |
| Galaxy Zoo | K=10,000, 200 trials, 5,000,000 votes, five warmup votes per arm, threshold=0.8, alpha=0.05 |
| Jester | 140 jokes, 200 trials, 2,000,000 ratings, alpha=0.1, full-population bootstrap with fixed means |
| Watermark | 500 total trials (100 per pool), five pools of 1,000 streams, 200 watermarked per pool, 500 streams per trial, 40,000 reads, alpha=0.1 |


### Introduction figure

After the Section 6 simulation, run `.venv/bin/python intro.py` to generate
`output/pdf/intro/figure1.pdf`, a PNG preview and two CSV tables. Use
`--input PATH/gaussian_d5` if you saved the simulation elsewhere.


### Sensitivity analysis

The sensitivity analysis compares e-PS TPR for Oracle and Adaptive e-values.
It varies `a` over 0.05, 0.1, and 0.2, corresponding to variance multipliers of
0.5, 1, and 2. Runs share the same truth and initial random streams.

The `analysis/` directory contains two figures, `oracle_eps_tpr.pdf` and
`adaptive_eps_tpr.pdf`. Each shows all four model settings with pointwise bands
of ±1.96 Monte Carlo standard errors. The budget summary contains the TPR
estimates and standard errors. Paired comparisons against `a=0.1` include
pointwise 95% Student-t intervals. To redraw both figures from saved results, run
`Rscript --vanilla plot_sensitivity.R results/sensitivity/analysis`.

To run a small check of the full sweep and render its figures:

```sh
.venv/bin/python sensitivity.py --arms 6 --trials 2 --horizon 60 --points 3 --output results/sensitivity_smoke
Rscript --vanilla plot_sensitivity.R results/sensitivity_smoke/analysis
```

## Layout and checks

`bandit/` contains shared policies, likelihoods, summaries, and validation.
`main.py` runs simulations; `sensitivity.py` runs the variance sweep and paired
analysis. `galaxyzoo/`, `joke/`, and `watermark/` contain
the three empirical pipelines. `plot.R` supplies the shared R plotting theme.
`tests/` contains numerical, replay, inference, and isolation checks.

```sh
.venv/bin/python -B -m unittest discover -s tests -v

# Small simulation run, including all four settings and the BH baseline.
.venv/bin/python main.py --arms 6 --trials 2 --horizon 60 --points 3 --output results/smoke
```

Advanced simulation settings are available through `main.py --help`; Galaxy
Zoo settings are in `galaxyzoo/configs/galaxy_zoo_iid_main.json`. An optional
exact-binomial Galaxy Zoo BH comparison is available through
`python -m galaxyzoo.benchmark_galaxy_zoo_iid_bh RESULT_DIRECTORY`, followed by
`Rscript --vanilla galaxyzoo/plot_galaxy_zoo_iid.R RESULT_DIRECTORY --include-bh`.
