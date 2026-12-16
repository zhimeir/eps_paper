# Bandit multiple testing reproduction

Standalone code for Gaussian and noncentral Student-t simulations, Galaxy Zoo
IID votes, Jester ratings, and OPT watermark detection. The code includes e-PS,
Greedy, Uniform, UCB, e-BH, fixed-budget BH comparisons, and R figures.

## Install

Use Python 3.12 (verified with 3.12.16) and R 4.6.0. Python dependencies are pinned.
The setup command checks the interpreter, creates an isolated environment,
updates pip, and installs the exact versions:

```sh
python3.12 setup_env.py
```

If `python3.12` is not on your PATH, invoke `setup_env.py` with the full path
to a Python 3.12 interpreter. System `python3` on macOS may be Python 3.9;
upgrading pip does not make that interpreter compatible. Setup refuses an
existing environment created with another Python version. Move that environment
aside and rerun setup with Python 3.12.

The plotting packages are ggplot2 4.0.3, jsonlite 2.0.0, ragg 1.5.2,
showtext 0.9.8, sysfonts 0.8.9, and systemfonts 1.3.2. Install these versions
and Times New Roman Regular, then check:

```sh
Rscript --vanilla check_environment.R
```

All commands below run from this directory. Input paths are explicit. Missing
data, packages, model snapshots, fonts, or requested devices cause an error.
There are no alternate data sources, substitute models, device switching,
legacy result readers, or alternative exploration rules.

## Reproduce

The Galaxy Zoo and Jester input files are external. Place the downloaded files
in `data/` with the filenames below, or pass their actual locations to `--data`.

```sh
# Four model settings; Oracle and Adaptive e-processes, UCB, and BH.
.venv/bin/python reproduce.py simulation --output results/simulation

# Section 6 with the paper's 500 repetitions and corrected logarithmic constant.
.venv/bin/python reproduce.py simulation --trials 500 --output results/simulation_8k_500

# Variance-multiplier sensitivity across all four simulation settings.
.venv/bin/python reproduce.py sensitivity --output results/sensitivity

# Betting e-processes for univariate Gaussian observations.
.venv/bin/python reproduce.py betting --output results/betting

# Galaxy Zoo: supply the Hart release raw-count catalog.
.venv/bin/python reproduce.py galaxyzoo --data data/gz2_hart16.csv.gz --output results/galaxyzoo

# Jester: supply the original userId,jokeId,rating CSV.
.venv/bin/python reproduce.py jester --data data/jester_ratings.csv --output results/jester

# Semi-synthetic Jester experiment using all ratings as the population.
.venv/bin/python reproduce.py jester --bootstrap --data data/jester_ratings.csv --output results/jester_bootstrap
```

Each command runs the experiment, validates its saved states, and creates its
figures. The default is 200 trials; the Section 6 command above explicitly uses
500. `--trials` sets the total trial count consistently for every experiment.
Watermark trials are balanced across the five pools: 40 per
pool, 200 in total. Simulation output must be a fresh directory. Galaxy Zoo,
Jester, and watermark runs resume only when configuration, inputs, and source
fingerprints match. Results and source snapshots are generated at run time.

For watermark generation, install the additional requirements and download the
pinned OPT-1.3B model. Choose the generation device explicitly:

```sh
.venv/bin/python -m pip install -r watermark/requirements.txt
.venv/bin/python -m watermark.download_model
.venv/bin/python -m watermark.generate --device cuda --output data/watermark
.venv/bin/python reproduce.py watermark --data data/watermark --output results/watermark
```

Generation also accepts explicit `--device mps` or `--device cpu`. The default
model revision is `3f5c25d0bc631cb57ac65913f76e22c2dfb61d62`; the 20 generation
prompts are in `watermark/prompts.json`. Models, raw data, and generated pools
are external inputs and are excluded from the repository.

## Inputs and settings

| Experiment | Settings |
|---|---|
| Simulation | K=50, 200 trials, 15,000 pulls, alpha=0.05; Gaussian/Student-t, d=1/5; Oracle/Adaptive |
| Sensitivity | Same simulation settings; 200 trials at each a=0.05, 0.1, 0.2 |
| Betting | 200 trials, Gaussian d=1, deterministic local betting schedule; other simulation defaults apply |
| Galaxy Zoo | K=10,000, 200 trials, 5,000,000 votes, five warmup votes per arm, threshold=0.8, alpha=0.05 |
| Jester | 140 jokes, 200 trials, 2,000,000 ratings, alpha=0.1; independent per-joke half splits |
| Jester bootstrap | 140 jokes, 200 trials, 2,000,000 ratings, alpha=0.1, fixed population means |
| Watermark | 200 total trials (40 per pool); five pools of 1,000 streams, 200 watermarked per pool; 500 streams per trial, 40,000 reads, alpha=0.1 |

These settings reproduce the current working implementation. In particular,
all e-PS and UCB policies use the stitched exploration rule with s=2, a=0.1,
delta=0.1, and c=1 (c=0.25 for Galaxy Zoo):

```text
W = max(V, c)
score_variance = a * W / n^2 * [log(8*K*zeta(s)/delta) + s*log(1+log2(W/c))]
```

The factor 8 matches the paper's one-sided error allocation of `delta/(8*K)`.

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

K includes rejected arms; n is the arm's local observation count. Evidence of
rejected hypotheses is frozen and retained in the e-BH family. Adaptive
likelihoods use past observations only. Student-t vectors share one chi-square
scale, and the pooled mean estimator divides by 1.1894160774. Its exploration
variance is a numerical proxy. BH stopping curves monitor ordinary fixed-budget
tests and carry no anytime FDR guarantee.

Galaxy Zoo uses the Task-01 raw count columns for smooth, features/disk, and
star/artifact, with `dr7objid`. It retains unique, valid galaxies with at least
30 original votes, selects a uniform subset, and simulates Bernoulli votes with
replacement at the observed features/disk fraction. The policies receive only
simulated observations. Star/artifact counts as failure. Allocation is batched
in phases of up to 2,048 votes with 32 Monte Carlo e-PS draws; e-BH runs at phase
boundaries after warmup. Obtain the catalog from the [Galaxy Zoo data release](https://data.galaxyzoo.org/).

Galaxy Zoo reports TPR and FDR in `metrics.csv` and a two-panel figure,
`tpr_fdr_sample_size.pdf`, with a PNG preview. To redraw it from saved results,
run `Rscript --vanilla galaxyzoo/plot_galaxy_zoo_iid.R results/galaxyzoo`.

Jester expects `userId,jokeId,rating`, all 140 observed joke IDs, and ratings in
[-10,10]. Use the CSV from the [Jester dataset](https://www.kaggle.com/datasets/vikashrajluhaniwal/jester-17m-jokes-ratings-dataset).
By default each repetition shuffles each joke independently, uses floor(N/2) ratings for
the negative-mean label, and samples the other half with replacement.

With `--bootstrap`, each joke's complete set of observed ratings is its empirical
population. A joke is nonnull if its full mean is strictly negative. These labels
stay fixed across trials and are used only for evaluation. Each pull samples one
rating uniformly with replacement from the selected joke, preserving the
frequency of duplicate ratings. Each trial has fresh independent streams per
joke. Within a trial all three policies see the same nth draw for a given joke,
regardless of when they select it. This resamples ratings within jokes and does
not preserve correlations across jokes rated by the same user.

`population.csv` records the counts, means, and labels. `summary.csv` and
`jester.pdf` report TPR and FDR across budgets. `paired_tpr_gains.csv` compares
e-PS with Greedy and Uniform within trials. To redraw the curves, run
`Rscript --vanilla joke/plot_jester.R results/jester_bootstrap`.

Watermark generation uses fresh per-token Gumbel-max selected-coordinate
randomness. Each prompt contributes ten watermarked and forty null streams
at each pool's temperature. The first 50 tokens form a disjoint variance
calibration prefix; evaluation never recycles tokens. Prompts, holdout size,
generation composition, and read checkpoints are explicit implementation
choices. This reproduces the protocol with newly generated streams.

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
