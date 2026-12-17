# Watermark detection

Code for the watermark detection experiment in Appendix E of [Sample-Efficient Multiple Testing with Adaptive Data Collection](https://arxiv.org/abs/2609.26651). The experiment compares e-PS with fixed variance multiplier 1.1, greedy sampling, and uniform sampling over 500 paired repetitions.

## Reproduce the paper results

Run from this directory with Python 3.11.

```bash
python -m pip install -r requirements.txt
python run.py replay
```

The replay runs on a CPU using the included detection inputs. It recomputes the trials, checks the numerical results against the reference tables, and writes the figure and tables to `runs/replay/results/`. For parallel execution, run `python run.py replay --pool N` for each pool from 1 to 5, followed by `python run.py report`.

To check the included files and redraw the figure directly from the reference values, run `python run.py verify`. The redrawn figure is written to `runs/replay/verified/`.

## Files

- `configs/` contains the experimental settings, model revision, seed, and prompts.
- `data/` contains the token-level pivots and valid stream lengths for one independent calibration pool and five evaluation pools. Each pool crosses 20 prompts with five temperatures, with two watermarked and eight unmarked streams per combination.
- `reference/results/` contains the [paper figure](reference/results/watermark.pdf), [curve data](reference/results/curves.csv), [TPR target budgets](reference/results/power_targets.csv), and the configuration and data hashes.
- `tests/` contains tests runnable with `python -m unittest discover -s tests`.

Each repetition uses 500 shared streams and a budget of 30,000 token reads. The dashed line in the figure marks the FDR target of 0.1. The bands show one standard error across the five evaluation-pool means.

## Regenerate the inputs

To generate a new set of streams, use a CUDA GPU. The original inputs were generated with an NVIDIA B200 and PyTorch 2.7.1 with CUDA 12.8.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python run.py generate --out runs/regenerated
python run.py replay --generated --out runs/regenerated
```

New generations can vary across computing environments. The bundled pivots support exact replay of the paper experiment.
