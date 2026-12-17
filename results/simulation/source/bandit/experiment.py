"""One experiment pipeline for every supported model and policy configuration."""
from itertools import product
import time

import numpy as np
import scipy

from .fixed_horizon import simulate_fixed_horizon
from .models import LikelihoodModel
from .results import budget_records, stopping_records, write_csv, write_json
from .simulation import INITIAL_PULLS, STITCHED_A, mean_grid, simulate
from .validation import validate_saved_trial_arrays


METHODS = ("e-PS", "Greedy", "Uniform", "UCB")


def random_streams(seed, family, dimension):
    """Stable streams for the e-value methods and the fixed-horizon BH baseline."""
    keys = (list(product(("Oracle", "Adaptive"), METHODS)) + [("Fixed", "BH")]
            + list(product(("Betting",), METHODS)))
    entropy = [seed, {"gaussian": 1, "student_t": 2}[family], dimension]
    return dict(zip(keys, np.random.SeedSequence(entropy).spawn(len(keys))))


def run_setting(family, dimension, args):
    directory = args.output / f"{family}_d{dimension}"
    directory.mkdir()
    label = f"{'Gaussian' if family == 'gaussian' else 'Student-t'} (d={dimension})"
    alternative = mean_grid(args.arms)
    if args.nonnull_arms is None:
        shape = (args.trials, args.arms) if args.resample_truth else args.arms
        nonnull = np.random.default_rng(args.truth_seed).binomial(1, args.nonnull_probability, shape).astype(bool)
    else:
        nonnull = np.isin(np.arange(1, args.arms + 1), args.nonnull_arms)
    theta = alternative * nonnull
    budgets = np.unique(np.rint(np.geomspace(args.arms, args.horizon, args.points)).astype(int))
    model = LikelihoodModel(family, dimension)
    moments = model.moments(alternative)
    finer = model.moments(alternative, 256)
    error = max(float(np.max(abs(moments[name] - finer[name]))) for name in moments)
    if error > 1e-10 or np.max(abs(moments["null_e_expectation"] - 1)) > 1e-10:
        raise ArithmeticError("Oracle moment quadrature failed its accuracy check")
    variance = np.maximum(moments["variance_null"], moments["variance_alternative"])
    streams = random_streams(args.seed, family, dimension)
    config = {**vars(args), "output": str(directory), "family": family, "dimension": dimension,
              "K": args.arms, "theta": theta.tolist(), "specified_alternative": alternative.tolist(),
              "budgets": budgets.tolist(), "stopping_times": True,
              "alternative_grid": "linspace(0.02, 1.00, K)", "score_scale": "mean",
              "variance_kappa": 0.,
              "variance_calibration": "Gaussian sub-Gaussian proxy" if family == "gaussian" else "empirical Student-t variance proxy",
              "initial_pulls": {c: INITIAL_PULLS[c] for c in args.constructions},
              "first_ebh_pull": {c: args.arms * INITIAL_PULLS[c] for c in args.constructions},
              "oracle_log_variance": variance.tolist(), "quadrature_error": error,
              "adaptive_estimator": "pooled_past_mean/mean_scale", "mean_scale": float(model.mean_scale),
              "variance_proxy": "max(null,fitted-alternative) log-LR variance",
              "fixed_horizon_baseline": {
                  "method": "BH", "construction": "Fixed", "sampling": "round_robin",
                  "test": "z" if family == "gaussian" else "t",
                  "alternative": "greater", "projection": "sum(X)/sqrt(d)",
                  "calibration": "exact" if family == "gaussian" else "approximate",
                  "stopping_monitor": "every_pull", "anytime_fdr_control": False,
                  "random_stream": streams["Fixed", "BH"].state},
              "numpy_version": np.__version__, "scipy_version": scipy.__version__,
              "random_streams": {f"{c}_{m}": streams[c, m].state for c in args.constructions for m in args.methods}}
    config.update(
        sampling_variance="stitched_loglog_max",
        variance_reference_a=STITCHED_A,
        effective_variance_a=STITCHED_A * args.variance_multiplier,
        score_variance_formula=("variance_a * W/n^2 * "
            "(log(8*K*zeta(s)/delta) + s*log(1+log2(W/c))); W=max(V,c)"),
        score_variance_calibration=("polynomial stitched bound, kappa=0" if args.variance_multiplier == 1.
            else "scaled stitched variance, kappa=0; multiplier is an empirical tuning parameter"),
    )
    if "Betting" in args.constructions:
        config["betting"] = {
            "schedule": "lambda_i = sqrt(2*log(2/alpha)/(i*log(i+1)))",
            "pull_index": "upcoming local arm pull, starting at 1",
            "log_increment": "lambda_i*X - lambda_i^2/2",
            "variance_proxy": "V_n = sum_{i=1}^n lambda_i^2",
            "null": "theta <= 0", "alternative": "theta > 0",
            "source": "Joke rating mean testing, positive sign for Gaussian mean testing"}
    write_json(directory / "config.json", config)
    write_csv(directory / "oracle_variance.csv", [dict(arm=i + 1, alternative=float(a),
              **{name: float(values[i]) for name, values in moments.items()}, selected_variance=float(variance[i]))
              for i, a in enumerate(alternative)])
    arrays, records = {"theta": theta, "budgets": budgets}, []
    for construction, method in product(args.constructions, args.methods):
        start = time.monotonic()
        result = simulate(theta, budgets, args.trials, args.alpha, method, construction, streams[construction, method],
                          variance_c=args.variance_c,
                          variance_delta=args.variance_delta, variance_multiplier=args.variance_multiplier,
                          variance_s=args.variance_s,
                          diagnostics=args.diagnostics,
                          stopping_times=True, model=model)
        arrays.update({f"{construction}_{method}_{name}": values for name, values in result.items()})
        records.extend(budget_records(result, budgets, construction, method))
        print(f"{label}, {construction}, {method}: TPR={records[-1]['tpr']:.4f}, "
              f"FDR={records[-1]['fdr']:.4f} ({time.monotonic() - start:.1f}s)", flush=True)
    start = time.monotonic()
    result = simulate_fixed_horizon(theta, budgets, args.trials, args.alpha,
                                    streams["Fixed", "BH"], model)
    arrays.update({f"Fixed_BH_{name}": values for name, values in result.items()})
    records.extend(budget_records(result, budgets, "Fixed", "BH"))
    print(f"{label}, fixed-horizon BH: TPR={records[-1]['tpr']:.4f}, "
          f"FDR={records[-1]['fdr']:.4f} ({time.monotonic() - start:.1f}s)", flush=True)
    findings = validate_saved_trial_arrays(arrays, config)
    np.savez_compressed(directory / "trials.npz", **arrays)
    write_csv(directory / "summary.csv", records)
    write_csv(directory / "stopping_summary.csv", stopping_records(config, arrays))
    write_json(directory / "validation.json", findings)
