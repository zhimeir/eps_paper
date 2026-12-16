"""Run bandit-testing experiments with a fixed-horizon p-value + BH baseline."""
import argparse
from itertools import product
from pathlib import Path

from bandit.experiment import run_setting
from bandit.results import snapshot_sources, write_json
from bandit.simulation import CONSTRUCTIONS, INITIAL_PULLS, STITCHED_A, variance_parameters


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Without variance options, use stitched loglog with s=2, a=0.1, c=1 and delta=0.1.",
    )
    parser.add_argument("--families", nargs="+", choices=["gaussian", "student_t"], default=["gaussian", "student_t"])
    parser.add_argument("--dimensions", nargs="+", type=int, choices=[1, 5], default=[1, 5])
    parser.add_argument("--methods", nargs="+", choices=["e-PS", "Greedy", "Uniform", "UCB"], default=["e-PS", "Greedy", "Uniform", "UCB"],
                        help="E-value sampling methods; the fixed-horizon BH baseline is always included")
    parser.add_argument("--constructions", nargs="+", choices=CONSTRUCTIONS, default=["Oracle", "Adaptive"],
                        help="Betting is available only with --families gaussian --dimensions 1")
    parser.add_argument("--arms", type=int, default=50)
    parser.add_argument("--trials", type=int, help="Trials per setting (500 for Section 6, 200 for Betting alone)")
    parser.add_argument("--horizon", type=int, default=15000)
    parser.add_argument("--points", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--truth-seed", type=int, default=0)
    parser.add_argument("--nonnull-probability", type=float, default=.1)
    truth = parser.add_mutually_exclusive_group()
    truth.add_argument("--resample-truth", action="store_true")
    truth.add_argument("--nonnull-arms", nargs="+", type=int)
    parser.add_argument("--variance-s", type=float, default=2., help="Stitching exponent, greater than 1")
    parser.add_argument("--variance-c", type=float, default=1., help="Minimum intrinsic time")
    parser.add_argument("--variance-delta", type=float, default=.1, help="Exploration error parameter")
    parser.add_argument("--variance-a", type=float, default=.1, help="Effective score variance coefficient")
    parser.add_argument("--diagnostics", action=argparse.BooleanOptionalAction,
                        help="Save second-pull evidence and accumulated variance (enabled for Section 6)")
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)

    for name in ("families", "dimensions", "methods", "constructions"):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            parser.error(f"Duplicate {name}")
    if "Betting" in args.constructions and (args.families != ["gaussian"] or args.dimensions != [1]):
        parser.error("Betting requires --families gaussian --dimensions 1")
    betting_only = args.constructions == ["Betting"]
    if args.trials is None:
        args.trials = 200 if betting_only else 500
    if args.diagnostics is None:
        args.diagnostics = not betting_only
    if args.arms < 2 or args.trials < 2 or args.points < 2:
        parser.error("Require arms, trials and points >= 2")
    minimum_horizon = args.arms * max(INITIAL_PULLS[c] for c in args.constructions)
    if args.horizon < minimum_horizon:
        parser.error(f"Horizon must cover initialization: at least {minimum_horizon} pulls")
    if not 0 < args.alpha < 1 or not 0 <= args.nonnull_probability <= 1:
        parser.error("Invalid alpha or nonnull probability")
    if args.seed < 0 or args.truth_seed < 0:
        parser.error("Seeds must be nonnegative")
    args.variance_multiplier = args.variance_a / STITCHED_A
    try:
        args.variance_c, args.variance_delta, args.variance_multiplier, args.variance_s = variance_parameters(
            args.variance_c, args.variance_delta, args.variance_multiplier, args.variance_s)
    except ValueError as error:
        parser.error(str(error))
    if args.nonnull_arms is not None and any(i < 1 or i > args.arms for i in args.nonnull_arms):
        parser.error("Non-null indices must lie in 1..arms")
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    return args


def run_experiment(args):
    args.output.mkdir(parents=True)
    for family, dimension in product(args.families, args.dimensions):
        run_setting(family, dimension, args)
    write_json(args.output / "source_sha256.json", snapshot_sources(args.output))


def main():
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
