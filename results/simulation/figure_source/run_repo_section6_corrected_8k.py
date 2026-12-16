"""Run the standalone repo's four Section 6 settings in parallel."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
PROJECT = Path(__file__).resolve().parents[1] / "repo"
sys.path.insert(0, str(PROJECT))

from main import parse_args
from bandit.experiment import run_setting
from bandit.results import snapshot_sources, write_json


def main():
    os.chdir(PROJECT)
    arguments = ["--diagnostics", "--output", "results/simulation"]
    args = parse_args(arguments)
    assert args.trials == 200
    args.output.mkdir(parents=True)
    write_json(args.output / "source_sha256.json", snapshot_sources(args.output))
    (args.output / "run_command.txt").write_text(
        ".venv/bin/python -u main.py " + " ".join(arguments) + "\n")
    start = time.monotonic()
    settings = list(product(args.families, args.dimensions))
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(run_setting, family, dimension, args): (family, dimension)
                for family, dimension in settings}
        for job in as_completed(jobs):
            job.result()
            family, dimension = jobs[job]
            print(f"Completed and validated repo/{family}_d{dimension}", flush=True)
    write_json(args.output / "execution.json", {
        "settings": len(settings), "workers": 4,
        "elapsed_seconds": time.monotonic() - start,
        "new_method_construction_runs": len(settings) * 9,
        "logarithmic_constant": "8*K*zeta(s)/delta",
        "reproduction": "run_command.txt invokes the same run_setting pipeline sequentially through main.py",
    })
    print(f"All standalone Section 6 simulations completed in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
