"""Reproduce the fixed-multiplier watermark experiment."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np

from bandit import calibrate, load_pool, replay
from report import plot, summarize
from settings import ROOT, settings

REFERENCE = ROOT / "reference" / "results"
TABLES = ("curves.csv", "power_targets.csv")


def check_files():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch in {name}")


def compare_tables(results):
    for name in TABLES:
        with (REFERENCE / name).open() as original, (results / name).open() as rebuilt:
            for row, (a, b) in enumerate(zip(csv.reader(original), csv.reader(rebuilt), strict=True), 1):
                for x, y in zip(a, b, strict=True):
                    if x != y and not np.isclose(float(x), float(y), atol=1e-12, rtol=0):
                        raise ValueError(f"{name} row {row}: {x} vs {y}")
        print(f"Matched {name}")


def compare_manifest(cfg, holdout, pools, proxy):
    ref = json.loads((REFERENCE / "manifest.json").read_text())
    if ref["config"] != cfg or ref["holdout_sha256"] != holdout or ref["pool_sha256"] != pools:
        raise ValueError("Configuration or input pools differ from the paper run.")
    np.testing.assert_allclose(ref["variance_by_cell"], proxy, atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["verify", "replay", "report", "generate"])
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "replay")
    parser.add_argument("--pool", type=int, help="One generation or replay pool")
    parser.add_argument("--generated", action="store_true", help="Use newly generated data in OUT/data")
    args = parser.parse_args()
    cfg = settings("paper")
    out = args.out.resolve()
    if out == ROOT or any(out.is_relative_to(ROOT / name) for name in ("reference", "data")):
        parser.error("Choose a separate run directory.")
    pools = list(range(1, cfg["pools"] + 1))
    if args.stage == "generate":
        pools.insert(0, 0)
    if args.pool is not None:
        if args.stage not in ("generate", "replay") or args.pool not in pools:
            parser.error("Use --pool 0 through 5 for generate or 1 through 5 for replay.")
        pools = [args.pool]
    if args.stage == "verify":
        check_files()
        proxy, holdout = calibrate(cfg, ROOT / "data")
        digests = {str(pool): load_pool(cfg, ROOT / "data", pool)[2] for pool in pools}
        compare_manifest(cfg, holdout, digests, proxy)
        destination = out / "verified"
        destination.mkdir(parents=True, exist_ok=True)
        for name in (*TABLES, "manifest.json"):
            shutil.copyfile(REFERENCE / name, destination / name)
        print("Verified package files, six pools and calibration variances.")
        plot(destination)
        return
    if args.stage == "generate":
        from generate import generate
        generate(cfg, out / "data", pools, "cuda", False, False)
        return
    data = out / "data" if args.generated else ROOT / "data"
    if args.stage == "replay":
        replay(cfg, data, out, pools, range(cfg["repetitions"]))
        if args.pool is not None:
            return
    results = summarize(cfg, out)
    if not args.generated:
        manifest = json.loads((results / "manifest.json").read_text())
        compare_manifest(manifest["config"], manifest["holdout_sha256"],
                         manifest["pool_sha256"], manifest["variance_by_cell"])
        compare_tables(results)
    plot(results)


if __name__ == "__main__":
    main()
