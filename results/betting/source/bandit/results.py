"""Shared result summaries and reproducibility files, independent of plotting."""

import csv
import hashlib
import json
from itertools import product
from pathlib import Path
import shutil

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def write_csv(path, records):
    """Write a nonempty sequence of records with stable column order."""
    if not records:
        raise ValueError("Cannot write a summary with no records")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def budget_records(result, budgets, construction, method):
    """Trial means and Monte Carlo standard errors at saved checkpoints."""
    trials = len(result["tpp"])
    records = []
    for j, budget in enumerate(budgets):
        records.append({
            "construction": construction,
            "method": method,
            "budget": int(budget),
            "log_budget": float(np.log(budget)),
            "tpr": float(result["tpp"][:, j].mean()),
            "tpr_se": float(result["tpp"][:, j].std(ddof=1) / np.sqrt(trials)),
            "fdr": float(result["fdp"][:, j].mean()),
            "fdr_se": float(result["fdp"][:, j].std(ddof=1) / np.sqrt(trials)),
        })
    return records


def stopping_records(config, data):
    """Keep capped estimands separate from means conditional on reaching a target."""
    records = []
    methods = list(product(config["constructions"], config["methods"])) + [("Fixed", "BH")]
    for construction, method in methods:
        prefix = f"{construction}_{method}_"
        hit, hit_fdp = data[prefix + "hit_time"], data[prefix + "hit_fdp"]
        capped, capped_fdp = data[prefix + "capped_time"], data[prefix + "capped_fdp"]
        reached = np.isfinite(hit)
        trials = len(hit)
        nonnull_count = np.maximum(np.count_nonzero(data["theta"], axis=-1), 1)
        final_tpp = data[prefix + "tpp"][:, -1]
        for j in range(config["K"]):
            selected = reached[:, j]
            # A first crossing records every target up to the current rejection
            # count, so this also accounts for jumps across multiple targets.
            discoveries_at_hit = (hit <= hit[:, j, None]).sum(axis=1)
            hit_tpp = np.rint(discoveries_at_hit * (1 - hit_fdp[:, j])) / nonnull_count
            capped_tpp = np.where(selected, hit_tpp, final_tpp)
            records.append({
                "construction": construction,
                "method": method,
                "discoveries": j + 1,
                "reached_trials": int(selected.sum()),
                "trials": trials,
                "reach_probability": float(selected.mean()),
                "mean_capped_pulls": float(capped[:, j].mean()),
                "capped_pulls_se": float(capped[:, j].std(ddof=1) / np.sqrt(trials)),
                "fdr_at_capped_stop": float(capped_fdp[:, j].mean()),
                "fdr_at_capped_stop_se": float(capped_fdp[:, j].std(ddof=1) / np.sqrt(trials)),
                "tpr_at_capped_stop": float(capped_tpp.mean()),
                "tpr_at_capped_stop_se": float(capped_tpp.std(ddof=1) / np.sqrt(trials)),
                "mean_pulls_given_reached": float(hit[selected, j].mean()) if selected.any() else np.nan,
                "fdr_given_reached": float(hit_fdp[selected, j].mean()) if selected.any() else np.nan,
            })
    return records


def atomic_npz(path, **arrays):
    """Write compressed array results through an atomic commit marker."""
    path = Path(path)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def snapshot_sources(directory):
    """Archive only this reproduction's source, configs, and requirements."""
    destination = Path(directory) / "source"
    files = [p for p in PROJECT_ROOT.iterdir()
             if p.is_file() and (p.suffix in (".py", ".R", ".txt", ".md")
                                or p.name == ".python-version")]
    for package in ("bandit", "galaxyzoo", "joke", "watermark"):
        files.extend(p for p in (PROJECT_ROOT / package).iterdir()
                     if p.is_file() and p.suffix in (".py", ".R", ".json", ".txt"))
        files.extend((PROJECT_ROOT / package / "configs").glob("*.json"))
    hashes = {}
    for path in sorted(files):
        relative = path.relative_to(PROJECT_ROOT)
        copy = destination / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copy)
        hashes[str(relative)] = hashlib.sha256(copy.read_bytes()).hexdigest()
    return hashes
