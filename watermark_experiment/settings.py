"""Shared configuration, deterministic RNG namespaces and atomic checkpoints."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ("e-PS", "Greedy", "Uniform")


def settings(profile):
    folder = ROOT / "configs"
    cfg = json.loads((folder / f"{profile}.json").read_text())
    prompts = (folder / "prompts.txt").read_text().splitlines()
    cfg["prompts"] = prompts[:cfg["prompt_count"]]
    if cfg["profile"] != profile or len(set(cfg["prompts"])) != cfg["prompt_count"]:
        raise ValueError("Check the profile name and distinct prompt count.")
    if not (0 < cfg["lambda"] < 1 and 0 < cfg["alpha"] < 1):
        raise ValueError("lambda and alpha must be in (0, 1).")
    if not (1 <= cfg["warmup"] <= cfg["min_tokens"] <= cfg["max_tokens"]):
        raise ValueError("Inconsistent warm-up and generation lengths.")
    if not (1 <= cfg["arms"] <= pool_size(cfg)) or cfg["budget"] < cfg["arms"] * cfg["warmup"]:
        raise ValueError("Invalid number of arms or budget.")
    return cfg


def pool_size(cfg):
    return len(cfg["prompts"]) * len(cfg["temperatures"]) * (cfg["watermarked"] + cfg["unmarked"])


def seed(cfg, *keys):
    # Integer keys are stable across Python processes and array-job order.
    seq = np.random.SeedSequence([cfg["seed"], *keys])
    return int(seq.generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)


def fingerprint(cfg):
    spec = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return sha256(spec.encode()).hexdigest()


@contextmanager
def atomic_file(path, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"encoding": "utf-8", "newline": ""} if "b" not in mode else {}
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, **options) as out:
        temp = Path(out.name)
        try:
            yield out
            out.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save_npz(path, **arrays):
    with atomic_file(path) as out:
        np.savez_compressed(out, **arrays)


def write_json(path, obj):
    with atomic_file(path, "w") as out:
        json.dump(obj, out, indent=2, sort_keys=True)
        out.write("\n")


def cell_path(data, pool, cell):
    return data / f"pool_{pool:02d}" / f"cell_{cell:03d}.npz"


def read_cell(cfg, path, pool, cell):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run generate for pool {pool}.")
    with np.load(path, allow_pickle=False) as archive:
        if (archive["fingerprint"].item() != fingerprint(cfg)
                or archive["pool"].item() != pool or archive["cell"].item() != cell):
            raise ValueError(f"Configuration or index mismatch at {path}. Use a fresh output directory.")
        y, length = archive["pivots"], archive["length"]
        batch = cfg["watermarked"] + cfg["unmarked"]
        if y.shape != (batch, cfg["max_tokens"]) or length.shape != (batch,):
            raise ValueError(f"Invalid pivot shape in {path}.")
        if np.any((length < cfg["min_tokens"]) | (length > cfg["max_tokens"])):
            raise ValueError(f"Invalid generation lengths in {path}.")
        mask = np.arange(y.shape[1]) < length[:, None]
        if not np.all((y[mask] >= 0) & (y[mask] < 1)) or np.any(y[~mask] != 0):
            raise ValueError(f"Invalid pivot or padding in {path}.")
        return y, length
