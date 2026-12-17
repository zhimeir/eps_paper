"""Reconstruct complete curves from first rejection times and draw the paired panels."""
import csv
import json
from pathlib import Path

import numpy as np

from bandit import read_trial, subset
from settings import METHODS, atomic_file, pool_size, write_json


def csv_table(path, rows):
    with atomic_file(path, "w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(times, truth, grid):
    """Right-continuous TPP and FDP at integer token budgets."""
    true_times = np.sort(times[(times > 0) & truth])
    false_times = np.sort(times[(times > 0) & ~truth])
    tp = np.searchsorted(true_times, grid, side="right")
    fp = np.searchsorted(false_times, grid, side="right")
    return tp / max(1, truth.sum()), fp / np.maximum(tp + fp, 1)


def mean_and_se(values):
    # The Monte Carlo units here are independent evaluation pools, conditional
    # on the common held-out calibration data. Trials within a pool reuse texts.
    return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(values))


def figure_budgets(cfg):
    start = cfg["warmup"] * cfg["arms"]
    return np.unique(np.rint(np.geomspace(start, cfg["budget"], 11)).astype(int))


def validate_trial(cfg, trial, pool, rep):
    ids = trial["ids"]
    times, counts, lengths = trial["rejected_at"], trial["counts"], trial["lengths"]
    if not np.array_equal(ids, subset(cfg, pool, rep, pool_size(cfg))):
        raise ValueError(f"Subset mismatch in pool {pool}, repetition {rep}")
    if times.shape != (len(METHODS), cfg["arms"]) or counts.shape != times.shape:
        raise ValueError("Unexpected trial shape.")
    reads = counts.sum(axis=1)
    first = cfg["warmup"] * cfg["arms"]
    if (np.any(counts > lengths) or np.any(counts < cfg["warmup"])
            or np.any(reads > cfg["budget"]) or np.any(times > reads[:, None])
            or np.any((times != 0) & (times < first))
            or np.any((reads[:, None] < cfg["budget"]) & (times == 0) & (counts < lengths))):
        raise ValueError(f"Invalid reads or rejection time in pool {pool}, repetition {rep}")


def summarize(cfg, run):
    run = Path(run)
    budget = cfg["budget"]
    grid = np.arange(1, budget + 1)
    width = cfg["watermarked"] + cfg["unmarked"]
    shape = (cfg["pools"], len(METHODS), budget)
    tpr, fdr = np.zeros(shape), np.zeros(shape)
    hashes = {}
    holdout_hash = None
    for pool in range(1, cfg["pools"] + 1):
        for rep in range(cfg["repetitions"]):
            trial = read_trial(cfg, run, pool, rep)
            validate_trial(cfg, trial, pool, rep)
            holdout = trial["holdout_hash"].item()
            digest = trial["pool_hash"].item()
            if holdout_hash is None:
                holdout_hash = holdout
                proxy = trial["cell_proxy"]
            if (holdout != holdout_hash or digest != hashes.setdefault(pool, digest)
                    or not np.array_equal(proxy, trial["cell_proxy"])):
                raise ValueError("Mixed evaluation inputs or holdout calibration.")
            truth = trial["ids"] % width < cfg["watermarked"]
            for j, times in enumerate(trial["rejected_at"]):
                tp, fd = metrics(times, truth, grid)
                tpr[pool - 1, j] += tp / cfg["repetitions"]
                fdr[pool - 1, j] += fd / cfg["repetitions"]
    if len(set(hashes.values()) | {holdout_hash}) != cfg["pools"] + 1:
        raise ValueError("Repeated holdout or evaluation data.")
    out = run / "results"
    write_json(out / "manifest.json", dict(config=cfg, holdout_sha256=holdout_hash,
               pool_sha256=hashes, variance_by_cell=proxy.tolist(), methods=METHODS,
               numpy=np.__version__))
    # Plot a fixed logarithmic grid. Power targets use every read.
    marks = figure_budgets(cfg)
    display = np.unique(np.r_[marks, cfg["checkpoints"]])
    avg_tp, se_tp = mean_and_se(tpr)
    avg_fd, se_fd = mean_and_se(fdr)
    rows, hits = [], []
    for j, method in enumerate(METHODS):
        for t in display:
            i = t - 1
            rows.append(dict(method=method, budget=t, plotted=int(t in marks),
                             TPR=avg_tp[j, i], FDR=avg_fd[j, i],
                             TPR_pool_se=se_tp[j, i], FDR_pool_se=se_fd[j, i]))
        for target in cfg["power_targets"]:
            found = np.flatnonzero(avg_tp[j] >= target - 1e-12)
            hits.append(dict(method=method, target_TPR=target, reached=int(bool(found.size)),
                             first_budget=int(found[0] + 1) if found.size else ""))
    csv_table(out / "curves.csv", rows)
    csv_table(out / "power_targets.csv", hits)
    print(f"Summarized {cfg['pools']} pools × {cfg['repetitions']} paired trials in {out}")
    return out


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator, FormatStrFormatter
    out = Path(out)
    cfg = json.loads((out / "manifest.json").read_text())["config"]
    with (out / "curves.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    colors = {"e-PS": "#1C84C6", "Greedy": "#77AD78", "Uniform": "#ED5565"}
    style = {"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
             "font.size": 10, "pdf.fonttype": 42, "axes.linewidth": 0.65,
             "axes.edgecolor": "#333333", "xtick.color": "#4D4D4D", "ytick.color": "#4D4D4D"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(6.05, 2.82))
        fig.subplots_adjust(left=0.080, right=0.99, top=0.755, bottom=0.178, wspace=0.275)
        for ax, metric in zip(axes, ("TPR", "FDR")):
            ax.set_axisbelow(True)
            ax.grid(color="#EBEBEB", linewidth=0.85)
            ax.grid(visible=True, which="minor", color="#EBEBEB", linewidth=0.40)
            ax.tick_params(width=0.5, length=2.3, pad=2, labelsize=9)
            ax.tick_params(which="minor", length=0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.add_patch(plt.Rectangle((0, 1), 1, 0.135, transform=ax.transAxes,
                                       facecolor="#D9D9D9", edgecolor="#333333",
                                       linewidth=0.65, clip_on=False))
            ax.text(0.5, 1.066, metric, transform=ax.transAxes, ha="center", va="center", fontsize=11)
            for method in METHODS:
                series = [r for r in rows if r["method"] == method and int(r["plotted"])]
                x = np.log([int(r["budget"]) for r in series])
                y = np.array([float(r[metric]) for r in series])
                se = np.array([float(r[f"{metric}_pool_se"]) for r in series])
                ax.fill_between(x, np.maximum(0, y - se), np.minimum(1, y + se),
                                color=colors[method], alpha=0.13, linewidth=0, zorder=2)
                ax.plot(x, y, color=colors[method], lw=0.78, marker="o", markersize=3.2,
                        markeredgewidth=0, label=method)
            xmin = np.log(cfg["arms"] * cfg["warmup"])
            xmax = np.log(cfg["budget"])
            pad = (xmax - xmin) * 0.04
            ax.set_xlim(xmin - pad, xmax + pad)
        axes[0].set(ylim=(-0.045, 1.045), yticks=np.linspace(0, 1, 5))
        axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        high = max(1.25 * cfg["alpha"],
                   max(min(1, float(row["FDR"]) + float(row["FDR_pool_se"])) for row in rows))
        axes[1].set_ylim(-high * 0.045, high * 1.025)
        axes[1].yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        axes[1].axhline(cfg["alpha"], color="#333333", lw=0.65, ls=(0, (4, 3)))
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
                   bbox_to_anchor=(0.5, 0.985), frameon=False, handlelength=1.05,
                   handletextpad=0.42, columnspacing=0.8, fontsize=11)
        fig.supxlabel("log(T)", y=0.025, fontsize=11)
        for fmt in ("pdf", "png"):
            with atomic_file(out / f"watermark.{fmt}") as stream:
                fig.savefig(stream, format=fmt, dpi=320, facecolor="white")
        plt.close(fig)
    print(f"Figure written to {out}/watermark.pdf and .png")
