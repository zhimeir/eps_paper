"""Regenerate and check the Section 6 figures from the corrected 200-trial run."""
from pathlib import Path
import csv
import hashlib
import json
import math
import shlex
import shutil
import subprocess

from pypdf import PdfReader, PdfWriter


PROJECT = Path(__file__).resolve().parents[1] / "repo"
NAME = "simulation"
RESULTS = PROJECT / "results" / NAME
OUTPUT = RESULTS
SETTINGS = {
    "gaussian_d1": "Gaussian (d=1)", "gaussian_d5": "Gaussian (d=5)",
    "student_t_d1": "Student-t (d=1)", "student_t_d5": "Student-t (d=5)",
}


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RESULTS / "source_sha256.json").read_text())
    engine = ("main.py", "bandit/experiment.py", "bandit/simulation.py", "bandit/models.py",
              "bandit/fixed_horizon.py", "bandit/results.py", "bandit/validation.py")
    for name in engine:
        assert hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() == manifest[name], name
        assert hashlib.sha256((RESULTS / "source" / name).read_bytes()).hexdigest() == manifest[name], name
    assert (RESULTS / "execution.json").exists(), "Simulation run has not finished"

    source_rows, endpoints, fifth, settings_validation = {}, [], [], {}
    for setting, label in SETTINGS.items():
        directory = RESULTS / setting
        config = json.loads((directory / "config.json").read_text())
        assert (config["K"], config["trials"], config["horizon"], config["alpha"]) == (50, 200, 15000, .05)
        assert (config["variance_s"], config["variance_c"], config["variance_delta"], config["effective_variance_a"]) == (2., 1., .1, .1)
        assert "log(8*K*zeta(s)/delta)" in config["score_variance_formula"]
        settings_validation[setting] = json.loads((directory / "validation.json").read_text())
        for table, xfield in (("summary", "budget"), ("stopping_summary", "discoveries")):
            for row in read_rows(directory / f"{table}.csv"):
                key = (label, table, row["construction"], row["method"], int(row[xfield]))
                source_rows[key] = row
                if table == "summary" and int(row[xfield]) == config["horizon"]:
                    endpoints.append(dict(setting=label, **row))
                if table == "stopping_summary" and int(row[xfield]) == 5:
                    fifth.append(dict(setting=label, **row))

    directories = [str(RESULTS / name) for name in SETTINGS]
    commands = [["Rscript", "--vanilla", script, *directories, "--labels", *SETTINGS.values(),
                 "--output", str(OUTPUT / target)]
                for script, target in (("plot.R", "figures"), ("plot_comparison.R", "comparison"))]
    (OUTPUT / "plot_commands.txt").write_text("\n".join(shlex.join(command) for command in commands) + "\n")
    for command in commands:
        subprocess.run(command, cwd=PROJECT, check=True)

    rows_by_file = {}
    for path in sorted(OUTPUT.glob("*/*_plot_data.csv")):
        rows = read_rows(path)
        assert {row["setting"] for row in rows} == set(SETTINGS.values()), path
        for row in rows:
            table = "summary" if "sample_size" in path.name else "stopping_summary"
            key = (row["setting"], table, row["construction"], row["method"], int(float(row["x"])))
            source = source_rows[key]
            mean_field, se_field, cap = {
                "TPR": ("tpr", "tpr_se", 1), "FDR": ("fdr", "fdr_se", 1),
                "Sample size": ("mean_capped_pulls", "capped_pulls_se", 15000),
                "stopped FDR": ("fdr_at_capped_stop", "fdr_at_capped_stop_se", 1),
            }[row["panel"]]
            mean, se = float(source[mean_field]), float(source[se_field])
            expected = {"mean": mean, "se": se, "lower": max(0, mean-1.96*se), "upper": min(cap, mean+1.96*se)}
            for field, value in expected.items():
                assert math.isclose(float(row[field]), value, rel_tol=1e-11, abs_tol=1e-12), (path, key, field)
        rows_by_file[str(path.relative_to(OUTPUT))] = len(rows)
    assert len(rows_by_file) == 15

    index = []
    titles = {"tpr_fdr_sample_size": "TPR and FDR versus sample size",
              "stopping_times": "Capped sample size at rejection targets",
              "stopping_fdr": "FDR at capped discovery stopping times"}
    for group in ("main", "ucb", "bh"):
        constructions = ("comparison",) if group == "bh" else ("oracle", "adaptive")
        for construction in constructions:
            label = ("Oracle e-PS, Adaptive e-PS and fixed-horizon BH" if group == "bh" else
                     f"{construction.title()} e-values: " + ("e-PS versus UCB" if group == "ucb" else "e-PS, Greedy and Uniform"))
            for name, title in titles.items():
                suffix = "_ucb_comparison" if group == "ucb" else ""
                path = OUTPUT / ("comparison" if group == "bh" else "figures") / f"{construction}_{name}{suffix}.pdf"
                assert len(PdfReader(path).pages) == 1, path
                index.append({"page": len(index)+1, "group": label, "title": title,
                              "source": str(path.relative_to(PROJECT))})
    writer = PdfWriter()
    for entry in index:
        writer.append(PROJECT / entry["source"], outline_item=f"{entry['group']}: {entry['title']}")
    writer.add_metadata({"/Title": "Section 6: corrected 8K stitched constant, 200 repetitions",
                         "/Subject": "K=50, T=15000, alpha=0.05, s=2, a=0.1, c=1, delta=0.1"})
    bundle = PROJECT / "output" / "pdf" / "section6.pdf"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    writer.write(bundle)
    assert len(PdfReader(bundle).pages) == 15
    (OUTPUT / "figure_index.json").write_text(json.dumps(index, indent=2) + "\n")
    for name, rows in (("endpoint_summary", endpoints), ("fifth_rejection_summary", fifth)):
        with (OUTPUT / f"{name}.csv").open("w", newline="") as stream:
            csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(rows)
    source = OUTPUT / "figure_source"
    source.mkdir(exist_ok=True)
    for path in (PROJECT / "plot.R", PROJECT / "plot_comparison.R", Path(__file__), PROJECT.parent / "tmp" / "run_repo_section6_corrected_8k.py"):
        shutil.copy2(path, source / path.name)
    report = {"settings": settings_validation, "repetitions": 200,
              "logarithmic_constant": "8*K*zeta(s)/delta", "engine_source_hashes_verified": list(engine),
              "plot_data_files": len(rows_by_file), "plot_rows_checked": sum(rows_by_file.values()),
              "rows_by_file": rows_by_file, "all_four_settings": True,
              "ribbons": "mean +/- 1.96 * Monte Carlo SE, clipped to bounds",
              "pdf_pages": 15, "pdf_path": str(bundle.relative_to(PROJECT)),
              "pdf_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest()}
    (OUTPUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Created {bundle}; verified {report['plot_rows_checked']} plotted rows against simulation summaries.")


if __name__ == "__main__":
    main()
