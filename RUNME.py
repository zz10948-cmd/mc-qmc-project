#!/usr/bin/env python3
"""Run tests and regenerate the report's numerical results and vector figures."""

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FIGURES = {
    "points": "Figure1_point_sets",
    "smooth": "Figure2_smooth_rmse",
    "deterministic": "Figure3_deterministic_errors",
    "step": "Figure4_step_rmse",
    "shift": "Figure5_shifted_boundary",
    "timing": "Figure6_error_vs_time",
}


def run_stage(name, command, env, cwd=ROOT):
    log_path = ROOT / "logs" / f"runme-{name}.log"
    print(f"Running {name}; log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    if result.returncode:
        print(f"{name} failed. See {log_path}", file=sys.stderr)
        raise SystemExit(result.returncode)


def label_report_outputs():
    """Add report-numbered copies without changing the original output paths."""
    for original, numbered in FIGURES.items():
        for extension in ("pdf", "svg"):
            shutil.copyfile(
                ROOT / "figures" / f"{original}.{extension}",
                ROOT / "figures" / f"{numbered}.{extension}",
            )

    with (ROOT / "data" / "effective_dimensions.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = sorted(reader, key=lambda row: (row["function"], int(row["d"])))
    with (ROOT / "report" / "Table1_effective_dimensions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        r"\begin{tabular}{ccrrr}",
        r"\toprule Function & $d$ & Variance $\sigma^2$ & Truncation & Superposition\\",
        r"\midrule",
    ]
    for row in rows:
        label = r"$f_d$" if row["function"] == "decay" else r"$g_d$"
        lines.append(
            f"{label} & {row['d']} & {float(row['variance']):.5f} & "
            f"{row['truncation_99']} & {row['superposition_99']}" + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (ROOT / "report" / "Table1_effective_dimensions.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only", action="store_true",
        help="Run tests and rebuild summaries/figures from retained data; skip the experiment",
    )
    parser.add_argument(
        "--compile-report", action="store_true",
        help="Also compile report/report.tex twice; requires XeLaTeX and TeX Gyre fonts",
    )
    args = parser.parse_args()
    latex = shutil.which("xelatex") if args.compile_report else None
    if args.compile_report and latex is None:
        parser.error("--compile-report requires XeLaTeX; omit the flag for numerical reproduction")

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    (ROOT / "logs").mkdir(exist_ok=True)
    run_stage("tests", [sys.executable, "-m", "pytest", "-q", "tests"], env)
    if not args.figures_only:
        run_stage("experiment", [sys.executable, "src/run.py"], env)
    run_stage("analysis", [sys.executable, "src/analyze.py"], env)
    label_report_outputs()

    if args.compile_report:
        for pass_number in (1, 2):
            run_stage(
                f"latex-{pass_number}",
                [latex, "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                env, cwd=ROOT / "report",
            )
        print(f"Compiled report: {ROOT / 'report' / 'report.pdf'}")
    print(f"Completed. Figures: {ROOT / 'figures'}")
    print(f"Numerical tables: {ROOT / 'data'} and {ROOT / 'report'}")


if __name__ == "__main__":
    main()
