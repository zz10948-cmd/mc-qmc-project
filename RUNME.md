# Running my MC/QMC project

**Author: Zimu Zhang**

Run these commands from the repository root. The primary entry point is **`python RUNME.py`**. It reproduces numerical results and vector figures without requiring LaTeX.

## 1. Install the Python environment

The recorded environment is Python 3.10.12 on Linux x86_64. Use Python 3.10 and the pinned packages in `requirements.txt`:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\activate` to activate the environment. The package versions are NumPy 1.26.4, SciPy 1.15.3, Matplotlib 3.9.4, pandas 2.2.3, and pytest 8.4.2.

The project synthesizes all sample points and function values. There is no external dataset to download.

## 2. Reproduce all numerical results and figures

```sh
python RUNME.py
```

This runs, in order:

1. `python -m pytest -q tests`
2. `python src/run.py`
3. `python src/analyze.py`
4. Copies the six vector figures to report-numbered filenames and exports Table 1 from the generated effective-dimension CSV.

The wrapper uses the same Python interpreter for every stage and sets `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. Each stage writes `logs/runme-<stage>.log`; failure stops the run and identifies its log.

The experiment retains the original settings: master seed 20261117, dimensions 2/10/50, N = 2^6 through 2^15, and 20 independent repetitions for each randomized method. Bootstrap resampling seeds are fixed separately from base seed 20261118.

Generated outputs overwrite the data, metadata, summaries, original figure paths, and generated table fragments. The wrapper also creates the numbered figure and Table 1 copies listed in [README.md](README.md). Use a separate checkout or copy if the retained original files must remain untouched.

The original `data/metadata.json` records 16.27 seconds for the experiment stage, including timing trials. That number excludes installation, tests, analysis/plotting, and report compilation. The complete workflow takes additional time, and a different machine may produce different runtimes. This document does not claim a newly measured duration.

## 3. Rebuild from the retained data

```sh
python RUNME.py --figures-only
```

This runs tests and analysis, skips `src/run.py`, and recreates the numbered outputs. It reads the retained `data/estimates.csv`, `data/timings.csv`, and `data/effective_dimensions.csv`. It preserves those experiment inputs and `data/metadata.json`, but overwrites derived summaries, figures, generated tables, and wrapper test/analysis logs.

It does not require XeLaTeX.

## 4. Optional report compilation

Install XeLaTeX with TeX Gyre fonts and the LaTeX packages listed in `report/report.tex`, then run:

```sh
# Full numerical reproduction followed by two XeLaTeX passes:
python RUNME.py --compile-report

# Use retained experiment data instead:
python RUNME.py --figures-only --compile-report
```

The compiled output is `report/report.pdf`. Compilation logs are `logs/runme-latex-1.log` and `logs/runme-latex-2.log`. The optional flag is checked before the pipeline starts; omit it when only numerical reproduction is needed.

The original `run_all.py` is retained unchanged. Unlike `RUNME.py`, it always requires XeLaTeX and compiles the report, including with its own `--figures-only` flag. The new entry point is recommended for the course submission.

## 5. Run individual stages

```sh
python -m pytest -q tests
python src/run.py
python src/analyze.py
```

These commands do not require XeLaTeX. The tests alone do not regenerate experiment data. The original `logs/tests.log` records 23 passing tests; actual wrapper test results appear in `logs/runme-tests.log`.

To save a separate experimental dataset:

```sh
python src/run.py --output ../mc-qmc-rerun-data
```

The analysis script always reads this repository's `data/` directory. It does not automatically read an alternate experiment output directory.

To compile only the report, without running Python stages:

```sh
cd report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

## 6. Find and interpret the outputs

[README.md](README.md#figures-and-tabulated-results) maps Figures 1–6 and every numerical table to their generated files. The original short figure names remain compatible with the report. The new names begin with `Figure1_` through `Figure6_`; each is available as PDF and SVG.

`report/Table1_effective_dimensions.csv` and `report/Table1_effective_dimensions.tex` reproduce the report's variance/effective-dimension table. `src/analyze.py` also regenerates `report/endpoint_table.tex` and `report/slopes_table.tex`.

The report source contains directly written result values and does not automatically input all these generated fragments. Recomputing results or changing settings does not update all report prose and tables. Compare the generated numbers and review the report before distributing a regenerated PDF.

The retained data contain 6,200 estimates, 186 point-set seed records, 90 timing records, and 500 summary groups. These are record counts, not counts of mutually independent observations: budgets reuse prefixes and functions share point sets.

The timing trials include generator construction, point generation, function evaluation, and averaging for one N-point estimate. The error-versus-time figure pairs these separately measured runtimes with RMSE from the accuracy experiment. Connecting lines do not establish an exact ranking at every equal runtime.

For a reproduction check, inspect the new test log and compare estimates, seeds, and effective dimensions with an untouched copy. Software versions and floating-point behavior can matter; timings are machine-dependent. A successful command alone is not a claim of exact numerical agreement.
