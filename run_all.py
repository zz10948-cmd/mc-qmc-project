"""Recompute data, vector figures, and the report with one command."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures-only',action='store_true',
                        help='Use retained data and rebuild figures and report')
    args=parser.parse_args()
    latex=shutil.which('xelatex')
    if latex is None:
        parser.error('XeLaTeX with TeX Gyre fonts must be installed')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    logs=ROOT/'logs'
    logs.mkdir(exist_ok=True)
    jobs=[('tests',[sys.executable,'-m','pytest','-q','tests'],ROOT)]
    if not args.figures_only:
        jobs.append(('experiment',[sys.executable,'src/run.py'],ROOT))
    jobs.append(('analysis',[sys.executable,'src/analyze.py'],ROOT))
    for name,command,workdir in jobs:
        print(f'Running {name}',flush=True)
        with (logs/f'{name}.log').open('w') as log:
            subprocess.run(command,cwd=workdir,env=env,stdout=log,
                           stderr=subprocess.STDOUT,check=True)
    with (logs/'latex.log').open('w') as log:
        for _ in range(2):
            subprocess.run([latex,'-interaction=nonstopmode','-halt-on-error','report.tex'],
                           cwd=ROOT/'report',env=env,stdout=log,
                           stderr=subprocess.STDOUT,check=True)
    print(f'Report: {ROOT / "report/report.pdf"}')

if __name__=='__main__':
    main()
