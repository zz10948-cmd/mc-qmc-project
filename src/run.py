"""Run the numerical grid and retain every replicate estimate."""
import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy
import matplotlib
from core import (RANDOM_METHODS,DETERMINISTIC_METHODS,FUNCTIONS,points,
                  seed_for,evaluate,truth,variance,effective_dimensions)
ROOT=Path(__file__).resolve().parents[1]

def write_csv(path,rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'data')
    p.add_argument('--replicates',type=int,default=20)
    p.add_argument('--max-m',type=int,default=15)
    p.add_argument('--seed',type=int,default=20261117)
    o=p.parse_args()
    if o.replicates<2 or o.max_m<6:
        p.error('replicates >= 2 and max-m >= 6 required')
    o.output.mkdir(parents=True,exist_ok=True)
    rows,seeds=[],[]
    started=perf_counter()
    for d in (2,10,50):
        for method in RANDOM_METHODS+DETERMINISTIC_METHODS:
            repetitions=o.replicates if method in RANDOM_METHODS else 1
            for r in range(repetitions):
                seed=seed_for(o.seed,d,method,r)
                seeds.append(dict(d=d,method=method,replicate=r,seed=seed))
                x=points(method,o.max_m,d,seed)
                kinds=FUNCTIONS+(('shift',) if d==2 else ())
                for kind in kinds:
                    cumulative=np.cumsum(evaluate(kind,x),dtype=np.float64)
                    for m in range(6,o.max_m+1):
                        n=2**m
                        estimate=float(cumulative[n-1]/n)
                        rows.append(dict(function=kind,d=d,method=method,replicate=r,
                                         seed=seed,m=m,n=n,estimate=estimate,
                                         truth=truth(kind),error=estimate-truth(kind)))
            print(f'Completed d={d}, method={method}',flush=True)
    write_csv(o.output/'estimates.csv',rows)
    write_csv(o.output/'seeds.csv',seeds)
    dimensions=[]
    for d in (2,10,50):
        for kind in ('decay','equal'):
            trunc,order=effective_dimensions(kind,d)
            dimensions.append(dict(function=kind,d=d,variance=variance(kind,d),
                                   truncation_99=trunc,superposition_99=order))
    write_csv(o.output/'effective_dimensions.csv',dimensions)
    timings=[]
    for kind in ('decay','step'):
        for m in sorted(set((10,12,o.max_m))):
            for trial in range(5):
                order=list(RANDOM_METHODS)
                np.random.default_rng(o.seed+m+trial).shuffle(order)
                for method in order:
                    seed=seed_for(o.seed+1,50,method,trial)
                    t0=perf_counter()
                    estimate=float(evaluate(kind,points(method,m,50,seed)).mean())
                    elapsed=perf_counter()-t0
                    timings.append(dict(function=kind,d=50,method=method,m=m,n=2**m,
                                        trial=trial,seconds=elapsed,estimate=estimate))
    write_csv(o.output/'timings.csv',timings)
    metadata=dict(master_seed=o.seed,replicates=o.replicates,dimensions=[2,10,50],
                  m_values=list(range(6,o.max_m+1)),python=platform.python_version(),
                  numpy=np.__version__,scipy=scipy.__version__,
                  matplotlib=matplotlib.__version__,platform=platform.platform(),
                  cpu=platform.processor(),logical_cpus=os.cpu_count(),
                  wall_seconds=perf_counter()-started,sobol_bits=52,
                  sobol_scramble='LMS+digital shift',float_dtype='float64',
                  prefix_reuse=True,timing_trials=5,
                  timing_includes='engine construction + point generation + one integrand')
    (o.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2),flush=True)
if __name__=='__main__':
    main()
