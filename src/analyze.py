"""Summarize retained estimates and export vector-only research figures."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import RANDOM_METHODS, points, variance
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'
F=ROOT/'figures'
F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,
    'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'lines.linewidth':1.5,'savefig.bbox':'tight'})
COLORS={'MC':'#555555','RHalton':'#B64342','RSobol':'#0F4D92','Halton':'#B64342','Sobol':'#0F4D92'}
MARKERS={'MC':'o','RHalton':'s','RSobol':'^','Halton':'s','Sobol':'^'}
def save(fig,name):
    for ext in ('pdf','svg'):
        fig.savefig(F/f'{name}.{ext}')
    plt.close(fig)
raw=pd.read_csv(D/'estimates.csv')
summaries=[]
for key,g in raw.groupby(['function','d','method','m','n'],sort=True):
    kind,d,method,m,n=key
    errors=g.error.to_numpy()
    rmse=float(np.sqrt(np.mean(errors**2)))
    random=method in RANDOM_METHODS
    if random:
        rng=np.random.default_rng(np.random.SeedSequence([20261118,int(d),int(m),
             {'MC':1,'RHalton':2,'RSobol':3}[method],
             {'decay':1,'equal':2,'step':3,'shift':4}[kind]]))
        draws=rng.integers(0,len(errors),(2000,len(errors)))
        boot=np.sqrt(np.mean(errors[draws]**2,axis=1))
        lo,hi=np.quantile(boot,[.025,.975])
    else:
        lo=hi=rmse
    summaries.append(dict(function=kind,d=d,method=method,m=m,n=n,
        metric='RMSE' if random else 'absolute_error',error=rmse,
        bootstrap_low=lo,bootstrap_high=hi,mean_error=errors.mean(),
        std_estimate=errors.std(ddof=1) if random else 0,replicates=len(errors),
        theoretical_mc_rmse=np.sqrt(variance(kind,d)/n)))
summary=pd.DataFrame(summaries)
summary.to_csv(D/'summary.csv',index=False)
slopes=[]
for key,g in summary[summary.method.isin(RANDOM_METHODS)].groupby(['function','d','method']):
    fit=g[g.m.between(10,15)].sort_values('m')
    slope,intercept=np.polyfit(np.log2(fit.n),np.log2(fit.error),1)
    near_floor=bool((fit.error < 1e-12).any())
    if near_floor:
        slope=float('nan')
    slopes.append(dict(function=key[0],d=key[1],method=key[2],
                       status='near_roundoff' if near_floor else 'fitted',alpha=-slope,m_min=10,m_max=15,points=len(fit)))
slopes=pd.DataFrame(slopes)
slopes.to_csv(D/'slopes.csv',index=False)
endpoint=summary[summary.m==15].copy()
lookup=endpoint.set_index(['function','d','method']).error
endpoint['mc_error_ratio']=[lookup.loc[(r.function,r.d,'MC')]/r.error
                           if r.error>0 else np.inf for r in endpoint.itertuples()]
endpoint.to_csv(D/'endpoint.csv',index=False)
timings=pd.read_csv(D/'timings.csv')
timing=timings.groupby(['function','d','method','m','n']).seconds.agg(
    ['median','min','max']).reset_index()
timing.to_csv(D/'timing_summary.csv',index=False)

def curves(ax,kind,d,bands=True):
    for method in RANDOM_METHODS:
        g=summary[(summary.function==kind)&(summary.d==d)&(summary.method==method)].sort_values('n')
        ax.loglog(g.n,g.error,color=COLORS[method],marker=MARKERS[method],
                  markersize=3,label=method,base=2)
        if bands:
            ax.fill_between(g.n.to_numpy(),g.bootstrap_low.to_numpy(),
                            g.bootstrap_high.to_numpy(),color=COLORS[method],alpha=.12)
    ns=2.**np.arange(6,16)
    ax.loglog(ns,np.sqrt(variance(kind,d)/ns),':',color='black',linewidth=1,label='MC theory')
    ax.set_xlabel('Points per estimate N')
    ax.set_ylabel('RMSE')
    ax.set_xticks(2.**np.array([6,9,12,15]),[r'$2^6$',r'$2^9$',r'$2^{12}$',r'$2^{15}$'])
    ax.grid(alpha=.12,which='major')

fig,axes=plt.subplots(1,3,figsize=(6.7,1.85),layout='constrained')
for ax,method in zip(axes,('MC','Halton','Sobol')):
    x=points(method,8,2,123)
    ax.scatter(x[:,0],x[:,1],s=4,color=COLORS[method],rasterized=False)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel=r'$x_1$',ylabel=r'$x_2$',title=f'{method}, N=256')
    ax.set_aspect('equal')
save(fig,'points')

fig,axes=plt.subplots(2,3,figsize=(7.0,4.0),layout='constrained')
for i,kind in enumerate(('decay','equal')):
    for ax,d in zip(axes[i],(2,10,50)):
        curves(ax,kind,d)
        anchor=summary[(summary.function==kind)&(summary.d==d)&
                       (summary.method=='RHalton')].sort_values('n').iloc[0]
        ns=np.array([64.,32768.])
        ax.loglog(ns,anchor.error*(ns/64.)**-1,'--',color='#888888',
                  linewidth=.8,label=r'$N^{-1}$')
        ax.set_title(f'{kind.capitalize()} weights, d={d}')
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside upper center',ncol=5,fontsize=8)
save(fig,'smooth')

fig,axes=plt.subplots(1,3,figsize=(7.0,2.2),layout='constrained')
for ax,kind in zip(axes,('decay','equal','step')):
    g=summary[(summary.function==kind)&(summary.d==50)]
    for method in ('Halton','Sobol'):
        v=g[g.method==method].sort_values('n')
        good=v.error>0
        ax.loglog(v.n[good],v.error[good],label=method,color=COLORS[method],
                  marker=MARKERS[method],markersize=3)
        if (~good).any():
            print(f'Exact zeros excluded from logarithmic plot: {kind} {method} '
                  f'{v.n[~good].tolist()}')
    ax.set(title=f'{kind.capitalize()}, d=50',xlabel='Points per estimate N',
           ylabel='Absolute error')
    ax.grid(alpha=.12)
axes[0].legend(fontsize=8)
save(fig,'deterministic')

fig,axes=plt.subplots(1,3,figsize=(7.0,2.25),layout='constrained')
for ax,d in zip(axes,(2,10,50)):
    curves(ax,'step',d)
    ax.set_title(f'Centered discontinuity, d={d}')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=4,fontsize=8)
save(fig,'step')

fig,ax=plt.subplots(figsize=(3.4,2.2),layout='constrained')
curves(ax,'shift',2)
ax.set_title(r'Shifted boundary: $x_1+x_2>0.8$')
ax.legend(fontsize=7,ncol=2)
save(fig,'shift')

fig,ax=plt.subplots(figsize=(3.4,2.2),layout='constrained')
for method in RANDOM_METHODS:
    g=timing[(timing.function=='decay')&(timing.method==method)].sort_values('n')
    vals=[lookup.loc[('decay',50,method)] if n==32768 else
          summary[(summary.function=='decay')&(summary.d==50)&
                  (summary.method==method)&(summary.n==n)].error.iloc[0] for n in g.n]
    ax.loglog(g['median'],vals,color=COLORS[method],marker=MARKERS[method],label=method)
ax.set(xlabel='Median end-to-end time (seconds)',ylabel='RMSE',
       title='Decay weights, d=50; three N values')
ax.legend(fontsize=7)
ax.grid(alpha=.12)
save(fig,'timing')

# TeX tables and scalar macros are generated directly from retained data.
out=ROOT/'report'
out.mkdir(exist_ok=True)
with (out/'slopes_table.tex').open('w') as f:
    for kind in ('decay','equal','step'):
        for d in (2,10,50):
            vals=[slopes[(slopes.function==kind)&(slopes.d==d)&(slopes.method==m)].alpha.iloc[0]
                  for m in RANDOM_METHODS]
            f.write(f'{kind} & {d} & '+' & '.join((f'{v:.2f}' if np.isfinite(v) else '--') for v in vals)+r' \\'+'\n')
with (out/'endpoint_table.tex').open('w') as f:
    for kind in ('decay','equal','step'):
        for d in (2,10,50):
            vals=[lookup.loc[(kind,d,m)] for m in RANDOM_METHODS]
            f.write(f'{kind} & {d} & '+' & '.join(f'{v:.2e}' for v in vals)+r' \\'+'\n')
print(endpoint[endpoint.method.isin(RANDOM_METHODS)][
      ['function','d','method','error','mc_error_ratio']].to_string(index=False))
print(slopes.to_string(index=False))
print(pd.read_csv(D/'effective_dimensions.csv').to_string(index=False))
