"""Two complete recipe batches, record PRE-clipping ODE states and true time grids.

This uses the upstream SciPy branch after an optional-import compatibility change.
The recorder calls the real scipy.odeint and returns its result unchanged.
"""
import scripts.pensim_feasibility as initial
from screening.core import csvwrite,dump,OUT,COUNTS
from pathlib import Path
import copy,time,numpy as np
DEST=OUT/'candidate_c_pensimpy';mod=initial.mod;original_odeint=mod.odeint;raw_records=[];context={}
def recorded_odeint(func,y0,grid,*args,**kwargs):
    result=original_odeint(func,y0,grid,*args,**kwargs)
    raw=result[-1].copy();raw_records.append(dict(**context,solver_t0=float(grid[0]),solver_t1=float(grid[-1]),solver_duration=float(grid[-1]-grid[0]),raw_min_first31=float(np.min(raw[:31])),raw_nonpositive_first31=int(np.sum(raw[:31]<=0)),**{f'raw_state{j}':float(v) for j,v in enumerate(raw)}))
    return result
mod.odeint=recorded_odeint;summaries=[];allrows=[]
for seed in [5101,5102]:
    env=mod.PenSimEnv(copy.deepcopy(initial.recipe),fast=False);env.random_seed_ref=seed;_,batch=env.reset();rows=[];tic=time.perf_counter();context['seed']=seed
    for k in range(1,1151):
        context['k']=k;v=env.recipe_combo.get_values_dict_at(k*initial.STEP_IN_MINUTES)
        _,batch,reward,done=env.step(k,batch,*[v[key] for key in ['Fs','Foil','Fg','pressure','discharge','Fw','Fpaa']])
        row=dict(seed=seed,k=k,nominal_time=k*.2,reported_time=float(batch.P.t[k-1]),product=float(batch.P.y[k-1]),volume=float(batch.V.y[k-1]),substrate=float(batch.S.y[k-1]),biomass=float(batch.X.y[k-1]),reward=float(reward),done=bool(done),Fs=v['Fs'],Foil=v['Foil'],Fg=v['Fg'],pressure=v['pressure'],discharge=v['discharge'],Fw=v['Fw'],Fpaa=v['Fpaa']);rows.append(row)
        if k%250==0:print(seed,k,'product',row['product'],flush=True)
        if done:break
    raws=[r for r in raw_records if r['seed']==seed]
    summary=dict(seed=seed,steps=len(rows),nominal_hours=rows[-1]['nominal_time'],reported_end_time=rows[-1]['reported_time'],ode_integrated_duration_sum=sum(r['solver_duration'] for r in raws),seconds=time.perf_counter()-tic,product=rows[-1]['product'],product_times_volume=rows[-1]['product']*rows[-1]['volume'],raw_nonpositive_intervals=sum(r['raw_nonpositive_first31']>0 for r in raws),raw_nonpositive_values=sum(r['raw_nonpositive_first31'] for r in raws),raw_min_first31=min(r['raw_min_first31'] for r in raws),finite=bool(all(np.isfinite(r[f'raw_state{j}']) for r in raws for j in range(33))),done=rows[-1]['done'])
    summaries.append(summary);allrows.extend(rows);csvwrite(DEST/f'recipe_{seed}.csv',rows);csvwrite(DEST/'raw_ode_states.csv',raw_records);dump(DEST/'recipe_audit.json',dict(backend='scipy odeint fast=False; native C++ unavailable',batches=summaries,raw_clip_recorded=True,native_parity=False,expert_comparison=False));print(summary,flush=True)
csvwrite(DEST/'recipe_summary.csv',summaries)
