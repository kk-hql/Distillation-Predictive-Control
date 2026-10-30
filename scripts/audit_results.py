"""Independent CSV audit: no model/threshold selection and no held-out test access."""
from screening.core import *
import csv,gzip,importlib.metadata,subprocess,datetime
from collections import defaultdict
def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def metrics(rows,p):
    aa=np.array([[float(r['a0']),float(r['a1'])] for r in rows]);xx=np.array([[float(r[f'next_x{j}']) for j in range(p.m)] for r in rows])
    used=np.sum(p.low+p.width*aa,axis=0)*p.dt
    return dict(product=float(xx[-1,-1]),resource0=used[0],resource1=used[1],tv_normalized=np.abs(np.diff(aa,axis=0)).sum(),failure=bool(np.any(xx< -1e-7) or not np.all(np.isfinite(xx))))
def audit(name):
    dest=folder(name);p=Plant(name);summary=[];zero=[];failures=[];baseline={}
    for file in sorted((dest/'trajectories').glob('*.csv')):
        rr=read(file);met=metrics(rr,p);return_sum=sum(float(r['reward']) for r in rr)
        assert abs(return_sum-(met['product']-p.x0[-1])/p.scale[-1])<1e-9
        assert met['resource0']<=p.budget[0]+1e-6 and met['resource1']<=p.budget[1]+1e-6
        for j in [0,1]:assert all(-1e-12<=float(r[f'a{j}'])<=1+1e-12 for r in rr)
        summary.append(dict(file=str(file.relative_to(dest)),rows=len(rr),**met))
        if file.stem.endswith('_MFAPC'):baseline[file.stem.removesuffix('_MFAPC')]=rr
        if met['failure']:failures.append(dict(kind='expert',file=file.name,minimum_state=min(float(r[f'next_x{j}']) for r in rr for j in range(p.m))))
    # No reliance on terminal-value equality alone: every saved zero-tail state/action/reward is checked.
    grouped=defaultdict(list);total=0
    with gzip.open(dest/'headroom_all_trajectories.csv.gz','rt',encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            total+=1
            if row['candidate']=='0':grouped[(row['scenario'],int(row['state_step']),int(row['block']))].append(row)
    for (sc,t,block),rr in grouped.items():
        expected=baseline[sc][t:];err=0.
        assert len(rr)==len(expected)
        for a,b in zip(rr,expected):
            for key in ['a0','a1','reward',*[f'x{j}' for j in range(p.m)],*[f'next_x{j}' for j in range(p.m)]]:err=max(err,abs(float(a[key])-float(b[key])))
        assert err<1e-10,(name,sc,t,block,err)
        zero.append(dict(scenario=sc,state_step=t,block=block,rows=len(rr),max_state_action_reward_error=err))
    for file in (dest/'physical_smoke').glob('*.csv'):
        rr=read(file)
        cols=[f'x{j}' for j in range(p.m)] if 'x0' in rr[0] else ['c_x','c_N','c_q']
        minimum=min(float(r[key]) for r in rr for key in cols)
        if minimum< -1e-7:failures.append(dict(kind='physical_smoke',file=file.name,minimum_state=minimum))
    # Reproduce identification only, keeping all unsafe exploratory data visible.
    a,ref,prior,params=__import__('screening.run',fromlist=['load_expert']).load_expert(name)
    rng=np.random.default_rng(CONFIG['seeds']['identification']);ident=read(dest/'identification.csv');idrows=[];idmetrics=[];maxerr=0
    for ep in range(CONFIG['mfapc']['identification_batches']):
        pp=Plant(name,scenarios('development')[ep%3]);aa=np.clip(a+rng.normal(0,.12,a.shape),0,1);xs,actual=pp.rollout(aa,'identification_audit_steps')
        bad=bool(np.any(xs< -1e-7));idmetrics.append(dict(batch=ep,failure=bad,minimum_state=float(xs.min()),product=xs[-1,-1]))
        if bad:failures.append(dict(kind='identification',batch=ep,minimum_state=float(xs.min())))
        for k in range(p.n):
            original=ident[ep*p.n+k];maxerr=max(maxerr,max(abs(xs[k,j]-float(original[f'x{j}'])) for j in range(p.m)))
            idrows.append(dict(batch=ep,k=k,**{f'x{j}':v for j,v in enumerate(xs[k])},**{f'next_x{j}':v for j,v in enumerate(xs[k+1])},a0=actual[k,0],a1=actual[k,1],failure=bool(np.any(xs[k+1]< -1e-7))))
    assert maxerr<1e-10
    csvwrite(dest/'identification_full_replay.csv',idrows);csvwrite(dest/'identification_audit.csv',idmetrics);csvwrite(dest/'trajectory_audit.csv',summary);csvwrite(dest/'zero_replay_audit.csv',zero)
    # Explicit header even if there are no physical failures.
    if failures:csvwrite(dest/'physical_failures.csv',failures)
    else:(dest/'physical_failures.csv').write_text('kind,file,minimum_state\n',encoding='utf-8')
    candidates=read(dest/'residual_headroom.csv');valid=[r for r in candidates if r['qualified_cost']=='True'];allg=np.array([float(r['gain_pct']) for r in candidates]);qualg=np.array([float(r['gain_pct']) for r in valid]);nmpc=read(dest/'nmpc_solver_log.csv')
    audit=dict(expert_trajectories=len(summary),expert_failures=sum(r['failure'] for r in summary),smoke_unsafe=sum(r['kind']=='physical_smoke' for r in failures),identification_unsafe=sum(r['failure'] for r in idmetrics),identification_replay_max_error=maxerr,zero_branches=len(zero),zero_max_error=max(r['max_state_action_reward_error'] for r in zero),branch_count=len(candidates),branch_rows=total,branch_physical_failures=sum(r['failure']=='True' for r in candidates),all_gain_min_pct=float(allg.min()),all_gain_max_pct=float(allg.max()),qualified_gain_max_pct=float(qualg.max()),qualified_candidates=len(valid),nmpc_nonconverged=sum(r['success']!='True' for r in nmpc),counts=COUNTS)
    dump(dest/'integrity_audit.json',audit);print(name,audit,flush=True);return audit
def main():
    results={n:audit(n) for n in ['photo','simple','complex']}
    packages={}
    for n in ['numpy','scipy','torch','casadi','gymnasium','jax','jaxlib','diffrax','matplotlib','pandas','pytest','pip']:
        try:packages[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:packages[n]=None
    dumps=dict(packages=packages,python=sys.version,base_prefix=sys.base_prefix,prefix=sys.prefix,shared_base_dependencies=True,source_precedence='screening.core prepends new vendor paths, unit test verifies origins',sources={})
    for repo in ['pc-gym','REINFORCE-PSE','PenSimPy','smpl']:
        sha=subprocess.check_output(['git','-C',str(ROOT/'vendor'/repo),'rev-parse','HEAD'],text=True).strip();dumps['sources'][repo]=sha
    dump(OUT/'audit/environment_manifest.json',dumps);dump(OUT/'audit/integrity_summary.json',results)
if __name__=='__main__':main()
