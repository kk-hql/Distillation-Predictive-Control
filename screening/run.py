from __future__ import annotations
import argparse,itertools,time,sys,hashlib,subprocess,platform
from pathlib import Path
from .core import *

def smoke(name):
    from scipy.integrate import solve_ivp
    dest=folder(name);dest.mkdir(parents=True,exist_ok=True);checks=[];p=Plant(name)
    for label,aa in [('low',np.tile([0.1,0.1],(p.n,1))),('middle',np.tile([.5,.5],(p.n,1))),('varied',np.random.default_rng(901).uniform(.1,.8,(p.n,2)))]:
        xs,a=p.rollout(aa,'physical_smoke_steps');xs2,_=p.rollout(aa,'reproducibility_steps')
        x=p.x0.copy();ref=[x.copy()]
        for act in a:
            u=p.low+p.width*act
            r=solve_ivp(lambda t,z:np.array(p.rhs(z,u)).ravel(),(0,p.dt),x,rtol=1e-10,atol=1e-12,method='DOP853');assert r.success;x=r.y[:,-1];ref.append(x.copy())
        err=float(np.max(np.abs((xs-np.array(ref))/p.scale)))
        assert err<2e-6,(name,err)
        np.testing.assert_array_equal(xs,xs2)
        checks.append(dict(trajectory=label,normalized_max_error=err,finite=bool(np.all(np.isfinite(xs))),minimum_state=float(xs.min()),steps=p.n,duration=p.n*p.dt,replay_exact=True))
        rows=[dict(k=k,time=k*p.dt,**{f'x{j}':v for j,v in enumerate(x)},**({f'u{j}':v for j,v in enumerate(p.low+p.width*a[k])} if k<p.n else {})) for k,x in enumerate(xs)]
        csvwrite(dest/'physical_smoke'/f'{label}.csv',rows)
    if name=='photo':
        from pcgym import make_env
        ep={'model':'photobioreactor','N':60,'tsim':240.,'x0':p.x0,'a_space':{'low':p.low,'high':p.low+p.width},'o_space':{'low':np.zeros(3),'high':np.array([30,10000,1])},'reward_states':['c_q'],'maximise_reward':True,'normalise_a':False,'normalise_o':False,'noise':False,'integration_method':'casadi'}
        env=make_env(ep);x,_=env.reset(seed=901);rows=[];done=False;k=0;ref=p.x0.copy()
        while not done:
            a=np.array([260.,12.5]);xn,r,done,trunc,info=env.step(a)
            ref=p.step(ref,(a-p.low)/p.width,'native_parity_steps');rows.append(dict(k=k,time=(k+1)*env.dt,c_x=xn[0],c_N=xn[1],c_q=xn[2],reward=float(r),done=done,normalized_error=float(np.max(np.abs(xn-ref)/p.scale))));k+=1
        assert k==59;assert rows[-1]['normalized_error']<1e-4
        assert np.isclose(sum(row['reward'] for row in rows),xn[-1])
        csvwrite(dest/'physical_smoke/native_make_env.csv',rows)
        checks.append(dict(native_integrations=k,native_end_time=k*env.dt,requested_tsim=240,dt=env.dt,terminal_reward=float(r),source_import=__import__('pcgym').__file__))
    else:
        x=p.x0.copy();xr=x.copy();err=0
        for k in range(p.n):
            u=np.array([2.,.1]);x=p.model.step(x,u,p.dt,initial_time=k*p.dt).copy();xr=p.step(xr,u/5,'original_lsoda_parity_steps');err=max(err,float(np.max(np.abs(x-xr))))
        default_error=err
        if err>=2e-6:
            # Upstream scipy.ode defaults accumulate error when restarted every step.
            # Refine that independent solver; do not relax the adapter accuracy gate.
            p.model.ode.set_integrator('lsoda',rtol=1e-10,atol=1e-12)
            x=p.x0.copy();xr=x.copy();err=0
            for k in range(p.n):
                u=np.array([2.,.1]);x=p.model.step(x,u,p.dt,initial_time=k*p.dt).copy();xr=p.step(xr,u/5,'refined_lsoda_parity_steps');err=max(err,float(np.max(np.abs(x-xr))))
        assert err<2e-6;checks.append(dict(original_lsoda_default_max_error=default_error,refined_or_default_lsoda_max_error=err,parameters=list(p.model.parameters)))
    dump(dest/'physical_checks.json',checks);print(name,'physical checks PASS',flush=True)

def experts(name):
    p=Plant(name);dest=folder(name);tic=time.perf_counter();dev=scenarios('development')
    actions,hist=recipe_optimize(p,dev);reference,_=p.rollout(actions,'reference_steps');prior,ident=identify(p,actions)
    np.savez(dest/'expert_data.npz',actions=actions,reference=reference,prior=prior);dump(dest/'recipe_optimization.json',hist);csvwrite(dest/'identification.csv',ident)
    trials=[];best=None
    for H,move,ff in itertools.product(CONFIG['mfapc']['horizons'],CONFIG['mfapc']['move_weights'],CONFIG['mfapc']['feedforward_weights']):
        params=dict(horizon=H,move_weight=move,ff_weight=ff);ms=[]
        for sc in dev:
            pp=Plant(name,sc);m,rows,_=episode(pp,make_mf(pp,actions,reference,prior,params),'mfapc_tuning_steps');ms.append(m)
        score=np.mean([m['product'] if not m['failure'] else -1e6 for m in ms]);trials.append(dict(**params,mean_product=score,failures=sum(m['failure'] for m in ms)))
        if best is None or score>best[0]:best=score,params
    params=best[1];dump(dest/'expert_frozen.json',params);csvwrite(dest/'expert_tuning.csv',trials)
    metrics=[];logs=[]
    for split in ['development','validation']:
        for sc in scenarios(split):
            pp=Plant(name,sc)
            for method in ['constant','optimized_recipe','MFAPC','nominal_NMPC']:
                controller=Recipe(np.tile(actions.mean(axis=0),(pp.n,1))) if method=='constant' else Recipe(actions) if method=='optimized_recipe' else make_mf(pp,actions,reference,prior,params) if method=='MFAPC' else NominalMPC(pp,actions)
                m,rows,_=episode(pp,controller,'expert_baseline_steps');metrics.append(dict(split=split,scenario=sc['id'],method=method,**m));csvwrite(dest/'trajectories'/f'{sc["id"]}_{method}.csv',rows)
                if method=='nominal_NMPC':logs.extend([dict(scenario=sc['id'],**r) for r in controller.solver_log])
    csvwrite(dest/'expert_baselines.csv',metrics);csvwrite(dest/'nmpc_solver_log.csv',logs)
    quality={}
    for split in ['development','validation']:
        means={method:float(np.mean([r['product'] for r in metrics if r['split']==split and r['method']==method])) for method in ['constant','optimized_recipe','MFAPC','nominal_NMPC']}
        strong=max(means['optimized_recipe'],means['nominal_NMPC']);gap=(strong-means['MFAPC'])/max(abs(strong),1e-9)
        quality[split]=dict(means=means,mfapc_gap=gap,qualified=gap<=CONFIG['mfapc']['max_relative_expert_gap'] and not any(r['failure'] for r in metrics if r['split']==split and r['method']=='MFAPC'))
    dump(dest/'expert_quality.json',quality);dump(dest/'expert_cost.json',dict(seconds=time.perf_counter()-tic,counts=COUNTS));print(name,'expert qualification',quality,flush=True)

def load_expert(name,p=None):
    p=p or Plant(name);dest=folder(name);z=np.load(dest/'expert_data.npz');return z['actions'],z['reference'],z['prior'],json.loads((dest/'expert_frozen.json').read_text())

def headroom(name):
    dest=folder(name);quality=json.loads((dest/'expert_quality.json').read_text());actions,reference,prior,params=load_expert(name)
    hc=CONFIG['headroom'];rng=np.random.default_rng(1901);directions=[np.zeros(2)]
    for amp in hc['amplitudes']:
        for a,b in itertools.product([-1,0,1],repeat=2):
            if a or b:directions.append(amp*np.array([a,b],float))
    directions.extend(rng.uniform(-1,1,(hc['random_candidates'],2)))
    allrows=[];alltraj=[];states=[];gates={};tic=time.perf_counter()
    for split in ['development','validation']:
        if split=='validation' and not gates['development']['headroom_pass']:
            gates[split]=dict(evaluated=False,reason='development headroom did not pass');break
        for sc in scenarios(split):
            p=Plant(name,sc);base,baserows,snaps=episode(p,make_mf(p,actions,reference,prior,params),'headroom_prefix_steps',capture=True)
            for frac in hc['fractions']:
                t=min(p.n-1,int(frac*p.n));x,used,ctrl=snaps[t]
                base_all_a=np.array([[r['a0'],r['a1']] for r in baserows]);base_tv=np.abs(np.diff(base_all_a,axis=0)).sum()
                best_gain=-np.inf;bestid=None;zero_errors=[]
                for block in hc['block_lengths']:
                    for cid,direction in enumerate(directions):
                        delta=direction*CONFIG[name]['residual_fraction']
                        def override(x,k,b):return b+delta if k<t+block else b
                        met,rows,_=episode(p,clone_controller(ctrl),'headroom_branch_steps',override,start=(x,used,t))
                        fullrows=baserows[:t]+rows;fulla=np.array([[r['a0'],r['a1']] for r in fullrows]);tv=float(np.abs(np.diff(fulla,axis=0)).sum())
                        gain=100*(met['product']-base['product'])/max(abs(base['product']),1e-9)
                        valid=(not met['failure'] and all(met[f'resource{j}']<=base[f'resource{j}']*1.1+1e-8 for j in [0,1]) and tv<=base_tv+max(.25*base_tv,.25)+1e-8)
                        row=dict(split=split,scenario=sc['id'],state_step=t,block=block,candidate=cid,d0=direction[0],d1=direction[1],base_product=base['product'],gain_pct=gain,qualified_cost=valid,full_tv_normalized=tv,base_tv_normalized=base_tv,**met);allrows.append(row)
                        if cid==0:
                            error=abs(met['product']-base['product']);zero_errors.append(error);assert error<1e-10
                        if valid and gain>best_gain:best_gain=gain;bestid=(block,cid)
                        # Every positive AND negative branch is retained as its complete tail.
                        alltraj.extend([dict(split=split,scenario=sc['id'],state_step=t,block=block,candidate=cid,**r) for r in rows])
                states.append(dict(split=split,scenario=sc['id'],state_step=t,best_valid_gain_pct=best_gain,best_candidate=str(bestid),zero_max_error=max(zero_errors)))
        ss=[r for r in states if r['split']==split];ok=[r for r in ss if r['best_valid_gain_pct']>=hc['minimum_gain_pct']]
        scenarios_ok=len(set(r['scenario'] for r in ok));ratio=len(ok)/len(ss)
        gates[split]=dict(evaluated=True,states=len(ss),qualified_states=len(ok),qualified_scenarios=scenarios_ok,qualified_fraction=ratio,max_gain_pct=max(r['best_valid_gain_pct'] for r in ss),headroom_pass=scenarios_ok>=hc['minimum_scenarios'] and ratio>=hc['minimum_fraction_states'])
        csvwrite(dest/'residual_headroom.csv',allrows);csvwrite(dest/'headroom_states.csv',states)
        # One gzipped CSV stores all branch trajectories without hiding failed branches.
        import gzip,csv
        with gzip.open(dest/'headroom_all_trajectories.csv.gz','wt',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(alltraj[0]));w.writeheader();w.writerows(alltraj)
    go=all(quality[s]['qualified'] for s in ['development','validation']) and all(gates[s].get('headroom_pass',False) for s in ['development','validation'])
    decision=dict(training_admitted=go,expert_quality=quality,headroom=gates,seconds=time.perf_counter()-tic,counts=COUNTS,scope='sampled single-step/5-step local residuals; not a global impossibility result')
    dump(dest/'admission.json',decision);print(name,'ADMISSION',go,gates,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['smoke','experts','headroom','train']);ap.add_argument('name',choices=['photo','simple','complex']);args=ap.parse_args();tic=time.perf_counter()
    dest=folder(args.name);dest.mkdir(parents=True,exist_ok=True)
    if (dest/f'{args.stage}_run.json').exists():
        print('Completed stage retained:',args.name,args.stage,'; set SCREENING_RESULTS_DIR to a new D-workspace output directory for a fresh reproduction.',flush=True);return
    predecessor={'experts':'physical_checks.json','headroom':'expert_quality.json','train':'admission.json'}.get(args.stage)
    if predecessor and not (dest/predecessor).exists():raise RuntimeError(f'Previous stage artifact missing: {predecessor}')
    if args.stage=='train':
        from .td3 import train_if_admitted
        train_if_admitted(args.name)
    else:globals()[args.stage](args.name)
    dump(folder(args.name)/f'{args.stage}_run.json',dict(stage=args.stage,seconds=time.perf_counter()-tic,counts=COUNTS,python=sys.version,executable=sys.executable,platform=platform.platform()))
if __name__=='__main__':main()
