from screening.pensim_validation import *
import ast,subprocess,platform,importlib.metadata
def main():
    from pensimpy.data.batch_data import X
    x=X();rows=[]
    for j,n in enumerate(STATE_NAMES):
        channel='pH' if n=='Hplus' else 'mu_P_calc' if j==31 else 'mu_X_calc' if j==32 else n
        obj=getattr(x,channel);unit=obj.y_unit
        if n=='Hplus':unit='mol/L in ODE; stored channel label pH; transformed only at terminal'
        if j in [31,32]:unit='integral of growth-rate diagnostic over each control interval; reset to zero next interval'
        rows.append(dict(index=j,state=n,source_channel=channel,declared_unit=unit,role='core mechanical state' if j<31 else 'per-step auxiliary integral',observation_access='not in default SMPL 9D observation' if n not in ['Hplus','T','Wt','DO2'] else 'default SMPL observation (Hplus converted to pH)',ode_source='vendor/PenSimPy/pensimpy/ode/indpensim_ode_py.py'))
    save_csv(OUT/'state_definitions.csv',rows)
    action_specs=[('Fs','Sugar feed',7,151,'L/h','external recipe/action'),('Foil','Oil/soybean feed',21,36,'L/h','external recipe/action'),('Fg','Aeration',29,76,'L/h in Channel metadata; RHS divides by 60; dimensional audit unresolved','external recipe/action'),('pressure','Back pressure',.5,1.2,'bar','external recipe/action'),('discharge','Requested discharge',0,4100,'Channel says L/h; dWt/dV equations imply kg/h; unresolved; negative internally','external recipe/action'),('Fw','Water injection',0,510,'L/h','external recipe/action'),('Fpaa','PAA feed',None,None,'L/h','provided externally but overridden by Raman/PAA PID when Raman_spec=2'),('pH_sp','pH setpoint',None,None,'pH','internal PID -> Fa/Fb, not default action'),('T_sp','Temperature setpoint',None,None,'K','internal PID -> Fc/Fh, not default action'),('RPM','Agitation',None,None,'rpm','fixed 100 by control strategy, not default action')]
    save_csv(OUT/'control_definitions.csv',[dict(name=a,label=b,wrapper_low=c,wrapper_high=d,unit=e,interface=f,bounds_caveat='SMPL metadata bounds are not independently validated safety limits') for a,b,c,d,e,f in action_specs])
    recipe=make_recipe();profiles=[]
    for key,rec in recipe.recipe_dict.items():
        for sp in rec.sp_list:profiles.append(dict(variable=key,time_h=sp.time,value=sp.value,fill='left-hold'))
    save_csv(OUT/'canonical_recipe.csv',profiles)
    sources={}
    for repo in ['PenSimPy','smpl','fastodeint']:
        sources[repo]=dict(sha=subprocess.check_output(['git','-C',str(ROOT/'vendor'/repo),'rev-parse','HEAD'],text=True).strip(),tracked_clean=not subprocess.check_output(['git','-C',str(ROOT/'vendor'/repo),'status','--porcelain','--untracked-files=no'],text=True).strip())
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'results/environment_screening_2026').rglob('*') if p.is_file()}
    dump(OUT/'audit/frozen_results_before.json',hashes)
    packages={n:importlib.metadata.version(n) for n in ['numpy','scipy','matplotlib','cmake','ninja','pybind11']}
    dump(OUT/'audit/source_environment.json',dict(sources=sources,python=sys.version,platform=platform.platform(),packages=packages,source_rhs_sha256=hashlib.sha256((ROOT/'vendor/PenSimPy/pensimpy/ode/indpensim_ode_py.py').read_bytes()).hexdigest(),config_sha256=hashlib.sha256((ROOT/'configs/pensimpy_validation.yaml').read_bytes()).hexdigest()))
    print('State/action/source audit complete',flush=True)
if __name__=='__main__':main()
