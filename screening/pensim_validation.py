"""Transparent PenSimPy numerical audit without modifying pinned vendor sources."""
from __future__ import annotations
import os,sys,json,math,time,types,csv,warnings,hashlib,traceback
from pathlib import Path
import numpy as np
from scipy.integrate import odeint,solve_ivp,ODEintWarning
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/PenSimPy'))
OUT=ROOT/os.environ.get('PENSIM_VALIDATION_RESULTS_DIR','results/pensimpy_model_validation')
CONF=json.loads((ROOT/'configs/pensimpy_validation.yaml').read_text())
DT=CONF['control_interval_hours'];N=CONF['controls_per_batch']
STATE_NAMES=['S','DO2','O2','P','V','Wt','Hplus','T','Q','Viscosity','Culture_age','a0','a1','a3','a4','n0','n1','n2','n3','n4','n5','n6','n7','n8','n9','nm','phi0','CO2outgas','CO2_d','PAA','NH3','muP_integral','muX_integral']
PARAM_NAMES=['mup','mux','alpha_kla','N_conc_paa','PAA_c','Inhib','Fs','Fg','RPM','Fc','Fh','Fb','Fa','rhs_step1','Fw','pressure','viscosity_command','discharge_signed','Fpaa','Foil','NH3_shots','Dis','distMuP','distMuX','distcs','distcoil','distabc','distPAA','distTcin','distO2in','Vis']
def dump(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def save_csv(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def exact_grid(k,subdivisions=40):
    start=(k-1)*DT;end=k*DT
    return np.linspace(start,end,subdivisions+1)
def make_recipe():
    from pensimpy.examples.recipe import Recipe,RecipeCombo
    from pensimpy.data import constants as c
    pairs=[(c.FS,c.FS_DEFAULT_PROFILE),(c.FOIL,c.FOIL_DEFAULT_PROFILE),(c.FG,c.FG_DEFAULT_PROFILE),(c.PRES,c.PRESS_DEFAULT_PROFILE),(c.DISCHARGE,c.DISCHARGE_DEFAULT_PROFILE),(c.WATER,c.WATER_DEFAULT_PROFILE),(c.PAA,c.PAA_DEFAULT_PROFILE)]
    return RecipeCombo({key:Recipe(profile,key) for key,profile in pairs})

def build_compat():
    original=(ROOT/'vendor/PenSimPy/pensimpy/peni_env_setup.py').read_text()
    src=original.replace('import fastodeint\n','try:\n    import fastodeint\nexcept ImportError:\n    fastodeint = None\n',1)
    start=src.index('        if self.fast:\n            y_sol = fastodeint.integrate')
    end=src.index('        # Saving all manipulated variables',start)
    src=src[:start]+'''        y_sol, t_tmp = self._validation_integrate(x00, par, t_start, t_end, h_ode, k)
        y_sol = self._validation_project(y_sol)

'''+src[end:]
    old='x.DO2.y[k - 1] = 1 if x.DO2.y[k - 1] < 2 else x.DO2.y[k - 1]'
    assert src.count(old)==1;src=src.replace(old,'x.DO2.y[k - 1] = self._validation_do_floor(x.DO2.y[k - 1])')
    for state in ['V','P']:
        old=f'x.{state}.y[k - 1] = np.nan_to_num(x.{state}.y[k - 1])'
        src=src.replace(old,f'assert np.isfinite(x.{state}.y[k - 1]), "non-finite {state}; no nan_to_num masking"')
    mod=types.ModuleType('pensimpy.validation_compat');sys.modules[mod.__name__]=mod
    exec(compile(src,'pensimpy/validation_compat.py','exec'),mod.__dict__)
    return mod,original,src
MOD,ORIGINAL_SOURCE,COMPAT_SOURCE=build_compat()
from pensimpy.ode.indpensim_ode_py import indpensim_ode_py as ORIGINAL_RHS

class ValidationEnv(MOD.PenSimEnv):
    def __init__(self,options):
        super().__init__(make_recipe(),fast=False);self.options=dict(options);self.records=[];self.solver_warnings=[];self.rhs_mutation_calls=0;self.failure_context=None;self._step_clock=time.monotonic()
    def _rhs(self,t,y,par):
        # Prevent integrators' state storage from being mutated by the pH>=7 branch.
        protect=self.options.get('protect_rhs',self.options.get('name')!='legacy_replay')
        z=np.array(y,dtype=float,copy=True) if protect else y;before=z[6]
        try:
            if time.monotonic()-self._step_clock>5:raise TimeoutError('integration interval exceeded 5s computational cap; not a physical success')
            result=ORIGINAL_RHS(t,z,par)
            if z[6]!=before:self.rhs_mutation_calls+=1
            return result
        except Exception as exc:
            self.failure_context=dict(t=float(t),state=np.asarray(y).tolist(),parameters=np.asarray(par).tolist(),error=repr(exc));raise
    def _validation_integrate(self,x0,par,tstart,tend,h,k):
        o=self.options
        grid=np.arange(tstart,tend+h,h) if o['clock']=='legacy' else exact_grid(k)
        x0=np.array(x0,dtype=float);par=np.array(par,dtype=float);tic=time.perf_counter();accuracy=o['accuracy'];self._step_clock=time.monotonic()
        kwargs={}
        if accuracy!='upstream':
            kwargs=dict(rtol=CONF['reference_rtol'] if accuracy=='reference' else CONF['rtol'],atol=CONF['reference_atol'] if accuracy=='reference' else CONF['atol'])
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            if o['solver']=='odeint_lsoda':
                sol,info=odeint(self._rhs,x0,grid,args=(par,),tfirst=True,full_output=True,mxstep=CONF['odeint_mxstep'],**kwargs)
                success=info['message']=='Integration successful.';end=sol[-1].copy();nfev=int(info['nfe'][-1])
            else:
                def fun(t,y):return self._rhs(t,y,par)
                r=solve_ivp(fun,(grid[0],grid[-1]),x0,method=o['solver'],t_eval=grid,**kwargs)
                success=r.success;end=r.y[:,-1].copy();nfev=r.nfev;info={'message':r.message}
        row=dict(k=k,nominal_start=(k-1)*DT,nominal_end=k*DT,solver_start=float(grid[0]),solver_end=float(grid[-1]),solver_duration=float(grid[-1]-grid[0]),solver_success=success,solver_message=info['message'],nfev=nfev,solver_seconds=time.perf_counter()-tic,warning_count=len(ws))
        row.update({f'initial_{n}':float(v) for n,v in zip(STATE_NAMES,x0)})
        row.update({f'raw_{n}':float(v) for n,v in zip(STATE_NAMES,end)})
        row.update({f'par_{n}':float(v) for n,v in zip(PARAM_NAMES,par)})
        self.records.append(row)
        self.solver_warnings.extend(dict(k=k,category=w.category.__name__,message=str(w.message)) for w in ws)
        if not success or not np.all(np.isfinite(end)):raise RuntimeError(f'Failed integration k={k}: {info["message"]}')
        return end,float(grid[-1])
    def _validation_project(self,y):
        raw=y.copy();o=self.options['clip'];skip={3} if o=='without_product' else {9} if o=='without_viscosity' else {3,9} if o=='without_product_viscosity' else set()
        if o!='none':
            for j in range(31):
                if j not in skip and y[j]<=0:y[j]=.001
        self.records[-1].update({f'post_{n}':float(v) for n,v in zip(STATE_NAMES,y)})
        self.records[-1]['floor_count']=int(np.count_nonzero(raw!=y));self.records[-1]['raw_nonpositive_first31']=int(np.sum(raw[:31]<=0))
        return y
    def _validation_do_floor(self,d):
        new=1 if self.options['clip']!='none' and d<2 else d
        self.records[-1]['post_DO2']=float(new);self.records[-1]['do_reset']=int(new!=d);return new

def run_batch(seed,options,max_steps=N,output=True):
    name=options['name'];dest=OUT/'trajectories'/f'{name}_{seed}';summary_file=dest/'summary.json'
    if output and summary_file.exists():return json.loads(summary_file.read_text())
    dest.mkdir(parents=True,exist_ok=True);env=ValidationEnv(options);env.random_seed_ref=seed;np.random.seed(seed)
    _,batch=env.reset();rows=[];failure=None;tic=time.perf_counter();initial_mass=env.x0.P*env.x0.V/1000
    for k in range(1,min(max_steps,N)+1):
        query=k*(12 if options['recipe_time']=='minutes' else DT);values=env.recipe_combo.get_values_dict_at(query)
        if options.get('discharge_zero'):values['discharge']=0.
        try:
            _,batch,reward,done=env.step(k,batch,*[values[key] for key in ['Fs','Foil','Fg','pressure','discharge','Fw','Fpaa']])
            rec=env.records[-1];p=float(batch.P.y[k-1]);v=float(batch.V.y[k-1]);H=rec['post_Hplus']
            row=dict(seed=seed,variant=name,k=k,time_h=k*DT,recipe_query_time=query,product_g_L=p,biomass_g_L=float(batch.X.y[k-1]),substrate_g_L=float(batch.S.y[k-1]),volume_L=v,terminal_stock_kg=p*v/1000,reward_kg=float(reward),done=done,pH=float(-np.log10(H)),temperature_K=float(batch.T.y[k-1]),viscosity=rec['post_Viscosity'],raw_viscosity=rec['raw_Viscosity'],raw_product=rec['raw_P'])
            for n in ['Fs','Foil','Fg','Fw','Fpaa','Fa','Fb','Fc','Fh','RPM','pressure','discharge']:row[n]=float(getattr(batch,n).y[k-1])
            rows.append(row)
            if k%250==0:
                print(name,seed,k,'P',p,flush=True)
                if output:save_csv(dest/'partial_states_controls.csv',rows)
        except Exception as exc:
            failure=dict(k=k,error=repr(exc),traceback=traceback.format_exc(),rhs_context=env.failure_context);break
    raw=env.records
    summary=dict(seed=seed,variant=name,options=options,completed_steps=len(rows),attempted_intervals=len(raw),full_batch=bool(rows and rows[-1]['done'] and not failure),failure=failure,seconds=time.perf_counter()-tic,integrated_duration_h=math.fsum(r['solver_duration'] for r in raw),rhs_evaluations=sum(r['nfev'] for r in raw),solver_warnings=len(env.solver_warnings),rhs_input_mutation_calls_intercepted=env.rhs_mutation_calls,initial_mass_kg=initial_mass,negative_raw_product_intervals=sum(r['raw_P']<0 for r in raw),zero_raw_product_intervals=sum(r['raw_P']==0 for r in raw),negative_raw_viscosity_intervals=sum(r['raw_Viscosity']<0 for r in raw),min_raw_viscosity=min((r['raw_Viscosity'] for r in raw),default=None),floor_value_count=sum(r.get('floor_count',0) for r in raw),do_resets=sum(r.get('do_reset',0) for r in raw))
    if rows:
        summary.update(terminal_product_g_L=rows[-1]['product_g_L'],terminal_stock_kg=rows[-1]['terminal_stock_kg'],reward_sum_kg=sum(r['reward_kg'] for r in rows),removed_product_kg=-sum(r['discharge']*r['product_g_L']*DT/1000 for r in rows),min_wrapped_substrate_g_L=min(r['substrate_g_L'] for r in rows))
        summary['reward_accounting_error_kg']=summary['reward_sum_kg']-summary['terminal_stock_kg']-summary['removed_product_kg']
    if output:
        save_csv(dest/'states_controls.csv',rows);save_csv(dest/'raw_intervals.csv',raw);save_csv(dest/'warnings.csv',env.solver_warnings);dump(summary_file,summary)
    return summary

def write_compat_source():
    import difflib
    d=ROOT/'compat/pensim_validation';d.mkdir(parents=True,exist_ok=True)
    (d/'peni_env_setup_validation.py').write_text(COMPAT_SOURCE,encoding='utf8')
    (OUT/'audit/compatibility.patch').write_text(''.join(difflib.unified_diff(ORIGINAL_SOURCE.splitlines(True),COMPAT_SOURCE.splitlines(True),fromfile='frozen/PenSimPy/peni_env_setup.py',tofile='compat/pensim_validation/peni_env_setup_validation.py')),encoding='utf8')
