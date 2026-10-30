"""Numerical cross-checks under identical recorded forcing; no controller optimization."""
from screening.pensim_validation import *
import argparse
def project_legacy(y):
    z=y.copy();z[:31]=np.where(z[:31]<=0,.001,z[:31]);z[1]=1 if z[1]<2 else z[1];return z
def integrate_record(y,par,k,method,rtol,atol):
    grid=exact_grid(k);tic=time.perf_counter()
    def rhs(t,z):
        if time.perf_counter()-tic>5:raise TimeoutError('independent solver interval >5s')
        return ORIGINAL_RHS(t,np.asarray(z).copy(),par)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always')
        if method=='odeint_lsoda':
            sol,info=odeint(lambda t,z:rhs(t,z),y,grid,tfirst=True,full_output=True,rtol=rtol,atol=atol,mxstep=10000);success=info['message']=='Integration successful.';yn=sol[-1];nfev=int(info['nfe'][-1])
        else:
            r=solve_ivp(rhs,(grid[0],grid[-1]),y,method=method,t_eval=[grid[-1]],rtol=rtol,atol=atol);success=r.success;yn=r.y[:,-1];nfev=r.nfev
    if not success:raise RuntimeError('solver did not finish')
    return yn,dict(nfev=nfev,seconds=time.perf_counter()-tic,warnings=len(ws))
def replay(seed,variant='no_harvest_reference'):
    dest=OUT/'solver_checks';dest.mkdir(exist_ok=True);raw=read_csv(OUT/'trajectories'/f'{variant}_{seed}'/'raw_intervals.csv');ref_summary=json.loads((OUT/'trajectories'/f'{variant}_{seed}'/'summary.json').read_text());assert ref_summary['full_batch']
    scales=np.array(CONF['state_scales']);summaries=[]
    for label,method,rtol,atol in [('LSODA_tight','odeint_lsoda',1e-8,1e-10),('LSODA_reference','odeint_lsoda',1e-10,1e-12),('BDF_tight','BDF',1e-8,1e-10)]:
        file=dest/f'fixed_forcing_{label}_{seed}.csv';sumfile=dest/f'fixed_forcing_{label}_{seed}.json'
        if sumfile.exists():summaries.append(json.loads(sumfile.read_text()));continue
        y=np.array([float(raw[0][f'initial_{n}']) for n in STATE_NAMES]);rows=[];failure=None;tic=time.perf_counter()
        for i,r in enumerate(raw):
            k=int(r['k']);p=np.array([float(r[f'par_{n}']) for n in PARAM_NAMES]);y[31:]=0
            try:
                yn,info=integrate_record(y,p,k,method,rtol,atol);y=project_legacy(yn)
                expected=np.array([float(r[f'post_{n}']) for n in STATE_NAMES]);err=np.abs(y-expected);row=dict(k=k,time_h=k*DT,normalized_max_error=float(np.max(err/scales)),product_g_L=y[3],stock_kg=y[3]*y[4]/1000,reference_product_g_L=expected[3],reference_stock_kg=expected[3]*expected[4]/1000,**info,**{f'state_{n}':v for n,v in zip(STATE_NAMES,y)});rows.append(row)
            except Exception as exc:failure=dict(k=k,error=repr(exc));break
        s=dict(seed=seed,label=label,forcing_variant=variant,steps=len(rows),full_batch=len(rows)==N and not failure,failure=failure,seconds=time.perf_counter()-tic,rtol=rtol,atol=atol,normalized_max_error=max((r['normalized_max_error'] for r in rows),default=None))
        if rows:
            z=rows[-1];s.update(terminal_product_g_L=z['product_g_L'],terminal_stock_kg=z['stock_kg'],terminal_P_relative_error=abs(z['product_g_L']-z['reference_product_g_L'])/max(abs(z['reference_product_g_L']),1e-12),terminal_M_relative_error=abs(z['stock_kg']-z['reference_stock_kg'])/max(abs(z['reference_stock_kg']),1e-12))
            s['numerical_gate']=s['full_batch'] and s['terminal_P_relative_error']<=.001 and s['terminal_M_relative_error']<=.001 and s['normalized_max_error']<=.005
        save_csv(file,rows);dump(sumfile,s);summaries.append(s);print(s,flush=True)
    locals=[];semantics=[]
    for k in CONF['independent_solver']['checkpoints']:
        r=raw[k-1];y=np.array([float(r[f'initial_{n}']) for n in STATE_NAMES]);p=np.array([float(r[f'par_{n}']) for n in PARAM_NAMES])
        ref,_=integrate_record(y,p,k,'odeint_lsoda',1e-11,1e-13)
        for method in ['LSODA','BDF','Radau']:
            try:
                yn,info=integrate_record(y,p,k,method,1e-8,1e-10);locals.append(dict(seed=seed,k=k,method=method,normalized_error=float(np.max(np.abs(yn-ref)/scales)),P_error=float(yn[3]-ref[3]),**info,success=True))
            except Exception as exc:locals.append(dict(seed=seed,k=k,method=method,success=False,error=repr(exc)))
        t=(k-1)*DT;a0=y[11];Fw=p[14];sig=1/(1+math.exp(-.001*(t-1)))/(1+math.exp(-.0001*(t-250)))
        python_visc=3*a0**(1/3)*sig-.005*Fw;cpp_visc=3*(a0**0)*sig-.005*Fw
        z=y.copy();z[6]=10**-7.5;before=z.copy();_ = ORIGINAL_RHS(t,z,p)
        semantics.append(dict(seed=seed,k=k,a0=a0,Fw=Fw,python_dviscosity=python_visc,cpp_integer_division_dviscosity=cpp_visc,difference=cpp_visc-python_visc,Hplus_input_before=before[6],Hplus_input_after=z[6],rhs_mutates_input=not np.array_equal(z,before),cpp_execution=False))
    save_csv(dest/f'local_solver_comparison_{seed}.csv',locals);save_csv(dest/f'cpp_semantics_and_input_mutation_{seed}.csv',semantics)
    dump(dest/f'summary_{seed}.json',dict(full=summaries,local_cases=len(locals),native_cpp_executed=False))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();replay(a.seed)
if __name__=='__main__':main()
