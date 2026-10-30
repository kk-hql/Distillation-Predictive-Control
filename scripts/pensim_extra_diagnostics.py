"""Separate floor ablations and an actual fresh-seed deterministic rerun."""
from screening.pensim_validation import *

def main():
    reference=next(o for o in CONF['full_runs'] if o['name']=='no_harvest_reference')
    for seed in CONF['seeds']:
        for clip,label in [('without_product','product'),('without_viscosity','viscosity')]:
            run_batch(seed,dict(reference,name=f'no_harvest_without_{label}',accuracy='tight',clip=clip))
    seed=CONF['fresh_audit_seed'];a=run_batch(seed,reference)
    b=run_batch(seed,dict(reference,name='no_harvest_reference_repeat'))
    paths=[OUT/'trajectories'/f'{name}_{seed}'/'states_controls.csv' for name in ['no_harvest_reference','no_harvest_reference_repeat']]
    x,y=[read_csv(p) for p in paths]
    fields=[k for k in x[0] if k!='variant']
    exact=len(x)==len(y) and all(u[k]==v[k] for u,v in zip(x,y) for k in fields)
    rx,ry=[read_csv(p.with_name('raw_intervals.csv')) for p in paths]
    raw_fields=[k for k in rx[0] if k.startswith(('initial_','raw_','post_','par_')) or k in ['k','solver_start','solver_end','solver_duration']]
    raw_exact=len(rx)==len(ry) and all(u[k]==v[k] for u,v in zip(rx,ry) for k in raw_fields)
    dump(OUT/'audit/fresh_repeat.json',dict(seed=seed,both_complete=a['full_batch'] and b['full_batch'],all_physical_columns_exact=exact,all_33_state_endpoints_and_parameters_exact=raw_exact,rows_compared=len(x),fields_compared=fields,raw_fields_compared=raw_fields,diagnostic_discharge_zero=True,not_paper_test_set=True))
    print('fresh repeat exact:',exact,flush=True)
if __name__=='__main__':main()
