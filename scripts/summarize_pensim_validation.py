"""Build auditable tables from recorded numerical experiments (including failures)."""
from screening.pensim_validation import *
import ast

def main():
    runs=[json.loads(p.read_text()) for p in sorted((OUT/'trajectories').glob('*/summary.json'))]
    fields=['seed','variant','completed_steps','attempted_intervals','full_batch','integrated_duration_h','terminal_product_g_L','terminal_stock_kg','reward_sum_kg','removed_product_kg','min_wrapped_substrate_g_L','negative_raw_product_intervals','zero_raw_product_intervals','negative_raw_viscosity_intervals','min_raw_viscosity','floor_value_count','do_resets','rhs_input_mutation_calls_intercepted','rhs_evaluations','solver_warnings','seconds','reward_accounting_error_kg']
    save_csv(OUT/'batch_summary.csv',[dict(**{k:s.get(k) for k in fields},failure_k=s['failure']['k'] if s['failure'] else None,failure=s['failure']['error'] if s['failure'] else '',recipe_time=s['options']['recipe_time'],clip=s['options']['clip'],zero_discharge=s['options'].get('discharge_zero',False),accuracy=s['options']['accuracy'],protected_rhs=s['options'].get('protect_rhs',s['variant']!='legacy_replay')) for s in runs])
    comparisons=[]
    for seed in CONF['seeds']:
        lookup={s['variant']:s for s in runs if s['seed']==seed}
        for name,base in [('clock_only_fixed','legacy_replay'),('no_harvest_tight','no_harvest_reference'),('no_harvest_without_product','no_harvest_tight'),('no_harvest_without_viscosity','no_harvest_tight'),('no_harvest_without_product_viscosity','no_harvest_tight')]:
            a,b=lookup[name],lookup[base];ra=read_csv(OUT/'trajectories'/f'{name}_{seed}'/'states_controls.csv');rb=read_csv(OUT/'trajectories'/f'{base}_{seed}'/'states_controls.csv');n=min(len(ra),len(rb))
            comparisons.append(dict(seed=seed,variant=name,baseline=base,both_complete=a['full_batch'] and b['full_batch'],compared_steps=n,P_change_g_L=a['terminal_product_g_L']-b['terminal_product_g_L'],P_change_percent=100*(a['terminal_product_g_L']/b['terminal_product_g_L']-1),stock_change_kg=a['terminal_stock_kg']-b['terminal_stock_kg'],stock_change_percent=100*(a['terminal_stock_kg']/b['terminal_stock_kg']-1),max_trajectory_P_abs_difference=max(abs(float(x['product_g_L'])-float(y['product_g_L'])) for x,y in zip(ra,rb)),max_trajectory_X_abs_difference=max(abs(float(x['biomass_g_L'])-float(y['biomass_g_L'])) for x,y in zip(ra,rb)),max_trajectory_S_abs_difference=max(abs(float(x['substrate_g_L'])-float(y['substrate_g_L'])) for x,y in zip(ra,rb))))
    save_csv(OUT/'paired_differences.csv',comparisons)
    old_checks=[]
    for seed in CONF['seeds']:
        old=read_csv(ROOT/f'results/environment_screening_2026/candidate_c_pensimpy/recipe_{seed}.csv');new=read_csv(OUT/f'trajectories/legacy_replay_{seed}/states_controls.csv')
        for old_key,new_key in [('product','product_g_L'),('biomass','biomass_g_L'),('substrate','substrate_g_L'),('volume','volume_L'),('reward','reward_kg')]:
            old_checks.append(dict(seed=seed,old_field=old_key,new_field=new_key,rows_compared=min(len(old),len(new)),max_abs_difference=max(abs(float(a[old_key])-float(b[new_key])) for a,b in zip(old,new)),equal_length=len(old)==len(new)))
    save_csv(OUT/'audit/legacy_full_replay.csv',old_checks)
    clocks=[]
    for k in range(1,N+1):
        g=np.arange((k-1)*DT,k*DT+.005,.005);e=exact_grid(k)
        clocks.append(dict(k=k,nominal_start_h=e[0],nominal_end_h=e[-1],legacy_start_h=g[0],legacy_end_h=g[-1],legacy_duration_h=g[-1]-g[0],exact_start_h=e[0],exact_end_h=e[-1],exact_duration_h=e[-1]-e[0],native_requested_end_h=k*DT+.005))
    save_csv(OUT/'clock_intervals.csv',clocks)
    cpp=[];local=[]
    for seed in CONF['seeds']:
        local+=read_csv(OUT/'solver_checks'/f'local_solver_comparison_{seed}.csv')
        cpp+=read_csv(OUT/'solver_checks'/f'cpp_semantics_and_input_mutation_{seed}.csv')
    save_csv(OUT/'solver_checks/local_all.csv',local);save_csv(OUT/'solver_checks/cpp_semantics_all.csv',cpp)
    sol=[json.loads(p.read_text()) for p in sorted((OUT/'solver_checks').glob('fixed_forcing_*.json'))];save_csv(OUT/'solver_comparison.csv',sol)
    source=ROOT/'vendor/PenSimPy/pensimpy/ode/indpensim_ode_py.py';tree=ast.parse(source.read_text());eq=[];const=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.Assign):continue
        for target in node.targets:
            if isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id=='dy' and isinstance(target.slice,ast.Constant):
                j=target.slice.value;eq.append(dict(index=j,state=STATE_NAMES[j],line=node.lineno,expression=ast.unparse(node.value)))
            if node.lineno<125 and isinstance(target,ast.Name):const.append(dict(name=target.id,line=node.lineno,source_value=ast.unparse(node.value),unit='not exhaustively documented in original source; dimensional validation pending'))
    save_csv(OUT/'ode_equations.csv',sorted(eq,key=lambda x:x['index']));save_csv(OUT/'source_parameters.csv',const)
    first=read_csv(OUT/'trajectories/no_harvest_reference_5101/raw_intervals.csv')[0]
    save_csv(OUT/'initial_conditions_5101.csv',[dict(index=j,state=n,value=first[f'initial_{n}']) for j,n in enumerate(STATE_NAMES)])
    save_csv(OUT/'runtime_parameter_mapping.csv',[dict(index=j,name=n,first_interval_5101=first[f'par_{n}']) for j,n in enumerate(PARAM_NAMES)])
    paper=(OUT/'paper/model_correspondence.md').read_text(encoding='utf8');table=[]
    for line in paper.splitlines():
        if line.startswith('|') and not line.startswith('|---'):
            cells=[x.strip() for x in line.strip('|').split('|')]
            if cells[0]!='项目':table.append(dict(zip(['item','paper_evidence','implementation','classification'],cells)))
    save_csv(OUT/'paper/model_correspondence.csv',table)
    dump(OUT/'audit/experiment_counts.json',dict(batch_runs=len(runs),completed_batches=sum(s['full_batch'] for s in runs),failed_prefixes=sum(not s['full_batch'] for s in runs),full_fixed_forcing_replays=len(sol),fixed_forcing_all_pass=all(s.get('numerical_gate',False) for s in sol),local_solver_cases=len(local),local_all_success=all(r['success']=='True' for r in local),native_cpp_executed=False,expert_optimization_steps=0,TD3_training_steps=0))
    print(json.dumps(comparisons,indent=2));print('Counts:',(OUT/'audit/experiment_counts.json').read_text())
if __name__=='__main__':main()
