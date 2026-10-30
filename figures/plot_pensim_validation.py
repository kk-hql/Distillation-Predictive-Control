"""Adapt basic.line to actual PenSim diagnostics; no RL or synthetic trajectories."""
from screening.pensim_validation import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _utils import plot_utils as pu
pu.setup_style();C=pu.PALETTE
FIG=OUT/'figures'

def data(name,seed=5101,raw=False):
    p=OUT/'trajectories'/f'{name}_{seed}'/('raw_intervals.csv' if raw else 'states_controls.csv')
    return read_csv(p),p
def vec(rows,key):return np.array([float(r[key]) for r in rows])
def style(ax,xlabel='Nominal batch time (h)'):
    ax.set_xlabel(xlabel);ax.grid(alpha=.18,linestyle='--');ax.spines[['top','right']].set_visible(False)
def trace(ax,rows,key,label,color=0,step=False,**kw):
    ax.plot(vec(rows,'time_h'),vec(rows,key),label=label,color=C[color%len(C)],lw=1.6,drawstyle='steps-post' if step else 'default',**kw)
def save(fig,name,paths,caption):
    FIG.mkdir(parents=True,exist_ok=True);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(FIG/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    dump(FIG/f'{name}.sources.json',dict(paths=[str(p.relative_to(ROOT)) for p in paths],caption=caption,template='basic.line adapted from figures/plot_screening.py and _utils/plot_utils.py',uncertainty='none; diagnostic seeds, not trained policies'))
    plt.close(fig)

def main():
    r=read_csv(OUT/'clock_intervals.csv');fig,ax=plt.subplots(2,1,figsize=(8,6.4));x=vec(r,'nominal_end_h')
    ax[0].plot(x,np.cumsum(vec(r,'legacy_duration_h'))-x,label='Original arange grid',color=C[0]);ax[0].plot(x,np.cumsum(vec(r,'exact_duration_h'))-x,label='Exact endpoints',color=C[1]);ax[0].set_ylabel('Summed duration excess (h)');ax[0].legend(frameon=False)
    paths=[OUT/'clock_intervals.csv']
    for i,seed in enumerate(CONF['seeds']):
        a,p=data('legacy_replay',seed);b,q=data('clock_only_fixed',seed);paths +=[p,q];ax[1].plot(vec(a,'time_h'),vec(b,'product_g_L')-vec(a,'product_g_L'),label=f'Seed {seed}',color=C[i])
    ax[1].set_ylabel('Clock-fixed minus original P (g/L)');ax[1].legend(frameon=False)
    for a in ax:style(a)
    save(fig,'01_clock_and_product',paths,'Duration sum measures requested horizons, including overlaps, not a coherent 231.905h wallclock trajectory. Product comparison retains the old minute-query recipe to isolate the clock; no pH mutation branch occurred in either paired run.')
    variants=[('legacy_replay','Old minute query',0),('clock_only_fixed','Minute query; exact clock',1),('source_hours_fixed','Source hour query; failed prefix',2),('no_harvest_reference','Hour query; discharge=0 diagnostic',3)]
    fig,axes=plt.subplots(3,1,figsize=(8,8.4),sharex=True);paths=[]
    for name,label,color in variants:
        a,p=data(name);paths.append(p)
        for ax,key in zip(axes,['product_g_L','biomass_g_L','substrate_g_L']):trace(ax,a,key,label,color)
        axes[0].scatter(float(a[-1]['time_h']),float(a[-1]['product_g_L']),marker='x' if name=='source_hours_fixed' else 'o',s=30,color=C[color],zorder=6)
    for ax,label in zip(axes,['Product P (g/L)','Biomass X (g/L)','Substrate S (g/L)']):ax.set_ylabel(label);style(ax)
    axes[0].legend(frameon=False,fontsize=8,ncol=2)
    save(fig,'02_recipe_and_clock_diagnostics',paths,'Seed5101; changing recipe units or disabling discharge changes the control scenario, not algorithm performance. Failed hour-query trajectory stops at its last valid sample. No extrapolation.')
    fig,axes=plt.subplots(3,1,figsize=(8,8.4),sharex=True);paths=[]
    for i,seed in enumerate([5101,5102,5103]):
        a,p=data('no_harvest_reference',seed);paths.append(p)
        for ax,key in zip(axes,['product_g_L','biomass_g_L','substrate_g_L']):trace(ax,a,key,f'Seed {seed}',i)
    for ax,label in zip(axes,['Product P (g/L)','Biomass X (g/L)','Substrate S (g/L)']):ax.set_ylabel(label);style(ax)
    axes[0].legend(frameon=False,ncol=3,fontsize=9)
    save(fig,'03_production_no_discharge',paths,'Three complete230h exact-clock LSODA reference batches; hour recipe except discharge fixed0. Physical validation and paper parity are not established by numerical completion.')
    fig,axes=plt.subplots(4,2,figsize=(10,10.5),sharex=True);a,p=data('no_harvest_reference');b,q=data('source_hours_fixed')
    fields=[(['Fs'],'Sugar feed (L/h)'),(['Foil'],'Oil feed (L/h)'),(['Fg'],'Aeration (source units)'),(['pressure'],'Back pressure (bar)'),(['Fw'],'Water feed (L/h)'),(['discharge'],'Signed discharge (source units)'),(['Fa','Fb'],'Acid / base flow (L/h)'),(['Fc','Fh'],'Cooling / heating flow (L/h)')]
    for ax,(keys,label) in zip(axes.flat,fields):
        for j,key in enumerate(keys):trace(ax,a,key,key, j,step=True)
        if keys==['discharge']:trace(ax,b,'discharge','Hour recipe; failed prefix',2,step=True)
        ax.set_ylabel(label);style(ax);ax.legend(frameon=False,fontsize=8)
    save(fig,'04_executed_inputs',[p,q],'Actual inputs after original regulatory controllers, seed5101. Baseline is no-discharge diagnostic; source discharge prefix is shown explicitly. Discharge and aeration dimensional inconsistencies remain open.')
    fig,axes=plt.subplots(2,2,figsize=(10,7.4));paths=[]
    for i,(name,label) in enumerate([('source_hours_fixed','Source hour recipe; failed prefix'),('no_harvest_reference','Discharge=0 diagnostic')]):
        a,p=data(name);paths.append(p)
        for ax,key in zip(axes.flat,['volume_L','discharge','pH','temperature_K']):trace(ax,a,key,label,i,step=key=='discharge')
    for ax,label in zip(axes.flat,['Liquid volume (L)','Signed discharge (source units)','pH','Temperature (K)']):ax.set_ylabel(label);style(ax)
    axes[0,0].legend(frameon=False,fontsize=8);axes[1,0].set_xlim(125,136);axes[1,1].set_xlim(125,136)
    save(fig,'05_hour_recipe_failure',paths,'Seed5101 source-hour recipe failure near135h. Last valid states only; zoomed pH/T panels125–136h. Low volume and regulatory deterioration are associated diagnostics, not a proof of unique root cause.')
    fig,axes=plt.subplots(3,1,figsize=(8,8.8));a,p=data('no_harvest_tight');b,q=data('no_harvest_without_viscosity');d,s=data('no_harvest_without_product');paths=[p,q,s]
    trace(axes[0],a,'viscosity','Legacy floor',0);trace(axes[0],a,'raw_viscosity','Raw endpoint before floor',1);trace(axes[0],b,'viscosity','No viscosity floor',2);axes[0].axhline(0,color='.5',ls='--',lw=.7);axes[0].set_ylabel('Viscosity (source units)');axes[0].legend(frameon=False,fontsize=8)
    trace(axes[1],a,'product_g_L','Legacy product floor',0);trace(axes[1],d,'product_g_L','No product floor',2);axes[1].set_xlim(0,10);axes[1].set_ylim(-.00005,.0012);axes[1].set_ylabel('Early product P (g/L)');axes[1].legend(frameon=False,fontsize=8)
    pairs=read_csv(OUT/'paired_differences.csv');labels=['Product','Viscosity','Both'];vnames=['no_harvest_without_product','no_harvest_without_viscosity','no_harvest_without_product_viscosity']
    for i,seed in enumerate(CONF['seeds']):
        yy=[float(next(r['P_change_percent'] for r in pairs if r['variant']==v and int(r['seed'])==seed)) for v in vnames];axes[2].bar(np.arange(3)+i*.3,yy,.28,label=f'Seed {seed}',color=C[i])
    axes[2].set_xticks(np.arange(3)+.15,labels);axes[2].set_ylabel('Terminal P change (%)');axes[2].legend(frameon=False,fontsize=8)
    for ax in axes:style(ax)
    axes[2].set_xlabel('Removed endpoint floor (diagnostic only)');paths.append(OUT/'paired_differences.csv')
    save(fig,'06_floor_sensitivity',paths,'No-discharge hour-recipe diagnostic. Raw P=0 is raised to.001g/L; sustained negative raw viscosity persists without floor and is not cured by tighter tolerance. Small yield impact in these cases does not validate negative viscosity or authorize changing model physics.')
    fig,axes=plt.subplots(3,1,figsize=(8,8.6));paths=[]
    for i,seed in enumerate(CONF['seeds']):
        for j,label in enumerate(['LSODA_tight','BDF_tight']):
            p=OUT/'solver_checks'/f'fixed_forcing_{label}_{seed}.csv';a=read_csv(p);paths.append(p);axes[i].semilogy(vec(a,'time_h'),np.maximum(vec(a,'normalized_max_error'),1e-16),label=label,color=C[j])
        axes[i].axhline(.005,color='.5',ls='--',lw=1,label='Registered limit');axes[i].set_ylabel(f'Seed {seed}\nMax normalized error');style(axes[i]);axes[i].legend(frameon=False,fontsize=8,ncol=3)
    p=OUT/'solver_checks/local_all.csv';a=read_csv(p);paths.append(p)
    for j,label in enumerate(['LSODA','BDF','Radau']):
        rr=[r for r in a if r['method']==label and r['success']=='True'];axes[2].semilogy([int(r['k'])*DT for r in rr],[max(float(r['normalized_error']),1e-16) for r in rr],'o',ms=4,label=label,color=C[j],alpha=.8)
    axes[2].axhline(.005,color='.5',ls='--',lw=1);axes[2].set_ylabel('Local endpoint error');axes[2].legend(frameon=False,fontsize=8,ncol=3);style(axes[2])
    save(fig,'07_solver_convergence',paths,'Identical recorded forcing and pure RHS input callback, no-discharge case. Full replays compare with LSODA reference;42 local method/seed/checkpoint cases use a tighter local LSODA reference. This is not a native C++ parity test.')
    fig,ax=plt.subplots(figsize=(8,4.8));p=OUT/'solver_checks/cpp_semantics_all.csv';a=read_csv(p)
    for j,key in enumerate(['python_dviscosity','cpp_integer_division_dviscosity']):
        rr=[r for r in a if int(r['seed'])==5101];ax.plot([int(r['k'])*DT for r in rr],vec(rr,key),'o-',label='Python exponent 1/3' if j==0 else 'C++ integer exponent 0',color=C[j])
    ax.set_ylabel('Viscosity derivative (source units/h)');style(ax);ax.legend(frameon=False,fontsize=9)
    save(fig,'08_cpp_source_semantics',[p],'Static expression evaluation on captured states only; C++ was not compiled or run. Integer1/3 evaluates to0 in C++, proving a source equation discrepancy independently of integrator choice.')
    dump(OUT/'figure_manifest.json',dict(png=[str(p.relative_to(ROOT)) for p in sorted(FIG.glob('*.png'))],pdf=[str(p.relative_to(ROOT)) for p in sorted(FIG.glob('*.pdf'))]))
if __name__=='__main__':main()
