"""Adapted basic.line: actual CSV only; deterministic curves have no invented bands.

Native width 8 inches, intended report width 180 mm: scale .886, 11 pt -> 9.75 pt.
Multistate panels separate units. Headroom/scatter panels are requested custom
data views, without unsupported fitted regressions or sampling distributions.
"""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from _utils import plot_utils as pu
from screening.core import ROOT,OUT,CONFIG,folder,dump,csvwrite
pu.setup_style()
PALETTE=pu.PALETTE;COLORS=pu.COLORS
METHODS=['MFAPC','optimized_recipe','nominal_NMPC','constant']
LABELS={'MFAPC':'MFAPC','optimized_recipe':'Optimized recipe','nominal_NMPC':'Nominal NMPC','constant':'Constant inputs'}
markers=['o','s','^','D']
def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def style(ax):
    ax.grid(alpha=.12,linestyle='--',color=COLORS['grid']);ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
def line(ax,x,series,ylabel,xlabel='Time (model units)',extreme=False,stds=None,step=False):
    vals=np.concatenate(list(series.values()));span=max(np.ptp(vals),1e-6)
    ax.axhspan(vals.min()-.03*span,vals.max()+.03*span,alpha=.02,color=PALETTE[0],zorder=0)
    for i,(name,y) in enumerate(series.items()):
        is_ours=name=='MFAPC'
        if stds is not None:
            noise=stds[name]
            for layer,alpha in enumerate([.15,.08,.03]):
                ax.fill_between(x,y-noise*(1-layer*.2),y+noise*(1-layer*.2),alpha=alpha,color=PALETTE[i],linewidth=0)
        ax.plot(x,y,f'{markers[i%4]}-',color=PALETTE[i%len(PALETTE)],linewidth=2.5 if is_ours else 1.8,markersize=7 if is_ours else 5,markevery=max(1,len(x)//10),markeredgecolor='white',markeredgewidth=1.2,label=LABELS.get(name,name),zorder=3,drawstyle='steps-post' if step else 'default')
        if extreme:
            max_idx=np.argmax(y)
            ax.scatter(x[max_idx],y[max_idx],s=120 if is_ours else 80,color=PALETTE[i],edgecolor='white',linewidth=2,zorder=4,marker='*')
    ax.set_xlabel(xlabel,fontsize=11);ax.set_ylabel(ylabel,fontsize=11);style(ax)
def save(fig,path,sources,caption):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(path.with_suffix('.'+ext),dpi=300,bbox_inches='tight')
    dump(path.with_suffix('.sources.json'),dict(sources=[str(Path(p).relative_to(ROOT)) for p in sources],caption=caption,ci='none: deterministic scenarios, not independent training seeds',template='basic.line adapted; custom scatter where stated'))
    plt.close(fig)

def plot(name):
    dest=folder(name);figdir=dest/'figures';c=CONFIG[name];m=len(c['x0']);basefiles=[dest/'trajectories'/f'development_0_{method}.csv' for method in METHODS];tra={method:read(path) for method,path in zip(METHODS,basefiles)}
    xx=np.arange(c['steps']+1)*c['duration']/c['steps']
    state_labels=['Biomass c_x','Nitrate c_N','Product c_q'] if name=='photo' else ['State y1','Product y2']
    fig,axes=plt.subplots(m,1,figsize=(8,2.7*m),sharex=True)
    for j,ax in enumerate(np.atleast_1d(axes)):
        series={method:np.r_[[float(r[f'x{j}']) for r in tra[method]],float(tra[method][-1][f'next_x{j}'])] for method in METHODS}
        line(ax,xx,series,state_labels[j]+'\n(model units)',extreme=j==m-1)
        ax.set_title(f'({chr(97+j)}) {state_labels[j]}',loc='left',fontsize=11)
    axes[0].legend(frameon=False,ncol=2,fontsize=9)
    save(fig,figdir/'01_states',basefiles,'Nominal development case, all four frozen nonlearning baselines; no trained TD3 exists.')
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True)
    for j,ax in enumerate(axes):
        series={method:np.r_[[float(r[f'u{j}']) for r in tra[method]],float(tra[method][-1][f'u{j}'])] for method in METHODS}
        line(ax,xx,series,(['Light I','Nitrate feed F_N'] if name=='photo' else ['U1','U2'])[j]+'\n(model units)',step=True)
        span=c['high'][j]-c['low'][j];ax.set_ylim(c['low'][j]-.03*span,c['high'][j]+.03*span)
    axes[0].legend(frameon=False,ncol=2,fontsize=9)
    save(fig,figdir/'02_inputs',basefiles,'Actual executed inputs after the common resource/actuator projection; samples are zero-order held.')
    rows=read(dest/'expert_baselines.csv');validation=[r for r in rows if r['split']=='validation'];scens=sorted(set(r['scenario'] for r in validation));fig,ax=plt.subplots(figsize=(8,5))
    series={method:np.array([float(next(r['product'] for r in validation if r['scenario']==sc and r['method']==method)) for sc in scens]) for method in METHODS}
    line(ax,np.arange(1,len(scens)+1),series,'Terminal product (model units)','Validation scenario');ax.set_xticks(np.arange(1,len(scens)+1));ax.legend(frameon=False,ncol=2,fontsize=9)
    save(fig,figdir/'03_validation_yield',[dest/'expert_baselines.csv'],'Six deterministic validation conditions. Connecting lines guide comparisons; these are not six training seeds.')
    candidates=read(dest/'residual_headroom.csv');ss=read(dest/'headroom_states.csv');fig,ax=plt.subplots(figsize=(8,5))
    for i,sc in enumerate(sorted(set(r['scenario'] for r in ss))):
        sub=[r for r in ss if r['scenario']==sc];x=np.array([float(r['state_step']) for r in sub])/c['steps']*c['duration'];y=np.array([float(r['best_valid_gain_pct']) for r in sub])
        line(ax,x,{sc:y},'Terminal product improvement (%)',extreme=False)
        # Distinguish the three scenario sequences while retaining template line/marker style.
        ax.lines[-1].set_color(PALETTE[i]);ax.lines[-1].set_marker(markers[i])
    ax.axhline(3,color='0.4',linestyle='--',linewidth=1.2,label='Admission threshold 3%');ax.legend(frameon=False,fontsize=9);ax.set_ylim(min(-.2,min(float(r['best_valid_gain_pct']) for r in ss)-.1),max(3.3,max(float(r['best_valid_gain_pct']) for r in ss)+.2))
    save(fig,figdir/'04_headroom',[dest/'headroom_states.csv',dest/'residual_headroom.csv'],'Best sampled cost-qualified complete-tail improvement, an offline optimistic diagnostic, not an online policy.')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for i,method in enumerate(METHODS):
        rr=[r for r in validation if r['method']==method];y=np.array([float(r['product']) for r in rr])
        for j,field in enumerate(['resource1','tv_normalized']):
            axes[j].scatter([float(r[field]) for r in rr],y,s=48,color=PALETTE[i],edgecolor='white',marker=markers[i],linewidth=.8,label=LABELS[method],alpha=.85)
            axes[j].set_xlabel('Integrated input 2 (model units)' if j==0 else 'Normalized input TV',fontsize=11);axes[j].set_ylabel('Terminal product',fontsize=11);style(axes[j])
    axes[0].legend(frameon=False,fontsize=8);save(fig,figdir/'05_tradeoff',[dest/'expert_baselines.csv'],'All six validation conditions per method; custom scatter, no invented fit or confidence interval.')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for j,block in enumerate([1,5]):
        rr=[r for r in candidates if int(r['block'])==block];gain=np.array([float(r['gain_pct']) for r in rr]);ok=np.array([r['qualified_cost']=='True' for r in rr]);color=np.where(ok,PALETTE[0],PALETTE[2])
        axes[j].scatter(np.arange(len(gain)),gain,c=color,s=9,alpha=.55,edgecolor='none');axes[j].axhline(3,color='0.4',linestyle='--');axes[j].axhline(0,color='0.7',linewidth=.6);axes[j].set_xlabel('All branch candidates');axes[j].set_ylabel('Product gain (%)');axes[j].set_title(f'{block}-step residual',loc='left');style(axes[j])
    save(fig,figdir/'06_all_residuals',[dest/'residual_headroom.csv'],'Every positive/negative/zero/random branch. Olive satisfies cost/safety checks; orange/brown exceeds at least one check.')
    return [str(p.relative_to(ROOT)) for p in sorted(figdir.glob('*.png'))]

def main():
    manifest={name:plot(name) for name in ['photo','simple','complex']}
    c=OUT/'candidate_c_pensimpy'
    if (c/'recipe_5101.csv').exists():
        data={f'seed {seed}':read(c/f'recipe_{seed}.csv') for seed in [5101,5102]};xx=np.array([float(r['nominal_time']) for r in data['seed 5101']]);fig,axes=plt.subplots(3,1,figsize=(8,8.1),sharex=True)
        for ax,field,label in zip(axes,['product','biomass','substrate'],['Product concentration','Biomass','Substrate']):line(ax,xx,{seed:np.array([float(r[field]) for r in rr]) for seed,rr in data.items()},label+'\n(source units)','Nominal time (h)')
        axes[0].legend(frameon=False,fontsize=9);save(fig,c/'figures/01_recipe_states',[c/'recipe_5101.csv',c/'recipe_5102.csv'],'Two actual original-recipe SciPy audit batches. These are seeds, not competing algorithms; native clipping is retained and audited separately.')
        raw=read(c/'raw_ode_states.csv');fig,axes=plt.subplots(2,1,figsize=(8,6.5))
        for i,seed in enumerate([5101,5102]):
            rr=[r for r in raw if int(r['seed'])==seed];x=np.array([int(r['k'])*.2 for r in rr]);v=np.array([float(r['raw_state9']) for r in rr]);dur=np.array([float(r['solver_duration']) for r in rr]);keep=x>=20
            axes[0].plot(x[keep],v[keep],color=PALETTE[i],label=f'seed {seed}',linewidth=1.8)
            axes[1].plot(x,np.cumsum(dur)-x,color=PALETTE[i],label=f'seed {seed}',linewidth=1.8)
        axes[0].axhline(0,color='0.4',linestyle='--',linewidth=1);axes[0].set_ylabel('Raw viscosity (source units)');axes[0].set_title('Raw ODE viscosity after nominal 20 h (zoom)',loc='left',fontsize=11)
        axes[1].set_ylabel('Cumulative duration excess (h)');axes[1].set_xlabel('Nominal time (h)');axes[0].set_xlabel('Nominal time (h)')
        for ax in axes:style(ax)
        axes[0].legend(frameon=False,fontsize=9);save(fig,c/'figures/02_raw_solver_audit',[c/'raw_ode_states.csv'],'Raw state index9 is viscosity. Plot zoom is explicitly restricted to after20h. Cumulative solver-duration excess does not mean the reported wallclock batch time changed.')
        manifest['pensim_audit']=[str(p.relative_to(ROOT)) for p in sorted((c/'figures').glob('*.png'))]
    dump(OUT/'figure_manifest.json',manifest)
if __name__=='__main__':main()
