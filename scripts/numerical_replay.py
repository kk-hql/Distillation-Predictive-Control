"""High-precision action replay of every expert episode and selected extreme branches."""
from screening.core import *
from scripts.audit_results import read
from scipy.integrate import solve_ivp
from collections import defaultdict
import gzip,csv
def replay(p,rows):
    x=np.array([float(rows[0][f'x{j}']) for j in range(p.m)]);maxerr=0.;minimum=float(x.min());calls=0
    for row in rows:
        u=np.array([float(row['u0']),float(row['u1'])]);t=0
        r=solve_ivp(lambda t,z:np.array(p.rhs(z,u)).ravel(),(0,p.dt),x,method='DOP853',rtol=1e-10,atol=1e-12,t_eval=np.linspace(0,p.dt,9))
        assert r.success;x=r.y[:,-1];calls+=r.nfev;minimum=min(minimum,float(r.y.min()))
        expected=np.array([float(row[f'next_x{j}']) for j in range(p.m)]);maxerr=max(maxerr,float(np.max(np.abs(x-expected)/p.scale)))
    return dict(normalized_max_error=maxerr,minimum_substep_state=minimum,high_precision_product=float(x[-1]),rhs_calls=calls)
def main():
    allstats={}
    for name in ['photo','simple','complex']:
        dest=folder(name);scs={r['id']:r for split in ['development','validation'] for r in scenarios(split)};stats=[]
        for file in sorted((dest/'trajectories').glob('*.csv')):
            sc='_'.join(file.stem.split('_')[:2]);p=Plant(name,scs[sc]);r=replay(p,read(file));assert r['normalized_max_error']<2e-6
            stats.append(dict(kind='expert',file=file.name,**r))
        cs=read(dest/'residual_headroom.csv');chosen=[min(cs,key=lambda r:float(r['gain_pct'])),max(cs,key=lambda r:float(r['gain_pct']))];keys={(r['scenario'],r['state_step'],r['block'],r['candidate']) for r in chosen};data=defaultdict(list)
        with gzip.open(dest/'headroom_all_trajectories.csv.gz','rt',encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f):
                key=(r['scenario'],r['state_step'],r['block'],r['candidate'])
                if key in keys:data[key].append(r)
        for key,rr in data.items():
            p=Plant(name,scs[key[0]]);r=replay(p,rr);assert r['normalized_max_error']<2e-6;stats.append(dict(kind='branch_extreme',file=str(key),**r))
        csvwrite(dest/'high_precision_replay.csv',stats);allstats[name]=dict(episodes=len(stats),maximum_normalized_error=max(r['normalized_max_error'] for r in stats),minimum_substep_state=min(r['minimum_substep_state'] for r in stats),rhs_calls=sum(r['rhs_calls'] for r in stats))
        print(name,allstats[name],flush=True)
    dump(OUT/'audit/high_precision_summary.json',allstats)
if __name__=='__main__':main()
