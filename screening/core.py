from __future__ import annotations
import os, sys, json, time, hashlib, importlib.util, copy
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('TEMP',str(ROOT/'.tmp'))
sys.path.insert(0,str(ROOT/'vendor/pc-gym/src'))
sys.path.insert(0,str(ROOT/'vendor/REINFORCE-PSE/src'))
import numpy as np
import casadi as ca
from scipy.optimize import minimize, lsq_linear
CONFIG=json.loads((ROOT/'configs/screening.yaml').read_text())
_out=os.environ.get('SCREENING_RESULTS_DIR','results/environment_screening_2026')
OUT=(ROOT/_out).resolve()
COUNTS={}

def count(key,n=1): COUNTS[key]=COUNTS.get(key,0)+n
def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x)),encoding='utf-8')
def csvwrite(path,rows):
    import csv
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def folder(name):
    return OUT/({'photo':'candidate_a_photobioreactor','simple':'candidate_b_batch_positive_control/simple','complex':'candidate_b_batch_positive_control/complex'}[name])
def scenarios(split):
    if split=='development': vals=[(1,1,1),(.9,1.1,.95),(1.1,.9,1.05)]
    elif split=='validation': vals=[(.85,1,.97),(1.15,1,1.03),(1,.85,.92),(1,1.15,1.08),(.94,1.06,1.04),(1.06,.94,.96)]
    else: raise ValueError('Final test sealed; explicit success gate required')
    return [dict(id=f'{split}_{i}',growth=a,kinetic=b,initial=c) for i,(a,b,c) in enumerate(vals)]

class Plant:
    """Unmodified upstream RHS, fixed-step RK4 with independent CVODES/SciPy parity tests."""
    def __init__(self,name,scenario=None,substeps=None):
        self.name=name; self.c=CONFIG[name]; self.n=self.c['steps'];self.dt=self.c['duration']/self.n
        self.scale=np.array(self.c['state_scale']);self.low=np.array(self.c['low']);self.width=np.array(self.c['high'])-self.low
        self.budget=np.array(self.c['resource_budget']); self.scenario=scenario or dict(growth=1.,kinetic=1.,initial=1.,id='nominal')
        self.x0=np.array(self.c['x0'],dtype=float);self.x0[0]*=self.scenario['initial']
        if name=='photo':
            from pcgym.model_classes import photo_production
            self.model=photo_production(int_method='casadi')
            self.model.u_m*=self.scenario['growth']; self.model.k_N*=self.scenario['kinetic']
            m=3
            def rhs(x,u): return ca.vertcat(*self.model(x,u))
        else:
            from models.ode import SimpleModel,ComplexModel
            cls=SimpleModel if name=='simple' else ComplexModel
            p=np.array(cls().parameters);p[1]*=self.scenario['growth'];p[0]*=self.scenario['kinetic']
            self.model=cls(parameters=p);m=2
            def rhs(x,u): return ca.vertcat(*cls.system(0,ca.vertsplit(x),[*p,*ca.vertsplit(u)]))
        self.m=m;x=ca.SX.sym('x',m);u=ca.SX.sym('u',2)
        self.rhs=ca.Function('rhs',[x,u],[rhs(x,u)])
        z=x;ns=substeps or (8 if name=='photo' else 4);h=self.dt/ns
        for _ in range(ns):
            k1=rhs(z,u);k2=rhs(z+h*k1/2,u);k3=rhs(z+h*k2/2,u);k4=rhs(z+h*k3,u)
            z=z+h/6*(k1+2*k2+2*k3+k4)
        self.F=ca.Function('F',[x,u],[z])
    def step(self,x,a,category='environment'):
        count(category);return np.array(self.F(x,self.low+self.width*np.asarray(a))).ravel()
    def project(self,a,used,t):
        # Reserve the mandatory lower input for the remaining intervals.
        remaining=self.n-t-1
        cap=(self.budget-used-remaining*self.dt*self.low)/self.dt
        physical=np.minimum(self.low+self.width*np.clip(a,0,1),cap)
        return np.clip((physical-self.low)/self.width,0,1)
    def rollout(self,actions,category='recipe_rollout'):
        x=self.x0.copy();xs=[x.copy()];used=np.zeros(2);actual=[]
        for t,a in enumerate(actions):
            a=self.project(a,used,t);x=self.step(x,a,category);actual.append(a);xs.append(x.copy());used+=self.dt*(self.low+self.width*a)
        return np.array(xs),np.array(actual)

def recipe_optimize(plant,dev):
    """Nonlearning direct multiple-interval recipe optimization on development models only."""
    c=CONFIG['recipe'];S=min(c['segments'],plant.n);index=np.minimum(np.arange(plant.n)*S//plant.n,S-1)
    v=ca.MX.sym('v',2*S); costs=[]
    for sc in dev:
        p=Plant(plant.name,sc);x=ca.DM(p.x0);neg=0
        for k in range(p.n):
            a=v[2*index[k]:2*index[k]+2];x=p.F(x,p.low+p.width*a)
            neg+=ca.sumsqr(ca.fmin(x,0)/p.scale)
        costs.append(-x[-1]/p.scale[-1]+1e4*neg)
    obj=sum(costs)/len(costs)
    f=ca.Function('objective',[v],[obj,ca.gradient(obj,v)])
    dtweights=np.bincount(index,minlength=S)*plant.dt
    def fun(z):
        count('optimization_objective_calls');a,b=f(z);return float(a),np.array(b).ravel()
    def cons(z):
        a=z.reshape(S,2);return plant.budget-np.sum((plant.low+plant.width*a)*dtweights[:,None],axis=0)
    jac=np.zeros((2,2*S));jac[0,::2]=-dtweights*plant.width[0];jac[1,1::2]=-dtweights*plant.width[1]
    rng=np.random.default_rng(CONFIG['seeds']['optimization']);hist=[];best=None
    for seed in range(c['starts']):
        start=np.full((S,2),.4) if seed==0 else rng.uniform(.1,.7,(S,2))
        result=minimize(fun,start.ravel(),jac=True,bounds=[(0,1)]*(2*S),constraints={'type':'ineq','fun':cons,'jac':lambda z:jac},method='SLSQP',options={'maxiter':c['maxiter'],'ftol':1e-10})
        hist.append(dict(start=seed,success=bool(result.success),message=result.message,objective=float(result.fun),nfev=result.nfev,nit=result.nit,min_budget_slack=float(np.min(cons(result.x)))))
        if np.min(cons(result.x))>=-1e-5 and (best is None or result.fun<best.fun): best=result
    if best is None: raise RuntimeError('No feasible recipe optimization')
    return best.x.reshape(S,2)[index],hist

class Recipe:
    def __init__(self,actions): self.actions=actions
    def act(self,x,t): return self.actions[t].copy()
    def update(self,x,a,xnext,t): pass

class MFAPC:
    """Recipe-assisted full-form dynamic linearization, normalized multi-output/two-input.

    Δy(k+1)=A(k)Δy(k)+B(k)Δu_exec(k). NLMS estimates all rows jointly.
    The horizon optimization predicts ALL H future output increments and optimizes
    H bounded absolute controls; only its first action is executed.
    """
    def __init__(self,p,actions,reference,prior,params):
        self.p=p;self.actions=actions;self.reference=reference/p.scale
        self.theta=prior.copy();self.prior=prior.copy();self.params=params
        self.prev_y=p.x0/p.scale;self.prev_dy=np.zeros(p.m);self.prev_u=actions[0].copy();self.updates=0
    def matrices(self):
        A=self.theta[:,:self.p.m].copy();B=self.theta[:,self.p.m:].copy()
        radius=max(abs(np.linalg.eigvals(A)))
        if radius>1.02: A*=1.02/radius
        return A,B
    def predicted(self,y,U):
        A,B=self.matrices();dy=self.prev_dy.copy();last=self.prev_u.copy();ys=[]
        for a in U:
            dy=A@dy+B@(a-last);y=y+dy;ys.append(y.copy());last=a
        return np.array(ys)
    def act(self,x,t):
        H=min(self.params['horizon'],self.p.n-t);m=self.p.m;y=x/self.p.scale
        A,B=self.matrices();G=np.zeros((H*m,H*2));dy=self.prev_dy.copy();yb=y.copy();last=self.prev_u.copy();bias=[]
        D=np.zeros((m,2*H));C=np.zeros_like(D)
        for j in range(H):
            delta=-last if j==0 else np.zeros(2)
            dy=A@dy+B@delta;yb=yb+dy;bias.extend(yb.copy());last=np.zeros(2)
            D=A@D;D[:,2*j:2*j+2]+=B
            if j>0:D[:,2*j-2:2*j]-=B
            C=C+D;G[m*j:m*(j+1)]=C
        target=self.reference[t+1:t+H+1].ravel()-np.array(bias)
        # All outputs are normalized by preregistered physical scales.
        w=np.tile(np.array([1.,.2,4.]) if m==3 else np.array([1.,4.]),H)
        Q=np.diag(np.sqrt(w));lam=self.params['move_weight'];ff=self.params['ff_weight']
        L=np.eye(2*H)
        for j in range(2,2*H):L[j,j-2]=-1
        d=np.zeros(2*H);d[:2]=self.prev_u
        mat=np.vstack((Q@G,np.sqrt(lam)*L,np.sqrt(ff)*np.eye(2*H)))
        rhs=np.r_[Q@target,np.sqrt(lam)*d,np.sqrt(ff)*self.actions[t:t+H].ravel()]
        # Bounded least squares is the exact convex horizon problem for this local model.
        sol=lsq_linear(mat,rhs,bounds=(0,1),tol=1e-7,max_iter=50)
        count('mfapc_horizon_solves');return sol.x[:2]
    def update(self,x,a,xnext,t):
        y=x/self.p.scale;yn=xnext/self.p.scale;dy=yn-y;z=np.r_[self.prev_dy,np.asarray(a)-self.prev_u]
        error=dy-self.theta@z
        self.theta+=.15*np.outer(error,z)/(1e-4+z@z)
        if not np.all(np.isfinite(self.theta)) or np.linalg.norm(self.theta)>30:self.theta=self.prior.copy()
        self.prev_y=y.copy();self.prev_dy=dy;self.prev_u=np.array(a).copy();self.updates+=1

def identify(p,actions):
    rng=np.random.default_rng(CONFIG['seeds']['identification']);Z=[];Y=[];rows=[]
    for ep in range(CONFIG['mfapc']['identification_batches']):
        pp=Plant(p.name,scenarios('development')[ep%3]);a=np.clip(actions+rng.normal(0,.12,actions.shape),0,1)
        xs,aa=pp.rollout(a,'identification_steps');dy=np.diff(xs/pp.scale,axis=0)
        for k in range(1,pp.n):Z.append(np.r_[dy[k-1],aa[k]-aa[k-1]]);Y.append(dy[k])
        for k in range(pp.n):rows.append(dict(batch=ep,k=k,**{f'x{j}':v for j,v in enumerate(xs[k])},a0=aa[k,0],a1=aa[k,1]))
    Z=np.array(Z);Y=np.array(Y);theta=np.linalg.solve(Z.T@Z+1e-5*np.eye(Z.shape[1]),Z.T@Y).T
    return theta,rows

def clone_controller(controller):
    return copy.deepcopy(controller,{id(controller.p):controller.p}) if hasattr(controller,'p') else copy.deepcopy(controller)

def episode(p,controller,category='evaluation_steps',override=None,start=None,capture=False):
    if start is None: x=p.x0.copy();used=np.zeros(2);t0=0
    else:x,used,t0=start;x=x.copy();used=used.copy()
    xs=[x.copy()];acts=[];rows=[];snapshots={};failed=False
    for t in range(t0,p.n):
        if capture:snapshots[t]=(x.copy(),used.copy(),clone_controller(controller))
        base=np.asarray(controller.act(x,t));a=base.copy() if override is None else override(x,t,base)
        memory={}
        if isinstance(controller,MFAPC):
            memory={**{f'theta_{j}_{k}':v for j,row in enumerate(controller.theta) for k,v in enumerate(row)},**{f'prev_dy{j}':v for j,v in enumerate(controller.prev_dy)},'prev_u0':controller.prev_u[0],'prev_u1':controller.prev_u[1]}
        a=p.project(a,used,t);xn=p.step(x,a,category);controller.update(x,a,xn,t)
        failed=failed or not np.all(np.isfinite(xn)) or bool(np.any(xn< -1e-7))
        used+=p.dt*(p.low+p.width*a)
        row=dict(k=t,time=t*p.dt,reward=(xn[-1]-x[-1])/p.scale[-1],a0=a[0],a1=a[1],base0=base[0],base1=base[1],residual0=a[0]-np.clip(base[0],0,1),residual1=a[1]-np.clip(base[1],0,1),u0=(p.low+p.width*a)[0],u1=(p.low+p.width*a)[1])
        row.update(memory);row.update({f'x{j}':v for j,v in enumerate(x)});row.update({f'next_x{j}':v for j,v in enumerate(xn)})
        rows.append(row);acts.append(a);xs.append(xn.copy());x=xn
    aa=np.array(acts)
    tv=float(np.sum(np.abs(np.diff(aa,axis=0)))) if len(aa)>1 else 0.
    metrics=dict(product=float(x[-1]),resource0=float(used[0]),resource1=float(used[1]),tv_normalized=tv,tv_u0=float(np.sum(np.abs(np.diff(aa[:,0])))*p.width[0]) if len(aa)>1 else 0.,tv_u1=float(np.sum(np.abs(np.diff(aa[:,1])))*p.width[1]) if len(aa)>1 else 0.,failure=bool(failed),return_sum=sum(r['reward'] for r in rows))
    return metrics,rows,snapshots

def make_mf(p,actions,reference,prior,params): return MFAPC(p,actions,reference,prior,params)

class NominalMPC(Recipe):
    """Full remaining-batch economic planning, nominal parameters, measured current state.

    Replan each fifth sampling instant. This model-based comparator never sees true
    scenario parameters and uses the same actuator and remaining-resource constraints.
    """
    def __init__(self,p,actions):
        self.p=Plant(p.name);self.actions=actions.copy();self.used=np.zeros(2);self.solver_log=[]
    def act(self,x,t):
        if t%5==0:
            p=self.p;H=p.n-t;S=min(8,H);idx=np.minimum(np.arange(H)*S//H,S-1)
            v=ca.MX.sym('v',2*S);z=ca.DM(x);neg=0
            for j in range(H):
                a=v[2*idx[j]:2*idx[j]+2];z=p.F(z,p.low+p.width*a);neg+=ca.sumsqr(ca.fmin(z,0)/p.scale)
            cost=-z[-1]/p.scale[-1]+1e4*neg;fun=ca.Function('mpc',[v],[cost,ca.gradient(cost,v)])
            weights=np.bincount(idx,minlength=S)*p.dt
            def f(a):
                count('nmpc_objective_calls');a,b=fun(a);return float(a),np.array(b).ravel()
            def cons(a):return p.budget-self.used-np.sum((p.low+p.width*a.reshape(S,2))*weights[:,None],axis=0)
            jac=np.zeros((2,2*S));jac[0,::2]=-weights*p.width[0];jac[1,1::2]=-weights*p.width[1]
            init=np.array([self.actions[t+np.flatnonzero(idx==j)[0]] for j in range(S)]).ravel()
            r=minimize(f,init,jac=True,bounds=[(0,1)]*(2*S),constraints={'type':'ineq','fun':cons,'jac':lambda a:jac},method='SLSQP',options={'maxiter':60,'ftol':1e-8})
            self.solver_log.append(dict(k=t,success=bool(r.success),message=r.message,nfev=r.nfev))
            if np.min(cons(r.x))>=-1e-5:self.actions[t:]=r.x.reshape(S,2)[idx]
        return self.actions[t].copy()
    def update(self,x,a,xnext,t):self.used+=self.p.dt*(self.p.low+self.p.width*a)
