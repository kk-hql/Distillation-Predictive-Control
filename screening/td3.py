"""TD3 pilot; environment training is guarded by the saved expert/headroom gates."""
from __future__ import annotations
import random,math,itertools
from .core import *
import torch
from torch import nn
torch.set_num_threads(1)

class Actor(nn.Module):
    def __init__(self,obs,hidden=128):
        super().__init__();self.net=nn.Sequential(nn.Linear(obs,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,2),nn.Tanh())
        nn.init.zeros_(self.net[-2].weight);nn.init.zeros_(self.net[-2].bias)
    def forward(self,x):return self.net(x)
class Critics(nn.Module):
    def __init__(self,obs,h=128):
        super().__init__()
        def net():return nn.Sequential(nn.Linear(obs+2,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
        self.q1=net();self.q2=net()
    def forward(self,x,a):z=torch.cat([x,a],-1);return self.q1(z),self.q2(z)
class Replay:
    def __init__(self,size,dim):
        self.o=np.zeros((size,dim),np.float32);self.no=self.o.copy();self.a=np.zeros((size,2),np.float32);self.r=np.zeros((size,1),np.float32);self.d=self.r.copy();self.pos=0;self.n=0
    def add(self,o,a,r,no,d):
        i=self.pos;self.o[i]=o;self.a[i]=a;self.r[i]=r;self.no[i]=no;self.d[i]=d;self.pos=(i+1)%len(self.o);self.n=min(self.n+1,len(self.o))
    def sample(self,n,rng):
        ii=rng.integers(self.n,size=n);return [torch.from_numpy(v[ii]) for v in [self.o,self.a,self.r,self.no,self.d]]
class TD3:
    def __init__(self,dim,seed):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);self.rng=np.random.default_rng(seed);self.c=CONFIG['td3'];h=self.c['hidden']
        self.actor=Actor(dim,h);self.critic=Critics(dim,h);self.at=copy.deepcopy(self.actor);self.ct=copy.deepcopy(self.critic)
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=self.c['lr']);self.co=torch.optim.Adam(self.critic.parameters(),lr=self.c['lr']);self.updates=0
    def action(self,o):
        with torch.no_grad():return self.actor(torch.as_tensor(o,dtype=torch.float32)).numpy()
    def update(self,replay):
        o,a,r,no,d=replay.sample(self.c['batch_size'],self.rng)
        with torch.no_grad():
            noise=(torch.randn_like(a)*self.c['target_noise']).clamp(-self.c['target_noise_clip'],self.c['target_noise_clip'])
            na=(self.at(no)+noise).clamp(-1,1);q1,q2=self.ct(no,na);target=r+(1-d)*self.c['gamma']*torch.minimum(q1,q2)
        q1,q2=self.critic(o,a);loss=((q1-target)**2+(q2-target)**2).mean();self.co.zero_grad();loss.backward();self.co.step();self.updates+=1
        if self.updates%self.c['policy_delay']==0:
            aloss=-self.critic.q1(torch.cat([o,self.actor(o)],-1)).mean();self.ao.zero_grad();aloss.backward();self.ao.step()
            with torch.no_grad():
                for source,targetnet in [(self.actor,self.at),(self.critic,self.ct)]:
                    for p,q in zip(source.parameters(),targetnet.parameters()):q.mul_(1-self.c['tau']).add_(p,alpha=self.c['tau'])
        return float(loss.detach())
    def save(self,path,replay,extra):
        torch.save(dict(actor=self.actor.state_dict(),critic=self.critic.state_dict(),actor_target=self.at.state_dict(),critic_target=self.ct.state_dict(),actor_optimizer=self.ao.state_dict(),critic_optimizer=self.co.state_dict(),updates=self.updates,torch_rng=torch.get_rng_state(),numpy_rng=self.rng.bit_generator.state,extra=extra),path)
        np.savez_compressed(str(path)+'.replay.npz',o=replay.o[:replay.n],no=replay.no[:replay.n],a=replay.a[:replay.n],r=replay.r[:replay.n],d=replay.d[:replay.n],pos=replay.pos)

class Interaction:
    def __init__(self,name,mode,sc):
        self.p=Plant(name,sc);self.mode=mode;self.x=self.p.x0.copy();self.used=np.zeros(2);self.t=0
        a,r,th,pars=load_expert(name,self.p);self.ctrl=make_mf(self.p,a,r,th,pars);self.base=None;self.prepare()
    def prepare(self):
        p=self.p
        if self.t==p.n:self.base=np.zeros(2)
        else:self.base=p.project(self.ctrl.act(self.x,self.t),self.used,self.t)
    def observation(self):
        p=self.p;basic=np.r_[self.x/p.scale,1-self.t/p.n,(p.budget-self.used)/p.budget]
        if self.mode=='pure_TD3':return basic.astype(np.float32)
        return np.r_[basic,self.base,self.ctrl.prev_u,self.ctrl.prev_dy,self.ctrl.theta.ravel()].astype(np.float32)
    def step(self,proposal,category='training_steps'):
        p=self.p;old=self.x.copy();base=self.base.copy()
        requested=(proposal+1)/2 if self.mode=='pure_TD3' else base+p.c['residual_fraction']*proposal
        a=p.project(requested,self.used,self.t);xn=p.step(old,a,category);self.ctrl.update(old,a,xn,self.t)
        r=(xn[-1]-old[-1])/p.scale[-1];self.used+=p.dt*(p.low+p.width*a)
        failed=bool(np.any(xn< -1e-7) or not np.all(np.isfinite(xn)))
        row=dict(k=self.t,time=self.t*p.dt,a0=a[0],a1=a[1],base0=base[0],base1=base[1],proposal0=proposal[0],proposal1=proposal[1],residual0=a[0]-base[0],residual1=a[1]-base[1],u0=(p.low+p.width*a)[0],u1=(p.low+p.width*a)[1],reward=r,failure=failed,**{f'x{j}':v for j,v in enumerate(old)},**{f'next_x{j}':v for j,v in enumerate(xn)})
        self.x=xn;self.t+=1;done=self.t==p.n;self.prepare();return self.observation(),float(r),done,row

def random_scenario(rng):return dict(id='training_random',growth=rng.uniform(.9,1.1),kinetic=rng.uniform(.9,1.1),initial=rng.uniform(.95,1.05))
def evaluate(name,mode,agent,seed,step):
    records=[];trajectories=[]
    for sc in scenarios('validation'):
        e=Interaction(name,mode,sc);rows=[]
        while e.t<e.p.n:
            a=agent.action(e.observation());_,_,_,row=e.step(a,'deterministic_validation_steps');rows.append(row)
        aa=np.array([[r['a0'],r['a1']] for r in rows]);records.append(dict(method=mode,seed=seed,online_step=step,scenario=sc['id'],product=e.x[-1],resource0=e.used[0],resource1=e.used[1],tv_normalized=np.abs(np.diff(aa,axis=0)).sum(),failure=any(r['failure'] for r in rows)))
        trajectories.extend([dict(method=mode,seed=seed,online_step=step,scenario=sc['id'],**r) for r in rows])
    return records,trajectories

def train_if_admitted(name):
    dest=folder(name);ad=json.loads((dest/'admission.json').read_text())
    if not ad['training_admitted']:
        dump(dest/'training_not_run.json',dict(reason='Frozen stage C admission failed',online_steps=0,checkpoints=0));print(name,'NO-GO: TD3 not run',flush=True);return
    # This branch is executed only for an admitted environment.
    config=CONFIG['td3'];all_eval=[];all_trajectories=[]
    for mode in ['RPL','pure_TD3']:
        for seed in CONFIG['seeds']['training']:
            tic=time.perf_counter();rng=np.random.default_rng(seed);e=Interaction(name,mode,random_scenario(rng));dim=len(e.observation());agent=TD3(dim,seed);replay=Replay(config['steps']+CONFIG['td3']['prefill_batches']*e.p.n+100,dim)
            path=dest/'checkpoints'/f'{mode}_{seed}';path.mkdir(parents=True,exist_ok=True);log=[];trainrows=[]
            if mode=='RPL':
                for ep in range(config['prefill_batches']):
                    demo=Interaction(name,mode,random_scenario(rng))
                    while demo.t<demo.p.n:
                        o=demo.observation();no,r,d,row=demo.step(np.zeros(2),'expert_prefill_steps');replay.add(o,np.zeros(2),r,no,d);trainrows.append(dict(kind='prefill',episode=ep,**row))
            rec,tr=evaluate(name,mode,agent,seed,0);all_eval.extend(rec);all_trajectories.extend(tr);agent.save(path/'step_0.pt',replay,dict(online_steps=0))
            ep=0;epreturn=0.;loss=float('nan')
            for step in range(1,config['steps']+1):
                o=e.observation();a=np.clip(agent.action(o)+rng.normal(0,config['exploration_noise'],2),-1,1)
                no,r,d,row=e.step(a);replay.add(o,a,r,no,d);epreturn+=r;trainrows.append(dict(kind='online',online_step=step,episode=ep,**row))
                if step>=config['warmup'] and replay.n>=config['batch_size']:loss=agent.update(replay)
                if d:
                    log.append(dict(online_step=step,episode=ep,return_sum=epreturn,product=e.x[-1],critic_loss=loss));ep+=1;epreturn=0.;e=Interaction(name,mode,random_scenario(rng))
                if step%config['checkpoint_every']==0 or step==config['steps']:
                    agent.save(path/f'step_{step}.pt',replay,dict(online_steps=step,episode=ep,current_state=e.x,current_t=e.t,current_budget=e.used,expert_theta=e.ctrl.theta,expert_prev_dy=e.ctrl.prev_dy,expert_prev_u=e.ctrl.prev_u,environment_rng=rng.bit_generator.state))
                    rec,tr=evaluate(name,mode,agent,seed,step);all_eval.extend(rec);all_trajectories.extend(tr)
                    csvwrite(dest/'pilot_results.csv',all_eval);csvwrite(dest/'pilot_trajectories.csv',all_trajectories);csvwrite(dest/'training_logs'/f'{mode}_{seed}.csv',log);csvwrite(dest/'training_logs'/f'{mode}_{seed}_trajectories.csv',trainrows)
                    print(name,mode,seed,step,'validation',np.mean([r['product'] for r in rec]),flush=True)
            dump(dest/'training_logs'/f'{mode}_{seed}_cost.json',dict(seconds=time.perf_counter()-tic,online_steps=config['steps'],prefill_steps=config['prefill_batches']*e.p.n if mode=='RPL' else 0,updates=agent.updates))
    nonlearning_controls(name)

def nonlearning_controls(name):
    """Freeze a constant on development, evaluate fixed/rule/random on validation."""
    dest=folder(name);a,ref,prior,pars=load_expert(name);trials=[]
    for v in itertools.product([-.5,0,.5],repeat=2):
        products=[]
        for sc in scenarios('development'):
            p=Plant(name,sc);m,_,_=episode(p,make_mf(p,a,ref,prior,pars),'fixed_control_calibration',lambda x,t,b:b+p.c['residual_fraction']*np.array(v));products.append(m['product'] if not m['failure'] else -1e6)
        trials.append(dict(v=list(v),mean_product=np.mean(products)))
    fixed=max(trials,key=lambda r:r['mean_product'])['v'];dump(dest/'fixed_residual_development.json',dict(trials=trials,selected=fixed));records=[]
    for seed in CONFIG['seeds']['training']:
        for sc in scenarios('validation'):
            for method in ['fixed_residual','random_residual','protected_rule']:
                p=Plant(name,sc);ctrl=make_mf(p,a,ref,prior,pars);rng=np.random.default_rng(seed)
                def override(x,t,b):
                    if method=='fixed_residual':v=np.array(fixed)
                    elif method=='random_residual':v=rng.uniform(-1,1,2)
                    else:v=np.sign(ctrl.theta[-1,p.m:])*.5
                    candidate=b+p.c['residual_fraction']*v
                    if method=='protected_rule':
                        y=x/p.scale
                        if ctrl.predicted(y,np.array([candidate]))[0,-1]<ctrl.predicted(y,np.array([b]))[0,-1]:return b
                    return candidate
                met,rows,_=episode(p,ctrl,'nonlearning_validation',override);records.append(dict(seed=seed,scenario=sc['id'],method=method,**met));csvwrite(dest/'trajectories'/f'{sc["id"]}_{method}_{seed}.csv',rows)
    csvwrite(dest/'nonlearning_controls.csv',records)
