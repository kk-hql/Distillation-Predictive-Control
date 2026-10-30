import unittest,copy
import numpy as np
from screening.core import *

class ResearchTests(unittest.TestCase):
    def test_source_is_new_checkout(self):
        import pcgym,models.ode
        self.assertTrue(str(ROOT/'vendor/pc-gym') in str(Path(pcgym.__file__)))
        self.assertTrue(str(ROOT/'vendor/REINFORCE-PSE') in str(Path(models.ode.__file__)))
    def test_true_multistep_mimo_predictor(self):
        p=Plant('simple');n=p.n
        theta=np.array([[.3,0,.4,.2],[0,.5,-.2,.3]])
        c=MFAPC(p,np.full((n,2),.3),np.tile(p.x0,(n+1,1)),theta,dict(horizon=4,move_weight=.01,ff_weight=.1))
        c.prev_dy=np.array([.1,-.03]);c.prev_u=np.array([.2,.4]);U=np.array([[.4,.3],[.5,.6],[.2,.4],[.1,.2]])
        expected=[];x=p.x0.copy();dy=c.prev_dy.copy();a=c.prev_u.copy()
        for b in U:dy=theta[:,:2]@dy+theta[:,2:]@(b-a);x=x+dy;expected.append(x.copy());a=b
        np.testing.assert_allclose(c.predicted(p.x0.copy(),U),expected)
        altered=U.copy();altered[0,1]+=.1
        self.assertGreater(np.max(np.abs(c.predicted(p.x0.copy(),altered)-expected)),.01)
    def test_executed_action_updates_estimator(self):
        p=Plant('simple');th=np.zeros((2,4));c=MFAPC(p,np.full((p.n,2),.3),np.tile(p.x0,(p.n+1,1)),th,dict(horizon=4,move_weight=.01,ff_weight=.1))
        c.prev_u=np.zeros(2);x=p.x0.copy();executed=np.array([.1,.2]);xn=p.step(x,executed,'test_steps');c.update(x,executed,xn,0)
        self.assertTrue(np.array_equal(c.prev_u,executed));self.assertGreater(np.linalg.norm(c.theta[:,2:]),0)
    def test_budget_and_telescoping_reward(self):
        p=Plant('photo');c=Recipe(np.ones((p.n,2)));m,rows,_=episode(p,c,'test_steps')
        self.assertLessEqual(m['resource0'],p.budget[0]+1e-6);self.assertLessEqual(m['resource1'],p.budget[1]+1e-6)
        self.assertAlmostEqual(sum(r['reward'] for r in rows),(m['product']-p.x0[-1])/p.scale[-1],places=12)
        self.assertFalse(m['failure'])
    def test_snapshot_zero_full_tail_replay(self):
        p=Plant('simple');a=np.tile([.4,0],(p.n,1));ref,_=p.rollout(a,'test_steps');theta=np.zeros((2,4));theta[:,:2]=np.eye(2)*.6;theta[:,2:]=[[.01,-.01],[.02,-.01]]
        c=MFAPC(p,a,ref,theta,dict(horizon=4,move_weight=.01,ff_weight=1));m,rows,s=episode(p,c,'test_steps',capture=True);x,used,ctrl=s[7]
        m2,tail,_=episode(p,clone_controller(ctrl),'test_steps',start=(x,used,7))
        for r1,r2 in zip(rows[7:],tail):
            for key in r1:self.assertAlmostEqual(r1[key],r2[key],places=12)
        self.assertAlmostEqual(m['product'],m2['product'],places=12)
    def test_original_negative_product_is_detected(self):
        p=Plant('simple');m,rows,_=episode(p,Recipe(np.tile([0,1],(p.n,1))),'test_steps')
        self.assertTrue(m['failure']);self.assertLess(m['product'],0)
    def test_td3_numerical_update_without_environment_training(self):
        from screening.td3 import TD3,Replay
        import torch
        agent=TD3(5,901);buf=Replay(256,5);rng=np.random.default_rng(902)
        for _ in range(160):
            o=rng.normal(size=5);a=rng.uniform(-1,1,2);buf.add(o,a,float(a[0]-.1*a[1]),o*.9,False)
        before=[p.detach().clone() for p in agent.critic.parameters()]
        for _ in range(4):self.assertTrue(np.isfinite(agent.update(buf)))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,agent.critic.parameters())))
        self.assertTrue(np.max(np.abs(agent.action(np.ones(5))))<=1)

if __name__=='__main__':unittest.main()
