import unittest,math,numpy as np
from screening.pensim_validation import *
class ModelValidationTests(unittest.TestCase):
    def test_exact_clock_all_1150_intervals(self):
        grids=[exact_grid(k) for k in range(1,N+1)]
        self.assertEqual(grids[0][0],0);self.assertEqual(grids[-1][-1],230)
        for k,g in enumerate(grids):
            self.assertEqual(len(g),41);self.assertTrue(np.all(np.diff(g)>0));self.assertAlmostEqual(g[-1]-g[0],.2,places=12)
            if k:self.assertEqual(g[0],grids[k-1][-1])
        self.assertAlmostEqual(math.fsum(g[-1]-g[0] for g in grids),230,places=12)
    def test_legacy_clock_reproduces_registered_overshoot(self):
        t=np.arange(0,230+.2,.2);durations=[np.arange(t[k-1],t[k]+.005,.005)[-1]-t[k-1] for k in range(1,1151)]
        self.assertAlmostEqual(math.fsum(durations),231.905,places=8)
    def test_recipe_hours_match_original_get_batches_interface(self):
        r=make_recipe();self.assertEqual(r.get_values_dict_at(1.)['Fs'],8);self.assertEqual(r.get_values_dict_at(60.)['Fs'],72)
        self.assertNotEqual(r.get_values_dict_at(5*DT)['Fs'],r.get_values_dict_at(5*12)['Fs'])
    def test_short_legacy_replay_against_frozen_csv(self):
        opt=CONF['full_runs'][0];env=ValidationEnv(opt);env.random_seed_ref=5101;_,batch=env.reset();expected=read_csv(ROOT/'results/environment_screening_2026/candidate_c_pensimpy/recipe_5101.csv')
        for k in range(1,6):
            v=env.recipe_combo.get_values_dict_at(k*12);_,batch,rew,done=env.step(k,batch,*[v[key] for key in ['Fs','Foil','Fg','pressure','discharge','Fw','Fpaa']])
            self.assertAlmostEqual(batch.P.y[k-1],float(expected[k-1]['product']),places=11)
            self.assertAlmostEqual(batch.V.y[k-1],float(expected[k-1]['volume']),places=6)
    def test_floor_is_observed_not_confused_with_integration(self):
        e=ValidationEnv(CONF['full_runs'][4]);e.random_seed_ref=5101;_,b=e.reset();v=e.recipe_combo.get_values_dict_at(.2);e.step(1,b,*[v[k] for k in ['Fs','Foil','Fg','pressure','discharge','Fw','Fpaa']]);r=e.records[0]
        self.assertEqual(r['raw_P'],0);self.assertEqual(r['post_P'],.001);self.assertEqual(r['floor_count'],1)
    def test_raw_zero_product_can_be_retained(self):
        opt=dict(CONF['full_runs'][4],clip='without_product');e=ValidationEnv(opt);e.random_seed_ref=5101;_,b=e.reset();v=e.recipe_combo.get_values_dict_at(.2);e.step(1,b,*[v[k] for k in ['Fs','Foil','Fg','pressure','discharge','Fw','Fpaa']]);self.assertEqual(e.records[0]['post_P'],0)
    def test_original_sources_not_edited(self):
        import subprocess
        for repo in ['PenSimPy','smpl','fastodeint']:
            out=subprocess.check_output(['git','-C',str(ROOT/'vendor'/repo),'status','--porcelain','--untracked-files=no'],text=True);self.assertEqual(out.strip(),'')
    def test_rhs_callback_protects_integrator_state_at_high_pH(self):
        e=ValidationEnv(CONF['full_runs'][4]);e.random_seed_ref=5101;_,b=e.reset();v=e.recipe_combo.get_values_dict_at(.2);e.step(1,b,*[v[k] for k in ['Fs','Foil','Fg','pressure','discharge','Fw','Fpaa']]);r=e.records[0]
        y=np.array([r[f'initial_{n}'] for n in STATE_NAMES]);p=np.array([r[f'par_{n}'] for n in PARAM_NAMES]);y[6]=10**-7.5;before=y.copy();e._step_clock=__import__('time').monotonic();e._rhs(0,y,p)
        np.testing.assert_array_equal(y,before)
        ORIGINAL_RHS(0,y,p);self.assertNotEqual(y[6],before[6])
if __name__=='__main__':unittest.main()
