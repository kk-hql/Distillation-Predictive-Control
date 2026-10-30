from screening.core import *
from scipy.integrate import solve_ivp
p=Plant('complex');x=p.x0.copy();xr=x.copy();xt=x.copy();errs=[];u=np.array([2.,.1])
print('params',p.model.parameters)
print('rhs',p.model.system(0,x,[*p.model.parameters,*u]),np.array(p.rhs(x,u)).ravel())
for k in range(p.n):
    x=p.model.step(x,u,p.dt,initial_time=k*p.dt).copy()
    xr=p.step(xr,u/5)
    xt=solve_ivp(lambda t,z:np.array(p.rhs(z,u)).ravel(),(0,p.dt),xt,method='DOP853',rtol=1e-11,atol=1e-13).y[:,-1]
    errs.append(dict(k=k,upstream_rk4=float(np.max(abs(x-xr))),high_precision_rk4=float(np.max(abs(xt-xr))),high_precision_upstream=float(np.max(abs(xt-x)))))
print(errs)
print(x,xr,xt)
csvwrite(OUT/'audit/complex_integrator_diagnosis.csv',errs)
