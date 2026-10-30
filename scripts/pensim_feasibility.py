"""Explicit SciPy backend audit; never pretends a native fastodeint solver exists."""
from pathlib import Path
import sys,types,time,json,difflib,csv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'vendor/PenSimPy'))
DEST=ROOT/'results/environment_screening_2026/candidate_c_pensimpy';DEST.mkdir(parents=True,exist_ok=True)
source=(ROOT/'vendor/PenSimPy/pensimpy/peni_env_setup.py').read_text()
patched=source.replace('import fastodeint\n','try:\n    import fastodeint\nexcept ModuleNotFoundError:\n    fastodeint = None  # only the explicitly selected fast=False backend is used\n',1)
assert patched!=source
compat=ROOT/'compat';compat.mkdir(exist_ok=True);file=compat/'peni_env_setup_scipy.py';file.write_text(patched,encoding='utf-8')
(DEST/'optional_import.patch').write_text(''.join(difflib.unified_diff(source.splitlines(True),patched.splitlines(True),fromfile='upstream/peni_env_setup.py',tofile='compat/peni_env_setup_scipy.py')),encoding='utf-8')
mod=types.ModuleType('pensimpy.scipy_backend_audit');mod.__file__=str(file);sys.modules[mod.__name__]=mod;exec(compile(patched,str(file),'exec'),mod.__dict__)
from pensimpy.examples.recipe import Recipe,RecipeCombo
from pensimpy.data.constants import FS,FOIL,FG,PRES,DISCHARGE,WATER,PAA,FS_DEFAULT_PROFILE,FOIL_DEFAULT_PROFILE,FG_DEFAULT_PROFILE,PRESS_DEFAULT_PROFILE,DISCHARGE_DEFAULT_PROFILE,WATER_DEFAULT_PROFILE,PAA_DEFAULT_PROFILE
from pensimpy.constants import STEP_IN_MINUTES
recipe=RecipeCombo(recipe_dict={key:Recipe(profile,key) for key,profile in [(FS,FS_DEFAULT_PROFILE),(FOIL,FOIL_DEFAULT_PROFILE),(FG,FG_DEFAULT_PROFILE),(PRES,PRESS_DEFAULT_PROFILE),(DISCHARGE,DISCHARGE_DEFAULT_PROFILE),(WATER,WATER_DEFAULT_PROFILE),(PAA,PAA_DEFAULT_PROFILE)]})
env=mod.PenSimEnv(recipe,fast=False);env.random_seed_ref=5101;ob,batch=env.reset();rows=[];tic=time.perf_counter()
try:
    for k in range(1,6):
        values=recipe.get_values_dict_at(k*STEP_IN_MINUTES)
        ob,batch,reward,done=env.step(k,batch,*[values[key] for key in ['Fs','Foil','Fg','pressure','discharge','Fw','Fpaa']])
        row=dict(k=k,time=k*STEP_IN_MINUTES/60,product=float(batch.P.y[k-1]),volume=float(batch.V.y[k-1]),substrate=float(batch.S.y[k-1]),biomass=float(batch.X.y[k-1]),reward=float(reward),done=bool(done));rows.append(row);print(row,flush=True)
    status=dict(completed_steps=len(rows),hours=rows[-1]['time'],seconds=time.perf_counter()-tic,backend='upstream scipy odeint fast=False; import-only compatibility patch',native_parity_verified=False,full_batch_verified=False)
except Exception as exc:
    status=dict(completed_steps=len(rows),seconds=time.perf_counter()-tic,error=repr(exc),backend='upstream scipy odeint fast=False; import-only compatibility patch',native_parity_verified=False,full_batch_verified=False)
    raise
finally:
    (DEST/'scipy_feasibility.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    if rows:
        with (DEST/'scipy_feasibility.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(status,flush=True)
