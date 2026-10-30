"""Validate frozen archives and save complete hashes for this independent delivery."""
from screening.pensim_validation import *
import subprocess,importlib.metadata,platform
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    before=json.loads((OUT/'audit/frozen_results_before.json').read_text());changed=[p for p,h in before.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    actual={str(p.relative_to(ROOT)) for p in (ROOT/'results/environment_screening_2026').rglob('*') if p.is_file()};added=sorted(actual-set(before));vendors={}
    for name in ['PenSimPy','smpl','fastodeint']:
        d=ROOT/'vendor'/name;vendors[name]=dict(sha=subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip(),tracked_clean=not subprocess.check_output(['git','-C',str(d),'status','--porcelain','--untracked-files=no'],text=True).strip())
    assert not changed and not added,(changed,added);assert all(v['tracked_clean'] for v in vendors.values())
    stats=json.loads((OUT/'audit/experiment_counts.json').read_text());assert stats['TD3_training_steps']==0 and stats['expert_optimization_steps']==0
    dump(OUT/'audit/final_integrity.json',dict(frozen_files_checked=len(before),frozen_files_changed=changed,frozen_files_added=added,vendors=vendors,experiment_counts=stats,checks_passed=True))
    names=['numpy','scipy','pandas','matplotlib','pillow','cmake','ninja','pybind11']
    dump(OUT/'audit/validation_environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),packages={n:importlib.metadata.version(n) for n in names},venv_isolation='new venv with system-site-packages; base packages read-only, only build tools installed into new prefix',base_environment_unmodified=True,native_cpp_executed=False))
    scripts=[ROOT/'screening/pensim_validation.py',ROOT/'configs/pensimpy_validation.yaml',ROOT/'requirements-pensim-validation.txt',ROOT/'run_pensim_validation.ps1',ROOT/'figures/plot_pensim_validation.py',ROOT/'tests/test_pensim_validation.py']+[p for p in (ROOT/'scripts').glob('*pensim*.py')]
    save_csv(OUT/'audit/custom_source_hashes.csv',[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(scripts))])
    excluded={'artifact_inventory.csv'}
    save_csv(OUT/'artifact_inventory.csv',[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in excluded])
    print(f'Frozen archive: {len(before)} files unchanged; vendor sources clean; inventory saved')
if __name__=='__main__':main()
