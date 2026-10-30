from screening.core import *
from scripts.audit_results import read
from scripts.report import write
import csv,subprocess,datetime,zipfile

def main():
    manifest=json.loads((OUT/'audit/environment_manifest.json').read_text())
    manifest['sources']['fastodeint']=subprocess.check_output(['git','-C',str(ROOT/'vendor/fastodeint'),'rev-parse','HEAD'],text=True).strip()
    dump(OUT/'audit/environment_manifest.json',manifest)
    c=OUT/'candidate_c_pensimpy';audit=json.loads((c/'recipe_audit.json').read_text());raw=read(c/'raw_ode_states.csv');counts=[]
    for j in range(31):
        vv=np.array([float(r[f'raw_state{j}']) for r in raw]);count_=int(np.sum(vv<=0))
        if count_:counts.append(dict(index=j,nonpositive=count_,minimum=float(vv.min()),maximum=float(vv.max())))
    csvwrite(c/'clip_components.csv',counts)
    table='\n'.join(f'|{r["seed"]}|{r["steps"]}|{r["product"]:.8g}|{r["seconds"]:.3f}|{r["raw_nonpositive_intervals"]}|{r["ode_integrated_duration_sum"]:.6f}|' for r in audit['batches'])
    write(c/'report.md',f'''# PenSimPy / SMPL：真实安装与模型可行性审计

**结论：原生C++安装未完成；SciPy兼容后端可完成两条配方批次，但尚不能推荐为已验证MFAPC+RPL候选。** 本轮按用户要求仅开展第三候选的安装/模型审计，没有强专家、残差空间判断或TD3训练。因此状态是“继续模型/数值核验”，不是算法No-Go，也不是RPL Go。

已固定PenSimPy/SMPL/fastodeint三个源码SHA，见source_audit.md。fastodeint原生导入失败、PyPI无匹配Windows wheel、实际源码wheel构建在缺少CMake处失败。找到原程序自带SciPy后端后，仅对顶层import作可选化，显式fast=False；原ODE/PID/配方/状态裁剪保留，不冒充C++安装成功。

5步兼容烟测完成；两条原配方、每步12分钟、1150步标称230h完整轨迹真实完成：

|seed|步骤|终端产品浓度（源码单位）|实测批次秒|原始非正值的积分区间数|累计ODE积分时长h|
|---|---:|---:|---:|---:|---:|
{table}

两个seed是审计条件，未用于挑最好配方或宣称算法优越。终端c×V保留在recipe_summary.csv，但没有在未核实浓度/体积量纲前标成特定质量单位，亦不与其他环境直接横比。

两批裁剪前ODE状态全部有限；原step对前31个非正状态统一设0.001，细节计数见clip_components.csv：`{json.dumps(counts)}`。本次实际涉及index3产品（首步各为0）及index9黏度（2241个非正区间），并非笼统的热量等可正可负分量。原ODE还对用于传质计算的黏度另加内部下限，需核对黏度动力学及物理定义；不能用包装后正值称零违规，也不能将原始正负情况概括为数值爆炸。初步已显示模型依赖floor维持正值，尚未证明原始物理可行性。原始33维终点全部在raw_ode_states.csv，未靠裁剪隐藏原值。

还发现浮点np.arange端点使若干0.2h区间额外积分0.005h，230h批次累计ODE时长231.905h（约多0.828%），但包装报告终止时间仍约230h。当前未修正原源码或重选较高产数据；不能忽略此差异建立公平控制性能结论。

SMPL默认9维观察/6维操作，实际包括时间；PenSimPy原step可给7个操作量，Python ODE有33分量。这与导师31状态PenSim的对应关系尚未得到作者方程/接口确认。由于本轮未建立C++与SciPy逐状态数值一致、未校正时钟/逐变量安全定义、未定终端质量目标并校准强专家，**不推荐直接开始大规模TD3**。下一步只建议数值/模型语义修复与配方审计，不宣称潜在增产已经验证。

真实轨迹CSV、裁剪前33状态、构建失败日志、兼容差异、原源码和复现命令全部保留。figures/包含两组PNG/PDF：配方产品/生物量/底物曲线，以及原始黏度与累计积分时长偏差。未运行MFAPC/RPL，故没有expert_baselines、residual_headroom或pilot_results的伪造数据行。全部C审计脚本在scripts/pensim_feasibility.py及scripts/pensim_recipe_audit.py。
''')
    # Source audit copies in B model subdirectories point to the shared audit.
    for name in ['simple','complex']:
        write(folder(name)/'source_audit.md','# 模型来源\n\n详见[共同源码审计](../source_audit.md)。本模型以源码类默认参数为准。\n')
    from scripts.report import main as build_report
    build_report()
    # Append PenSimPy's actual audit status without fabricating a comparable yield benchmark.
    rows=read(OUT/'comparison_summary.csv');rows.append(dict(environment='PenSimPy/SMPL',source_sha=manifest['sources']['PenSimPy'],status='Native setup blocked; SciPy recipe audit complete; RPL unassessed',online_training_steps=0,training_seeds_executed=0,test_opened=False,CI_reason='two recipe audit seeds only; no learning comparison'))
    csvwrite(OUT/'comparison_summary.csv',rows)
    rm=json.loads((OUT/'run_manifest.json').read_text());rm['pensim_audit']=audit;rm['pensim_total_raw_ode_intervals']=len(raw);rm['pensim_native_compilation_succeeded']=False;rm['source_commits']=manifest['sources'];rm['independent_tests']='7 unittest tests passed; no upstream full pytest suite';rm['figure_pairs']=20;dump(OUT/'run_manifest.json',rm)
    # Record exact final custom sources/configs without suggesting a retroactive per-run Git SHA.
    sources=[]
    for sub in ['screening','scripts','tests','figures','configs','compat']:
        for path in (ROOT/sub).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:sources.append(path)
    sources.extend([ROOT/'README.md',ROOT/'run_screening.ps1',ROOT/'requirements-lock.txt'])
    inventory=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources]
    csvwrite(OUT/'audit/custom_source_hashes.csv',inventory)
    with zipfile.ZipFile(OUT/'audit/custom_sources.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in sources:archive.write(p,str(p.relative_to(ROOT)))
    source_status={}
    for repo in manifest['sources']:
        status=subprocess.check_output(['git','-C',str(ROOT/'vendor'/repo),'status','--porcelain','--untracked-files=no'],text=True).strip();assert not status,(repo,status);source_status[repo]=dict(sha=manifest['sources'][repo],tracked_clean=True)
    dump(OUT/'audit/vendor_integrity.json',source_status)
    old=json.loads((OUT/'audit/old_readonly_reports.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in old.items());dump(OUT/'audit/old_report_final_check.json',dict(selected_report_hashes_unchanged=True,scope='compared late-stage read-only snapshot to final snapshot; old workspace received no write commands',reports=len(old)))
    # All artifacts, including all negatives; exclude manifest itself to avoid circular hashing.
    artifact=[]
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and path.name not in ['artifact_inventory.csv','complete.json']:artifact.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    csvwrite(OUT/'artifact_inventory.csv',artifact)
    dump(OUT/'complete.json',dict(status='completed_screening_and_C_audit; conditional_training_correctly_not_run',date_user_timezone='2026-10-30 Asia/Shanghai',artifacts=len(artifact),artifact_bytes=sum(r['bytes'] for r in artifact),trained_models=0,test_opened=False,source_archive='audit/custom_sources.zip'))
    print('Delivery finalized',len(artifact),'artifacts',sum(r['bytes'] for r in artifact),'bytes',flush=True)
if __name__=='__main__':main()
