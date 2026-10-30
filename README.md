# MFAPC + Residual TD3 工业环境筛选

本项目独立位于 `D:\TEST\control_env_screening_2026`，旧 `D:\TEST\mul-change2` 只读。A/B三模型原始结论见 [总决策](results/environment_screening_2026/decision.md) 和 [对比CSV](results/environment_screening_2026/comparison_summary.csv)，均未通过残差空间准入，实际TD3训练0步。

新增[PenSimPy模型验证报告](results/pensimpy_model_validation/report.md)：保存36条批次记录（16条完整、20条失败前缀）、6条固定操作量全批求解器重放、42项局部跨方法检查及8组新PNG/PDF。积分时钟已精确修复到230h；新种子重复记录完全相同，但原小时配方在约135h失败、黏度动力学为负、原C++方程及排液单位仍有疑点。**仅Conditional Go继续模型核验；当前No-Go正式MFAPC优化及RPL训练。** 老师原论文已读取，平台对应尚不能确认。

本轮还发现旧PenSimPy审计按分钟查询小时配方，推进快60倍；旧两条轨迹和原结论全部保留，不能再称为正确小时配方复现。详见[源码审计](results/pensimpy_model_validation/source_audit.md)、[论文对应](results/pensimpy_model_validation/paper/model_correspondence.md)、[专家方案](results/pensimpy_model_validation/mfapc_feasibility.md)、[新实验复现](results/pensimpy_model_validation/reproduce.md)。

## 本轮真实结果

|环境|最大代价合格的离线局部增产|研究决定|
|---|---:|---|
|PC-Gym Photobioreactor|1.565154%|当前配置No-Go|
|REINFORCE-PSE Simple|0.628233%|当前配置No-Go|
|REINFORCE-PSE Complex|0.092592%|当前配置No-Go|
|PenSimPy / SMPL|旧两条为分钟查询诊断，尚无RPL比较|新审计见上方，原配方/物理性未过关|

真实归档包含108条专家轨迹、1890条离线残差分支、90条零分支逐步重放、20组PNG/PDF与7项研究测试。前三项均未达到预注册3%门槛，未启动TD3环境训练，未打开最终测试集。局部搜索不构成全局最优证明。

![PC-Gym真实非学习基线轨迹](results/environment_screening_2026/candidate_a_photobioreactor/figures/01_states.png)

上游代码作为固定SHA子模块归档，首次下载请使用：

```powershell
git clone --recurse-submodules https://github.com/kk-hql/control-env-screening-2026.git
```

发布范围及实验快照边界见[PUBLICATION.md](PUBLICATION.md)。

## 内容与阶段

- `vendor/`：固定SHA的pc-gym、REINFORCE-PSE、PenSimPy、smpl、fastodeint原始检出，未修改跟踪文件。
- `screening/core.py`：原始方程适配、预算、配方优化、多输入多输出伪梯度MFAPC、名义经济NMPC。
- `screening/run.py`：物理复现→开发强专家→冻结验证→完整剩余批次残差搜索→准入判断。
- `screening/td3.py`：有界残差TD3和纯TD3训练/确定评估/预填充/checkpoint框架。本轮仅数值单测，未运行环境pilot。
- `scripts/`：数据独立复核、高精度重放、PenSimPy兼容审计、中文报告。
- `figures/plot_screening.py`：从真实CSV生成A/B的18组PNG/PDF，以及存在C数据时的2组审计图；没有TD3曲线和虚构区间。
- `configs/screening.yaml`：JSON兼容YAML，目标、划分、权限、门槛、种子和条件训练预算。配置不等于真实已运行。

## 当前机器环境

Python3.11.16 CPU；三个独立venv入口位于`.venvs/pcgym`、`.venvs/reinforce`、`.venvs/pensimpy`。它们使用`--without-pip --system-site-packages`只读复用`D:\downloadedge\anaconda\envs\pcgym`的数值依赖，未在已有研究环境安装/升级任何包。并非从零完全隔离依赖，基础环境改变会影响复现，应优先按锁文件重建新环境。原始pip freeze保留旧editable入口作为环境审计；研究代码主动优先加载本项目vendor，且来源单测通过，禁止把原freeze直接当安装文件。

版本与上游SHA在`results/environment_screening_2026/audit/environment_manifest.json`。`requirements-lock.txt`移除了原freeze中的不可移植pip路径/旧editable，指向本项目vendor。新机器使用Python3.11在D盘新建完全隔离环境，安装：

```powershell
$env:TEMP = Join-Path $PWD '.tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $PWD '.cache\pip'
New-Item -ItemType Directory -Force .tmp,.cache\pip | Out-Null
py -3.11 -m venv .venvs\pcgym
.\.venvs\pcgym\Scripts\python.exe -m pip install -r requirements-lock.txt
# 对reinforce、pensimpy分别创建环境并安装同锁文件；C++ fastodeint另按审计处理。
```

完全隔离安装命令是复现说明，本轮实际使用的是上面的只读基础包复用方式，不能混称。配置为CPU-only，不能由本轮耗时推断GPU训练速度。

## 运行

现有科学结果保留；已完成阶段会跳过。要独立复现，指定一个新的结果目录，仍放在本D盘工作区：

```powershell
.\run_screening.ps1 -ResultsDir results/reproduction_v1
```

也可逐阶段运行：

```powershell
$env:SCREENING_RESULTS_DIR='results/reproduction_v1'
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
.\.venvs\pcgym\Scripts\python.exe -m unittest discover -s tests -v
.\.venvs\pcgym\Scripts\python.exe -m screening.run smoke photo
.\.venvs\pcgym\Scripts\python.exe -m screening.run experts photo
.\.venvs\pcgym\Scripts\python.exe -m screening.run headroom photo
.\.venvs\pcgym\Scripts\python.exe -m screening.run train photo
# 依次对simple/complex使用.venvs/reinforce运行同四阶段。
```

训练入口强制读取准入文件，当前No-Go只保存0步记录。三个候选没有通过时，不会启动三种子10000步。最终测试集从未打开。新结果的审计/报告目录由SCREENING_RESULTS_DIR同步切换；PenSimPy安装审计脚本单独保存在原candidate_c目录，运行前阅读其源文件，不会被主runner重复启动。

重建现有图表及报告：

```powershell
Remove-Item Env:SCREENING_RESULTS_DIR -ErrorAction SilentlyContinue
.\.venvs\pcgym\Scripts\python.exe -m scripts.audit_results
.\.venvs\pcgym\Scripts\python.exe -m scripts.numerical_replay
.\.venvs\pcgym\Scripts\python.exe -m figures.plot_screening
.\.venvs\pcgym\Scripts\python.exe -m scripts.report
python -m scripts.qa_figures
```

`.csv.gz`为全部分支逐步CSV的无损压缩，不是只选最好轨迹。`expert_data.npz`是配方/参考/伪梯度先验，没有冒充TD3权重。学习曲线、三种子统计、最终测试、学习收益消融均因未准入而未执行。详细失败、数值修复及限制见audit/failure_history.md和各报告。
