"""Build Chinese reports strictly from completed artifacts."""
from screening.core import *
from scripts.audit_results import read
import csv,statistics,datetime,importlib.metadata,subprocess
NAMES={'photo':'PC-Gym 光生物反应器','simple':'REINFORCE-PSE Simple','complex':'REINFORCE-PSE Complex'}
def write(path,text):Path(path).parent.mkdir(parents=True,exist_ok=True);Path(path).write_text(text,encoding='utf-8')
def main():
    env=json.loads((OUT/'audit/environment_manifest.json').read_text());summaries=[];stagecost=[];allcounts={};total_seconds=0
    for name in ['photo','simple','complex']:
        dest=folder(name);ad=json.loads((dest/'admission.json').read_text());audit=json.loads((dest/'integrity_audit.json').read_text());quality=ad['expert_quality'];head=ad['headroom']['development'];params=json.loads((dest/'expert_frozen.json').read_text());numerical=json.loads((OUT/'audit/high_precision_summary.json').read_text())[name]
        summary=dict(environment=NAMES[name],source_sha=env['sources']['pc-gym' if name=='photo' else 'REINFORCE-PSE'],status='No-Go',development_states=head['states'],qualified_states=head['qualified_states'],branches=audit['branch_count'],maximum_cost_qualified_gain_pct=audit['qualified_gain_max_pct'],minimum_any_gain_pct=audit['all_gain_min_pct'],validation_MFAPC_mean=quality['validation']['means']['MFAPC'],validation_NMPC_mean=quality['validation']['means']['nominal_NMPC'],validation_MFAPC_gap_pct=100*quality['validation']['mfapc_gap'],expert_failures=audit['expert_failures'],branch_failures=audit['branch_physical_failures'],online_training_steps=0,training_seeds_executed=0,CI_low='',CI_high='',CI_reason='deterministic finite conditions; no independent training replications',test_opened=False)
        summaries.append(summary);rows=read(dest/'expert_baselines.csv');mrows=[]
        for method in ['constant','optimized_recipe','MFAPC','nominal_NMPC']:
            rr=[r for r in rows if r['split']=='validation' and r['method']==method];v=[float(r['product']) for r in rr]
            mrows.append(f'|{method}|{np.mean(v):.9g}|{min(v):.9g}–{max(v):.9g}|{np.mean([float(r["resource0"]) for r in rr]):.6g}|{np.mean([float(r["resource1"]) for r in rr]):.6g}|{np.mean([float(r["tv_normalized"]) for r in rr]):.6g}|')
        rtimes=[]
        for stage in ['smoke','experts','headroom','train']:
            r=json.loads((dest/f'{stage}_run.json').read_text());seconds=r['seconds'];total_seconds+=seconds;stagecost.append(dict(environment=name,stage=stage,seconds=seconds,**r['counts']));rtimes.append(f'{stage}={seconds:.3f}s')
            for k,v in r['counts'].items():allcounts[k]=allcounts.get(k,0)+v
        # Per-state optimal direction summaries, keeping all unqualified/negative candidates elsewhere.
        candidates=read(dest/'residual_headroom.csv');best=[]
        for sc in [s['id'] for s in scenarios('development')]:
            for t in sorted(set(int(r['state_step']) for r in candidates if r['scenario']==sc)):
                rr=[r for r in candidates if r['scenario']==sc and int(r['state_step'])==t and r['qualified_cost']=='True'];r=max(rr,key=lambda r:float(r['gain_pct']));best.append({k:r[k] for k in ['scenario','state_step','block','candidate','d0','d1','gain_pct','resource0','resource1','full_tv_normalized']})
        csvwrite(dest/'best_direction_by_state.csv',best)
        positive=[r for r in best if float(r['gain_pct'])>1e-8];signs={}
        for r in positive:
            key=f'({np.sign(float(r["d0"])):+.0f},{np.sign(float(r["d1"])):+.0f})';signs[key]=signs.get(key,0)+1
        report=f'''# {NAMES[name]}：真实环境筛选结果

**结论：当前配置 No-Go，不启动 Residual TD3。** 开发集{head['states']}个预定状态、{audit['branch_count']}条完整剩余批次分支中，0个状态达到3%终端增产准入。最大代价合格增产为 **{audit['qualified_gain_max_pct']:.6f}%**。这是单步/5步、动作范围15%权限内有限候选搜索，不证明连续控制序列或环境全局无改进空间。

## 实际完成

原源码固定在 `{summary['source_sha']}`。完成三条物理烟测及重复、高精度ODE对照；24批开发辨识；12组MFAPC超参数×3开发工况（36批）；四类冻结专家×3开发/6验证（36批）；3工况×5状态×2块长度×21残差候选（630分支）。开发/验证参数见根协议，验证未用于专家选择。无过程噪声，因此是确定性工况比较；没有把不同RNG标签冒充独立样本。

专家与分支物理失败均为0；随机动作烟测不安全轨迹{audit['smoke_unsafe']}条，仍保留原值，不以状态裁剪掩盖。辨识数据无负状态批次，完整重放误差{audit['identification_replay_max_error']:.3g}。{audit['zero_branches']}条零分支的每步状态、动作和奖励与原专家后缀最大差为{audit['zero_max_error']:.3g}。另对36专家和最大/最小增产两分支作DOP853高精度动作重放，最大归一化误差{numerical['maximum_normalized_error']:.6g}；8个区间内细分检查节点没有负物理状态。这是数值检查，不是形式安全证明。

## 同目标强非学习专家

配方优化为10段双输入、3起点、平均开发终端产量最大化，SLSQP解析梯度及共同资源约束。名义NMPC只用当前测量和名义参数，每5步重规划至批末，不访问真实隐藏参数。

MFAPC采用开发优化参考/配方前馈，属于 **recipe-assisted MFAPC**，不能称为从零无先验控制。局部模型 Δy_next=AΔy+BΔu_exec，A维度m×m、B维度m×2；由24条真实开发轨迹估计初始化矩阵，在线NLMS更新（η=0.15，μ=1e−4），全部输入通道共同参与每个输出行的更新。预测A谱半径限制1.02；估计非有限/范数>30时回到开发先验。每步优化H个双输入控制及H步输出，目标含所有归一化状态参考误差、动作增量和配方偏离，只执行首步，下一拍以实际执行动作反馈更新。

只在开发选择的参数：`{json.dumps(params)}`。网格含H=4/8、动作增量权重0.001/0.03、配方权重0.1/1/10。状态权重photo为[1,.2,4]，B为[1,4]。配置中的forgetting字段未用于此NLMS实现；它不是RLS遗忘因子实验。配方偏离权重较大意味着已优化配方发挥主要作用，不把微小反馈收益夸称为MFAPC创新。

验证统计（6个固定条件的描述均值/范围，不是种子CI）：

|方法|终端产物均值|条件范围|输入1积分均值|输入2积分均值|归一化TV均值|
|---|---:|---:|---:|---:|---:|
{chr(10).join(mrows)}

MFAPC距强配方/NMPC均值的差距为开发{100*quality['development']['mfapc_gap']:.3f}%、验证{100*quality['validation']['mfapc_gap']:.3f}%，通过预注册“均值差距≤5%且无失败”的资格。这不是逐工况全局最优声明。所有原料预算与动作投影相同。完整逐条件数据见 expert_baselines.csv；所有NMPC子问题非收敛数{audit['nmpc_nonconverged']}。

## 残差方向与收益

残差候选含零、两档正负轴向/组合及4个预先固定随机向量。每次恢复完整物理状态、剩余资源、估计器与历史执行动作，干预1或5步后同一MFAPC接管至终端。资源增长≤10%，TV增加≤max(25%基线,.25)作为准入成本条件。

全部候选终端增益范围 **[{audit['all_gain_min_pct']:.6f}%, {audit['all_gain_max_pct']:.6f}%]**。其中{audit['qualified_candidates']}条满足代价/安全检查，但没有任何状态达到3%。最佳合法正向状态的方向符号计数为 `{json.dumps(signs)}`，逐状态完整数值在best_direction_by_state.csv。方向和块长度会随时刻变化，表中事后方向没有作为在线标签或策略使用。不能把15个局部最优收益相加成一条批次策略收益。

开发准入失败后，按冻结协议没有运行验证集残差搜索。验证专家数据只回答冻结专家性能；不据此反过来调参数。没有运行TD3、没有预填充生产回放、没有训练checkpoint、学习曲线、三训练种子统计或独立测试。`screening/td3.py`已实现有界残差/双Q/延迟更新/目标平滑/专家预填充/确定评估/检查点框架，仅通过合成数据数值更新单测，环境训练路径尚未通过真实pilot验证。它不构成方法阳性对照成功。

## 图表与成本

figures/01_states.png（同名PDF）为四非学习方法的真实动态；02_inputs为两输入阶梯曲线；03_validation_yield为六验证条件终值；04_headroom为各状态离线乐观余量；05_tradeoff为产量/资源/TV；06_all_residuals展示全部正负分支。没有TD3图例或伪造置信带。PNG/PDF均附sources.json，主数据保存CSV，全部分支轨迹为headroom_all_trajectories.csv.gz。

本次阶段实测耗时：{'; '.join(rtimes)}。不含解释器冷启动、绘图、独立复核等时间；不能当整个研究墙钟。外部仿真、专家优化/内部预测分开计数，见各stage_run.json和根stage_costs.csv。置信区间记NA，因为本轮无独立随机训练重复，固定条件不提供总体抽样分布。程序失败与修复在根audit/failure_history.md；没有通过删除负结果重跑选最好。

复现命令在README.md和项目根run_screening.ps1；新的计算应在独立D盘目录，不能覆盖这次冻结结果。
'''
        write(dest/'report.md',report)
        write(dest/'README.md',f'''# {NAMES[name]} 复现

从项目根执行（先运行 tests）：

```powershell
.\\.venvs\\{'pcgym' if name=='photo' else 'reinforce'}\\Scripts\\python.exe -m screening.run smoke {name}
.\\.venvs\\{'pcgym' if name=='photo' else 'reinforce'}\\Scripts\\python.exe -m screening.run experts {name}
.\\.venvs\\{'pcgym' if name=='photo' else 'reinforce'}\\Scripts\\python.exe -m screening.run headroom {name}
.\\.venvs\\{'pcgym' if name=='photo' else 'reinforce'}\\Scripts\\python.exe -m screening.run train {name}
```

train读取admission.json，当前No-Go会记录0步并退出。已有科学结果请保留，新计算使用新的D盘副本。详细结果见[report.md](report.md)，固定上游SHA见[source_audit.md](source_audit.md)。
''')
        for sub in ['training_logs','checkpoints']:(dest/sub).mkdir(exist_ok=True)
        write(dest/'checkpoints/NOT_TRAINED.md','本轮未通过阶段C，训练交互0，没有真实TD3模型。expert_data.npz是配方、参考和伪梯度先验，不是神经网络训练checkpoint。\n')
        write(dest/'training_logs/NOT_RUN.md','未获科学准入，未运行环境训练。合成单测不记为pilot。\n')
    csvwrite(OUT/'comparison_summary.csv',summaries);csvwrite(OUT/'stage_costs.csv',stagecost)
    root='''# 工业过程环境筛选：研究结论（2026-10-30）

**目前没有一个已完成筛选的配置适合立即扩大 MFAPC+Residual TD3 训练。** PC-Gym、REINFORCE-PSE Simple/Complex均为本轮注册配置No-Go；PenSimPy完成安装/模型审计与两条SciPy配方批次，尚未建立强专家或完成RPL准入，不能判为算法No-Go，也不能当作成功候选。

本研究真实执行了源码下载、原生/兼容模型运行、控制器开发、开发调参、冻结验证和离线残差前测。没有为了得到正面结果继续关闭的epelRL任务、减弱专家、改奖励或开最终测试。

|环境|验证MFAPC均值|验证NMPC均值|合格局部最大增产|≥3%状态|结论|
|---|---:|---:|---:|---:|---|
'''
    for r in summaries:root+=f'|{r["environment"]}|{r["validation_MFAPC_mean"]:.8g}|{r["validation_NMPC_mean"]:.8g}|{r["maximum_cost_qualified_gain_pct"]:.6f}%|0/15|No-Go|\n'
    root+='''
上述产物量纲和模型不同，不能直接横比产量值或将最高百分比认定为最好工业环境。3%是事前研究决策阈值，并非统计显著性结论。所有结论均限本轮工况、共同硬约束、单步/5步及15%输入范围的残差结构。不能推出全局最优或“RPL普遍无效”。

每模型四专家×九工况共36条，三模型合计108专家批次；每模型630条分支，合计1890条与31500个分支积分区间。90条零分支的状态、动作、奖励逐步重放完全一致。专家和残差分支没有物理失败；Simple和Complex各一条随机动作烟测产生负产品，完整原值保留。三组24批辨识数据与所有正负残差轨迹均归档。详见 audit/integrity_summary.json。

训练步数为0、真实训练种子数为0、训练checkpoint数为0，最终测试未打开。代码中预先配置11/22/33、10000步预算不等于已运行；不提供虚构的TD3产品曲线、学习收敛图、种子显著性或成功率。三模型均在开发前测失败，故跳过验证残差搜索。对确定性六工况只报告均值/范围，CI明确NA，不把固定工况当独立随机重复。TD3更新合成单测通过，但方法是否能在环境学习仍未验证，REINFORCE-PSE的“方法阳性对照”目标未达成。

如需向导师报告，推荐提交这次筛选证据，而非宣称找到有效RPL任务。PC-Gym最适合展示可复现的小规模双输入批次控制与原料预算/生长阶段机制，但本配置不值得直接训练RPL。REINFORCE-PSE适合做接口/数学机制基准，不能据已发表模型复现声称新算法创新。PenSimPy在工业发酵结构上更接近研究背景，下一步优先是核对原生求解器、裁剪与时钟语义，再定义同目标强专家；现阶段不推荐作为已验证的RPL论文主实验。

本次没有扩展AIO-Gym/AgentTwin训练：用户要求优先完成前两个，第三先审计。它们未被评估，不能写成No-Go。

已保存A/B共18组PNG+PDF及对应CSV来源，包含状态动态、两输入、验证终值、离线余量、产量/代价、全部正负候选；另有C的2组配方与原始ODE审计图，共20组。见[PC-Gym报告](candidate_a_photobioreactor/report.md)、[Simple报告](candidate_b_batch_positive_control/simple/report.md)、[Complex报告](candidate_b_batch_positive_control/complex/report.md)、[PenSimPy审计](candidate_c_pensimpy/report.md)。

复现入口为项目根README.md/run_screening.ps1；SHA与版本在audit/environment_manifest.json，实测阶段耗时和内部计算计数在stage_costs.csv，各阶段不含解释器冷启动与最终审计。依赖使用三个独立venv路径、只读复用固定conda基础包，不冒充从零完全隔离安装；新目录完全隔离安装步骤已给出。旧项目始终只读，全部新内容在D盘新项目。
'''
    if not (OUT/'candidate_c_pensimpy/recipe_audit.json').exists():
        root=root.replace('PenSimPy完成安装/模型审计与两条SciPy配方批次，尚未建立强专家或完成RPL准入，不能判为算法No-Go，也不能当作成功候选。','本输出目录未运行PenSimPy审计；不能据此评价C或宣称其已复现。')
        root=root.replace('；另有C的2组配方与原始ODE审计图，共20组。','。本输出目录没有C图件。')
    write(OUT/'decision.md',root)
    b=OUT/'candidate_b_batch_positive_control';write(b/'report.md','# REINFORCE-PSE 两模型总结\n\nSimple和Complex均完成A–C并No-Go。分别见[simple/report.md](simple/report.md)、[complex/report.md](complex/report.md)。没有运行PPO复现或TD3训练，不能称方法阳性验证成功。\n')
    write(b/'README.md','# 批过程入口\n\n模型必须分别选择simple/complex，参数以源码类默认为准。复现见各子目录README及项目根run_screening.ps1。\n')
    dump(OUT/'run_manifest.json',dict(status='screening_complete_no_admitted_training_candidate',source_commits=env['sources'],python=env['python'],packages=env['packages'],development_conditions=scenarios('development'),validation_conditions=scenarios('validation'),training_seeds_planned=CONFIG['seeds']['training'],training_seeds_executed=[],online_training_steps=0,final_test_opened=False,stage_seconds_sum=total_seconds,stage_seconds_scope='sum of measured smoke/expert/headroom/skip-run sections; excludes imports, build audit, figures, independent verification and chat wallclock',counts=allcounts,config_sha256=hashlib.sha256((ROOT/'configs/screening.yaml').read_bytes()).hexdigest(),all_negative_results_retained=True))
if __name__=='__main__':main()
