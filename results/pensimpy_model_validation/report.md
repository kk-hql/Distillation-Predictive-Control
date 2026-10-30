# PenSimPy模型验证结果与决策

**结论：Conditional Go仅限继续模型修复与专家方案准备；当前No-Go到正式MFAPC优化及Residual TD3训练。** 时钟已修复，SciPy在无排液诊断工况通过数值收敛；原小时配方不能完成批次，黏度物理性、pH分支、排液单位及原生后端一致性仍未解决。没有宣称复现老师论文。

## 实际执行范围

实际保存36条完整或失败批次记录，其中16条完成1150步、20条保留失败前缀；另做6条完整固定操作量求解器重放、42项局部跨方法检查。原生配置实际失败并留日志。专家优化0步、TD3训练0步，原A/B No-Go结果全部保留。初步两个超长运行曾主动中止，未落盘内部轨迹没有补造，协议另有说明。

## 积分时钟与上一轮结果纠正

原SciPy请求积分区间长度之和231.905h，是名义区间重叠的累计值，不能解读为连续物理积分至231.905h。新网格1150×.2=230h，所有起止保存在clock_intervals.csv，各条raw_intervals.csv还保留当次求解参数/原始及处理后状态。原native多出的时间按源码计算为5.75h，尚未执行。

上轮配方查询使用k×12而不是原get_batches的k×.2，配方推进快60倍。以下配对只改积分时钟并保留旧分钟查询，两组均没有触发RHS输入改写分支，因此没有混入该副作用差异。不能据旧曲线评价正确小时配方或MFAPC。

|seed|旧P (g/L)|修时钟P (g/L)|P变化|旧罐存 (kg)|修时钟罐存 (kg)|罐存变化|
|---|---:|---:|---:|---:|---:|---:|
|5101|21.541669800|21.509123050|-0.151087%|3242.577460|3222.054526|-0.632920%|
|5102|18.376897252|18.339822097|-0.201749%|2791.042726|2772.582859|-0.661397%|

图01给出全过程差异；最大P/X/S轨迹绝对差在paired_differences.csv。这个修复改变数值结果，不能覆盖旧数据。

## 小时配方与失败

|seed|分支|有效步数|末有效名义时间(h)|失败|
|---|---|---:|---:|---|
|5101|source_hours_legacyclock|675|135.0|TimeoutError('integration interval exceeded 5s computational cap; not a physical success')|
|5101|source_hours_fixed|676|135.2|TimeoutError('integration interval exceeded 5s computational cap; not a physical success')|
|5101|clock_fixed_reference|676|135.2|TimeoutError('integration interval exceeded 5s computational cap; not a physical success')|
|5102|source_hours_legacyclock|674|134.8|TimeoutError('integration interval exceeded 5s computational cap; not a physical success')|
|5102|source_hours_fixed|675|135.0|TimeoutError('integration interval exceeded 5s computational cap; not a physical success')|
|5102|clock_fixed_reference|675|135.0|TimeoutError('integration interval exceeded 5s computational cap; not a physical success')|

小时配方的左值保持使102–130h等阶段持续排液，约135h体积很低、调节恶化。保留原回调与复制输入回调均未完成批次。计算超限指每个积分区间5s操作上限，不证明数学上无解；部分分支另有实际H+的log域错误。原始错误/堆栈/参数/状态上下文见各summary.json；失败后的轨迹没有延长。

为区别模型域问题和求解器误差，额外将排液冻结为0，其他方程、配方、PID、初态/扰动生成不变。该工况是诊断条件而非原任务成功复现或优化配方。

|seed|无排液参考P (g/L)|终端罐存 (kg)|积分总时长(h)|
|---|---:|---:|---:|
|5101|5.022708431|741.156812|230.000000000000|
|5102|4.686064338|703.493402|230.000000000000|
|5103|4.527874013|668.316066|230.000000000000|

seed5103另作一次完整独立运行，1150步所有物理状态、操作量、奖励、时钟等记录列完全相同：True。它是新审计种子，不是通过选择的算法最终测试集。图03展示真实P/X/S生产动态，图04给执行输入，图05保留原配方失败前缀。

## 裁剪诊断

原产品floor将0升到.001g/L；本轮原floor批次没有出现负产品端点。黏度负值则在紧/参考容差下持续存在，去floor并未消失。以下只比较同一无排液诊断条件的完整批次，所有方程不变，其他端点floor保留。

|seed|移除floor|终端P变化(%)|终端罐存变化(kg)|最低原始黏度(源码单位)|
|---|---|---:|---:|---:|
|5101|产品|-0.00462604|-0.03385527|-0.26299068|
|5101|黏度|0.00000002|0.00000005|-21.68846790|
|5101|二者|-0.00462603|-0.03385522|-21.68847047|
|5102|产品|-0.00458991|-0.03192133|-0.27090212|
|5102|黏度|0.00435199|0.02256145|-16.81353762|
|5102|二者|-0.00023812|-0.00936096|-16.81356050|

产量差很小但黏度不物理；RHS传质部分把低黏度置1，可能屏蔽了效应。不能把此floor当合理真实约束，也不能宣称裁剪问题已经解决。图06分开显示raw/post及产品、黏度floor消融。

## 数值精度和不同方法

预设门槛为终端P/罐存相对误差≤0.1%，全状态预设尺度归一化最大误差≤0.005，没有因结果调整门槛。固定forcing包括每一步实际内部调节输入和参数；重放不是让各求解器重新计算PID。因此它隔离数值方法，独立于闭环反馈差异。

|seed|全批方法|P相对误差|罐存相对误差|最大归一化状态误差|通过|
|---|---|---:|---:|---:|---|
|5101|BDF_tight|3.818e-11|4.309e-11|2.845e-07|True|
|5102|BDF_tight|5.108e-09|5.192e-09|4.227e-07|True|
|5101|LSODA_reference|0.000e+00|0.000e+00|0.000e+00|True|
|5102|LSODA_reference|0.000e+00|0.000e+00|0.000e+00|True|
|5101|LSODA_tight|1.564e-09|1.648e-09|1.589e-07|True|
|5102|LSODA_tight|2.100e-09|2.135e-09|3.847e-08|True|

42项局部LSODA/BDF/Radau均成功，最大归一化端点误差3.283e-08；具体时刻为0.2、25、50、100、150、200、229.8h。另有重新计算PID的无排液紧容差/参考容差闭环对照，其P相对变化约10^−9量级，见paired_differences.csv。图07展示全程误差与局部交叉检查。

SciPy在该诊断工况足够用于后续数值研究；这不证明原配方、所有可探索动作或真实物理可靠。原生fastodeint配置失败（无编译器），WSL未安装；C++/SciPy直接比较未完成。静态C++整数除法和Python回调副作用详见source_audit.md、图08，不能以SciPy内部一致性替代原生一致性。

## 老师论文和专家设计

已只读找到原稿D:/TEST/mul-change2/references/paper-ver1.docx，完整文件SHA在paper/source_inventory.json，未上传原稿全文。[逐项模型对应表](paper/model_correspondence.md)给出原稿段落编号、完全/部分/不一致或无法确认的依据。31机理分量只支持家族接近；方程/参数缺失、默认SMPL9维观察、动作单/双输入冲突、产量g/kg冲突使平台对应尚未确认。不能复用论文16.1%作为本项目结果。

[强MFAPC专家可行性报告](mfapc_feasibility.md)设计Fs/Foil双输入、共同内部PID、执行动作伪梯度更新、真正多步滚动经济目标、共同约束及配方/NMPC公平基线。论文若为单输入则另立Fs-only任务。实时可观测性、离线延迟、动作范围和产量口径需要先冻结，不能假设全部状态可测。本轮没有实施正式专家优化。

## 六项决策

|问题|判断|依据|
|---|---|---|
|PenSimPy已可靠复现？|部分；整体Conditional Go|旧分钟配方可重放，无排液诊断可重复；正确小时原配方失败，物理未过关|
|时钟和裁剪解决？|时钟Go；裁剪未解决|精确230h端点已测；产品floor人为注入、黏度动力学持续负值|
|SciPy足够可信？|限定工况Go，整体Conditional Go|固定forcing跨方法和闭环容差检查通过；不外推未知动作域|
|对应老师PenSim？|现有资料无法确认|31状态家族可能相近，方程/参数/动作/单位无法逐项确认|
|适合构建强MFAPC？|Conditional Go，仅方案准备|MIMO经济控制可设计，但需模型域、可观测性及公平边界先核验|
|现在开展MFAPC+Residual TD3？|No-Go|原配方、黏度/pH、单位和原生一致性/论文对应仍有证据缺口|

推荐向导师汇报本次模型审计和真实生产轨迹，并优先索取作者平台代码/完整状态与参数、排液定义及论文实验配置。下一步只做明确物理依据下的模型/接口修复及独立验证；通过以后再开展强专家和残差空间筛查，不直接训练TD3。

## 数据与复现

全部原始端点、执行输入、警告、失败上下文、CSV及PNG/PDF保存在本目录；入口与独立环境说明见[reproduce.md](reproduce.md)。旧结果SHA保护及vendor清洁性见audit/final_integrity.json。图表来源旁存*.sources.json，没有虚构算法轨迹/训练曲线。

## 真实动态轨迹与诊断图

下图是无排液诊断的三种子生产动态，不是原配方或学习算法比较。

![产品、菌体和底物真实轨迹](figures/03_production_no_discharge.png)

![积分时钟和产物差异](figures/01_clock_and_product.png)

![原小时配方失败及调节状态](figures/05_hour_recipe_failure.png)

其余PNG及同名矢量PDF：[配方对照](figures/02_recipe_and_clock_diagnostics.png)、[执行输入](figures/04_executed_inputs.png)、[裁剪敏感性](figures/06_floor_sensitivity.png)、[求解器收敛](figures/07_solver_convergence.png)、[C++静态差异](figures/08_cpp_source_semantics.png)。完整机理、单位和接口问题见[源码审计](source_audit.md)。
