# GitHub 环境研究筛选 + Codex 预实验任务（2026-10-30）

## 目标

优先验证已存在的工业过程模拟环境是否具备**强 MFAPC / 强非学习专家之上可重复的残差改进空间**，再决定是否训练 Residual TD3。禁止为了制造正面结果而削弱专家或使用测试集调参。

当前基准仓库 `https://github.com/kk-hql/mul-change2` 在旧 CSTR、DISTILLATION、PENICILLIN 等任务已有充分 No-Go 证据。不要重启旧任务或覆盖其结果；新实验放在 `D:\TEST\control_env_screening_2026` 独立目录。

## 实际确认的外部项目

### A. PC-Gym：Photobioreactor（**新控制任务首选**）
- 仓库：https://github.com/MaximilianB2/pc-gym
- 文件：https://github.com/MaximilianB2/pc-gym/blob/main/src/pcgym/model_classes.py
- 文档：https://github.com/MaximilianB2/pc-gym/blob/main/docs/env/photoproduction.md
- 入口映射：模型名称 `photobioreactor`，对应 `photo_production` 类（注意不是 `photo_production` 作为外部模型标识）。
- 三个物理状态 `[c_x, c_N, c_q]`（生物量、硝酸盐、藻蓝蛋白浓度）；两个动作 `[I,F_N]`（光强、硝酸盐进料）。与导师论文的两状态 ODE 不是相同方程！
- 先用 Gym 环境默认定义进行物理验证，再**另外预注册**有限批次产品优化任务，优化终端 `c_q(T)`（如有浓度/质量区别需明确）与资源/动作约束；不要误把普通 SP 跟踪奖励当作终端产量奖励。
- 在新目标下开发与校准强非学习专家（经济型 MFAPC、滚动规划/参数辨识 MPC 等）；不能直接沿用旧 CSTR 的单输入 MFAPC。
- 需要确认 `make_env` 的 `x0`、`a_space`、`o_space`、`N`、`tsim`、初始参数及终止语义，先通过源代码和 tests 验证，不自行猜测边界。

### B. REINFORCE-PSE：批次生物过程（**方法阳性对照**）
- 仓库：https://github.com/OptiMaL-PSE-Lab/REINFORCE-PSE
- ODE：https://github.com/OptiMaL-PSE-Lab/REINFORCE-PSE/blob/master/src/models/ode.py
- README：https://github.com/OptiMaL-PSE-Lab/REINFORCE-PSE/blob/master/README.md
- 简单/复杂两状态批过程，两个动作 U1/U2 在 [0,5]，终端产物 y2(T) 最大化。公开代码用 PPO/REINFORCE，不自带 MFAPC+RPL；改造需另外实现。
- 与导师论文 ODE 光生产有模型家族联系，但**参数和细节不能直接视作相同模型**。
- 作用是验证流程确实能学习、奖励和残差动作语义正确；不应将复现已知结果作为新论文创新。
- 原 conda 依赖较老：不要强行在主要研究环境里安装旧版 torch；先用 Python 3.10/3.11 + NumPy/SciPy/PyTorch 新建兼容入口，回归比对原方程。

### C. SMPL / PenSimPy：Penicillin（**向导师方向靠近**）
- SMPL：https://github.com/Mohan-Zhang-u/smpl
- 论文：https://papers.neurips.cc/paper_files/paper/2022/hash/a9b3d7f65eebb083e5c7f8cf10e52528-Abstract-Datasets_and_Benchmarks.html
- PenSimEnv 文档：https://smpl-env.github.io/smpl-document/pensimenv.html
- PenSimPy：https://github.com/Mohan-Zhang-u/PenSimPy
- 旧环境接口常见为 9 维观察和 6 维动作；底层 IndPenSim 模型维数不等于观察维数，也不能未经验证宣称与导师的 31 状态 PenSim 完全一致。
- 文档报道在配方基准上，Bayesian Optimization 的最好一次约增产 12%、平均约 4%，**不是 Residual TD3 对强 MFAPC 的已验证提升**。
- 先验证 Windows/WSL2 对 `fastodeint` 的编译兼容；建议在 WSL2 Ubuntu 下独立部署；可能需要 C++/Boost/OpenMP。
- SMPL 同时有 MAbEnv、BeerFMTEnv，但 MAbEnv 大维度且复杂，不作为第一轮轻量训练对象。

### D. AIO-Gym：Quadruple-Tank（**易部署替代**）
- 仓库：https://github.com/supcon-international/AIO-Gym
- Python Gymnasium：https://github.com/supcon-international/AIO-Gym/tree/main/aiogym
- `env.py`：https://github.com/supcon-international/AIO-Gym/blob/main/aiogym/env.py
- `train_sac.py`：https://github.com/supcon-international/AIO-Gym/blob/main/aiogym/train_sac.py
- `oracle.py`：https://github.com/supcon-international/AIO-Gym/blob/main/aiogym/oracle.py
- 注意其 Quadruple 实际是 4 水箱液位 + 温度耦合系统，动作包含**2 泵 + 4 加热器**，并非经典四水箱仅 2 泵控制；初期可限定泵控制并固定加热器，但必须给所有对照组相同的动作权限，不能隐式改变研究问题。
- 既有 KPI、economic、track 奖励模式以及 CasADi NMPC oracle；选择一个主目标并冻结。新且主要为演示/工程仓库，物理外推和论文证据需谨慎。
- 快速验收命令（Windows PowerShell，项目根目录）：`python aiogym/tests/test_parity.py`，`python aiogym/train_sac.py --scenario quadruple --steps 3000 --n-envs 1`。此处 SAC 为环境基础训练烟测，**不是 RPL 结论**。

### E. AgentTwin（**高复杂度备用**）
- https://github.com/alqithami/AgentTwin
- TEP，PI+残差 SAC、安全 QP、5 种工况、12 维连续残差以及分层 PPO。真实论文虽发布，但有部分场景下存活时间短于 PI 的重要限制，不能作为“保证 RL 提升”示例。
- 仅当前三个候选均 No-Go 且导师要求复杂鲁棒工业控制时考虑。

## Codex 应执行的步骤（不要只产出分析文档）

1. **隔离工程**：创建 `D:\TEST\control_env_screening_2026`，分别 clone 原始仓库，记录 SHA；不修改历史 `mul-change2` 的 `main` 和任何负结果。每个候选独立虚拟环境，记录 Python/依赖版本。
2. **优先顺序**：A（PC-Gym Photobioreactor）→ B（REINFORCE-PSE 阳性对照）→ C（PenSimPy）→ D（AIO-Gym 替代），不要一口气训练 4 个候选。若 A 的 setup 有问题先排查；只有有明确原因才换。
3. **基础运行测试**：跑 2–3 条完整过程轨迹，检查无 NaN、控制边界、状态和奖励、单位、时间步、随机种子复现；输出单次 2D/3D 状态曲线。
4. **冻结主目标**：光生产/青霉素等批过程使用终端产物总质量或浓度（定义清楚）作为主指标，同时控制资源、TV、约束；跟踪型多变量系统使用 IAE/RMSE 加动作/能源惩罚。不要同时混比不同目标，也不能“换一个奖励得到正结果”后再声称同目标改进。
5. **强专家**：构建 MFAPC（必须有多步滚动预测、合法多输入伪梯度估计及实际执行动作反馈）、PID/recipe、合理 MPC/NMPC 或开放环节配方优化；使用开发集调参，冻结一组强专家，并记录数据/计算成本。若 MFAPC 未能稳定工作，不要假称它已经是合理专家。
6. **残差空间前测**：在独立开发状态上做单步 + 短块残差搜索，配对比较整个剩余批次回报（固定未来噪声）。同场景包含正/负残差、随机残差、零残差。事后最优是离线乐观上界，不能作为在线策略结论。
7. **Pilot 准入建议**（预注册，可根据物理规模调整并解释）：残差搜索在多种开发/验证工况上出现≥3% 的终端目标改善可能性，同时无新增安全违例、资源或动作代价没有不可接受增长；若改善局限 <1% 或集中于极少状态，No-Go，避免无意义训练。此为研究决策门槛，不是已有事实。
8. **真正 Pilot**：有准入才运行 3 种子 * 每种子 10k–20k 在线步的 Residual TD3（具体按完整 batch 长度与单步速度核算），并配对比较 MFAPC、纯 RL、固定残差、保护残差、匹配幅度随机残差。若仿真时间过高，减少预算，但在报告中标为 smoke/pilot，不提前声称收敛。
9. **成功标准**：在预先划定的验证工况上，学习残差稳定优于强专家和非学习残差；主目标提升可解释（比如批次产量显著正向、统计不确定性较小），且没有以约束失败或极端 TV 交换。只有达标才开新独立测试集，扩大到 5–10 个种子。不能用盲测集再挑选环境或超参数。
10. **必要图表**：批次产品浓度/质量曲线、原料/底物浓度、两个操作量及 TD3 残差、训练学习曲线、主目标 vs 动作代价散点图、不同工况柱/箱线图、显著性和失败记录。

## 交付文件结构

```
results/environment_screening_2026/
  candidate_a_photobioreactor/
  candidate_b_batch_positive_control/
  candidate_c_pensimpy/
  candidate_d_aiogym/
  comparison_summary.csv
  decision.md
  figures/
  audit/
  run_manifest.json
```

每个候选包含 `README`（复现命令）、`source_audit.md`、`expert_baselines.csv`、`residual_headroom.csv`、`pilot_results.csv`（仅完成训练时）、`training_logs/`、`checkpoints/`、`figures/`、`report.md`。结果中注明训练/验证/最终测试划分、训练种子、评估种子、模型提交 SHA、总交互次数、耗时、失败数和置信区间。

## 重要提醒

- 这份任务书对应的是**GitHub 源码审查和预实验设计**。截至制作时，候选仓库没有在本对话环境里完成真实训练；不得把文档中的潜在效果写成实验成果。
- 如果强专家后没有足够残差空间，正确结论仍然是 No-Go；不要为获取正面结果人为降低专家性能。
- 老师论文中 ODE/SDE 光生产与 PenSim 模型的状态/动作/奖励和候选环境不完全相同，需要逐项对照，而不是仅凭名字匹配。
