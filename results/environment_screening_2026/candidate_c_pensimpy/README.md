# PenSimPy 可行性审计复现

原生导入失败与CMake构建失败日志在根audit/。实际SciPy兼容运行：

```powershell
.\.venvs\pensimpy\Scripts\python.exe -m scripts.pensim_feasibility
.\.venvs\pensimpy\Scripts\python.exe -m scripts.pensim_recipe_audit
```

第二个命令也会先执行5步兼容烟测，再运行seed5101/5102两条完整配方。它写candidate_c审计目录，独立重现请使用新D盘项目副本。compat/peni_env_setup_scipy.py由固定原文仅替换可选import生成，差异保留optional_import.patch。fast=False直接调用原scipy.odeint，未部署fastodeint。

recipe_*.csv是包装后的真实轨迹；raw_ode_states.csv是每次积分裁剪前33状态和真实积分时长。不能只看正的recipe轨迹就声称安全。没有专家调参/残差准入/训练模型，当前状态为“待数值与模型语义修复后再筛选”。
