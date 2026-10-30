# GitHub 归档说明

本仓库归档2026-10-30完成的工业过程环境筛选。上传范围包括本项目控制器/运行脚本、冻结配置、真实原始轨迹、全部正负结果、中文报告、20组PNG/PDF、复核与失败日志。

上游环境以五个固定commit的Git子模块保存，保留各仓库原许可证与作者归属。获取完整原始环境：

```powershell
git clone --recurse-submodules https://github.com/kk-hql/control-env-screening-2026.git
```

仓库默认设为私有。虚拟环境、缓存、临时文件和本机绘图运行时定位文件不上传，依赖锁文件与实际版本记录保留。

本次发布仅增加Git归档元数据、入口摘要和复现克隆说明，不改写已完成的科学结果。`results/environment_screening_2026/artifact_inventory.csv`与`audit/custom_source_hashes.csv`描述实验交付快照；根README的发布摘要属于后续说明，不假称为原运行时文件哈希。

实际TD3环境训练为0步：PC-Gym及REINFORCE-PSE两模型未通过预注册残差空间准入；PenSimPy只完成兼容后端配方与原始ODE审计。代码中存在TD3框架不等于学习收益已经验证。

## 后续PenSimPy模型核验归档

`results/pensimpy_model_validation/`是独立后续阶段，未覆盖`results/environment_screening_2026/`。新增兼容层、配置、时钟修复、36条真实批次完整/失败记录、6条完整求解器重放、42项局部检查、8组PNG/PDF、源码/论文对照与专家可行性报告。旧配方查询单位错误明确纠正于新报告；旧结果按SHA保护。没有正式专家优化或TD3训练。原论文只读核对，仓库不上传原文件全文；原生C++构建失败与未完成事项明确保留。
