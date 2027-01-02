# 精馏塔约束优化与预测控制

[English](README_EN.md) · [数学模型与实现](docs/method.md) · [实验结果](docs/results.md) · [复现指南](docs/reproduce.md) · [来源与许可](docs/sources.md)

Python · CasADi · QRQP · do-mpc · IPOPT

塔顶组分需要跟踪四段目标值，回流比每步最多变化0.1。为研究有限动作幅度下的跟踪表现，我在epelRL精馏塔模型上实现了约束预测控制和输出反馈NMPC，设计了两组独立的闭环对照实验。

| 研究问题 | 观察结果 |
|---|---|
| 预测器需要保留输出历史吗？ | 6个工况中，移除历史项后IAE和TV均上升。平均IAE从1.67升至4.44。 |
| NMPC能否减少执行器动作？ | 相对跟踪型PID，平均TV下降10.24%，但仅3/8个工况下降，平均IAE增加4.91%。 |

![上漂工况的输出及回流比轨迹回放](figures/response.gif)

*参数向上漂移工况的仿真记录回放。蓝线保留输出历史，橙线移除历史，虚线为目标。播放时间与物理时间无关。[静态图](figures/history.png)*

## 01　预测模型和约束分别起了什么作用？

[FFDL预测器](src/ffdl.py)根据输入输出增量在线估计伪梯度，向前预测10步，优化5个动作增量。通过下三角矩阵将回流比幅值约束写入QP，QRQP返回失败状态时改用SLSQP求解同一问题。

| 6工况等权平均 | IAE ↓ | TV ↓ |
|---|---:|---:|
| FFDL + 约束QP | 1.669 | 10.695 |
| 去掉预测中的输出历史 | 4.437 | 27.195 |
| 无约束求解后限幅 | 1.695 | 10.987 |
| PID | 1.688 | 7.431 |

固定控制器参数后，移除输出历史项使6个工况的平均IAE从1.669升至4.437。与PID相比，完整FFDL-QP的平均IAE略降（1.688→1.669），回流比总变差TV则从7.431增至10.695。这组权重未同时满足IAE降低10%和TV不超过PID的1.1倍两个目标。下一步可提高输入增量惩罚权重，比较跟踪误差与输入波动的变化。

## 02　平均值掩盖了哪些工况差异？

[标称NMPC](src/nmpc.py)使用32个组分状态和归一化回流比构成内部模型，以塔顶测量校正输出偏差，预测20步。在相同测试集上同时比较跟踪型和平滑型PID。

![8个工况的回流比总变差差值](figures/difference.png)

| 8工况等权平均 | IAE ↓ | TV ↓ |
|---|---:|---:|
| 跟踪型PID | 1.494 | 8.012 |
| 平滑型PID | 1.512 | 7.261 |
| 标称输出反馈NMPC | 1.567 | 7.191 |

两项噪声测试中，平均TV从13.99降至7.91。其余6项中从6.02升至6.95。若优先控制动作量，平滑型PID也是值得比较的方案。各组相对挥发度不同，不能据此单独归因于测量噪声。

[逐工况数据、求解耗时和局限](docs/results.md) · [全部13组汇总](data/summary.csv)

## 03　控制回路

~~~mermaid
flowchart LR
    T[Current target] --> C[PID / FFDL-QP / NMPC]
    C --> A[Reflux amplitude and rate limits]
    A --> P[Distillation model]
    P --> Y[Top composition]
    Y --> M[Measurement with optional noise]
    M --> C
    A -->|Executed reflux| C
    Y --> E[Evaluation only]
    A --> E
~~~

主对照只使用测量、执行动作和共同初值。额外读取真实状态与参数的参考组单独标记。没有在真实装置或机器人上验证实时性、节能收益或泛化能力。

## 04　快速核验

在仓库根目录使用Python 3.11运行，无需安装第三方依赖。

~~~bash
python verify.py
python explorer.py
~~~

第二条命令生成可离线打开的交互式轨迹对照页explorer.html。第一条命令校验90条闭环轨迹、27,000步记录及配置摘要，输出13行方法汇总。IAE为真实组分的绝对跟踪误差积分，TV为实际回流比增量绝对值之和，二者越小越好。两套测试使用不同工况，只做组内比较。

[安装与批量重跑](docs/reproduce.md) · [回归测试](tests/test_archive.py) · [控制器测试](tests/test_control.py) · [绘图脚本](plot.py)

动力学模型需另行准备。仓库包含个人控制与评测实现以及注明来源的参考实现，第三方授权范围见[来源说明](docs/sources.md)。
