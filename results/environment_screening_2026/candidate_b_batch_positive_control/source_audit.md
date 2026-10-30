# REINFORCE-PSE 源码审计

固定SHA `ce815f3f1a5acda71a786d6d99d8c3fa41e52bb4`，[源码](https://github.com/OptiMaL-PSE-Lab/REINFORCE-PSE/tree/ce815f3f1a5acda71a786d6d99d8c3fa41e52bb4)。原仓库跟踪文件未改。检查README.md、src/models/ode.py、models/__init__.py、config.py、episodes.py、main.py。原始算法PPO/REINFORCE未在本研究重训，不将其当成已验证的Residual TD3结果。

两个连续动作U1/U2均[0,5]，状态y1/y2，x0=[1,0]，时间0–1，默认20个控制区间。目标为y2(T)，没有体积，因此不声称总产品质量。原类以scipy.ode LSODA重置积分；本项目用原system静态函数建立CasADi RHS，RK4四子步，并与原生LSODA及独立DOP853比较。两状态模型是抽象控制基准，不能直接等同导师的光生产方程或工厂校准过程。

**源码与README参数冲突**：SimpleModel默认(a,b,c,d)=(.5,1,1,1)，ComplexModel=(.5,1,.7,.5)；README的两个参数说明相反。本轮以类默认值为准，两模型分开冻结/报告。没有悄悄选择更有利的一套参数。

Simple：y1'=−(U1+aU1²)y1+dU2，y2'=(bU1−cU2)y1。

Complex：y1'=−(U1+aU2²)y1+dU2 y2/(y1+y2)，y2'=(bU1−cU2)y1。

原数学模型允许某些动作将y2推到负值；烟测确实各保存一条负产品轨迹。适配器不裁剪回非负，专家/残差比较逐步检查有限性与y≥−1e−7。两输入完整权限对所有方法相同，资源预算为[5,5]，在时长1内等于原动作上限，并未人为限制U2制造结果。

Complex原LSODA默认容差逐步重置累积偏差3.56e−6，高精度DOP853确认适配误差约1.33e−9；收紧独立LSODA容差后误差约1.43e−9。原始失败日志、诊断CSV与修复均保留。误差门槛没有根据性能放宽。

本轮对强专家的搜索没有≥3%局部余量，故方法阳性训练未启动。不能将成功积分或合成TD3梯度单测称为“验证能学习”。
