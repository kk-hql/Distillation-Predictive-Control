# PenSimPy / SMPL 安装与模型审计

固定版本：PenSimPy `e08fc71fef193448f3ee9a304187dc92b88f3acc`；SMPL `c816917eebfde59d525e325b56d16db07e499531`；fastodeint `7d683eb7d9a13827eeddff40452710dbd9d929f0`。原跟踪文件不改，兼容副本与差异在compat/及optional_import.patch。

- [PenSimPy源码](https://github.com/Mohan-Zhang-u/PenSimPy/tree/e08fc71fef193448f3ee9a304187dc92b88f3acc)
- [SMPL包装器](https://github.com/Mohan-Zhang-u/smpl/blob/c816917eebfde59d525e325b56d16db07e499531/smpl/envs/pensimenv.py)
- [可访问的fastodeint副本](https://github.com/Mohan-Zhang-u/fastodeint/tree/7d683eb7d9a13827eeddff40452710dbd9d929f0)

SMPL默认观察9维：时间、pH、温度、酸/碱/冷却水/加热水流量、罐重、DO；尽管注释声称time unaware，函数实际返回时间，必须看源码。默认6动作：排料、糖补料、油/豆料、通气、背压、加水；PAA按配方固定。PenSimPy原step另可传PAA，共7个操作参数。9维观察不是全部机理状态；当前Python ODE的dy长度33（含2个末尾辅助生长率），不能宣称与导师31状态模型完全相同。

原程序fast=True需要fastodeint，直接导入因缺包失败。PyPI binary下载没有可用发行；旧Quarticai链接不可用，但作者副本已找到并下载。实际pip wheel在缺少CMake处失败，不将静态推断说成编译通过。README要求C++11、CMake、Boost、OpenMP；Windows脚本还混用x86-windows-static及x64编译参数，并依赖CMAKE_TOOLCHAIN_FILE。当前未检测到可用CMake/编译器、WSL未部署，本轮未安装系统工具链。

源码已经提供fast=False的SciPy odeint支路，只是模块顶层无条件import fastodeint阻塞。兼容副本仅将该import变为可选；显式fast=False，未伪造solver模块、未替换方程。原生C++对照未验证，不能宣称与fastodeint数值等价。

**关键问题**：step在求解后把前31个非正状态设为0.001，还会对低DO再次置1。因此只读包装输出无法证明原ODE安全。审计用透明odeint记录器保存原函数的裁剪前结果，不改变其返回；原生裁剪保留并单独量化。另外np.arange(t_start,t_end+h,h)受浮点端点影响会多积一个小步，实际每段solver时长与名义0.2h存在偏差。本轮两批的累计ODE时长231.905h，而标称230h，不能无视此差异与别的模型比较控制收益。

奖励为原生产品增量记账，初始floor/体积会影响首步，故不把前几步正奖励叫作新策略增产。没有为C设计新经济目标、强MFAPC、残差搜索或RL训练，安装/模型审计不等于完整阶段A–E。
