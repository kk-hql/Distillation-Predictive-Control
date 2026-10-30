# 实际失败与修复

- 首次 git clone 受沙箱 DNS 限制；使用获准的公开源码下载后成功。REINFORCE-PSE 首次 TLS 握手失败，OpenSSL 重试因 Git 内置证书路径含中文失效；正常 Schannel 再试成功，未关闭证书验证。
- Python venv 默认 ensurepip 子进程失败；使用 `--without-pip --system-site-packages` 的只读依赖复用入口成功。不改动任何原 conda 环境。它不是完全隔离的依赖安装，完整新环境重建命令与精确版本另存。
- 初次研究单测 6项中4项失败，原因是 REINFORCE-PSE 源码通过 Python 解包状态，CasADi SX 不支持直接迭代。适配器传 `ca.vertsplit(x)`，原方程不改。photo 实验不受此 B 专用包装问题影响；重跑单测与B原生LSODA对照。
- PenSimPy 导入实际报 `ModuleNotFoundError: fastodeint`。README 指定的 Quarticai/fastodeint URL clone 返回 repository not found。机器未检测到 cl/g++/cmake，WSL未安装；没有伪称完成编译或完整批次。
- complex 原生 LSODA 默认容差重置积分与适配器累计偏差3.56e−6，未达2e−6回归门槛。独立 DOP853 表明适配器误差仅约1.33e−9，差异来自原生默认LSODA。保留诊断CSV，并将独立LSODA重放容差收紧至1e−10/1e−12；原有2e−6精度门槛不放宽，研究用方程、RK4与目标不改。Windows wheel探查也实际返回 fastodeint 无匹配发行版。
- 初次绘图命令误用全局Python3.13，缺少casadi，未产出图；改用已验证的本项目pcgym venv后18组图全部输出。两次临时内联诊断/联系表命令有PowerShell引号语法错误，均在执行前失败，已改为落盘脚本，未改变科学实验。
- 找到作者Mohan-Zhang-u/fastodeint副本并固定SHA。实际wheel构建在“CMake must be installed”失败，完整日志保留。发现原SciPy后端后，以可选import兼容副本完成真实5步及两完整批次。裁剪前状态与时钟偏差单列审计；不以绕过import宣称native安装成功。
