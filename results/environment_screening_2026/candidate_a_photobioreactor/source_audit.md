# PC-Gym 源码/目标审计

固定SHA `fbfb36bf84b494cd157cff88292e1fd1b864cee5`，对应[原仓库](https://github.com/MaximilianB2/pc-gym/tree/fbfb36bf84b494cd157cff88292e1fd1b864cee5)。本地路径vendor/pc-gym，跟踪文件未修改。核对model_classes.py、pcgym.py、integrator.py、环境基础tests及[光生产文档](https://github.com/MaximilianB2/pc-gym/blob/fbfb36bf84b494cd157cff88292e1fd1b864cee5/docs/env/photoproduction.md)。该提交tests没有专门的photobioreactor参数测试；本研究补充实际原生运行和独立积分比对，未声称上游全测试套件已跑。

模型标识photobioreactor→photo_production；状态[c_x,c_N,c_q]，输入[I,F_N]。参数u_m=.0572、u_d=0、Y_NX=504.5、k_m=.00016、k_d=.281、k_sq=23.51、K_Nq=16.89、k_iq=800、k_s=178.9、k_i=447.1、k_N=393.1。方程直接调用原类，不重新手抄。它有生物量生长的硝酸盐饱和、光抑制以及产物降解，但没有体积/总质量状态，不能将c_q直接叫成总产量质量。

make_env要求调用者给N、tsim、x0、a_space、o_space；没有光生产专属默认动作/观察边界。原文档给x0=[.1,20,.01]，但未完整声明所有变量量纲。本轮另外注册I[120,400]、F_N[0,40]和资源预算，图注使用model units。不是从未知默认边界猜出工业安全限。

原包装dt=tsim/N，t从0开始，积分后t+=1，t==N−1即结束。因此原生N60/tsim240实际59次积分、236时长；奖励reward_states=['c_q']只在该终止时刻返回c_q。SP存在时才走跟踪奖励，两者不能混称。reset(seed=...)源码没有据此建立独立随机流；本轮关闭随机噪声/原生不确定参数，仅验证确定性重复，不宣称原接口有噪时按seed即可复现。

原生积分CasADi CVODES每次step重新构建积分器。新任务适配采用原RHS、dt4×60区间=240，RK4每区间8子步，和原生/独立DOP853校核。对所有方法使用共同归一化执行动作、资源预算投影、非负有限原状态检查；没有写回裁剪物理状态。资源投影预留剩余步最小光照。o_space仅观测归一化尺度，不被冒称为硬物理状态上界。

后续结论以新终端浓度任务为对象，不与旧epelRL奖励横比。当前MFAPC、优化配方和名义NMPC在同一目标/动作/资源权限下比较，原生终止差异单独归档，不用于制造性能差。
