# 来源、贡献与使用边界 · Attribution

[首页](../README.md) · [复现](reproduce.md)

- **个人实现**　回流比约束、增量预测与消融、输出反馈NMPC、实验对照、分析、图表、重跑工具和回归测试。模型对象来自外部，数据由仿真产生。
- **Plant**　[epelRL environment](https://github.com/skjw1224/epelRL/tree/6ba5dbf09f7063d9c27eba56424eb3a4e217469a/environment). The external model is not bundled. The test wrapper, scenarios and noise protocol are local. These results do not reproduce a published epelRL benchmark.
- **CFDL**　The Python baseline adapts Sohrab Rezaei’s MFAPC.m, commit 12dbfdd234baba394375eefe7137d3916ededbeb. [Related paper](https://doi.org/10.1109/ICCIA61416.2023.10506351) · [Original MIT notice](../references/CFDL-MIT-LICENSE).
- **FFDL**　[Implementation](../src/ffdl.py) follows the incremental predictor references recorded in the source, including [arXiv:1910.08321](https://arxiv.org/abs/1910.08321) and Entropy 24 (2022), 163. Local extensions include cumulative actuator constraints and the conditional ablation.
- **NMPC**　Architecture references include [pc-gym oracle](https://github.com/MaximilianB2/pc-gym/blob/main/src/pcgym/oracle.py) and [do-mpc tutorial](https://www.do-mpc.com/en/latest/getting_started.html). [pc-gym MIT notice](../references/pcgym-MIT-LICENSE).

Third-party notices apply to the respective material. No blanket license is granted here for the original project code. 第三方许可仅覆盖相应材料，当前版本未指定个人代码的统一开源许可。

## External file hashes

~~~text
distillation.py     d1fb29b60e2c453962373141daaaf0ad735525810e5d0426dcd8424e38b82555
base_environment.py 0a59c648f70464db73d016797ee112fe2c9b47605c1d039265cac98eef772314
~~~
