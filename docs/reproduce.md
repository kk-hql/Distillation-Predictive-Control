# 复现指南 · Reproduction

[中文首页](../README.md) · [English](../README_EN.md)

## A. Offline audit / 离线核验

Use Python 3.11 from the repository root. No packages or external model are needed for the following commands.

~~~bash
python verify.py
python explorer.py
~~~

第一条校验SHA256SUMS中记录的配置和CSV并重算指标，第二条生成离线交互页explorer.html。该页可双击打开，无须启动服务器。SHA256SUMS用于检测意外变动，不能证明数据来源。

## B. Simulation / 仿真环境

Use an independent Python 3.11 environment. The external model must match [epelRL at commit 6ba5dbf](https://github.com/skjw1224/epelRL/tree/6ba5dbf09f7063d9c27eba56424eb3a4e217469a/environment). Prepare distillation.py and base_environment.py in the same directory. Only use a trusted copy. The runner checks both files against the archived SHA-256 values, allowing LF/CRLF conversion.

Windows PowerShell，按本机情况调整外部模型目录。

~~~powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$model = "..\epelRL\environment"
& $py run.py qp FFDL_QP test_low_147 --environment $model --check-only
& $py run.py qp all test_low_147 --environment $model --output qp-replay.csv
& $py run.py nmpc all test_low_1485 --environment $model --output nmpc-replay.csv
& $py -m unittest discover -s tests -v
& $py plot.py
~~~

Linux / bash (commands provided, platform not tested locally)

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
model=../epelRL/environment
python run.py qp FFDL_QP test_low_147 --environment "$model" --check-only
python run.py qp all test_low_147 --environment "$model" --output qp-replay.csv
python run.py nmpc all test_low_1485 --environment "$model" --output nmpc-replay.csv
python -m unittest discover -s tests -v
python plot.py
~~~

Replace either method or scenario with **all** for a batch. Both set to all runs a full suite and may be slow. See [QP](../data/qp/metrics.csv) and [NMPC](../data/nmpc/metrics.csv) for valid pairs. A new output filename is required on each run if using --output. Differences of 1e-6 or more in IAE, TV or RMSE trigger a nonzero exit. Solver and platform differences can affect results. Plotting rewrites the generated figures.

## C. What was checked / 实测范围

- Windows，Python 3.11.16。空白虚拟环境完成标准库数据核验。已有科学计算环境完成绘图、9项测试和13次各300步回归。未在空白环境重装完整依赖。
- [QP回归](../data/qp/replay.csv)和[NMPC回归](../data/nmpc/replay.csv)各取一个低相对挥发度工况，覆盖两组全部方法。原始90条轨迹全部重新核算，未逐条重新仿真。
- A clean standard-library environment passed the offline audit. Full simulations used an existing scientific Python environment. Thirteen controller/case pairs were replayed, one case per method. The 90 archived trajectories were checked separately.
- CasADi may emit legacy integrator or NumPy compatibility warnings. The pinned versions reflect the tested environment. No solver upgrades were tested.

## Data dictionary

- step, reference, true_y, measured_y — step index, setpoint, simulated output and sensor reading.
- R, delta_R — applied reflux ratio and change over the interval.
- plan_violation — controller diagnostic for planned constraint residuals. Clipping baselines can have infeasible unconstrained plans.
- controller_seconds — elapsed controller computation in the NMPC suite, excluding plant integration.
- Method-specific diagnostics may contain NaN where inapplicable. Time steps are expressed in model units.
