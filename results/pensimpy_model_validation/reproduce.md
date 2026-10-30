# 复现说明与证据边界

本轮代码/配置和数据独立于旧筛选。克隆必须使用`--recurse-submodules`，三个相关vendor SHA见audit/source_environment.json。没有TD3训练或正式MFAPC调参。原始CSV中失败前缀也是交付物，不得过滤后只报完整批次。

## 本机实际环境

`.venvs/pensim_validation`使用Python3.11.16，以`--without-pip --system-site-packages`只读复用`D:/downloadedge/anaconda/envs/pcgym`的数值包，**不是完全隔离依赖**。cmake/ninja/pybind11仅安装到新venv的prefix，没有修改已有Anaconda环境。实际包版本和源码SHA分别在audit/validation_environment.json、audit/source_environment.json；`requirements-pensim-validation.txt`给出可移植的依赖版本。所有新增运行数据/构建记录在D盘本项目下。

在新机器的D盘建立完全独立环境（以下安装命令是重建建议，不冒称本机采用了相同安装方式）：

```powershell
git clone --recurse-submodules https://github.com/kk-hql/control-env-screening-2026.git D:\Work\control-env-screening-2026
Set-Location D:\Work\control-env-screening-2026
$env:TEMP=Join-Path $PWD '.tmp'
$env:TMP=$env:TEMP
$env:PIP_CACHE_DIR=Join-Path $PWD '.cache\pip'
$env:MPLCONFIGDIR=Join-Path $PWD '.cache\matplotlib'
New-Item -ItemType Directory -Force .tmp,.cache\pip,.cache\matplotlib | Out-Null
py -3.11 -m venv .venvs\pensim_validation
.\.venvs\pensim_validation\Scripts\python.exe -m pip install -r requirements-pensim-validation.txt
```

## 重跑真实诊断

先确认新的输出目录不同于冻结交付目录。runner对已有summary跳过，不把未完成失败当成功。各失败保留原始前缀、堆栈与状态/参数；运行速度影响每区间5s计算上限，慢机器的超限位置可能不同，不得把预算失败等同数学无解。

```powershell
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m unittest discover -s tests -p test_pensim_validation.py -v
.\run_pensim_validation.ps1 -ResultsDir results/pensimpy_validation_reproduction
```

新输出目录由`PENSIM_VALIDATION_RESULTS_DIR`控制，可逐项运行：

```powershell
$env:PENSIM_VALIDATION_RESULTS_DIR='results/pensimpy_validation_reproduction'
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.audit_pensim_sources
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.run_pensim_validation --seed 5101
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.run_pensim_validation --seed 5102
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.run_pensim_validation --seed 5103 --variant no_harvest_reference
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.pensim_extra_diagnostics
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.pensim_solver_checks --seed 5101
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.pensim_solver_checks --seed 5102
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.summarize_pensim_validation
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m figures.plot_pensim_validation
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.qa_pensim_figures
```

模型审计和论文对应是人工核读文件，不从数值结果自动推出。若需重新定位原稿：

```powershell
.\.venvs\pensim_validation\Scripts\python.exe -X utf8 -m scripts.audit_pensim_paper --paper D:\TEST\mul-change2\references\paper-ver1.docx
```

该脚本只读原稿，输出身份/段落哈希，不复制全文；原稿不在GitHub，需用户/老师合法提供。论文表中P编号包含表格的非空段落。

## 原生构建记录

实际配置使用独立venv中的CMake和Ninja：

```powershell
$cmake=Join-Path $PWD '.venvs\pensim_validation\Lib\site-packages\cmake\data\bin\cmake.exe'
$ninja=Join-Path $PWD '.venvs\pensim_validation\Scripts\ninja.exe'
& $cmake -S vendor/fastodeint -B results/pensimpy_native_retry -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja"
```

本机configure失败于未找到C/C++编译器，未进入编译/链接，更未成功import/integrate。`native_build/`保留失败配置日志，`wsl_status.json`显示WSL未安装。Boost完整头文件和编译器也属于后续工具链要求；安装Python构建工具不等于原生扩展已经可用。静态方程差异在C++构建前已确认，直接一致性测试必须以后另做。

## 文件口径

`states_controls.csv`记录名义批次时间、P/X/S、罐存、奖励、pH/T及执行输入；`raw_intervals.csv`记录每区间初态、raw/post全部33积分分量、31参数、请求时钟、求解状态/代价。末步原pH存储变换由记录的H+明确转换，未二次取log。失败未完成区间的RHS上下文在summary.json，不能把最后有效P当230h终端产量。runtime秒数不用于算法优劣比较。

图01保留旧分钟查询隔离时钟；图02含不同配方/排液条件，非控制算法比较；图03–04为无排液诊断生产过程；图05为失败；图06为floor敏感性；图07为SciPy跨方法；图08为C++表达式静态差异。没有训练曲线或MFAPC/TD3性能图。审核图和导出检查在audit/figure_contact.png及figure_file_checks.json。

最终执行`scripts.finalize_pensim_validation`验证所有旧结果SHA、vendor清洁性，并输出本阶段source哈希和artifact_inventory.csv。不要调用旧`scripts.finalize_delivery`重写原筛选快照。
