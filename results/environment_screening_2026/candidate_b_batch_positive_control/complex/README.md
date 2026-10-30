# REINFORCE-PSE Complex 复现

从项目根执行（先运行 tests）：

```powershell
.\.venvs\reinforce\Scripts\python.exe -m screening.run smoke complex
.\.venvs\reinforce\Scripts\python.exe -m screening.run experts complex
.\.venvs\reinforce\Scripts\python.exe -m screening.run headroom complex
.\.venvs\reinforce\Scripts\python.exe -m screening.run train complex
```

train读取admission.json，当前No-Go会记录0步并退出。已有科学结果请保留，新计算使用新的D盘副本。详细结果见[report.md](report.md)，固定上游SHA见[source_audit.md](source_audit.md)。
