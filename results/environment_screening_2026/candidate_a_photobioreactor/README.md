# PC-Gym 光生物反应器 复现

从项目根执行（先运行 tests）：

```powershell
.\.venvs\pcgym\Scripts\python.exe -m screening.run smoke photo
.\.venvs\pcgym\Scripts\python.exe -m screening.run experts photo
.\.venvs\pcgym\Scripts\python.exe -m screening.run headroom photo
.\.venvs\pcgym\Scripts\python.exe -m screening.run train photo
```

train读取admission.json，当前No-Go会记录0步并退出。已有科学结果请保留，新计算使用新的D盘副本。详细结果见[report.md](report.md)，固定上游SHA见[source_audit.md](source_audit.md)。
