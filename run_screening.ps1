param([string]$ResultsDir='results/environment_screening_2026')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:SCREENING_RESULTS_DIR=$ResultsDir
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$env:TEMP=Join-Path $PSScriptRoot '.tmp'; $env:TMP=$env:TEMP
$env:PIP_CACHE_DIR=Join-Path $PSScriptRoot '.cache\pip'
$env:MPLCONFIGDIR=Join-Path $PSScriptRoot '.cache\matplotlib'
$photoPython=Join-Path $PSScriptRoot '.venvs\pcgym\Scripts\python.exe'
$batchPython=Join-Path $PSScriptRoot '.venvs\reinforce\Scripts\python.exe'
& $photoPython -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Research tests failed' }
foreach ($modelName in @('photo','simple','complex')) {
    $candidatePython=if ($modelName -eq 'photo') { $photoPython } else { $batchPython }
    foreach ($stageName in @('smoke','experts','headroom','train')) {
        & $candidatePython -u -m screening.run $stageName $modelName
        if ($LASTEXITCODE -ne 0) { throw "$modelName / $stageName failed" }
    }
}
& $photoPython -m scripts.audit_results
if ($LASTEXITCODE -ne 0) { throw 'Result integrity audit failed' }
& $photoPython -m scripts.numerical_replay
if ($LASTEXITCODE -ne 0) { throw 'High-precision replay failed' }
& $photoPython -m figures.plot_screening
if ($LASTEXITCODE -ne 0) { throw 'Figure generation failed' }
& $photoPython -m scripts.report
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed' }
Write-Output 'Core A/B screening finished; PenSimPy installation/compatibility audit is documented separately in scripts/pensim_feasibility.py and scripts/pensim_recipe_audit.py.'
