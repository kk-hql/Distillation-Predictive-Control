param([string]$ResultsDir='results/pensimpy_validation_reproduction')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PENSIM_VALIDATION_RESULTS_DIR=$ResultsDir
$env:PYTHONIOENCODING='utf-8'
$env:TEMP=Join-Path $PSScriptRoot '.tmp'
$env:TMP=$env:TEMP
$env:MPLCONFIGDIR=Join-Path $PSScriptRoot '.cache\matplotlib'
$env:PIP_CACHE_DIR=Join-Path $PSScriptRoot '.cache\pip'
New-Item -ItemType Directory -Force $env:TEMP,$env:MPLCONFIGDIR,$env:PIP_CACHE_DIR | Out-Null
$python=Join-Path $PSScriptRoot '.venvs\pensim_validation\Scripts\python.exe'
function Run-Python([string[]]$Arguments) {
    & $python -X utf8 @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed: $Arguments" }
}
Run-Python @('-m','scripts.audit_pensim_sources')
foreach ($seed in 5101,5102) { Run-Python @('-m','scripts.run_pensim_validation','--seed',"$seed") }
Run-Python @('-m','scripts.run_pensim_validation','--seed','5103','--variant','no_harvest_reference')
Run-Python @('-m','scripts.pensim_extra_diagnostics')
foreach ($seed in 5101,5102) { Run-Python @('-m','scripts.pensim_solver_checks','--seed',"$seed") }
Run-Python @('-m','scripts.summarize_pensim_validation')
Run-Python @('-m','figures.plot_pensim_validation')
Run-Python @('-m','scripts.qa_pensim_figures')
# Reports contain manually reviewed source/paper context: preserve that context separately.
foreach ($name in 'source_audit.md','mfapc_feasibility.md','reproduce.md','protocol.md') {
    $source=Join-Path $PSScriptRoot "results\pensimpy_model_validation\$name"
    $target=Join-Path $PSScriptRoot "$ResultsDir\$name"
    if ((Resolve-Path -LiteralPath $source).Path -ne [IO.Path]::GetFullPath($target)) { Copy-Item -LiteralPath $source -Destination $target }
}
$paperTarget=Join-Path $PSScriptRoot "$ResultsDir\paper"
New-Item -ItemType Directory -Force $paperTarget | Out-Null
foreach ($name in 'model_correspondence.md','model_correspondence.csv','source_inventory.json','paragraph_index.csv') {
    $source=Join-Path $PSScriptRoot "results\pensimpy_model_validation\paper\$name"
    $target=Join-Path $paperTarget $name
    if ((Resolve-Path -LiteralPath $source).Path -ne [IO.Path]::GetFullPath($target)) { Copy-Item -LiteralPath $source -Destination $target }
}
Run-Python @('-m','scripts.report_pensim_validation')
Run-Python @('-m','scripts.finalize_pensim_validation')
