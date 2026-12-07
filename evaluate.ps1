[CmdletBinding()]
param([switch]$Overwrite)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Create the project .venv before running evaluation.'
}

$manifestPath = Join-Path $PSScriptRoot 'data/manifest.json'
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$runIds = @($manifest.archived_runs.PSObject.Properties.Name)
if ($runIds.Count -eq 0) {
    throw 'The manifest contains no archived runs.'
}

$arguments = @('-m', 'cv_extraction.evaluation', '--run-ids') + $runIds
if ($Overwrite) {
    $arguments += '--overwrite'
}

$previousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
    & $python @arguments
    $exitCode = $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
exit $exitCode
