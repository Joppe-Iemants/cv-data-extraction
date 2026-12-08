[CmdletBinding()]
param([switch]$Overwrite)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Create the project .venv before running evaluation.'
}

$arguments = @('-m', 'cv_extraction.evaluation', '--all-archived')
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
