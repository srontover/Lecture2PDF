[CmdletBinding()]
param(
    [string]$Python,
    [switch]$LocalOnly,
    [switch]$WithOCR,
    [switch]$RunTests
)

$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $Executable $($Arguments -join ' ')"
    }
}

$venv = Join-Path $PSScriptRoot '.venv'
$venvPython = Join-Path $venv 'Scripts\python.exe'
$versionCheck = @('-c', 'import sys; sys.exit(0 if sys.version_info[:2] in ((3,11), (3,12)) else 1)')

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    if ($Python) {
        $launcher = $Python
        $launcherArgs = @()
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $launcher = 'py'
        $launcherArgs = @('-3.12')
        & $launcher @launcherArgs @versionCheck 2>$null
        if ($LASTEXITCODE -ne 0) {
            $launcherArgs = @('-3.11')
        }
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        $launcher = 'python'
        $launcherArgs = @()
    } else {
        throw 'Install Python 3.11 or 3.12, or pass its full executable path with -Python.'
    }
    Invoke-Checked $launcher ($launcherArgs + $versionCheck)
    Invoke-Checked $launcher ($launcherArgs + @('-m', 'venv', $venv))
}

Invoke-Checked $venvPython $versionCheck
$pip = @('-m', 'pip', 'install', '-r', (Join-Path $PSScriptRoot 'requirements.txt'))
if (-not $LocalOnly) {
    $pip += @('-r', (Join-Path $PSScriptRoot 'requirements-njupt.txt'))
}
if ($WithOCR) {
    $pip += @('-r', (Join-Path $PSScriptRoot 'requirements-ocr.txt'))
}
Invoke-Checked $venvPython $pip
Invoke-Checked $venvPython @('-m', 'pip', 'check')

if ($RunTests) {
    Push-Location -LiteralPath $PSScriptRoot
    try {
        Invoke-Checked $venvPython @('-m', 'unittest', 'discover', '-s', 'tests')
    } finally {
        Pop-Location
    }
}

Write-Host "Lecture2PDF installed: $venvPython"
