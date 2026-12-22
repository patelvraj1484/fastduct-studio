param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot ".ultralytics"
if (-not (Test-Path $env:YOLO_CONFIG_DIR)) {
    New-Item -ItemType Directory -Path $env:YOLO_CONFIG_DIR | Out-Null
}

$PythonCandidates = @(
    (Join-Path $PSScriptRoot ".venv\Scripts\python.exe"),
    (Join-Path $PSScriptRoot "venv\Scripts\python.exe")
)
$PythonExe = $PythonCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $PythonExe) {
    $PythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($PythonCmd) {
        $PythonExe = $PythonCmd.Source
    }
}
if (-not $PythonExe) {
    Write-Error "Python executable not found. Create a virtual environment at .venv or add 'python' to PATH."
    exit 1
}

Write-Host "Starting FastDuct Inspector at http://127.0.0.1:$Port" -ForegroundColor Cyan
& $PythonExe -m uvicorn backend.server:app --host 127.0.0.1 --port $Port
