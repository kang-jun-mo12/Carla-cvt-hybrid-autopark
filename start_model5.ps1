[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraInferenceArgs
)

$ErrorActionPreference = "Stop"

$Repo = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$Parent = Split-Path -Parent $Repo
$Runner = Join-Path $Repo "run_caa_grid_cvt_parking_inference.ps1"
$CheckpointRelative = "checkpoints\caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719\best.pt"
$Checkpoint = @(
    (Join-Path $Repo $CheckpointRelative),
    (Join-Path $Parent $CheckpointRelative)
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1

if (-not (Test-Path -LiteralPath $Runner)) {
    throw "Inference runner not found: $Runner"
}
if (-not $Checkpoint -or -not (Test-Path -LiteralPath $Checkpoint)) {
    throw "Model 5 checkpoint not found: $Checkpoint"
}
$Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path

$CarlaRoot = @($env:CARLA_ROOT, $Repo, $Parent) |
    Where-Object { $_ } |
    Where-Object {
        Test-Path -LiteralPath (Join-Path $_ "WindowsNoEditor\PythonAPI\carla")
    } |
    Select-Object -First 1
if (-not $CarlaRoot) {
    throw "CARLA 0.9.15 was not found. Set CARLA_ROOT."
}
$env:CARLA_ROOT = $CarlaRoot

$CarlaPython = @(
    $env:CARLA_PYTHON_EXE,
    (Join-Path $Repo ".python370\python.exe"),
    (Join-Path $Repo ".venv370\Scripts\python.exe"),
    (Join-Path $Parent ".python370\python.exe"),
    (Join-Path $Parent ".venv370\Scripts\python.exe")
) | Where-Object { $_ } |
    Where-Object { Test-Path -LiteralPath $_ } |
    Select-Object -First 1
if (-not $CarlaPython) {
    throw "CARLA Python 3.7 was not found. Set CARLA_PYTHON_EXE."
}
$env:CARLA_PYTHON_EXE = $CarlaPython

$WorkerPython = @(
    $env:CVT_WORKER_PYTHON,
    (Join-Path $Repo ".venv-train311\Scripts\python.exe"),
    (Join-Path $Parent ".venv-train311\Scripts\python.exe")
) | Where-Object { $_ } |
    Where-Object { Test-Path -LiteralPath $_ } |
    Select-Object -First 1
if (-not $WorkerPython) {
    throw "CVT worker Python was not found. Set CVT_WORKER_PYTHON."
}
$env:CVT_WORKER_PYTHON = $WorkerPython

Set-Location -LiteralPath $Repo
try {
    $inferenceArgs = @(
        "--worker-mode", "windows",
        "--checkpoint", $Checkpoint,
        "--parked-layout", "fixed"
    )
    if ($env:CVT_WORKER_PYTHON) {
        $inferenceArgs += @(
            "--windows-worker-python",
            $env:CVT_WORKER_PYTHON
        )
    }
    $inferenceArgs += $ExtraInferenceArgs
    & $Runner @inferenceArgs
    $code = $LASTEXITCODE
    Write-Host ""
    Write-Host "Inference exited with code $code. Press Enter to close this window."
    [void][Console]::ReadLine()
    exit $code
}
catch {
    Write-Host ""
    Write-Host "Inference failed:" -ForegroundColor Red
    Write-Host $_
    Write-Host ""
    Write-Host "Press Enter to close this window."
    [void][Console]::ReadLine()
    exit 1
}
