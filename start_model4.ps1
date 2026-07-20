[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ExtraInferenceArgs
)

$ErrorActionPreference = "Stop"

$Repo = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$Runner = Join-Path $Repo "run_caa_grid_cvt_parking_inference.ps1"
$Checkpoint = Join-Path $Repo "checkpoints\caa_grid_cvt_parking_v2l_resnet_polygiou_newdata_ext4_ubuntu\best.pt"

if (-not (Test-Path -LiteralPath $Runner)) {
    throw "Inference runner not found: $Runner"
}
if (-not (Test-Path -LiteralPath $Checkpoint)) {
    throw "Checkpoint not found: $Checkpoint"
}

Set-Location -LiteralPath $Repo
try {
    $inferenceArgs = @(
        "--checkpoint", $Checkpoint,
        "--checkpoint-4", $Checkpoint,
        "--worker-mode", "windows"
    )
    if ($env:CVT_WORKER_PYTHON) {
        # worker-mode=windows reads --windows-worker-python.  Passing the WSL
        # --worker-python option silently fell back to CARLA's Python 3.7 and
        # made model-4 inference block the Pygame UI for a long time.
        $inferenceArgs += @("--windows-worker-python", $env:CVT_WORKER_PYTHON)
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
