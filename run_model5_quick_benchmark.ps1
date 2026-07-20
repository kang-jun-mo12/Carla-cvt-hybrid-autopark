[CmdletBinding()]
param(
    [ValidateRange(0, 96)]
    [int] $EpisodeLimit = 6,
    [ValidateRange(0, 95)]
    [int] $EpisodeOffset = 0,
    [ValidateRange(500, 30000)]
    [int] $PlanningTimeMs = 30000,
    [ValidateRange(1.0, 10.0)]
    [double] $ReverseSpeedKmh = 7.5
)

$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$Checkpoint = Join-Path (
    Split-Path -Parent $Repo
) "checkpoints\caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719\best.pt"

Set-Location -LiteralPath $Repo
& powershell.exe -ExecutionPolicy Bypass -File ".\run_paper_benchmark.ps1" `
    -Checkpoint $Checkpoint `
    --episode-limit ([string] $EpisodeLimit) `
    --episode-offset ([string] $EpisodeOffset) `
    --hybrid-path-time-ms ([string] $PlanningTimeMs) `
    --auto-reverse-speed-kmh ([string] $ReverseSpeedKmh) `
    --auto-terminal-speed-kmh 2.0

if ($LASTEXITCODE -ne 0) {
    throw "Quick benchmark failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Quick benchmark finished. This window remains open for log review."
