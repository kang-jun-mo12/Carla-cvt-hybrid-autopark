[CmdletBinding()]
param(
    [string] $OutputDir = "logs\hope_procedural_carla_enhanced_seed42",
    [string] $Device = "cuda",
    [int] $MaxEpisodes = 100000,
    [int] $MaxSteps = 10000000,
    [string] $Resume = "",
    [string] $BEVPretrainedCheckpoint = "",
    [ValidateSet("enhanced", "reference")]
    [string] $Mode = "enhanced",
    [int] $EvaluationEpisodes = 100,
    [int] $Workers = 8,
    [switch] $SaveReplay,
    [switch] $RequireExactResume
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = Split-Path -Parent $RepoRoot
$Python = Join-Path $WorkspaceRoot ".venv-train311\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Training Python was not found: $Python"
}

$Arguments = @(
    "-m", "scripts.hope_town05.train",
    "--output-dir", $OutputDir,
    "--device", $Device,
    "--max-episodes", $MaxEpisodes,
    "--max-steps", $MaxSteps,
    "--mode", $Mode,
    "--evaluation-episodes", $EvaluationEpisodes,
    "--workers", $Workers
)
if ($Resume) { $Arguments += @("--resume", $Resume) }
if ($BEVPretrainedCheckpoint) {
    $Arguments += @("--bev-pretrained-checkpoint", $BEVPretrainedCheckpoint)
}
if ($SaveReplay) { $Arguments += "--save-replay" }
if ($RequireExactResume) { $Arguments += "--require-exact-resume" }

Push-Location $RepoRoot
try {
    & $Python @Arguments
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
