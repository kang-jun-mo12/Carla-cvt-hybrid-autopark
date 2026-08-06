[CmdletBinding()]
param(
    [string] $OutputDir = "checkpoints\hope_procedural_carla_bev_pretrain",
    [string] $Device = "cuda",
    [int] $TrainSamples = 20000,
    [int] $ValidationSamples = 1000,
    [int] $BatchSize = 128,
    [int] $Epochs = 20,
    [int] $Workers = 0,
    [ValidateSet("enhanced", "reference")]
    [string] $Mode = "enhanced"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = Split-Path -Parent $RepoRoot
$Python = Join-Path $WorkspaceRoot ".venv-train311\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Training Python was not found: $Python" }
$Arguments = @(
    "-m", "scripts.hope_town05.pretrain_bev_encoder",
    "--output-dir", $OutputDir,
    "--device", $Device,
    "--train-samples", $TrainSamples,
    "--validation-samples", $ValidationSamples,
    "--batch-size", $BatchSize,
    "--epochs", $Epochs,
    "--workers", $Workers,
    "--mode", $Mode
)
Push-Location $RepoRoot
try { & $Python @Arguments; exit $LASTEXITCODE }
finally { Pop-Location }
