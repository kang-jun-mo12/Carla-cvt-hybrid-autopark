param(
    [int]$Epochs = 40,
    [int]$BatchSize = 16,
    [int]$Workers = 2,
    [switch]$SmokeTest,
    [switch]$RebuildLabels
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = Split-Path -Parent $RepoRoot
$Python = Join-Path $WorkspaceRoot ".venv-train311\Scripts\python.exe"
$DataRoot = "C:\CARLA_DATA_CVT_RECORDINGS_20260705_124057"
$LabelCache = Join-Path $DataRoot "policy_cache\la3t_neural_sampler_epoch34_v1"
$BevCache = Join-Path $DataRoot "policy_cache\targetbev8_image20_widebev_act_deterministic_v3"
$OutputDir = Join-Path $RepoRoot "checkpoints\la3t_neural_sampler_epoch34"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python 3.11 training environment not found: $Python"
}

$PrepareArgs = @(
    (Join-Path $RepoRoot "scripts\prepare_la3t_sampler_dataset.py"),
    "--bev-cache-dir", $BevCache,
    "--output-dir", $LabelCache
)
if ($RebuildLabels) {
    $PrepareArgs += "--overwrite"
}
& $Python @PrepareArgs
if ($LASTEXITCODE -ne 0) {
    throw "LA3T trajectory-label preparation failed with exit code $LASTEXITCODE"
}

$TrainArgs = @(
    (Join-Path $RepoRoot "scripts\train_la3t_neural_sampler.py"),
    "--bev-cache-dir", $BevCache,
    "--label-cache-dir", $LabelCache,
    "--output-dir", $OutputDir,
    "--epochs", "$Epochs",
    "--batch-size", "$BatchSize",
    "--workers", "$Workers"
)
if ($SmokeTest) {
    $TrainArgs += "--smoke-test"
}
& $Python @TrainArgs
if ($LASTEXITCODE -ne 0) {
    throw "LA3T neural-sampler training failed with exit code $LASTEXITCODE"
}
