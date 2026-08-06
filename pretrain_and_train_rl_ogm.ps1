param(
    [int]$PretrainScenes = 20000,
    [int]$PretrainEpochs = 30,
    [int]$PretrainWorkers = 8,
    [int]$TotalSteps = 500000,
    [string]$Device = "cuda",
    [string]$DatasetDir = "data/rl_ogm_pretrain_town05_v1",
    [string]$PretrainOutputDir = "checkpoints/rl_ogm_encoder_pretrain_town05_v1",
    [string]$TrainingOutputDir = "checkpoints/rl_ogm_single_pretrained_town05_seed42",
    [string]$ParkingMap = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path (Split-Path -Parent $RepoRoot) ".venv-train311\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python 3.11 training environment not found: $Python"
}

Write-Output '{"type":"pipeline_phase","phase":"encoder_pretraining"}'
$PretrainArguments = @(
    (Join-Path $RepoRoot "scripts\pretrain_rl_ogm_encoder.py"),
    "--dataset-dir", (Join-Path $RepoRoot $DatasetDir),
    "--output-dir", (Join-Path $RepoRoot $PretrainOutputDir),
    "--scenes", $PretrainScenes,
    "--epochs", $PretrainEpochs,
    "--workers", $PretrainWorkers,
    "--batch-size", 128,
    "--device", $Device,
    "--seed", 42
)
if ($ParkingMap) {
    $PretrainArguments += @("--parking-map", $ParkingMap)
}
& $Python @PretrainArguments
if ($LASTEXITCODE -ne 0) {
    throw "RL-OGM encoder pretraining failed with exit code $LASTEXITCODE"
}

$Encoder = Join-Path (Join-Path $RepoRoot $PretrainOutputDir) "best.pt"
if (-not (Test-Path -LiteralPath $Encoder)) {
    throw "Pretrained encoder checkpoint was not created: $Encoder"
}

Write-Output '{"type":"pipeline_phase","phase":"sac_training"}'
$TrainingArguments = @(
    (Join-Path $RepoRoot "scripts\train_rl_ogm_static.py"),
    "--total-steps", $TotalSteps,
    "--device", $Device,
    "--output-dir", (Join-Path $RepoRoot $TrainingOutputDir),
    "--pretrained-encoder", $Encoder,
    "--batch-size", 128,
    "--update-every", 2,
    "--updates-per-step", 1,
    "--policy-delay", 2,
    "--compile-mode", "default"
)
if ($ParkingMap) {
    $TrainingArguments += @("--parking-map", $ParkingMap)
}
& $Python @TrainingArguments
if ($LASTEXITCODE -ne 0) {
    throw "RL-OGM SAC training failed with exit code $LASTEXITCODE"
}
