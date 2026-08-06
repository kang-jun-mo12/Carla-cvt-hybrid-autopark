[CmdletBinding()]
param(
    [string] $PretrainOutputDir = "checkpoints\hope_procedural_carla_bev_pretrain",
    [string] $TrainingOutputDir = "logs\hope_procedural_carla_enhanced_seed42",
    [string] $Device = "cuda",
    [int] $TrainSamples = 20000,
    [int] $ValidationSamples = 1000,
    [int] $PretrainBatchSize = 128,
    [int] $PretrainEpochs = 20,
    [int] $MaxEpisodes = 100000,
    [int] $MaxSteps = 10000000,
    [int] $EnvironmentWorkers = 8,
    [switch] $SaveReplay
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PowerShell = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$PretrainScript = Join-Path $RepoRoot "pretrain_hope_town05_bev.ps1"
$TrainScript = Join-Path $RepoRoot "train_hope_town05.ps1"

Write-Host "[1/2] Semantic BEV encoder pretraining"
& $PowerShell -NoProfile -ExecutionPolicy Bypass -File $PretrainScript `
    -OutputDir $PretrainOutputDir -Device $Device `
    -TrainSamples $TrainSamples -ValidationSamples $ValidationSamples `
    -BatchSize $PretrainBatchSize -Epochs $PretrainEpochs -Workers 0
if ($LASTEXITCODE -ne 0) {
    throw "Semantic BEV pretraining failed with exit code $LASTEXITCODE"
}

$Checkpoint = Join-Path $RepoRoot (Join-Path $PretrainOutputDir "best.pt")
if (-not (Test-Path -LiteralPath $Checkpoint)) {
    throw "Semantic BEV checkpoint was not produced: $Checkpoint"
}

Write-Host "[2/2] HOPE-CARLA Enhanced SAC training"
$TrainingArguments = @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $TrainScript,
    "-OutputDir", $TrainingOutputDir,
    "-Device", $Device,
    "-MaxEpisodes", $MaxEpisodes,
    "-MaxSteps", $MaxSteps,
    "-BEVPretrainedCheckpoint", $Checkpoint,
    "-Mode", "enhanced",
    "-EvaluationEpisodes", 100,
    "-Workers", $EnvironmentWorkers
)
if ($SaveReplay) { $TrainingArguments += "-SaveReplay" }
& $PowerShell @TrainingArguments
exit $LASTEXITCODE
