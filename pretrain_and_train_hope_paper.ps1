[CmdletBinding()]
param(
    [string] $PretrainOutputDir = "checkpoints\hope_procedural_tesla_paper_bev_pretrain",
    [string] $TrainingOutputDir = "logs\hope_procedural_tesla_paper_seed42",
    [string] $Device = "cuda",
    [int] $TrainSamples = 20000,
    [int] $ValidationSamples = 1000,
    [int] $PretrainBatchSize = 128,
    [int] $PretrainEpochs = 20,
    [int] $MaxEpisodes = 100000
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PowerShell = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$Pretrain = Join-Path $RepoRoot "pretrain_hope_town05_bev.ps1"
$Train = Join-Path $RepoRoot "train_hope_paper.ps1"

Write-Host "[1/2] Public-HOPE 4-8 channel BEV encoder pretraining"
& $PowerShell -NoProfile -ExecutionPolicy Bypass -File $Pretrain `
    -OutputDir $PretrainOutputDir -Device $Device `
    -TrainSamples $TrainSamples -ValidationSamples $ValidationSamples `
    -BatchSize $PretrainBatchSize -Epochs $PretrainEpochs -Workers 0 `
    -Mode reference
if ($LASTEXITCODE -ne 0) { throw "Paper BEV pretraining failed: $LASTEXITCODE" }

$Checkpoint = Join-Path $RepoRoot (Join-Path $PretrainOutputDir "best.pt")
Write-Host "[2/2] Public-HOPE SAC with Tesla Model 3 geometry"
& $PowerShell -NoProfile -ExecutionPolicy Bypass -File $Train `
    -OutputDir $TrainingOutputDir -Device $Device `
    -MaxEpisodes $MaxEpisodes -BEVPretrainedCheckpoint $Checkpoint
exit $LASTEXITCODE
