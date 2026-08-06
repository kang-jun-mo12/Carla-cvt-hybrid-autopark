[CmdletBinding()]
param(
    [string] $OutputDir = "logs\hope_procedural_tesla_paper_seed42",
    [string] $Device = "cuda",
    [int] $MaxEpisodes = 100000,
    [int] $MaxSteps = 100000000,
    [string] $BEVPretrainedCheckpoint = "checkpoints\hope_procedural_tesla_paper_bev_pretrain\best.pt",
    [string] $Resume = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Launcher = Join-Path $RepoRoot "train_hope_town05.ps1"
$Arguments = @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $Launcher,
    "-OutputDir", $OutputDir,
    "-Device", $Device,
    "-MaxEpisodes", $MaxEpisodes,
    "-MaxSteps", $MaxSteps,
    "-Mode", "reference",
    "-Workers", 1,
    "-EvaluationEpisodes", 100
)
if ($BEVPretrainedCheckpoint) {
    $Checkpoint = if ([IO.Path]::IsPathRooted($BEVPretrainedCheckpoint)) {
        $BEVPretrainedCheckpoint
    } else {
        Join-Path $RepoRoot $BEVPretrainedCheckpoint
    }
    if (-not (Test-Path -LiteralPath $Checkpoint)) {
        throw "Paper BEV checkpoint was not found: $Checkpoint"
    }
    $Arguments += @("-BEVPretrainedCheckpoint", $Checkpoint)
}
if ($Resume) { $Arguments += @("-Resume", $Resume, "-RequireExactResume") }
& powershell.exe @Arguments
exit $LASTEXITCODE
